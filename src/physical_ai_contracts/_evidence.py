"""Inputs to metadata checks and the local filesystem adapter."""

import errno
import json
import math
import os
import stat
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path, PurePosixPath, PureWindowsPath

_MAX_METADATA_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True, kw_only=True)
class ArtifactEvidence:
    """Native JSON documents and an optional file listing for one artifact revision.

    Use this input when the caller already has metadata and does not want the
    library to read a local directory or contact the Hub.

    Attributes:
        documents: Raw document contents keyed by artifact-relative path.
        file_listing: Known artifact-relative file paths, including files whose
            contents you have not supplied (paths only, no digests).
        file_listing_complete: Set only if the listing covers the whole artifact.
            An unlisted file is otherwise unknown, not missing.
        model_card: Decoded model-card front matter. To supply the raw card,
            put ``README.md`` in ``documents`` instead.
        uri: Known immutable source URI. The library does not resolve it.
    """

    documents: Mapping[str, str | bytes] = field(default_factory=dict)
    file_listing: Collection[str] | None = None
    file_listing_complete: bool = False
    model_card: Mapping[str, object] | None = None
    uri: str | None = None


class ArtifactResolutionError(ValueError):
    """An artifact URI could not be resolved or fetched."""


class SnapshotLayoutViolation(ValueError):
    """A snapshot link resolves outside the snapshot and its own blobs."""


class LocalEvidenceGap(OSError):
    """A staged path is published but its local bytes are unavailable."""


class OfflineCacheMissError(ArtifactResolutionError):
    """Requested Hub metadata is not present in the local cache during offline mode."""


class MissingModelCardReader(ValueError):
    """A card is staged but the optional YAML reader is not installed."""


def parse_card(data):
    lines = data.decode("utf-8-sig").splitlines()
    if not lines or lines[0].strip() != "---":
        return None
    end = next(
        (i for i, line in enumerate(lines[1:], 1) if line in {"---", "..."}), None
    )
    if end is None:
        raise ValueError("unterminated YAML front matter")
    try:
        import yaml
    except ImportError as exc:
        raise MissingModelCardReader(
            "Install the model-card extra or supply parsed front matter."
        ) from exc

    class UniqueSafeLoader(yaml.SafeLoader):
        def construct_mapping(self, node, deep=False):
            result = {}
            for key_node, value_node in node.value:
                key = self.construct_object(key_node, deep=deep)
                if not isinstance(key, str) or key in result:
                    raise ValueError("model-card keys must be unique strings")
                result[key] = self.construct_object(value_node, deep=deep)
            return result

    try:
        value = yaml.load("\n".join(lines[1:end]), Loader=UniqueSafeLoader)
    except yaml.YAMLError as exc:
        raise ValueError("invalid YAML front matter") from exc
    if value is not None and not isinstance(value, dict):
        raise ValueError("model-card front matter must be a mapping")
    return value


def relative_path(value):
    if (
        not isinstance(value, str)
        or not value.strip()
        or "\x00" in value
        or "\\" in value
        or PureWindowsPath(value).drive
    ):
        return None
    path = PurePosixPath(value)
    if path.parts and not path.is_absolute() and ".." not in path.parts:
        return path.as_posix()
    return None


def read_small(path, *, max_bytes=_MAX_METADATA_BYTES):
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("not a regular file")
    limit = "8 MiB" if max_bytes == _MAX_METADATA_BYTES else f"{max_bytes} bytes"
    if info.st_size > max_bytes:
        raise ValueError(f"metadata exceeds {limit}")
    with path.open("rb") as stream:
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"metadata exceeds {limit}")
    return data


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def _nonfinite(value):
    raise ValueError(f"non-finite JSON number {value!r}")


def _finite_float(value):
    result = float(value)
    if not math.isfinite(result):
        _nonfinite(value)
    return result


def parse_json(data):
    if len(data) > _MAX_METADATA_BYTES:
        raise ValueError("metadata exceeds 8 MiB")
    return json.loads(
        data,
        object_pairs_hook=_unique_object,
        parse_constant=_nonfinite,
        parse_float=_finite_float,
    )


class EvidenceView:
    """Keep staged documents separate from claims about the artifact's contents.

    A local root laid out as a standard Hugging Face cache snapshot
    (``…/{models,datasets}--<repo>/snapshots/<revision>/``) is recognized
    structurally: its file links may resolve into that repository cache's own
    ``blobs/`` directory in addition to the snapshot tree. A ``blobs`` entry
    that is itself a link out of the repository cache is not that directory,
    so links into it are layout violations. Links resolving anywhere else are
    layout violations too, and no out-of-scope target is ever opened.
    """

    def __init__(self, artifact, file_listing=None, file_listing_complete=False):
        self.root = None
        self.snapshot_root = False
        self.blobs_dir = None
        if isinstance(artifact, ArtifactEvidence):
            if file_listing is not None or file_listing_complete:
                raise ValueError(
                    "Supply file_listing on ArtifactEvidence, not separately."
                )
            self.evidence = artifact
        else:
            self.root = Path(artifact).resolve()
            if not self.root.is_dir():
                raise ValueError(
                    f"Expected a local artifact directory, got {self.root}."
                )
            parent = self.root.parent
            self.snapshot_root = (
                parent.name == "snapshots"
                and parent.parent.name.startswith(("models--", "datasets--"))
            )
            if self.snapshot_root:
                # The root is fully resolved, so the repository cache
                # directory is canonical. Only a blobs entry that still
                # resolves to a directory named "blobs" inside that cache
                # widens scope; a crafted link (blobs -> the repository
                # directory, a sibling, or itself) gets no widened scope.
                candidate = (parent.parent / "blobs").resolve()
                if candidate.name == "blobs" and candidate.is_relative_to(
                    parent.parent
                ):
                    self.blobs_dir = candidate
            self.evidence = ArtifactEvidence(
                file_listing=file_listing,
                file_listing_complete=file_listing_complete,
            )
        self.files = set()
        self.directories = set()
        self.inspected = {}
        listing = self.evidence.file_listing
        if self.evidence.file_listing_complete and listing is None:
            raise ValueError(
                "A complete file listing requires an explicit list of paths."
            )
        if isinstance(listing, (str, bytes)):
            raise TypeError("File listing must be a collection of relative file paths.")
        if listing is not None:
            for entry in listing:
                path = relative_path(entry)
                if path is None:
                    raise ValueError(
                        f"File listing contains an invalid file path: {entry!r}."
                    )
                self.files.add(path)
                self.directories.update(
                    parent.as_posix() for parent in PurePosixPath(path).parents
                )

    def _local_path(self, name):
        assert self.root is not None
        path = self.root / name
        try:
            target = path.resolve()
        except RuntimeError as exc:
            # Path.resolve() raises this for loops on older Python.
            if self.snapshot_root:
                raise SnapshotLayoutViolation(
                    f"Cannot resolve {name!r}: the staged link chain does not "
                    "resolve inside the snapshot and its blobs."
                ) from exc
            raise ValueError(
                f"Cannot resolve {name!r} within the artifact root."
            ) from exc
        except OSError as exc:
            if self.snapshot_root and exc.errno == errno.ELOOP:
                raise SnapshotLayoutViolation(
                    f"Cannot resolve {name!r}: the staged link chain does not "
                    "resolve inside the snapshot and its blobs."
                ) from exc
            raise
        if self.snapshot_root:
            if not (
                target.is_relative_to(self.root)
                or (
                    self.blobs_dir is not None and target.is_relative_to(self.blobs_dir)
                )
            ):
                raise SnapshotLayoutViolation(
                    f"{name!r} resolves outside the snapshot and its "
                    "repository cache's blobs."
                )
        elif not target.is_relative_to(self.root):
            raise ValueError(f"{name!r} resolves outside the artifact root.")
        return target

    def _published(self, name):
        """Whether a snapshot stages the path itself, whatever happened to its bytes."""
        return self.snapshot_root and os.path.lexists(self.root / name)

    def knows_name(self, name):
        if name in self.files or name in self.evidence.documents:
            return True
        if self.root is None:
            return False
        if self._published(name):
            return True
        try:
            return self._local_path(name).exists()
        except (OSError, ValueError):
            return True  # Let the reader report an inaccessible or invalid entry.

    def read(self, name, *, max_bytes=_MAX_METADATA_BYTES):
        data = self._read_recorded(name, max_bytes=max_bytes)
        if isinstance(data, bytes):
            # Digests bind to the bytes the checks consumed, not a reread.
            self.inspected[name] = sha256(data).hexdigest()
        return data

    def _read_recorded(self, name, *, max_bytes=_MAX_METADATA_BYTES):
        if self.root is None:
            return self.evidence.documents.get(name)
        try:
            return read_small(self._local_path(name), max_bytes=max_bytes)
        except (FileNotFoundError, NotADirectoryError):
            if self._published(name):
                raise LocalEvidenceGap(
                    f"{name!r} is staged in the snapshot but its bytes are unavailable."
                )
            return None
        except OSError as exc:
            if name in self.files or self._published(name):
                raise LocalEvidenceGap(f"{name!r} could not be read: {exc}.") from exc
            raise

    def read_model_card(self):
        if self.root is None and self.evidence.model_card is not None:
            return self.evidence.model_card
        data = self.read("README.md")
        if data is None:
            return None
        if isinstance(data, str):
            data = data.encode()
        if len(data) > _MAX_METADATA_BYTES:
            raise ValueError("metadata exceeds 8 MiB")
        return parse_card(data)

    def excludes(self, name):
        return self.evidence.file_listing_complete and name not in self.files

    def presence(self, name, directory=False):
        if self.root is None and name in self.evidence.documents:
            # Supplied documents are positive presence evidence even
            # without a listing.
            return True
        if self.evidence.file_listing is not None or self.root is None:
            if name in self.files or (directory and name in self.directories):
                return True
            return False if self.evidence.file_listing_complete else None
        try:
            mode = self._local_path(name).stat().st_mode
        except (FileNotFoundError, NotADirectoryError):
            if self._published(name):
                raise LocalEvidenceGap(
                    f"{name!r} is staged in the snapshot but its bytes are unavailable."
                )
            return False
        except OSError as exc:
            if self.snapshot_root:
                raise LocalEvidenceGap(
                    f"{name!r} could not be inspected: {exc}."
                ) from exc
            raise
        return stat.S_ISREG(mode) or (directory and stat.S_ISDIR(mode))


def classify_presence(presence, name, directory=False):
    """Distinguish a missing entry from unavailable or invalid evidence."""
    try:
        present = presence(name, directory)
    except SnapshotLayoutViolation as exc:
        return "layout_violation", str(exc)
    except LocalEvidenceGap as exc:
        return "unavailable", str(exc)
    except ValueError as exc:
        return "invalid", str(exc)
    except OSError as exc:
        return "unreadable", str(exc)
    return {True: "present", False: "missing", None: "unseen"}[present], None
