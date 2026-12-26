"""Resolve a Hub repo root into cached metadata and a pinned file listing."""

import json
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal
from urllib.parse import quote

from ._evidence import (
    _MAX_METADATA_BYTES,
    ArtifactEvidence,
    ArtifactResolutionError,
    OfflineCacheMissError,
    parse_json,
    read_small,
    relative_path,
)
from ._lerobot import (
    _MAX_STATS_BYTES,
    _PRIMARY,
    _PROCESSORS,
    _is_normalization_step,
    _read_checkpoint_lineage,
)
from .reports import ArtifactKind

_COMMIT = re.compile(r"[0-9a-f]{40}")
_MODEL_ID = re.compile(r"[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+")
_MAX_LINEAGE_LINKS = 32
_METADATA = {
    "model": {
        _PRIMARY["checkpoint"],
        *_PROCESSORS,
        "train_config.json",
        "adapter_config.json",
        "README.md",
    },
    "dataset": {_PRIMARY["dataset"], "meta/stats.json", "README.md"},
}


class _HubRequestError(ArtifactResolutionError):
    def __init__(self, repo_id, status_code):
        self.status_code = status_code
        super().__init__(
            f"Hub request for {repo_id} failed (HTTP {status_code}); check the repository, revision, and access."
        )


@dataclass(frozen=True)
class HubArtifact:
    evidence: ArtifactEvidence
    repo_id: str
    kind: str
    revision: str
    endpoint: str
    canonical_repo_id: str

    def source(self):
        prefix = "models" if self.kind == "checkpoint" else "datasets"
        return {
            "uri": f"hf://{prefix}/{self.repo_id}@{self.revision}",
            "revision": self.revision,
            "endpoint": self.endpoint,
        }


def _key(*parts):
    return sha256(json.dumps(parts).encode()).hexdigest()


def _publish(path, value):
    data = json.dumps(value).encode()
    if len(data) > _MAX_METADATA_BYTES:
        raise ValueError("Hub file listing exceeds the 8 MiB cache limit.")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def _listing(entries, selected):
    files = set()
    small_sidecars = set()
    size = 0
    for entry in entries:
        name = entry.path
        if not isinstance(name, str) or relative_path(name) != name:
            raise ValueError("Hub returned an invalid file path.")
        if name in files:
            raise ValueError("Hub returned a duplicate file path.")
        if name in selected and not 0 <= entry.size <= _MAX_METADATA_BYTES:
            raise ValueError(
                f"Hub metadata {name!r} exceeds the 8 MiB limit or has an invalid size."
            )
        files.add(name)
        if name.endswith((".safetensors", ".json")) and (
            0 <= entry.size <= _MAX_STATS_BYTES
        ):
            small_sidecars.add(name)
        size += len(json.dumps(name)) + 2  # quotes/escaping and list delimiters
        if size > _MAX_METADATA_BYTES:
            raise ValueError("Hub file listing exceeds the 8 MiB cache limit.")
    return sorted(files), small_sidecars


def _referenced_stats(documents):
    names = set()
    for filename in _PROCESSORS:
        try:
            data = parse_json(documents[filename])
        except (KeyError, ValueError, RecursionError):
            continue  # The report already diagnoses malformed processor metadata.
        if not isinstance(data, dict) or not isinstance(data.get("steps"), list):
            continue
        for step in data["steps"]:
            if isinstance(step, dict) and _is_normalization_step(step):
                name = step.get("state_file")
                if (
                    isinstance(name, str)
                    and name.endswith((".safetensors", ".json"))
                    and relative_path(name) == name
                ):
                    names.add(name)
    return names


def _read_listing(record):
    files = parse_json(read_small(record))
    if not isinstance(files, list) or any(
        not isinstance(name, str) or relative_path(name) != name for name in files
    ):
        raise ValueError("Invalid cached Hub file listing; rerun online.")
    return files


def resolve_hub(
    uri, *, kind=None, offline=False, inspect_stats=False, lineage_only=False
):
    try:
        # HF re-exports the HTTP module (httpx on 1.x, httpx2 on 2.x) from
        # huggingface_hub.utils; importing it here keeps both majors working.
        from huggingface_hub import (
            HfApi,
            RepoFile,
            constants,
            hf_hub_download,
            parse_hf_uri,
        )
        from huggingface_hub.errors import (
            FileMetadataError,
            HfHubHTTPError,
            LocalEntryNotFoundError,
            OfflineModeIsEnabled,
            XetDownloadError,
        )
        from huggingface_hub.utils import httpx
    except ImportError as exc:
        raise ArtifactResolutionError(
            "Install the 'hf' extra to use hf:// artifact URIs."
        ) from exc

    if "?" in uri or "#" in uri:
        raise ArtifactResolutionError(
            "Hub repository URIs do not accept queries or fragments."
        )
    ref = parse_hf_uri(uri)
    if ref.type not in _METADATA or ref.path_in_repo:
        raise ArtifactResolutionError(
            "Expected an hf:// model or dataset repository root (not a file or subdirectory)."
        )
    resolved_kind = "checkpoint" if ref.type == "model" else "dataset"
    if kind is not None and kind != resolved_kind:
        raise ValueError(
            f"Expected a {kind} input, but the hf:// URI is for a {resolved_kind}."
        )

    endpoint = constants.ENDPOINT
    cache = Path(constants.HF_HUB_CACHE)
    records = cache / "paitool-v1" / _key(endpoint, ref.type, ref.id)
    # The Hub cache normally has no endpoint namespace. Don't share blobs with
    # another endpoint offering a repository under the same name.
    blobs = (
        cache
        if endpoint == "https://huggingface.co"
        else cache / "paitool-v1" / _key(endpoint)
    )
    selected = (
        {"config.json", "train_config.json", "README.md"}
        if lineage_only
        else _METADATA[ref.type]
    )
    offline = offline or constants.HF_HUB_OFFLINE
    alias = records / f"ref-{_key(ref.revision)}.json"
    canonical_id = ref.id

    try:
        api = None if offline else HfApi(endpoint=endpoint)
        if api is None:
            commit = (
                ref.revision
                if _COMMIT.fullmatch(ref.revision or "")
                else parse_json(read_small(alias))
            )
        else:
            info = api.repo_info(ref.id, repo_type=ref.type, revision=ref.revision)
            commit = info.sha
            canonical_id = getattr(info, "id", None) or ref.id
        if not isinstance(commit, str) or not _COMMIT.fullmatch(commit):
            raise ValueError("Expected a full Hub commit SHA for the artifact.")
        if _COMMIT.fullmatch(ref.revision or "") and commit != ref.revision:
            raise ValueError(
                "Hub resolved the requested commit to a different revision."
            )
        record = records / f"{commit}.json"
        identity = records / f"{commit}.repo.json"
        if api is None:
            files = _read_listing(record)
            try:
                canonical_id = parse_json(read_small(identity))
            except (
                FileNotFoundError
            ):  # Caches staged before canonical IDs were recorded.
                canonical_id = ref.id
            small_sidecars = files  # Check cached bytes only; don't query sizes.
        else:
            entries = api.list_repo_tree(
                ref.id, repo_type=ref.type, revision=commit, recursive=True
            )
            files, small_sidecars = _listing(
                (entry for entry in entries if isinstance(entry, RepoFile)), selected
            )

        def download(name):
            return Path(
                hf_hub_download(
                    repo_id=ref.id,
                    repo_type=ref.type,
                    filename=name,
                    revision=commit,
                    endpoint=endpoint,
                    cache_dir=blobs,
                    local_files_only=offline,
                )
            )

        documents = {
            name: read_small(download(name))
            for name in sorted(selected.intersection(files))
        }
        if inspect_stats and resolved_kind == "checkpoint":
            kept = 0
            for name in sorted(
                _referenced_stats(documents).intersection(small_sidecars)
            ):
                try:
                    path = download(name)
                    if path.stat().st_size <= _MAX_STATS_BYTES:
                        documents[name] = read_small(path, max_bytes=_MAX_STATS_BYTES)
                        kept += 1
                        if kept == 8:
                            break
                except (FileNotFoundError, LocalEntryNotFoundError):
                    if not offline:
                        raise
        if not offline:
            _publish(record, files)
            _publish(identity, canonical_id)
            if ref.revision != commit:
                _publish(alias, commit)
    except (FileNotFoundError, LocalEntryNotFoundError) as exc:
        if offline:
            raise OfflineCacheMissError(
                f"Offline cache miss for {ref.id}; run once online to cache its metadata."
            ) from exc
        raise ArtifactResolutionError(
            f"Could not cache Hub metadata for {ref.id}."
        ) from exc
    except HfHubHTTPError as exc:
        raise _HubRequestError(ref.id, exc.response.status_code) from exc
    except (
        httpx.HTTPError,
        FileMetadataError,
        OfflineModeIsEnabled,
        XetDownloadError,
    ) as exc:
        raise ArtifactResolutionError(
            f"Could not retrieve Hub metadata for {ref.id} ({type(exc).__name__})."
        ) from exc

    prefix = "models" if resolved_kind == "checkpoint" else "datasets"
    return HubArtifact(
        ArtifactEvidence(
            documents=documents,
            file_listing=files,
            file_listing_complete=True,
            uri=f"hf://{prefix}/{ref.id}@{commit}"
            if endpoint == "https://huggingface.co"
            else None,
        ),
        ref.id,
        resolved_kind,
        commit,
        endpoint,
        canonical_id
        if isinstance(canonical_id, str) and _MODEL_ID.fullmatch(canonical_id)
        else ref.id,
    )


def fetch_hub(
    uri: str,
    *,
    kind: ArtifactKind | None = None,
    offline: bool = False,
    inspect_stats: bool = True,
) -> ArtifactEvidence:
    """Fetch metadata-only ``ArtifactEvidence`` from an ``hf://`` repository URI.

    Args:
        uri: Hugging Face model or dataset repository root URI
            (``hf://org/model[@rev]`` or ``hf://datasets/org/dataset[@rev]``).
        kind: Optional ``checkpoint`` or ``dataset`` assertion.
        offline: Use cached Hub metadata only; raise ``OfflineCacheMissError``
            if the requested revision is not cached.
        inspect_stats: Include small (<=256 KiB) referenced normalization
            SafeTensors or JSON sidecars. Model weights are never downloaded.

    Returns:
        An ``ArtifactEvidence`` bundle with staged metadata documents, a
        complete pinned file listing, and the resolved ``hf://`` URI.
    """
    if not isinstance(uri, str) or not uri.startswith("hf://"):
        raise ArtifactResolutionError("Expected an hf:// repository URI.")
    return resolve_hub(
        uri, kind=kind, offline=offline, inspect_stats=inspect_stats
    ).evidence


def _parent_ref(locator, revision):
    from huggingface_hub import parse_hf_uri

    if _MODEL_ID.fullmatch(locator) and all(
        part not in {".", ".."} for part in locator.split("/")
    ):
        locator = f"hf://models/{locator}"
    elif not locator.startswith("hf://") or "?" in locator or "#" in locator:
        raise ValueError("Not a Hub model reference.")
    ref = parse_hf_uri(locator)
    if (
        ref.type != "model"
        or ref.path_in_repo
        or (ref.revision and revision and ref.revision != revision)
    ):
        raise ValueError("Expected a Hub model repository with a consistent revision.")
    declared = revision or ref.revision
    uri = f"hf://models/{ref.id}"
    return (f"{uri}@{quote(declared, safe='')}" if declared else uri), declared


def checkpoint_lineage_tree(hub, *, offline=False):
    """Expand declared HF ancestor links, keeping inspected and declared revisions separate."""
    remaining = _MAX_LINEAGE_LINKS
    fetched = {}

    def visit(artifact, ancestors):
        nonlocal remaining
        declarations, findings = _read_checkpoint_lineage(artifact.evidence)
        node = {
            "repo_id": artifact.canonical_repo_id,
            "inspected_revision": artifact.revision,
            "training_datasets": [
                claim
                for claim in declarations
                if claim["relationship"] == "training_dataset"
            ],
            "parents": [],
        }
        if findings:
            node["findings"] = findings
        key = (artifact.canonical_repo_id, artifact.revision)
        seen = ancestors | {key}
        candidates = {}
        for claim in declarations:
            if claim["relationship"] == "base_model":
                candidates.setdefault((claim["locator"], claim["revision"]), []).append(
                    claim
                )
        resolved = {}
        for (locator, revision), sources in candidates.items():
            if remaining <= 0:
                node["truncated"] = True
                break
            remaining -= 1
            try:
                uri, revision = _parent_ref(locator, revision)
            except ValueError as exc:
                node["parents"].append(
                    {
                        "declarations": sources,
                        "declared_revision": revision,
                        "status": "not_a_hub_model",
                        "detail": str(exc),
                    }
                )
                continue
            if uri not in fetched:
                try:
                    fetched[uri] = resolve_hub(
                        uri, kind="checkpoint", offline=offline, lineage_only=True
                    )
                except (OSError, ValueError) as exc:
                    fetched[uri] = exc
            parent = fetched[uri]
            if isinstance(parent, (OSError, ValueError)):
                link = {
                    "declarations": sources,
                    "declared_revision": revision,
                    "status": "unavailable",
                    "detail": str(parent),
                }
                if isinstance(parent, _HubRequestError) and parent.status_code in {
                    401,
                    403,
                }:
                    link["reason"] = "unauthorized"
                elif isinstance(parent, OfflineCacheMissError):
                    link["reason"] = "metadata not cached"
                node["parents"].append(link)
                continue
            parent_key = (parent.canonical_repo_id, parent.revision)
            group_key = (*parent_key, revision)
            if group_key in resolved:
                resolved[group_key]["declarations"].extend(sources)
                continue
            link = {
                "declarations": sources,
                "declared_revision": revision,
                "status": "cycle" if parent_key in seen else "inspected",
            }
            resolved[group_key] = link
            node["parents"].append(link)
            if parent_key not in seen:
                link["model"] = visit(parent, seen)
        return node

    tree = visit(hub, set())
    tree["repo_id"] = hub.repo_id
    return tree


@dataclass(frozen=True)
class HubRevisionLookup:
    """Resolved HEAD commit for a bare Hub repository locator."""

    commit: str
    source: Literal["hub", "cache"]
    canonical_repo_id: str | None = None


def resolve_hub_revision(
    repo_id: str,
    *,
    repo_type: Literal["model", "dataset"],
    endpoint: str | None = None,
    offline: bool = False,
) -> HubRevisionLookup | None:
    """Resolve the current or cached HEAD commit SHA for a bare Hub repo ID.

    Best-effort metadata lookup for curation suggestions: returns ``None``
    when the locator is not a standard ``<org>/<name>`` Hub ID, when the
    ``hf`` extra is absent, when an offline cache lookup misses, or when the
    Hub request fails (e.g., private/gated/deleted repository). Never
    downloads repository files or weights.
    """
    if (
        not isinstance(repo_id, str)
        or not _MODEL_ID.fullmatch(repo_id)
        or any(part in {".", ".."} for part in repo_id.split("/"))
    ):
        return None
    if repo_type not in ("model", "dataset"):
        return None
    try:
        from huggingface_hub import HfApi, constants
        from huggingface_hub.errors import HfHubHTTPError, OfflineModeIsEnabled
        from huggingface_hub.utils import httpx
    except ImportError:
        return None

    target_endpoint = endpoint or constants.ENDPOINT
    is_offline = offline or constants.HF_HUB_OFFLINE
    if is_offline:
        records = (
            Path(constants.HF_HUB_CACHE)
            / "paitool-v1"
            / _key(target_endpoint, repo_type, repo_id)
        )
        alias = records / f"ref-{_key(None)}.json"
        try:
            commit = parse_json(read_small(alias))
        except (FileNotFoundError, OSError, ValueError):
            return None
        if not isinstance(commit, str) or not _COMMIT.fullmatch(commit):
            return None
        canonical = None
        try:
            cached_id = parse_json(read_small(records / f"{commit}.repo.json"))
            if isinstance(cached_id, str) and _MODEL_ID.fullmatch(cached_id):
                canonical = cached_id
        except (FileNotFoundError, OSError, ValueError):
            pass
        return HubRevisionLookup(commit, "cache", canonical)

    try:
        info = HfApi(endpoint=target_endpoint).repo_info(repo_id, repo_type=repo_type)
    except (HfHubHTTPError, httpx.HTTPError, OfflineModeIsEnabled, OSError, ValueError):
        return None
    commit = getattr(info, "sha", None)
    if not isinstance(commit, str) or not _COMMIT.fullmatch(commit):
        return None
    canonical_id = getattr(info, "id", None)
    canonical = (
        canonical_id
        if isinstance(canonical_id, str) and _MODEL_ID.fullmatch(canonical_id)
        else None
    )
    return HubRevisionLookup(commit, "hub", canonical)
