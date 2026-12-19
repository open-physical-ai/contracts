"""Shared fixtures for the physical-ai-contracts test suite."""

import base64
import hashlib
import json
import os
import socket
import struct
import threading
from hashlib import sha256

import pytest


def _importable(module):
    try:
        __import__(module)
    except ImportError:
        return False
    return True


def pytest_configure(config):
    # The canonical test command installs the optional readers
    # (`uv run --locked --extra hf pytest`). Without them, stats,
    # model-card, and Hub checks silently degrade to unknown and the
    # suite fails with misleading outcomes — fail fast instead.
    missing = [
        module
        for module in ("safetensors", "yaml", "huggingface_hub", "msgpack")
        if not _importable(module)
    ]
    if missing:
        pytest.exit(
            "Optional test dependencies are missing from this environment: "
            f"{', '.join(sorted(missing))}. Without the optional readers, "
            "stats, model-card, and Hub checks silently degrade to unknown "
            "and the suite reports misleading failures. Run the suite with "
            "the canonical command: uv run --locked --extra hf pytest "
            "(msgpack comes from the dev group).",
            returncode=4,
        )


_WS_GUID = "258EAFA5-F714-425D-83AB-DC54DB16A5E5"


class ProbeServer:
    """Minimal stdlib WebSocket server for probe-endpoint tests.

    Accepts one connection, performs the upgrade, optionally sends a
    handshake document, waits for one request frame (recording it so tests
    can assert nothing was sent), and answers with a configured response.
    ``status`` answers the upgrade with an HTTP error instead.
    """

    def __init__(
        self,
        *,
        handshake=None,
        handshake_text=None,
        response=None,
        status=None,
        request_wait=5.0,
        drop_after_upgrade=False,
        ping_first=False,
        raw_response=None,
        codec="json",
    ):
        self.handshake = handshake
        self.handshake_text = handshake_text
        self.response = response
        self.status = status
        self.request_wait = request_wait
        self.drop_after_upgrade = drop_after_upgrade
        self.ping_first = ping_first
        self.raw_response = raw_response
        self.codec = codec
        self.received = []
        self.port = None
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def start(self):
        self._thread.start()
        assert self._ready.wait(5.0), "server did not start"
        return self

    @property
    def url(self):
        return f"ws://127.0.0.1:{self.port}/policy"

    def join(self, timeout=6.0):
        self._thread.join(timeout)

    def _serve(self):
        listener = socket.socket()
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        self.port = listener.getsockname()[1]
        self._ready.set()
        try:
            conn, _ = listener.accept()
        except OSError:
            return
        with conn:
            conn.settimeout(self.request_wait)
            buffer = b""
            try:
                while b"\r\n\r\n" not in buffer:
                    chunk = conn.recv(4096)
                    if not chunk:
                        return
                    buffer += chunk
                if self.status is not None:
                    conn.sendall(
                        f"HTTP/1.1 {self.status} Probe\r\n"
                        "Content-Length: 0\r\n\r\n".encode()
                    )
                    return
                key = None
                for line in buffer.split(b"\r\n\r\n")[0].split(b"\r\n"):
                    name, _, value = line.partition(b":")
                    if name.strip().lower() == b"sec-websocket-key":
                        key = value.strip().decode("ascii")
                if not key:
                    return
                accept = base64.b64encode(
                    hashlib.sha1((key + _WS_GUID).encode()).digest()
                ).decode()
                conn.sendall(
                    (
                        "HTTP/1.1 101 Switching Protocols\r\n"
                        "Upgrade: websocket\r\n"
                        "Connection: Upgrade\r\n"
                        f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                    ).encode()
                )
                if self.drop_after_upgrade:
                    return
                if self.ping_first:
                    # A server-initiated ping (opcode 9), unmasked.
                    conn.sendall(bytes([0x89, 4]) + b"ping")
                if self.handshake_text is not None:
                    self._send_frame(conn, self.handshake_text)
                elif self.handshake is not None:
                    self._send_frame(conn, self.handshake)
                message = self._receive_frame(conn)
                if message is None:
                    return
                self.received.append(self._decode(message))
                if self.raw_response is not None:
                    conn.sendall(self.raw_response)
                elif self.response is not None:
                    self._send_frame(conn, self.response)
            except OSError:
                pass

    def _decode(self, payload):
        if self.codec == "msgpack":
            import msgpack

            return msgpack.unpackb(payload, raw=False)
        return payload.decode("utf-8")

    def _send_frame(self, conn, payload):
        if self.codec == "msgpack":
            import msgpack

            opcode, data = 0x2, msgpack.packb(payload, use_bin_type=True)
        else:
            if isinstance(payload, bytes):
                opcode, data = 0x1, payload
            else:
                text = payload if isinstance(payload, str) else json.dumps(payload)
                opcode, data = 0x1, text.encode()
        header = bytearray([0x80 | opcode])
        if len(data) < 126:
            header.append(len(data))
        else:
            header.append(126)
            header += struct.pack(">H", len(data))
        conn.sendall(bytes(header) + data)

    def _receive_frame(self, conn):
        buffer = b""

        def read_exact(count):
            nonlocal buffer
            while len(buffer) < count:
                chunk = conn.recv(4096)
                if not chunk:
                    raise OSError("client closed")
                buffer += chunk
            data, buffer = buffer[:count], buffer[count:]
            return data

        while True:
            try:
                header = read_exact(2)
            except (TimeoutError, OSError):
                return None
            first, second = header
            opcode = first & 0x0F
            length = second & 0x7F
            if not second & 0x80:
                raise OSError("client frame not masked")
            if length == 126:
                length = struct.unpack(">H", read_exact(2))[0]
            elif length == 127:
                length = struct.unpack(">Q", read_exact(8))[0]
            mask = read_exact(4)
            payload = read_exact(length)
            if opcode in (9, 10):  # control frames: skip and keep reading
                continue
            if opcode not in (1, 2):
                raise OSError("expected a data frame")
            text = bytes(b ^ mask[index % 4] for index, b in enumerate(payload))
            return text


@pytest.fixture
def ws_server_factory():
    """Start a ProbeServer per test and join its thread afterwards."""
    servers = []

    def start(**kwargs):
        server = ProbeServer(**kwargs).start()
        servers.append(server)
        return server

    yield start
    for server in servers:
        server.join()


def build_stats_safetensors(entries):
    """Build minimal valid safetensors bytes holding float stats.

    Each entry maps ``feature.stat`` to a flat float sequence (stored as a
    1-D F32 tensor) or to a dict with ``shape``, ``values`` or raw ``data``,
    and ``dtype`` (``F16``/``F32``/``F64``/``BF16``).
    """
    formats = {"F16": "e", "F32": "f", "F64": "d"}
    header = {}
    body = b""
    offset = 0
    for key, spec in entries.items():
        if isinstance(spec, dict):
            shape = spec["shape"]
            dtype = spec.get("dtype", "F32")
            data = (
                spec["data"]
                if "data" in spec
                else struct.pack(
                    f"<{len(spec['values'])}{formats.get(dtype, 'f')}",
                    *spec["values"],
                )
            )
        else:
            shape, dtype, data = (
                [len(spec)],
                "F32",
                struct.pack(f"<{len(spec)}f", *spec),
            )
        header[key] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(data)],
        }
        offset += len(data)
        body += data
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    return struct.pack("<Q", len(encoded)) + encoded + body


@pytest.fixture
def hub_repos(tmp_path, monkeypatch):
    import huggingface_hub as hub
    from huggingface_hub import constants

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    repositories = {}
    requests = []

    def repo_info(_self, repo_id, *, repo_type, revision):
        commit = repositories[repo_type, repo_id][0]
        assert revision in (None, "release", commit)
        return type("Repo", (), {"sha": commit})()

    def list_repo_tree(_self, repo_id, *, repo_type, revision, recursive):
        pin, files = repositories[repo_type, repo_id]
        assert revision == pin and recursive
        for name, value in files.items():
            yield hub.RepoFile(
                path=name, size=10**10 if value is None else len(value), oid="a" * 40
            )

    def download(repo_id, filename, *, repo_type, revision, local_files_only, **_):
        pin, files = repositories[repo_type, repo_id]
        assert pin == revision
        requests.append(filename)
        path = tmp_path / "downloads" / repo_type / repo_id / filename
        if not local_files_only:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(files[filename])  # Fails if a payload is requested.
        return str(path)

    monkeypatch.setattr(hub.HfApi, "repo_info", repo_info)
    monkeypatch.setattr(hub.HfApi, "list_repo_tree", list_repo_tree)
    monkeypatch.setattr(hub, "hf_hub_download", download)
    return repositories, requests


@pytest.fixture
def hf_snapshot(tmp_path):
    """Build a standard Hugging Face cache snapshot with links into its blobs.

    ``files`` maps published snapshot paths to content ``bytes`` (written to
    a blob and linked) or to an explicit link target string (dangling,
    escaping, looping, or otherwise hand-built links).
    """

    def build(
        files,
        *,
        prefix="models",
        repo="org--pi05",
        revision="0123456789abcdef0123456789abcdef01234567",
    ):
        repo_dir = tmp_path / "hub" / f"{prefix}--{repo}"
        blobs = repo_dir / "blobs"
        snapshot = repo_dir / "snapshots" / revision
        blobs.mkdir(parents=True)
        snapshot.mkdir(parents=True)
        (repo_dir / "refs").mkdir()
        for name, payload in files.items():
            link = snapshot / name
            link.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(payload, bytes):
                digest = sha256(payload).hexdigest()
                (blobs / digest).write_bytes(payload)
                payload = os.path.relpath(blobs / digest, start=link.parent)
            link.symlink_to(payload)
        return snapshot

    return build
