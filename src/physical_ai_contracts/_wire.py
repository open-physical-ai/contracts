"""Minimal WebSocket transport for the client-side policy probe (RFC 6455 subset).

Text frames only, no fragmentation, no compression: enough for the pinned
OpenPI-style policy protocol over a single short-lived connection. Kept in
its own module and imported only by the probe path, so the offline core
stays transport-free.
"""

import base64
import hashlib
import os
import socket
import struct

_GUID = "258EAFA5-F714-425D-83AB-DC54DB16A5E5"
_MAX_HANDSHAKE = 64 * 1024
_MAX_MESSAGE = 16 * 1024 * 1024


class WireError(Exception):
    """A transport-level failure: refused, closed, or malformed."""


def validate_endpoint(url):
    """Raise ValueError unless the URL is a usable ws:// endpoint."""
    _parse_url(url)


class WireResponse(Exception):
    """The server answered the upgrade request with an HTTP status."""

    def __init__(self, status: int, reason: str):
        super().__init__(f"HTTP {status} {reason}")
        self.status = status
        self.reason = reason


def _parse_url(url):
    if not isinstance(url, str) or not url.startswith("ws://"):
        raise ValueError("Expected a ws:// endpoint URL.")
    rest = url[len("ws://") :]
    host, _, path = rest.partition("/")
    if ":" in host:
        host, _, port = host.partition(":")
        if not port.isdigit():
            raise ValueError("Expected a numeric port in the endpoint URL.")
        port = int(port)
        if not 1 <= port <= 65535:
            raise ValueError("The endpoint port is out of range.")
    else:
        port = 80
    if not host:
        raise ValueError("Expected a host in the endpoint URL.")
    if "#" in path or "?" in path:
        raise ValueError("The endpoint URL must not carry a query or fragment.")
    return host, port, "/" + path if path else "/"


class WireConnection:
    """One upgraded WebSocket connection carrying small text frames."""

    def __init__(self, sock, preloaded=b""):
        self._sock = sock
        self._buffer = preloaded

    @classmethod
    def connect(cls, url, *, timeout):
        host, port, path = _parse_url(url)
        try:
            sock = socket.create_connection((host, port), timeout=timeout)
        except OSError as exc:
            raise WireError(f"could not connect to {host}:{port}: {exc}") from exc
        sock.settimeout(timeout)
        key = base64.b64encode(os.urandom(16)).decode()
        request = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            "\r\n"
        )
        try:
            sock.sendall(request.encode())
            response = b""
            while b"\r\n\r\n" not in response:
                chunk = sock.recv(4096)
                if not chunk:
                    raise WireError("connection closed during the upgrade handshake")
                response += chunk
                if len(response) > _MAX_HANDSHAKE:
                    raise WireError("upgrade handshake exceeds the size bound")
            head, _, preloaded = response.partition(b"\r\n\r\n")
            lines = head.split(b"\r\n")
            parts = lines[0].split(b" ", 2)
            if len(parts) < 2 or not parts[1].isdigit():
                raise WireError("malformed upgrade response status line")
            status = int(parts[1])
            if status != 101:
                reason = parts[2].decode("utf-8", "replace") if len(parts) > 2 else ""
                raise WireResponse(status, reason)
            accept = None
            for line in lines[1:]:
                name, _, value = line.partition(b":")
                if name.strip().lower() == b"sec-websocket-accept":
                    accept = value.strip().decode("ascii", "replace")
            expected = base64.b64encode(
                hashlib.sha1((key + _GUID).encode()).digest()
            ).decode()
            if accept != expected:
                raise WireError("server accepted with a bad Sec-WebSocket-Accept")
            return cls(sock, preloaded)
        except (OSError, WireError, WireResponse):
            sock.close()
            raise

    def send_text(self, payload: str) -> None:
        self._send_frame(0x1, payload.encode())

    def send_bytes(self, payload: bytes) -> None:
        self._send_frame(0x2, payload)

    def _send_frame(self, first_opcode: int, data: bytes) -> None:
        mask = os.urandom(4)
        masked = bytes(byte ^ mask[index % 4] for index, byte in enumerate(data))
        header = bytearray([0x80 | first_opcode])
        length = len(data)
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header += struct.pack(">H", length)
        else:
            header.append(0x80 | 127)
            header += struct.pack(">Q", length)
        header += mask
        try:
            self._sock.sendall(bytes(header) + masked)
        except OSError as exc:
            raise WireError(f"send failed: {exc}") from exc

    def receive_text(self) -> str:
        opcode, payload = self._receive_frame()
        while opcode in (9, 10):  # pings are answered in _receive_frame
            opcode, payload = self._receive_frame()
        if opcode == 8:
            raise WireError("peer closed the connection")
        if opcode != 1:
            raise WireError(f"unexpected frame opcode {opcode}")
        try:
            return payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise WireError(f"non-UTF-8 text frame: {exc}") from exc

    def receive_bytes(self) -> bytes:
        opcode, payload = self._receive_frame()
        while opcode in (9, 10):
            opcode, payload = self._receive_frame()
        if opcode == 8:
            raise WireError("peer closed the connection")
        if opcode != 2:
            raise WireError(f"unexpected frame opcode {opcode}")
        return payload

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass

    def _receive_frame(self):
        header = self._read_exact(2)
        first, second = header
        if first & 0x70:  # RSV bits: no extensions negotiated
            raise WireError("peer sent an unsupported frame extension")
        if not first & 0x80:  # fragmentation is out of scope: refuse it loudly
            raise WireError("peer sent a fragmented frame")
        opcode = first & 0x0F
        if opcode == 0:
            raise WireError("peer sent an unexpected continuation frame")
        if second & 0x80:  # server-to-client frames are unmasked
            raise WireError("peer sent a masked frame")
        length = second & 0x7F
        if length == 126:
            length = struct.unpack(">H", self._read_exact(2))[0]
        elif length == 127:
            length = struct.unpack(">Q", self._read_exact(8))[0]
        if length > _MAX_MESSAGE:
            raise WireError("frame exceeds the message size bound")
        payload = self._read_exact(length)
        if opcode == 9:  # ping -> pong
            self._send_pong(payload)
        return opcode, payload

    def _send_pong(self, payload):
        payload = payload[:125]  # control frames are bounded by the RFC
        mask = os.urandom(4)
        masked = bytes(b ^ mask[index % 4] for index, b in enumerate(payload))
        try:
            self._sock.sendall(bytes([0x8A, 0x80 | len(payload)]) + mask + masked)
        except OSError:
            pass

    def _read_exact(self, count):
        while len(self._buffer) < count:
            try:
                chunk = self._sock.recv(4096)
            except TimeoutError as exc:
                raise WireError("timed out waiting for a frame") from exc
            except OSError as exc:
                raise WireError(f"receive failed: {exc}") from exc
            if not chunk:
                raise WireError("connection closed mid-frame")
            self._buffer += chunk
        data, self._buffer = self._buffer[:count], self._buffer[count:]
        return data
