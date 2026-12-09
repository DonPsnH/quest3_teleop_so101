"""Zero-dependency single-port HTTPS + WSS server for Quest 3 WebXR teleop & AR camera streaming."""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass, field
import hashlib
import json
import logging
from pathlib import Path
import socket
import ssl
import struct
import threading
import time
from typing import Any, Callable

logger = logging.getLogger(__name__)

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_WEB_DIR = Path(__file__).resolve().parent / "web"


@dataclass
class ControllerFrame:
    """Latest Quest 3 controller state received from WebXR."""

    hand: str = "right"
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)  # x, y, z, w
    grip: float = 0.0
    trigger: float = 0.0
    button_a: bool = False
    button_b: bool = False
    thumbstick: tuple[float, float] = (0.0, 0.0)
    thumbstick_pressed: bool = False
    timestamp: float = 0.0


@dataclass
class HeadFrame:
    """Latest Quest 3 headset pose received from WebXR."""

    pos: tuple[float, float, float] = (0.0, 1.4, 0.0)
    quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    yaw: float = 0.0  # Horizontal heading atan2(-fwd_x, -fwd_z)
    timestamp: float = 0.0


@dataclass
class _SharedState:
    lock: threading.Lock = field(default_factory=threading.Lock)
    frames: dict[str, ControllerFrame] = field(default_factory=dict)
    head: HeadFrame | None = None
    client_count: int = 0
    packets_rx: int = 0


def _detect_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return str(s.getsockname()[0])
    except OSError:
        return "127.0.0.1"


def _encode_ws_frame(payload: bytes, opcode: int = 0x1) -> bytes:
    """Encode an unmasked server-to-client RFC 6455 WebSocket frame."""
    header = bytearray([0x80 | (opcode & 0x0F)])
    length = len(payload)
    if length < 126:
        header.append(length)
    elif length < 65536:
        header.append(126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(127)
        header.extend(struct.pack("!Q", length))
    return bytes(header) + payload


async def _read_ws_frame(reader: asyncio.StreamReader) -> tuple[int, bytes] | None:
    """Read a single RFC 6455 WebSocket frame; returns None on clean EOF."""
    try:
        head = await reader.readexactly(2)
    except (asyncio.IncompleteReadError, ConnectionError, OSError):
        return None

    opcode = head[0] & 0x0F
    masked = (head[1] & 0x80) != 0
    length = head[1] & 0x7F

    try:
        if length == 126:
            length = struct.unpack("!H", await reader.readexactly(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", await reader.readexactly(8))[0]
        mask_key = await reader.readexactly(4) if masked else b""
        payload = await reader.readexactly(length)
    except (asyncio.IncompleteReadError, ConnectionError, OSError):
        return None

    if masked:
        payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))

    return opcode, payload


class Quest3WebXRServer:
    """Background asyncio server serving the WebXR AR workspace (HTTPS) and stream (WSS) on one port."""

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 8443,
        cert_file: str | Path | None = "cert.pem",
        key_file: str | Path | None = "key.pem",
        on_command: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
        get_state: Callable[[], dict[str, Any]] | None = None,
        get_robot_model: Callable[[], dict[str, Any]] | None = None,
        resolve_asset: Callable[[str], Path | None] | None = None,
    ):
        self.host = host
        self.port = port
        self.cert_file = Path(cert_file) if cert_file else None
        self.key_file = Path(key_file) if key_file else None
        self._on_command = on_command
        self._get_state = get_state
        self._get_robot_model = get_robot_model
        self._resolve_asset = resolve_asset

        self._state = _SharedState()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._server: asyncio.AbstractServer | None = None
        self._clients: set[asyncio.StreamWriter] = set()
        self._ready = threading.Event()
        self._start_error: Exception | None = None
        self._use_tls = False

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def url(self) -> str:
        scheme = "https" if self._use_tls else "http"
        ip = _detect_lan_ip() if self.host in ("0.0.0.0", "") else self.host
        return f"{scheme}://{ip}:{self.port}"

    @property
    def client_count(self) -> int:
        with self._state.lock:
            return self._state.client_count

    def get_latest_frame(self, hand: str = "right") -> ControllerFrame | None:
        with self._state.lock:
            return self._state.frames.get(hand)

    def get_latest_frames(self) -> dict[str, ControllerFrame]:
        with self._state.lock:
            return dict(self._state.frames)

    def get_latest_head(self) -> HeadFrame | None:
        with self._state.lock:
            return self._state.head

    def start(self, timeout: float = 5.0) -> None:
        if self.is_running:
            return
        self._ready.clear()
        self._start_error = None
        self._thread = threading.Thread(target=self._run_loop, name="quest3-webxr-server", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=timeout):
            raise TimeoutError("Timed out waiting for Quest 3 WebXR server to start.")
        if self._start_error is not None:
            raise self._start_error

    def stop(self) -> None:
        loop = self._loop
        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        self._loop = None
        self._server = None

    def broadcast_json(self, message: dict[str, Any]) -> None:
        """Send a JSON message (state, calibration, haptic pulse) to all connected clients."""
        loop = self._loop
        if loop is None or not loop.is_running() or self.client_count == 0:
            return
        frame = _encode_ws_frame(json.dumps(message).encode("utf-8"), opcode=0x1)
        loop.call_soon_threadsafe(self._broadcast_bytes_in_loop, frame)

    def broadcast_camera_jpeg(self, camera_name: str, jpeg_bytes: bytes) -> None:
        """Send a low-latency binary camera frame: [uint16 name_len][name_utf8][jpeg_bytes]."""
        loop = self._loop
        if loop is None or not loop.is_running() or self.client_count == 0:
            return
        name_b = camera_name.encode("utf-8")
        payload = struct.pack("!H", len(name_b)) + name_b + jpeg_bytes
        frame = _encode_ws_frame(payload, opcode=0x2)
        loop.call_soon_threadsafe(self._broadcast_bytes_in_loop, frame)

    def _broadcast_bytes_in_loop(self, frame: bytes) -> None:
        dead: list[asyncio.StreamWriter] = []
        for writer in self._clients:
            try:
                # Drop camera/telemetry writes if client transport buffer is backed up
                transport = writer.transport
                if transport is not None and transport.get_write_buffer_size() > 256 * 1024:
                    continue
                writer.write(frame)
            except OSError:
                dead.append(writer)
        for writer in dead:
            self._clients.discard(writer)

    def _build_ssl_context(self) -> ssl.SSLContext | None:
        if self.cert_file and self.key_file and self.cert_file.is_file() and self.key_file.is_file():
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(certfile=str(self.cert_file), keyfile=str(self.key_file))
            self._use_tls = True
            return ctx
        logger.warning(
            "TLS cert/key not found (%s, %s). Falling back to plain HTTP/WS (WebXR on Quest requires HTTPS).",
            self.cert_file,
            self.key_file,
        )
        self._use_tls = False
        return None

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            ssl_ctx = self._build_ssl_context()
            self._server = loop.run_until_complete(
                asyncio.start_server(self._handle_client, host=self.host, port=self.port, ssl=ssl_ctx)
            )
        except Exception as exc:
            self._start_error = exc
            self._ready.set()
            loop.close()
            return

        self._ready.set()
        try:
            loop.run_forever()
        finally:
            if self._server is not None:
                self._server.close()
                loop.run_until_complete(self._server.wait_closed())
            for writer in list(self._clients):
                writer.close()
            self._clients.clear()
            loop.close()

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            raw_head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=10.0)
        except (asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError, ConnectionError, OSError):
            writer.close()
            return

        lines = raw_head.decode("latin-1", errors="replace").split("\r\n")
        if not lines or " " not in lines[0]:
            writer.close()
            return

        method, path, *_ = lines[0].split(" ")
        headers: dict[str, str] = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        if headers.get("upgrade", "").lower() == "websocket" and "sec-websocket-key" in headers:
            await self._handle_websocket(reader, writer, headers["sec-websocket-key"])
            return

        clean_path = path.split("?")[0]
        if method == "GET" and clean_path in ("/", "/index.html"):
            html = (_WEB_DIR / "index.html").read_bytes()
            await self._send_http(writer, 200, "text/html; charset=utf-8", html)
        elif method == "GET" and clean_path == "/api/robot_model":
            model = self._get_robot_model() if self._get_robot_model is not None else {}
            await self._send_http(writer, 200, "application/json", json.dumps(model).encode("utf-8"))
        elif method == "GET" and clean_path.startswith("/assets/") and self._resolve_asset is not None:
            rel = clean_path[len("/assets/") :]
            asset_path = self._resolve_asset(rel)
            if asset_path is not None and asset_path.is_file():
                ctype = "application/octet-stream"
                if asset_path.suffix.lower() == ".urdf" or asset_path.suffix.lower() == ".xml":
                    ctype = "application/xml"
                await self._send_http(writer, 200, ctype, asset_path.read_bytes(), cache_control="public, max-age=3600")
            else:
                await self._send_http(writer, 404, "text/plain; charset=utf-8", b"Asset Not Found")
        elif method == "GET" and clean_path == "/health":
            with self._state.lock:
                body_dict: dict[str, Any] = {
                    "ok": True,
                    "clients": self._state.client_count,
                    "packets_rx": self._state.packets_rx,
                }
            if self._get_state is not None:
                body_dict["state"] = self._get_state()
            await self._send_http(writer, 200, "application/json", json.dumps(body_dict).encode("utf-8"))
        else:
            await self._send_http(writer, 404, "text/plain; charset=utf-8", b"Not Found")

        writer.close()

    async def _send_http(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        content_type: str,
        body: bytes,
        cache_control: str = "no-store",
    ) -> None:
        reason = {200: "OK", 404: "Not Found"}.get(status, "OK")
        header = (
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: {content_type}\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Cache-Control: {cache_control}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("latin-1")
        writer.write(header + body)
        try:
            await writer.drain()
        except OSError:
            pass

    async def _handle_websocket(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, ws_key: str
    ) -> None:
        accept = base64.b64encode(hashlib.sha1((ws_key + _WS_GUID).encode("ascii")).digest()).decode("ascii")
        response = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
        ).encode("ascii")
        writer.write(response)
        await writer.drain()

        self._clients.add(writer)
        with self._state.lock:
            self._state.client_count = len(self._clients)

        if self._get_state is not None:
            init_msg = {"type": "state", **self._get_state()}
            writer.write(_encode_ws_frame(json.dumps(init_msg).encode("utf-8")))
            await writer.drain()

        try:
            while True:
                pkt = await _read_ws_frame(reader)
                if pkt is None:
                    break
                opcode, payload = pkt
                if opcode == 0x8:  # Close
                    writer.write(_encode_ws_frame(b"", opcode=0x8))
                    break
                if opcode == 0x9:  # Ping
                    writer.write(_encode_ws_frame(payload, opcode=0xA))
                    await writer.drain()
                    continue
                if opcode == 0x1:  # Text JSON
                    reply = self._ingest_payload(payload)
                    if reply is not None:
                        writer.write(_encode_ws_frame(json.dumps(reply).encode("utf-8")))
                        await writer.drain()
        finally:
            self._clients.discard(writer)
            with self._state.lock:
                self._state.client_count = len(self._clients)
            writer.close()

    def _ingest_payload(self, payload: bytes) -> dict[str, Any] | None:
        try:
            data = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None

        msg_type = data.get("type")
        now = time.monotonic()

        if msg_type == "xr_frame":
            head_data = data.get("head")
            controllers = data.get("controllers") or {}
            with self._state.lock:
                if isinstance(head_data, dict):
                    hp = head_data.get("pos", [0.0, 1.4, 0.0])
                    hq = head_data.get("quat", [0.0, 0.0, 0.0, 1.0])
                    self._state.head = HeadFrame(
                        pos=(float(hp[0]), float(hp[1]), float(hp[2])),
                        quat=(float(hq[0]), float(hq[1]), float(hq[2]), float(hq[3])),
                        yaw=float(head_data.get("yaw", 0.0)),
                        timestamp=now,
                    )
                for hand_key, c in controllers.items():
                    if hand_key not in ("left", "right") or not isinstance(c, dict):
                        continue
                    pos = c.get("pos")
                    quat = c.get("quat")
                    if not (isinstance(pos, list) and len(pos) == 3 and isinstance(quat, list) and len(quat) == 4):
                        continue
                    thumb = c.get("thumbstick", [0.0, 0.0])
                    self._state.frames[hand_key] = ControllerFrame(
                        hand=hand_key,
                        pos=(float(pos[0]), float(pos[1]), float(pos[2])),
                        quat=(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])),
                        grip=float(c.get("grip", 0.0)),
                        trigger=float(c.get("trigger", 0.0)),
                        button_a=bool(c.get("button_a", False)),
                        button_b=bool(c.get("button_b", False)),
                        thumbstick=(float(thumb[0]), float(thumb[1])) if len(thumb) >= 2 else (0.0, 0.0),
                        thumbstick_pressed=bool(c.get("thumbstick_pressed", False)),
                        timestamp=now,
                    )
                self._state.packets_rx += 1
            return None

        # Backwards-compatible single-controller message
        if msg_type == "controller":
            hand = str(data.get("hand", "right"))
            pos = data.get("pos")
            quat = data.get("quat")
            if hand in ("left", "right") and isinstance(pos, list) and len(pos) == 3 and isinstance(quat, list) and len(quat) == 4:
                thumb = data.get("thumbstick", [0.0, 0.0])
                frame = ControllerFrame(
                    hand=hand,
                    pos=(float(pos[0]), float(pos[1]), float(pos[2])),
                    quat=(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])),
                    grip=float(data.get("grip", 0.0)),
                    trigger=float(data.get("trigger", 0.0)),
                    button_a=bool(data.get("button_a", False)),
                    button_b=bool(data.get("button_b", False)),
                    thumbstick=(float(thumb[0]), float(thumb[1])) if len(thumb) >= 2 else (0.0, 0.0),
                    thumbstick_pressed=bool(data.get("thumbstick_pressed", False)),
                    timestamp=now,
                )
                with self._state.lock:
                    self._state.frames[hand] = frame
                    self._state.packets_rx += 1
            return None

        if msg_type == "command" and self._on_command is not None:
            return self._on_command(data)

        return None
