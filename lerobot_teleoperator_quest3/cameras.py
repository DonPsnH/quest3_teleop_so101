"""Non-blocking bridge from LeRobot / LeLab robot cameras to the Quest 3 AR workspace."""

from __future__ import annotations

import gc
import io
import logging
import threading
import time
from typing import Any, Callable

import numpy as np

logger = logging.getLogger(__name__)


def _encode_jpeg(frame: np.ndarray, max_height: int = 240, quality: int = 70) -> bytes | None:
    """Resize an RGB numpy image and encode it to JPEG bytes."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3:
        return None

    h, w = frame.shape[:2]
    if h <= 0 or w <= 0:
        return None

    try:
        import cv2

        img = frame
        if h > max_height:
            new_w = max(1, int(round(w * (max_height / float(h)))))
            img = cv2.resize(img, (new_w, max_height), interpolation=cv2.INTER_AREA)
        # LeRobot cameras yield RGB; OpenCV expects BGR for JPEG encoding.
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        return bytes(buf) if ok else None
    except Exception:
        pass

    try:
        from PIL import Image

        pil_img = Image.fromarray(frame)
        if h > max_height:
            new_w = max(1, int(round(w * (max_height / float(h)))))
            pil_img = pil_img.resize((new_w, max_height))
        out = io.BytesIO()
        pil_img.save(out, format="JPEG", quality=int(quality))
        return out.getvalue()
    except Exception:
        return None


def _collect_cameras_from_robot(robot: Any) -> dict[str, Any]:
    """Extract all cameras from a single-arm or bimanual LeRobot Robot instance."""
    found: dict[str, Any] = {}
    direct = getattr(robot, "cameras", None)
    if isinstance(direct, dict):
        for name, cam in direct.items():
            found[str(name)] = cam

    for prefix, attr in (("left", "left_arm"), ("right", "right_arm")):
        sub = getattr(robot, attr, None)
        sub_cams = getattr(sub, "cameras", None) if sub is not None else None
        if isinstance(sub_cams, dict):
            for name, cam in sub_cams.items():
                key = f"{prefix}_{name}" if str(name) in found else str(name)
                found[key] = cam
    return found


class RobotCameraBridge:
    """Discovers LeRobot/LeLab robot cameras and streams latest frames to AR without blocking."""

    def __init__(
        self,
        on_jpeg: Callable[[str, bytes], None],
        *,
        fps: float = 20.0,
        max_height: int = 240,
        jpeg_quality: int = 70,
    ):
        self._on_jpeg = on_jpeg
        self._fps = max(1.0, float(fps))
        self._max_height = int(max_height)
        self._jpeg_quality = int(jpeg_quality)

        self._lock = threading.Lock()
        self._explicit_robots: list[Any] = []
        self._explicit_cameras: dict[str, Any] = {}
        self._disabled_cameras: set[str] = set()
        self._discovered_robots: list[Any] = []
        self._discovered_cameras: dict[str, Any] = {}
        self._obs_lock = threading.Lock()
        self._latest_obs: dict[str, dict[str, float]] = {}
        self._obs_hz: dict[str, float] = {}
        self._last_obs_ts: dict[str, float] = {}
        self._suppress_send_action = False

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._warned_errors: set[str] = set()

    def attach_robot(self, robot: Any) -> None:
        """Explicitly attach a LeRobot / LeLab follower Robot instance."""
        with self._lock:
            if robot not in self._explicit_robots:
                self._explicit_robots.append(robot)
        self._install_obs_tap(robot)

    def attach_cameras(self, cameras: dict[str, Any]) -> None:
        """Explicitly attach a mapping of ``{camera_name: Camera}``."""
        with self._lock:
            self._explicit_cameras.update(cameras)

    def set_camera_enabled(self, name: str, enabled: bool) -> None:
        with self._lock:
            if enabled:
                self._disabled_cameras.discard(name)
            else:
                self._disabled_cameras.add(name)

    def get_devices_snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of connected robots and cameras for the AR dock."""
        with self._lock:
            robots = list(self._explicit_robots) + [
                r for r in self._discovered_robots if r not in self._explicit_robots
            ]
            cams = dict(self._discovered_cameras)
            cams.update(self._explicit_cameras)
            disabled = set(self._disabled_cameras)

        robot_list = []
        for idx, r in enumerate(robots):
            cfg = getattr(r, "config", None)
            robot_list.append(
                {
                    "id": str(getattr(r, "id", None) or f"robot_{idx}"),
                    "name": str(getattr(r, "name", r.__class__.__name__)),
                    "port": str(getattr(cfg, "port", "")) if cfg is not None else "",
                    "connected": bool(getattr(r, "is_connected", False)),
                }
            )

        cam_list = []
        for name, cam in cams.items():
            cam_list.append(
                {
                    "name": name,
                    "connected": bool(getattr(cam, "is_connected", True)),
                    "enabled": name not in disabled,
                }
            )

        return {"robots": robot_list, "cameras": cam_list}

    def get_latest_robot_telemetry(self) -> dict[str, Any]:
        """Return the latest non-blocking follower joint observations and loop Hz."""
        with self._obs_lock:
            return {
                "joints": dict(self._latest_obs),
                "hz": dict(self._obs_hz),
            }

    def get_robot_calibrations(self) -> dict[str, dict[str, tuple[float, float]]]:
        """Return ``{prefix: {joint: (range_min, range_max)}}`` from attached/discovered follower robots."""
        with self._lock:
            robots = list(self._explicit_robots) + [
                r for r in self._discovered_robots if r not in self._explicit_robots
            ]
        out: dict[str, dict[str, tuple[float, float]]] = {}
        for r in robots:
            for prefix, obj in (
                ("", r),
                ("left_", getattr(r, "left_arm", None)),
                ("right_", getattr(r, "right_arm", None)),
            ):
                cal = getattr(obj, "calibration", None) if obj is not None else None
                if not isinstance(cal, dict) or not cal:
                    continue
                parsed: dict[str, tuple[float, float]] = {}
                for j_name, mc in cal.items():
                    r_min = getattr(mc, "range_min", None)
                    r_max = getattr(mc, "range_max", None)
                    if r_min is not None and r_max is not None and float(r_max) > float(r_min):
                        parsed[str(j_name)] = (float(r_min), float(r_max))
                if parsed:
                    out[prefix] = parsed
        return out

    def set_suppress_send_action(self, suppress: bool) -> None:
        """When True, tapped robot.send_action() becomes a no-op so relaxed STS3215 motors stay limp."""
        self._suppress_send_action = bool(suppress)

    def _install_obs_tap(self, robot: Any) -> None:
        """Wrap ``robot.get_observation`` and ``robot.send_action`` once without extra bus I/O."""
        if getattr(robot, "_quest3_obs_hooked", False):
            return
        orig_get_obs = getattr(robot, "get_observation", None)
        if not callable(orig_get_obs):
            return

        robot_key = str(getattr(robot, "id", None) or getattr(robot, "name", "robot"))

        def tapped_get_observation(*args: Any, **kwargs: Any) -> Any:
            obs = orig_get_obs(*args, **kwargs)
            if isinstance(obs, dict):
                scalars: dict[str, float] = {}
                for k, v in obs.items():
                    if isinstance(v, (int, float, np.floating, np.integer)):
                        scalars[str(k)] = float(v)
                now = time.monotonic()
                with self._obs_lock:
                    prev = self._last_obs_ts.get(robot_key)
                    if prev is not None and now > prev:
                        inst_hz = 1.0 / (now - prev)
                        old_hz = self._obs_hz.get(robot_key, inst_hz)
                        self._obs_hz[robot_key] = 0.85 * old_hz + 0.15 * inst_hz
                    self._last_obs_ts[robot_key] = now
                    self._latest_obs[robot_key] = scalars
            return obs

        orig_send_action = getattr(robot, "send_action", None)

        def tapped_send_action(action: Any, *args: Any, **kwargs: Any) -> Any:
            if self._suppress_send_action:
                return action
            return orig_send_action(action, *args, **kwargs)

        try:
            setattr(robot, "get_observation", tapped_get_observation)
            if callable(orig_send_action):
                setattr(robot, "send_action", tapped_send_action)
            setattr(robot, "_quest3_obs_hooked", True)
        except Exception:
            pass

    def start(self) -> None:
        self.discover_now()
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="quest3-camera-bridge", daemon=True)
        self._thread.start()

    def discover_now(self) -> None:
        """Synchronously discover active LeRobot Robot instances and install observation taps."""
        robots, cams = self._discover_active_robots()
        if robots:
            with self._lock:
                self._discovered_robots = robots
                self._discovered_cameras = cams

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _discover_active_robots(self) -> tuple[list[Any], dict[str, Any]]:
        robots: list[Any] = []
        cams: dict[str, Any] = {}
        try:
            from lerobot.robots.robot import Robot as BaseRobot

            for obj in gc.get_objects():
                try:
                    if isinstance(obj, BaseRobot):
                        robots.append(obj)
                        cams.update(_collect_cameras_from_robot(obj))
                        self._install_obs_tap(obj)
                except Exception:
                    continue
        except Exception:
            pass
        return robots, cams

    def _run(self) -> None:
        period = 1.0 / self._fps
        last_scan = 0.0
        last_raw_by_cam: dict[str, Any] = {}

        while not self._stop.is_set():
            now = time.monotonic()
            with self._lock:
                has_robots = bool(self._explicit_robots or self._discovered_robots)
            # Only scan gc.get_objects() while no robot is discovered yet (avoids periodic GIL stalls)
            if not has_robots and (now - last_scan >= 2.0):
                last_scan = now
                robots, cams = self._discover_active_robots()
                if robots:
                    with self._lock:
                        self._discovered_robots = robots
                        self._discovered_cameras = cams

            with self._lock:
                all_cams: dict[str, Any] = {}
                for r in self._discovered_robots:
                    all_cams.update(_collect_cameras_from_robot(r))
                for r in self._explicit_robots:
                    all_cams.update(_collect_cameras_from_robot(r))
                all_cams.update(self._explicit_cameras)
                self._discovered_cameras = dict(all_cams)
                disabled = set(self._disabled_cameras)

            for name, cam in all_cams.items():
                if name in disabled:
                    continue
                try:
                    if not getattr(cam, "is_connected", True):
                        continue
                    cam_thread = getattr(cam, "thread", None)
                    if cam_thread is not None and not cam_thread.is_alive():
                        continue
                    if hasattr(cam, "read_latest"):
                        raw = cam.read_latest(max_age_ms=500)
                    elif hasattr(cam, "async_read"):
                        raw = cam.async_read(timeout_ms=50)
                    else:
                        continue
                    if raw is None or raw is last_raw_by_cam.get(name):
                        continue
                    last_raw_by_cam[name] = raw
                    jpeg = _encode_jpeg(raw, max_height=self._max_height, quality=self._jpeg_quality)
                    if jpeg:
                        self._on_jpeg(name, jpeg)
                except Exception as exc:
                    if name not in self._warned_errors:
                        self._warned_errors.add(name)
                        logger.warning("Quest3 camera bridge error on '%s': %r", name, exc)

            self._stop.wait(timeout=period)
