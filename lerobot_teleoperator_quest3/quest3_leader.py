"""LeRobot Teleoperator using Meta Quest 3 controller(s) with AR Digital Twin & Live Robot switching."""

from __future__ import annotations

from collections import deque
from datetime import datetime
import json
import logging
import math
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

from lerobot.lerobot_types import RobotAction
from lerobot.teleoperators.teleoperator import Teleoperator
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected

from .cameras import RobotCameraBridge
from .config_quest3_leader import Quest3LeaderConfig
from .ik import SerialArmIK, quat_xyzw_to_rotmat, vr_to_robot_basis_for_yaw
from .robot_model import HolisticRobotModel, load_holistic_robot_model
from .server import ControllerFrame, Quest3WebXRServer

logger = logging.getLogger(__name__)


class _ArmChannel:
    """Independent IK, clutch, digital-twin state, and safe physical-robot hold state for one arm."""

    def __init__(self, ik: SerialArmIK, q_home: np.ndarray, invert_gripper: bool, g_min: float, g_max: float):
        self.ik = ik
        self.q_home = q_home.copy()
        self.q_target = q_home.copy()
        self.q_filtered = q_home.copy()  # Live digital twin joint angles (rad)
        self.q_robot_cmd = q_home.copy()  # Safe output sent to physical follower arm (rad)

        init_g = g_max if invert_gripper else g_min
        self.gripper_pos = init_g
        self.gripper_robot_cmd = init_g

        self.clutch_engaged = False
        self.prev_button_a = False
        self.prev_button_b = False
        self.ctrl_anchor_pos = np.zeros(3, dtype=np.float64)
        self.ctrl_anchor_rot = np.eye(3, dtype=np.float64)
        self.robot_anchor_pos, self.robot_anchor_rot = ik.fk(q_home)

    def reset_clutch(self) -> None:
        self.clutch_engaged = False

    def go_home(self) -> None:
        self.q_target = self.q_home.copy()
        self.clutch_engaged = False


class Quest3Leader(Teleoperator):
    """Virtual leader arm driven by Meta Quest 3 controller(s) over WebXR + WebSocket.

    Supports:
    - Single-arm (``mode="single"``) & Bimanual (``mode="bimanual"``) control
    - **Digital Twin Only** (``control_target="twin"``) vs **Live Robot** (``control_target="robot"``)
      live switching inside AR (physical arm holds safely in Twin-Only mode and glides smoothly on switch)
    - Holistic URDF model loading (all links, STL/primitive meshes, materials, inertials, limits, transmissions)
    - In-AR "Look-Forward" heading calibration & movable LeRobot/LeLab camera screens
    """

    config_class = Quest3LeaderConfig
    name = "quest3_leader"

    def __init__(self, config: Quest3LeaderConfig):
        super().__init__(config)
        self.config = config

        urdf_path = config.resolved_urdf_path()
        self._robot_model: HolisticRobotModel = load_holistic_robot_model(urdf_path)
        self._gripper_urdf_limits = self._extract_gripper_limits(self._robot_model)
        self.ik = SerialArmIK.from_urdf(
            urdf_path=urdf_path,
            base_link=config.base_link,
            tip_link=config.tip_link,
        )
        self._joint_names = tuple(self.ik.joint_names)

        home = np.zeros(self.ik.n_dof, dtype=np.float64)
        n_copy = min(len(config.home_joints_rad), self.ik.n_dof)
        home[:n_copy] = config.home_joints_rad[:n_copy]
        self._q_home = np.clip(home, self.ik.lower, self.ik.upper)

        self._lock = threading.Lock()
        self._mode = "bimanual" if config.mode == "bimanual" else "single"
        self._hand = "left" if config.hand == "left" else "right"
        self._swap_bimanual = bool(config.swap_bimanual_hands)
        self._control_target = "robot" if config.control_target == "robot" else "twin"
        self._show_twin = bool(config.show_digital_twin)
        self._show_telemetry = True
        self._position_scale = float(config.position_scale)
        self._orientation_weight = float(config.orientation_weight)
        self._orientation_enabled = self._orientation_weight > 0.0
        self._invert_gripper = bool(config.invert_gripper)
        self._paused = False
        self._head_yaw_rad = float(config.head_yaw_offset_rad)
        self._basis = vr_to_robot_basis_for_yaw(self._head_yaw_rad)
        self._ar_calibrated = False
        self._layout: dict[str, Any] = {}
        self._last_twin_broadcast = 0.0
        self._twin_hold_action: dict[str, float] | None = None
        self._did_first_discover = False
        self._shutdown_requested = False
        self._telemetry_history: deque[dict[str, Any]] = deque(maxlen=300)
        self._last_saved_telemetry: str = ""
        self._auto_offsets: dict[str, dict[str, float]] = {}
        self._custom_offsets: dict[str, float] = {}
        self._logged_auto_offsets = False
        self._torque_relaxed = False

        self._layout_path = (
            Path(config.layout_file).expanduser()
            if config.layout_file
            else self.calibration_dir / f"{self.id or 'default'}_ar_layout.json"
        )
        self._load_ar_layout()

        self._channels: dict[str, _ArmChannel] = {
            "left": _ArmChannel(
                self.ik, self._q_home, self._invert_gripper, config.gripper_min, config.gripper_max
            ),
            "right": _ArmChannel(
                self.ik, self._q_home, self._invert_gripper, config.gripper_min, config.gripper_max
            ),
        }

        self._server = Quest3WebXRServer(
            host=config.host,
            port=config.port,
            cert_file=config.cert_file,
            key_file=config.key_file,
            on_command=self._handle_ar_command,
            get_state=self._build_state_payload,
            get_robot_model=self.get_robot_model_dict,
            resolve_asset=self._resolve_model_asset,
        )
        self._camera_bridge = RobotCameraBridge(
            on_jpeg=self._server.broadcast_camera_jpeg,
            fps=config.camera_fps,
            max_height=config.camera_max_height,
            jpeg_quality=config.camera_jpeg_quality,
        )
        self._connected = False

    def _extract_gripper_limits(self, model: HolisticRobotModel) -> tuple[float, float]:
        for j in model.model_dict.get("joints", []):
            if j.get("name") == self.config.gripper_joint and j.get("limit"):
                return float(j["limit"]["lower"]), float(j["limit"]["upper"])
        return (-0.174533, 1.74533)

    def get_robot_model_dict(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._robot_model.model_dict)

    def _resolve_model_asset(self, rel_path: str) -> Path | None:
        with self._lock:
            return self._robot_model.resolve_asset(rel_path)

    def load_robot_model(self, urdf_path: str | Path, base_link: str | None = None, tip_link: str | None = None) -> None:
        """Hot-load a new holistic URDF robot model for IK and the AR digital twin."""
        model = load_holistic_robot_model(urdf_path)
        ik = SerialArmIK.from_urdf(
            urdf_path=urdf_path,
            base_link=base_link or self.config.base_link,
            tip_link=tip_link or self.config.tip_link,
        )
        home = np.zeros(ik.n_dof, dtype=np.float64)
        n_copy = min(len(self.config.home_joints_rad), ik.n_dof)
        home[:n_copy] = self.config.home_joints_rad[:n_copy]
        home = np.clip(home, ik.lower, ik.upper)

        with self._lock:
            self._robot_model = model
            self._gripper_urdf_limits = self._extract_gripper_limits(model)
            self.ik = ik
            self._joint_names = tuple(ik.joint_names)
            self._q_home = home
            self._channels = {
                "left": _ArmChannel(ik, home, self._invert_gripper, self.config.gripper_min, self.config.gripper_max),
                "right": _ArmChannel(ik, home, self._invert_gripper, self.config.gripper_min, self.config.gripper_max),
            }
        self._server.broadcast_json({"type": "robot_model_updated", "name": model.model_dict.get("name", "")})
        self._broadcast_state()

    def attach_robot(self, robot: Any) -> None:
        """Explicitly attach a LeRobot / LeLab follower Robot so its cameras stream into AR."""
        self._camera_bridge.attach_robot(robot)
        self._broadcast_state()

    def attach_cameras(self, cameras: dict[str, Any]) -> None:
        """Explicitly attach a dict of LeRobot Camera objects to stream into AR."""
        self._camera_bridge.attach_cameras(cameras)
        self._broadcast_state()

    @property
    def action_features(self) -> dict[str, type]:
        base = {f"{name}.pos": float for name in self._joint_names}
        base[f"{self.config.gripper_joint}.pos"] = float
        if self.config.mode == "bimanual":
            return {
                **{f"left_{k}": v for k, v in base.items()},
                **{f"right_{k}": v for k, v in base.items()},
            }
        return base

    @property
    def feedback_features(self) -> dict[str, type]:
        return {"haptic.intensity": float, "haptic.duration_ms": float}

    @property
    def is_connected(self) -> bool:
        return self._connected and self._server.is_running

    @property
    def is_calibrated(self) -> bool:
        return True

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        self._server.start()
        if self.config.stream_robot_cameras:
            self._camera_bridge.start()
        self._connected = True
        logger.info(
            "Quest3Leader listening at %s (mode=%s, hand=%s, target=%s)",
            self._server.url,
            self._mode,
            self._hand,
            self._control_target,
        )
        print(f"\n[Quest3Leader] Open in Meta Quest Browser: {self._server.url}")
        print(
            f"[Quest3Leader] Mode: {self._mode} | Hand: {self._hand} | Target: {self._control_target.upper()} "
            f"| Model: {self._robot_model.model_dict.get('name')}"
        )
        print("[Quest3Leader] Enter AR to calibrate front, test on Digital Twin, or switch to Live Robot.\n")

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def _load_ar_layout(self) -> None:
        if not self._layout_path.is_file():
            return
        try:
            data = json.loads(self._layout_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self._layout = data.get("panels", {}) if isinstance(data.get("panels"), dict) else {}
                if "head_yaw_rad" in data and self.config.head_yaw_offset_rad == 0.0:
                    self._head_yaw_rad = float(data["head_yaw_rad"])
                    self._basis = vr_to_robot_basis_for_yaw(self._head_yaw_rad)
                if isinstance(data.get("custom_offsets"), dict):
                    self._custom_offsets = {str(k): float(v) for k, v in data["custom_offsets"].items()}
        except Exception as exc:
            logger.debug("Could not load AR layout %s: %r", self._layout_path, exc)

    def _save_ar_layout(self) -> None:
        try:
            self._layout_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "head_yaw_rad": self._head_yaw_rad,
                "hand": self._hand,
                "mode": self._mode,
                "control_target": self._control_target,
                "position_scale": self._position_scale,
                "custom_offsets": self._custom_offsets,
                "panels": self._layout,
            }
            self._layout_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception as exc:
            logger.warning("Could not save AR layout to %s: %r", self._layout_path, exc)

    def _build_state_payload(self) -> dict[str, Any]:
        devices = self._camera_bridge.get_devices_snapshot()
        with self._lock:
            m = self._robot_model.model_dict
            return {
                "mode": self._mode,
                "config_mode": self.config.mode,
                "hand": self._hand,
                "swap_bimanual": self._swap_bimanual,
                "control_target": self._control_target,
                "show_twin": self._show_twin,
                "show_telemetry": self._show_telemetry,
                "torque_relaxed": self._torque_relaxed,
                "last_saved_telemetry": self._last_saved_telemetry,
                "head_yaw_rad": self._head_yaw_rad,
                "calibrated": self._ar_calibrated,
                "paused": self._paused,
                "position_scale": self._position_scale,
                "orientation_enabled": self._orientation_enabled,
                "orientation_weight": self._orientation_weight,
                "invert_gripper": self._invert_gripper,
                "robot_model_summary": {
                    "name": m.get("name", ""),
                    "links": len(m.get("links", [])),
                    "joints": len(m.get("joints", [])),
                    "transmissions": len(m.get("transmissions", [])),
                    "total_mass_kg": m.get("total_mass_kg", 0.0),
                    "has_meshes": bool(m.get("has_meshes", False)),
                },
                "devices": devices,
                "layout": self._layout,
            }

    def _broadcast_state(self) -> None:
        if self._server.is_running:
            self._server.broadcast_json({"type": "state", **self._build_state_payload()})

    def _handle_ar_command(self, cmd: dict[str, Any]) -> dict[str, Any]:
        action = str(cmd.get("action", ""))
        haptic: dict[str, Any] | None = None

        with self._lock:
            if action == "calibrate_front":
                if "head_yaw" in cmd and cmd["head_yaw"] is not None:
                    yaw = float(cmd["head_yaw"])
                else:
                    head = self._server.get_latest_head()
                    yaw = head.yaw if head is not None else self._head_yaw_rad
                self._head_yaw_rad = yaw
                self._basis = vr_to_robot_basis_for_yaw(yaw)
                self._ar_calibrated = True
                for ch in self._channels.values():
                    ch.reset_clutch()
                self._save_ar_layout()
                haptic = {"type": "haptic", "intensity": 0.45, "duration_ms": 60}
                logger.info("Quest3Leader calibrated front heading: %.1f deg", math.degrees(yaw))

            elif action == "set_control_target":
                target = str(cmd.get("target", "twin"))
                if target in ("twin", "robot"):
                    self._control_target = target
                    if target == "twin":
                        self._twin_hold_action = None  # Re-latch physical arm's actual pose
                    for ch in self._channels.values():
                        ch.reset_clutch()
                    haptic = {"type": "haptic", "intensity": 0.4 if target == "robot" else 0.25, "duration_ms": 50}
                    logger.info("Quest3Leader switched control target to: %s", target)

            elif action == "set_hand":
                hand = str(cmd.get("hand", "right"))
                if hand in ("left", "right"):
                    self._hand = hand
                    for ch in self._channels.values():
                        ch.reset_clutch()
                    haptic = {"type": "haptic", "hand": hand, "intensity": 0.35, "duration_ms": 40}

            elif action == "set_mode":
                mode = str(cmd.get("mode", "single"))
                if mode in ("single", "bimanual"):
                    self._mode = mode
                    for ch in self._channels.values():
                        ch.reset_clutch()
                    haptic = {"type": "haptic", "intensity": 0.3, "duration_ms": 35}

            elif action == "swap_bimanual":
                self._swap_bimanual = not self._swap_bimanual
                for ch in self._channels.values():
                    ch.reset_clutch()

            elif action == "set_params":
                if "position_scale" in cmd:
                    self._position_scale = float(np.clip(float(cmd["position_scale"]), 0.2, 1.5))
                if "orientation_enabled" in cmd:
                    self._orientation_enabled = bool(cmd["orientation_enabled"])
                if "orientation_weight" in cmd:
                    self._orientation_weight = float(np.clip(float(cmd["orientation_weight"]), 0.0, 1.0))
                if "invert_gripper" in cmd:
                    self._invert_gripper = bool(cmd["invert_gripper"])
                if "show_twin" in cmd:
                    self._show_twin = bool(cmd["show_twin"])
                if "show_telemetry" in cmd:
                    self._show_telemetry = bool(cmd["show_telemetry"])
                if "paused" in cmd:
                    self._paused = bool(cmd["paused"])
                    if self._paused:
                        for ch in self._channels.values():
                            ch.reset_clutch()

            elif action == "home":
                for ch in self._channels.values():
                    ch.go_home()
                haptic = {"type": "haptic", "intensity": 0.3, "duration_ms": 45}

            elif action == "shutdown":
                self._paused = True
                self._shutdown_requested = True
                for ch in self._channels.values():
                    ch.reset_clutch()
                haptic = {"type": "haptic", "intensity": 0.5, "duration_ms": 80}
                logger.info("Quest3Leader graceful shutdown & motor power-off requested from AR.")

            elif action == "toggle_camera":
                cam_name = str(cmd.get("name", ""))
                enabled = bool(cmd.get("enabled", True))
                if cam_name:
                    self._camera_bridge.set_camera_enabled(cam_name, enabled)

            elif action == "save_layout":
                panels = cmd.get("panels")
                if isinstance(panels, dict):
                    self._layout = panels
                    self._save_ar_layout()
                    haptic = {"type": "haptic", "intensity": 0.25, "duration_ms": 30}

            elif action == "save_telemetry":
                saved_path = self._save_telemetry_snapshot()
                if saved_path is not None:
                    self._last_saved_telemetry = saved_path.name
                    haptic = {"type": "haptic", "intensity": 0.35, "duration_ms": 45}

            elif action == "toggle_torque":
                self._torque_relaxed = not self._torque_relaxed
                self._camera_bridge.set_suppress_send_action(self._torque_relaxed)
                if self._torque_relaxed:
                    self._paused = True
                    self._control_target = "twin"
                    self._twin_hold_action = None
                haptic = {"type": "haptic", "intensity": 0.3, "duration_ms": 40}

            elif action == "zero_to_twin":
                tel = self._camera_bridge.get_latest_robot_telemetry()
                obs_map = tel.get("joints") or {}
                first_obs = next(iter(obs_map.values()), {})
                if first_obs:
                    # Capture exact offset so current physical pose == current twin pose (0° at Home)
                    new_custom: dict[str, float] = {}
                    ch = self._channels["right"]
                    for idx, name in enumerate(self._joint_names):
                        key = f"{name}.pos"
                        if key in first_obs:
                            q_rad = float(ch.q_filtered[idx])
                            twin_val = math.degrees(q_rad) if self.config.use_degrees else q_rad * self.config.rad_to_norm_scale
                            sign = self.config.joint_signs.get(name, 1.0)
                            auto = self._auto_offsets.get("", {}).get(name, 0.0)
                            new_custom[name] = float(first_obs[key]) - (twin_val * sign + auto)
                    self._custom_offsets = new_custom
                    self._torque_relaxed = False
                    self._camera_bridge.set_suppress_send_action(False)
                    self._twin_hold_action = None
                    self._save_ar_layout()
                    logger.info("Quest3Leader zeroed physical arm to AR twin: %s", {k: round(v, 2) for k, v in new_custom.items()})
                    print(f"[Quest3Leader] Zeroed physical arm to AR twin (saved): { {k: round(v, 2) for k, v in new_custom.items()} }")
                    haptic = {"type": "haptic", "intensity": 0.45, "duration_ms": 60}

            elif action == "load_urdf":
                urdf_str = str(cmd.get("urdf_path", ""))
                if urdf_str and Path(urdf_str).is_file():
                    # Release lock before hot-loading
                    pass
                else:
                    urdf_str = ""
            else:
                urdf_str = ""

        if action == "load_urdf" and cmd.get("urdf_path") and Path(str(cmd["urdf_path"])).is_file():
            self.load_robot_model(str(cmd["urdf_path"]), cmd.get("base_link"), cmd.get("tip_link"))

        if haptic is not None:
            self._server.broadcast_json(haptic)

        state = {"type": "state", **self._build_state_payload()}
        self._server.broadcast_json(state)
        return state

    def _gripper_to_urdf_rad(self, gripper_pos: float) -> float:
        g_span = max(1e-6, self.config.gripper_max - self.config.gripper_min)
        frac = float(np.clip((gripper_pos - self.config.gripper_min) / g_span, 0.0, 1.0))
        lo, hi = self._gripper_urdf_limits
        return lo + frac * (hi - lo)

    def _channel_twin_joints(self, ch: _ArmChannel) -> dict[str, float]:
        joints = {name: float(ch.q_filtered[idx]) for idx, name in enumerate(self._joint_names)}
        joints[self.config.gripper_joint] = self._gripper_to_urdf_rad(ch.gripper_pos)
        return joints

    def _refresh_auto_offsets(self) -> None:
        """Compute per-joint offsets aligning URDF 0° with STS3215 homing tick 2048."""
        if not self.config.align_calibration_zero:
            return
        cals = self._camera_bridge.get_robot_calibrations()
        if not cals:
            return
        new_offsets: dict[str, dict[str, float]] = {}
        for prefix, jmap in cals.items():
            arm_off: dict[str, float] = {}
            for name in self._joint_names:
                if name not in jmap:
                    continue
                r_min, r_max = jmap[name]
                mid = 0.5 * (r_min + r_max)
                if self.config.use_degrees:
                    arm_off[name] = (2048.0 - mid) * 360.0 / 4095.0
                else:
                    arm_off[name] = ((2048.0 - r_min) / (r_max - r_min)) * 200.0 - 100.0
            if arm_off:
                new_offsets[prefix] = arm_off
        if new_offsets:
            self._auto_offsets = new_offsets
            # Tighten IK joint limits to the physical follower's actual calibrated [range_min, range_max]
            # so IK never commands a joint past its physical stop (e.g. elbow_flex hitting -69 deg).
            primary_cal = cals.get("", next(iter(cals.values()), {}))
            for idx, name in enumerate(self._joint_names):
                if name not in primary_cal:
                    continue
                r_min, r_max = primary_cal[name]
                mid = 0.5 * (r_min + r_max)
                if self.config.use_degrees:
                    phys_lo_deg = (r_min - mid) * 360.0 / 4095.0
                    phys_hi_deg = (r_max - mid) * 360.0 / 4095.0
                else:
                    phys_lo_deg, phys_hi_deg = -100.0, 100.0
                off = self._effective_joint_offset(name, "")
                sign = self.config.joint_signs.get(name, 1.0)
                if abs(sign) > 1e-6:
                    a = (phys_lo_deg - off) / sign
                    b = (phys_hi_deg - off) / sign
                    lo_rad = math.radians(min(a, b)) if self.config.use_degrees else (min(a, b) / self.config.rad_to_norm_scale)
                    hi_rad = math.radians(max(a, b)) if self.config.use_degrees else (max(a, b) / self.config.rad_to_norm_scale)
                    # Intersect physical calibrated limits with URDF limits (with 2 deg safety margin)
                    margin = math.radians(2.0)
                    new_lo = max(float(self.ik.lower[idx]), lo_rad + margin)
                    new_hi = min(float(self.ik.upper[idx]), hi_rad - margin)
                    if new_hi > new_lo + 0.05:
                        self.ik.lower[idx] = new_lo
                        self.ik.upper[idx] = new_hi
            if not self._logged_auto_offsets:
                self._logged_auto_offsets = True
                rounded = {p: {k: round(v, 2) for k, v in m.items()} for p, m in new_offsets.items()}
                logger.info("Quest3Leader auto-aligned 2048 zero offsets: %s", rounded)
                print(f"[Quest3Leader] Auto-aligned 2048 zero offsets: {rounded}")

    def _effective_joint_offset(self, name: str, prefix: str = "") -> float:
        auto = self._auto_offsets.get(prefix, self._auto_offsets.get("", {})).get(name, 0.0)
        custom = self._custom_offsets.get(name, 0.0)
        return float(auto + custom + self.config.joint_offsets.get(name, 0.0))

    def _step_channel(
        self,
        ch: _ArmChannel,
        frame: ControllerFrame | None,
        basis: np.ndarray,
        paused: bool,
        control_target: str,
        pos_scale: float,
        ori_weight: float,
        invert_gripper: bool,
        prefix: str = "",
    ) -> dict[str, float]:
        if frame is not None and not paused:
            if frame.button_a and not ch.prev_button_a:
                ch.go_home()
                self._server.broadcast_json({"type": "haptic", "hand": frame.hand, "intensity": 0.3, "duration_ms": 40})
            ch.prev_button_a = frame.button_a

            if frame.button_b and not ch.prev_button_b:
                with self._lock:
                    self._orientation_enabled = not self._orientation_enabled
                self._server.broadcast_json({"type": "haptic", "hand": frame.hand, "intensity": 0.2, "duration_ms": 25})
                self._broadcast_state()
            ch.prev_button_b = frame.button_b

            engaged = frame.grip >= self.config.grip_threshold
            if engaged and not ch.clutch_engaged:
                ch.ctrl_anchor_pos = np.asarray(frame.pos, dtype=np.float64)
                ch.ctrl_anchor_rot = quat_xyzw_to_rotmat(frame.quat)
                ch.robot_anchor_pos, ch.robot_anchor_rot = ch.ik.fk(ch.q_target)
                self._server.broadcast_json({"type": "haptic", "hand": frame.hand, "intensity": 0.2, "duration_ms": 20})

            if engaged:
                ctrl_pos = np.asarray(frame.pos, dtype=np.float64)
                ctrl_rot = quat_xyzw_to_rotmat(frame.quat)

                delta_pos_vr = ctrl_pos - ch.ctrl_anchor_pos
                delta_pos_robot = (basis @ delta_pos_vr) * pos_scale
                target_pos = ch.robot_anchor_pos + delta_pos_robot

                delta_rot_vr = ctrl_rot @ ch.ctrl_anchor_rot.T
                delta_rot_robot = basis @ delta_rot_vr @ basis.T
                target_rot = delta_rot_robot @ ch.robot_anchor_rot

                ch.q_target = ch.ik.solve_ik(
                    target_pos=target_pos,
                    target_rot=target_rot,
                    q_init=ch.q_target,
                    orientation_weight=ori_weight,
                    max_iters=self.config.ik_max_iters,
                    damping=self.config.ik_damping,
                    pos_tol=self.config.ik_pos_tol,
                    max_step_rad=self.config.max_joint_step_rad,
                )

            ch.clutch_engaged = engaged

            trig = float(np.clip(frame.trigger, 0.0, 1.0))
            g_norm = (1.0 - trig) if invert_gripper else trig
            ch.gripper_pos = self.config.gripper_min + g_norm * (self.config.gripper_max - self.config.gripper_min)

        alpha = float(np.clip(self.config.lowpass_alpha, 0.01, 1.0))
        ch.q_filtered = alpha * ch.q_target + (1.0 - alpha) * ch.q_filtered

        # Only advance the physical robot command when control_target == "robot" (with smooth step limit)
        if control_target == "robot":
            step = float(self.config.max_joint_step_rad)
            diff = np.clip(ch.q_filtered - ch.q_robot_cmd, -step, step)
            ch.q_robot_cmd = ch.q_robot_cmd + diff
            ch.gripper_robot_cmd = ch.gripper_pos

        out: dict[str, float] = {}
        for idx, name in enumerate(self._joint_names):
            q_rad = float(ch.q_robot_cmd[idx])
            val = math.degrees(q_rad) if self.config.use_degrees else q_rad * self.config.rad_to_norm_scale
            sign = self.config.joint_signs.get(name, 1.0)
            offset = self._effective_joint_offset(name, prefix)
            out[f"{name}.pos"] = float(val * sign + offset)
        out[f"{self.config.gripper_joint}.pos"] = float(ch.gripper_robot_cmd)
        return out

    def _save_telemetry_snapshot(self) -> Path | None:
        """Save current live robot/twin snapshot + recent trace to a timestamped JSON log."""
        try:
            logs_dir = Path(__file__).resolve().parents[1] / "logs"
            logs_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_path = logs_dir / f"telemetry_{stamp}.json"

            tel = self._camera_bridge.get_latest_robot_telemetry()
            obs_map = tel.get("joints") or {}
            first_obs = next(iter(obs_map.values()), {})
            frames = self._server.get_latest_frames()
            head = self._server.get_latest_head()

            latest_entry = self._telemetry_history[-1] if self._telemetry_history else {}
            cmd_action = latest_entry.get("cmd_action", {})
            diff = {
                k: round(float(cmd_action[k]) - float(first_obs[k]), 3)
                for k in cmd_action
                if k in first_obs
            }

            payload = {
                "saved_at": datetime.now().isoformat(timespec="seconds"),
                "config": {
                    "mode": self._mode,
                    "hand": self._hand,
                    "control_target": self._control_target,
                    "use_degrees": self.config.use_degrees,
                    "head_yaw_rad": self._head_yaw_rad,
                    "head_yaw_deg": round(math.degrees(self._head_yaw_rad), 2),
                    "position_scale": self._position_scale,
                    "orientation_enabled": self._orientation_enabled,
                    "joint_signs": dict(self.config.joint_signs),
                    "joint_offsets": dict(self.config.joint_offsets),
                    "custom_offsets": dict(self._custom_offsets),
                    "auto_calibration_offsets": self._auto_offsets,
                    "ik_limits_deg": {
                        n: [round(math.degrees(float(self.ik.lower[i])), 1), round(math.degrees(float(self.ik.upper[i])), 1)]
                        for i, n in enumerate(self._joint_names)
                    },
                },
                "latest_snapshot": {
                    "cmd_action": cmd_action,
                    "actual_obs": first_obs,
                    "diff_cmd_minus_actual": diff,
                    "robot_hz": tel.get("hz", {}),
                    "twin_joints_rad": {
                        "left": self._channel_twin_joints(self._channels["left"]),
                        "right": self._channel_twin_joints(self._channels["right"]),
                    },
                    "controllers": {
                        h: {
                            "pos": list(f.pos),
                            "quat": list(f.quat),
                            "grip": f.grip,
                            "trigger": f.trigger,
                            "button_a": f.button_a,
                            "button_b": f.button_b,
                        }
                        for h, f in frames.items()
                    },
                    "head": {"pos": list(head.pos), "yaw": head.yaw} if head is not None else None,
                },
                "recent_trace": list(self._telemetry_history)[-150:],
            }
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            logger.info("Saved live robot telemetry snapshot to %s", out_path)
            print(f"\n[Quest3Leader] Saved live telemetry -> {out_path}\n")
            return out_path
        except Exception as exc:
            logger.warning("Failed to save telemetry snapshot: %r", exc)
            return None

    def _maybe_broadcast_twin_state(self, control_target: str, mode: str, cmd_action: dict[str, float]) -> None:
        now = time.monotonic()
        min_dt = 1.0 / max(1.0, float(self.config.twin_fps))
        if now - self._last_twin_broadcast < min_dt:
            return
        self._last_twin_broadcast = now

        if mode == "bimanual":
            arms = {
                "left": self._channel_twin_joints(self._channels["left"]),
                "right": self._channel_twin_joints(self._channels["right"]),
            }
        else:
            arms = {"right": self._channel_twin_joints(self._channels["right"])}

        telemetry = self._camera_bridge.get_latest_robot_telemetry()
        obs_map = telemetry.get("joints") or {}
        first_obs = next(iter(obs_map.values()), {})
        frames = self._server.get_latest_frames()
        active_ctrl = frames.get(self._hand)
        self._telemetry_history.append(
            {
                "t": round(now, 4),
                "target": control_target,
                "cmd_action": {k: round(float(v), 3) for k, v in cmd_action.items()},
                "actual_obs": {k: round(float(v), 3) for k, v in first_obs.items()},
                "twin_rad": {arm: {k: round(float(v), 4) for k, v in j.items()} for arm, j in arms.items()},
                "ctrl_pos": [round(x, 4) for x in active_ctrl.pos] if active_ctrl else None,
                "grip": round(active_ctrl.grip, 3) if active_ctrl else 0.0,
                "trigger": round(active_ctrl.trigger, 3) if active_ctrl else 0.0,
            }
        )

        if self._server.client_count == 0:
            return

        devices = self._camera_bridge.get_devices_snapshot()

        self._server.broadcast_json(
            {
                "type": "twin_state",
                "control_target": control_target,
                "mode": mode,
                "arms": arms,
                "cmd_action": cmd_action,
                "robot_obs": telemetry,
                "robots": devices.get("robots", []),
            }
        )

    def _sync_channel_cmd_from_obs(self, ch: _ArmChannel, obs: dict[str, float], prefix: str = "") -> None:
        """Sync a channel's safe robot command to the physical follower's actual observed pose."""
        for idx, name in enumerate(self._joint_names):
            key = f"{prefix}{name}.pos"
            if key in obs:
                val = float(obs[key])
                sign = self.config.joint_signs.get(name, 1.0)
                offset = self._effective_joint_offset(name, prefix)
                unscaled = (val - offset) / sign if abs(sign) > 1e-6 else val
                q_rad = math.radians(unscaled) if self.config.use_degrees else (unscaled / self.config.rad_to_norm_scale)
                ch.q_robot_cmd[idx] = float(np.clip(q_rad, self.ik.lower[idx], self.ik.upper[idx]))
        g_key = f"{prefix}{self.config.gripper_joint}.pos"
        if g_key in obs:
            ch.gripper_robot_cmd = float(obs[g_key])

    def _set_all_robot_torque(self, enabled: bool) -> None:
        with self._camera_bridge._lock:
            robots = list(self._camera_bridge._explicit_robots) + [
                r for r in self._camera_bridge._discovered_robots if r not in self._camera_bridge._explicit_robots
            ]
        for robot in robots:
            for obj in (robot, getattr(robot, "left_arm", None), getattr(robot, "right_arm", None)):
                bus = getattr(obj, "bus", None) if obj is not None else None
                if bus is not None and getattr(bus, "is_connected", False):
                    try:
                        if enabled:
                            bus.enable_torque()
                        else:
                            bus.disable_torque()
                    except Exception as exc:
                        logger.warning("Could not set torque=%s on %s: %r", enabled, obj, exc)

    def _disable_all_robot_torque(self) -> None:
        """Safely disable torque on all attached/discovered follower robots on the main thread."""
        self._set_all_robot_torque(False)

    @check_if_not_connected
    def get_action(self) -> RobotAction:
        if self._shutdown_requested:
            self._disable_all_robot_torque()
            raise KeyboardInterrupt("Graceful disconnect requested from Quest 3 AR dock.")

        if self._torque_relaxed != getattr(self, "_applied_torque_relaxed", False):
            self._applied_torque_relaxed = self._torque_relaxed
            self._camera_bridge.set_suppress_send_action(self._torque_relaxed)
            self._set_all_robot_torque(not self._torque_relaxed)

        if not self._did_first_discover:
            self._did_first_discover = True
            self._camera_bridge.discover_now()
        if not self._auto_offsets:
            self._refresh_auto_offsets()

        frames = self._server.get_latest_frames()
        with self._lock:
            basis = self._basis.copy()
            paused = self._paused
            control_target = self._control_target
            pos_scale = self._position_scale
            ori_weight = self._orientation_weight if self._orientation_enabled else 0.0
            invert_gripper = self._invert_gripper
            hand = self._hand
            mode = self._mode
            swap_bimanual = self._swap_bimanual

        # In TWIN ONLY mode, latch and mirror the physical robot's actual observed pose so it never moves!
        if control_target == "twin":
            tel = self._camera_bridge.get_latest_robot_telemetry()
            obs_joints_map = tel.get("joints") or {}
            if obs_joints_map:
                first_obs = next(iter(obs_joints_map.values()))
                if self._twin_hold_action is None:
                    self._twin_hold_action = {k: float(first_obs[k]) for k in self.action_features if k in first_obs}
                    if self.config.mode == "bimanual":
                        self._sync_channel_cmd_from_obs(self._channels["left"], first_obs, prefix="left_")
                        self._sync_channel_cmd_from_obs(self._channels["right"], first_obs, prefix="right_")
                    else:
                        self._sync_channel_cmd_from_obs(self._channels["right"], first_obs)

        if self.config.mode == "bimanual":
            left_src = "right" if swap_bimanual else "left"
            right_src = "left" if swap_bimanual else "right"
            left_act = self._step_channel(
                self._channels["left"],
                frames.get(left_src),
                basis,
                paused,
                control_target,
                pos_scale,
                ori_weight,
                invert_gripper,
                prefix="left_",
            )
            right_act = self._step_channel(
                self._channels["right"],
                frames.get(right_src),
                basis,
                paused,
                control_target,
                pos_scale,
                ori_weight,
                invert_gripper,
                prefix="right_",
            )
            out_action = {
                **{f"left_{k}": v for k, v in left_act.items()},
                **{f"right_{k}": v for k, v in right_act.items()},
            }
            if control_target == "twin" and self._twin_hold_action:
                out_action.update(self._twin_hold_action)
            self._maybe_broadcast_twin_state(control_target, "bimanual", out_action)
            return out_action

        act = self._step_channel(
            self._channels["right"],
            frames.get(hand),
            basis,
            paused,
            control_target,
            pos_scale,
            ori_weight,
            invert_gripper,
        )
        if control_target == "twin" and self._twin_hold_action:
            act.update(self._twin_hold_action)
        self._maybe_broadcast_twin_state(control_target, mode, act)
        return act

    @check_if_not_connected
    def send_feedback(self, feedback: dict[str, Any]) -> None:
        intensity = float(feedback.get("haptic.intensity", 0.0))
        if intensity > 0.0:
            duration_ms = float(feedback.get("haptic.duration_ms", 30.0))
            self._server.broadcast_json(
                {
                    "type": "haptic",
                    "intensity": float(np.clip(intensity, 0.0, 1.0)),
                    "duration_ms": duration_ms,
                }
            )

    @check_if_not_connected
    def disconnect(self) -> None:
        self._camera_bridge.stop()
        self._server.stop()
        self._connected = False
        logger.info("Quest3Leader disconnected.")
