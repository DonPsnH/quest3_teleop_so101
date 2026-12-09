"""Configuration dataclass for the Meta Quest 3 WebXR leader teleoperator."""

from dataclasses import dataclass, field
from pathlib import Path

from lerobot.teleoperators.config import TeleoperatorConfig


@TeleoperatorConfig.register_subclass("quest3_leader")
@dataclass
class Quest3LeaderConfig(TeleoperatorConfig):
    """Configuration for using Meta Quest 3 controller(s) as a virtual leader arm.

    Supports both single-arm (``mode="single"``) and bimanual (``mode="bimanual"``)
    follower setups, with in-AR heading calibration and live LeRobot/LeLab camera panels.
    """

    # Network & TLS (WebXR in Quest Browser requires HTTPS + WSS)
    host: str = "0.0.0.0"
    port: int = 8443
    cert_file: str = "cert.pem"
    key_file: str = "key.pem"

    # Single-arm vs Bimanual control & Twin-Only vs Live-Robot target
    mode: str = "single"  # "single" or "bimanual"
    hand: str = "right"  # Master hand in single mode ("right" or "left"); changeable in AR
    swap_bimanual_hands: bool = False  # Swap left/right controller -> arm assignment
    control_target: str = "twin"  # "twin" (AR digital twin only, physical robot holds) or "robot" (live robot + twin)
    show_digital_twin: bool = True  # Render full URDF 3D digital twin in AR
    twin_fps: float = 30.0  # Streaming rate for AR digital twin joint states

    # Mapping & safety
    position_scale: float = 0.65  # Scale human hand motion down to arm reach
    orientation_weight: float = 0.15  # Gentle 6-DoF weighting suited for 5-DoF arms (0.0 = pos-only)
    grip_threshold: float = 0.5  # Squeeze threshold to engage teleop clutch
    invert_gripper: bool = True  # True: squeezing trigger closes the gripper
    head_yaw_offset_rad: float = 0.0  # Updated live when user calibrates "Front" in AR

    # Kinematics & URDF
    urdf_path: str | None = None  # Defaults to so_arm101_description/so_arm101.urdf if found
    base_link: str = "base_link"
    tip_link: str = "gripper_frame_link"
    arm_joints: tuple[str, ...] = (
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
    )
    gripper_joint: str = "gripper"
    # Calibration L-pose (upper arm vertical, forearm + gripper horizontal)
    home_joints_rad: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)

    # IK solver & smoothing
    ik_max_iters: int = 25
    ik_damping: float = 0.08
    ik_pos_tol: float = 1e-4
    max_joint_step_rad: float = 0.08  # Per-update clamp for smooth motion
    lowpass_alpha: float = 0.45  # Exponential smoothing on joint output (0..1, 1=no smoothing)

    # Follower action output formatting (matches SO101Follower default use_degrees=True)
    use_degrees: bool = True  # True: degrees (SO101Follower default); False: [-100, 100] normalized
    rad_to_norm_scale: float = 100.0 / 1.91986  # Maps full joint range to ~[-100, 100]
    gripper_min: float = 0.0
    gripper_max: float = 100.0
    joint_signs: dict[str, float] = field(default_factory=dict)
    joint_offsets: dict[str, float] = field(default_factory=dict)
    align_calibration_zero: bool = True  # Auto-align URDF 0° to motor homing tick 2048 instead of (min+max)/2

    # LeRobot / LeLab camera streaming into AR
    stream_robot_cameras: bool = True
    camera_fps: float = 20.0
    camera_max_height: int = 240
    camera_jpeg_quality: int = 70

    # Saved AR workspace layout & calibration file (defaults under calibration_dir)
    layout_file: str | None = None

    def resolved_urdf_path(self) -> Path | None:
        """Return an existing URDF path if configured or present in the workspace."""
        if self.urdf_path:
            p = Path(self.urdf_path).expanduser()
            return p if p.is_file() else None
        for candidate in (
            Path.cwd() / "so_arm101_description" / "so_arm101.urdf",
            Path(__file__).resolve().parents[2] / "so_arm101_description" / "so_arm101.urdf",
        ):
            if candidate.is_file():
                return candidate
        return None
