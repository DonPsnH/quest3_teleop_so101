"""Pure-NumPy URDF kinematic chain and warm-started Damped Least-Squares IK solver."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


# WebXR (+X right, +Y up, -Z forward) -> Robot base (+X forward, +Y left, +Z up)
# det(VR_TO_ROBOT_BASIS) = +1 (proper rotation in SO(3))
VR_TO_ROBOT_BASIS = np.array(
    [
        [0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)


def vr_to_robot_basis_for_yaw(head_yaw_rad: float) -> np.ndarray:
    """Return the 3x3 SO(3) basis mapping WebXR vectors into the calibrated robot frame.

    ``head_yaw_rad`` is the horizontal heading of the Quest 3 headset in WebXR ``local-floor``
    space, defined as ``atan2(-fwd_x, -fwd_z)`` (0 when looking along WebXR ``-Z``, positive
    when turning left toward ``-X``). Aligning to ``head_yaw_rad`` makes the direction the user
    faces become robot ``+X`` (forward), user-left become ``+Y``, and gravity-up stay ``+Z``.
    """
    c = float(np.cos(-head_yaw_rad))
    s = float(np.sin(-head_yaw_rad))
    # Rotate WebXR vector around vertical +Y by -head_yaw_rad so user-forward aligns with -Z
    rot_y = np.array(
        [
            [c, 0.0, s],
            [0.0, 1.0, 0.0],
            [-s, 0.0, c],
        ],
        dtype=np.float64,
    )
    return VR_TO_ROBOT_BASIS @ rot_y


def rpy_to_rotmat(rpy: tuple[float, float, float]) -> np.ndarray:
    """Convert URDF extrinsic XYZ (roll, pitch, yaw) radians to a 3x3 rotation matrix."""
    r, p, y = rpy
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def axis_angle_to_rotmat(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues' rotation formula for a unit axis and scalar angle (radians)."""
    c = np.cos(angle)
    s = np.sin(angle)
    t = 1.0 - c
    x, y, z = axis
    return np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ],
        dtype=np.float64,
    )


def quat_xyzw_to_rotmat(quat: np.ndarray | list[float] | tuple[float, ...]) -> np.ndarray:
    """Convert a quaternion [x, y, z, w] (WebXR convention) to a 3x3 rotation matrix."""
    x, y, z, w = (float(v) for v in quat)
    n = np.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rotmat_to_rotvec(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to its axis-angle rotation vector (radians)."""
    trace = float(np.trace(R))
    cos_angle = np.clip((trace - 1.0) * 0.5, -1.0, 1.0)
    angle = float(np.arccos(cos_angle))
    if angle < 1e-7:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    if np.pi - angle < 1e-5:
        diag = np.maximum((np.diag(R) + 1.0) * 0.5, 0.0)
        axis = np.sqrt(diag)
        if R[2, 1] - R[1, 2] < 0:
            axis[0] = -axis[0]
        if R[0, 2] - R[2, 0] < 0:
            axis[1] = -axis[1]
        if R[1, 0] - R[0, 1] < 0:
            axis[2] = -axis[2]
        norm = np.linalg.norm(axis)
        return (axis / norm) * angle if norm > 1e-12 else np.zeros(3, dtype=np.float64)
    return (angle / (2.0 * np.sin(angle))) * np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
        dtype=np.float64,
    )


def make_transform(xyz: tuple[float, float, float], rpy: tuple[float, float, float]) -> np.ndarray:
    """Build a 4x4 homogeneous transform from translation xyz and Euler rpy."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rpy_to_rotmat(rpy)
    T[:3, 3] = xyz
    return T


@dataclass(frozen=True)
class ChainJoint:
    """A single joint along a serial kinematic chain."""

    name: str
    joint_type: str  # "revolute", "continuous", or "fixed"
    origin_T: np.ndarray  # 4x4 static transform from parent link to joint frame
    axis: np.ndarray  # Unit 3-vector in joint frame
    lower: float
    upper: float


def _default_so101_chain() -> list[ChainJoint]:
    """Built-in fallback kinematic chain matching so_arm101_description/so_arm101.urdf."""
    z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return [
        ChainJoint(
            name="shoulder_pan",
            joint_type="revolute",
            origin_T=make_transform((0.0388353, -8.97657e-09, 0.0624), (3.14159, 0.0, -3.14159)),
            axis=z,
            lower=-1.91986,
            upper=1.91986,
        ),
        ChainJoint(
            name="shoulder_lift",
            joint_type="revolute",
            origin_T=make_transform((-0.0303992, -0.0182778, -0.0542), (-1.5708, -1.5708, 0.0)),
            axis=z,
            lower=-1.74533,
            upper=1.74533,
        ),
        ChainJoint(
            name="elbow_flex",
            joint_type="revolute",
            origin_T=make_transform((-0.11257, -0.028, 0.0), (0.0, 0.0, 1.5708)),
            axis=z,
            lower=-1.69,
            upper=1.69,
        ),
        ChainJoint(
            name="wrist_flex",
            joint_type="revolute",
            origin_T=make_transform((-0.1349, 0.0052, 0.0), (0.0, 0.0, -1.5708)),
            axis=z,
            lower=-1.65806,
            upper=1.65806,
        ),
        ChainJoint(
            name="wrist_roll",
            joint_type="revolute",
            origin_T=make_transform((0.0, -0.0611, 0.0181), (1.5708, 0.0486795, 3.14159)),
            axis=z,
            lower=-2.74385,
            upper=2.84121,
        ),
        ChainJoint(
            name="gripper_frame_joint",
            joint_type="fixed",
            origin_T=make_transform((-0.0079, -0.000218121, -0.0981274), (0.0, 3.14159, 0.0)),
            axis=np.zeros(3, dtype=np.float64),
            lower=0.0,
            upper=0.0,
        ),
    ]


class SerialArmIK:
    """Serial manipulator forward kinematics and warm-started DLS inverse kinematics."""

    def __init__(self, chain: list[ChainJoint]):
        self.chain = chain
        self.active_joints = [j for j in chain if j.joint_type in ("revolute", "continuous")]
        self.joint_names = [j.name for j in self.active_joints]
        self.lower = np.array([j.lower for j in self.active_joints], dtype=np.float64)
        self.upper = np.array([j.upper for j in self.active_joints], dtype=np.float64)
        self.n_dof = len(self.active_joints)

    @classmethod
    def from_urdf(
        cls,
        urdf_path: Path | str | None,
        base_link: str = "base_link",
        tip_link: str = "gripper_frame_link",
    ) -> "SerialArmIK":
        """Load a serial chain from a URDF file, falling back to built-in SO-101 kinematics."""
        if urdf_path is None:
            return cls(_default_so101_chain())

        path = Path(urdf_path)
        if not path.is_file():
            raise FileNotFoundError(f"URDF file not found: {path}")

        root = ET.parse(path).getroot()
        child_to_joint: dict[str, tuple[str, ChainJoint]] = {}

        for joint_el in root.findall("joint"):
            j_name = joint_el.attrib["name"]
            j_type = joint_el.attrib.get("type", "fixed")
            parent_el = joint_el.find("parent")
            child_el = joint_el.find("child")
            if parent_el is None or child_el is None:
                continue
            parent_link = parent_el.attrib["link"]
            child_link = child_el.attrib["link"]

            origin_el = joint_el.find("origin")
            xyz = (0.0, 0.0, 0.0)
            rpy = (0.0, 0.0, 0.0)
            if origin_el is not None:
                if "xyz" in origin_el.attrib:
                    xyz = tuple(float(v) for v in origin_el.attrib["xyz"].split())  # type: ignore[assignment]
                if "rpy" in origin_el.attrib:
                    rpy = tuple(float(v) for v in origin_el.attrib["rpy"].split())  # type: ignore[assignment]

            axis_el = joint_el.find("axis")
            axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            if axis_el is not None and "xyz" in axis_el.attrib:
                axis = np.array([float(v) for v in axis_el.attrib["xyz"].split()], dtype=np.float64)
                norm = np.linalg.norm(axis)
                if norm > 1e-12:
                    axis = axis / norm

            lower, upper = -np.pi, np.pi
            limit_el = joint_el.find("limit")
            if limit_el is not None:
                lower = float(limit_el.attrib.get("lower", lower))
                upper = float(limit_el.attrib.get("upper", upper))
            elif j_type == "fixed":
                lower, upper = 0.0, 0.0

            child_to_joint[child_link] = (
                parent_link,
                ChainJoint(
                    name=j_name,
                    joint_type=j_type,
                    origin_T=make_transform(xyz, rpy),
                    axis=axis,
                    lower=lower,
                    upper=upper,
                ),
            )

        # Walk backward from tip_link to base_link
        chain: list[ChainJoint] = []
        cursor = tip_link
        visited: set[str] = set()
        while cursor != base_link:
            if cursor in visited or cursor not in child_to_joint:
                raise ValueError(f"Could not find kinematic chain from '{base_link}' to '{tip_link}' in {path}")
            visited.add(cursor)
            parent_link, cj = child_to_joint[cursor]
            chain.append(cj)
            cursor = parent_link

        chain.reverse()
        return cls(chain)

    def fk_and_jacobian(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute tip position (3,), tip rotation (3,3), and geometric Jacobian (6, n_dof)."""
        T = np.eye(4, dtype=np.float64)
        joint_origins = np.zeros((self.n_dof, 3), dtype=np.float64)
        joint_axes = np.zeros((self.n_dof, 3), dtype=np.float64)
        active_idx = 0

        for joint in self.chain:
            T = T @ joint.origin_T
            if joint.joint_type in ("revolute", "continuous"):
                joint_origins[active_idx] = T[:3, 3]
                joint_axes[active_idx] = T[:3, :3] @ joint.axis
                R_rot = np.eye(4, dtype=np.float64)
                R_rot[:3, :3] = axis_angle_to_rotmat(joint.axis, float(q[active_idx]))
                T = T @ R_rot
                active_idx += 1

        tip_pos = T[:3, 3].copy()
        tip_rot = T[:3, :3].copy()

        J = np.zeros((6, self.n_dof), dtype=np.float64)
        for i in range(self.n_dof):
            J[:3, i] = np.cross(joint_axes[i], tip_pos - joint_origins[i])
            J[3:, i] = joint_axes[i]

        return tip_pos, tip_rot, J

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute tip position (3,) and rotation matrix (3,3)."""
        pos, rot, _ = self.fk_and_jacobian(q)
        return pos, rot

    def solve_ik(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        q_init: np.ndarray,
        *,
        orientation_weight: float = 0.15,
        max_iters: int = 25,
        damping: float = 0.08,
        pos_tol: float = 1e-4,
        max_step_rad: float | None = None,
        posture_weight: float = 0.02,
        q_rest: np.ndarray | None = None,
    ) -> np.ndarray:
        """Solve weighted Damped Least-Squares IK warm-started from ``q_init``.

        Includes a small nullspace posture regularization toward ``q_rest`` (default: mid-range)
        so a 5-DoF arm does not wind ``wrist_flex`` / ``wrist_roll`` into hard joint limits
        when chasing unreachable 6-DoF orientations.
        """
        q = np.clip(np.asarray(q_init, dtype=np.float64).copy(), self.lower, self.upper)
        w = np.array([1.0, 1.0, 1.0, orientation_weight, orientation_weight, orientation_weight], dtype=np.float64)
        lam2_eye = (damping * damping) * np.eye(6, dtype=np.float64)
        rest = np.zeros(self.n_dof, dtype=np.float64) if q_rest is None else np.asarray(q_rest, dtype=np.float64)
        eye_n = np.eye(self.n_dof, dtype=np.float64)

        for _ in range(max_iters):
            pos, rot, J = self.fk_and_jacobian(q)
            e_pos = target_pos - pos
            if orientation_weight > 0.0:
                e_rot = rotmat_to_rotvec(target_rot @ rot.T)
            else:
                e_rot = np.zeros(3, dtype=np.float64)

            if np.linalg.norm(e_pos) < pos_tol and (orientation_weight <= 0.0 or np.linalg.norm(e_rot) < 1e-3):
                break

            err = np.concatenate([e_pos, e_rot]) * w
            Jw = J * w[:, None]
            A = Jw @ Jw.T + lam2_eye
            J_pinv = Jw.T @ np.linalg.inv(A)
            dq = J_pinv @ err
            if posture_weight > 0.0:
                null_proj = eye_n - J_pinv @ Jw
                dq = dq + posture_weight * (null_proj @ (rest - q))
            q = np.clip(q + dq, self.lower, self.upper)

        if max_step_rad is not None and max_step_rad > 0.0:
            delta = np.clip(q - q_init, -max_step_rad, max_step_rad)
            q = np.clip(q_init + delta, self.lower, self.upper)

        return q
