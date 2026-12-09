"""Unit tests for lerobot_teleoperator_quest3 (compatible with both unittest and pytest)."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np

from lerobot_teleoperator_quest3.config_quest3_leader import Quest3LeaderConfig
from lerobot_teleoperator_quest3.ik import SerialArmIK, vr_to_robot_basis_for_yaw
from lerobot_teleoperator_quest3.quest3_leader import Quest3Leader
from lerobot_teleoperator_quest3.robot_model import load_holistic_robot_model
from lerobot_teleoperator_quest3.server import ControllerFrame


def _mock_connected(leader: Quest3Leader) -> None:
    leader._connected = True
    leader._server._thread = type("Alive", (), {"is_alive": lambda self: True})()  # type: ignore[assignment]


class _FakeBus:
    is_connected = True

    def __init__(self) -> None:
        self.torque_disabled = False

    def disable_torque(self) -> None:
        self.torque_disabled = True


class _FakeRobot:
    name = "so101_follower"
    id = "so101_test"
    is_connected = True
    cameras = {}

    def __init__(self) -> None:
        self.calls = 0
        self.bus = _FakeBus()

    def get_observation(self) -> dict:
        self.calls += 1
        return {
            "shoulder_pan.pos": 12.5,
            "gripper.pos": 45.0,
            "front": np.zeros((4, 4, 3), dtype=np.uint8),
        }


class TestQuest3Leader(unittest.TestCase):
    def test_holistic_urdf_model_loader(self) -> None:
        urdf = Path(__file__).resolve().parents[2] / "so_arm101_description" / "so_arm101.urdf"
        if not urdf.is_file():
            self.skipTest("so_arm101.urdf not present in workspace")
        hm = load_holistic_robot_model(urdf)
        m = hm.model_dict
        self.assertEqual(m["name"], "so101_new_calib")
        self.assertTrue(m["has_meshes"])
        self.assertGreaterEqual(len(m["links"]), 7)
        self.assertGreaterEqual(len(m["joints"]), 7)
        self.assertEqual(len(m["transmissions"]), 6)
        self.assertGreater(m["total_mass_kg"], 0.5)
        self.assertIn("3d_printed", m["materials"])
        self.assertIsNotNone(hm.resolve_asset("assets/base_so101_v2.stl"))
        self.assertIsNone(hm.resolve_asset("../secret.txt"))

    def test_urdf_fk_and_ik_roundtrip(self) -> None:
        urdf = Path(__file__).resolve().parents[2] / "so_arm101_description" / "so_arm101.urdf"
        ik = SerialArmIK.from_urdf(urdf if urdf.is_file() else None)
        self.assertEqual(
            ik.joint_names,
            ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
        )

        q_home = np.array([0.0, -0.35, 0.70, 0.35, 0.0])
        q_goal = np.array([0.25, -0.20, 0.55, 0.25, 0.30])
        target_pos, target_rot = ik.fk(q_goal)

        q_sol = ik.solve_ik(target_pos, target_rot, q_home, orientation_weight=0.35, max_iters=60)
        pos_sol, _ = ik.fk(q_sol)
        self.assertLess(np.linalg.norm(pos_sol - target_pos), 2e-3)

    def test_heading_yaw_calibration_basis(self) -> None:
        B = vr_to_robot_basis_for_yaw(math.pi / 2.0)
        self.assertAlmostEqual(float(np.linalg.det(B)), 1.0, places=6)
        self.assertTrue(np.allclose(B @ np.array([-1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), atol=1e-6))
        self.assertTrue(np.allclose(B @ np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]), atol=1e-6))
        self.assertTrue(np.allclose(B @ np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), atol=1e-6))

    def test_twin_only_holds_physical_robot_then_switches_live(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Quest3LeaderConfig(
                host="127.0.0.1",
                port=0,
                cert_file="",
                key_file="",
                mode="single",
                hand="right",
                control_target="twin",
                lowpass_alpha=1.0,
                max_joint_step_rad=0.5,
                layout_file=str(Path(tmp) / "layout.json"),
            )
            leader = Quest3Leader(cfg)
            _mock_connected(leader)

            a0 = leader.get_action()
            with leader._server._state.lock:
                leader._server._state.frames["right"] = ControllerFrame(
                    hand="right", pos=(0.0, 0.0, 0.0), quat=(0.0, 0.0, 0.0, 1.0), grip=1.0, trigger=0.0, timestamp=time.monotonic()
                )
            leader.get_action()

            with leader._server._state.lock:
                leader._server._state.frames["right"] = ControllerFrame(
                    hand="right", pos=(0.0, 0.0, -0.06), quat=(0.0, 0.0, 0.0, 1.0), grip=1.0, trigger=0.6, timestamp=time.monotonic()
                )
            a_twin = leader.get_action()
            self.assertEqual(a_twin, a0)
            self.assertAlmostEqual(leader._channels["right"].gripper_pos, 40.0, places=5)

            leader._handle_ar_command({"action": "set_control_target", "target": "robot"})
            a_live = leader.get_action()
            self.assertAlmostEqual(a_live["gripper.pos"], 40.0, places=5)
            self.assertTrue(any(abs(a_live[k] - a0[k]) > 1e-3 for k in ("shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos")))

    def test_bimanual_mode_action_features_and_independent_arms(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Quest3LeaderConfig(
                host="127.0.0.1",
                port=0,
                cert_file="",
                key_file="",
                mode="bimanual",
                control_target="robot",
                lowpass_alpha=1.0,
                max_joint_step_rad=0.5,
                layout_file=str(Path(tmp) / "bi_layout.json"),
            )
            leader = Quest3Leader(cfg)
            _mock_connected(leader)

            self.assertIn("left_shoulder_pan.pos", leader.action_features)
            self.assertIn("right_shoulder_pan.pos", leader.action_features)

            with leader._server._state.lock:
                leader._server._state.frames["left"] = ControllerFrame(
                    hand="left", pos=(0.0, 0.0, 0.0), quat=(0.0, 0.0, 0.0, 1.0), grip=0.0, trigger=0.2, timestamp=time.monotonic()
                )
                leader._server._state.frames["right"] = ControllerFrame(
                    hand="right", pos=(0.0, 0.0, 0.0), quat=(0.0, 0.0, 0.0, 1.0), grip=0.0, trigger=0.8, timestamp=time.monotonic()
                )
            act = leader.get_action()
            self.assertAlmostEqual(act["left_gripper.pos"], 80.0, places=5)
            self.assertAlmostEqual(act["right_gripper.pos"], 20.0, places=5)

    def test_live_robot_telemetry_tap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Quest3LeaderConfig(
                host="127.0.0.1",
                port=0,
                cert_file="",
                key_file="",
                layout_file=str(Path(tmp) / "tel_layout.json"),
            )
            leader = Quest3Leader(cfg)
            robot = _FakeRobot()
            leader.attach_robot(robot)

            obs = robot.get_observation()
            self.assertEqual(robot.calls, 1)
            self.assertIn("front", obs)

            tel = leader._camera_bridge.get_latest_robot_telemetry()
            self.assertIn("so101_test", tel["joints"])
            self.assertEqual(tel["joints"]["so101_test"]["shoulder_pan.pos"], 12.5)
            self.assertEqual(tel["joints"]["so101_test"]["gripper.pos"], 45.0)
            self.assertNotIn("front", tel["joints"]["so101_test"])

            # In TWIN mode, get_action() must mirror the physical robot's actual resting pose (never jump to home)
            _mock_connected(leader)
            act = leader.get_action()
            self.assertAlmostEqual(act["shoulder_pan.pos"], 12.5, places=5)
            self.assertAlmostEqual(act["gripper.pos"], 45.0, places=5)

            # Graceful shutdown disables motor torque and raises KeyboardInterrupt on main thread
            leader._handle_ar_command({"action": "shutdown"})
            with self.assertRaises(KeyboardInterrupt):
                leader.get_action()
            self.assertTrue(robot.bus.torque_disabled)

    def test_auto_2048_calibration_zero_alignment(self) -> None:
        class _Cal:
            def __init__(self, r_min: int, r_max: int) -> None:
                self.range_min = r_min
                self.range_max = r_max

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Quest3LeaderConfig(
                host="127.0.0.1",
                port=0,
                cert_file="",
                key_file="",
                control_target="robot",
                use_degrees=True,
                align_calibration_zero=True,
                layout_file=str(Path(tmp) / "cal_layout.json"),
            )
            leader = Quest3Leader(cfg)
            robot = _FakeRobot()
            robot.calibration = {"shoulder_lift": _Cal(818, 2617)}  # mid = 1717.5 -> +29.05 deg to hit 2048
            leader.attach_robot(robot)
            _mock_connected(leader)

            act = leader.get_action()
            expected_deg = (2048.0 - 1717.5) * 360.0 / 4095.0
            self.assertAlmostEqual(act["shoulder_lift.pos"], expected_deg, places=3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
