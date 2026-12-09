# `lerobot_teleoperator_quest3`

Standalone LeRobot teleoperator plugin that turns **Meta Quest 3 controller(s)** into a single-arm or bimanual virtual leader arm with:

- **Digital Twin Only vs Live Robot switching** — start safely in **Twin Only** mode (physical follower arm stays stationary while you test in AR), then tap **Switch → LIVE ROBOT** on the AR dock to smoothly engage the physical arm.
- **Holistic URDF robot model loading** — parses and serves the complete URDF (all links, STL visual meshes, materials/colors, inertial mass/inertia tensors, joint limits, and transmissions) directly over the same HTTPS port (`8443`) for any robot model (`--teleop.urdf_path=...`).
- **In-AR calibration wizard** — pick **Left**, **Right**, or **Bimanual** controller(s) and calibrate **Front (+X)** to where you are facing with the Quest 3.
- **Movable LeRobot/LeLab camera panels** — auto-discovers cameras attached to your follower `Robot` (`--robot.cameras` or LeLab) and streams them as draggable, resizable 3D AR screens.
- **Pure-NumPy URDF IK** — warm-started weighted DLS IK (`<0.3 ms`/solve, zero Vuer/JAX overhead).

## Install

From `F:\lerobot` in your `lerobot` environment:

```powershell
pip install -e .\lerobot_teleoperator_quest3
```

## Run

**Single-arm SO-101 with multiple cameras (Anaconda Prompt / `cmd.exe`):**
```bat
lerobot-teleoperate --robot.type=so101_follower --robot.port=COM3 --robot.id=so101_follower --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}}" --teleop.type=quest3_leader --teleop.control_target=twin
```
*(Add as many cameras as you want — e.g. `front`, `wrist`, `top` — each automatically spawns its own movable, resizable AR screen arranged in an upper arc.)*

**Bimanual SO-101:**
```powershell
lerobot-teleoperate `
  --robot.type=bi_so_follower `
  --teleop.type=quest3_leader `
  --teleop.mode=bimanual `
  --teleop.control_target=twin
```

**Custom URDF robot model:** pass `--teleop.urdf_path=path/to/robot.urdf --teleop.base_link=... --teleop.tip_link=...`.

Open the printed `https://<your-pc-ip>:8443` URL in **Meta Quest Browser**, accept `cert.pem` once, and tap **Enter AR Workspace**.

## In-AR Controls

| Quest 3 Input | Action |
|---|---|
| **Trigger** (pointing at AR panel) | Click button (Twin/Live switch, Calibration, Cameras) or drag panel |
| **Thumbstick Y** (while dragging panel) | Resize AR panel |
| **Thumbstick Click** | Toggle LeLab AR Control Dock on/off |
| **Grip** (hold) | Engage clutch (relative 6-DoF movement in calibrated front frame) |
| **Trigger** (in open air) | Analog gripper open / close |
| **A** (right) / **X** (left) | Smoothly return arm to home pose |
| **B** (right) / **Y** (left) | Toggle 6-DoF orientation vs 3-DoF position-only |
