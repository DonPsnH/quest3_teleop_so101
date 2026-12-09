"""Holistic URDF robot model parser for the Quest 3 AR digital twin.

Extracts complete robot metadata from any URDF file:
- All materials (global and per-visual RGBA colors)
- All links with all visuals (meshes + box/cylinder/sphere primitives), collisions, and inertial properties
- All joints (revolute, continuous, prismatic, fixed) with origins, axes, and effort/velocity/position limits
- All transmissions / actuators
- Safe asset path resolution for serving mesh files over the plugin's HTTPS server
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET


def _parse_floats(raw: str | None, default: list[float]) -> list[float]:
    if not raw:
        return list(default)
    try:
        vals = [float(x) for x in raw.split()]
        return vals if len(vals) == len(default) else list(default)
    except ValueError:
        return list(default)


def _parse_origin(el: ET.Element | None) -> dict[str, list[float]]:
    if el is None:
        return {"xyz": [0.0, 0.0, 0.0], "rpy": [0.0, 0.0, 0.0]}
    return {
        "xyz": _parse_floats(el.attrib.get("xyz"), [0.0, 0.0, 0.0]),
        "rpy": _parse_floats(el.attrib.get("rpy"), [0.0, 0.0, 0.0]),
    }


def _parse_geometry(geom_el: ET.Element | None) -> dict[str, Any] | None:
    if geom_el is None:
        return None
    mesh_el = geom_el.find("mesh")
    if mesh_el is not None:
        filename = mesh_el.attrib.get("filename", "")
        # Strip package://<pkg>/ prefix if present so relative path resolves against URDF dir
        if filename.startswith("package://"):
            parts = filename[len("package://") :].split("/", 1)
            filename = parts[1] if len(parts) > 1 else parts[0]
        filename = filename.replace("\\", "/").lstrip("/")
        scale = _parse_floats(mesh_el.attrib.get("scale"), [1.0, 1.0, 1.0])
        return {"type": "mesh", "filename": filename, "url": f"/assets/{filename}", "scale": scale}

    box_el = geom_el.find("box")
    if box_el is not None:
        return {"type": "box", "size": _parse_floats(box_el.attrib.get("size"), [0.05, 0.05, 0.05])}

    cyl_el = geom_el.find("cylinder")
    if cyl_el is not None:
        return {
            "type": "cylinder",
            "radius": float(cyl_el.attrib.get("radius", 0.02)),
            "length": float(cyl_el.attrib.get("length", 0.05)),
        }

    sph_el = geom_el.find("sphere")
    if sph_el is not None:
        return {"type": "sphere", "radius": float(sph_el.attrib.get("radius", 0.02))}

    return None


@dataclass
class HolisticRobotModel:
    """Complete parsed representation of a URDF robot model + its asset root directory."""

    urdf_path: Path | None
    asset_root: Path | None
    model_dict: dict[str, Any]

    def resolve_asset(self, rel_path: str) -> Path | None:
        """Safely resolve a requested mesh asset path inside ``asset_root``."""
        if self.asset_root is None:
            return None
        clean = rel_path.lstrip("/").replace("\\", "/")
        candidate = (self.asset_root / clean).resolve()
        root = self.asset_root.resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            return None
        return candidate if candidate.is_file() else None


def load_holistic_robot_model(urdf_path: Path | str | None) -> HolisticRobotModel:
    """Parse a URDF file into a complete JSON-serializable holistic robot model."""
    if urdf_path is None:
        return HolisticRobotModel(
            urdf_path=None,
            asset_root=None,
            model_dict={
                "name": "so101_fallback",
                "has_meshes": False,
                "total_mass_kg": 0.0,
                "materials": {},
                "links": [],
                "joints": [],
                "transmissions": [],
            },
        )

    path = Path(urdf_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"URDF file not found: {path}")

    root = ET.parse(path).getroot()
    robot_name = root.attrib.get("name", path.stem)

    # 1. Global materials
    materials: dict[str, list[float]] = {}
    for mat_el in root.findall("material"):
        m_name = mat_el.attrib.get("name")
        color_el = mat_el.find("color")
        if m_name and color_el is not None:
            materials[m_name] = _parse_floats(color_el.attrib.get("rgba"), [0.75, 0.78, 0.85, 1.0])

    # 2. All links (visuals, collisions, inertial)
    links: list[dict[str, Any]] = []
    total_mass = 0.0
    has_meshes = False

    for link_el in root.findall("link"):
        l_name = link_el.attrib["name"]

        inertial_data: dict[str, Any] | None = None
        inert_el = link_el.find("inertial")
        if inert_el is not None:
            mass_el = inert_el.find("mass")
            mass = float(mass_el.attrib.get("value", 0.0)) if mass_el is not None else 0.0
            total_mass += mass
            inertia_el = inert_el.find("inertia")
            inertia = (
                {k: float(inertia_el.attrib.get(k, 0.0)) for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")}
                if inertia_el is not None
                else {}
            )
            inertial_data = {
                "origin": _parse_origin(inert_el.find("origin")),
                "mass": mass,
                "inertia": inertia,
            }

        visuals: list[dict[str, Any]] = []
        for vis_el in link_el.findall("visual"):
            geom = _parse_geometry(vis_el.find("geometry"))
            if geom is None:
                continue
            if geom.get("type") == "mesh":
                has_meshes = True
            rgba = [0.75, 0.78, 0.85, 1.0]
            mat_name = ""
            mat_el = vis_el.find("material")
            if mat_el is not None:
                mat_name = mat_el.attrib.get("name", "")
                color_el = mat_el.find("color")
                if color_el is not None:
                    rgba = _parse_floats(color_el.attrib.get("rgba"), rgba)
                elif mat_name in materials:
                    rgba = list(materials[mat_name])
            visuals.append(
                {
                    "origin": _parse_origin(vis_el.find("origin")),
                    "geometry": geom,
                    "material": mat_name,
                    "rgba": rgba,
                }
            )

        collisions_count = len(link_el.findall("collision"))
        links.append(
            {
                "name": l_name,
                "inertial": inertial_data,
                "visuals": visuals,
                "collision_count": collisions_count,
            }
        )

    # 3. All joints
    joints: list[dict[str, Any]] = []
    for joint_el in root.findall("joint"):
        parent_el = joint_el.find("parent")
        child_el = joint_el.find("child")
        if parent_el is None or child_el is None:
            continue
        axis_el = joint_el.find("axis")
        limit_el = joint_el.find("limit")
        limit_dict: dict[str, float] | None = None
        if limit_el is not None:
            limit_dict = {
                "lower": float(limit_el.attrib.get("lower", -3.14159)),
                "upper": float(limit_el.attrib.get("upper", 3.14159)),
                "effort": float(limit_el.attrib.get("effort", 0.0)),
                "velocity": float(limit_el.attrib.get("velocity", 0.0)),
            }
        joints.append(
            {
                "name": joint_el.attrib["name"],
                "type": joint_el.attrib.get("type", "fixed"),
                "parent": parent_el.attrib["link"],
                "child": child_el.attrib["link"],
                "origin": _parse_origin(joint_el.find("origin")),
                "axis": _parse_floats(axis_el.attrib.get("xyz") if axis_el is not None else None, [0.0, 0.0, 1.0]),
                "limit": limit_dict,
            }
        )

    # 4. All transmissions
    transmissions: list[dict[str, Any]] = []
    for tr_el in root.findall("transmission"):
        j_el = tr_el.find("joint")
        act_el = tr_el.find("actuator")
        red_el = act_el.find("mechanicalReduction") if act_el is not None else None
        transmissions.append(
            {
                "name": tr_el.attrib.get("name", ""),
                "joint": j_el.attrib.get("name", "") if j_el is not None else "",
                "actuator": act_el.attrib.get("name", "") if act_el is not None else "",
                "reduction": float(red_el.text) if red_el is not None and red_el.text else 1.0,
            }
        )

    model_dict = {
        "name": robot_name,
        "urdf_file": path.name,
        "has_meshes": has_meshes,
        "total_mass_kg": round(total_mass, 4),
        "materials": materials,
        "links": links,
        "joints": joints,
        "transmissions": transmissions,
    }
    return HolisticRobotModel(urdf_path=path, asset_root=path.parent, model_dict=model_dict)
