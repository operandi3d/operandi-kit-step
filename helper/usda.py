"""Writes the imported STEP assembly as a USD text stage (.usda).

What Operandi's USD reader takes from it (crates/operandi-usd/src/import.rs):

- Stage: millimetres (`metersPerUnit = 0.001`) and Z up, as the CAD file;
  Operandi turns both into its scene's units and axis.
- Hierarchy: one Xform per assembly occurrence, local transforms, named
  after the CAD names (made into valid prim names, unique per parent).
- Parts that occur once: an Xform at its place holding its Mesh.
- Repeated parts: each occurrence is an Xform `instanceable = true` that
  references one prototype under the abstract `/Prototypes` class. The
  reader keys a mesh by its prim in the prototype, so the first
  occurrence owns the mesh and the others become its Mesh Instances.
- Meshes: `subdivisionScheme` "catmullClark" for the SubD cage (with
  creases) or "none"; normals and UVs as face-varying primvars.
- Creases: one chain per edge, sharpness 10 for qk_cad's weight 1.0
  (Operandi reads weight = sharpness / 10).
- Colours from the STEP file: a UsdPreviewSurface material per colour
  (STEP's display values turned linear).

Matrices: qk_cad's are column-vector 3x4 (x' = R x + t, millimetres);
USD's are row-vector 4x4 with the translation in the fourth row, so each
is written transposed.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

#: Operandi's crease sharpness for a weight of 1 (import.rs: weight = s / 10).
SHARPNESS_PER_WEIGHT = 10.0


def prim_name(name: str, fallback: str = "part") -> str:
    """A valid USD prim name: letters, digits, `_`, not starting with a digit."""
    s = re.sub(r"[^A-Za-z0-9_]+", "_", str(name or "")).strip("_")
    if not s:
        s = fallback
    if s[0].isdigit():
        s = "_" + s
    return s


class Names:
    """Unique prim names per parent path."""

    def __init__(self) -> None:
        self.used: Dict[str, set] = {}

    def take(self, parent: str, name: str, fallback: str = "part") -> str:
        base = prim_name(name, fallback)
        taken = self.used.setdefault(parent, set())
        out, n = base, 1
        while out in taken:
            n += 1
            out = "%s_%d" % (base, n)
        taken.add(out)
        return out


def _m4(m34) -> np.ndarray:
    """A 3x4 column-vector matrix as 4x4. The manifest rounds rotations to
    8 decimals; a rotation that close to orthonormal is snapped back to
    the nearest one, so items don't come in scaled by 0.9999999983."""
    m = np.eye(4)
    m[:3, :] = np.asarray(m34, dtype=float)[:3, :4]
    u, s, vt = np.linalg.svd(m[:3, :3])
    if np.all(np.abs(s - 1.0) < 1e-6):
        m[:3, :3] = u @ vt
    return m


def _fmt(v: float) -> str:
    if abs(v) < 5e-13:
        return "0"
    s = "%.9g" % v
    return s


def matrix_text(m: np.ndarray) -> str:
    """A column-vector 4x4 as USD's row-vector matrix4d literal."""
    t = m.T
    return "( %s )" % ", ".join(
        "(%s)" % ", ".join(_fmt(float(x)) for x in row) for row in t)


def _is_identity(m: np.ndarray) -> bool:
    return bool(np.allclose(m, np.eye(4), atol=1e-12))


class _Writer:
    def __init__(self) -> None:
        self.lines: List[str] = []
        self.depth = 0

    def line(self, text: str = "") -> None:
        self.lines.append("    " * self.depth + text if text else "")

    def open(self, head: str, meta: Sequence[str] = ()) -> None:
        if meta:
            self.line(head)
            self.line("(")
            self.depth += 1
            for m in meta:
                self.line(m)
            self.depth -= 1
            self.line(")")
        else:
            self.line(head)
        self.line("{")
        self.depth += 1

    def close(self) -> None:
        self.depth -= 1
        self.line("}")

    def xform_op(self, m: np.ndarray) -> None:
        if _is_identity(m):
            return
        self.line("matrix4d xformOp:transform = %s" % matrix_text(m))
        self.line('uniform token[] xformOpOrder = ["xformOp:transform"]')


def _flat(values, dims: int, digits: int = 6) -> str:
    """Tuples of `dims` numbers, e.g. "(1.5, 0.0, 2.0), (...)". Formatted
    through Python's list repr (done in C): writing big meshes number by
    number took most of the USD stage's time."""
    a = np.asarray(values, dtype=float).reshape(-1, dims).round(digits)
    a[a == 0] = 0.0                                   # no "-0.0"
    return str(a.tolist())[1:-1].replace("[", "(").replace("]", ")")


def _ints(values) -> str:
    return str([int(v) for v in values])[1:-1]


def write_mesh(w: _Writer, name: str, mesh: Dict) -> int:
    """A Mesh prim; returns the number of creases written."""
    w.open('def Mesh "%s"' % name)
    polys = mesh["polygons"]
    w.line("int[] faceVertexCounts = [%s]" % _ints(len(p) for p in polys))
    w.line("int[] faceVertexIndices = [%s]" % _ints(i for p in polys for i in p))
    w.line("point3f[] points = [%s]" % _flat(mesh["points"], 3))
    pts = np.asarray(mesh["points"], dtype=float)
    if len(pts):
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        w.line("float3[] extent = [%s]" % _flat([lo, hi], 3))
    w.line('uniform token subdivisionScheme = "%s"' % mesh["scheme"])
    if mesh["scheme"] != "none":
        w.line('uniform token interpolateBoundary = "edgeAndCorner"')
    w.line('uniform token orientation = "rightHanded"')
    if mesh.get("normals") and mesh["scheme"] == "none":
        normals = [n for f in mesh["normals"] for n in f]
        w.line("normal3f[] primvars:normals = [%s] (" % _flat(normals, 3))
        w.line('    interpolation = "faceVarying"')
        w.line(")")
    if mesh.get("uvs"):
        values, poly_uv = mesh["uvs"]
        w.line("texCoord2f[] primvars:st = [%s] (" % _flat(values, 2))
        w.line('    interpolation = "faceVarying"')
        w.line(")")
        w.line("int[] primvars:st:indices = [%s]" % _ints(i for p in poly_uv for i in p))
    creases = [tuple(e) for e in mesh.get("creases") or ()]
    if creases and mesh["scheme"] != "none":
        w.line("int[] creaseIndices = [%s]" % _ints(i for e in creases for i in e))
        w.line("int[] creaseLengths = [%s]" % _ints(2 for _ in creases))
        w.line("float[] creaseSharpnesses = [%s]"
               % ", ".join(_fmt(SHARPNESS_PER_WEIGHT * mesh.get("crease_weight", 1.0))
                           for _ in creases))
    w.close()
    return len(creases) if mesh["scheme"] != "none" else 0


def srgb_to_linear(v: float) -> float:
    """STEP colours are display (sRGB) values; USD's diffuseColor is linear."""
    v = min(max(float(v), 0.0), 1.0)
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def _colour_key(colour) -> Optional[Tuple[float, float, float]]:
    """The linear colour of a STEP colour, or None."""
    if colour is None:
        return None
    c = tuple(round(srgb_to_linear(v), 4) for v in list(colour)[:3])
    return c if len(c) == 3 else None


def write_stage(path: str, manifest, meshes: Dict[int, Dict], root_name: str,
                want_instances: bool = True, up_axis: str = "Z") -> Dict:
    """Writes `path`. `manifest` is step0's Manifest, `meshes` the meshed
    prototypes by index (from operandi_step.mesh_prototype). With
    `want_instances` off every placed part gets its own copy of the mesh.
    `up_axis` is the file's up axis as the stage states it (STEP is
    usually Z up; Operandi turns the stage so that axis points up).
    Returns counts."""
    protos = {p["index"]: p for p in manifest.prototypes}
    instances = [i for i in manifest.instances
                 if i.get("include", True) and i["prototype"] in meshes]
    count: Dict[int, int] = {}
    for inst in instances:
        count[inst["prototype"]] = count.get(inst["prototype"], 0) + 1
    if not want_instances:
        count = {k: 1 for k in count}

    # Assemblies by occurrence key; world matrices (column-vector, mm).
    asm = {a["key"]: a for a in manifest.assemblies}
    world = {k: _m4(a["matrix"]) for k, a in asm.items()}
    children: Dict[Optional[str], List] = {}
    for a in manifest.assemblies:
        children.setdefault(a.get("parent"), []).append(("asm", a["key"]))
    for n, inst in enumerate(instances):
        occ = inst.get("occ")
        parent = occ.rsplit("/", 1)[0] if occ and "/" in occ else None
        if parent not in asm:
            parent = None
        children.setdefault(parent, []).append(("inst", n))
    # An assembly with no part left in it (all left out by `include`) is
    # left out too, so no empty groups come in.
    full: Dict[str, bool] = {}

    def has_parts(key: str) -> bool:
        if key not in full:
            full[key] = any(kind == "inst" or has_parts(ref)
                            for kind, ref in children.get(key, []))
        return full[key]

    # Materials, one per colour.
    colours: Dict[Tuple[float, float, float], str] = {}
    for idx in meshes:
        key = _colour_key(protos[idx].get("colour"))
        if key is not None and key not in colours:
            colours[key] = "Colour_%02d" % (len(colours) + 1)
    root = prim_name(root_name, "step")
    names = Names()
    # Taken first, so an assembly called "Looks" gets "Looks_2" instead.
    looks = names.take("/" + root, "Looks") if colours else None

    def material_of(idx: int) -> Optional[str]:
        key = _colour_key(protos[idx].get("colour"))
        return "/%s/%s/%s" % (root, looks, colours[key]) if key is not None else None

    w = _Writer()

    # Bound on the part's Xform (an instance's own prim, outside its
    # prototype); the mesh below inherits it (ComputeBoundMaterial).
    def binding_meta(idx: int) -> List[str]:
        return ['prepend apiSchemas = ["MaterialBindingAPI"]'] if material_of(idx) else []

    def bind(idx: int) -> None:
        m = material_of(idx)
        if m:
            w.line("rel material:binding = <%s>" % m)

    w.line("#usda 1.0")
    w.line("(")
    w.line('    defaultPrim = "%s"' % root)
    w.line("    metersPerUnit = 0.001")
    w.line('    upAxis = "%s"' % ("Y" if up_axis == "Y" else "Z"))
    w.line('    doc = "STEP import (Operandi step_import kit, qk_cad pipeline)"')
    w.line(")")
    w.line()
    proto_names: Dict[int, str] = {}
    stats = {"placed": 0, "instanced": 0, "creases": 0, "prototypes": 0}

    def emit(parent_key: Optional[str], parent_path: str, parent_world: np.ndarray):
        for kind, ref in children.get(parent_key, []):
            if kind == "asm":
                if not has_parts(ref):
                    continue
                a = asm[ref]
                nm = names.take(parent_path, a.get("name"), "assembly")
                local = np.linalg.inv(parent_world) @ world[ref]
                w.open('def Xform "%s"' % nm)
                w.xform_op(local)
                emit(ref, parent_path + "/" + nm, world[ref])
                w.close()
                continue
            inst = instances[ref]
            idx = inst["prototype"]
            nm = names.take(parent_path, inst.get("name") or protos[idx]["name"], "part")
            local = np.linalg.inv(parent_world) @ _m4(inst["matrix"])
            stats["placed"] += 1
            if count[idx] > 1:
                stats["instanced"] += 1
                w.open('def Xform "%s"' % nm,
                       ["instanceable = true",
                        "prepend references = </Prototypes/%s>" % proto_names[idx]]
                       + binding_meta(idx))
                w.xform_op(local)
                bind(idx)
                w.close()
            else:
                w.open('def Xform "%s"' % nm, binding_meta(idx))
                w.xform_op(local)
                bind(idx)
                stats["creases"] += write_mesh(w, nm, meshes[idx])
                w.close()

    for idx in sorted(meshes):
        if count.get(idx, 0) > 1:
            proto_names[idx] = names.take("/Prototypes", protos[idx]["name"], "part")
    w.open('def Xform "%s"' % root)
    emit(None, "/" + root, np.eye(4))
    if colours:
        w.open('def Scope "%s"' % looks)
        for colour, nm in colours.items():
            w.open('def Material "%s"' % nm)
            w.line("token outputs:surface.connect = </%s/%s/%s/Surface.outputs:surface>"
                   % (root, looks, nm))
            w.open('def Shader "Surface"')
            w.line('uniform token info:id = "UsdPreviewSurface"')
            w.line("color3f inputs:diffuseColor = (%s)" % ", ".join(_fmt(c) for c in colour))
            w.line("float inputs:roughness = 0.4")
            w.line("token outputs:surface")
            w.close()
            w.close()
        w.close()
    w.close()
    if proto_names:
        w.line()
        # Abstract: not drawn, not imported; only referenced.
        w.open('class Xform "Prototypes"')
        for idx, nm in proto_names.items():
            w.open('def Xform "%s"' % nm)
            stats["creases"] += write_mesh(w, nm, meshes[idx])
            w.close()
        w.close()
    text = "\n".join(w.lines) + "\n"
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    stats["prototypes"] = len(proto_names)
    return stats
