"""STEP import helper for Operandi (kit API 1, helper protocol 1).

    step-helper import <input.step> <output.usda>

Runs qk_cad's pipeline on a STEP file and writes a USD stage Operandi reads:

    step0  parse the STEP text, assembly tree, find repeated parts (dedup)
    step0  write one small STEP file per unique part (prototype)
    step1  load each prototype with OpenCascade, zero it on its frame
    step2  mesh it (lod0: chord tolerance + angle), optionally as a
           Catmull-Clark cage with creases on the CAD's hard edges
    usda   write the hierarchy; repeated parts are instanceable references
           to one prototype, so Operandi makes them Mesh Instances

The import dialog's options (kit.toml's [[importer.option]]) arrive as
JSON in the file OPERANDI_KIT_OPTIONS names and win over settings.toml in
the kit folder (OPERANDI_KIT_DIR), which holds the rest; without either
qk_cad's defaults apply. Progress is printed as `progress: <0..1> <stage>`
lines while it works, notes for the user as `note:` lines at the end;
errors go to stderr with a non-zero exit (docs/KITS.md).
Temporary files go next to the output file only (the folder Operandi
gives the helper and deletes afterwards).
"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "qk_cad"))
sys.path.insert(0, str(HERE))

PROTOCOL = "1"

#: qk_cad's defaults (index.cfg of qk_cad 1.66.6), used for every key
#: settings.toml doesn't set.
DEFAULTS: Dict[str, object] = {
    "tolerance_mm": 0.05,      # qk_mesh_tolerance: chord deviation of lod0
    "angle_deg": 11.5,         # qk_mesh_angle: angle between normals
    "subd": False,             # qk_mesh_polys = subd
    "polys": "triangles",      # qk_mesh_polys when subd is off
    "dedup_tolerance": 0.05,   # step0_tolerance (mm)
    "proto_frame": "assembly",  # step0_proto_frame
    "split_solids": False,     # step0_split_solids
    "subd_edges": "crease",    # qk_mesh_subd_edges: crease | support | support2
    "subd_width": 0.2,         # qk_mesh_subd_width (mm, support edges)
    "subd_cage": 2.0,          # qk_mesh_subd_cage
    "planes": "balanced",      # qk_mesh_planes
    "uvs": "metric",           # qk_mesh_uvs: metric | packed | off
    "jobs": 0,                 # step0_jobs: 0 = cores - 1, 1 = one process
    "reserve_gb": 2.0,         # memory kept free by step0's guard
    "structure_only": False,   # hierarchy, names, placements, box per part
    "instances": True,         # repeated parts as instances (else copies)
    "up_axis": "Z",            # the STEP file's up axis: Z (CAD) or Y
}

POLYS = ("triangles", "quads", "ngons", "subd")

#: The Import dialog's choice lists (kit.toml), by index, as settings
#: values. Keep them in the order of the `choices` there.
CHOICES: Dict[str, tuple] = {
    "polys": POLYS,
    "up_axis": ("Z", "Y"),
    "subd_edges": ("crease", "support", "support2"),
    "planes": ("off", "light", "balanced", "quads", "ordered"),
    "uvs": ("metric", "packed", "off"),
    "proto_frame": ("assembly", "cad", "principal"),
}


class HelperError(Exception):
    """A message for the user; the helper exits with it on stderr."""


# ------------------------------------------------------------------ settings

def load_settings(kit_dir: Optional[str]) -> Dict[str, object]:
    """DEFAULTS, overridden by `settings.toml` in the kit folder."""
    settings = dict(DEFAULTS)
    if not kit_dir:
        return settings
    path = Path(kit_dir) / "settings.toml"
    if not path.is_file():
        return settings
    import tomllib
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise HelperError("settings.toml can't be read: %s" % exc)
    data = data.get("step_import", data)
    for key, value in data.items():
        if key not in DEFAULTS:
            raise HelperError("settings.toml: unknown setting %r (known: %s)"
                              % (key, ", ".join(sorted(DEFAULTS))))
        want = type(DEFAULTS[key])
        if want is float and isinstance(value, int) and not isinstance(value, bool):
            value = float(value)
        if not isinstance(value, want) or (want is int and isinstance(value, bool)):
            raise HelperError("settings.toml: %s must be a %s, not %r"
                              % (key, want.__name__, value))
        settings[key] = value
    for key, names in CHOICES.items():
        if settings[key] not in names:
            raise HelperError("settings.toml: %s must be one of %s" % (key, ", ".join(names)))
    for key in ("tolerance_mm", "angle_deg", "dedup_tolerance", "subd_cage"):
        if not float(settings[key]) > 0:
            raise HelperError("settings.toml: %s must be above 0" % key)
    return settings


def apply_options(settings: Dict[str, object], path: Optional[str]) -> Dict[str, object]:
    """`settings` with the import dialog's option values over them. Options
    use Operandi's units (metres, radians); settings use mm and degrees."""
    if not path:
        return settings
    import json
    try:
        options = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HelperError("The import options can't be read: %s" % exc)
    settings = dict(settings)
    for key, value in options.items():
        if key == "content":
            settings["structure_only"] = int(value) == 1
        elif key == "tolerance":
            settings["tolerance_mm"] = float(value) * 1000.0
        elif key == "angle":
            settings["angle_deg"] = math.degrees(float(value))
        elif key == "subd":
            settings["subd"] = bool(value)
        elif key == "dedup":
            settings["instances"] = bool(value)
        elif key == "dedup_tolerance":
            settings["dedup_tolerance"] = float(value) * 1000.0
        elif key == "polys":
            # One list with SubD last; SubD is its own setting in
            # settings.toml, so the polygon kind stays as it was there.
            name = choice(key, value)
            settings["subd"] = name == "subd"
            if name != "subd":
                settings["polys"] = name
        elif key in CHOICES:
            settings[key] = choice(key, value)
        elif key == "subd_width":
            settings["subd_width"] = float(value) * 1000.0
        elif key == "subd_cage":
            settings["subd_cage"] = float(value)
        elif key == "split_solids":
            settings["split_solids"] = bool(value)
        elif key == "include":
            # The parts picked in the Import dialog's tree, by the ids
            # `structure` gave them; absent means every part.
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                raise HelperError("include must be a list of part ids")
            settings["include"] = list(value)
        else:
            raise HelperError("Unknown import option %r" % key)
    for key in ("tolerance_mm", "angle_deg", "dedup_tolerance"):
        if not float(settings[key]) > 0:
            raise HelperError("The %s must be above 0" % key.split("_")[0])
    if not float(settings["subd_cage"]) >= 1:
        raise HelperError("The SubD cage factor must be 1 or more")
    if not float(settings["subd_width"]) > 0:
        raise HelperError("The support loop width must be above 0")
    return settings


def choice(key: str, value) -> str:
    """The settings value of choice option `key` at index `value`."""
    names = CHOICES[key]
    try:
        index = int(value)
    except (TypeError, ValueError):
        index = -1
    if not 0 <= index < len(names):
        raise HelperError("Import option %s: no choice %r" % (key, value))
    return names[index]


def progress(fraction: float, stage: str) -> None:
    """One progress line for Operandi's import window."""
    print("progress: %.3f %s" % (max(0.0, min(1.0, fraction)), stage), flush=True)


def box_mesh(box_mm) -> Dict[str, object]:
    """A part's bounding box as six quads, for a structure-only import."""
    (x0, y0, z0), (x1, y1, z1) = box_mm
    points = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
              (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    polygons = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4],
                [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    return {"points": points, "polygons": polygons, "normals": None, "uvs": None,
            "creases": [], "corners": [], "scheme": "none", "welded": True,
            "fitted": None, "open_edges": 0, "problems": [],
            "seconds": {"load": 0.0, "mesh": 0.0, "subd": 0.0}}


def polys_of(settings: Dict[str, object]) -> str:
    return "subd" if settings["subd"] else str(settings["polys"])


def configure(settings: Dict[str, object]) -> None:
    """Module switches of step2, as qk_cad's step2.cli._configure sets
    them (both directions, every run)."""
    from step2 import ebene, floater, grid, subd, symmetrie, uv
    grid.TRIM = grid.PATCH = grid.CLIP = True
    symmetrie.AN = True
    ebene.stufe_setzen(str(settings["planes"]))
    edges = str(settings["subd_edges"])
    subd.KANTEN = "stuetz" if edges in ("support", "support2") else "crease"
    subd.STUETZ_STUFEN = 2 if edges == "support2" else 1
    subd.STUETZ_MM = max(float(settings["subd_width"]), 1e-4)
    subd.NETZ_FAKTOR = max(1.0, float(settings["subd_cage"]))
    uv.modus_setzen(str(settings["uvs"]))
    uv.PARTS = True
    floater.MAX_MM = 0.0
    floater.GRAVUR_MM = 0.0


# ------------------------------------------------------------------ meshing

def mesh_prototype(source: str, frame: Optional[Dict], settings: Dict[str, object]
                   ) -> Dict[str, object]:
    """Loads one prototype's STEP file, zeroes it on `frame` and meshes it.

    Returns points (mm), polygons (lists of point indices from 0), per
    corner normals and UVs where the mesher made them, crease edges
    (point pairs from 0), the scheme, a check summary and the seconds per
    stage (load, mesh, subd)."""
    from step1 import frame as frame_mod
    from step2 import obj
    from step2.pipeline_occ import load_shape
    t0 = time.perf_counter()
    shape = load_shape(source)
    if frame:
        shape = frame_mod.apply(shape, frame_mod.canonical_matrix(frame))
    t1 = time.perf_counter()
    polys = polys_of(settings)
    deflection = float(settings["tolerance_mm"])
    angle = math.radians(float(settings["angle_deg"]))
    # obj._netz_einzeln in two steps, so the cage's time is its own.
    points, normals, faces, stats = obj._mesh_checked(
        shape, deflection, angle, 1.0, "Z", polys, True, True)
    t2 = time.perf_counter()
    creases: List = []
    corners: List = []
    sinfo = None
    if obj.is_subd(polys) and faces:
        points, faces, creases, corners, sinfo = obj._subd(
            points, faces, stats, 1.0, normals, shape=shape, up="Z")
    t3 = time.perf_counter()

    welded = obj._is_welded(faces)
    polygons = [[(c[0] - 1) if welded else c for c in f] for f in faces]
    corner_normals = None
    if welded and normals and polys != "subd":
        corner_normals = [[normals[c[1] - 1] for c in f] for f in faces]
    elif not welded and normals and polys != "subd":
        corner_normals = [[normals[c] for c in f] for f in faces]
    uvs = None
    uv_values, poly_uv = stats.get("uv"), stats.get("poly_uv")
    if uv_values is not None and poly_uv is not None and len(poly_uv) == len(polygons) \
            and all(len(a) == len(b) for a, b in zip(poly_uv, polygons)):
        uvs = (uv_values, poly_uv)
    return {
        "points": [tuple(map(float, p)) for p in points],
        "polygons": polygons,
        "normals": corner_normals,
        "uvs": uvs,
        "creases": [tuple(e) for e in creases],
        "corners": list(corners),
        "scheme": "catmullClark" if polys == "subd" else "none",
        "welded": welded,
        "fitted": bool(sinfo and sinfo.get("fitted", True)) if sinfo is not None else None,
        "open_edges": int(stats.get("open_edges") or 0),
        "problems": obj._problems(stats),
        "seconds": {"load": t1 - t0, "mesh": t2 - t1, "subd": t3 - t2},
    }


def _mesh_task(task):
    """One prototype in a worker process (settings travel with the task)."""
    configure(task["settings"])
    try:
        return task["index"], mesh_prototype(task["source"], task["frame"],
                                             task["settings"]), None
    except Exception as exc:                     # reported, the rest goes on
        return task["index"], None, "%s: %s" % (type(exc).__name__, exc)


#: Where meshing starts and ends on the progress bar.
MESH_FROM, MESH_TO = 0.2, 0.92


def mesh_all(tasks: List[Dict], jobs: int) -> Dict[int, tuple]:
    """Meshes the prototypes, in `jobs` processes (0: cores - 1)."""
    if jobs <= 0:
        jobs = max(1, (os.cpu_count() or 2) - 1)
    jobs = min(jobs, len(tasks)) if tasks else 1
    results: Dict[int, tuple] = {}
    subd = bool(tasks and tasks[0]["settings"]["subd"])
    what = "Meshing and SubD cage" if subd else "Meshing"

    def done(index, mesh, error):
        results[index] = (mesh, error)
        n = len(results)
        progress(MESH_FROM + (MESH_TO - MESH_FROM) * n / max(len(tasks), 1),
                 "%s: %d of %d parts" % (what, n, len(tasks)))

    progress(MESH_FROM, "%s: 0 of %d parts" % (what, len(tasks)))
    if jobs <= 1:
        for task in tasks:
            done(*_mesh_task(task))
        return results
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    # Big parts first, so one long part doesn't run alone at the end.
    order = sorted(tasks, key=lambda t: -t["weight"])
    try:
        pool = ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn"))
    except (OSError, NotImplementedError):
        # No process pool here (a sandbox without semaphores): one process.
        return mesh_all(tasks, 1)
    from concurrent.futures import as_completed
    with pool:
        for future in as_completed([pool.submit(_mesh_task, t) for t in order]):
            done(*future.result())
    return results


# ------------------------------------------------------------------ structure

def part_id(inst: Dict) -> str:
    """A placed part's id in the structure tree and in `include`: its
    occurrence path (or product definition) and solid number. It depends
    only on the file, not on the settings, so the same file gives the same
    ids in `structure` and in `import`."""
    occ = inst.get("occ") or "pd%s" % inst.get("pd")
    solid = inst.get("solid")
    return "%s#%s" % (occ, 0 if solid is None else solid)


def parent_of(inst: Dict, assemblies: Dict) -> Optional[str]:
    """The assembly key a placed part sits in (None: the top)."""
    occ = inst.get("occ")
    parent = occ.rsplit("/", 1)[0] if occ and "/" in occ else None
    return parent if parent in assemblies else None


def structure_nodes(man, root_name: str) -> Dict:
    """The assembly tree as kit structure JSON (docs/KITS.md, "Choosing
    parts"): one node per assembly and per placed part, depth first in the
    file's order, each with its parent's id."""
    asm = {a["key"]: a for a in man.assemblies}
    protos = {p["index"]: p for p in man.prototypes}
    copies: Dict[int, int] = {}
    for inst in man.instances:
        copies[inst["prototype"]] = copies.get(inst["prototype"], 0) + 1
    children: Dict[Optional[str], List] = {}
    for a in man.assemblies:
        children.setdefault(a.get("parent") if a.get("parent") in asm else None,
                            []).append(("asm", a))
    for inst in man.instances:
        children.setdefault(parent_of(inst, asm), []).append(("part", inst))
    nodes: List[Dict] = []

    def walk(parent: Optional[str]) -> None:
        for kind, rec in children.get(parent, []):
            if kind == "asm":
                nodes.append({"id": "a:" + rec["key"], "parent": None if parent is None
                              else "a:" + parent, "name": rec.get("name") or "Assembly",
                              "kind": "assembly"})
                walk(rec["key"])
                continue
            proto = protos.get(rec["prototype"], {})
            nodes.append({"id": part_id(rec),
                          "parent": None if parent is None else "a:" + parent,
                          "name": rec.get("name") or proto.get("name") or "Part",
                          "kind": "part", "prototype": rec["prototype"],
                          "copies": copies.get(rec["prototype"], 1),
                          "faces": int(proto.get("faces") or 0)})
    walk(None)
    return {"version": 1, "name": root_name,
            "parts": sum(1 for n in nodes if n["kind"] == "part"), "nodes": nodes}


def structure(input_path: str, output_path: str, settings: Dict[str, object]) -> Dict:
    """`structure <in> <out.json>`: the tree only, from the text pass and
    the repeated-part search; nothing is meshed."""
    from step0 import guard
    from step0.pipeline import analyse
    import json

    if not os.path.isfile(input_path):
        raise HelperError("No such file: %s" % input_path)
    t0 = time.perf_counter()
    progress(0.05, "Reading the assembly")
    try:
        res = analyse(input_path,
                      tol_spectrum=float(settings["dedup_tolerance"]),
                      tol_confirm=float(settings["dedup_tolerance"]),
                      proto_frame=str(settings["proto_frame"]),
                      split_solids=bool(settings["split_solids"]),
                      memory_guard=True, reserve_gb=float(settings["reserve_gb"]),
                      verbose=False)
    except guard.MemoryGuardError as exc:
        raise HelperError(str(exc).splitlines()[0])
    except Exception as exc:
        raise HelperError("The STEP file can't be read: %s: %s"
                          % (type(exc).__name__, exc))
    res.sf.close()
    tree = structure_nodes(res.manifest, Path(input_path).stem)
    if not tree["parts"]:
        raise HelperError("The STEP file holds no solid geometry")
    Path(output_path).write_text(json.dumps(tree, ensure_ascii=False), encoding="utf-8")
    progress(1.0, "Done")
    return {"notes": ["%d parts in %d assemblies"
                      % (tree["parts"], len(tree["nodes"]) - tree["parts"])],
            "timings": {"total": time.perf_counter() - t0}}


def apply_include(man, include: Optional[List[str]]) -> int:
    """Leaves out every placed part whose id isn't in `include`, and every
    unique part no placed part uses any more (so it isn't meshed). Returns
    how many placed parts are left."""
    if include is None:
        return len(man.instances)
    wanted = set(include)
    used = set()
    for inst in man.instances:
        if part_id(inst) not in wanted:
            inst["include"] = False
        if inst.get("include", True):
            used.add(inst["prototype"])
    for proto in man.prototypes:
        if proto["index"] not in used:
            proto["include"] = False
    return sum(1 for i in man.instances if i.get("include", True))


# ------------------------------------------------------------------ pipeline

def run(input_path: str, output_path: str, settings: Dict[str, object]) -> Dict:
    """The whole import. Returns notes and the seconds per stage."""
    from step0 import guard
    from step0.pipeline import analyse
    from step0.split import split_prototypes
    import usda

    if not os.path.isfile(input_path):
        raise HelperError("No such file: %s" % input_path)
    configure(settings)
    timings: Dict[str, float] = {}
    work = Path(output_path).parent / "step_import_work"
    work.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    progress(0.02, "Reading the STEP file and finding repeated parts")
    try:
        res = analyse(input_path,
                      tol_spectrum=float(settings["dedup_tolerance"]),
                      tol_confirm=float(settings["dedup_tolerance"]),
                      proto_frame=str(settings["proto_frame"]),
                      split_solids=bool(settings["split_solids"]),
                      memory_guard=True, reserve_gb=float(settings["reserve_gb"]),
                      verbose=False)
    except guard.MemoryGuardError as exc:
        raise HelperError(str(exc).splitlines()[0])
    except HelperError:
        raise
    except Exception as exc:
        raise HelperError("The STEP file can't be read: %s: %s"
                          % (type(exc).__name__, exc))
    t = res.timings
    timings["parse"] = t.get("parse", 0.0) + t.get("assembly", 0.0)
    timings["dedup"] = t.get("features", 0.0) + t.get("colours", 0.0) + t.get("dedup", 0.0)
    man = res.manifest
    if not man.prototypes:
        raise HelperError("The STEP file holds no solid geometry")
    if apply_include(man, settings.get("include")) == 0:
        res.sf.close()
        raise HelperError("No parts are chosen")

    t1 = time.perf_counter()
    if settings["structure_only"]:
        res.sf.close()
        progress(0.9, "Writing USD (structure only)")
        boxes = {p["index"]: box_mesh(p["box_mm"]) for p in man.prototypes
                 if p.get("include", True) and p.get("box_mm")}
        if not boxes:
            raise HelperError("The STEP file holds no solid geometry")
        written = usda.write_stage(output_path, man, boxes,
                                   root_name=Path(input_path).stem,
                                   want_instances=bool(settings["instances"]),
                                   up_axis=str(settings["up_axis"]))
        timings["usd"] = time.perf_counter() - t1
        timings["total"] = time.perf_counter() - t0
        progress(1.0, "Done")
        return {"notes": ["%d parts, %d unique, structure only: each part is its "
                          "bounding box" % (written["placed"], len(boxes))],
                "timings": timings, "written": written, "manifest": man, "meshes": boxes}
    progress(0.15, "Writing one file per unique part")
    try:
        split_prototypes(res.sf, res.assembly, res.groups, str(work / "prototypes"))
    finally:
        res.sf.close()                           # the STEP text is done with
    timings["split"] = time.perf_counter() - t1

    tasks = []
    for proto in man.prototypes:
        if not proto.get("include", True):
            continue
        source = work / "prototypes" / ("proto_%04d" % proto["index"]) / "part.stp"
        if not source.is_file():
            continue
        tasks.append({"index": proto["index"], "source": str(source),
                      "frame": proto.get("frame"), "settings": settings,
                      "weight": int(proto.get("faces") or 0)})
    t2 = time.perf_counter()
    meshes = mesh_all(tasks, int(settings["jobs"]))
    wall = time.perf_counter() - t2
    for stage in ("load", "mesh", "subd"):
        timings[stage] = sum(m["seconds"][stage] for m, _e in meshes.values() if m)
    timings["mesh_wall"] = wall

    notes: List[str] = []
    failed = [(i, e) for i, (m, e) in meshes.items() if m is None]
    for index, error in failed[:3]:
        name = next((p["name"] for p in man.prototypes if p["index"] == index), index)
        notes.append("part %s could not be meshed (%s)" % (name, error[:120]))
    if len(failed) > 3:
        notes.append("%d more parts could not be meshed" % (len(failed) - 3))
    good = {i: m for i, (m, _e) in meshes.items() if m is not None}
    if not good:
        raise HelperError("None of the %d parts could be meshed" % len(meshes))

    t3 = time.perf_counter()
    progress(MESH_TO, "Writing USD")
    written = usda.write_stage(output_path, man, good,
                               root_name=Path(input_path).stem,
                               want_instances=bool(settings["instances"]),
                                   up_axis=str(settings["up_axis"]))
    timings["usd"] = time.perf_counter() - t3
    progress(1.0, "Done")
    timings["total"] = time.perf_counter() - t0

    subd = polys_of(settings) == "subd"
    notes.insert(0, "%d parts, %d unique (%d placed as instances)%s"
                 % (written["placed"], len(good), written["instanced"],
                    ", Catmull-Clark with %d creases" % written["creases"] if subd else ""))
    open_edges = sum(m["open_edges"] for m in good.values())
    if open_edges:
        notes.append("%d open edges in the meshed parts" % open_edges)
    for w in man.warnings[:3]:
        notes.append("STEP: " + w.splitlines()[0][:200])
    return {"notes": notes, "timings": timings, "written": written,
            "manifest": man, "meshes": good}


def main(argv: List[str]) -> int:
    if len(argv) != 4 or argv[1] not in ("import", "structure"):
        print("usage: step-helper import <input.step> <output.usda>\n"
              "       step-helper structure <input.step> <output.json>", file=sys.stderr)
        return 2
    protocol = os.environ.get("OPERANDI_KIT_PROTOCOL")
    if protocol != PROTOCOL:
        print("This helper speaks kit helper protocol %s, Operandi asked for %s"
              % (PROTOCOL, protocol or "none"), file=sys.stderr)
        return 2
    try:
        settings = apply_options(load_settings(os.environ.get("OPERANDI_KIT_DIR")),
                                 os.environ.get("OPERANDI_KIT_OPTIONS"))
        result = (structure if argv[1] == "structure" else run)(argv[2], argv[3], settings)
    except HelperError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except Exception as exc:                     # last line says what broke
        import traceback
        traceback.print_exc()
        print("STEP import failed: %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        return 1
    for line in result["notes"]:
        print("note: " + line)
    t = result["timings"]
    print("note: seconds: " + ", ".join(
        "%s %.2f" % (k, t[k]) for k in ("parse", "dedup", "split", "load", "mesh",
                                        "subd", "usd", "total") if k in t))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
