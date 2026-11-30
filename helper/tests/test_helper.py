"""Tests of the STEP import helper, on STEP files made here (fixtures.py).

    bin/<platform>/python/bin/python3 -I -m unittest discover -s helper/tests

(from the kit folder, after build-kit.sh). Each test writes into its own
temporary folder.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HELPER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HELPER))
sys.path.insert(0, str(HELPER / "qk_cad"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fixtures  # noqa: E402
import operandi_step  # noqa: E402
import usda  # noqa: E402


# ------------------------------------------------------- reading the stage

def parse_stage(text: str):
    """A small reader for the stages usda.py writes: each prim's path,
    kind, local matrix (column-vector), reference, mesh points and
    polygons, scheme and crease edges."""
    prims = {}
    stack = []
    pending = None
    for raw in text.splitlines():
        line = raw.strip()
        m = re.match(r'(def|class) (\w+) "(\w+)"', line)
        if m:
            pending = {"kind": m.group(2), "spec": m.group(1), "name": m.group(3),
                       "matrix": np.eye(4), "ref": None, "instanceable": False}
            continue
        if pending is not None and line.startswith("prepend references"):
            pending["ref"] = line.split("<", 1)[1].rstrip(">")
            continue
        if pending is not None and line == "instanceable = true":
            pending["instanceable"] = True
            continue
        if line == "{":
            if pending is not None:
                path = (stack[-1] if stack else "") + "/" + pending["name"]
                pending["path"] = path
                prims[path] = pending
                stack.append(path)
                pending = None
            else:                                     # a block we don't track
                stack.append(stack[-1] if stack else "")
            continue
        if line == "}":
            stack.pop()
            continue
        if not stack:
            continue
        prim = prims.get(stack[-1])
        if prim is None:
            continue
        if line.startswith("matrix4d xformOp:transform"):
            rows = re.findall(r"\(([^()]*)\)", line.split("=", 1)[1])
            usd = np.array([[float(x) for x in r.split(",")] for r in rows])
            prim["matrix"] = usd.T
        elif line.startswith("point3f[] points"):
            prim["points"] = np.array(
                [[float(x) for x in t.split(",")]
                 for t in re.findall(r"\(([^()]*)\)", line)])
        elif line.startswith("int[] faceVertexCounts"):
            prim["counts"] = [int(x) for x in re.findall(r"-?\d+", line.split("=", 1)[1])]
        elif line.startswith("int[] faceVertexIndices"):
            prim["indices"] = [int(x) for x in re.findall(r"-?\d+", line.split("=", 1)[1])]
        elif line.startswith("uniform token subdivisionScheme"):
            prim["scheme"] = line.split('"')[1]
        elif line.startswith("int[] creaseIndices"):
            ids = [int(x) for x in re.findall(r"-?\d+", line.split("=", 1)[1])]
            prim["creases"] = list(zip(ids[0::2], ids[1::2]))
        elif line.startswith("float[] creaseSharpnesses"):
            prim["sharpness"] = [float(x) for x in re.findall(r"[\d.]+", line.split("=", 1)[1])]
        elif line.startswith("normal3f[] primvars:normals"):
            prim["normals"] = True
        elif line.startswith("rel material:binding"):
            prim["material"] = line.split("<", 1)[1].rstrip(">")
    return prims


def world(prims, path):
    m = np.eye(4)
    parts = path.strip("/").split("/")
    for k in range(1, len(parts) + 1):
        p = "/" + "/".join(parts[:k])
        if p in prims:
            m = m @ prims[p]["matrix"]
    return m


def parts_of(prims):
    """(item path, world matrix, mesh prim) for every placed part."""
    out = []
    for path, prim in prims.items():
        if prim["kind"] != "Xform" or path.startswith("/Prototypes"):
            continue
        if prim["ref"]:
            mesh = next(p for q, p in prims.items()
                        if q.startswith(prim["ref"] + "/") and p["kind"] == "Mesh")
        else:
            mesh = prims.get(path + "/" + prim["name"])
            if mesh is None or mesh["kind"] != "Mesh":
                continue
        out.append((path, world(prims, path), mesh))
    return out


def world_box(matrix, points):
    p = np.c_[points, np.ones(len(points))] @ matrix.T
    return p[:, :3].min(axis=0), p[:, :3].max(axis=0)


def polygon_edges(mesh):
    edges, at = set(), 0
    for n in mesh["counts"]:
        f = mesh["indices"][at:at + n]
        at += n
        for k in range(n):
            a, b = f[k], f[(k + 1) % n]
            edges.add((min(a, b), max(a, b)))
    return edges


# ------------------------------------------------------------------- tests

class Case(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="step_kit_"))
        self.kit = self.dir / "kit"
        self.kit.mkdir()

    def settings(self, text=""):
        (self.kit / "settings.toml").write_text(text, encoding="utf-8")
        return operandi_step.load_settings(str(self.kit))

    def run_import(self, step: Path, settings_text=""):
        out = self.dir / "out" / (step.stem + ".usda")
        out.parent.mkdir(exist_ok=True)
        result = operandi_step.run(str(step), str(out), self.settings(settings_text))
        return result, parse_stage(out.read_text(encoding="utf-8")), out

    def run_helper(self, *args, protocol="1"):
        env = dict(os.environ, OPERANDI_KIT_DIR=str(self.kit))
        env.pop("OPERANDI_KIT_PROTOCOL", None)
        if protocol is not None:
            env["OPERANDI_KIT_PROTOCOL"] = protocol
        return subprocess.run([sys.executable, "-I", str(HELPER / "operandi_step.py"), *args],
                              capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL)


class Settings(Case):
    def test_no_file_means_qk_cads_defaults(self):
        self.assertEqual(operandi_step.load_settings(str(self.dir / "nowhere")),
                         operandi_step.DEFAULTS)
        self.assertEqual(operandi_step.DEFAULTS["tolerance_mm"], 0.05)
        self.assertEqual(operandi_step.DEFAULTS["angle_deg"], 11.5)

    def test_the_shipped_file_is_the_defaults(self):
        shipped = HELPER.parent / "settings.toml"
        self.assertEqual(operandi_step.load_settings(str(shipped.parent)),
                         operandi_step.DEFAULTS)

    def test_a_setting_overrides_its_default(self):
        s = self.settings("tolerance_mm = 0.2\nsubd = true\njobs = 2\n")
        self.assertEqual((s["tolerance_mm"], s["subd"], s["jobs"]), (0.2, True, 2))
        self.assertEqual(operandi_step.polys_of(s), "subd")

    def test_bad_settings_are_refused_with_a_reason(self):
        for text, word in (("tolerence_mm = 1", "unknown"), ("subd = 1", "bool"),
                           ("tolerance_mm = 0", "above 0"), ("polys = \"hex\"", "polys"),
                           ("= nonsense", "can't be read")):
            with self.assertRaises(operandi_step.HelperError) as cm:
                self.settings(text)
            self.assertIn(word, str(cm.exception), text)


class Options(Case):
    def options(self, values):
        import json
        path = self.dir / "options.json"
        path.write_text(json.dumps(values), encoding="utf-8")
        return operandi_step.apply_options(operandi_step.DEFAULTS, str(path))

    def test_dialog_options_win_and_come_in_operandis_units(self):
        s = self.options({"content": 1, "tolerance": 0.0002, "angle": 0.5,
                          "subd": True, "dedup": False, "dedup_tolerance": 0.0001})
        self.assertTrue(s["structure_only"])
        self.assertAlmostEqual(s["tolerance_mm"], 0.2)
        self.assertAlmostEqual(s["angle_deg"], 28.6478897565, places=6)
        self.assertTrue(s["subd"])
        self.assertFalse(s["instances"])
        self.assertAlmostEqual(s["dedup_tolerance"], 0.1)

    def test_polygons_up_axis_and_mesh_details_come_from_the_dialog(self):
        s = self.options({"polys": 1, "up_axis": 1, "subd_edges": 2, "planes": 4,
                          "uvs": 2, "proto_frame": 1, "split_solids": True,
                          "subd_width": 0.0005, "subd_cage": 3.0})
        self.assertEqual((s["polys"], s["subd"]), ("quads", False))
        self.assertEqual(operandi_step.polys_of(s), "quads")
        self.assertEqual((s["up_axis"], s["subd_edges"], s["planes"], s["uvs"],
                          s["proto_frame"]), ("Y", "support2", "ordered", "off", "cad"))
        self.assertTrue(s["split_solids"])
        self.assertAlmostEqual(s["subd_width"], 0.5)
        self.assertEqual(s["subd_cage"], 3.0)
        self.assertEqual(operandi_step.polys_of(self.options({"polys": 3})), "subd")

    def test_a_choice_out_of_range_is_refused(self):
        with self.assertRaises(operandi_step.HelperError):
            self.options({"polys": 4})
        with self.assertRaises(operandi_step.HelperError):
            self.options({"subd_cage": 0.5})

    def test_the_kit_toml_defaults_are_qk_cads(self):
        import tomllib
        kit = tomllib.loads((HELPER.parent / "kit.toml").read_text(encoding="utf-8"))
        values = {o["key"]: o["default"] for o in kit["importer"][0]["option"]}
        self.assertEqual(self.options(values), dict(operandi_step.DEFAULTS))

    def test_bad_options_are_refused(self):
        for values, word in (({"speed": 1}, "Unknown"), ({"tolerance": 0}, "above 0")):
            with self.assertRaises(operandi_step.HelperError) as cm:
                self.options(values)
            self.assertIn(word, str(cm.exception))

    def test_structure_only_places_boxes_without_meshing(self):
        settings = dict(operandi_step.DEFAULTS, structure_only=True)
        step = fixtures.write_assembly(self.dir)
        out = self.dir / "assembly.usda"
        result = operandi_step.run(str(step), str(out), settings)
        prims = parse_stage(out.read_text(encoding="utf-8"))
        parts = parts_of(prims)
        self.assertEqual(len(parts), 6)
        for _path, _m, mesh in parts:
            self.assertEqual(len(mesh["points"]), 8)
        self.assertEqual(result["timings"].get("mesh", 0.0), 0.0)
        # The brackets' boxes sit where the brackets do.
        brackets = [world_box(m, mesh["points"]) for path, m, mesh in parts
                    if "Bracket" in path]
        sizes = sorted(tuple(np.round(np.sort(hi - lo), 1)) for lo, hi in brackets)
        self.assertEqual(sizes, [(4.0, 12.0, 20.0)] * 3)

    def test_instances_off_gives_every_part_its_own_mesh(self):
        settings = dict(operandi_step.DEFAULTS, instances=False)
        out = self.dir / "copies.usda"
        operandi_step.run(str(fixtures.write_assembly(self.dir)), str(out), settings)
        prims = parse_stage(out.read_text(encoding="utf-8"))
        self.assertFalse([p for p in prims if p.startswith("/Prototypes")])
        self.assertEqual(len(parts_of(prims)), 6)

    def test_progress_lines_climb_to_one(self):
        step = fixtures.write_assembly(self.dir)
        r = self.run_helper("import", str(step), str(self.dir / "p.usda"))
        self.assertEqual(r.returncode, 0, r.stderr)
        steps = [l.split(" ", 2) for l in r.stdout.splitlines() if l.startswith("progress: ")]
        fractions = [float(s[1]) for s in steps]
        self.assertGreaterEqual(len(fractions), 4)
        self.assertEqual(fractions, sorted(fractions))
        self.assertEqual(fractions[-1], 1.0)
        self.assertTrue(any("of 3 parts" in s[2] for s in steps), steps)


class Structure(Case):
    """`structure` and the `include` option (docs/KITS.md, "Choosing parts")."""

    def tree(self, step):
        import json
        out = self.dir / "tree.json"
        r = self.run_helper("structure", str(step), str(out))
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(out.read_text(encoding="utf-8"))

    def test_structure_lists_assemblies_and_parts_without_meshing(self):
        step = fixtures.write_assembly(self.dir)
        tree = self.tree(step)
        self.assertEqual(tree["version"], 1)
        parts = [n for n in tree["nodes"] if n["kind"] == "part"]
        self.assertEqual(tree["parts"], len(parts))
        self.assertEqual(len(parts), 6)
        ids = [n["id"] for n in tree["nodes"]]
        self.assertEqual(len(ids), len(set(ids)), "ids are unique")
        known = set(ids)
        for n in tree["nodes"]:
            self.assertTrue(n["parent"] is None or n["parent"] in known, n)
        brackets = [n for n in parts if n["name"].startswith("Bracket")]
        self.assertEqual(len(brackets), 3)
        self.assertTrue(all(n["copies"] == 3 for n in brackets))
        legs = [n for n in tree["nodes"] if n["kind"] == "assembly"
                and n["name"].startswith("Leg")]
        self.assertEqual(len(legs), 2)
        self.assertFalse(list(self.dir.glob("*.usda")))

    def test_structure_ids_match_the_import(self):
        step = fixtures.write_assembly(self.dir)
        first = self.tree(step)
        # A looser repeat tolerance must not change the ids.
        loose = dict(operandi_step.DEFAULTS, dedup_tolerance=0.5)
        out = self.dir / "loose.json"
        operandi_step.structure(str(step), str(out), loose)
        import json
        second = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual([n["id"] for n in first["nodes"]],
                         [n["id"] for n in second["nodes"]])

    def test_include_meshes_only_the_chosen_parts(self):
        step = fixtures.write_assembly(self.dir)
        tree = self.tree(step)
        legs = {n["id"] for n in tree["nodes"]
                if n["kind"] == "assembly" and n["name"].startswith("Leg")}
        keep = [n["id"] for n in tree["nodes"] if n["kind"] == "part"
                and (n["name"].startswith("Bracket") or n["name"].startswith("Post"))]
        settings = dict(operandi_step.DEFAULTS, include=keep[:2])
        out = self.dir / "some.usda"
        result = operandi_step.run(str(step), str(out), settings)
        prims = parse_stage(out.read_text(encoding="utf-8"))
        self.assertEqual(len(parts_of(prims)), 2)
        # Unchosen unique parts aren't meshed; empty assemblies stay out.
        self.assertEqual(len(result["meshes"]), len({n["prototype"] for n in tree["nodes"]
                                                     if n["id"] in keep[:2]}))
        self.assertFalse([p for p in prims if "/Leg" in p], legs)

    def test_include_reaches_the_helper_as_an_option(self):
        s = self.options_file({"include": ["a#0", "b#1"]})
        self.assertEqual(s["include"], ["a#0", "b#1"])
        with self.assertRaises(operandi_step.HelperError):
            self.options_file({"include": "a#0"})

    def test_nothing_chosen_is_an_error(self):
        step = fixtures.write_assembly(self.dir)
        settings = dict(operandi_step.DEFAULTS, include=[])
        with self.assertRaises(operandi_step.HelperError) as cm:
            operandi_step.run(str(step), str(self.dir / "none.usda"), settings)
        self.assertIn("No parts", str(cm.exception))

    def options_file(self, values):
        import json
        path = self.dir / "options.json"
        path.write_text(json.dumps(values), encoding="utf-8")
        return operandi_step.apply_options(operandi_step.DEFAULTS, str(path))


class Protocol(Case):
    def test_an_unknown_protocol_is_refused(self):
        r = self.run_helper("import", "a.step", "a.usda", protocol="2")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("protocol", r.stderr.strip().splitlines()[-1])

    def test_a_broken_file_fails_with_a_message(self):
        bad = self.dir / "broken.step"
        bad.write_text("this is not a STEP file\n", encoding="utf-8")
        r = self.run_helper("import", str(bad), str(self.dir / "broken.usda"))
        self.assertNotEqual(r.returncode, 0)
        self.assertTrue(r.stderr.strip(), "a message on stderr")
        self.assertFalse((self.dir / "broken.usda").exists())

    def test_notes_reach_stdout(self):
        step = fixtures.write_cylinder(self.dir)
        out = self.dir / "cylinder.usda"
        r = self.run_helper("import", str(step), str(out))
        self.assertEqual(r.returncode, 0, r.stderr)
        notes = [l for l in r.stdout.splitlines() if l.startswith("note: ")]
        self.assertTrue(any("1 parts, 1 unique" in n for n in notes), notes)
        self.assertTrue(out.is_file())


class RoundedBox(Case):
    def test_polygons_keep_the_box_size_with_normals(self):
        result, prims, _ = self.run_import(fixtures.write_rounded_box(self.dir))
        [(path, m, mesh)] = parts_of(prims)
        lo, hi = world_box(m, mesh["points"])
        np.testing.assert_allclose(hi - lo, (40.0, 30.0, 20.0), atol=0.06)
        self.assertEqual(mesh["scheme"], "none")
        self.assertTrue(mesh.get("normals"))
        self.assertNotIn("creases", mesh)

    def test_subd_cage_creases_only_the_hard_rims(self):
        result, prims, _ = self.run_import(fixtures.write_rounded_box(self.dir), "subd = true\n")
        [(path, m, mesh)] = parts_of(prims)
        self.assertEqual(mesh["scheme"], "catmullClark")
        self.assertFalse(mesh.get("normals"), "a subdivision surface carries no normals")
        creases = mesh["creases"]
        self.assertTrue(creases)
        self.assertTrue(set(creases) <= polygon_edges(mesh), "creases are polygon edges")
        # The rims at the bottom and top are hard; the rounded vertical
        # corners are tangent, so nothing on the sides is creased.
        z = world_box(m, mesh["points"])[0][2]
        pts = (np.c_[mesh["points"], np.ones(len(mesh["points"]))] @ m.T)[:, :3]
        for a, b in creases:
            self.assertTrue(abs(pts[a][2] - pts[b][2]) < 1e-6
                            and min(abs(pts[a][2] - z), abs(pts[a][2] - z - 20.0)) < 0.2,
                            "crease %s-%s isn't on a rim" % (a, b))
        self.assertEqual(set(mesh["sharpness"]), {10.0})


class Cylinder(Case):
    def test_subd_creases_both_rims_not_the_seam(self):
        result, prims, _ = self.run_import(fixtures.write_cylinder(self.dir), "subd = true\n")
        [(path, m, mesh)] = parts_of(prims)
        pts = (np.c_[mesh["points"], np.ones(len(mesh["points"]))] @ m.T)[:, :3]
        zs = sorted({round(float(pts[a][2]), 3) for e in mesh["creases"] for a in e})
        self.assertEqual(len(zs), 2, zs)
        self.assertAlmostEqual(zs[1] - zs[0], 30.0, delta=0.05)
        for a, b in mesh["creases"]:
            self.assertAlmostEqual(pts[a][2], pts[b][2], places=6)


class Assembly(Case):
    def test_repeated_parts_become_one_prototype_each(self):
        result, prims, _ = self.run_import(fixtures.write_assembly(self.dir))
        parts = parts_of(prims)
        self.assertEqual(len(parts), 6)                  # 3 brackets, post, 2 feet
        refs = {}
        for path, _m, _mesh in parts:
            ref = prims[path]["ref"]
            refs.setdefault(ref, []).append(path)
        protos = [p for p in prims if p.startswith("/Prototypes/") and p.count("/") == 2]
        self.assertEqual(len(protos), 2)                 # bracket and foot
        self.assertEqual(sorted(len(v) for k, v in refs.items() if k), [2, 3])
        self.assertEqual(len(refs[None]), 1)            # the post, its own mesh
        for k in refs:
            if k:
                self.assertTrue(all(prims[p]["instanceable"] for p in refs[k]))
        self.assertEqual(prims["/Prototypes"]["spec"], "class")

    def test_instances_land_where_the_cad_put_them(self):
        result, prims, _ = self.run_import(fixtures.write_assembly(self.dir))
        brackets = sorted(
            (world_box(m, mesh["points"]) for path, m, mesh in parts_of(prims)
             if "Bracket" in path), key=lambda b: (round(b[0][1]), round(b[0][0])))
        want = []
        for x, y, z, a in fixtures.BRACKETS:
            c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
            corners = np.array([[px, py, pz] for px in (0, 20) for py in (0, 12) for pz in (0, 4)])
            r = corners @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + (x, y, z)
            want.append((r.min(axis=0), r.max(axis=0)))
        want.sort(key=lambda b: (round(b[0][1]), round(b[0][0])))
        for (lo, hi), (wlo, whi) in zip(brackets, want):
            np.testing.assert_allclose(lo, wlo, atol=0.06)
            np.testing.assert_allclose(hi, whi, atol=0.06)

    def test_the_hierarchy_keeps_the_assembly_names(self):
        result, prims, _ = self.run_import(fixtures.write_assembly(self.dir))
        names = {p.rsplit("/", 1)[1] for p in prims if not p.startswith("/Prototypes")}
        self.assertTrue({"Rig", "Leg", "Leg_2", "Bracket", "Bracket_2", "Bracket_3",
                         "Post"} <= names, names)

    def test_the_stage_states_the_chosen_up_axis(self):
        for setting, want in (("", 'upAxis = "Z"'), ('up_axis = "Y"\n', 'upAxis = "Y"')):
            _result, _prims, out = self.run_import(fixtures.write_assembly(self.dir), setting)
            self.assertIn(want, out.read_text(encoding="utf-8"), setting)

    def test_a_colour_becomes_a_linear_material(self):
        result, prims, out = self.run_import(fixtures.write_assembly(self.dir))
        post = next(p for p in prims.values() if p["name"] == "Post" and p["kind"] == "Xform")
        self.assertIn("material", post)
        text = out.read_text(encoding="utf-8")
        colour = re.search(r"diffuseColor = \(([^)]*)\)", text).group(1)
        np.testing.assert_allclose([float(v) for v in colour.split(",")],
                                   fixtures.POST_COLOUR, atol=0.01)

    def test_a_looser_dedup_tolerance_still_finds_the_same_parts(self):
        result, prims, _ = self.run_import(fixtures.write_assembly(self.dir),
                                           "dedup_tolerance = 0.5\n")
        self.assertEqual(result["written"]["placed"], 6)
        self.assertEqual(len(result["meshes"]), 3)

    def test_subd_on_instances_writes_creases_once_per_prototype(self):
        result, prims, _ = self.run_import(fixtures.write_assembly(self.dir), "subd = true\n")
        for path, prim in prims.items():
            if prim["kind"] == "Mesh":
                self.assertEqual(prim["scheme"], "catmullClark", path)
        self.assertGreater(result["written"]["creases"], 0)


class Matrices(unittest.TestCase):
    def test_usd_matrices_are_row_vector_with_translation_last(self):
        m = np.eye(4)
        m[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]     # 90 degrees about Z
        m[:3, 3] = (5, 6, 7)
        text = usda.matrix_text(m)
        rows = [[float(x) for x in r.split(",")] for r in re.findall(r"\(([^()]*)\)", text)]
        self.assertEqual(rows[3], [5, 6, 7, 1])
        self.assertEqual(rows[0], [0, 1, 0, 0])            # x axis turns to +y
        p = np.array([1, 0, 0, 1]) @ np.array(rows)
        np.testing.assert_allclose(p, [5, 7, 7, 1])

    def test_prim_names_are_valid_and_unique(self):
        names = usda.Names()
        self.assertEqual(names.take("/a", "Halter 3/4\" Ø"), "Halter_3_4")
        self.assertEqual(names.take("/a", "Halter 3/4\" Ø"), "Halter_3_4_2")
        self.assertEqual(names.take("/a", "123"), "_123")
        self.assertEqual(names.take("/a", ""), "part")


class Platform(unittest.TestCase):
    def test_step0_loads_without_the_resource_module(self):
        """Windows has no `resource`; step0 must not need it to import."""
        code = ("import sys; sys.modules['resource'] = None; "
                "sys.path.insert(0, %r); import step0, step0.diag; "
                "print(step0.diag._peak_rss_mb())" % str(HELPER / "qk_cad"))
        r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "None")

    def test_no_modo_api_in_the_taken_code(self):
        pattern = re.compile(r"^\s*(import|from)\s+(lx|lxu|lxifc|modo)\b", re.M)
        for f in (HELPER / "qk_cad").rglob("*.py"):
            self.assertIsNone(pattern.search(f.read_text(encoding="utf-8")), f)


if __name__ == "__main__":
    unittest.main()
