# qk_cad (excerpt)

The STEP analysis and meshing code of **qk_cad 1.66.6**, a Modo kit for
preparing CAD data, written by Leonard Billeke and brought into Operandi under
GPL-3.0-or-later by its author (Operandi's docs/CLEAN_ROOM.md, section 2: a kit
whose author brings it in). It is pure Python on numpy and OpenCascade
(OCP); nothing here imports Modo's API (`lx`, `lxu`, `lxifc`, `modo`).

| Package | What | Taken |
|---|---|---|
| `step0` | STEP text parser, assembly tree, duplicate detection (dedup), manifest, prototype chunks | all of `libs/step0` |
| `step1` | OCC binding layer, zeroing a prototype on its canonical frame | `occ.py`, `frame.py` |
| `step2` | lod0 meshing with OpenCascade, welded, structured grids, the SubD control cage (`subd.py`, `SUBD_REV` 9) | `obj.py` and everything it imports |

Left out: the Modo side (`lxserv`, `scripts`), screws, qkWeld, the circuit
router, rigauto, MoI, LOD1-3 (holes filter), rods, the replicator and
build modes, defeaturing (`step1.clean`, `chamfer`, `pipeline`) and the
batch pipelines and command lines of step1/step2.

Changes against 1.66.6: `step1/__init__.py` and `step2/__init__.py` only
import what is here, and comments that named customer files or part
numbers say "Kundenmodell", "Teil", "Lochscheibe" or "Testmodell B/C/D"
instead (comments only). The code is otherwise unchanged, comments (German)
included, so later qk_cad versions can be compared file by file.
`helper/operandi_step.py` drives it.
