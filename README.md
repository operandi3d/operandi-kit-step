# STEP import kit for Operandi

An [Operandi](https://github.com/operandi3d/operandi) kit (kit API 2). Adds `.step` and `.stp` to **File > Import**. A helper program reads the
file with the pipeline of qk_cad 1.66.6 (a Modo kit by Leonard Billeke, brought
in by its author; see `helper/qk_cad/README.md`) and hands Operandi a USD
stage (`.usda`):

1. **Analyse** (`step0`): the STEP text is parsed without a CAD kernel:
   assembly tree, placements, and parts that repeat (dedup), also in
   "exploded" files without real STEP instances.
2. **Prototypes**: one small STEP file per unique part.
3. **Load** (`step1`): each part is read with OpenCascade and zeroed on its
   frame, so its pivot sits where the part does.
4. **Mesh** (`step2`): lod0 with a chord tolerance and an angle limit,
   welded, with structured grids on round faces. With `subd = true` the
   mesh is a Catmull-Clark cage whose limit surface lies on the CAD
   surface, with creases on the hard edges.
5. **USD**: the assembly hierarchy with its names; parts that occur once
   are meshes at their place, repeated parts instanceable references to
   one prototype, which Operandi brings in as Mesh Instances. Millimetres,
   Z up (Operandi converts both). STEP colours become materials.

The helper is Python 3.13 with cadquery-ocp (OpenCascade 7.9), numpy and
scipy, all bundled in the kit; nothing needs installing.

## Build and install

```bash
./package.sh
```

runs `build-kit.sh` (downloads the pinned CPython and wheels the first
time, about 150 MB) and writes `dist/step_import-1.2.0-<os>-<arch>.zip`
(about 165 MB). No Operandi checkout is needed; Operandi's
`scripts/package-kit.sh <this folder>` packs it the same way. In
Operandi: `operandi.kit.install path:{<zip>}`, then
`operandi.kit.enable id:step_import`; a newer version installs over an
older one with `replace:true` added.

GitHub Actions (`.github/workflows/build.yml`) builds macOS arm64 on
every push, runs the helper tests and keeps the zip as an artefact.
Pushing a version tag (`v1.2.0`, matching `kit.toml`) runs
`.github/workflows/release.yml`: the same build, packed as an `.opkit` and
published as a GitHub release with the text from `release-notes/<tag>.md`.

macOS arm64 is built and tested. Linux x86_64 and Windows x86_64 are
prepared in `build-kit.sh` and `kit.toml` but not tried yet. The helper
isn't signed: a zip from the internet needs signing and notarizing on
macOS (Operandi's docs/KITS.md, "Packaging").

## Choosing parts

`structure = true` and `structure_option = "content"` in `kit.toml`:
with Content set to Structure, after the options Operandi runs
`step-helper structure <file> <out.json>` (the assembly tree from the
text pass and the repeated-part search, no meshing; about a second for a
12 MB file) and shows it in its Import Structure panel. The parts left
checked come back as the option `include`; the others aren't meshed, and
assemblies left empty stay out (Operandi's docs/KITS.md, "Choosing
parts").

## Import options

File > Import asks these first (`[[importer.option]]` in `kit.toml`,
kit API 2); Operandi remembers the last values per user and hands them to
the helper in `OPERANDI_KIT_OPTIONS` (metres and radians):

| Option | Default | |
|---|---|---|
| Content | Geometry | Geometry imports the whole file; Structure shows the Import Structure panel first to pick parts |
| Polygons | Triangles | Triangles, Quads or N-Gons (SubD: `subd = true` in settings.toml) |
| Tolerance | 0.05 mm | chord deviation of the mesh |
| Angle | 11.5° | largest angle between neighbouring normals |
| Instances | on | repeated parts as Mesh Instances; off: a copy each |
| Repeat Tolerance | 0.05 mm | how far two parts may differ and still be one |
| Up Axis | Z (CAD) | the file's up axis; Y keeps the file's Y up |
| Pivot | Assembly | each unique part's pivot: Assembly, CAD or Principal Axes |
| Split Solids | off | one part per solid of a multi-body product |
| UVs | Metric | Metric (1 unit = 100 mm), Packed or Off |
| Flat Faces | Balanced | with Quads: Off, Light, Balanced, Quads, Ordered |

The helper prints `progress:` lines per stage (reading and dedup, one
file per part, meshing part by part, writing USD), so the import window
shows a bar and Cancel works.

## Settings

`settings.toml` in the installed kit folder (`operandi.kit.openFolder`),
read at every import, holds the rarer settings (polygon kind, pivot
frame, SubD edge style, UVs, processes). Every line is optional; without
the file qk_cad's defaults apply. The import options win over the same
keys there. Installing a new version with `replace:true` replaces the
folder, settings included; the options Operandi remembers stay.

## Notes the import shows

`note: 6 parts, 3 unique (5 placed as instances)` and the seconds each
stage took (parse, dedup, split, load, mesh, subd, usd). Parts that fail
to mesh are named and left out; the rest still comes in.

## Tests

```bash
./build-kit.sh
bin/macos-aarch64/python/bin/python3 -I -m unittest discover -s helper/tests
```

The tests make their own STEP files with OpenCascade
(`helper/tests/fixtures.py`). End to end through Operandi, from an
Operandi checkout: `OPERANDI_STEP_KIT=<this folder> cargo test --locked
-p operandi-usd --features usd -- step_kit --ignored`.

## Licences

The kit's own code (helper and the qk_cad excerpt) is Copyright (C) 2026
Leonard Billeke, GPL-3.0-or-later.
`build-kit.sh` copies the licence texts of the bundled runtime into
`licenses/<os>-<arch>/`: CPython (PSF-2.0), cadquery-ocp (Apache-2.0)
with OpenCascade (LGPL-2.1 with the OCCT exception), VTK (BSD-3-Clause),
numpy and scipy (BSD-3-Clause). See [DEPENDENCIES.md](DEPENDENCIES.md);
the full GPL text is in [LICENSE](LICENSE).
