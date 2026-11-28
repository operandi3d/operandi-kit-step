"""Shrinks the kit's bundled Python (build-kit.sh step 2b).

cadquery-ocp pulls in VTK (and VTK matplotlib, pillow ...) because its one
extension module links a handful of VTK libraries for OpenCascade's VTK
viewer. The helper never draws, but the extension can't load without
those libraries. This keeps exactly the shared libraries the OCP
extension needs (followed through their own dependencies) and removes the
rest of VTK's libraries, its Python package and the packages only VTK
needed. About 1 GB becomes about 350 MB.

    python prune_runtime.py <site-packages>

macOS reads dependencies with otool, Linux with readelf. On other
platforms nothing is removed.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

#: Packages that came in only for VTK; the helper imports none of them.
VTK_ONLY = ("matplotlib", "mpl_toolkits", "PIL", "fontTools", "contourpy",
            "cycler", "kiwisolver", "pyparsing", "dateutil", "tzdata",
            "packaging", "six", "pillow", "fonttools", "python_dateutil")


def needed_names(lib: Path) -> list[str]:
    """Basenames of the libraries `lib` links."""
    if sys.platform == "darwin":
        out = subprocess.run(["otool", "-L", str(lib)], capture_output=True,
                             text=True, check=True).stdout.splitlines()[1:]
        return [os.path.basename(line.strip().split(" (")[0]) for line in out]
    out = subprocess.run(["readelf", "-d", str(lib)], capture_output=True,
                         text=True, check=True).stdout.splitlines()
    names = []
    for line in out:
        if "(NEEDED)" in line and "[" in line:
            names.append(line.split("[", 1)[1].rstrip("]"))
    return names


def main(site: Path) -> int:
    if sys.platform not in ("darwin", "linux"):
        print("prune_runtime: nothing removed on", sys.platform)
        return 0
    ocp = site / "OCP"
    vtk = site / "vtkmodules"
    exts = list(ocp.glob("OCP*.so"))
    if not exts or not vtk.is_dir():
        print("prune_runtime: no OCP extension or no vtkmodules; nothing to do")
        return 0
    lib_dirs = [p for p in (ocp / ".dylibs", vtk / ".dylibs",
                            site / "cadquery_ocp.libs", site / "vtk.libs",
                            site / "vtkmodules.libs") if p.is_dir()]
    by_name: dict[str, Path] = {}
    for d in lib_dirs:
        for f in d.iterdir():
            if f.is_file():
                by_name.setdefault(f.name, f)
    keep: set[Path] = set()
    todo = list(exts)
    while todo:
        f = todo.pop()
        if f in keep:
            continue
        keep.add(f)
        for name in needed_names(f):
            dep = by_name.get(name)
            if dep is not None and dep not in keep:
                todo.append(dep)
    vtk_libs = [f for d in lib_dirs if d.parent == vtk or d.name.startswith("vtk")
                for f in d.iterdir()]
    kept_vtk = [f for f in vtk_libs if f in keep]
    # Keep VTK's libraries (where the OCP extension's rpath looks), drop
    # the Python side of VTK and every library nothing needs.
    removed = 0
    for f in vtk_libs:
        if f not in keep:
            removed += f.stat().st_size
            f.unlink()
    for child in vtk.iterdir():
        if child.name.startswith(".") and child.is_dir():
            continue                      # the libraries kept above
        removed += sum(p.stat().st_size for p in child.rglob("*") if p.is_file()) \
            if child.is_dir() else child.stat().st_size
        shutil.rmtree(child) if child.is_dir() else child.unlink()
    for name in VTK_ONLY:
        for p in list(site.glob(name)) + list(site.glob(name + "-*.dist-info")) \
                + list(site.glob(name.lower() + "-*.dist-info")):
            if p.is_dir():
                removed += sum(q.stat().st_size for q in p.rglob("*") if q.is_file())
                shutil.rmtree(p)
            elif p.is_file():
                removed += p.stat().st_size
                p.unlink()
    for p in site.glob("python_dateutil-*.dist-info"):
        shutil.rmtree(p)
    print("prune_runtime: kept %d of %d VTK libraries, removed %.0f MB"
          % (len(kept_vtk), len(vtk_libs), removed / 1e6))
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
