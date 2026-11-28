#!/bin/sh
# Builds this kit's runtime for this machine and puts it where kit.toml
# expects it: bin/<os>-<arch>/ holds a relocatable CPython
# (python-build-standalone), cadquery-ocp (OpenCascade), numpy and scipy,
# and the step-helper launcher that runs helper/operandi_step.py with it.
# scripts/package-kit.sh runs this first. It also copies the licence
# texts of everything bundled into licenses/<os>-<arch>/.
#
# Downloads (pinned, checked): the CPython archive from GitHub and the
# Python wheels from PyPI. A second run reuses what's there; delete
# bin/<os>-<arch> to start over.
#
# Tested on macOS arm64. Linux x86_64 and Windows x86_64 (Git Bash) are
# prepared but not tried yet.
set -eu
cd "$(dirname "$0")"
KIT="$PWD"

# The pinned versions. Keep them in step with docs/DEPENDENCIES.md.
PBS_TAG="${STEP_KIT_PBS_TAG:-20261110}"
PY_VERSION="${STEP_KIT_PY_VERSION:-3.13.18}"
OCP_VERSION=7.9.3.1.1
NUMPY_VERSION=2.5.5
SCIPY_VERSION=1.18.1

os=$(uname -s); arch=$(uname -m)
case "$os" in Darwin) os=macos ;; Linux) os=linux ;; *) os=windows ;; esac
case "$arch" in arm64) arch=aarch64 ;; amd64) arch=x86_64 ;; esac
PLATFORM="$os-$arch"
case "$PLATFORM" in
    macos-aarch64) TRIPLE=aarch64-apple-darwin ;;
    macos-x86_64) TRIPLE=x86_64-apple-darwin ;;
    linux-x86_64) TRIPLE=x86_64-unknown-linux-gnu ;;
    linux-aarch64) TRIPLE=aarch64-unknown-linux-gnu ;;
    windows-x86_64) TRIPLE=x86_64-pc-windows-msvc ;;
    *) echo "build-kit: no pinned Python for $PLATFORM" >&2; exit 1 ;;
esac

BIN="$KIT/bin/$PLATFORM"
CACHE="$KIT/bin/.cache"
mkdir -p "$BIN" "$CACHE"

# 1. CPython (relocatable "install_only" build), checked against SHA256SUMS.
NAME="cpython-$PY_VERSION+$PBS_TAG-$TRIPLE-install_only.tar.gz"
BASE="https://github.com/astral-sh/python-build-standalone/releases/download/$PBS_TAG"
if [ "$os" = windows ]; then PY="$BIN/python/python.exe"; else PY="$BIN/python/bin/python3"; fi
if [ ! -x "$PY" ]; then
    if [ ! -f "$CACHE/$NAME" ]; then
        curl --fail --location --proto '=https' -o "$CACHE/$NAME.part" "$BASE/$NAME"
        mv "$CACHE/$NAME.part" "$CACHE/$NAME"
    fi
    curl --fail --location --proto '=https' -o "$CACHE/SHA256SUMS" "$BASE/SHA256SUMS"
    WANT=$(grep " $NAME\$" "$CACHE/SHA256SUMS" | cut -d' ' -f1)
    if command -v shasum >/dev/null 2>&1; then
        GOT=$(shasum -a 256 "$CACHE/$NAME" | cut -d' ' -f1)
    else
        GOT=$(sha256sum "$CACHE/$NAME" | cut -d' ' -f1)
    fi
    if [ -z "$WANT" ] || [ "$WANT" != "$GOT" ]; then
        echo "build-kit: checksum mismatch for $NAME (want ${WANT:-none}, got $GOT)" >&2
        exit 1
    fi
    rm -rf "$BIN/python"
    tar -xzf "$CACHE/$NAME" -C "$BIN"
fi

# 2. The wheels, with uv when it's installed (faster, its own cache in
# bin/.cache), else with the bundled pip.
REQ="cadquery-ocp==$OCP_VERSION numpy==$NUMPY_VERSION scipy==$SCIPY_VERSION"
if ! "$PY" -I -c "import OCP, numpy, scipy" >/dev/null 2>&1; then
    if command -v uv >/dev/null 2>&1; then
        # shellcheck disable=SC2086
        UV_CACHE_DIR="$CACHE/uv" \
            uv pip install --reinstall --python "$PY" --only-binary :all: $REQ
    else
        # shellcheck disable=SC2086
        "$PY" -I -m pip install --force-reinstall --disable-pip-version-check --only-binary :all: $REQ
    fi
    # 2b. VTK came along with cadquery-ocp; keep only the libraries its
    # extension links (tools/prune_runtime.py, about 1 GB -> 650 MB).
    SITE=$("$PY" -I -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
    "$PY" -I tools/prune_runtime.py "$SITE"
    "$PY" -I -c "import OCP.STEPControl, OCP.BRepMesh, numpy, scipy.spatial" \
        || { echo "build-kit: the runtime doesn't load after pruning" >&2; exit 1; }
fi
# Caches, tests and parts of Python the helper never uses.
find "$BIN/python" -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null || true
for LIBDIR in "$BIN/python/lib/python3."* "$BIN/python/Lib"; do
    [ -d "$LIBDIR" ] || continue
    rm -rf "$LIBDIR"/site-packages/scipy/*/tests "$LIBDIR"/site-packages/scipy/*/*/tests \
           "$LIBDIR"/site-packages/numpy/*/tests "$LIBDIR"/test "$LIBDIR"/idlelib \
           "$LIBDIR"/tkinter "$LIBDIR"/turtledemo "$LIBDIR"/ensurepip
done
rm -rf "$BIN/python/lib/tcl"* "$BIN/python/lib/tk"* "$BIN/python/lib/libtcl"* "$BIN/python/lib/libtk"*

# 3. The launcher Operandi runs (kit.toml [importer.helper]).
if [ "$os" = windows ]; then
    cat > "$BIN/step-helper.cmd" <<'CMD'
@echo off
rem Runs the STEP import helper with the kit's own Python (docs/KITS.md, helper protocol 1).
"%~dp0python\python.exe" -I "%~dp0..\..\helper\operandi_step.py" %*
CMD
else
    cat > "$BIN/step-helper" <<'SH'
#!/bin/sh
# Runs the STEP import helper with the kit's own Python (docs/KITS.md,
# helper protocol 1). -I: ignore PYTHON* variables and the user's
# site-packages, so only the kit's packages load.
HERE=$(cd "$(dirname "$0")" && pwd)
PY="$HERE/python/bin/python3"
# Operandi marks only this launcher runnable when it installs the zip
# (zip entries carry no permissions there), so the Python it runs may not be.
[ -x "$PY" ] || chmod +x "$HERE"/python/bin/python3* 2>/dev/null || true
exec "$PY" -I "$HERE/../../helper/operandi_step.py" "$@"
SH
    chmod +x "$BIN/step-helper"
fi

# 4. Licence texts of what's bundled, for this platform's zip.
LIC="$KIT/licenses/$PLATFORM"
rm -rf "$LIC"
mkdir -p "$LIC"
"$PY" -I - "$BIN/python" "$LIC" <<'PY'
import pathlib, shutil, sys, importlib.metadata as md
root, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
# CPython and what python-build-standalone links into it.
for p in list(root.glob("lib/python3*/LICENSE.txt")) + list(root.glob("LICENSE.txt")):
    shutil.copy(p, out / "CPython-LICENSE.txt")
lines = []
for dist in sorted(md.distributions(), key=lambda d: d.metadata["Name"].lower()):
    name = dist.metadata["Name"]
    if name.lower() in ("pip", "setuptools"):
        continue
    lic = dist.metadata.get("License-Expression") or dist.metadata.get("License") or "see files"
    lines.append(f"{name} {dist.version}: {lic.splitlines()[0] if lic else ''}")
    for f in dist.files or []:
        s = str(f)
        low = s.lower()
        if ("license" in low or "copying" in low or "notice" in low) and not low.endswith(".py"):
            src = pathlib.Path(dist.locate_file(f))
            if src.is_file():
                dest = out / name / pathlib.Path(s).name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(src, dest)
# Shared libraries the wheels carry (OpenCascade's own and what it links:
# FreeImage, FreeType, OpenEXR, libtiff ...); their licences ride with
# OpenCascade's and VTK's texts here.
libs = sorted({p.name for p in root.rglob("*") if p.is_file() and p.parent.name in (".dylibs", "cadquery_ocp.libs", "vtk.libs") })
lines += ["", "Shared libraries bundled by the wheels:"] + ["  " + n for n in libs]
(out / "BUNDLED.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
PY
# OpenCascade's own licence (LGPL-2.1 with the OCCT exception) isn't in
# the wheel; fetch the texts of the version cadquery-ocp wraps.
OCCT_TAG="V$(echo "$OCP_VERSION" | cut -d. -f1-3 | tr . _)"
mkdir -p "$LIC/OpenCASCADE"
for f in LICENSE_LGPL_21.txt OCCT_LGPL_EXCEPTION.txt; do
    if [ ! -f "$CACHE/$OCCT_TAG-$f" ]; then
        curl --fail --location --proto '=https' -o "$CACHE/$OCCT_TAG-$f" \
            "https://raw.githubusercontent.com/Open-Cascade-SAS/OCCT/$OCCT_TAG/$f"
    fi
    cp "$CACHE/$OCCT_TAG-$f" "$LIC/OpenCASCADE/$f"
done
echo "Built bin/$PLATFORM (Python $("$PY" -I -c 'import platform; print(platform.python_version())'))"
