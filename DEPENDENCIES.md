# Dependencies

The kit's own code is GPL-3.0-or-later, Copyright (C) 2026 Leonard
Billeke: the helper (`helper/`), the build and packing scripts, and an
excerpt of qk_cad 1.66.6 (`helper/qk_cad`: step0, step1's binding layer
and frame, step2's lod0 meshing and SubD cage), a kit for another 3D
application whose author brings it in under the GPL. It imports nothing
of that application's API (a test checks it), and Operandi only runs the
helper as a separate program and reads the `.usda` it writes.

`build-kit.sh` bundles, per platform and pinned there:

- CPython 3.13.18 from python-build-standalone 20261110 (PSF-2.0).
- cadquery-ocp 7.9.3.1.1 (Apache-2.0), the OCP bindings with
  OpenCascade 7.9.3 (LGPL-2.1 with the OCCT exception) and the libraries
  its wheel carries (FreeImage under its GPL option, FreeType, OpenEXR,
  Imath, libtiff, libpng, libjpeg, libwebp, OpenJPEG, LittleCMS, zlib,
  zstd, lzma, fmt, libraw, Lerc).
- VTK 9.6.2 (BSD-3-Clause), a dependency of cadquery-ocp; only the 57 of
  219 libraries the OCP extension links are kept (`tools/prune_runtime.py`).
- numpy 2.5.5 and scipy 1.18.1 (BSD-3-Clause; on macOS they use the
  system's Accelerate, and scipy's wheel carries the GCC runtime
  libgfortran, libgcc_s and libquadmath: GPL-3.0 with the GCC Runtime
  Library Exception).

The licence texts of the wheels, CPython and OpenCascade go into
`licenses/<os>-<arch>/` when the kit is built, with a list of every
bundled shared library (`BUNDLED.txt`); the zip carries them.
