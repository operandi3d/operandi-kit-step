"""step2.pipeline_occ -- Formen laden (STEP oder BREP).

Getrennt gehalten, damit `step2.pipeline` ohne CAD-Kernel importierbar
bleibt: Der MoI-Weg braucht keinen, und ein Importfehler an dieser Stelle
wuerde ihn sonst mit blockieren.
"""

from __future__ import annotations

import os

from .occ import cls, const, static


def load_shape(path: str):
    """Laedt STEP oder BREP als eine Form."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".brep", ".brp"):
        TopoDS_Shape = cls("TopoDS", "TopoDS_Shape")
        BRep_Builder = cls("BRep", "BRep_Builder")
        shape = TopoDS_Shape()
        if not static("BRepTools", "BRepTools", "Read")(shape, path,
                                                        BRep_Builder()):
            raise RuntimeError("BREP nicht lesbar: %s" % path)
        return shape

    STEPControl_Reader = cls("STEPControl", "STEPControl_Reader")
    reader = STEPControl_Reader()
    if reader.ReadFile(path) != const("IFSelect", "IFSelect_RetDone",
                                      "IFSelect_ReturnStatus"):
        raise RuntimeError("STEP nicht lesbar: %s" % path)
    reader.TransferRoots()
    if reader.NbShapes() == 0:
        raise RuntimeError("STEP enthaelt keine Form: %s" % path)
    return reader.OneShape()
