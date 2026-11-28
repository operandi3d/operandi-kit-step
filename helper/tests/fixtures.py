"""Test STEP files made with OpenCascade (OCP), so the tests carry no
outside CAD data. Each function writes one file and returns its path.

    python -I fixtures.py <folder>     writes all of them
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.IFSelect import IFSelect_ReturnStatus
from OCP.Interface import Interface_Static
from OCP.STEPCAFControl import STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_StepModelType, STEPControl_Writer
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.Quantity import Quantity_Color, Quantity_TypeOfColor
from OCP.XCAFDoc import XCAFDoc_ColorType, XCAFDoc_DocumentTool
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec


def _write(shape, path: Path) -> Path:
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    w = STEPControl_Writer()
    w.Transfer(shape, STEPControl_StepModelType.STEPControl_AsIs)
    assert w.Write(str(path)) == IFSelect_ReturnStatus.IFSelect_RetDone
    return path


def rounded_box(size=(40.0, 30.0, 20.0), radius=3.0):
    """A box whose four vertical edges are rounded (tangent faces)."""
    box = BRepPrimAPI_MakeBox(*size).Shape()
    fillet = BRepFilletAPI_MakeFillet(box)
    ex = TopExp_Explorer(box, TopAbs_EDGE)
    seen = []
    while ex.More():
        e = TopoDS.Edge_s(ex.Current())
        if not any(e.IsSame(s) for s in seen):
            seen.append(e)
            from OCP.BRepAdaptor import BRepAdaptor_Curve
            c = BRepAdaptor_Curve(e)
            a, b = c.Value(c.FirstParameter()), c.Value(c.LastParameter())
            if abs(a.X() - b.X()) < 1e-9 and abs(a.Y() - b.Y()) < 1e-9:
                fillet.Add(radius, e)
        ex.Next()
    return fillet.Shape()


def cylinder(radius=10.0, height=30.0):
    return BRepPrimAPI_MakeCylinder(radius, height).Shape()


def bracket():
    """A plate with a through hole: the repeated part of the assembly."""
    plate = BRepPrimAPI_MakeBox(20.0, 12.0, 4.0).Shape()
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(10.0, 6.0, -1.0), gp_Dir(0, 0, 1)),
                                    3.0, 6.0).Shape()
    return BRepAlgoAPI_Cut(plate, hole).Shape()


def write_rounded_box(folder: Path) -> Path:
    return _write(rounded_box(), folder / "rounded_box.step")


def write_cylinder(folder: Path) -> Path:
    return _write(cylinder(), folder / "cylinder.step")


def _location(x, y, z, angle_deg=0.0, axis=(0, 0, 1)):
    t = gp_Trsf()
    if angle_deg:
        t.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(*axis)), math.radians(angle_deg))
    m = gp_Trsf()
    m.SetTranslation(gp_Vec(x, y, z))
    return TopLoc_Location(m.Multiplied(t))


def _name(label, text):
    TDataStd_Name.Set_s(label, TCollection_ExtendedString(text))


#: The post's colour (linear RGB) in `write_assembly`.
POST_COLOUR = (0.8, 0.1, 0.1)

#: Placements of the bracket in `write_assembly` (x, y, z, angle about Z).
BRACKETS = ((0.0, 0.0, 0.0, 0.0), (60.0, 0.0, 0.0, 90.0), (0.0, 50.0, 10.0, 180.0))


def write_assembly(folder: Path) -> Path:
    """Top assembly "Rig": three brackets (one part, three placements),
    one cylinder, and a sub-assembly "Leg" used twice, each holding a
    rounded box. Real STEP instances (NAUO), names on every label."""
    doc = TDocStd_Document(TCollection_ExtendedString("XmlOcaf"))
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    top = tool.NewShape()
    _name(top, "Rig")
    br = tool.AddShape(bracket(), False)
    _name(br, "Bracket")
    cy = tool.AddShape(cylinder(5.0, 40.0), False)
    _name(cy, "Post")
    colours = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
    colours.SetColor(cy, Quantity_Color(*POST_COLOUR, Quantity_TypeOfColor.Quantity_TOC_RGB),
                     XCAFDoc_ColorType.XCAFDoc_ColorSurf)
    box = tool.AddShape(rounded_box((10.0, 10.0, 30.0), 2.0), False)
    _name(box, "Foot")
    leg = tool.NewShape()
    _name(leg, "Leg")
    tool.AddComponent(leg, box, _location(0, 0, 0))
    for x, y, z, a in BRACKETS:
        tool.AddComponent(top, br, _location(x, y, z, a))
    tool.AddComponent(top, cy, _location(30.0, 25.0, 0.0))
    tool.AddComponent(top, leg, _location(-20.0, 0.0, 0.0))
    tool.AddComponent(top, leg, _location(-20.0, 40.0, 0.0, 45.0))
    tool.UpdateAssemblies()
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    w = STEPCAFControl_Writer()
    w.SetNameMode(True)
    w.SetColorMode(True)
    assert w.Transfer(doc, STEPControl_StepModelType.STEPControl_AsIs)
    path = folder / "assembly.step"
    assert w.Write(str(path)) == IFSelect_ReturnStatus.IFSelect_RetDone
    return path


def write_all(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    return [write_rounded_box(folder), write_cylinder(folder), write_assembly(folder)]


if __name__ == "__main__":
    for p in write_all(Path(sys.argv[1])):
        print(p)
