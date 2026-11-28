"""step2.occ -- eine Importschicht fuer zwei OCCT-Bindungen.

Es gibt zwei verbreitete Python-Bindungen an denselben Kernel:

* **pythonOCC** (`OCC.Core.*`) -- ueber conda-forge, das in der Uebergabe
  vorgesehene Paket.
* **OCP** (`OCP.*`) -- die Bindung hinter CadQuery, per pip installierbar.

Die Klassennamen sind identisch, nur die Paketwurzel unterscheidet sich.
Diese Schicht sucht sich aus, was vorhanden ist. Der Nutzen ist nicht
Bequemlichkeit, sondern Pruefbarkeit: So laesst sich derselbe Code gegen
die pip-Bindung testen und spaeter unveraendert unter pythonOCC fahren.
"""

from __future__ import annotations

import importlib
from typing import Any, Optional

BINDING = None
_ROOTS = (("OCP", "OCP."), ("pythonOCC", "OCC.Core."))
_PREFIX = None

for _name, _prefix in _ROOTS:
    try:
        importlib.import_module(_prefix.rstrip(".") if _prefix == "OCP."
                                else "OCC.Core.gp")
        BINDING, _PREFIX = _name, _prefix
        break
    except Exception:
        continue

HAVE_OCC = BINDING is not None


class OCCMissing(RuntimeError):
    """Kein CAD-Kernel vorhanden."""

    def __init__(self) -> None:
        super().__init__(
            "Weder pythonOCC noch OCP gefunden. Stufe 2 braucht einen "
            "CAD-Kernel.\n"
            "  conda install -c conda-forge pythonocc-core\n"
            "oder\n"
            "  pip install cadquery-ocp")


def mod(name: str) -> Any:
    """Importiert ein OCCT-Modul, z.B. mod('gp') oder mod('STEPControl')."""
    if not HAVE_OCC:
        raise OCCMissing()
    return importlib.import_module(_PREFIX + name)


def cls(module: str, name: str) -> Any:
    """Holt eine Klasse, z.B. cls('gp', 'gp_Trsf')."""
    return getattr(mod(module), name)


def static(module: str, holder: str, method: str) -> Any:
    """Statische OCCT-Methode, unabhaengig von der Bindung.

    Dieselbe Methode heisst je nach Bindung anders -- das ist die
    haeufigste Stolperstelle beim Wechsel zwischen beiden:

    ======================  =========================  ====================
    OCCT-Original           OCP                        pythonOCC
    ======================  =========================  ====================
    TopoDS::Face            TopoDS.Face_s(s)           topods.Face(s)
    BRep_Tool::Pnt          BRep_Tool.Pnt_s(v)         BRep_Tool.Pnt(v)
    BRepTools::Write        BRepTools.Write_s(...)     breptools.Write(...)
    BRepGProp::VolumeProp.  BRepGProp.VolumeProp._s()  brepgprop.VolumeProp.()
    ======================  =========================  ====================

    Aeltere pythonOCC-Fassungen kennen zusaetzlich die Modulfunktionen
    `topods_Face` und `breptools_Write`. Alle vier Schreibweisen werden
    der Reihe nach probiert.
    """
    m = mod(module)

    obj = getattr(m, holder, None)                    # OCP-Stil
    if obj is not None:
        for attr in (method + "_s", method):
            fn = getattr(obj, attr, None)
            if callable(fn):
                return fn

    obj = getattr(m, holder.lower(), None)            # pythonOCC ab 7.7
    if obj is not None:
        fn = getattr(obj, method, None)
        if callable(fn):
            return fn

    for spelling in ("%s_%s" % (holder.lower(), method),
                     "%s_%s" % (holder, method)):     # pythonOCC aelter
        fn = getattr(m, spelling, None)
        if callable(fn):
            return fn

    raise AttributeError(
        "%s::%s in %s nicht gefunden (Bindung %s). Geprueft: %s.%s_s, "
        "%s.%s, %s.%s, %s_%s"
        % (holder, method, module, BINDING, holder, method, holder, method,
           holder.lower(), method, holder.lower(), method))


def const(module: str, name: str, enum: Optional[str] = None) -> Any:
    """Enum-Wert oder Konstante, unabhaengig von der Bindung.

    pythonOCC legt sie als Modulkonstante ab (`TopAbs_FACE`), OCP
    zusaetzlich in einer Enum-Klasse (`TopAbs_ShapeEnum.TopAbs_FACE`).
    Die Modulkonstante wird zuerst versucht, weil beide sie kennen.
    """
    m = mod(module)
    if hasattr(m, name):
        return getattr(m, name)
    if enum:
        holder = getattr(m, enum, None)
        if holder is not None and hasattr(holder, name):
            return getattr(holder, name)
    raise AttributeError("%s (%s) in %s nicht gefunden (Bindung %s)"
                         % (name, enum or "-", module, BINDING))


def describe() -> str:
    return "%s (%s)" % (BINDING, _PREFIX.rstrip(".")) if HAVE_OCC else "keine"
