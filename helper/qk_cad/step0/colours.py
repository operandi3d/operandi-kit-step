"""
step0.colours -- Farben aus der STEP-Datei lesen.

Die Kette nach AP214:

    STYLED_ITEM('', (#PSA), #ziel)
      PRESENTATION_STYLE_ASSIGNMENT((#SURFACE_STYLE_USAGE))
        SURFACE_SIDE_STYLE -> SURFACE_STYLE_FILL_AREA -> FILL_AREA_STYLE
          -> FILL_AREA_STYLE_COLOUR -> COLOUR_RGB('', r, g, b)
                                    |  DRAUGHTING_PRE_DEFINED_COLOUR('red')

`ziel` ist je nach Exporter ein ganzer Koerper (MANIFOLD_SOLID_BREP --
Open CASCADE, FreeCAD) oder eine einzelne Flaeche (ADVANCED_FACE --
SolidWorks, Inventor). Beides wird gelesen. Je Teil gilt: Koerperfarbe,
wenn es eine gibt; sonst die haeufigste Flaechenfarbe. Ein Teil ohne
gestylte Entities bekommt keine Farbe -- das ist keine Annahme, sondern
ein Befund, und er steht in den Statistiken.

Verfolgt wird NICHT ueber `closure` der ganzen Datei je Teil, sondern
einmal ueber alle STYLED_ITEMs; je Teil wird nur geprueft, welche Ziele
in seiner Huelle liegen.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, Iterable, Optional, Tuple

from .parser import StepFile

RGB = Tuple[float, float, float]

#: Namen aus DRAUGHTING_PRE_DEFINED_COLOUR (ISO 10303-46).
PREDEFINED: Dict[str, RGB] = {
    "red": (1.0, 0.0, 0.0), "green": (0.0, 1.0, 0.0), "blue": (0.0, 0.0, 1.0),
    "yellow": (1.0, 1.0, 0.0), "magenta": (1.0, 0.0, 1.0),
    "cyan": (0.0, 1.0, 1.0), "black": (0.0, 0.0, 0.0), "white": (1.0, 1.0, 1.0),
}

SOLID_TYPES = ("MANIFOLD_SOLID_BREP", "BREP_WITH_VOIDS", "SHELL_BASED_SURFACE_MODEL",
               "FACETED_BREP")
FACE_TYPES = ("ADVANCED_FACE", "FACE_SURFACE")


def _colour_of_assignment(sf: StepFile, psa: int) -> Optional[RGB]:
    """Erste Farbe in der Huelle einer PRESENTATION_STYLE_ASSIGNMENT."""
    for j in sf.closure([psa]):
        t = sf.type_of(j)
        if t == "COLOUR_RGB":
            vals = sf.floats(j)
            if len(vals) >= 3:
                return (float(vals[-3]), float(vals[-2]), float(vals[-1]))
        elif t == "DRAUGHTING_PRE_DEFINED_COLOUR":
            name = (sf.first_string(j) or "").strip().lower()
            if name in PREDEFINED:
                return PREDEFINED[name]
    return None


class ColourTable:
    """Farbe je gestyltem Ziel-Entity, einmal fuer die ganze Datei."""

    def __init__(self, sf: StepFile):
        self.sf = sf
        self.by_target: Dict[int, RGB] = {}
        self.styled = 0
        self.without_colour = 0
        cache: Dict[int, Optional[RGB]] = {}
        for name in ("STYLED_ITEM", "OVER_RIDING_STYLED_ITEM"):
            for i in sf.by_type(name):
                i = int(i)
                self.styled += 1
                psas = sf.refs_of_type(i, "PRESENTATION_STYLE_ASSIGNMENT",
                                       "PRESENTATION_STYLE_BY_CONTEXT")
                rgb = None
                for psa in psas:
                    if psa not in cache:
                        cache[psa] = _colour_of_assignment(sf, psa)
                    rgb = cache[psa]
                    if rgb is not None:
                        break
                if rgb is None:
                    self.without_colour += 1
                    continue
                for j in sf.refs(i):
                    j = int(j)
                    if sf.type_of(j) in SOLID_TYPES + FACE_TYPES:
                        self.by_target[j] = rgb

    def colour_of(self, roots: Iterable[int]) -> Optional[RGB]:
        """Koerperfarbe vor Flaechenfarbe; Flaechen nach Haeufigkeit."""
        if not self.by_target:
            return None
        huelle = self.sf.closure(list(roots))
        faces: Counter = Counter()
        for j, rgb in self.by_target.items():
            if j not in huelle:
                continue
            if self.sf.type_of(j) in SOLID_TYPES:
                return rgb
            faces[rgb] += 1
        if faces:
            return faces.most_common(1)[0][0]
        return None

    def stats(self) -> Dict[str, int]:
        return {"styled_items": self.styled,
                "styled_without_colour": self.without_colour,
                "coloured_targets": len(self.by_target)}
