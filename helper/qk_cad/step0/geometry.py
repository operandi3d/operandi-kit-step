"""
step0.geometry -- Geometrie-Merkmale ohne CAD-Kernel.

Kernidee: Fuer die Duplikaterkennung genuegen Groessen, die gegenueber einer
Starrkoerperbewegung INVARIANT sind. Aus dem STEP-Text lassen sich solche
Groessen direkt ableiten:

  * Topologie-Histogramm (Anzahl Flaechen, Kanten, Flaechentypen ...)
  * Vertexwolke der B-Rep-Eckpunkte (VERTEX_POINT -> CARTESIAN_POINT)
  * daraus: Abstandsspektrum zum Schwerpunkt, Traegheits-Eigenwerte

WICHTIG (bittere Lehre aus dem ersten Testlauf):
Es duerfen NUR echte topologische Eckpunkte (VERTEX_POINT) verwendet werden.
Nimmt man alle CARTESIAN_POINTs des Subgraphen, fliessen Flaechen- und
Kurven-Platzierungen mit ein. Diese Hilfspunkte sind bei "eingebackenen"
Kopien exportabhaengig verschoben -- identische Teile bekommen dann
unterschiedliche Fingerprints und die Dedup schlaegt fehl.

Optional koennen Kreis-Mittelpunkte (CIRCLE) als Zusatzmerkmal dienen; das
hilft bei Teilen mit sehr wenigen Vertices (z.B. reine Rotationskoerper).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .parser import StepFile

# Flaechen-/Kurventypen, die in das Struktur-Histogramm eingehen
FACE_TYPES = (
    "ADVANCED_FACE", "FACE_SURFACE", "PLANE", "CYLINDRICAL_SURFACE",
    "CONICAL_SURFACE", "SPHERICAL_SURFACE", "TOROIDAL_SURFACE",
    "B_SPLINE_SURFACE_WITH_KNOTS", "BOUNDED_SURFACE", "SURFACE_OF_REVOLUTION",
    "SURFACE_OF_LINEAR_EXTRUSION",
)
CURVE_TYPES = ("EDGE_CURVE", "CIRCLE", "LINE", "B_SPLINE_CURVE_WITH_KNOTS", "ELLIPSE")

# Entities, die beim Sammeln nicht weiterverfolgt werden muessen
_STOP: Tuple[str, ...] = ()


@dataclass
class PartGeometry:
    """Geometrische Merkmale eines Blatt-Parts (im lokalen Koordinatensystem)."""
    pd: int
    name: str
    points: np.ndarray                    # (n,3) Vertexwolke
    centroid: np.ndarray                  # (3,)
    axes: np.ndarray                      # (3,3) Hauptachsen als Spalten
    eigenvalues: np.ndarray               # (3,) absteigend
    spectrum: np.ndarray                  # sortierte Abstaende zum Schwerpunkt
    bbox: np.ndarray                      # (2,3) min/max lokal
    n_faces: int
    n_edges: int
    hist: Dict[str, int] = field(default_factory=dict)
    degenerate: bool = False              # zu wenige Punkte fuer stabile Achsen
    #: Entity-Index des einzelnen Solids, falls ein mehrteiliges Produkt
    #: aufgeteilt wurde (step0_split_solids). None heisst: ganzes Produkt.
    #: `pd` bleibt dabei die PRODUCT_DEFINITION -- so findet jedes Stueck
    #: weiterhin ALLE Vorkommen seines Produkts, ohne dass die
    #: Vorkommensliste vervielfacht werden muesste.
    solid: Optional[int] = None
    #: Farbe (r, g, b) in 0..1 aus STYLED_ITEM/COLOUR_RGB -- None, wenn die
    #: Datei fuer dieses Teil keine traegt. Siehe step0.colours.
    colour: Optional[Tuple[float, float, float]] = None

    @property
    def size(self) -> np.ndarray:
        return self.bbox[1] - self.bbox[0]

    @property
    def diagonal(self) -> float:
        return float(np.linalg.norm(self.size))

    def coarse_key(self) -> Tuple:
        """Billiger Hash-Schluessel fuer die Vorgruppierung (gecacht)."""
        key = getattr(self, "_coarse_key", None)
        if key is None:
            key = (self.n_faces, len(self.points), self.n_edges,
                   round(float(self.spectrum.mean()), 1) if len(self.spectrum) else 0.0)
            object.__setattr__(self, "_coarse_key", key)
        return key


def vertex_cloud(sf: StepFile, roots, include_circles: bool = True
                 ) -> Tuple[np.ndarray, Dict[str, int]]:
    """Sammelt B-Rep-Eckpunkte und das Typ-Histogramm eines Shape-Subgraphen.

    `roots` darf mehrere Repraesentationen umfassen -- Exporter verteilen die
    Geometrie eines Teils gelegentlich auf mehrere verknuepfte Reps.
    """
    if isinstance(roots, int):
        roots = [roots]
    nodes = sf.closure_array(list(roots))
    hist = sf.type_histogram(nodes)

    # Typfilter vektorisiert: type_of(i) je Knoten waere ein Python-Aufruf
    # plus String-Vergleich fuer JEDEN Knoten des Subgraphen -- der Filter
    # auf dem type_code-Array erledigt das in einem Vektordurchlauf.
    tcode = sf.type_code[nodes]
    vp_code = sf._type_index.get("VERTEX_POINT", -1)

    pts: List[List[float]] = []
    for i in nodes[tcode == vp_code]:
        i = int(i)
        for r in sf.refs_of_type(i, "CARTESIAN_POINT"):
            v = sf.point3(r)
            if v is not None:
                pts.append(v)
            break
    if include_circles and len(pts) < 8:
        # Rotationskoerper haben kaum Vertices -> Kreismittelpunkte ergaenzen
        ci_code = sf._type_index.get("CIRCLE", -1)
        for i in nodes[tcode == ci_code]:
            i = int(i)
            for a in sf.refs_of_type(i, "AXIS2_PLACEMENT_3D"):
                for r in sf.refs_of_type(a, "CARTESIAN_POINT"):
                    v = sf.point3(r)
                    if v is not None:
                        pts.append(v)
                    break
                break
    return np.asarray(pts, dtype=float).reshape(-1, 3), hist


def canonical_frame(P: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Kanonisches Koordinatensystem einer Punktwolke.

    Rueckgabe: (schwerpunkt, achsen(3x3, Spalten), eigenwerte, entartet)

    Die Achsen sind die Hauptachsen der Punktwolke, absteigend nach Streuung.
    Das Vorzeichen jeder Achse wird ueber das dritte Moment fixiert, damit
    identische Teile dasselbe Frame bekommen. Bei symmetrischen Teilen ist das
    dritte Moment ~0 -> `degenerate=True`; die Vorzeichen werden dann in
    step0.dedup durch Ausprobieren bestimmt.
    """
    c = P.mean(axis=0)
    Q = P - c
    C = (Q.T @ Q) / max(len(Q), 1)
    w, V = np.linalg.eigh(C)
    order = np.argsort(w)[::-1]
    w, V = w[order], V[:, order]

    degenerate = False
    scale = float(np.sqrt(max(w.max(), 1e-12)))
    for k in range(3):
        m3 = float(np.sum((Q @ V[:, k]) ** 3))
        if abs(m3) < 1e-6 * (scale ** 3) * max(len(Q), 1):
            degenerate = True            # symmetrisch -> Vorzeichen offen
        elif m3 < 0:
            V[:, k] *= -1
    # nahe beieinander liegende Eigenwerte -> Achsen austauschbar
    if w[0] > 0 and (abs(w[0] - w[1]) < 1e-6 * w[0] or abs(w[1] - w[2]) < 1e-6 * max(w[0], 1e-12)):
        degenerate = True
    if np.linalg.det(V) < 0:
        V[:, 2] *= -1
    return c, V, w, degenerate


def analyse_part(sf: StepFile, pd: int, shape, name: str,
                 solid: Optional[int] = None) -> Optional[PartGeometry]:
    """Vollstaendige Merkmalsberechnung eines Blatt-Parts."""
    P, hist = vertex_cloud(sf, shape)
    if len(P) == 0:
        return None
    c, V, w, degen = canonical_frame(P)
    d = np.sort(np.linalg.norm(P - c, axis=1))
    n_faces = sum(hist.get(t, 0) for t in ("ADVANCED_FACE", "FACE_SURFACE"))
    n_edges = hist.get("EDGE_CURVE", 0)
    return PartGeometry(
        pd=pd, name=name, points=P, centroid=c, axes=V, eigenvalues=w,
        spectrum=d, bbox=np.vstack([P.min(axis=0), P.max(axis=0)]),
        n_faces=n_faces, n_edges=n_edges,
        hist={k: v for k, v in hist.items() if k in FACE_TYPES + CURVE_TYPES},
        degenerate=degen or len(P) < 4,
        solid=solid,
    )


def bbox_from_points(sf: StepFile, root) -> Optional[np.ndarray]:
    """Konservative Bounding Box aus allen CARTESIAN_POINTs (fuer Groessenfilter).

    Kontrollpunkte umhuellen NURBS-Geometrie, die Box ist also nie zu klein.
    Schnell und ohne Kernel -- ausreichend fuer Filter und Grobvorschau.
    """
    nodes = sf.closure_array([root] if isinstance(root, int) else list(root))
    cp_code = sf._type_index.get("CARTESIAN_POINT", -1)
    cps = nodes[sf.type_code[nodes] == cp_code]
    pts = [v for v in (sf.point3(int(i)) for i in cps) if v is not None]
    if not pts:
        return None
    arr = np.asarray(pts, dtype=float)
    return np.vstack([arr.min(axis=0), arr.max(axis=0)])
