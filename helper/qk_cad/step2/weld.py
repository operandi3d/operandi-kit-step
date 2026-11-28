"""step2.weld -- verschweisstes Netz mit exakten Normalen (qk_cad 1.43).

Bis 1.40 kam jede CAD-Flaeche als eigene Insel an: eigene Punkte, keine
Normalen. Deshalb liess sich nichts fasen, und an jeder
Flaechengrenze wurde die Glaettung fuer jede Insel einzeln gerechnet.

Dieses Modul liest dieselbe OCC-Vernetzung aus, aendert aber die Ablage:

* **Punkte per Index verschweisst.** OCC unterteilt jede Kante genau
  einmal und merkt sich je Flaeche, welche ihrer Knoten auf der Kante
  liegen (`Poly_PolygonOnTriangulation`). Darueber werden die Knoten
  benachbarter Flaechen zusammengefuehrt -- ueber die Zuordnung, nicht
  ueber einen Abstand. Kein Punkt wird verschoben.
* **Normalen aus der exakten Flaeche**, je Polygonecke. An einer weichen
  Kante (Normalen beider Flaechen gleich bis auf `SMOOTH_ANGLE_DEG`)
  teilen sich beide Seiten eine Normale, an einer harten Kante hat jede
  Seite ihre eigene. Hart und weich kommen damit aus der Geometrie und
  nicht aus einem Glaettungswinkel auf dem Netz.
* **Orientierung an einer Stelle.** Flaeche REVERSED kehrt Normale und
  Umlaufsinn um; eine gespiegelte Platzierung kehrt nur den Umlaufsinn um
  (so machen es auch die OCCT-eigenen Exporter).

Das Zusammenlegen zu N-Gons und Quads bleibt `step2.polys` und laeuft wie
bisher je CAD-Flaeche.

GEMESSEN (09.10.2026, OCCT 7.9.3 und 8.0.1): BRepMesh uebergibt dem
Kantenabtaster den HALBEN Winkel und die halbe Deflection. Ein Vollkreis
bekommt bei angle=0.20 also 63 Segmente, nicht 32.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from .occ import cls, const, static
from . import uv as _uv

#: Hochzaehlen, wenn sich das Ergebnis bei gleicher Einstellung aendert
#: (Stufe 2 vernetzt dann neu).
WELD_REV = 1

#: Bis zu diesem Winkel zwischen den exakten Normalen zweier Flaechen gilt
#: ihre gemeinsame Kante als weich. Tangentiale Uebergaenge liegen bei
#: null; der Spielraum faengt ungenau angesetzte Verrundungen ab. Zum
#: Vergleich: OCCT selbst prueft beim STEP-Import mit 0,01 rad (0,57 Grad).
SMOOTH_ANGLE_DEG = 2.0


def _shape_key(shape) -> int:
    try:
        return hash(shape)
    except TypeError:
        return shape.HashCode(2147483647)


def _poly_nodes(poly) -> List[int]:
    n = poly.NbNodes()
    try:
        return [poly.Node(i) for i in range(1, n + 1)]
    except Exception:
        arr = poly.Nodes()
        return [arr.Value(i) for i in range(arr.Lower(), arr.Upper() + 1)]


def _matrix(trsf):
    return [[trsf.Value(r, c) for c in (1, 2, 3)] for r in (1, 2, 3)]


def _unit(v):
    l = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if l < 1e-30:
        return None
    return (v[0] / l, v[1] / l, v[2] / l)


def _tri_normal(p, a, b, c):
    ax, ay, az = p[a]
    ux, uy, uz = p[b][0] - ax, p[b][1] - ay, p[b][2] - az
    vx, vy, vz = p[c][0] - ax, p[c][1] - ay, p[c][2] - az
    return (uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx)


def boundary_matches(tris, segments, pole_segments=()) -> bool:
    """Passt der Rand eines Flaechennetzes zu den Kantenpunkten der Flaeche?

    `tris`: Dreiecke (Knotennummern), `segments`: Knotenpaare entlang der
    Randkanten, `pole_segments`: dasselbe fuer entartete Kanten. Stimmt
    nicht, wenn das Netz einen Rand abseits der Kanten hat (Loch in der
    Flaeche) oder an einem Kantenstueck kein Dreieck haengt.

    GEMESSEN (09.10.2026, OCCT 7.9.3, zwei frei verfuegbare Baugruppen):
    BRepMesh liess 6 von 10663 und 8 von 4115 Flaechen unvollstaendig,
    alles Ebenen -- ohne Fehlermeldung. Die Flaeche hat Dreiecke, aber
    nicht ueberall; im verschweissten Netz bleiben dort offene Kanten.
    """
    zahl: Dict[Tuple[int, int], int] = {}
    for a, b, c in tris:
        for x, y in ((a, b), (b, c), (c, a)):
            k = (x, y) if x < y else (y, x)
            zahl[k] = zahl.get(k, 0) + 1
    rand = {k for k, v in zahl.items() if v == 1}
    seg = {(x, y) if x < y else (y, x) for x, y in segments}
    pol = {(x, y) if x < y else (y, x) for x, y in pole_segments}
    return not (rand - seg - pol) and not (seg - rand)


def _ebene(normale):
    """Zwei Achsen senkrecht zur Normale."""
    n = _unit(normale)
    if n is None:
        return None
    h = (1.0, 0.0, 0.0) if abs(n[0]) < 0.9 else (0.0, 1.0, 0.0)
    x = _unit((n[1] * h[2] - n[2] * h[1], n[2] * h[0] - n[0] * h[2],
               n[0] * h[1] - n[1] * h[0]))
    y = (n[1] * x[2] - n[2] * x[1], n[2] * x[0] - n[0] * x[2],
         n[0] * x[1] - n[1] * x[0])
    return x, y


def _projektion(points, loop, normale):
    ax = _ebene(normale)
    if ax is None:
        return None
    x, y = ax
    return {k: (points[k][0] * x[0] + points[k][1] * x[1] + points[k][2] * x[2],
                points[k][0] * y[0] + points[k][1] * y[1] + points[k][2] * y[2])
            for k in loop}


def _schneidet_sich(q, loop) -> bool:
    def kr(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    n = len(loop)
    for i in range(n):
        a, b = q[loop[i]], q[loop[(i + 1) % n]]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            c, d = q[loop[j]], q[loop[(j + 1) % n]]
            if kr(c, d, a) * kr(c, d, b) < 0 and kr(a, b, c) * kr(a, b, d) < 0:
                return True
    return False


def modo_einfach(points, loop) -> bool:
    """Bleibt das Polygon richtig, wenn ein Programm die Normale aus der
    ersten Ecke (siehe polys.start_at_convex) und zerlegt das Polygon in
    deren Ebene; ueberschneidet es sich dort selbst, entstehen umgedrehte
    Dreiecke. Prueft genau das."""
    n = len(loop)
    if n < 4:
        return True
    a, b, c = points[loop[-1]], points[loop[0]], points[loop[1]]
    e1 = (c[0] - b[0], c[1] - b[1], c[2] - b[2])
    e2 = (a[0] - b[0], a[1] - b[1], a[2] - b[2])
    nv = (e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2],
          e1[0] * e2[1] - e1[1] * e2[0])
    q = _projektion(points, loop, nv)
    if q is None:
        return False
    return not _schneidet_sich(q, loop)


def teile_polygon(points, loop) -> List[tuple]:
    """Polygon in Dreiecke (Ohrenschneiden in der Ebene seiner mittleren
    Normale, step2.trim.triangulate). Gelingt das nicht: unveraendert."""
    from .trim import triangulate
    n = len(loop)
    nx = ny = nz = 0.0
    for i in range(n):
        a, b = points[loop[i]], points[loop[(i + 1) % n]]
        nx += (a[1] - b[1]) * (a[2] + b[2])
        ny += (a[2] - b[2]) * (a[0] + b[0])
        nz += (a[0] - b[0]) * (a[1] + b[1])
    q = _projektion(points, loop, (nx, ny, nz))
    if q is None:
        return [tuple(loop)]
    try:
        flaeche = sum(q[loop[i - 1]][0] * q[loop[i]][1]
                      - q[loop[i]][0] * q[loop[i - 1]][1] for i in range(n))
        umlauf = list(loop) if flaeche > 0 else list(reversed(loop))
        tris = triangulate(umlauf, [], q)
    except Exception:
        return [tuple(loop)]
    if flaeche <= 0:
        tris = [(t[0], t[2], t[1]) for t in tris]
    return [tuple(t) for t in tris]


class _Union:
    def __init__(self) -> None:
        self.parent: List[int] = []

    def add(self, n: int) -> int:
        start = len(self.parent)
        self.parent.extend(range(start, start + n))
        return start

    def find(self, i: int) -> int:
        p = self.parent
        root = i
        while p[root] != root:
            root = p[root]
        while p[i] != root:
            p[i], i = root, p[i]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if rb < ra:
                ra, rb = rb, ra
            self.parent[rb] = ra


def welded(shape, scale: float = 1.0, up: str = "Z",
           mode: str = "triangles", plan=None) -> Tuple[list, list, list, Dict]:
    """Liest die Vernetzung als verschweisstes Netz aus.

    Rueckgabe: (Punkte, Normalen, Polygone, Kennzahlen). Ein Polygon ist
    eine Folge von (Punktnummer, Normalennummer), beide ab 1 wie in OBJ.
    Die Form muss vernetzt sein (`step2.obj.tessellate`).

    `plan` (ab 1.44): der Plan aus `step2.grid.premesh`. Flaechen mit
    Raster geben ihre Quads direkt aus, statt Dreiecke zusammenzulegen.
    """
    from .polys import regroup, start_at_convex
    from .obj import to_yup, _is_plane

    mode = str(mode or "triangles").lower()
    convert = str(up).upper() == "Y"
    TopExp_Explorer = cls("TopExp", "TopExp_Explorer")
    TopLoc_Location = cls("TopLoc", "TopLoc_Location")
    as_face = static("TopoDS", "TopoDS", "Face")
    as_edge = static("TopoDS", "TopoDS", "Edge")
    triangulation_of = static("BRep", "BRep_Tool", "Triangulation")
    poly_on_tri = static("BRep", "BRep_Tool", "PolygonOnTriangulation")
    degenerated = static("BRep", "BRep_Tool", "Degenerated")
    FACE = const("TopAbs", "TopAbs_FACE", "TopAbs_ShapeEnum")
    EDGE = const("TopAbs", "TopAbs_EDGE", "TopAbs_ShapeEnum")
    REVERSED = const("TopAbs", "TopAbs_REVERSED", "TopAbs_Orientation")
    try:
        compute_normals = static("BRepLib", "BRepLib_ToolTriangulatedShape",
                                 "ComputeNormals")
    except Exception:
        compute_normals = None

    FORWARD = const("TopAbs", "TopAbs_FORWARD", "TopAbs_Orientation")
    stats = {"faces": 0, "faces_structured": 0,
             "faces_without_mesh": 0, "faces_incomplete": 0,
             "edge_mismatch": 0,
             "normals_estimated": 0, "polygons_dropped": 0,
             "uv_planar": 0, "uv_failed": 0}
    try:
        Surface = cls("BRepAdaptor", "BRepAdaptor_Surface")
        arten_enum = [const("GeomAbs", "GeomAbs_" + n, "GeomAbs_SurfaceType")
                      for n in ("Plane", "Cylinder", "Cone", "Sphere", "Torus",
                                "BezierSurface", "BSplineSurface",
                                "SurfaceOfRevolution", "SurfaceOfExtrusion",
                                "OffsetSurface")]
    except Exception:
        Surface, arten_enum = None, []

    def flaechenart(face):
        try:
            t = Surface(face, True).GetType()
            for k, e in enumerate(arten_enum):
                if t == e:
                    return _uv.ARTEN[k]
        except Exception:
            pass
        return _uv.ARTEN[-1]
    def flaechenradius(face):
        """Ab 1.64: Radius runder Flaechen (Zylinder, Torus: kleiner Radius,
        Kugel), sonst None -- fuer die Stuetzreihen neben kleinen Rundungen
        (step2.subd.rund_stuetz)."""
        try:
            ad = Surface(face, True)
            t = ad.GetType()
            if len(arten_enum) > 4:
                if t == arten_enum[1]:
                    return float(ad.Cylinder().Radius())
                if t == arten_enum[4]:
                    return float(ad.Torus().MinorRadius())
                if t == arten_enum[3]:
                    return float(ad.Sphere().Radius())
        except Exception:
            pass
        return None
    radien: List[Optional[float]] = []
    # Ab 1.48: UV je Knoten (eine Insel je CAD-Flaeche), Art je Flaeche
    raw_uv: List[Tuple[float, float]] = []
    arten: List[str] = []
    uv_faktor = 1.0 / (max(float(scale), 1e-30) * _uv.UV_MM)

    uf = _Union()
    raw: List[Tuple[float, float, float]] = []      # Knoten aller Flaechen
    nrm: List[object] = []                          # Normale je Knoten
    flaechen = []                                   # je Flaeche: Daten
    kanten: Dict[int, list] = {}                    # Kante -> Vorkommen

    exp = TopExp_Explorer(shape, FACE)
    while exp.More():
        face = as_face(exp.Current())
        exp.Next()
        stats["faces"] += 1
        fi = len(arten)                             # Nummer der CAD-Flaeche
        arten.append(flaechenart(face))
        radien.append(flaechenradius(face))
        loc = TopLoc_Location()
        tri = triangulation_of(face, loc)
        if tri is None or tri.NbTriangles() == 0:
            stats["faces_without_mesh"] += 1
            continue

        trsf = loc.Transformation()
        m = _matrix(trsf)
        gespiegelt = bool(trsf.IsNegative())
        umgekehrt = face.Orientation() == REVERSED
        n_nodes = tri.NbNodes()
        start = uf.add(n_nodes)

        lokal = []
        for i in range(1, n_nodes + 1):
            p = tri.Node(i).Transformed(trsf)
            lokal.append((p.X() * scale, p.Y() * scale, p.Z() * scale))

        dreiecke = []
        for i in range(1, tri.NbTriangles() + 1):
            a, b, c = tri.Triangle(i).Get()
            if umgekehrt != gespiegelt:
                a, c = c, a                         # Umlaufsinn drehen
            dreiecke.append((a - 1, b - 1, c - 1))

        # Normalen: exakt aus der Flaeche, sonst aus den Dreiecken.
        geo = [[0.0, 0.0, 0.0] for _ in range(n_nodes)]
        for a, b, c in dreiecke:
            t = _tri_normal(lokal, a, b, c)
            for k in (a, b, c):
                g = geo[k]
                g[0] += t[0]
                g[1] += t[1]
                g[2] += t[2]
        exakt = False
        if compute_normals is not None:
            try:
                compute_normals(face, tri)
                exakt = bool(tri.HasNormals())
            except Exception:
                exakt = False
        vorzeichen = -1.0 if umgekehrt else 1.0
        for i in range(n_nodes):
            g = _unit(geo[i])
            n = None
            if exakt:
                d = tri.Normal(i + 1)
                x, y, z = d.X(), d.Y(), d.Z()
                n = _unit((
                    (m[0][0] * x + m[0][1] * y + m[0][2] * z) * vorzeichen,
                    (m[1][0] * x + m[1][1] * y + m[1][2] * z) * vorzeichen,
                    (m[2][0] * x + m[2][1] * y + m[2][2] * z) * vorzeichen))
                # Plausibilitaet: Die exakte Normale zeigt auf dieselbe
                # Seite wie die Dreiecke am Knoten. Sonst (Pol, kaputte
                # Parametrisierung) gilt die Schaetzung aus den Dreiecken.
                if n is not None and g is not None and \
                        n[0] * g[0] + n[1] * g[1] + n[2] * g[2] < -0.2:
                    n = None
            if n is None:
                n = g
                stats["normals_estimated"] += 1
            raw.append(lokal[i])
            nrm.append(n)
        # UV: Flaechenparameter je Knoten, metrisch gestreckt (step2.uv)
        try:
            uvn = None
            if tri.HasUVNodes():
                uvn = []
                for i in range(1, n_nodes + 1):
                    q = tri.UVNode(i)
                    uvn.append((q.X(), q.Y()))
                su, sv = _uv.massstab(lokal, uvn, dreiecke, uv_faktor)
            else:
                uvn = _uv.planar(lokal, dreiecke)
                su = sv = uv_faktor
                stats["uv_planar"] += 1
            raw_uv.extend((u * su, v * sv) for u, v in uvn)
        except Exception:
            raw_uv.extend([(0.0, 0.0)] * n_nodes)
            stats["uv_failed"] += 1

        segmente, pole = [], []
        ex = TopExp_Explorer(face, EDGE)
        while ex.More():
            edge = as_edge(ex.Current())
            ex.Next()
            try:
                poly = poly_on_tri(edge, tri, loc)
            except Exception:
                poly = None
            if poly is None:
                continue
            nodes = [start + i - 1 for i in _poly_nodes(poly)]
            if not nodes:
                continue
            paare = list(zip(nodes, nodes[1:]))
            if degenerated(edge):
                # Pol oder Kegelspitze: alle Knoten sind derselbe Punkt.
                pole.extend(paare)
                for k in nodes[1:]:
                    uf.union(nodes[0], k)
                continue
            if edge.Orientation() in (FORWARD, REVERSED):
                segmente.extend(paare)              # Randkante der Flaeche
            eimer = kanten.setdefault(_shape_key(edge), [])
            for eintrag in eimer:
                if eintrag[0].IsSame(edge):
                    eintrag[1].append(nodes)
                    break
            else:
                eimer.append((edge, [nodes]))

        if not boundary_matches([(a + start, b + start, c + start)
                                 for a, b, c in dreiecke], segmente, pole):
            stats["faces_incomplete"] += 1
        loops = None
        if plan is not None:
            try:
                loops = plan.loops_for(face, tri, mode)
            except Exception:
                loops = None
            if loops is not None and umgekehrt != gespiegelt:
                # N-Gons (ab 1.45, getrimmte Flaechen) behalten ihre erste
                # Ecke: dort beginnt ihr Faecher, und sie ist konvex.
                loops = [tuple(reversed(l)) if len(l) <= 4
                         else (l[0],) + tuple(reversed(l[1:]))
                         for l in loops]
            if loops is not None and mode != "triangles":
                # Erste Ecke deutlich konvex, im Raum gemessen (wie
                # polys.regroup). Die N-Gons beschnittener Raster begannen
                # an der Faecherecke; lag sie fast gerade (0,4 bis 1,3 Grad),
                # ergab das eine falsche Normale und umgedrehte Dreiecke --
                # Loecher im Netz.
                # Im Dreiecksmodus bleibt die Faecherecke vorn.
                loops = [tuple(start_at_convex(lokal, l)) if len(l) > 4
                         else l for l in loops]
                # Bleibt ein N-Gon in der Ebene seiner ersten Ecke
                # verschlungen (stark gewoelbt und eingebuchtet), wird es in
                # Dreiecke geteilt.
                geteilt = []
                for l in loops:
                    if len(l) > 4 and not modo_einfach(lokal, l):
                        geteilt.extend(teile_polygon(lokal, l))
                    else:
                        geteilt.append(l)
                loops = geteilt
        flaechen.append((start, lokal, dreiecke, face, loops, fi))

    # Knoten gleicher Kanten zusammenfuehren -- ueber die Zuordnung.
    def abstand2(i, j):
        a, b = raw[i], raw[j]
        return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)

    cos_hart = math.cos(math.radians(SMOOTH_ANGLE_DEG))
    harte_kanten = []                       # Folgen roher Knoten (ab 1.48)
    enden = []                              # (Knoten, Tangente weg vom Ende)
    for eimer in kanten.values():
        for _edge, vorkommen in eimer:
            erster = vorkommen[0]
            for andere in vorkommen[1:]:
                if len(andere) != len(erster):
                    stats["edge_mismatch"] += 1
                    continue
                k = min(3, len(erster))
                gerade = sum(abstand2(erster[i], andere[i]) for i in range(k))
                rueck = sum(abstand2(erster[i], andere[-1 - i])
                            for i in range(k))
                folge = andere if gerade <= rueck else andere[::-1]
                for a, b in zip(erster, folge):
                    uf.union(a, b)
                # Ab 1.48: harte Kante (fuer step2.subd), wenn die exakten
                # Normalen beider Flaechen irgendwo auf ihr mehr als
                # SMOOTH_ANGLE_DEG auseinander liegen.
                for a, b in zip(erster, folge):
                    na, nb_ = nrm[a], nrm[b]
                    if na is None or nb_ is None or \
                            na[0] * nb_[0] + na[1] * nb_[1] + na[2] * nb_[2] < cos_hart:
                        harte_kanten.append(list(erster))
                        enden.extend(_enden(_edge, erster, raw, scale))
                        break

    # Fortlaufende Punktnummern, Luecke je Schweissstelle messen.
    nummer: Dict[int, int] = {}
    punkte: list = []
    luecke2 = 0.0
    global_id = [0] * len(raw)
    for i in range(len(raw)):
        r = uf.find(i)
        g = nummer.get(r)
        if g is None:
            g = len(punkte)
            nummer[r] = g
            punkte.append(raw[r])
        else:
            d2 = abstand2(i, r)
            if d2 > luecke2:
                luecke2 = d2
        global_id[i] = g

    # Normalen je Punkt zusammenfassen: gleiche Richtung -> eine Normale.
    cos_tol = math.cos(math.radians(SMOOTH_ANGLE_DEG))
    gruppen: List[list] = [[] for _ in punkte]      # je Punkt: [nr, sx, sy, sz, rx, ry, rz]
    summen: list = []
    normal_id = [0] * len(raw)
    for i in range(len(raw)):
        n = nrm[i] or (0.0, 0.0, 1.0)
        ziel = None
        for gr in gruppen[global_id[i]]:
            if gr[1] * n[0] + gr[2] * n[1] + gr[3] * n[2] >= cos_tol:
                ziel = gr
                break
        if ziel is None:
            ziel = [len(summen), n[0], n[1], n[2]]
            gruppen[global_id[i]].append(ziel)
            summen.append([n[0], n[1], n[2]])
        else:
            s = summen[ziel[0]]
            s[0] += n[0]
            s[1] += n[1]
            s[2] += n[2]
        normal_id[i] = ziel[0]
    normalen = [(_unit(s) or (0.0, 0.0, 1.0)) for s in summen]

    # Polygone: je CAD-Flaeche zusammenlegen wie bisher, dann umnummern.
    def umnummern(start, loops):
        """Schleifen einer Flaeche in (Punkt, Normale). Zusammengefallene
        Nachbarecken (Pol, Kegelspitze) entfallen. Gibt None zurueck, wenn
        sich eine Schleife nach dem Verschweissen selbst beruehrt."""
        fertig, weg = [], 0
        for loop in loops:
            ecken = []
            for k in loop:
                # dritte Stelle: roher Knoten = UV-Nummer (ab 1.48)
                e = (global_id[start + k] + 1, normal_id[start + k] + 1,
                     start + k)
                if ecken and ecken[-1][0] == e[0]:
                    continue
                ecken.append(e)
            while len(ecken) > 1 and ecken[0][0] == ecken[-1][0]:
                ecken.pop()
            if len(ecken) < 3:
                weg += 1                            # Dreieck ohne Flaeche
                continue
            if len({e[0] for e in ecken}) < len(ecken):
                return None, 0
            fertig.append(tuple(ecken))
        return fertig, weg

    polygone: list = []
    poly_uv: list = []                      # je Polygon: UV-Nummern (ab 1.48)
    poly_face: list = []                    # je Polygon: CAD-Flaeche
    for start, lokal, dreiecke, face, loops, fi in flaechen:
        fertig = None
        if loops is not None:
            # Rasterflaeche: Quads stehen fest. Im Dreiecksmodus geteilt.
            quelle = loops if mode != "triangles" else \
                [(l[0], l[k], l[k + 1]) for l in loops
                 for k in range(1, len(l) - 1)]
            fertig, weg = umnummern(start, quelle)
            if fertig is not None:
                stats["faces_structured"] += 1
        if fertig is None and mode != "triangles":
            loops = regroup(lokal, dreiecke, _is_plane(face), mode)
            fertig, weg = umnummern(start, loops)
        if fertig is None:
            # Dreiecke gehen immer: Ein Dreieck beruehrt sich nicht selbst.
            fertig, weg = umnummern(start, dreiecke)
            fertig = fertig or []
        stats["polygons_dropped"] += weg
        uv_f = [tuple(e[2] for e in poly) for poly in fertig]
        # Stark verzerrte Flaechenparameter: konform abwickeln (step2.uv)
        try:
            if _uv.entzerren(raw_uv, raw, uv_f, uv_faktor) is not None:
                stats["uv_unwrapped"] = stats.get("uv_unwrapped", 0) + 1
        except Exception:
            stats["uv_failed"] += 1
        # Insel in UV: Umlauf wie die Polygone, Beginn bei (0, 0)
        _uv.ausrichten(raw_uv, {t for poly in uv_f for t in poly}, uv_f)
        polygone.extend(tuple(e[:2] for e in poly) for poly in fertig)
        poly_uv.extend(uv_f)
        poly_face.extend([fi] * len(fertig))

    # Knickecken (ab 1.48): Punkte, an denen genau zwei harte CAD-Kanten
    # mit einem Knick zusammenstossen -- dort muss die SubD-Kurve eine Ecke
    # haben. Gemessen an Lochscheibe: ohne Ecke zog die Rueckrechnung die
    # Spitze eines Langlochs 4,4 mm heraus.
    an_punkt: Dict[int, list] = {}
    for knoten, t in enden:
        an_punkt.setdefault(global_id[knoten] + 1, []).append(t)
    cos_ecke = math.cos(math.radians(KNICK_GRAD))
    knick = set()
    for p_, ts in an_punkt.items():
        if len(ts) == 2:
            a, b = ts
            # gerade weiter: die Tangenten zeigen entgegengesetzt
            if -(a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) < cos_ecke:
                knick.add(p_)

    # Harte Kanten als Paare von Punktnummern (ab 1, wie in den Polygonen)
    hart = set()
    for folge_ in harte_kanten:
        ids = [global_id[i] + 1 for i in folge_]
        for a, b in zip(ids, ids[1:]):
            if a != b:
                hart.add((min(a, b), max(a, b)))
    # Punkte und Normalen ohne Polygon entfallen (Mittelknoten einer
    # Kegelnaht aus step2.grid, Knoten verworfener Dreiecke).
    benutzt_p = sorted({e[0] for poly in polygone for e in poly})
    benutzt_n = sorted({e[1] for poly in polygone for e in poly})
    if len(benutzt_p) < len(punkte) or len(benutzt_n) < len(normalen):
        neu_p = {alt: i + 1 for i, alt in enumerate(benutzt_p)}
        hart = {(min(neu_p[a], neu_p[b]), max(neu_p[a], neu_p[b]))
                for a, b in hart if a in neu_p and b in neu_p}
        knick = {neu_p[p_] for p_ in knick if p_ in neu_p}
        neu_n = {alt: i + 1 for i, alt in enumerate(benutzt_n)}
        punkte = [punkte[alt - 1] for alt in benutzt_p]
        normalen = [normalen[alt - 1] for alt in benutzt_n]
        polygone = [tuple((neu_p[v], neu_n[n]) for v, n in poly)
                    for poly in polygone]

    # UVs ohne Polygon entfallen; Nummern ab 0
    benutzt_t = sorted({t for poly in poly_uv for t in poly})
    neu_t = {alt: i for i, alt in enumerate(benutzt_t)}
    uvs = [raw_uv[alt] for alt in benutzt_t]
    poly_uv = [tuple(neu_t[t] for t in poly) for poly in poly_uv]

    if convert:
        punkte = [to_yup(p) for p in punkte]
        normalen = [to_yup(n) for n in normalen]

    stats.update(check(punkte, polygone))
    stats["weld_gap"] = math.sqrt(luecke2)
    # Ab 1.48: harte Kanten (Knick zwischen zwei CAD-Flaechen), Punktnummern
    # ab 1; die Kanten offener Raender gehoeren nicht dazu (step2.subd
    # behandelt sie ohnehin als scharf).
    stats["hard_edges"] = sorted(hart)
    stats["hard_corners"] = sorted(knick)
    stats["raw_nodes"] = len(raw)
    # Ab 1.48: UV je Polygonecke (Nummern ab 0 in stats["uv"]) und die
    # CAD-Flaeche je Polygon (Parts), parallel zu den Polygonen.
    stats["uv"] = uvs
    stats["poly_uv"] = poly_uv
    stats["poly_face"] = poly_face
    stats["face_types"] = arten
    stats["face_radius"] = radien
    return punkte, normalen, polygone, stats


#: Knick (Grad) zwischen zwei harten Kanten an einem Punkt, ab dem dieser
#: Punkt im SubD-Netz eine Ecke ist (step2.subd). Tangentiale Uebergaenge
#: (ein Kreis aus zwei Halbkreisen) liegen bei 0.
KNICK_GRAD = 10.0


def _enden(edge, knoten, raw, scale=1.0):
    """Die beiden Enden einer Kante als (roher Knoten, Einheitstangente der
    CAD-Kurve weg vom Ende). Die Zuordnung Ende <-> Parameter ueber den Ort,
    nicht ueber die Reihenfolge der Knoten."""
    try:
        Adaptor = cls("BRepAdaptor", "BRepAdaptor_Curve")
        gp_Pnt = cls("gp", "gp_Pnt")
        gp_Vec = cls("gp", "gp_Vec")
        c = Adaptor(edge)
        out = []
        for u, vorz in ((c.FirstParameter(), 1.0), (c.LastParameter(), -1.0)):
            p, d = gp_Pnt(), gp_Vec()
            c.D1(u, p, d)
            n = math.sqrt(d.X() ** 2 + d.Y() ** 2 + d.Z() ** 2)
            if n < 1e-12:
                continue
            t = (vorz * d.X() / n, vorz * d.Y() / n, vorz * d.Z() / n)
            ende = min((knoten[0], knoten[-1]), key=lambda k: (
                (raw[k][0] - p.X() * scale) ** 2 + (raw[k][1] - p.Y() * scale) ** 2
                + (raw[k][2] - p.Z() * scale) ** 2))
            out.append((ende, t))
        if len(out) == 2 and out[0][0] == out[1][0]:
            return []                           # geschlossene Kante
        return out
    except Exception:
        return []


def check(points, polygons) -> Dict:
    """Kennzahlen des verschweissten Netzes: offene und mehrfach belegte
    Kanten, Flaecheninhalt, eingeschlossenes Volumen (mit Vorzeichen)."""
    zahl: Dict[Tuple[int, int], int] = {}
    area = 0.0
    vol = 0.0
    for poly in polygons:
        ids = [e[0] - 1 for e in poly]
        n = len(ids)
        for j in range(n):
            a, b = ids[j], ids[(j + 1) % n]
            key = (a, b) if a < b else (b, a)
            zahl[key] = zahl.get(key, 0) + 1
        p0 = points[ids[0]]
        nx = ny = nz = 0.0
        for j in range(1, n - 1):
            p1, p2 = points[ids[j]], points[ids[j + 1]]
            ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
            vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
            cx, cy, cz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
            nx += cx
            ny += cy
            nz += cz
            vol += (p0[0] * cx + p0[1] * cy + p0[2] * cz) / 6.0
        area += 0.5 * math.sqrt(nx * nx + ny * ny + nz * nz)
    offen = sum(1 for v in zahl.values() if v == 1)
    mehrfach = sum(1 for v in zahl.values() if v > 2)
    return {"open_edges": offen, "nonmanifold_edges": mehrfach,
            "area": area, "volume": vol}


def brep_reference(shape) -> Dict:
    """Flaecheninhalt und Volumen der exakten Form (Modelleinheiten) und die
    Zahl der freien Kanten -- der Bezug fuer `check`."""
    out: Dict = {}
    try:
        GProp_GProps = cls("GProp", "GProp_GProps")
        props = GProp_GProps()
        static("BRepGProp", "BRepGProp", "SurfaceProperties")(shape, props)
        out["brep_area"] = abs(props.Mass())
        props = GProp_GProps()
        static("BRepGProp", "BRepGProp", "VolumeProperties")(shape, props)
        out["brep_volume"] = props.Mass()
    except Exception:
        pass
    return out
