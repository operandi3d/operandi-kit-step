"""step2.polys -- Dreiecke einer CAD-Flaeche zu N-Gons und Quads (qk_cad 1.40).

Der OCC-Vernetzer liefert Dreiecke. Zum Modellieren sind N-Gons auf ebenen
Flaechen und Quads auf Rohren, Bohrungen und Fasen angenehmer: weniger
Kanten im Drahtgitter, sauberes Unterteilen, saubere Auswahl.

Grundsatz: VERLAESSLICHKEIT. Kein Punkt wird verschoben oder neu
erzeugt; es werden nur Dreiecke EINER CAD-Flaeche zu groesseren Polygonen
zusammengelegt. Damit bleibt alles, was die Vernetzung von OCC
garantiert (wasserdicht, Kanten passend zum Nachbarn, Abweichung von der
Flaeche), unveraendert erhalten. Geht etwas nicht, bleiben Dreiecke.

* Ebene Flaechen, Modus "ngons": innere Kanten entfernen, solange der
  Umriss ein EINFACHES Polygon bleibt (kein Punkt doppelt). Eine Flaeche
  ohne Loch wird ein N-Gon, eine mit Bohrung wenige (wie bei MoI). Das
  Polygon darf konkav sein -- es liegt in einer Ebene, jede Zerlegung in
  Dreiecke deckt also genau dieselbe Flaeche ab.
  GEMESSEN: Mit Konvexitaet als Bedingung blieb eine Platte mit Bohrung
  bei 78 Polygonen fuer 82 Dreiecke (an der Bohrung ist jeder Umriss
  konkav) -- ein Faecher, kein Gewinn.
* Ebene Flaechen, Modus "quads": konvexe Polygone mit hoechstens 4 Ecken.
* Gewoelbte Flaechen: Zwei Dreiecke werden ein Quad, wenn die vier Ecken
  nahe 90 Grad liegen -- das ist genau das Raster, das OCC auf Zylindern,
  Kegeln und Tori legt. Der Rest bleibt Dreieck.

Frei von OCC, laeuft in jedem Python 3.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

Vec = Tuple[float, float, float]

#: Hochzaehlen, wenn sich das Ergebnis bei gleicher Einstellung aendert
#: (Stufe 2 vernetzt dann neu).
POLYS_REV = 2

#: Quad nur, wenn keine Ecke mehr als so viel von 90 Grad abweicht (und
#: es konvex ist). Grosszuegig, weil schmale Streifen (Fasen) verschert
#: vernetzt werden: Innen- und Aussenkreis haben nicht exakt dieselbe
#: Punktzahl, die Versetzung waechst rundherum. GEMESSEN an einer 0,3-mm-
#: Fase um eine Bohrung: mit 40 Grad wurden 22 von 78 Quads, der Rest
#: blieb Dreieck. Falsche Paare (quer ueber eine Gitterlinie) liegen bei
#: 80-90 Grad und bleiben ausgeschlossen. Gute Paare gehen zuerst.
QUAD_MAX_CORNER_DEV_DEG = 65.0
#: ... und die beiden Dreiecke nicht staerker als so viel geknickt sind.
QUAD_MAX_BEND_DEG = 35.0
#: Obergrenze fuer N-Gons (lange Polygone sind aber
#: unhandlich beim Auswaehlen und beim Unterteilen).
NGON_MAX_VERTS = 256


# --------------------------------------------------------------- Vektoren
def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _len(a):
    return math.sqrt(_dot(a, a))


def _unit(a):
    n = _len(a)
    return (a[0] / n, a[1] / n, a[2] / n) if n > 0 else (0.0, 0.0, 0.0)


def _tri_normal(p, a, b, c):
    return _cross(_sub(p[b], p[a]), _sub(p[c], p[a]))


# ------------------------------------------------------------ Grundgeruest
def _rotate_to(loop, start):
    i = loop.index(start)
    return loop[i:] + loop[:i]


def _merge_loops(p, q, a, b):
    """P enthaelt die Kante a->b, Q die Kante b->a. Ergebnis ohne a-b."""
    p2 = _rotate_to(p, b)              # b ... a
    q2 = _rotate_to(q, a)              # a ... b
    return p2 + q2[1:-1]


def _edges(loop):
    n = len(loop)
    return [(loop[i], loop[(i + 1) % n]) for i in range(n)]


# ------------------------------------------------------- Ebene Flaechen
def _plane_frame(points, tris):
    """Normale (Newell ueber alle Dreiecke) und zwei Achsen in der Ebene."""
    n = (0.0, 0.0, 0.0)
    for a, b, c in tris:
        t = _tri_normal(points, a, b, c)
        n = (n[0] + t[0], n[1] + t[1], n[2] + t[2])
    n = _unit(n)
    if n == (0.0, 0.0, 0.0):
        return None
    helper = (1.0, 0.0, 0.0) if abs(n[0]) < 0.9 else (0.0, 1.0, 0.0)
    u = _unit(_cross(n, helper))
    v = _cross(n, u)
    return n, u, v


def merge_planar(points: Sequence[Vec], tris: Sequence[Tuple[int, int, int]],
                 max_verts: int = NGON_MAX_VERTS,
                 convex: bool = False) -> List[List[int]]:
    """Einfache (convex=True: konvexe) Polygone aus den Dreiecken einer
    EBENEN Flaeche.

    Wicklung wie die Dreiecke. Laengste innere Kanten zuerst -- das ergibt
    wenige, kompakte Polygone statt langer Faecher.
    """
    tris = [tuple(t) for t in tris]
    if len(tris) < 2:
        return [list(t) for t in tris]
    frame = _plane_frame(points, tris)
    if frame is None:
        return [list(t) for t in tris]
    _n, ex, ey = frame
    uv = {}
    for t in tris:
        for i in t:
            if i not in uv:
                uv[i] = (_dot(points[i], ex), _dot(points[i], ey))
    # Toleranz relativ zur Groesse der Flaeche
    xs = [p[0] for p in uv.values()]
    ys = [p[1] for p in uv.values()]
    size = max(max(xs) - min(xs), max(ys) - min(ys)) or 1.0
    eps = (size * 1e-7) ** 2

    def convex_at(loop, k):
        n = len(loop)
        a, b, c = uv[loop[k - 1]], uv[loop[k]], uv[loop[(k + 1) % n]]
        cr = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        return cr >= -eps                    # gerade (180 Grad) ist erlaubt

    polys: Dict[int, List[int]] = {}
    owner: Dict[Tuple[int, int], int] = {}
    for pid, t in enumerate(tris):
        loop = list(t)
        # Wicklung in der Ebene auf positiv bringen (n liegt auf der Seite
        # der Dreiecke, Newell -- trotzdem pruefen, falls Ausreisser).
        polys[pid] = loop
        for e in _edges(loop):
            owner[e] = pid

    def area2(loop):
        s = 0.0
        for i, j in _edges(loop):
            s += uv[i][0] * uv[j][1] - uv[j][0] * uv[i][1]
        return s

    # Dreiecke mit negativer Flaeche (entartet/umgeklappt) nicht anfassen
    gesperrt = {pid for pid, loop in polys.items() if area2(loop) <= 0.0}

    kandidaten = []
    for (a, b), pid in owner.items():
        if a < b and (b, a) in owner:
            d = (uv[a][0] - uv[b][0]) ** 2 + (uv[a][1] - uv[b][1]) ** 2
            kandidaten.append((-d, a, b))
    kandidaten.sort()

    for _d, a, b in kandidaten:
        p_id = owner.get((a, b))
        q_id = owner.get((b, a))
        if p_id is None or q_id is None or p_id == q_id:
            continue
        if p_id in gesperrt or q_id in gesperrt:
            continue
        p, q = polys[p_id], polys[q_id]
        if len(p) + len(q) - 2 > max_verts:
            continue
        merged = _merge_loops(p, q, a, b)
        if len(set(merged)) != len(merged):
            continue                           # beruehrt sich selbst
        ka, kb = merged.index(a), merged.index(b)
        if convex and not (convex_at(merged, ka) and convex_at(merged, kb)):
            continue
        for e in _edges(p):
            owner.pop(e, None)
        for e in _edges(q):
            owner.pop(e, None)
        del polys[q_id]
        polys[p_id] = merged
        for e in _edges(merged):
            owner[e] = p_id
    return [polys[k] for k in sorted(polys)]


# ----------------------------------------------------- Gewoelbte Flaechen
def _corner_dev(points, loop):
    worst = 0.0
    n = len(loop)
    for k in range(n):
        a, b, c = points[loop[k - 1]], points[loop[k]], points[loop[(k + 1) % n]]
        u, v = _unit(_sub(a, b)), _unit(_sub(c, b))
        if u == (0.0, 0.0, 0.0) or v == (0.0, 0.0, 0.0):
            return 180.0
        cosw = max(-1.0, min(1.0, _dot(u, v)))
        worst = max(worst, abs(math.degrees(math.acos(cosw)) - 90.0))
    return worst


def _convex3d(points, loop, normal):
    n = len(loop)
    for k in range(n):
        a, b, c = points[loop[k - 1]], points[loop[k]], points[loop[(k + 1) % n]]
        if _dot(_cross(_sub(b, a), _sub(c, b)), normal) <= 0.0:
            return False
    return True


def pair_quads(points: Sequence[Vec], tris: Sequence[Tuple[int, int, int]],
               max_corner_dev: float = QUAD_MAX_CORNER_DEV_DEG,
               max_bend: float = QUAD_MAX_BEND_DEG) -> List[List[int]]:
    """Quads aus Dreieckspaaren einer gewoelbten Flaeche, Rest Dreiecke."""
    tris = [tuple(t) for t in tris]
    owner: Dict[Tuple[int, int], int] = {}
    for tid, t in enumerate(tris):
        for e in _edges(list(t)):
            owner[e] = tid
    cos_bend = math.cos(math.radians(max_bend))
    kandidaten = []
    for (a, b), t1 in owner.items():
        t2 = owner.get((b, a))
        if t2 is None or t1 >= t2:
            continue
        n1 = _unit(_tri_normal(points, *tris[t1]))
        n2 = _unit(_tri_normal(points, *tris[t2]))
        if _dot(n1, n2) < cos_bend:
            continue
        quad = _merge_loops(list(tris[t1]), list(tris[t2]), a, b)
        if len(set(quad)) != 4:
            continue
        dev = _corner_dev(points, quad)
        if dev <= max_corner_dev and _convex3d(points, quad,
                                                 _unit((n1[0] + n2[0],
                                                        n1[1] + n2[1],
                                                        n1[2] + n2[2]))):
            kandidaten.append((dev, t1, t2, quad))
    kandidaten.sort(key=lambda k: k[0])
    benutzt = set()
    out = []
    for _dev, t1, t2, quad in kandidaten:
        if t1 in benutzt or t2 in benutzt:
            continue
        benutzt.update((t1, t2))
        out.append(quad)
    out += [list(t) for i, t in enumerate(tris) if i not in benutzt]
    return out


# ------------------------------------------------------------- Einstieg
#: Eine Flaeche gilt auch ohne Typ "Ebene" als eben, wenn kein Punkt
#: weiter als FLAT_TOL x Ausdehnung von der Ausgleichsebene liegt.
#: Viele STEP-Exporte schreiben ebene Blechflaechen als B-Spline.
FLAT_TOL = 1e-6


def is_flat(points, tris, tol: float = FLAT_TOL) -> bool:
    frame = _plane_frame(points, tris)
    if frame is None:
        return False
    n = frame[0]
    ids = sorted({i for t in tris for i in t})
    ds = [_dot(points[i], n) for i in ids]
    xs = [points[i] for i in ids]
    ext = max(max(p[k] for p in xs) - min(p[k] for p in xs) for k in range(3))
    return ext > 0 and (max(ds) - min(ds)) <= tol * ext


def _newell(points, loop):
    n = [0.0, 0.0, 0.0]
    for i, j in _edges(loop):
        a, b = points[i], points[j]
        n[0] += (a[1] - b[1]) * (a[2] + b[2])
        n[1] += (a[2] - b[2]) * (a[0] + b[0])
        n[2] += (a[0] - b[0]) * (a[1] + b[1])
    return tuple(n)


def start_at_convex(points, loop):
    """Polygon so drehen, dass die ERSTE Ecke deutlich konvex ist.

    Manche Programme nehmen die
    Polygonnormale aus der Ecke am ersten Punkt (v[n-1], v[0], v[1]).
    Liegt dort eine einspringende Ecke -- bei N-Gons um Bohrungen
    haeufig --, zeigt die Normale nach innen. Gewaehlt wird
    die Ecke mit dem groessten Sinus (am weitesten von gerade entfernt).
    """
    n = len(loop)
    if n < 4:
        return list(loop)
    normal = _unit(_newell(points, loop))
    best, best_k = -2.0, 0
    for k in range(n):
        a, b, c = points[loop[k - 1]], points[loop[k]], points[loop[(k + 1) % n]]
        e1, e2 = _sub(b, a), _sub(c, b)
        l = _len(e1) * _len(e2)
        if l <= 0.0:
            continue
        s = _dot(_cross(e1, e2), normal) / l
        if s > best:
            best, best_k = s, k
    return list(loop[best_k:]) + list(loop[:best_k])


def regroup(points, tris, planar: bool, mode: str = "ngons"):
    """Polygone einer CAD-Flaeche, jedes mit konvexer erster Ecke."""
    return [start_at_convex(points, p) if len(p) > 3 else p
            for p in _regroup(points, tris, planar, mode)]


def _regroup(points, tris, planar: bool, mode: str = "ngons"):
    """Polygone einer CAD-Flaeche. mode: triangles | quads | ngons.

    Faellt bei jedem Fehler auf die Dreiecke zurueck -- das Netz ist dann
    so wie vorher, nie kaputt.
    """
    mode = str(mode or "triangles").lower()
    if mode == "triangles" or len(tris) < 2:
        return [list(t) for t in tris]
    try:
        if planar or is_flat(points, tris):
            if mode == "quads":
                return merge_planar(points, tris, 4, convex=True)
            return merge_planar(points, tris, NGON_MAX_VERTS, convex=False)
        return pair_quads(points, tris)
    except Exception:
        return [list(t) for t in tris]


def triangle_count(polys) -> int:
    """Dreiecke, die die Polygone beim Rendern ergeben (n - 2 je Polygon)."""
    return sum(max(1, len(p) - 2) for p in polys)
