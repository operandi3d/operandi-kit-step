"""step2.trim -- getrimmte Zylinder und Kegel als Raster (qk_cad 1.45).

Fortsetzung von step2.grid. Dort bekommen runde Flaechen mit
rechteckigem Rand ein Raster. Hier kommen Zylinder und Kegel dazu, deren
Rand in Flaechenkoordinaten KEIN Rechteck ist: schraeg geschnittene
Rohrenden, Rohrwaende mit Querbohrung oder Ausschnitt, die Wand der
Querbohrung selbst, Schlitze.

So wird vernetzt:

* **Mantellinien wie bisher.** Hat die Flaeche Kreise (Rohrende,
  Schlitzgrund), liegen die Mantellinien dort, wo die Kreise geteilt
  sind (`grid._divide_circles`). Hat sie keine (Wand einer Querbohrung),
  wird gleichmaessig geteilt -- und die Stellen, an denen die Nachbarflaeche
  (das Rohr) ihre Mantellinien hat, werden zu eigenen Mantellinien. So
  treffen sich die Raster beider Flaechen auf der gemeinsamen Kante.
* **Trimmkanten** bekommen Punkte dort, wo sie eine Mantellinie kreuzen,
  dazu ihre Enden und die Stellen, an denen sie eine Mantellinie nur
  beruehren (Spitze einer Bohrung in Umfangsrichtung). Wo das fuer die
  Toleranz nicht reicht, kommen Punkte dazwischen.
* **Zellen.** Zwischen zwei benachbarten Mantellinien entsteht je
  Abschnitt eine Zelle. Auf einem Zylinder (und einem Kegel) sind zwei
  Mantellinien Geraden in einer Ebene; eine Zelle ist also bis auf den
  Pfeil eines Segments eben. Ein schraeges Rohrende wird ein Quad-Streifen,
  eine Bohrungswand ebenso; an einer Bohrung im Rohr entstehen oben und
  unten Randzellen, deren eine Seite der Bohrung folgt.
* **Querteilung.** Liegt die Spitze einer Bohrung (Wendestelle in u,
  auch ein gerades Stueck laengs v wie am Langloch) zwischen zwei
  Mantellinien, geht von ihr eine waagerechte Linie zur naechsten
  Mantellinie. Sonst umgriffe die Zelle die Spitze C-foermig.
* **Zellen als Polygon.** Eine Zelle wird EIN N-Gon, wenn sie sich von
  einer konvexen Ecke aus als Faecher zerlegen laesst (dann rechnen auch
  Programme richtig, die jedes N-Gon als Faecher ab der ersten Ecke
  zerlegen oder die Normale aus der ersten Ecke nehmen). Sonst
  wird sie an Diagonalen geteilt, zuletzt in Dreiecke zerlegt und zu
  konvexen Polygonen zusammengelegt. Im Modus "quads" hoechstens vier
  Ecken.
* **Nachbarn.** Getrimmt vernetzt wird nur, wenn jede Trimmkante an eine
  Ebene oder eine andere Rasterflaeche grenzt (`grid.TRIM_NEIGHBOURS`,
  Messung dort).

Wie in step2.grid: Die Flaechen werden VOR BRepMesh abgelegt, BRepMesh
uebernimmt die Kantenpunkte fuer die Nachbarn, `grid.verify` prueft
danach. Passt eine Flaeche nicht ins Schema oder geht beim Aufbau etwas
schief, bleibt sie bei BRepMesh -- nie ein kaputtes Netz.

Der geometrische Teil (Zerlegen in Zellen, Ohrenschneiden, Faecherpruefung)
ist reines Python und ohne CAD-Kernel testbar.
"""

from __future__ import annotations

import bisect
import math
from typing import Dict, List, Optional, Sequence, Tuple

#: Stellen naeher als SNAP mal die Teilung an einer Mantellinie gelten als
#: auf ihr (wie step2.grid.SNAP).
SNAP = 0.15
#: Ein Abschnitt darf um diesen Bruchteil eines Segments zu lang sein
#: (wie step2.grid.SEGMENT_SLACK).
SEGMENT_SLACK = 0.05
#: Trimmkanten werden auf die Toleranz der FLAECHE geprueft (Pfeil und
#: Winkel), nicht auf die halbierte Kantentoleranz von BRepMesh. Mit der
#: halbierten bekaeme schon ein 45-Grad-Rohrende in jeder zweiten Zelle
#: einen Zusatzpunkt (Pfeil der Ellipse = 1,41 x Pfeil des Kreises,
#: gerechnet), die Quads wuerden zu Fuenfecken.
TRIM_DEFLECTION = 1.0
TRIM_ANGLE = 1.0
#: Ab 1.66.6: im SubD-Modus Trimmkanten nicht feiner als die Mantellinien
#: der angrenzenden Flaechen (siehe `_trim_params`).
#: Umgekehrt (Mantellinien so fein wie die Winkeltoleranz der Kanten, 16
#: statt 12 je Vollkreis) GEMESSEN und verworfen (Kundenmodell: 92 -> 151
#: mm2 ueber 3 Grad an den Freiformflaechen daneben).
TRIM_SUBD_SPALTE = True
#: ... nur an Enden quer ueber das ganze Stueck (bis auf diesen Anteil).
TRIM_SUBD_VOLL = 0.05
#: ... nur quer zu den Mantellinien (Weg in u mindestens so viel mal Weg in
#: v, je Abschnitt und fuer die Enden ueberall).
TRIM_SUBD_QUER = 3.0
#: Zwei Punkte einer Trimmkante, die naeher als dieser Anteil der
#: Deflection beieinander liegen, werden einer.
MERGE_FRACTION = 0.05
#: Eine Kante gilt als laengs u oder v, wenn sie in der Abwicklung
#: hoechstens so weit (mm) davon abweicht.
ISO_TOL = 1e-3


class TrimError(ValueError):
    """Die Flaeche passt nicht ins Schema; sie bleibt bei BRepMesh."""


# ------------------------------------------------------------ reine Rechnung
def raster(stellen: Sequence[float], lo: float, hi: float, delta: float,
           snap: float = SNAP, slack: float = SEGMENT_SLACK) -> List[float]:
    """Mantellinien auf [lo, hi] mit Pflichtstellen, Abstand hoechstens
    `delta` (mit `slack`). Pflichtstellen naeher als `snap`*delta an einer
    anderen entfallen; lo und hi bleiben immer."""
    if hi - lo <= 0.0:
        return [lo]
    rand = snap * delta
    keep = [lo]
    for x in sorted(stellen):
        if x - keep[-1] > rand and hi - x > rand:
            keep.append(x)
    keep.append(hi)
    out: List[float] = []
    for x, y in zip(keep, keep[1:]):
        n = max(1, int(math.ceil((y - x) / delta - slack)))
        out.extend(x + (y - x) * j / float(n) for j in range(n))
    out.append(hi)
    return out


def merge_values(values: Sequence[float], tol: float) -> List[float]:
    """Sortiert und fasst Werte zusammen, die naeher als `tol` am ersten
    Wert ihrer Gruppe liegen. Jede Gruppe wird durch einen ihrer Werte
    vertreten (den mittleren), nicht durch einen Mittelwert -- so liegt
    die Mantellinie genau auf vorhandenen Knoten."""
    out: List[List[float]] = []
    for x in sorted(values):
        if out and x - out[-1][0] <= tol:
            out[-1].append(x)
        else:
            out.append([x])
    return [g[len(g) // 2] for g in out]


def snaps_for(rulings: Sequence[float], delta: float,
              snap: float = SNAP) -> List[float]:
    """Fangweite je Mantellinie: SNAP*delta, hoechstens 45 % des Abstands
    zur Nachbarlinie (damit jede Stelle eindeutig EINER Linie gehoert)."""
    out = []
    for i, u in enumerate(rulings):
        s = snap * delta
        if i > 0:
            s = min(s, 0.45 * (u - rulings[i - 1]))
        if i + 1 < len(rulings):
            s = min(s, 0.45 * (rulings[i + 1] - u))
        out.append(max(s, 0.0))
    return out


def classify(u: float, rulings: Sequence[float],
             snaps: Sequence[float]) -> Tuple[str, int]:
    """("r", k): auf Mantellinie k; ("s", s): im Streifen s zwischen den
    Linien s-1 und s."""
    k = bisect.bisect_left(rulings, u)
    best = None
    for j in (k - 1, k):
        if 0 <= j < len(rulings):
            d = abs(u - rulings[j])
            if d <= snaps[j] and (best is None or d < best[0]):
                best = (d, j)
    if best is not None:
        return ("r", best[1])
    return ("s", k)


def positions(loops: Sequence[Sequence[int]], uv, rulings: Sequence[float],
              snaps: Sequence[float]) -> Dict[int, Tuple[str, int]]:
    """Lage aller Randknoten: auf einer Mantellinie oder in einem Streifen.

    Ein Knoten in Fangweite einer Mantellinie gilt nur dann als AUF ihr,
    wenn der Rand dort die Linie kreuzt (ein Nachbar liegt auf der anderen
    Seite oder auf ihr) oder wenn er dort umkehrt (Spitze einer Bohrung).
    GEMESSEN (Rohr mit Querbohrung, 10.10.2026): Faengt man jeden nahen
    Knoten, rutschen nahe der Bohrungsspitze vier Punkte eines fast
    parallelen Bogens auf die Linie (bis 0,2 mm daneben), und die Zellen
    werden schief geteilt.
    """
    pos: Dict[int, Tuple[str, int]] = {}
    for loop in loops:
        m = len(loop)
        for i in range(m):
            n = loop[i]
            if n in pos and pos[n][0] == "r":
                continue
            u = uv[n][0]
            k = bisect.bisect_left(rulings, u)
            best = None
            for j in (k - 1, k):
                if 0 <= j < len(rulings):
                    d = abs(u - rulings[j])
                    if d <= snaps[j] and (best is None or d < best[0]):
                        best = (d, j)
            p = ("s", k)
            if best is not None:
                j = best[1]
                uk = rulings[j]
                if best[0] <= 1e-9 * max(1.0, abs(uk)):
                    p = ("r", j)
                else:
                    up, ux = uv[loop[i - 1]][0], uv[loop[(i + 1) % m]][0]
                    sn = u > uk
                    # Wendestelle nur mit echtem Ausschlag: Die Enden einer
                    # Geraden laengs v unterscheiden sich in u oft um 1e-10.
                    rausch = 1e-4 * snaps[j]
                    # Kreuzen: ein Nachbar DEUTLICH auf der anderen Seite.
                    # Ein Nachbar genau auf der Linie zaehlt nicht -- sonst
                    # klappt eine schmale Spitze des Gebiets auf die Linie
                    # (gesehen an Lochscheibe: Bogen laeuft spitz in eine
                    # Gerade laengs v ein).
                    quer = ((up - uk) * (u - uk) < 0.0 and
                            abs(up - uk) > rausch) or \
                        ((ux - uk) * (u - uk) < 0.0 and abs(ux - uk) > rausch)
                    wende = ((up - u) * (ux - u) > 0.0 and
                             min(abs(up - u), abs(ux - u)) > rausch)
                    if quer or wende:
                        p = ("r", j)
                    else:
                        p = ("s", j + 1 if sn else j)
            pos[n] = p
    return pos


def _area2(poly, xy) -> float:
    s = 0.0
    n = len(poly)
    for i in range(n):
        a, b = xy[poly[i]], xy[poly[(i + 1) % n]]
        s += a[0] * b[1] - b[0] * a[1]
    return s


def _cross(o, a, b) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _inside(pt, poly, xy) -> bool:
    """Punkt im Polygon (gerade/ungerade)."""
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        a, b = xy[poly[i]], xy[poly[(i + 1) % n]]
        if (a[1] > y) != (b[1] > y):
            xs = a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if xs > x:
                inside = not inside
    return inside


def decompose(loops: Sequence[Sequence[int]], uv, rulings: Sequence[float],
              snaps: Sequence[float], inner: Sequence[int] = (), pos=None):
    """Zerlegt das Gebiet in Zellen zwischen benachbarten Mantellinien.

    `loops`: Knotenfolgen der Raender, aussen gegen den Uhrzeigersinn,
    Loecher im Uhrzeigersinn (in u, v). `uv[n]` = (u, v). Mantellinien sind
    die Geraden u = rulings[k]; ein Knoten naeher als snaps[k] gilt als auf
    der Linie.

    Rueckgabe: Liste von (Streifen, Umriss, Loecher), Umriss gegen den
    Uhrzeigersinn. Loecher gibt es nur, wenn ein Loch ganz zwischen zwei
    Mantellinien liegt.

    Jedes Randstueck muss zwischen zwei benachbarten Mantellinien liegen
    (Kreuzungspunkte sind Knoten) -- sonst TrimError.

    `inner`: zusaetzliche Knoten AUF Mantellinien im Inneren des Gebiets
    (Querteilung an der Spitze einer Bohrung). Sie werden Ecke beider
    angrenzenden Zellen.
    """
    if pos is None:
        pos = positions(loops, uv, rulings, snaps)
    else:
        pos = dict(pos)
    for n in inner:
        p = classify(uv[n][0], rulings, snaps)
        if p[0] != "r":
            raise TrimError("Querteilung nicht auf einer Mantellinie")
        pos[n] = p

    def strip_of(a, b) -> int:
        pa, pb = pos[a], pos[b]
        if pa[0] == "s" and pb[0] == "s":
            if pa[1] != pb[1]:
                raise TrimError("Randstueck kreuzt eine Mantellinie (%d-%d)"
                                % (a, b))
            return pa[1]
        if pa[0] == "s" or pb[0] == "s":
            s, k = (pa[1], pb[1]) if pa[0] == "s" else (pb[1], pa[1])
            if k not in (s - 1, s):
                raise TrimError("Randstueck kreuzt eine Mantellinie (%d-%d)"
                                % (a, b))
            return s
        k, j = pa[1], pb[1]
        if k == j:
            va, vb = uv[a][1], uv[b][1]
            if vb < va:
                return k + 1        # abwaerts: Gebiet links = rechts der Linie
            if vb > va:
                return k
            raise TrimError("Randstueck ohne Laenge (%d-%d)" % (a, b))
        if abs(k - j) == 1:
            return max(k, j)
        raise TrimError("Randstueck ueberspringt eine Mantellinie (%d-%d)"
                        % (a, b))

    segs: List[Tuple[int, int, int]] = []
    nxt: Dict[int, int] = {}
    for loop in loops:
        m = len(loop)
        if m < 2:
            raise TrimError("Rand zu kurz")
        ids = []
        for i in range(m):
            a, b = loop[i], loop[(i + 1) % m]
            if a == b:
                raise TrimError("doppelter Knoten im Rand")
            ids.append(len(segs))
            segs.append((a, b, strip_of(a, b)))
        for i, sid in enumerate(ids):
            nxt[sid] = ids[(i + 1) % len(ids)]

    on_r: Dict[int, List[Tuple[float, int]]] = {}
    for n, p in pos.items():
        if p[0] == "r":
            on_r.setdefault(p[1], []).append((uv[n][1], n))
    for liste in on_r.values():
        liste.sort()

    events: Dict[Tuple[int, int], list] = {}
    for sid, (a, b, s) in enumerate(segs):
        if pos[b][0] == "r":
            events.setdefault((s, pos[b][1]), []).append(
                (uv[b][1], 0, sid, b))
        if pos[a][0] == "r":
            events.setdefault((s, pos[a][1]), []).append(
                (uv[a][1], 1, sid, a))

    link: Dict[int, Tuple[int, List[int]]] = {}
    for (s, k), evs in events.items():
        up = (k == s)                   # rechte Linie: aufwaerts
        if not up and k != s - 1:
            raise TrimError("Ereignis an fremder Linie")
        evs.sort(key=lambda e: ((e[0] if up else -e[0]), e[1]))
        # Gleiche Hoehe (derselbe Knoten): Liegt die Linie dort im Gebiet
        # (ein Ankommen ist offen), schliesst zuerst ein Abgehen -- die
        # Spitze einer Bohrung beruehrt die Linie von innen. Sonst erst
        # Ankommen, dann Abgehen: der Rand streift die Linie von aussen.
        geordnet = []
        offen_ = False
        i = 0
        while i < len(evs):
            j = i
            while j < len(evs) and evs[j][0] == evs[i][0]:
                j += 1
            gruppe = evs[i:j]
            an = [e for e in gruppe if e[1] == 0]
            ab = [e for e in gruppe if e[1] == 1]
            while an or ab:
                if offen_ and ab:
                    geordnet.append(ab.pop(0))
                    offen_ = False
                elif not offen_ and an:
                    geordnet.append(an.pop(0))
                    offen_ = True
                else:
                    geordnet.extend(an + ab)
                    an, ab = [], []
            i = j
        offen = None
        for e in geordnet:
            if e[1] == 0:
                if offen is not None:
                    raise TrimError("Rand an Mantellinie nicht paarig"
                                    " (Streifen %d, Linie %d)" % (s, k))
                offen = e
            else:
                if offen is None:
                    raise TrimError("Rand an Mantellinie nicht paarig"
                                    " (Streifen %d, Linie %d)" % (s, k))
                va, vd = offen[0], e[0]
                lo_, hi_ = min(va, vd), max(va, vd)
                mitte = [n for v, n in on_r.get(k, ())
                         if lo_ < v < hi_ and n != offen[3] and n != e[3]]
                if not up:
                    mitte.reverse()
                extra = ([offen[3]] if offen[3] != e[3] else []) + mitte
                link[offen[2]] = (e[2], extra)
                offen = None
        if offen is not None:
            raise TrimError("Rand an Mantellinie nicht paarig")

    used = [False] * len(segs)
    zyklen: List[Tuple[int, List[int]]] = []
    for start in range(len(segs)):
        if used[start]:
            continue
        s = segs[start][2]
        nodes: List[int] = []
        cur = start
        schritte = 0
        while True:
            if used[cur]:
                if cur == start:
                    break
                raise TrimError("Zelle laesst sich nicht schliessen")
            used[cur] = True
            a, b, s2 = segs[cur]
            if s2 != s:
                raise TrimError("Zelle wechselt den Streifen")
            nodes.append(a)
            if pos[b][0] == "r":
                if cur not in link:
                    raise TrimError("Rand an Mantellinie ohne Partner")
                cur, extra = link[cur]
                nodes.extend(extra)
            else:
                cur = nxt[cur]
            schritte += 1
            if schritte > len(segs) + 2:
                raise TrimError("Zelle laesst sich nicht schliessen")
        zyklen.append((s, nodes))

    xy = {n: uv[n] for n in pos}
    benutzt = {n for _s, nodes in zyklen for n in nodes}
    if any(n not in benutzt for n in inner):
        raise TrimError("Querteilung ausserhalb des Gebiets")
    teile = []
    loecher = []
    for s, nodes in zyklen:
        a2 = _area2(nodes, xy)
        if a2 > 0.0:
            teile.append([s, nodes, []])
        elif a2 < 0.0:
            loecher.append((s, nodes))
        else:
            raise TrimError("Zelle ohne Flaeche")
    for s, nodes in loecher:
        for t in teile:
            if t[0] == s and _inside(uv[nodes[0]], t[1], xy):
                t[2].append(nodes)
                break
        else:
            raise TrimError("Loch ohne umgebende Zelle (Streifen %d, %d Knoten"
                            " ab %d)" % (s, len(nodes), nodes[0]))
    return [tuple(t) for t in teile]


def fan_apex(poly: Sequence[int], xy) -> Optional[int]:
    """Index einer konvexen Ecke, von der aus der Faecher das Polygon
    zerlegt (alle Faecherdreiecke positiv) -- die mit den besten Dreiecken.
    None, wenn es keine gibt."""
    n = len(poly)
    if n < 3 or len(set(poly)) != n:
        return None
    xs = [xy[p][0] for p in poly]
    ys = [xy[p][1] for p in poly]
    groesse = (max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2
    if groesse <= 0.0:
        return None
    eps = 1e-10 * groesse
    best = None
    for i in range(n):
        a = xy[poly[i]]
        vor, nach = xy[poly[i - 1]], xy[poly[(i + 1) % n]]
        if _cross(vor, a, nach) <= eps:
            continue                        # nicht deutlich konvex
        qmin = None
        for k in range(1, n - 1):
            b, c = xy[poly[(i + k) % n]], xy[poly[(i + k + 1) % n]]
            ar = _cross(a, b, c)
            if ar <= eps:
                qmin = None
                break
            lang = max((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2,
                       (c[0] - a[0]) ** 2 + (c[1] - a[1]) ** 2,
                       (c[0] - b[0]) ** 2 + (c[1] - b[1]) ** 2)
            q = ar / lang
            qmin = q if qmin is None else min(qmin, q)
        if qmin is not None and (best is None or qmin > best[0]):
            best = (qmin, i)
    return None if best is None else best[1]


#: Wie oft eine Zelle hoechstens geteilt wird, um faechersichere Stuecke
#: zu bekommen (2 -> bis zu 4 Stuecke). Typischer Fall: Die Spitze einer
#: Bohrung liegt zwischen zwei Mantellinien, die Zelle umgreift sie
#: C-foermig; EINE Diagonale von der Spitze zu einer Ecke gegenueber
#: macht daraus zwei Faecher.
SPLIT_DEPTH = 2
#: Groessere Zellen werden nur als ganzer Faecher genommen oder gleich
#: trianguliert (ab 1.47).
FAN_MAX = 48


def fan_pieces(poly: Sequence[int], xy, depth: int = 0, uv=None):
    """Zerlegt ein einfaches Polygon entlang von Diagonalen zwischen
    vorhandenen Ecken in faechersichere Stuecke (jedes beginnt an seiner
    Faecherecke). None, wenn das nicht gelingt."""
    poly = list(poly)
    n = len(poly)
    if len(set(poly)) != n:
        return None
    apex = fan_apex(poly, xy)
    if apex is not None:
        return [poly[apex:] + poly[:apex]]
    if depth >= SPLIT_DEPTH or n < 5:
        return None
    xs = [xy[p][0] for p in poly]
    ys = [xy[p][1] for p in poly]
    groesse = (max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2
    eps = 1e-12 * groesse
    knicke = []
    for i in range(n):
        a, b, c = xy[poly[i - 1]], xy[poly[i]], xy[poly[(i + 1) % n]]
        l1 = math.hypot(b[0] - a[0], b[1] - a[1])
        l2 = math.hypot(c[0] - b[0], c[1] - b[1])
        if l1 * l2 <= 0.0:
            continue
        s = _cross(a, b, c) / (l1 * l2)
        if s < -1e-9:
            # einspringend. Zuerst die Wendestellen in u (Spitze einer
            # Bohrung), dann die am staerksten einspringenden Ecken.
            dot = ((b[0] - a[0]) * (c[0] - b[0])
                   + (b[1] - a[1]) * (c[1] - b[1])) / (l1 * l2)
            wende = False
            if uv is not None:
                u1 = uv[poly[i]][0]
                rausch = 1e-12 + 1e-9 * abs(u1)
                j, k_ = i - 1, i + 1
                while abs(uv[poly[j % n]][0] - u1) <= rausch and j > i - n:
                    j -= 1
                while abs(uv[poly[k_ % n]][0] - u1) <= rausch and k_ < i + n:
                    k_ += 1
                u0, u2 = uv[poly[j % n]][0], uv[poly[k_ % n]][0]
                wende = (u0 - u1) * (u2 - u1) > 0.0
            knicke.append((wende, math.atan2(-s, dot), i))
    knicke.sort(reverse=True)
    konvex = set()
    for j in range(n):
        if _cross(xy[poly[j - 1]], xy[poly[j]], xy[poly[(j + 1) % n]]) > eps:
            konvex.add(j)
    for _wende, _w, i in knicke[:4]:
        ziele = sorted((j for j in range(n)
                        if j != i and (j - i) % n not in (1, n - 1)),
                       key=lambda j: (j not in konvex,
                                      abs(((j - i) % n) - n / 2.0)))
        for j in ziele:
            p, q = xy[poly[i]], xy[poly[j]]
            frei = True
            for k in range(n):
                a, b = xy[poly[k]], xy[poly[(k + 1) % n]]
                if k in (i, j) or (k + 1) % n in (i, j):
                    continue
                if _segments_cross(p, q, a, b, eps) or \
                        (abs(_cross(p, q, a)) <= eps and
                         min(p[0], q[0]) < a[0] < max(p[0], q[0])):
                    frei = False
                    break
            if not frei:
                continue
            mid = (0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1]))
            if not _inside(mid, poly, xy):
                continue
            if i < j:
                t1, t2 = poly[i:j + 1], poly[j:] + poly[:i + 1]
            else:
                t1, t2 = poly[i:] + poly[:j + 1], poly[j:i + 1]
            if _area2(t1, xy) <= eps or _area2(t2, xy) <= eps:
                continue
            s1 = fan_pieces(t1, xy, depth + 1, uv)
            if s1 is None:
                continue
            s2 = fan_pieces(t2, xy, depth + 1, uv)
            if s2 is None:
                continue
            return s1 + s2
    return None


def _segments_cross(p, q, r, s, eps) -> bool:
    """Schneiden sich die Strecken p-q und r-s im Inneren?"""
    d1, d2 = _cross(p, q, r), _cross(p, q, s)
    d3, d4 = _cross(r, s, p), _cross(r, s, q)
    if ((d1 > eps and d2 < -eps) or (d1 < -eps and d2 > eps)) and \
            ((d3 > eps and d4 < -eps) or (d3 < -eps and d4 > eps)):
        return True
    return False


def _bridge(poly: List[int], hole: Sequence[int], others, xy) -> List[int]:
    """Verbindet ein Loch mit dem Umriss (zwei deckungsgleiche Kanten)."""
    hm = max(range(len(hole)), key=lambda i: (xy[hole[i]][0],
                                               xy[hole[i]][1]))
    m = xy[hole[hm]]
    xs = [xy[p][0] for p in poly]
    ys = [xy[p][1] for p in poly]
    eps = 1e-12 * ((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2)
    reihen = [poly, list(hole)] + [list(o) for o in others]
    for vi in sorted(range(len(poly)),
                     key=lambda i: (xy[poly[i]][0] - m[0]) ** 2
                     + (xy[poly[i]][1] - m[1]) ** 2):
        v = xy[poly[vi]]
        frei = True
        for r in reihen:
            nr = len(r)
            for j in range(nr):
                a, b = xy[r[j]], xy[r[(j + 1) % nr]]
                if a == v or b == v or a == m or b == m:
                    continue
                if _segments_cross(m, v, a, b, eps):
                    frei = False
                    break
            if not frei:
                break
        if not frei:
            continue
        mid = (0.5 * (m[0] + v[0]), 0.5 * (m[1] + v[1]))
        if not _inside(mid, poly, xy) or _inside(mid, hole, xy):
            continue
        h = list(hole[hm:]) + list(hole[:hm + 1])
        return poly[:vi + 1] + h + poly[vi:]
    raise TrimError("Loch laesst sich nicht anbinden")


def triangulate(outer: Sequence[int], holes: Sequence[Sequence[int]],
                xy) -> List[Tuple[int, int, int]]:
    """Ohrenschneiden, Loecher ueber Bruecken angebunden. Umriss gegen,
    Loecher im Uhrzeigersinn."""
    poly = list(outer)
    rest = sorted((list(h) for h in holes),
                  key=lambda h: -max(xy[p][0] for p in h))
    while rest:
        h = rest.pop(0)
        poly = _bridge(poly, h, rest, xy)
    pts = [xy[p] for p in poly]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    groesse = (max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2
    eps = 1e-12 * groesse
    idx = list(range(len(poly)))
    tris: List[Tuple[int, int, int]] = []

    def drin(q, a, b, c):
        return (_cross(a, b, q) >= -eps and _cross(b, c, q) >= -eps
                and _cross(c, a, q) >= -eps)

    while len(idx) > 3:
        n = len(idx)
        kand = []
        for j in range(n):
            a, b, c = pts[idx[j - 1]], pts[idx[j]], pts[idx[(j + 1) % n]]
            ar = _cross(a, b, c)
            if ar <= eps:
                continue
            lang = max((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2,
                       (c[0] - b[0]) ** 2 + (c[1] - b[1]) ** 2,
                       (a[0] - c[0]) ** 2 + (a[1] - c[1]) ** 2)
            kand.append((-ar / lang, j))
        kand.sort()
        gewaehlt = None
        for _q, j in kand:
            ip, ic, inn = idx[j - 1], idx[j], idx[(j + 1) % n]
            a, b, c = pts[ip], pts[ic], pts[inn]
            frei = True
            for r in idx:
                if r in (ip, ic, inn):
                    continue
                q = pts[r]
                if q == a or q == b or q == c:
                    continue
                if drin(q, a, b, c):
                    frei = False
                    break
            if frei:
                gewaehlt = j
                break
        if gewaehlt is None:
            raise TrimError("Ohrenschneiden findet kein Ohr")
        j = gewaehlt
        tris.append((poly[idx[j - 1]], poly[idx[j]], poly[idx[(j + 1) % n]]))
        del idx[j]
    a, b, c = (pts[i] for i in idx)
    if _cross(a, b, c) <= eps:
        raise TrimError("Rest ohne Flaeche")
    tris.append(tuple(poly[i] for i in idx))
    return tris


def _convex_start(loop: Sequence[int], xy) -> List[int]:
    """Polygon so drehen, dass die erste Ecke am deutlichsten konvex ist
    (manche Programme nehmen die Normale aus der ersten Ecke, siehe polys)."""
    n = len(loop)
    if n < 4:
        return list(loop)
    best, best_k = None, 0
    for k in range(n):
        a, b, c = xy[loop[k - 1]], xy[loop[k]], xy[loop[(k + 1) % n]]
        l1 = math.hypot(b[0] - a[0], b[1] - a[1])
        l2 = math.hypot(c[0] - b[0], c[1] - b[1])
        if l1 * l2 <= 0.0:
            continue
        s = _cross(a, b, c) / (l1 * l2)
        if best is None or s > best:
            best, best_k = s, k
    return list(loop[best_k:]) + list(loop[:best_k])


def _merge(tris, xy, max_verts: int) -> List[List[int]]:
    """Dreiecke zu konvexen Polygonen mit hoechstens `max_verts` Ecken."""
    from .polys import merge_planar
    knoten = sorted({n for t in tris for n in t})
    lokal = {n: i for i, n in enumerate(knoten)}
    punkte = [(xy[n][0], xy[n][1], 0.0) for n in knoten]
    loops = merge_planar(punkte, [tuple(lokal[n] for n in t) for t in tris],
                         max_verts, convex=True)
    return [_convex_start([knoten[i] for i in l], xy) for l in loops]


def split_at(poly: Sequence[int], cuts, xy) -> List[List[int]]:
    """Teilt ein Polygon entlang vorgegebener Diagonalen (Knotenpaare),
    soweit beide Enden im Polygon liegen und die Diagonale innen
    verlaeuft."""
    poly = list(poly)
    n = len(poly)
    for a, b in cuts:
        if a not in poly or b not in poly:
            continue
        i, j = poly.index(a), poly.index(b)
        if (j - i) % n in (0, 1, n - 1):
            continue
        p, q = xy[a], xy[b]
        xs = [xy[x][0] for x in poly]
        ys = [xy[x][1] for x in poly]
        eps = 1e-12 * ((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2)
        if any(_segments_cross(p, q, xy[poly[k]], xy[poly[(k + 1) % n]], eps)
               for k in range(n) if poly[k] not in (a, b)
               and poly[(k + 1) % n] not in (a, b)):
            continue
        if not _inside((0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])), poly, xy):
            continue
        if i < j:
            t1, t2 = poly[i:j + 1], poly[j:] + poly[:i + 1]
        else:
            t1, t2 = poly[i:] + poly[:j + 1], poly[j:i + 1]
        if _area2(t1, xy) <= eps or _area2(t2, xy) <= eps:
            continue
        rest = [c for c in cuts if c != (a, b)]
        return split_at(t1, rest, xy) + split_at(t2, rest, xy)
    return [poly]


def mesh_piece(outer: Sequence[int], holes: Sequence[Sequence[int]], xy,
               hidden=frozenset(), max_ngon: int = 256, uv=None, cuts=()):
    """Dreiecke (fuer BRepMesh), N-Gon-Schleifen und Quad-Schleifen einer
    Zelle. Knoten in `hidden` (Mittelpunkt einer Kegelnaht) stehen nur in
    den Dreiecken."""
    stuecke = None
    if not holes:
        stuecke = []
        for teil in split_at(outer, list(cuts), xy):
            # Faechersichere Stuecke suchen nur bei kleinen Zellen; sonst
            # gleich Ohrenschneiden (unten). GEMESSEN (Testmodell E, 10.10.2026,
            # mit 1.47): fan_pieces kostete an Zellen mit vielen Kanten-
            # punkten 192 von 227 s.
            f = fan_pieces(teil, xy, 0, uv) if len(teil) <= FAN_MAX or \
                fan_apex(teil, xy) is not None else None
            if f is None:
                stuecke = None
                break
            stuecke += f
    if stuecke is not None and all(len(s) <= max_ngon for s in stuecke):
        tris, ngons, quads = [], [], []
        for rot in stuecke:
            tris += [(rot[0], rot[k], rot[k + 1])
                     for k in range(1, len(rot) - 1)]
            # Ausgegeben wird ohne versteckte Knoten (sie liegen gerade auf
            # einer Seite, die Faecherecke ist nie einer).
            red = [n for n in rot if n not in hidden]
            ngons.append(red)
            if len(red) <= 4:
                quads.append(red)
            else:
                quads += _merge([(red[0], red[k], red[k + 1])
                                 for k in range(1, len(red) - 1)], xy, 4)
    else:
        if hidden and any(n in hidden for n in outer):
            raise TrimError("versteckter Knoten in einer Zelle ohne Faecher")
        tris = triangulate(outer, holes, xy)
        ngons = _merge(tris, xy, max_ngon)
        quads = _merge(tris, xy, 4)
    return tris, ngons, quads


def check_mesh(loops, tris, xy, rel: float = 1e-7) -> None:
    """Deckt die Zerlegung genau das Gebiet ab? Flaeche gleich, jedes
    Dreieck positiv, Rand genau einmal, innere Kanten genau zweimal."""
    soll = sum(_area2(l, xy) for l in loops)
    ist = 0.0
    alle = [xy[n] for l in loops for n in l]
    xs = [p[0] for p in alle]
    ys = [p[1] for p in alle]
    groesse = (max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2
    for a, b, c in tris:
        ar = _cross(xy[a], xy[b], xy[c])
        if ar <= 1e-14 * groesse:
            raise TrimError("Dreieck ohne Flaeche oder umgeklappt")
        ist += ar
    if soll <= 0.0 or abs(ist - soll) > rel * soll + 1e-12 * groesse:
        raise TrimError("Zellen decken das Gebiet nicht ab (%.9g statt %.9g)"
                        % (ist, soll))
    kanten: Dict[Tuple[int, int], int] = {}
    for a, b, c in tris:
        for x, y in ((a, b), (b, c), (c, a)):
            kanten[(x, y)] = kanten.get((x, y), 0) + 1
    rand = set()
    for l in loops:
        m = len(l)
        for i in range(m):
            rand.add((l[i], l[(i + 1) % m]))
    for e, z in kanten.items():
        if z != 1:
            raise TrimError("Kante doppelt belegt")
        if e not in rand and (e[1], e[0]) not in kanten:
            raise TrimError("offene Kante in der Zerlegung")
    for e in rand:
        if e not in kanten:
            raise TrimError("Randkante ohne Dreieck")


# --------------------------------------------------------------- mit Kernel
def _xyz(p):
    return (p.X(), p.Y(), p.Z())


def _developer(ad, is_cone: bool, uc: float, vc: float):
    """Abwicklung (u, v) -> (x, y): laengentreu fuer Zylinder und Kegel,
    Umlaufsinn wie in (u, v)."""
    if is_cone:
        kegel = ad.Cone()
        r0, s = kegel.RefRadius(), math.sin(kegel.SemiAngle())
        if abs(s) < 1e-9:
            raise TrimError("Kegel ohne Oeffnung")
        a = abs(s)

        def roh(u, v):
            rho = abs(v + r0 / s)
            return (rho * math.cos(u * a), rho * math.sin(u * a))
    else:
        r = ad.Cylinder().Radius()

        def roh(u, v):
            return (r * u, v)
    p0, p1, p2 = roh(uc, vc), roh(uc + 1e-3, vc), roh(uc, vc + 1e-3)
    if _cross(p0, p1, p2) < 0.0:
        return lambda u, v: (lambda p: (-p[0], p[1]))(roh(u, v))
    return roh


#: Ab 1.66.2: Ein als Kreis gemessener B-Spline (step2.grid._measure) mit
#: Pfeilhoehe hoechstens FAST_GERADE x Laenge, der hoechstens FAST_QUER mm
#: quer zu den Mantellinien laeuft, gilt als Trimmkante. GEMESSEN (Kundenmodell
#: Proto 0, f0123, 24.10.2026): Seitenkante einer Kegelwand, Kreis R 7 911
#: mm (Pfeil 0,009 mm auf 24 mm), 0,53 mm quer -- die Flaeche ging sonst an
#: das beschnittene Raster mit schiefen Linien (sichtbar). Global
#: (alle solchen Kanten frei) wurde Proto 0 schlechter (> 10 Grad 37 -> 153
#: mm2, Rippenenden und Streifen um den Kegelmantel). 0 schaltet ab.
FAST_GERADE = 1e-3
FAST_QUER = 0.6


def _fast_gerade(rec, quer) -> bool:
    if FAST_GERADE <= 0.0 or rec.get("pfeil") is None or rec.get("vorgabe") is not None:
        return False
    return rec["pfeil"] <= FAST_GERADE * rec.get("laenge", 0.0) and quer <= FAST_QUER


def candidate(face, env) -> Optional[dict]:
    """Zylinder oder Kegel mit beliebigem Rand aus Kreisen (laengs u),
    Geraden (laengs v) und Trimmkanten. None, wenn die Flaeche nicht
    passt (Pol, innere Kante, Rand nicht geschlossen)."""
    from .occ import cls, const, static

    ad = env["BRepAdaptor_Surface"](face, True)
    typ = ad.GetType()
    is_cone = typ == env["CONE"]
    if not is_cone and typ != const("GeomAbs", "GeomAbs_Cylinder",
                                    "GeomAbs_SurfaceType"):
        return None
    WireExplorer = cls("BRepTools", "BRepTools_WireExplorer")
    as_wire = static("TopoDS", "TopoDS", "Wire")
    TopExp_Explorer = env["TopExp_Explorer"]
    FORWARD, REVERSED = env["FORWARD"], env["REVERSED"]

    if is_cone:
        _k = ad.Cone()
        _r0, _s = _k.RefRadius(), math.sin(_k.SemiAngle())

        def uv_r(v):
            return _r0 + v * _s
    else:
        _r0 = ad.Cylinder().Radius()

        def uv_r(v):
            return _r0
    loops = []
    us_all, vs_all = [], []
    wx = TopExp_Explorer(face, env["WIRE"])
    while wx.More():
        wire = as_wire(wx.Current())
        wx.Next()
        occs = []
        we = WireExplorer(wire, face)
        while we.More():
            edge = we.Current()
            we.Next()
            ori = edge.Orientation()
            if ori not in (FORWARD, REVERSED):
                return None
            if env["degenerated"](edge):
                return None                     # Pol: noch nicht
            c2 = env["BRepAdaptor_Curve2d"](edge, face)
            a, b = c2.FirstParameter(), c2.LastParameter()
            us, vs = [], []
            for i in range(9):
                p = c2.Value(a + (b - a) * i / 8.0)
                us.append(p.X())
                vs.append(p.Y())
            us_all += us
            vs_all += vs
            du, dv = max(us) - min(us), max(vs) - min(vs)
            # Laengs u oder v, mit Luft fuer ungenaue Daten. GEMESSEN
            # (Testmodell D, Teil -6, 10.10.2026): Die Naht eines Zylinders
            # laeuft in (u, v) um 0,000115 rad schraeg ueber 1,6 mm --
            # weit unter jeder Toleranz, aber ueber 1e-6 relativ.
            rad = abs(uv_r(0.5 * (min(vs) + max(vs))))
            if dv <= max(1e-6 * max(du, dv) + 1e-9, ISO_TOL):
                art = "circle"
            elif du * rad <= max(1e-6 * max(du * rad, dv) + 1e-9, ISO_TOL):
                art = "line"
            else:
                art = "trim"
            rec = env["record"](edge)
            kind = rec["kind"]
            if art == "trim" and kind == "circle" and _fast_gerade(rec, du * rad):
                # Ab 1.66.2: gemessener "Kreis", der fast gerade ist und nur
                # wenig quer zu den Mantellinien laeuft, ist eine Trimmkante
                rec["kind"] = kind = None
                for k_ in ("radius", "span", "center", "axis", "need", "group"):
                    rec.pop(k_, None)
            if (art == "trim") != (kind is None) or \
                    (art != "trim" and kind != art):
                return None
            rev = ori == REVERSED
            o = {"edge": edge, "c2": c2, "rec": rec, "cls": art, "rev": rev,
                 "a2": a, "b2": b, "seam": False,
                 "start": (us[-1], vs[-1]) if rev else (us[0], vs[0]),
                 "end": (us[0], vs[0]) if rev else (us[-1], vs[-1])}
            occs.append(o)
        if not occs:
            return None
        loops.append(occs)
    if not loops:
        return None
    # Naht: dieselbe Gerade zweimal in der Flaeche (nicht IsClosed allein,
    # siehe step2.grid: halbierte Flaechen melden die Trennkante als
    # geschlossen).
    alle = [o for occs in loops for o in occs]
    for o in alle:
        if o["cls"] == "line" and sum(1 for p in alle
                                      if p["edge"].IsSame(o["edge"])) == 2:
            o["seam"] = True
            if is_cone:
                # wie step2.grid: BRepMesh verwirft das Netz eines Kegels,
                # dessen Naht nur zwei Punkte hat
                o["rec"]["min"] = max(o["rec"]["min"], 2)
    umin, umax = min(us_all), max(us_all)
    vmin, vmax = min(vs_all), max(vs_all)
    if umax - umin < 1e-9 or vmax - vmin < 1e-9:
        return None
    dev = _developer(ad, is_cone, 0.5 * (umin + umax), 0.5 * (vmin + vmax))

    # Kette pruefen: Ende eines Stuecks = Anfang des naechsten
    def kette(occs):
        n = len(occs)
        for i in range(n):
            p, q = dev(*occs[i]["end"]), dev(*occs[(i + 1) % n]["start"])
            if math.hypot(p[0] - q[0], p[1] - q[1]) > 1e-3:
                return False
        return True
    for occs in loops:
        if not kette(occs):
            return None
    if is_cone:
        kegel = ad.Cone()
        r0, s = kegel.RefRadius(), math.sin(kegel.SemiAngle())
        rmax = max(abs(r0 + vmin * s), abs(r0 + vmax * s))
    else:
        rmax = ad.Cylinder().Radius()
    return {"face": face, "surface": ad, "is_cone": is_cone, "loops": loops,
            "umin": umin, "umax": umax, "vmin": vmin, "vmax": vmax,
            "dev": dev, "rmax": rmax}


def _occs(k, art=None):
    return [o for occs in k["loops"] for o in occs
            if art is None or o["cls"] == art]


def couple(cands, groups, max_ratio: float) -> None:
    """Alle Kreise einer getrimmten Flaeche bekommen dieselbe Teilung."""
    for k in cands:
        recs = []
        for o in _occs(k, "circle"):
            if not any(o["rec"] is r for r in recs):
                recs.append(o["rec"])
        if not recs:
            continue
        zahlen = [r["need"] for r in recs]
        if max(zahlen) > max_ratio * min(zahlen):
            k["bad"] = "Kreise zu verschieden"
            continue
        for r in recs[1:]:
            groups.union(recs[0]["group"], r["group"])


def _fixed_rulings(k, groups, bedarf) -> None:
    kreise = _occs(k, "circle")
    if not kreise:
        k["fixed"] = False
        return
    gruppen = {groups.find(o["rec"]["group"]) for o in kreise}
    if len(gruppen) != 1:
        raise TrimError("Kreise verschieden geteilt")
    delta = 2.0 * math.pi / float(bedarf[gruppen.pop()])
    ketten = [[o["c2"].Value(t).X() for t in o["rec"]["params"]]
              for o in kreise]
    rul = merge_values([u for kette in ketten for u in kette], SNAP * delta)
    # Nur Linien, die JEDER Kreis, der sie ueberspannt, als Knoten hat.
    # GEMESSEN (Testmodell B, 10.10.2026): Ein Bogen laesst einen
    # gemeinsamen Punkt weg, der seinem Ende naeher als KEEP_OFF kommt
    # (step2.grid.arc_targets); der Kreis gegenueber hat ihn. Als
    # Mantellinie wuerde er den Bogen ohne Knoten kreuzen.
    sn = snaps_for(rul, delta)
    gut = []
    for i, u in enumerate(rul):
        frei = True
        for kette in ketten:
            for a, b in zip(kette, kette[1:]):
                if min(a, b) < u - sn[i] and max(a, b) > u + sn[i]:
                    frei = False
                    break
            if not frei:
                break
        if frei:
            gut.append(u)
    rul = gut
    if not rul:
        raise TrimError("keine Mantellinie")
    while rul[0] - k["umin"] > delta * (1.0 + SEGMENT_SLACK):
        rul.insert(0, rul[0] - delta)
    while k["umax"] - rul[-1] > delta * (1.0 + SEGMENT_SLACK):
        rul.append(rul[-1] + delta)
    k.update(fixed=True, rulings=rul, delta=delta,
             snaps=snaps_for(rul, delta))


#: Ab 1.66.2: Mantelstuecke ohne feste Kreise im SubD-Modus so fein wie
#: Teilkreise (siehe `_free_rulings`).
TEIL_MANTEL = True


def _free_rulings(k, kanten, deflection, angle) -> None:
    from .grid import ladder, segments_needed
    stellen = [o["start"][0] for o in _occs(k)]
    for o in _occs(k, "trim"):
        for k2, o2 in kanten[id(o["rec"])][1]:
            if k2 is k or k2.get("bad") or not k2.get("fixed"):
                continue
            # Kreuzungen UND Wendestellen der Nachbarflaeche. GEMESSEN
            # (Kegel mit Querbohrung, 10.10.2026): Ohne die Wendestellen
            # liegt auf der Bohrungswand oben und unten je ein Punkt
            # zwischen zwei Mantellinien, die Zelle ist nicht faechersicher
            # und zerfaellt in ein Dreieck und ein Fuenfeck.
            for t in [t for t, _kk in o2.get("cross", ())] + \
                    list(o2.get("ext", ())):
                stellen.append(o["c2"].Value(t).X())
    # 1.48.0 h: Zylinder und Kegel sind nur in einer Richtung gewoelbt --
    # im SubD-Modus reicht die Teilung nach der Grenzkurve (grid).
    delta = 2.0 * math.pi / float(ladder(segments_needed(
        k["rmax"], deflection, angle, True)))
    # Ab 1.66.2: ein Stueck Mantel (kein voller Umlauf) laeuft wie ein
    # Teilkreis tangential in seine Nachbarn -- Teilung wie Teilkreise im
    # SubD-Modus (grid.subd_teil_segments). GEMESSEN (Kundenmodell, Rippen-
    # ende f0062, 24.10.2026): 9 Mantellinien je Vollkreis, 40 Grad breite
    # Spalten, 31 mm2 ueber 3 Grad.
    from . import grid as _g
    if TEIL_MANTEL and _g.SUBD_DEFL and _g.SUBD_TEIL \
            and k["umax"] - k["umin"] < 2.0 * math.pi * 0.98:
        n_t = ladder(_g.subd_teil_segments(k["rmax"], _g.SUBD_DEFL))
        delta = min(delta, 2.0 * math.pi / float(n_t))
    rul = raster(stellen, k["umin"], k["umax"], delta)
    k.update(fixed=False, rulings=rul, delta=delta,
             snaps=snaps_for(rul, delta))


def _analyse(o, k) -> None:
    """u-Wendestellen und Kreuzungen einer Trimmkante mit den Mantellinien
    der Flaeche `k` (Kurvenparameter)."""
    c2, a, b = o["c2"], o["a2"], o["b2"]
    delta = k["delta"]

    def u(t):
        return c2.Value(t).X()
    ts = [a + (b - a) * i / 64.0 for i in range(65)]
    us = [u(t) for t in ts]
    i = 0
    while i < len(ts) - 1 and len(ts) < 8192:
        if abs(us[i + 1] - us[i]) > delta / 8.0:
            tm = 0.5 * (ts[i] + ts[i + 1])
            ts.insert(i + 1, tm)
            us.insert(i + 1, u(tm))
        else:
            i += 1
    ext = []
    gr = 0.5 * (math.sqrt(5.0) - 1.0)
    for i in range(1, len(ts) - 1):
        d0, d1 = us[i] - us[i - 1], us[i + 1] - us[i]
        if d0 * d1 >= 0.0:
            continue
        vz = 1.0 if d0 > 0.0 else -1.0          # Maximum, wenn erst steigend
        lo, hi = ts[i - 1], ts[i + 1]
        x1, x2 = hi - gr * (hi - lo), lo + gr * (hi - lo)
        f1, f2 = vz * u(x1), vz * u(x2)
        for _ in range(80):
            if f1 > f2:
                hi, x2, f2 = x2, x1, f1
                x1 = hi - gr * (hi - lo)
                f1 = vz * u(x1)
            else:
                lo, x1, f1 = x1, x2, f2
                x2 = lo + gr * (hi - lo)
                f2 = vz * u(x2)
        ext.append(0.5 * (lo + hi))
    ext = sorted(t for t in ext
                 if min(abs(t - a), abs(t - b)) > 1e-9 * abs(b - a))
    grenzen = [a] + ext + [b]
    kreuz = []
    rul = k["rulings"]
    for t0, t1 in zip(grenzen, grenzen[1:]):
        u0, u1 = u(t0), u(t1)
        lo_u, hi_u = min(u0, u1), max(u0, u1)
        for kk, uk in enumerate(rul):
            if not (lo_u < uk < hi_u):
                continue
            lo, hi = t0, t1
            vz = 1.0 if u0 < u1 else -1.0
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if vz * (u(mid) - uk) < 0.0:
                    lo = mid
                else:
                    hi = mid
            kreuz.append((0.5 * (lo + hi), kk))
    o["ext"], o["cross"] = ext, kreuz


def _reference(rec, tol_d: float, tol_a: float) -> Optional[List[float]]:
    """Kurvenparameter, wie BRepMesh die Kante teilen wuerde.

    GEMESSEN (Testmodell E, 10.10.2026): BRepMesh teilt
    eine Kante genau wie GCPnts_TangentialDeflection mit halbem Winkel und
    halber Deflection auf der 3D-Kurve (667 = 667, 351 = 351 Punkte)."""
    from .occ import cls
    try:
        TD = cls("GCPnts", "GCPnts_TangentialDeflection")
        g = TD(rec["curve"], float(tol_a), float(tol_d), 2)
        ts = [g.Parameter(i) for i in range(1, g.NbPoints() + 1)]
    except Exception:
        return None
    if len(ts) < 2:
        return None
    if ts[0] > ts[-1]:
        ts.reverse()
    return ts


def _refine(rec, ts: List[float], tol_d: float, tol_a: float,
            locker=None) -> List[float]:
    """Punkte dazwischen, wo Pfeil oder Knick zu gross sind.

    Gemessen wird je Abschnitt zwischen zwei Pflichtpunkten an dichten
    Proben (8 je Bezugsabschnitt von GCPnts_TangentialDeflection mit
    derselben Toleranz, mindestens 16): Pfeil zur Sehne und SUMME der
    Knicke. Bis zum Entwurf wurde der Knick nur zwischen erstem und
    letztem Teilstueck gemessen; an einer Kurve, die sich zwischen zwei
    Mantellinien mehrfach windet, waren das 41 statt 667 Punkte
    (Testmodell E, 10.10.2026). Die neuen Punkte folgen der Bezugsteilung
    (dichter, wo die Kurve staerker gekruemmt ist)."""
    ref = _reference(rec, tol_d, tol_a)
    c = rec["curve"]

    def index(t):
        """Lage von t in der Bezugsteilung (gebrochen)."""
        i = bisect.bisect_right(ref, t) - 1
        i = min(max(i, 0), len(ref) - 2)
        a, b = ref[i], ref[i + 1]
        return i + ((t - a) / (b - a) if b > a else 0.0)

    def param(x):
        i = min(max(int(math.floor(x)), 0), len(ref) - 2)
        return ref[i] + (x - i) * (ref[i + 1] - ref[i])

    out = [ts[0]]
    for t0, t1 in zip(ts, ts[1:]):
        if ref is not None:
            x0, x1 = index(t0), index(t1)
        else:
            x0, x1 = 0.0, 1.0
        m = max(16, 8 * int(math.ceil(abs(x1 - x0))))
        if ref is not None:
            sub = [param(x0 + (x1 - x0) * i / float(m)) for i in range(m + 1)]
        else:
            sub = [t0 + (t1 - t0) * i / float(m) for i in range(m + 1)]
        sub[0], sub[-1] = t0, t1
        ps = [_xyz(c.Value(t)) for t in sub]
        p0, p1 = ps[0], ps[-1]
        sx, sy, sz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        ls = math.sqrt(sx * sx + sy * sy + sz * sz)
        pfeil = 0.0
        for p in ps[1:-1]:
            dx, dy, dz = p[0] - p0[0], p[1] - p0[1], p[2] - p0[2]
            if ls > 1e-15:
                cx = dy * sz - dz * sy
                cy = dz * sx - dx * sz
                cz = dx * sy - dy * sx
                d = math.sqrt(cx * cx + cy * cy + cz * cz) / ls
            else:
                d = math.sqrt(dx * dx + dy * dy + dz * dz)
            pfeil = max(pfeil, d)
        knick = 0.0
        vor = None
        for i in range(m):
            e = [ps[i + 1][j] - ps[i][j] for j in range(3)]
            ne = math.sqrt(sum(x * x for x in e))
            if ne <= 0.0:
                continue
            if vor is not None:
                co = sum(x * y for x, y in zip(vor, e)) / ne
                knick += math.acos(max(-1.0, min(1.0, co)))
            vor = [x / ne for x in e]
        n = 1
        td, ta = tol_d, tol_a
        if locker is not None:
            # ab 1.66.6 (TRIM_SUBD_SPALTE): eigene Toleranz je Abschnitt
            lk = locker(t0, t1)
            if lk is not None:
                td, ta = lk
        if pfeil > td:
            n = max(n, int(math.ceil(math.sqrt(pfeil / td) - 1e-9)))
        if knick > ta:
            n = max(n, int(math.ceil(knick / ta - 1e-9)))
        for j in range(1, n):
            if ref is not None:
                out.append(param(x0 + (x1 - x0) * j / float(n)))
            else:
                out.append(t0 + (t1 - t0) * j / float(n))
        out.append(t1)
    return out


def _u_spanne(o) -> float:
    c2, a, b = o["c2"], o["a2"], o["b2"]
    us = [c2.Value(a + (b - a) * i / 8.0).X() for i in range(9)]
    return max(us) - min(us)


def _ist_quer(k, o) -> bool:
    """Laeuft die Trimmkante o ueberall quer zu den Mantellinien von k (je
    Achtel Weg in u mindestens TRIM_SUBD_QUER x Weg in v)?"""
    c2, a, b = o["c2"], o["a2"], o["b2"]
    r = max(1e-12, k.get("rmax", 0.0))
    ps = [c2.Value(a + (b - a) * i / 8.0) for i in range(9)]
    return all(abs(q.X() - p.X()) * r >= TRIM_SUBD_QUER * abs(q.Y() - p.Y())
               for p, q in zip(ps, ps[1:]))


def _enden(k) -> list:
    """Trimmkanten von k quer ueber das ganze Stueck (bis auf
    TRIM_SUBD_VOLL)."""
    if "_enden" not in k:
        voll = (k["umax"] - k["umin"]) * (1.0 - TRIM_SUBD_VOLL)
        k["_enden"] = [o2 for o2 in _occs(k, "trim") if _u_spanne(o2) >= voll]
    return k["_enden"]


def _quer_kanten(kanten) -> set:
    """Ab 1.66.6 (TRIM_SUBD_SPALTE): ids der Trimmkanten, die nicht feiner
    als die Mantellinien geteilt werden. Eine Kante gilt, wenn

    * an ihr nur Ebenen, Zylinder und Kegel liegen (`nur_analytisch` aus
      step2.grid) -- eine gewoelbte Freiformflaeche daneben braucht die
      Punkte (GEMESSEN, Kundenmodell, f0089: 13 -> 55 mm2 ueber 3 Grad);
    * sie fuer jede angrenzende getrimmte Flaeche ein Ende quer ueber das
      ganze Stueck ist, die Flaeche mindestens zwei solche Enden hat, alle
      quer (`_ist_quer`), und
    * alle diese Enden ebenfalls gelten (sonst behielte das andere Ende
      seine Zwischenpunkte, Dreiecke dazwischen -- GEMESSEN, Kundenmodell,
      Kehlen f0176/f0183 mit einem schraegen Ende: 36 -> 45 mm2; Proto 7,
      f0572/f0574 an einer Freiformflaeche: fuenf Dreiecke)."""
    ok = set()
    for rec, vork in kanten.values():
        br = [(k, o) for k, o in vork if not k.get("bad") and "cross" in o]
        if not br or not rec.get("nur_analytisch") or rec.get("vorgabe") is not None:
            continue
        gut = True
        for k, o in br:
            en = _enden(k)
            if len(en) < 2 or not any(o2 is o for o2 in en) \
                    or not all(_ist_quer(k, o2) for o2 in en):
                gut = False
                break
        if gut:
            ok.add(id(rec))
    geaendert = True
    while geaendert:
        geaendert = False
        for rec, vork in kanten.values():
            if id(rec) not in ok:
                continue
            for k, _o in vork:
                if k.get("bad"):
                    continue
                if any(id(o2["rec"]) not in ok for o2 in _enden(k)):
                    ok.discard(id(rec))
                    geaendert = True
                    break
    return ok


def _trim_params(rec, vorkommen, deflection, angle, quer_ok=False) -> List[float]:
    """Teilung einer Trimmkante: Enden, Wendestellen und Kreuzungen aller
    angrenzenden getrimmten Flaechen, dann verfeinert."""
    a, b = rec["a"], rec["b"]
    span = abs(b - a)
    pts = [[a, 0, []], [b, 0, []]]
    for k, o in vorkommen:
        pts += [[t, 1, []] for t in o["ext"]]
        pts += [[t, 2, [(k, o, kk)]] for t, kk in o["cross"]]
    # Ab 1.47: Kreuzungen der Linien beschnittener Nachbarflaechen
    # (step2.clip), damit deren Raster auf der Kante Knoten findet.
    pts += [[t, 2, []] for t in rec.get("zusatz", ())
            if min(abs(t - a), abs(t - b)) > 1e-9 * span]
    pts.sort(key=lambda p: p[0])
    zus: list = []
    for p in pts:
        if zus and abs(p[0] - zus[-1][0]) <= 1e-9 * span:
            q = zus[-1]
            if p[1] < q[1]:
                q[0], q[1] = p[0], p[1]
            q[2] += p[2]
        else:
            zus.append(p)
    zus[0][0], zus[-1][0] = a, b
    c = rec["curve"]

    def weit(p, q):
        x, y = _xyz(c.Value(p[0])), _xyz(c.Value(q[0]))
        return math.sqrt(sum((x[i] - y[i]) ** 2 for i in range(3)))

    # Kreuzung neben einem Ende oder einer Wendestelle, die ohnehin als auf
    # der Mantellinie gilt: Kreuzung entfaellt (sonst ein Splitter).
    geaendert = True
    while geaendert:
        geaendert = False
        for i, p in enumerate(zus):
            if p[1] != 2:
                continue
            for j in (i - 1, i + 1):
                if not 0 <= j < len(zus):
                    continue
                q = zus[j]
                if q[1] == 2 and weit(p, q) > MERGE_FRACTION * deflection:
                    continue
                # Der verbleibende Punkt muss fuer JEDE Flaeche, deren
                # Kreuzung hier entfaellt, in Fangweite ihrer Linie liegen.
                # GEMESSEN (Testmodell E, 10.10.2026): Zwei Kreuzungen
                # verschiedener Flaechen auf einer 0,065 mm kurzen Kante
                # lagen naeher als 0,05 x Deflection, aber 0,017 rad
                # auseinander -- zusammengelegt kreuzte die Kante eine
                # Mantellinie ohne Knoten.
                if all(abs(o["c2"].Value(q[0]).X() - k2["rulings"][kk])
                       <= k2["snaps"][kk] for k2, o, kk in p[2]):
                    if q[1] == 2:
                        q[2] += p[2]
                    del zus[i]
                    geaendert = True
                    break
            if geaendert:
                break
    ts = [p[0] for p in zus]
    tol_d, tol_a = TRIM_DEFLECTION * deflection, TRIM_ANGLE * angle
    # Ab 1.66.6: im SubD-Modus reicht auf der Kante die Teilung der
    # Mantellinien -- ein Bogen ueber eine Spalte (Winkel delta, Pfeil
    # R (1 - cos delta/2)) bekommt keinen Punkt mehr dazwischen. GEMESSEN
    # (Kundenmodell, Hohlkehle f0314, 24.10.2026): Mantellinien alle 30
    # Grad, die Endboegen mit 23 Grad Winkeltoleranz alle 15 Grad -- sechs
    # Dreiecke an den Enden der Kehle. Welche Kanten: `_quer_kanten`.
    locker_ = None
    if quer_ok and vorkommen:
        d_min = min(k["delta"] for k, _o in vorkommen)
        tol_a2 = max(tol_a, d_min * (1.0 + SEGMENT_SLACK))
        quer = [(o["c2"], max(1e-12, k.get("rmax", 0.0))) for k, o in vorkommen]

        def locker(t0, t1):
            """Abschnitt laeuft quer zu den Mantellinien (in jeder
            angrenzenden Flaeche Weg in u mindestens TRIM_SUBD_QUER x Weg in
            v): dann Winkeltoleranz der Spalte."""
            for c2, r in quer:
                p0, p1 = c2.Value(t0), c2.Value(t1)
                du = abs(p1.X() - p0.X()) * r
                dv = abs(p1.Y() - p0.Y())
                if du < TRIM_SUBD_QUER * dv:
                    return None
            return tol_d, tol_a2
        locker_ = locker
    ts = _refine(rec, ts, tol_d, tol_a, locker_)
    for x, y in zip(ts, ts[1:]):
        if not y > x:
            raise TrimError("Teilung nicht steigend")
    return ts


def prepare(cands, groups, bedarf, deflection, angle) -> None:
    """Mantellinien aller getrimmten Flaechen und Teilung ihrer Trimmkanten
    (`rec["params"]`). Nach `grid._divide_circles` aufrufen. Flaechen, bei
    denen etwas nicht passt, bekommen `bad`."""
    gut = [k for k in cands if not k.get("bad")]
    kanten: Dict[int, tuple] = {}
    for k in gut:
        for o in _occs(k, "trim"):
            kanten.setdefault(id(o["rec"]), (o["rec"], []))[1].append((k, o))
    for k in gut:
        try:
            _fixed_rulings(k, groups, bedarf)
        except Exception as exc:
            k["bad"] = "Mantellinien: %s" % exc
    for k in gut:
        if k.get("fixed") and not k.get("bad"):
            try:
                for o in _occs(k, "trim"):
                    _analyse(o, k)
            except Exception as exc:
                k["bad"] = "Trimmkante: %s" % exc
    for k in gut:
        if not k.get("fixed") and not k.get("bad"):
            try:
                _free_rulings(k, kanten, deflection, angle)
                for o in _occs(k, "trim"):
                    _analyse(o, k)
            except Exception as exc:
                k["bad"] = "Mantellinien: %s" % exc
    from . import grid as _g
    quer_ok = _quer_kanten(kanten) if TRIM_SUBD_SPALTE and _g.SUBD_DEFL else set()
    for rec, vorkommen in kanten.values():
        brauchbar = [(k, o) for k, o in vorkommen
                     if not k.get("bad") and "cross" in o]
        if not brauchbar:
            continue
        if rec.get("vorgabe") is not None:
            # Ab 1.51 (symmetrisch vernetzen): Teilung vorgegeben. Geht nur,
            # wenn jede Kreuzung in Fangweite ihrer Mantellinie einen Punkt
            # hat und jede Wendestelle einen Punkt.
            rec["params"] = list(rec["vorgabe"])
            if not _vorgabe_passt(rec, brauchbar, deflection):
                for k, _o in vorkommen:
                    k["bad"] = "Vorgabe passt nicht"
            continue
        try:
            rec["params"] = _trim_params(rec, brauchbar, deflection, angle,
                                         id(rec) in quer_ok)
        except Exception as exc:
            rec["params"] = None
            for k, _o in vorkommen:
                k["bad"] = "Teilung: %s" % exc


def _vorgabe_passt(rec, vorkommen, deflection) -> bool:
    """Passt die vorgegebene Teilung einer Trimmkante zu den Mantellinien
    der getrimmten Flaechen (ab 1.51)?"""
    ts = rec["vorgabe"]
    c = rec["curve"]
    ps = [_xyz(c.Value(t)) for t in ts]
    for k, o in vorkommen:
        us = [o["c2"].Value(t).X() for t in ts]
        for _t, kk in o["cross"]:
            uk, sn = k["rulings"][kk], k["snaps"][kk]
            if not any(abs(u - uk) <= sn for u in us):
                return False
        for t in o["ext"]:
            p = _xyz(c.Value(t))
            if not any(math.sqrt(sum((p[i] - q[i]) ** 2 for i in range(3)))
                       <= MERGE_FRACTION * deflection for q in ps):
                return False
    return True


def _cross_cuts(k, loops, uv, xy, points, uvs, lage):
    """Querteilung an Wendestellen in u (Spitze einer Bohrung zwischen zwei
    Mantellinien): Von der Spitze waagerecht (gleiches v) zur naechsten
    Mantellinie in Richtung Gebiet. Ohne sie umgreift die Zelle die Spitze
    C-foermig und muesste mit einer langen schraegen Diagonale geteilt
    werden; so werden es zwei Zellen, und die Nachbarzelle bekommt eine
    Ecke auf ihrer Seite. Liegt dort schon ein Randknoten nahe genug,
    wird er genommen. Rueckgabe: neue Knoten, Diagonalen."""
    rul, snaps = k["rulings"], k["snaps"]
    segs = []
    for l in loops:
        m = len(l)
        segs += [(l[i], l[(i + 1) % m]) for i in range(m)]
    auf: Dict[int, List[Tuple[float, int]]] = {}
    for n, p in lage.items():
        if p[0] == "r":
            auf.setdefault(p[1], []).append((uv[n][1], n))
    alle = [xy[n] for l in loops for n in l]
    xs = [p[0] for p in alle]
    ys = [p[1] for p in alle]
    eps = 1e-12 * ((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2)
    inner: List[int] = []
    cuts: List[Tuple[int, int]] = []
    rausch = 1e-4 * max(snaps) if snaps else 0.0
    for l in loops:
        m = len(l)
        for i in range(m):
            t = l[i]
            pos = lage[t]
            if pos[0] != "s":
                continue
            ut = uv[t][0]
            # Wendestelle auch als gerades Stueck laengs v (Langloch mit
            # geraden Seiten, GEMESSEN am Testmodell D 10.10.2026): Nachbarn mit
            # gleichem u ueberspringen, beide Enden des Stuecks bekommen
            # eine Querteilung.
            vor = [abs(uv[l[i - 1]][0] - ut) > rausch,
                   abs(uv[l[(i + 1) % m]][0] - ut) > rausch]
            if not any(vor):
                continue                        # mitten im geraden Stueck
            j, schritte = i - 1, 0
            while abs(uv[l[j % m]][0] - ut) <= rausch and schritte < m:
                j -= 1
                schritte += 1
            n_, schritte = i + 1, 0
            while abs(uv[l[n_ % m]][0] - ut) <= rausch and schritte < m:
                n_ += 1
                schritte += 1
            a, b = l[j % m], l[n_ % m]
            ua, ub = uv[a][0], uv[b][0]
            if (ua - ut) * (ub - ut) <= 0.0 or \
                    min(abs(ua - ut), abs(ub - ut)) <= rausch:
                continue                        # keine Wendestelle
            if _cross(xy[a], xy[t], xy[b]) >= 0.0:
                continue                        # Spitze des Gebiets, kein C
            s = pos[1]
            ziel = s if ut > ua else s - 1      # Maximum: nach rechts
            if not 0 <= ziel < len(rul):
                continue
            vt = uv[t][1]
            # vorhandener Knoten auf der Linie in der Naehe?
            u_z = rul[ziel]
            weite = 0.5 * abs(u_z - ut) * max(1e-9, k["rmax"])
            nah = [(abs(v - vt), n) for v, n in auf.get(ziel, ())
                   if abs(v - vt) <= weite]
            if nah:
                h = min(nah)[1]
                neu = False
            else:
                h = len(uvs)
                neu = True
            q = xy[h] if not neu else k["dev"](u_z, vt)
            p = xy[t]
            if any(_segments_cross(p, q, xy[x], xy[y], eps)
                   for x, y in segs if t not in (x, y) and h not in (x, y)):
                continue
            mid = (0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1]))
            if not _inside(mid, loops[0], xy) or \
                    any(_inside(mid, l2, xy) for l2 in loops[1:]):
                continue
            if neu:
                points.append(k["surface"].Value(u_z, vt))
                uvs.append((u_z, vt))
                xy[h] = q
                inner.append(h)
                auf.setdefault(ziel, []).append((vt, h))
            cuts.append((t, h))
    return inner, cuts


#: Querlinien zwischen den inneren Knoten zweier Geraden (ab 1.48.1)
QUERLINIEN = True


def _im_umriss(p, poly) -> bool:
    """Punkt (u, v) im Polygon (Strahl nach rechts)."""
    x, y = p
    innen = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xs = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if xs > x:
                innen = not innen
    return innen


def _querlinien(k, geraden, uv, xy, points, uvs, umriss=None):
    """Knoten auf den inneren Mantellinien und Schnitte entlang jeder
    gemeinsamen Hoehe der beiden Geraden. Rueckgabe (neue Knoten, Schnitte).
    Mit `umriss` (Knoten des aeusseren Rands) nur Querlinien, die ganz in
    der Flaeche liegen."""
    ga, gb = geraden
    ua = sum(uv[n][0] for n in ga) / len(ga)
    ub = sum(uv[n][0] for n in gb) / len(gb)
    if ua > ub:
        ga, gb, ua, ub = gb, ga, ub, ua
    if len(ga) != len(gb) or not ga:
        return [], []
    # Paare der Reihe nach (beide Geraden haben gleich viele Knoten, step2.
    # ebene_raster koppelt die Zahlen je Stueck). Ab 1.48.1 auch bei
    # ungleichem v: endet die Rundung an Eckuebergaengen, sind die Geraden
    # verschieden lang, die Endstuecke werden verschieden geteilt -- dann
    # laeuft die Querlinie leicht schraeg (v linear ueber die Breite).
    # GEMESSEN (Bogenplatte, 11.10.2026): ohne das ein Faecher ueber die
    # ganze Rundung, Kontrollpunkt 1,08 mm verschoben.
    sa = sorted((uv[n][1], n) for n in ga)
    sb = sorted((uv[n][1], n) for n in gb)
    paare = [(va, na, vb, nb) for (va, na), (vb, nb) in zip(sa, sb)]
    rul = [r for r, sn in zip(k["rulings"], k["snaps"]) if ua + sn < r < ub - sn]
    poly = [uv[n] for n in umriss] if umriss else None
    inner, cuts = [], []
    for va, na, vb, nb in paare:
        if poly is not None and not all(
                _im_umriss((r, va + ((r - ua) / (ub - ua) if ub > ua else 0.0) * (vb - va)), poly)
                for r in rul):
            continue
        kette = [na]
        for r in rul:
            f = (r - ua) / (ub - ua) if ub > ua else 0.0
            v = va + f * (vb - va)
            h = len(uvs)
            points.append(k["surface"].Value(r, v))
            uvs.append((r, v))
            xy[h] = k["dev"](r, v)
            inner.append(h)
            kette.append(h)
        kette.append(nb)
        cuts += list(zip(kette, kette[1:]))
    return inner, cuts


def build(k, deflection, angle) -> dict:
    """Knoten, Dreiecke, Schleifen und Kantenzuordnung einer getrimmten
    Flaeche (Format wie step2.grid._build). TrimError, wenn es nicht
    passt."""
    if k.get("bad"):
        raise TrimError(k["bad"])
    dev = k["dev"]
    points: list = []
    uvs: list = []
    loops: List[List[int]] = []
    edges = []
    hidden = set()
    geraden: List[List[int]] = []       # innere Knoten der Geraden laengs v
    info: Dict[int, list] = {}
    k["_info"] = info                   # Knoten -> Kantenarten (Fehlersuche)
    groesse = math.hypot(*(lambda p, q: (p[0] - q[0], p[1] - q[1]))(
        dev(k["umin"], k["vmin"]), dev(k["umax"], k["vmax"])))
    tol = 0.05 * deflection + 1e-6 * groesse

    def nah(nid, u, v):
        p, q = dev(*uvs[nid]), dev(u, v)
        if math.hypot(p[0] - q[0], p[1] - q[1]) > tol:
            raise TrimError("Rand nicht geschlossen")

    for occs in k["loops"]:
        loop: List[int] = []
        for i, o in enumerate(occs):
            rec = o["rec"]
            params = rec.get("params")
            if not params or len(params) < 2:
                raise TrimError("Kante ohne Teilung")
            ids: List[Optional[int]] = [None] * len(params)
            order = list(range(len(params)))
            if o["rev"]:
                order.reverse()
            for pos_, j in enumerate(order):
                q = o["c2"].Value(params[j])
                u, v = q.X(), q.Y()
                if pos_ == 0 and loop:
                    nah(loop[-1], u, v)
                    ids[j] = loop[-1]
                    continue
                if pos_ == len(order) - 1 and i == len(occs) - 1:
                    nah(loop[0], u, v)
                    ids[j] = loop[0]
                    continue
                ids[j] = len(points)
                points.append(rec["curve"].Value(params[j]))
                uvs.append((u, v))
                loop.append(ids[j])
            if o["seam"] and k["is_cone"]:
                hidden.update(ids[1:-1])
            for n in ids:
                info.setdefault(n, []).append(o["cls"])
            if o["cls"] == "line" and not o["seam"] and len(ids) > 2:
                geraden.append([n for n in ids[1:-1]])
            edges.append((o["edge"], ids, list(params)))
        if len(loop) < 3 and len(occs) == 1 and len(loop) < 2:
            raise TrimError("Rand zu kurz")
        loops.append(loop)

    xy = {n: dev(*uvs[n]) for n in range(len(points))}
    flaechen = [_area2(l, xy) for l in loops]
    aussen = max(range(len(loops)), key=lambda i: abs(flaechen[i]))
    for i, l in enumerate(loops):
        if (i == aussen) != (flaechen[i] > 0.0):
            l.reverse()
    loops.insert(0, loops.pop(aussen))
    uv = {n: uvs[n] for n in range(len(points))}
    lage = positions(loops, uv, k["rulings"], k["snaps"])
    inner, cuts = _cross_cuts(k, loops, uv, xy, points, uvs, lage)
    # Ab 1.48.1: Querlinien. Haben beide Geraden laengs v innere Knoten auf
    # denselben Hoehen (Vorlauf in step2.grid: Linien der Ebenen laufen ueber
    # die Rundung weiter), wird jede Hoehe eine Linie quer ueber alle
    # Mantellinien -- Quads statt Faecher.
    if len(geraden) == 2 and QUERLINIEN:
        q_in, q_cuts = _querlinien(k, geraden, uv, xy, points, uvs, loops[0])
        inner += q_in
        cuts += q_cuts
    for n in inner:
        xy[n] = dev(*uvs[n])
        uv[n] = uvs[n]
    teile = decompose(loops, uv, k["rulings"], k["snaps"], inner, lage)
    tris: list = []
    ngons: list = []
    quads: list = []
    for _s, umriss, loecher in teile:
        t, n_, q = mesh_piece(umriss, loecher, xy, hidden, uv=uv, cuts=cuts)
        tris += t
        ngons += n_
        quads += q
    check_mesh(loops, tris, xy)
    benutzt = {n for t in tris for n in t}
    if any(n not in benutzt for n in inner):
        raise TrimError("Querteilung ohne Dreieck")
    # Ab 1.47: Abstand von der Flaeche wie in step2.clip. GEMESSEN
    # (Testmodell C, 10.10.2026): Zwei schmale getrimmte Kegel, deren
    # Nachbarn erst mit step2.clip Raster bekamen, hatten Zellen ueber
    # mehrere Mantellinien hinweg, 0,22 mm neben der Flaeche.
    from .clip import abweichung, BUILD_CHECK, ClipError
    try:
        abweichung(points, uvs, tris, k["surface"],
                   BUILD_CHECK * float(deflection))
    except ClipError as exc:
        raise TrimError(str(exc))
    return {"points": points, "uv": uvs, "triangles": tris,
            "loops": [tuple(l) for l in ngons],
            "loops_quads": [tuple(l) for l in quads], "edges": edges}
