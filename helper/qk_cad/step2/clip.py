"""step2.clip -- uebrige gewoelbte Flaechen als beschnittenes Raster
(qk_cad 1.47, Pole ab 1.47.5).

Fortsetzung von step2.grid, step2.trim und step2.patch. Dort bekommen
runde Flaechen mit rechteckigem Rand, getrimmte Zylinder und Kegel und
vierseitige Freiformflaechen ein Raster. Hier kommen die uebrigen
gewoelbten Flaechen dazu: Freiformflaechen mit Loch, mit drei, fuenf oder
mehr Seiten, Teile einer groesseren Flaeche mit beliebigem Rand.

So vernetzen auch andere CAD-Vernetzer (auf
jeder Flaeche das Raster ihrer Parameterlinien, am Rand abgeschnitten).
Anders als dort: Pfeil und Winkel werden geprueft, die Raster der Nachbarn
treffen sich auf den Kanten, Ebenen bleiben bei step2.polys.

* **Linien** (`lines`): Linien gleichen u und gleichen v ueber das Gebiet
  der Flaeche. Wie dicht, folgt aus Kruemmung und Toleranz je Richtung
  (Stichproben im Gebiet, wie `step2.patch.density`), verteilt nach
  Bedarf. Dann werden alle Rasterzellen im Gebiet geprueft (Pfeil an
  Seiten und Diagonale, Knick der Normalen) und die Zahl erhoeht, bis es
  passt. Knoten fester Kanten (Kreise, Raster aus 1.44) ziehen nahe Linien
  auf sich.
* **Kanten:** Kreuzungen der Linien mit Trimmkanten getrimmter Zylinder
  gehen in deren Teilung ein (step2.trim); Seiten vierseitiger Flaechen
  bekommen die Kreuzungen als Pflichtstellen (step2.patch). Die uebrigen
  Kanten (`params`): Enden und Kreuzungen der Linien beider Nachbarn, dann
  verfeinert auf die Toleranz.
* **Zellen** (`zerlege`): Rand und Linienstuecke bilden einen ebenen
  Graphen in (u, v); seine Flaechen sind die Zellen. Kreuzt eine Linie den
  Rand ohne Knoten (feste Kante), endet sie am naechsten Randknoten.
  Zellen, die viel kleiner als ihre Rasterzelle sind, gehen in der
  Nachbarzelle auf.
* **Polygone:** innen Quads, am Rand beschnittene Zellen als N-Gon, wenn
  faechersicher (wie step2.trim), sonst geteilt; im Modus "quads"
  hoechstens vier Ecken. Eine Randzelle, die zu weit von der Flaeche
  abweicht, bekommt einen Mittelpunkt (Stern aus Quads).
* **Pruefung** vor dem Ablegen: Zerlegung deckt das Gebiet genau, Abstand
  der Flaeche von jedem Dreieck und jeder inneren Kante hoechstens
  BUILD_CHECK mal die Deflection; sonst bleibt die Flaeche bei BRepMesh.
* **Pole** (ab 1.47.5, POLE): Die entartete Kante (Kugelkappe, Kegelspitze,
  B-Spline mit Pol) ist ein Stueck Rand in (u, v) mit einem Knoten an jeder
  Linie, die sie kreuzt -- im Raum alle auf dem Pol. Je zwei Faecher am Pol
  werden ein Quad, strahlenfoermig um den Pol (`pol_quads`); dafuer wird
  die Zahl der Faecher gerade gemacht (`_pol_gerade`) und, wo die Faecher
  sonst zu lang waeren, eine Linie quer dazu gelegt (`_pol_ring`).

Der geometrische Teil (`zerlege`) ist reines Python und ohne CAD-Kernel
testbar.
"""

from __future__ import annotations

import bisect
import math
from typing import Dict, List, Optional, Sequence, Tuple

#: Randknoten naeher als dieser Anteil der Teilung an einer Linie gelten
#: als auf ihr (nur, wo der Rand die Linie kreuzt oder dort umkehrt).
LINE_SNAP = 0.15
#: Zellen kleiner als dieser Anteil ihrer Rasterzelle gehen in der
#: Nachbarzelle auf.
MIN_CELL = 0.2
#: Linien benachbarter beschnittener Flaechen an gemeinsamen Kanten
#: abstimmen (`_koppeln`): die Kante liegt in beiden auf einer
#: Parameterlinie (in der einen Richtung mehr als KOPPEL_GERADE mal so weit
#: wie in der anderen) und reicht ueber mindestens KOPPEL_ANTEIL der Flaeche.
KOPPELN = True
KOPPEL_GERADE = 20.0
KOPPEL_ANTEIL = 0.5
#: Ringe aus Quads um Loecher in einer Zelle (`_ring`, ab 1.47.3): die
#: innere Lage ist eine Teilung des Lochs breit, hoechstens RING_BREITE des
#: freien Abstands zum Umriss; unter RING_MIN Teilungen keine eigene Lage.
RINGE = True
RING_BREITE = 0.4
RING_MIN = 0.3
#: Mindestzahl Knoten eines Lochbogens in einer Zelle fuer einen halben Ring.
RING_BOGEN = 4
#: Ab 1.54: auch Kerben des Aussenrands (Ende eines Schlitzes, der von aussen
#: in die Flaeche laeuft) bekommen den halben Ring -- ein Lauf von
#: Randknoten in einer Zelle, der sich um mindestens KERBE_DREHUNG Grad nach
#: innen dreht (wie ein Lochbogen).
KERBEN = True
KERBE_DREHUNG = 60.0
#: Eine Drehung nach links ueber so viele Grad ist eine Ecke (Eingang der
#: Kerbe); dort endet der Bogen.
KERBE_ECKE = 30.0
#: Hoechstens so viele Paare (Umriss mal Loch) fuer den kuerzesten
#: Reissverschluss (`_reissverschluss_kurz`).
RING_DP_MAX = 40000
#: Aufschlag fuer zwei gleiche Schritte nacheinander (ergeben Dreiecke).
RING_GLEICH = 0.5
#: Hat der Umriss weniger als RING_DICHTE mal so viele Knoten wie das Loch,
#: bleibt es beim Ohrenschneiden: Der Ring endet dann doch in Faechern von
#: den Ecken (GEMESSEN, Torusstueck 4 x 4 mm mit Bohrung, 10.10.2026: 4
#: Ecken gegen 64 Lochpunkte, 60 Dreiecke mit und ohne Ring). Bei einem
#: Bogen gibt es dann keine Lage, nur den Reissverschluss.
RING_DICHTE = 0.5
#: Ab 1.47.5: Flaechen mit Pol (entartete Kante: Kugelkappe, Kegelspitze,
#: B-Spline mit Pol) als beschnittenes Raster. Die Polkante muss in (u, v)
#: auf einer Parameterlinie liegen; sie bekommt einen Knoten an jeder Linie,
#: die sie kreuzt (alle auf dem Pol, wie die Rechteck-Raster in step2.grid).
#: GEMESSEN (10.10.2026): Testmodell B 19, Testmodell E 97 Flaechen mit
#: Pol blieben deshalb bei BRepMesh; jede entartete Kante lag auf einer
#: Parameterlinie.
POLE = True
#: Ab 1.47.5: Je zwei Dreiecke am Pol werden ein Quad (x1, y1, y2, Pol),
#: strahlenfoermig um den Pol (`pol_quads`); auch fuer die Rechteck-Raster
#: aus step2.grid (Kugel, Kegelspitze). Die Linien, die den Pol erreichen,
#: werden dafuer auf eine gerade Zahl Faecher gebracht (`_pol_gerade`).
POL_QUADS = True
#: Runden fuer das Zusammenlegen kleiner Zellen.
MERGE_ROUNDS = 4
#: Eine zusammengelegte Zelle reicht in jeder Richtung hoechstens ueber so
#: viele Rasterfelder (Summe der Anteile). GEMESSEN (Kundenteil Kundenmodell,
#: Kegelstreifen mit 112 x 0 Linien, 10.10.2026): Eine Reihe flacher Zellen
#: unter einer Aussparung wurde quer zu den Linien zu einer Zelle ueber fuenf
#: Felder zusammengelegt; ihre Dreiecke lagen 0,18 mm neben dem Kegel.
MERGE_SPAN = 1.25


#: Zaehler fuer die Fehlersuche: Kreuzungen ohne Randknoten im letzten Lauf
LUECKEN = [0]


class ClipError(ValueError):
    """Die Flaeche passt nicht ins Schema; sie bleibt bei BRepMesh."""


# ------------------------------------------------------------ reine Rechnung
def _area2(poly, xy) -> float:
    s = 0.0
    n = len(poly)
    for i in range(n):
        a, b = xy[poly[i]], xy[poly[(i + 1) % n]]
        s += a[0] * b[1] - b[0] * a[1]
    return s


def inside(pt, loops, xy) -> bool:
    """Punkt im Gebiet (gerade/ungerade ueber alle Schleifen)."""
    x, y = pt
    drin = False
    for poly in loops:
        n = len(poly)
        for i in range(n):
            a, b = xy[poly[i]], xy[poly[(i + 1) % n]]
            if (a[1] > y) != (b[1] > y):
                xs = a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
                if xs > x:
                    drin = not drin
    return drin


def _linien(achse: int, werte: Sequence[float], loops, uv, auf,
            rand: set) -> List[List[tuple]]:
    """Stuecke der Linien (achse 0: u = const, 1: v = const) im Gebiet.

    Je Linie eine Liste (w0, w1, a, b): von w0 bis w1 in der anderen
    Koordinate, a und b die Randknoten an den Enden oder None, wenn der Rand
    dort ohne Knoten gekreuzt wird (Kante mit fester Teilung)."""
    quer = 1 - achse
    segs = [(l[i], l[(i + 1) % len(l)]) for l in loops for i in range(len(l))]
    alle_w = [uv[n][quer] for l in loops for n in l]
    eps = 1e-12 * (max(alle_w) - min(alle_w) + 1.0)
    out: List[List[tuple]] = []
    for i, c in enumerate(werte):
        ev: Dict[object, tuple] = {}
        for a, b in segs:
            la, lb = auf.get(a) == i, auf.get(b) == i
            if la:
                ev[a] = (uv[a][quer], a)
            if lb:
                ev[b] = (uv[b][quer], b)
            if la or lb:
                continue
            ca, cb = uv[a][achse], uv[b][achse]
            if (ca < c) != (cb < c):
                t = (c - ca) / (cb - ca)
                w = uv[a][quer] + t * (uv[b][quer] - uv[a][quer])
                ev[("luecke", a, b)] = (w, None)
                LUECKEN[0] += 1
        reihe = sorted(ev.values(), key=lambda e: e[0])
        stuecke = []
        for (w0, a), (w1, b) in zip(reihe, reihe[1:]):
            if w1 - w0 <= eps:
                continue
            if a is not None and b is not None and (a, b) in rand:
                continue                        # Rand laeuft auf der Linie
            m = 0.5 * (w0 + w1)
            pt = (c, m) if achse == 0 else (m, c)
            if inside(pt, loops, uv):
                stuecke.append((w0, w1, a, b))
        out.append(stuecke)
    return out


def _fange(achse: int, werte: Sequence[float], loops, uv, auf,
           fang: Sequence[float]) -> Dict[int, int]:
    """Kreuzt der Rand eine Linie ohne Knoten (Kante mit fester Teilung),
    endet die Linie am naeheren Ende des gekreuzten Randstuecks -- wenn es
    in Fangweite liegt und noch auf keiner Linie dieser Richtung. Wie
    ueblich: die Linie trifft den naechsten Randpunkt. Ohne Fang endete sie am
    letzten Rasterknoten davor, und die Randzelle wuerde doppelt so breit
    (GEMESSEN, Testmodell C 10.10.2026: 39 von 67 Flaechen zu weit von der
    Flaeche, alle an Randzellen)."""
    auf = dict(auf)
    segs = [(l[i], l[(i + 1) % len(l)]) for l in loops for i in range(len(l))]
    for i, c in enumerate(werte):
        for a, b in segs:
            if auf.get(a) == i or auf.get(b) == i:
                continue
            ca, cb = uv[a][achse], uv[b][achse]
            if (ca < c) != (cb < c):
                for d, n in sorted(((abs(ca - c), a), (abs(cb - c), b))):
                    if d <= fang[i] and n not in auf:
                        auf[n] = i
                        break
    return auf


def _faces(nachbarn: Dict[int, List[int]], xy, start_ok) -> List[List[int]]:
    """Flaechen eines ebenen Graphen: links von jeder Halbkante, die
    `start_ok` zulaesst (Gebiet links)."""
    order: Dict[int, List[int]] = {}
    for n, nb in nachbarn.items():
        p = xy[n]
        order[n] = sorted(nb, key=lambda m: math.atan2(xy[m][1] - p[1],
                                                       xy[m][0] - p[0]))
    besucht = set()
    out = []
    for a, nb in nachbarn.items():
        for b in nb:
            if (a, b) in besucht or not start_ok(a, b):
                continue
            zyklus = []
            x, y = a, b
            schritte = 0
            while (x, y) not in besucht:
                besucht.add((x, y))
                zyklus.append(x)
                o = order[y]
                k = o.index(x)
                x, y = y, o[k - 1]
                schritte += 1
                if schritte > 10 * len(nachbarn) + 10:
                    raise ClipError("Zellen laufen nicht zusammen")
            if (x, y) != (a, b):
                raise ClipError("Zelle schliesst nicht")
            out.append(zyklus)
    return out


class _Fangfehler(Exception):
    def __init__(self, knoten):
        Exception.__init__(self, "Fang ueber den Rand")
        self.knoten = set(knoten)


def _ueber_rand(kanten, gefangen, rand, uv) -> set:
    """Gefangene Knoten, deren Linienstueck (Kante zu einem anderen Knoten,
    nicht auf dem Rand) ein Randstueck echt kreuzt."""
    def kreuz(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    rs = {(min(a, b), max(a, b)) for a, b in rand}
    pruefen = [(p, q) for p, q in kanten if (p, q) not in rs
               and (p in gefangen or q in gefangen)]
    schlecht = set()
    for p, q in pruefen:
        A, B = uv[p], uv[q]
        x0, x1 = min(A[0], B[0]), max(A[0], B[0])
        y0, y1 = min(A[1], B[1]), max(A[1], B[1])
        for a, b in rs:
            if a in (p, q) or b in (p, q):
                continue
            C_, D = uv[a], uv[b]
            if max(C_[0], D[0]) < x0 or min(C_[0], D[0]) > x1 or \
                    max(C_[1], D[1]) < y0 or min(C_[1], D[1]) > y1:
                continue
            d1, d2 = kreuz(C_, D, A), kreuz(C_, D, B)
            d3, d4 = kreuz(A, B, C_), kreuz(A, B, D)
            if d1 * d2 < 0 and d3 * d4 < 0:
                schlecht.update(n for n in (p, q) if n in gefangen)
                break
    return schlecht


def _felder(g: Sequence[float], lo: float, hi: float) -> float:
    """Ueber wie viele Rasterfelder (Grenzen g, aufsteigend) reicht
    [lo, hi]? Summe der ueberdeckten Anteile."""
    s = 0.0
    for x0, x1 in zip(g, g[1:]):
        if x1 <= x0:
            continue
        ueber = min(hi, x1) - max(lo, x0)
        if ueber > 0.0:
            s += ueber / (x1 - x0)
    return s


def _vereint(z, w, a, b) -> Optional[List[int]]:
    """Umriss der Zellen z (mit Kante a -> b) und w (mit b -> a) ohne die
    gemeinsame Kante; None, wenn das kein einfacher Umlauf ist."""
    try:
        i = z.index(b)
        j = w.index(a)
    except ValueError:
        return None
    zz = list(z[i:]) + list(z[:i])          # b ... a
    ww = list(w[j:]) + list(w[:j])          # a ... b
    if zz[-1] != a or ww[-1] != b:
        return None
    out = zz + ww[1:-1]
    if len(set(out)) != len(out):
        return None
    return out


def _faecher_ok(poly, xy) -> bool:
    from .trim import fan_apex
    return fan_apex(poly, xy) is not None


def zerlege(loops: Sequence[Sequence[int]], uv: Dict[int, Tuple[float, float]],
            us: Sequence[float], vs: Sequence[float], auf_u: Dict[int, int],
            auf_v: Dict[int, int], scale=(1.0, 1.0),
            grenzen: Optional[Tuple[float, float, float, float]] = None,
            min_cell: float = MIN_CELL, fangen: bool = True,
            darf=None):
    """Zerlegt das Gebiet (Schleifen aus Randknoten, aussen gegen den
    Uhrzeigersinn, Loecher im Uhrzeigersinn) mit den Linien u = us[i] und
    v = vs[j] in Zellen.

    `auf_u[n] = i`: Randknoten n liegt auf der Linie u = us[i] (Kreuzung
    oder Wendestelle), ebenso `auf_v`. Rueckgabe: (Zellen, neue Knoten).
    Eine Zelle ist (Umriss, [Loecher]), Knotennummern; neue Knoten sind die
    Kreuzungen der Linien im Inneren, {Nummer: (u, v)}, fortlaufend nach
    dem groessten Randknoten. `scale` macht (u, v) annaehernd laengentreu
    (fuer Winkel und Flaechen). `darf(u0, u1, v0, v1)`: Darf eine kleine
    Zelle mit ihrem Nachbarn zu einer Zelle mit diesem Umfang (u, v)
    zusammengelegt werden, obwohl sie ueber mehr als MERGE_SPAN
    Rasterfelder reicht?"""
    su, sv = scale
    uv = dict(uv)
    rand = set()
    for l in loops:
        m = len(l)
        for i in range(m):
            rand.add((l[i], l[(i + 1) % m]))
    rand_beide = rand | {(b, a) for a, b in rand}
    if grenzen is None:
        alle = [uv[n] for l in loops for n in l]
        grenzen = (min(p[0] for p in alle), max(p[0] for p in alle),
                   min(p[1] for p in alle), max(p[1] for p in alle))
    gu = [grenzen[0]] + list(us) + [grenzen[1]]
    gv = [grenzen[2]] + list(vs) + [grenzen[3]]
    uv_basis = uv
    gefangen: set = set()
    auf_u0, auf_v0 = auf_u, auf_v
    if fangen:
        fu = [0.45 * min(gu[i + 1] - gu[i], gu[i + 2] - gu[i + 1])
              for i in range(len(us))]
        fv = [0.45 * min(gv[i + 1] - gv[i], gv[i + 2] - gv[i + 1])
              for i in range(len(vs))]
        fang_u = _fange(0, us, loops, uv, auf_u, fu)
        fang_v = _fange(1, vs, loops, uv, auf_v, fv)
        gefangen = (set(fang_u) - set(auf_u)) | (set(fang_v) - set(auf_v))
        auf_u, auf_v = fang_u, fang_v
    def rest(auf_u, auf_v, gefangen):
        uv = dict(uv_basis)
        lin_u = _linien(0, us, loops, uv, auf_u, rand_beide)
        lin_v = _linien(1, vs, loops, uv, auf_v, rand_beide)
        naechste = max(uv) + 1 if uv else 0
        neu: Dict[int, Tuple[float, float]] = {}
        knoten_bei: Dict[Tuple[int, int], int] = {}

        def deckt(stuecke, w, ende_auf, j):
            for w0, w1, a, b in stuecke:
                if w0 < w < w1:
                    # Ende auf beiden Linien: dort ist die Kreuzung schon ein
                    # Randknoten
                    if (a is not None and ende_auf.get(a) == j) or \
                            (b is not None and ende_auf.get(b) == j):
                        return False
                    return True
            return False
        for i, stuecke in enumerate(lin_u):
            for w0, w1, a, b in stuecke:
                lo = bisect.bisect_right(vs, w0)
                hi = bisect.bisect_left(vs, w1)
                for j in range(lo, hi):
                    v = vs[j]
                    if not (w0 < v < w1):
                        continue
                    if (a is not None and auf_v.get(a) == j) or \
                            (b is not None and auf_v.get(b) == j):
                        continue
                    if deckt(lin_v[j], us[i], auf_u, i):
                        knoten_bei[(i, j)] = naechste
                        neu[naechste] = (us[i], v)
                        naechste += 1
        uv.update(neu)
        kanten = set()

        def kette(punkte):
            # punkte: Knoten oder None (Luecke) laengs einer Linie
            start = 0
            while start < len(punkte) and punkte[start] is None:
                start += 1
            ende = len(punkte) - 1
            while ende >= 0 and punkte[ende] is None:
                ende -= 1
            # Luecke am Anfang: das Stueck bis zum ersten Rasterknoten entfaellt
            sub = [p for p in punkte[start:ende + 1] if p is not None]
            for x, y in zip(sub, sub[1:]):
                if x != y:
                    kanten.add((min(x, y), max(x, y)))
        for i, stuecke in enumerate(lin_u):
            for w0, w1, a, b in stuecke:
                innen = sorted((uv[n][1], n) for (ii, j), n in knoten_bei.items()
                               if ii == i and w0 < uv[n][1] < w1)
                if a is None and b is None and len(innen) < 2:
                    continue
                kette([a] + [n for _w, n in innen] + [b])
        for j, stuecke in enumerate(lin_v):
            for w0, w1, a, b in stuecke:
                innen = sorted((uv[n][0], n) for (i, jj), n in knoten_bei.items()
                               if jj == j and w0 < uv[n][0] < w1)
                if a is None and b is None and len(innen) < 2:
                    continue
                kette([a] + [n for _w, n in innen] + [b])
        for a, b in rand:
            kanten.add((min(a, b), max(a, b)))

        xy = {n: (p[0] * su, p[1] * sv) for n, p in uv.items()}

        def soll(zelle):
            cx = sum(uv[n][0] for n in zelle) / len(zelle)
            cy = sum(uv[n][1] for n in zelle) / len(zelle)
            i = min(max(bisect.bisect_right(gu, cx), 1), len(gu) - 1)
            j = min(max(bisect.bisect_right(gv, cy), 1), len(gv) - 1)
            return (gu[i] - gu[i - 1]) * su * (gv[j] - gv[j - 1]) * sv

        def aufraeumen():
            # Rasterknoten aufraeumen: haengend (Linie endet an einer Luecke und
            # die Querlinie fehlt) oder gerade durchlaufend (zwei Kanten auf
            # derselben Linie). Randknoten bleiben immer.
            grad: Dict[int, set] = {}
            for a, b in kanten:
                grad.setdefault(a, set()).add(b)
                grad.setdefault(b, set()).add(a)
            offen = [n for n in grad if n in neu]
            while offen:
                n = offen.pop()
                nb = grad.get(n)
                if nb is None:
                    continue
                if len(nb) == 1:
                    (m,) = nb
                    kanten.discard((min(n, m), max(n, m)))
                    grad[m].discard(n)
                    del grad[n]
                    if m in neu:
                        offen.append(m)
                elif len(nb) == 2:
                    x, y = nb
                    p, q, o = uv[x], uv[y], uv[n]
                    if (abs(p[0] - o[0]) <= 1e-12 and abs(q[0] - o[0]) <= 1e-12) or \
                            (abs(p[1] - o[1]) <= 1e-12 and abs(q[1] - o[1]) <= 1e-12):
                        kanten.discard((min(n, x), max(n, x)))
                        kanten.discard((min(n, y), max(n, y)))
                        kanten.add((min(x, y), max(x, y)))
                        grad[x].discard(n)
                        grad[y].discard(n)
                        grad[x].add(y)
                        grad[y].add(x)
                        del grad[n]
                elif not nb:
                    del grad[n]
        aufraeumen()
        # Gefangene Linienenden: Laeuft das schraege Stueck zum gefangenen
        # Randknoten ueber den Rand, gilt der Fang nicht. GEMESSEN (Kundenmodell,
        # Torusband mit 29 Loechern, 10.10.2026): Eine v-Linie fing einen
        # Knoten 0,16 Zellbreiten tiefer, das Stueck schnitt eine Aussparung,
        # die Zelle kreuzte sich selbst und das Ohrenschneiden scheiterte.
        if gefangen:
            schlecht = _ueber_rand(kanten, gefangen, rand, uv)
            if schlecht:
                raise _Fangfehler(schlecht)
        def verfolgen():
            # Zellen; Linienstuecke, die auf beiden Seiten dieselbe Zelle haben
            # (Bruecke zwischen zwei Loechern oder vom Rand zu einem Loch),
            # entfallen -- sonst haette die Zelle einen Schlitz.
            for _versuch in range(8):
                nachbarn: Dict[int, List[int]] = {}
                for a, b in kanten:
                    nachbarn.setdefault(a, []).append(b)
                    nachbarn.setdefault(b, []).append(a)
                zyklen = _faces(nachbarn, xy,
                                lambda a, b: (a, b) in rand or (b, a) not in rand)
                bruecken = set()
                for z in zyklen:
                    m = len(z)
                    gesehen = set()
                    for k in range(m):
                        e = (min(z[k], z[(k + 1) % m]), max(z[k], z[(k + 1) % m]))
                        if e in gesehen and e not in rand_kanten:
                            bruecken.add(e)
                        gesehen.add(e)
                if not bruecken:
                    return zyklen
                kanten.difference_update(bruecken)
                aufraeumen()
            return zyklen
        rand_kanten = {(min(a, b), max(a, b)) for a, b in rand}
        for runde in range(MERGE_ROUNDS + 1):
            zyklen = verfolgen()
            zellen, loecher = [], []
            for z in zyklen:
                (zellen if _area2(z, xy) > 0.0 else loecher).append(z)
            if runde == MERGE_ROUNDS or min_cell <= 0.0:
                break
            weg = set()
            seite: Dict[Tuple[int, int], int] = {}
            for zi, z in enumerate(zellen):
                m = len(z)
                for k in range(m):
                    seite[(z[k], z[(k + 1) % m])] = zi
            beteiligt = set()
            for zi, z in enumerate(zellen):
                if zi in beteiligt or \
                        _area2(z, xy) >= 2.0 * min_cell * soll(z):
                    continue
                m = len(z)
                innen = [(z[k], z[(k + 1) % m]) for k in range(m)
                         if (z[k], z[(k + 1) % m]) not in rand_beide]
                # nur mit Nachbarn, mit denen die Zelle nicht ueber mehr als
                # MERGE_SPAN Rasterfelder reicht (siehe dort), und nur, wenn
                # die neue Zelle ein Faecher bleibt. GEMESSEN (Testmodell C,
                # 10.10.2026): Drei Zellen wurden zu einer mit 27 Ecken, die
                # Ohrenschneiden in 21 Polygone (17 Dreiecke) zerlegte; einzeln
                # waren es 3 Polygone ohne Dreieck.
                erlaubt = []
                for a, b in innen:
                    nb = seite.get((b, a))
                    if nb is None or nb in beteiligt or nb == zi:
                        continue
                    pts = [uv[n] for n in z] + [uv[n] for n in zellen[nb]]
                    u0, u1 = min(p[0] for p in pts), max(p[0] for p in pts)
                    v0, v1 = min(p[1] for p in pts), max(p[1] for p in pts)
                    ok = _felder(gu, u0, u1) <= MERGE_SPAN and \
                        _felder(gv, v0, v1) <= MERGE_SPAN
                    if not ok and darf is not None:
                        ok = darf(u0, u1, v0, v1)
                    if ok:
                        vz = _vereint(z, zellen[nb], a, b)
                        ok = vz is not None and \
                            (len(vz) <= 4 or _faecher_ok(vz, xy))
                    if ok:
                        erlaubt.append((a, b, nb))
                if not erlaubt:
                    continue
                a, b, nb = max(erlaubt, key=lambda e: math.hypot(
                    xy[e[1]][0] - xy[e[0]][0], xy[e[1]][1] - xy[e[0]][1]))
                weg.add((min(a, b), max(a, b)))
                beteiligt.update((zi, nb))
            if not weg:
                break
            kanten -= weg
            aufraeumen()
        benutzt = {n for z in zellen for n in z} | {n for z in loecher for n in z}
        neu = {n: p for n, p in neu.items() if n in benutzt}
        out = [(z, []) for z in zellen]
        for h in loecher:
            if len(set(h)) != len(h):
                raise ClipError("Loch mit Schlitz")
            p = xy[h[0]]
            # das kleinste umgebende Polygon
            best = None
            for k, (z, _l) in enumerate(out):
                if inside(p, [z], xy) and h[0] not in z:
                    a = _area2(z, xy)
                    if best is None or a < best[0]:
                        best = (a, k)
            if best is None:
                raise ClipError("Loch ohne Zelle")
            out[best[1]][1].append(h)
        return out, neu
    for _versuch in range(4):
        try:
            return rest(auf_u, auf_v, gefangen)
        except _Fangfehler as f:
            auf_u = {n: i for n, i in auf_u.items()
                     if n not in f.knoten or n in auf_u0}
            auf_v = {n: i for n, i in auf_v.items()
                     if n not in f.knoten or n in auf_v0}
            gefangen = gefangen - f.knoten
    return rest(auf_u0, auf_v0, set())


def pol_falten(loop, pol_von) -> list:
    """Schleife mit zusammengefassten Polknoten: Laeufe von Knoten desselben
    Pols (`pol_von`: Knoten -> Pol) werden einer, der mittlere des Laufs
    (seine Normale liegt in der Mitte des Faechers). Zyklisch."""
    n = len(loop)
    if n == 0 or not any(x in pol_von for x in loop):
        return list(loop)
    pid = [pol_von.get(x) for x in loop]
    # Anfang: ein Knoten, der nicht mitten in einem Pol-Lauf liegt
    start = 0
    for i in range(n):
        if pid[i] is None or pid[i] != pid[i - 1]:
            start = i
            break
    else:
        return [loop[n // 2]]                   # nur Pol (kommt nicht vor)
    out = []
    i = 0
    while i < n:
        j = (start + i) % n
        if pid[j] is None:
            out.append(loop[j])
            i += 1
            continue
        lauf = [loop[j]]
        while i + len(lauf) < n and pid[(start + i + len(lauf)) % n] == pid[j]:
            lauf.append(loop[(start + i + len(lauf)) % n])
        out.append(lauf[(len(lauf) - 1) // 2] if len(lauf) % 2 else
                   lauf[len(lauf) // 2])
        i += len(lauf)
    return out


def pol_quads(loops, pol_von, ps3, pruefe=None) -> Tuple[list, int]:
    """Polygone am Pol (ab 1.47.5). Zuerst werden in jeder Schleife die
    Polknoten zusammengefasst (`pol_falten`); dann werden je zwei benachbarte
    Dreiecke (x1, y1, Pol) und (y1, y2, Pol) ein Quad (y1, y2, Pol, x1),
    strahlenfoermig um den Pol. Die erste Ecke y1 liegt am Rand des Faechers:
    Wer das Quad als Faecher ab der ersten Ecke zerlegt, bekommt die
    Diagonale y1-Pol, also die beiden alten Dreiecke.

    Ein Quad nur, wenn es im Raum konvex ist (`_konvex_3d`) und `pruefe`
    (Abweichung der anderen Diagonale) es erlaubt. Laufen die Faecher im
    Kreis (Kugelkappe), bei ungerader Zahl bleibt ein Dreieck.
    Rueckgabe: (Schleifen, Zahl der neuen Quads)."""
    out = [pol_falten(l, pol_von) for l in loops]
    keile = {}                                  # Nr -> (x, y, Pol, Polid)
    for nr, l in enumerate(out):
        if len(l) != 3:
            continue
        p = [i for i, x in enumerate(l) if x in pol_von]
        if len(p) != 1:
            continue
        i = p[0]
        keile[nr] = (l[(i + 1) % 3], l[(i + 2) % 3], l[i], pol_von[l[i]])
    if len(keile) < 2:
        return out, 0
    von_x = {(w[3], w[0]): nr for nr, w in keile.items()}
    von_y = {(w[3], w[1]): nr for nr, w in keile.items()}

    def nach(nr):
        w = keile[nr]
        return von_x.get((w[3], w[1]))

    def vor(nr):
        w = keile[nr]
        return von_y.get((w[3], w[0]))
    ketten = []
    gesehen = set()
    for nr in sorted(keile):
        if nr in gesehen or vor(nr) is not None:
            continue
        k = []
        x = nr
        while x is not None and x not in gesehen:
            k.append(x)
            gesehen.add(x)
            x = nach(x)
        ketten.append(k)
    for nr in sorted(keile):                    # Kreise (ganze Kappe)
        if nr in gesehen:
            continue
        k = []
        x = nr
        while x is not None and x not in gesehen:
            k.append(x)
            gesehen.add(x)
            x = nach(x)
        ketten.append(k)
    weg = set()
    neu = 0
    for k in ketten:
        i = 0
        while i + 1 < len(k):
            a, b = keile[k[i]], keile[k[i + 1]]
            q = [a[1], b[1], b[2], a[0]]        # (y1, y2, Pol, x1)
            if len(set(q)) == 4 and _konvex_3d(q, ps3) and \
                    (pruefe is None or pruefe(q)):
                out[k[i]] = q
                weg.add(k[i + 1])
                neu += 1
                i += 2
            else:
                i += 1
    return [l for nr, l in enumerate(out) if nr not in weg], neu


#: Ab 1.48: Dreiecke im Modus Quads paarweise zusammenfuehren
#: (`dreiecke_paaren`), ueber hoechstens PAAR_TIEFE Quads dazwischen.
PAAREN = True
PAAR_TIEFE = 10
#: Hoechstens so viele Zustaende je Suche (Schutz vor langen Suchen in
#: grossen Flaechen ohne Partner).
PAAR_ZUSTAENDE = 400
#: Kleinster Winkel (Grad) einer Ecke eines neuen Quads, in (u, v)
#: gemessen (im Massstab der Flaeche); groesster ist 180 minus dieser.
PAAR_WINKEL = 8.0


def _paar_quad(r, a, x, y):
    """Quad aus zwei Dreiecken mit gemeinsamer Kante: r enthaelt x->y, a
    enthaelt y->x (beide gegen den Uhrzeigersinn). Ergebnis (y, r3, x, a3)."""
    r3 = [n for n in r if n not in (x, y)][0]
    a3 = [n for n in a if n not in (x, y)][0]
    return [y, r3, x, a3]


def _gutes_quad(q, xy) -> bool:
    """Konvex und keine Ecke spitzer als PAAR_WINKEL oder flacher als 180
    minus PAAR_WINKEL (in xy)."""
    s = math.sin(math.radians(PAAR_WINKEL))
    for i in range(4):
        a, b, c = xy[q[i - 1]], xy[q[i]], xy[q[(i + 1) % 4]]
        e1 = (b[0] - a[0], b[1] - a[1])
        e2 = (c[0] - b[0], c[1] - b[1])
        l1, l2 = math.hypot(*e1), math.hypot(*e2)
        if l1 <= 0.0 or l2 <= 0.0:
            return False
        kr = (e1[0] * e2[1] - e1[1] * e2[0]) / (l1 * l2)     # sin der Drehung
        sk = (e1[0] * e2[0] + e1[1] * e2[1]) / (l1 * l2)     # cos der Drehung
        if kr <= 0.0:
            return False                        # einspringend oder gerade
        # Innenwinkel = 180 - Drehung; zu spitz: Drehung nahe 180
        if kr < s and sk < 0.0:
            return False                        # Innenwinkel < PAAR_WINKEL
        if kr < s and sk > 0.0:
            return False                        # Innenwinkel > 180 - PAAR_WINKEL
    return True


def dreiecke_paaren(loops, xy, pruefe=None, tiefe=None) -> Tuple[list, int]:
    """Ab 1.48: Dreiecke unter den Polygonen einer Flaeche (Modus Quads)
    paarweise zu Quads machen. Liegen zwei Dreiecke nebeneinander, werden sie
    ein Quad; sonst wird von einem Dreieck aus ein Weg ueber Quads gesucht
    (Breitensuche, hoechstens `tiefe` Quads): Jedes Quad auf dem Weg wird an
    der Diagonale geteilt, deren eine Haelfte mit dem Dreieck davor ein neues
    Quad bildet; die andere Haelfte geht weiter, bis sie auf ein Dreieck
    trifft. Danach ist es ein Dreieck weniger zwei, alle Polygone sind Quads
    aus je zwei Dreiecken der alten Zerlegung -- die Flaeche bleibt genau
    bedeckt.

    `loops`: Polygone mit 3 oder 4 Ecken, gegen den Uhrzeigersinn in `xy`.
    `pruefe(quad)`: zusaetzliche Bedingung fuer jedes neue Quad (Abstand
    von der Flaeche). Rueckgabe: (Polygone, Zahl der entfernten Dreiecke)."""
    tiefe = PAAR_TIEFE if tiefe is None else tiefe
    polys = [list(l) for l in loops]
    lebt = [True] * len(polys)
    besitzer: Dict[Tuple[int, int], int] = {}
    for i, l in enumerate(polys):
        for k in range(len(l)):
            besitzer[(l[k], l[(k + 1) % len(l)])] = i

    def ok(q):
        return len(set(q)) == 4 and _gutes_quad(q, xy) and \
            (pruefe is None or pruefe(q))

    def teile(q, x, y):
        """Die zwei Zerlegungen des Quads q (enthaelt y->x): je (a, b) mit
        a = Dreieck an der Kante y->x, b = der Rest."""
        i = q.index(y)
        A, B, C, D = q[i], q[(i + 1) % 4], q[(i + 2) % 4], q[(i + 3) % 4]
        # q = (y, x, C, D) wegen y->x
        out = []
        out.append(([A, B, C], [A, C, D]))      # Diagonale y-C
        out.append(([A, B, D], [B, C, D]))      # Diagonale x-D
        return out
    weg_gesamt = 0
    aenderung = True
    while aenderung:
        aenderung = False
        for start in range(len(polys)):
            if not lebt[start] or len(polys[start]) != 3:
                continue
            # Breitensuche: Zustand (Rest-Dreieck, Weg)
            from collections import deque
            schlange = deque([(polys[start], [], {start})])
            gesehen = set()
            treffer = None
            zustaende = 0
            while schlange and treffer is None and zustaende < PAAR_ZUSTAENDE:
                zustaende += 1
                r, weg, benutzt = schlange.popleft()
                if len(weg) > tiefe:
                    continue
                for k in range(3):
                    x, y = r[k], r[(k + 1) % 3]
                    p = besitzer.get((y, x))
                    if p is None or p in benutzt or not lebt[p]:
                        continue
                    nachbar = polys[p]
                    if len(nachbar) == 3:
                        q = _paar_quad(r, nachbar, x, y)
                        if ok(q):
                            treffer = (weg + [(p, q)], benutzt | {p})
                            break
                        continue
                    if len(nachbar) != 4:
                        continue
                    for a, b in teile(nachbar, x, y):
                        q = _paar_quad(r, a, x, y)
                        schl = (p, tuple(sorted(b)))
                        if schl in gesehen or not ok(q):
                            continue
                        gesehen.add(schl)
                        schlange.append((b, weg + [(p, q)], benutzt | {p}))
            if treffer is None:
                continue
            weg, benutzt = treffer
            for i in benutzt:
                lebt[i] = False
                l = polys[i]
                for k in range(len(l)):
                    besitzer.pop((l[k], l[(k + 1) % len(l)]), None)
            for _p, q in weg:
                polys.append(q)
                lebt.append(True)
                for k in range(4):
                    besitzer[(q[k], q[(k + 1) % 4])] = len(polys) - 1
            weg_gesamt += 2
            aenderung = True
    return [l for i, l in enumerate(polys) if lebt[i]], weg_gesamt


# --------------------------------------------------------------- mit Kernel
#: Flaechenarten, die als beschnittenes Raster vernetzt werden (alles
#: Gewoelbte; Ebenen nicht).
TYPES = ("BSplineSurface", "BezierSurface", "SurfaceOfRevolution",
         "SurfaceOfExtrusion", "OffsetSurface", "Torus", "Sphere",
         "Cylinder", "Cone")
#: Stichproben je Richtung fuer die Dichte des Rasters.
SAMPLES = 40
#: Hoechstens so viele Linien je Richtung; darueber bleibt die Flaeche bei
#: BRepMesh.
MAX_LINES = 400
#: Groesste Luecke zwischen den Parameterkurven an einem Kantenstoss, als
#: Anteil der Ausdehnung in (u, v) (wie step2.patch.UV_GAP).
UV_GAP = 5e-3
#: Ein Abschnitt darf um diesen Bruchteil seines Bedarfs zu lang sein.
SEGMENT_SLACK = 0.05
#: Groesste Luecke (mm) zwischen den Parameterkurven an einem Kantenstoss,
#: in 3D gemessen (wenn sie in (u, v) groesser als UV_GAP ist).
GAP_3D = 0.02
#: Runden aus Dichte und Pruefung im Inneren.
RUNDEN = 8
#: Erlaubte Abweichung bei der Pruefung nach dem Bau, als Vielfaches der
#: Deflection (die Pruefung vorher misst Rasterzellen, beschnittene Zellen
#: koennen etwas anders liegen).
BUILD_CHECK = 1.5


def _xyz(p):
    return (p.X(), p.Y(), p.Z())


def abweichung(points, uvs, tris, ad, grenze: float, n_rand=None,
               rand=None, pole=None) -> float:
    """Groesster Abstand der Flaeche von den Dreiecken: im (u, v)-Schwerpunkt
    jedes Dreiecks (von der Ebene) und in der Mitte jeder inneren Kante (von
    der Sehne, laengs der Flaechennormale). ClipError ueber `grenze`.
    `rand`: Kanten (a, b) des Randes, die nicht geprueft werden (ihre
    Teilung haelt die Toleranz schon). `pole` (ab 1.47.5): Knoten -> Pol;
    Dreiecke mit zwei Knoten desselben Pols haben im Raum keine Flaeche
    (wie in step2.grid) und werden uebergangen."""
    from .occ import cls
    gp_Pnt, gp_Vec = cls("gp", "gp_Pnt"), cls("gp", "gp_Vec")
    ps = [_xyz(p) for p in points]
    worst = 0.0

    def fehler(dv, wo):
        w = "" if n_rand is None else " bei %s" % [
            ("rand" if x < n_rand else "innen") for x in wo]
        raise ClipError("Abweichung im Inneren (%.4f%s)" % (dv, w))
    def gleicher_pol(x, y):
        return pole is not None and x in pole and y in pole and \
            pole[x] == pole[y]
    for a, b, c in tris:
        if pole and (gleicher_pol(a, b) or gleicher_pol(b, c) or
                     gleicher_pol(c, a)):
            continue
        pa, pb, pc = ps[a], ps[b], ps[c]
        u = (uvs[a][0] + uvs[b][0] + uvs[c][0]) / 3.0
        v = (uvs[a][1] + uvs[b][1] + uvs[c][1]) / 3.0
        q = _xyz(ad.Value(u, v))
        d1 = [pb[i] - pa[i] for i in range(3)]
        d2 = [pc[i] - pa[i] for i in range(3)]
        nq = (d1[1] * d2[2] - d1[2] * d2[1], d1[2] * d2[0] - d1[0] * d2[2],
              d1[0] * d2[1] - d1[1] * d2[0])
        ln = math.sqrt(sum(x * x for x in nq))
        if ln <= 0.0:
            raise ClipError("Dreieck ohne Flaeche in 3D")
        dv = abs(sum((q[i] - pa[i]) * nq[i] for i in range(3))) / ln
        if dv > grenze:
            fehler(dv, (a, b, c))
        worst = max(worst, dv)
    if rand is not None:
        gesehen = set()
        for t in tris:
            for x, y in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                e = (min(x, y), max(x, y))
                if e in gesehen or e in rand or gleicher_pol(x, y):
                    continue
                gesehen.add(e)
                p, du, dv_ = gp_Pnt(), gp_Vec(), gp_Vec()
                ad.D1(0.5 * (uvs[x][0] + uvs[y][0]),
                      0.5 * (uvs[x][1] + uvs[y][1]), p, du, dv_)
                nv = du.Crossed(dv_)
                l = nv.Magnitude()
                if l <= 1e-14:
                    continue
                m = [0.5 * (ps[x][i] + ps[y][i]) for i in range(3)]
                d = abs((p.X() - m[0]) * nv.X() + (p.Y() - m[1]) * nv.Y()
                        + (p.Z() - m[2]) * nv.Z()) / l
                if d > grenze:
                    fehler(d, (x, y))
                worst = max(worst, d)
    return worst


def _nein(why, grund):
    if why is not None:
        why.append(grund)
    return None


class _PolKurve:
    """Raumkurve einer entarteten Kante (ab 1.47.5): ueberall der Pol."""

    def __init__(self, punkt, a, b):
        self.punkt, self.a, self.b = punkt, a, b

    def Value(self, _t):
        from .occ import cls
        return cls("gp", "gp_Pnt")(self.punkt.X(), self.punkt.Y(),
                                   self.punkt.Z())

    def FirstParameter(self):
        return self.a

    def LastParameter(self):
        return self.b


def _pol_rec(edge, a2, b2) -> dict:
    """Datensatz einer Polkante wie `grid.record`, aber eigener je Vorkommen
    (eine entartete Kante hat nur eine Flaeche). Ihre Teilung entsteht in
    `params` aus den Kreuzungen der Linien."""
    from .occ import static
    first_vertex = static("TopExp", "TopExp", "FirstVertex")
    pnt = static("BRep", "BRep_Tool", "Pnt")
    return {"edge": edge, "kind": "pol", "pol": True, "min": 1,
            "curve": _PolKurve(pnt(first_vertex(edge)), a2, b2),
            "a": a2, "b": b2, "table": None}


def candidate(face, env, why=None) -> Optional[dict]:
    """Gewoelbte Flaeche mit beliebigem Rand (auch mehreren), ohne innere
    Kante; ab 1.47.5 auch mit Pol (entartete Kante laengs u oder v, siehe
    POLE). None, wenn sie nicht passt."""
    from .occ import cls, const, static

    ad = env["BRepAdaptor_Surface"](face, True)
    typ = ad.GetType()
    erlaubt = []
    for n in TYPES:
        try:
            erlaubt.append(const("GeomAbs", "GeomAbs_" + n,
                                 "GeomAbs_SurfaceType"))
        except Exception:
            pass
    if typ not in erlaubt:
        return _nein(why, "Art")
    WireExplorer = cls("BRepTools", "BRepTools_WireExplorer")
    as_wire = static("TopoDS", "TopoDS", "Wire")
    TopExp_Explorer = env["TopExp_Explorer"]
    FORWARD, REVERSED = env["FORWARD"], env["REVERSED"]
    loops = []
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
                return _nein(why, "innere Kante")
            pol = bool(env["degenerated"](edge))
            if pol and not POLE:
                return _nein(why, "Pol")
            c2 = env["BRepAdaptor_Curve2d"](edge, face)
            a2, b2 = c2.FirstParameter(), c2.LastParameter()
            pts = []
            for i in range(17):
                q = c2.Value(a2 + (b2 - a2) * i / 16.0)
                pts.append((q.X(), q.Y()))
            rev = ori == REVERSED
            if rev:
                pts.reverse()
            if pol:
                # Ab 1.47.5: Polkante, laengs u oder laengs v
                du_ = max(p_[0] for p_ in pts) - min(p_[0] for p_ in pts)
                dv_ = max(p_[1] for p_ in pts) - min(p_[1] for p_ in pts)
                if min(du_, dv_) > 1e-6 * max(du_, dv_) + 1e-9 or \
                        max(du_, dv_) <= 1e-12:
                    return _nein(why, "Pol schraeg")
                occs.append({"edge": edge, "c2": c2, "rec": _pol_rec(edge, a2, b2),
                             "rev": rev, "a2": a2, "b2": b2, "uv": pts,
                             "pol_achse": 0 if du_ >= dv_ else 1})
                continue
            occs.append({"edge": edge, "c2": c2, "rec": env["record"](edge),
                         "rev": rev, "a2": a2, "b2": b2, "uv": pts})
        if not occs:
            return _nein(why, "leerer Rand")
        loops.append(occs)
    if not loops:
        return _nein(why, "kein Rand")
    alle = [o for occs in loops for o in occs]
    for o in alle:
        if sum(1 for p in alle if p["edge"].IsSame(o["edge"])) > 2:
            return _nein(why, "Kante dreimal")
    # Naht eines Kegels: wie step2.grid und step2.trim mindestens ein Punkt
    # in der Mitte (siehe `params`).
    if typ == env["CONE"]:
        for o in alle:
            if o["rec"] is not None and o["rec"].get("kind") == "line" and \
                    sum(1 for p in alle if p["edge"].IsSame(o["edge"])) == 2:
                o["rec"]["clip_naht"] = True
    # Periodische Flaechen: Parameterkurven koennen um eine Periode
    # versetzt liegen (GEMESSEN, Kundenteil 10.10.2026: 21 Freiformflaechen
    # scheiterten an Zylindern, deren Rand in (u, v) um 2 pi sprang).
    # Jedes Vorkommen bekommt einen Versatz, so dass der Umlauf
    # zusammenhaengt; Loecher werden in das Feld des Aussenrands geschoben.
    perioden = []
    for achse, ja, per in ((0, "IsUPeriodic", "UPeriod"),
                           (1, "IsVPeriodic", "VPeriod")):
        try:
            perioden.append(float(getattr(ad, per)())
                            if getattr(ad, ja)() else None)
        except Exception:
            perioden.append(None)

    def schieben(o, d):
        o["du"] = o.get("du", 0.0) + d[0]
        o["dv"] = o.get("dv", 0.0) + d[1]
        o["uv"] = [(p_[0] + d[0], p_[1] + d[1]) for p_ in o["uv"]]

    def versatz(p_, q_):
        d = [0.0, 0.0]
        for ax in (0, 1):
            per = perioden[ax]
            if per and abs(q_[ax] - p_[ax]) > 0.5 * per:
                d[ax] = -round((q_[ax] - p_[ax]) / per) * per
        return d
    for occs in loops:
        for i in range(1, len(occs)):
            d = versatz(occs[i - 1]["uv"][-1], occs[i]["uv"][0])
            if d != [0.0, 0.0]:
                schieben(occs[i], d)
    aussen = loops[0]
    if len(loops) > 1:
        def flaeche(occs):
            pts = [p_ for o in occs for p_ in o["uv"][:-1]]
            return abs(sum(pts[i - 1][0] * pts[i][1] - pts[i][0] * pts[i - 1][1]
                           for i in range(len(pts))))
        aussen = max(loops, key=flaeche)
        au = [p_[0] for o in aussen for p_ in o["uv"]]
        av = [p_[1] for o in aussen for p_ in o["uv"]]
        mitte = (0.5 * (min(au) + max(au)), 0.5 * (min(av) + max(av)))
        for occs in loops:
            if occs is aussen:
                continue
            hu = [p_[0] for o in occs for p_ in o["uv"]]
            hv = [p_[1] for o in occs for p_ in o["uv"]]
            d = versatz(mitte, (0.5 * (min(hu) + max(hu)),
                                0.5 * (min(hv) + max(hv))))
            if d != [0.0, 0.0]:
                for o in occs:
                    schieben(o, d)
    us = [p[0] for o in alle for p in o["uv"]]
    vs = [p[1] for o in alle for p in o["uv"]]
    umin, umax, vmin, vmax = min(us), max(us), min(vs), max(vs)
    groesse = max(umax - umin, vmax - vmin)
    if umax - umin <= 1e-12 or vmax - vmin <= 1e-12:
        return _nein(why, "ohne Ausdehnung")
    for ax, per in enumerate(perioden):
        if per and (umax - umin if ax == 0 else vmax - vmin) > per * (1 + 1e-9):
            return _nein(why, "mehr als eine Periode")
    for occs in loops:
        for i, o in enumerate(occs):
            p, q = occs[i - 1]["uv"][-1], o["uv"][0]
            if abs(p[0] - q[0]) + abs(p[1] - q[1]) <= UV_GAP * groesse:
                continue
            # GEMESSEN (Kundenteil, 10.10.2026): 22 kleine Zylinder (R 0,43)
            # mit Luecken von 0,022 rad zwischen den Parameterkurven --
            # in 3D 0,0096 mm, Kantentoleranz bis 0,0024. Zaehlt die Luecke
            # in 3D, nicht in (u, v).
            if ad.Value(p[0], p[1]).Distance(ad.Value(q[0], q[1])) > GAP_3D:
                return _nein(why, "Rand in (u, v) offen")
    # Massstab: mittlere Laenge der Ableitungen im Gebiet
    gp_Pnt, gp_Vec = cls("gp", "gp_Pnt"), cls("gp", "gp_Vec")
    su = sv = 0.0
    n = 0
    for i in range(5):
        for j in range(5):
            p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
            ad.D1(umin + (umax - umin) * (i + 0.5) / 5.0,
                  vmin + (vmax - vmin) * (j + 0.5) / 5.0, p, du, dv)
            su += du.Magnitude()
            sv += dv.Magnitude()
            n += 1
    su, sv = su / n, sv / n
    if su <= 1e-12 or sv <= 1e-12:
        return _nein(why, "entartete Parameter")
    return {"face": face, "surface": ad, "loops": loops,
            "umin": umin, "umax": umax, "vmin": vmin, "vmax": vmax,
            "scale": (su, sv), "groesse": groesse}


def _uv(o, t):
    """Punkt der Parameterkurve eines Vorkommens, mit Versatz um ganze
    Perioden (siehe `candidate`)."""
    q = o["c2"].Value(t)
    return (q.X() + o.get("du", 0.0), q.Y() + o.get("dv", 0.0))


def _occs(k):
    return [o for occs in k["loops"] for o in occs]


def _poly_uv(k):
    """Grober Umlauf in (u, v) je Rand (Stichproben der Parameterkurven)."""
    out = []
    for occs in k["loops"]:
        out.append([p for o in occs for p in o["uv"][:-1]])
    return out


def _inside_np(xs, ys, k):
    """Gerade/ungerade-Test fuer viele Punkte zugleich (numpy); die Kanten
    des groben Umlaufs werden je Flaeche gemerkt."""
    import numpy as np
    kanten = k.get("_kanten_np")
    if kanten is None:
        ax, ay, bx, by = [], [], [], []
        for poly in _poly_uv(k):
            n = len(poly)
            for i in range(n):
                a_, b_ = poly[i], poly[(i + 1) % n]
                if a_[1] == b_[1]:
                    continue
                ax.append(a_[0]); ay.append(a_[1])
                bx.append(b_[0]); by.append(b_[1])
        kanten = tuple(np.array(x, float) for x in (ax, ay, bx, by))
        k["_kanten_np"] = kanten
    ax, ay, bx, by = kanten
    xs = np.asarray(xs, float).reshape(-1, 1)
    ys = np.asarray(ys, float).reshape(-1, 1)
    out = np.zeros(xs.shape[0], bool)
    # in Bloecken, damit der Speicher klein bleibt
    for lo in range(0, xs.shape[0], 2048):
        x, y = xs[lo:lo + 2048], ys[lo:lo + 2048]
        quer = (ay > y) != (by > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xk = ax + (y - ay) * (bx - ax) / (by - ay)
        out[lo:lo + 2048] = (np.count_nonzero(quer & (xk > x), axis=1) % 2) == 1
    return out


#: Zwischenspeicher fuer die zwei Durchlaeufe von step2.grid.premesh (ab
#: 1.47.4; dort angelegt und wieder geloescht): Stichproben, Bedarf und
#: Pruefung je Flaeche haengen nur von der Flaeche und den Linien ab.
#: GEMESSEN (Testmodell B, 10.10.2026): Ohne ihn kostete der zweite
#: Durchlauf 25 s, davon 25 in diesen drei Schritten (beide Durchlaeufe).
_MEMO: Optional[dict] = None


def _gemerkt_form(art, f, extra, rechne):
    """Ergebnis von `rechne()` fuer die Form f (Flaeche oder Kante, gleiche
    Lage und Orientierung) und `extra` aus dem Zwischenspeicher, wenn es
    einen gibt (siehe _MEMO). Auch Ausnahmen werden gemerkt."""
    if _MEMO is None or f is None:
        return rechne()
    try:
        h = hash(f)
    except TypeError:
        h = f.HashCode(2147483647)
    eimer = _MEMO.setdefault((art, h, extra), [])
    for g, wert in eimer:
        if g.IsSame(f) and g.Orientation() == f.Orientation():
            if isinstance(wert, _Gemerkt):
                raise wert.fehler
            return wert
    try:
        wert = rechne()
    except Exception as exc:
        eimer.append((f, _Gemerkt(exc)))
        raise
    eimer.append((f, wert))
    return wert


class _Gemerkt:
    def __init__(self, fehler):
        self.fehler = fehler


def _gemerkt(art, k, extra, rechne):
    return _gemerkt_form(art, k.get("face"), extra, rechne)


def _proben(k):
    if k.get("_proben") is not None:
        return k["_proben"]
    k["_proben"] = _gemerkt("proben", k, (), lambda: _proben_rechnen(k))
    return k["_proben"]


def _richtung(k, achse, deflection, angle):
    _proben(k)                  # andere lesen k["_proben"] danach direkt
    return _gemerkt("richtung", k, (achse, float(deflection), float(angle)),
                    lambda: _richtung_rechnen(k, achse, deflection, angle))


def _pruefen(k, us_, vs_, deflection, angle):
    _proben(k)
    return _gemerkt("pruefen", k, (tuple(us_), tuple(vs_), float(deflection),
                                   float(angle)),
                    lambda: _pruefen_rechnen(k, us_, vs_, deflection, angle))


def _proben_rechnen(k):
    """Flaechenpunkte und Normalen auf einem Stichprobenraster ueber das
    Gebiet; Maske: Stichprobe im Gebiet oder Nachbar einer solchen."""
    from .occ import cls
    if k.get("_proben") is not None:
        return k["_proben"]
    gp_Pnt, gp_Vec = cls("gp", "gp_Pnt"), cls("gp", "gp_Vec")
    ad = k["surface"]
    # Kleine Flaechen brauchen weniger Stichproben. GEMESSEN (Kundenteil,
    # 10.10.2026): 41 x 41 Stichproben je Flaeche waren mit 78 Flaechen
    # (viele davon 1 mm2) 3,6 von 24 s.
    su, sv = k["scale"]
    ausdehnung = max((k["umax"] - k["umin"]) * su, (k["vmax"] - k["vmin"]) * sv)
    m = int(min(SAMPLES, max(12, math.ceil(ausdehnung / 0.5))))
    us = [k["umin"] + (k["umax"] - k["umin"]) * i / float(m)
          for i in range(m + 1)]
    vs = [k["vmin"] + (k["vmax"] - k["vmin"]) * j / float(m)
          for j in range(m + 1)]
    P = [[None] * (m + 1) for _ in range(m + 1)]
    N = [[None] * (m + 1) for _ in range(m + 1)]
    drin = [[False] * (m + 1) for _ in range(m + 1)]
    # Ab 1.47.5: Normalen erst ab 1e-9 des mittleren |du x dv| (am Pol einer
    # B-Spline-Flaeche ist es Rauschen; siehe `_richtung_rechnen`).
    l_min = max(1e-14, 1e-9 * su * sv)
    for i, u in enumerate(us):
        for j, v in enumerate(vs):
            p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
            ad.D1(u, v, p, du, dv)
            P[i][j] = _xyz(p)
            nv = du.Crossed(dv)
            l = nv.Magnitude()
            N[i][j] = (nv.X() / l, nv.Y() / l, nv.Z() / l) if l > l_min \
                else None
    flach = _inside_np([u for u in us for _v in vs], [v for _u in us for v in vs],
                       k)
    for i in range(m + 1):
        for j in range(m + 1):
            drin[i][j] = bool(flach[i * (m + 1) + j])
    maske = [[False] * (m + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        for j in range(m + 1):
            if drin[i][j]:
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        if 0 <= i + di <= m and 0 <= j + dj <= m:
                            maske[i + di][j + dj] = True
    if not any(any(r) for r in drin):
        # sehr schmales Gebiet: alle Stichproben zaehlen
        maske = [[True] * (m + 1) for _ in range(m + 1)]
    k["_proben"] = (us, vs, P, N, maske)
    return k["_proben"]


def _richtung_rechnen(k, achse, deflection, angle):
    """Bedarf je Stichprobenabschnitt in einer Richtung (achse 0: laengs u)
    und Laenge, jeweils das Maximum ueber die Reihen im Gebiet (numpy; wie
    step2.patch.polyline_need: Kruemmung aus dem Knick der Linie, Winkel
    auch aus dem Drehen der Normale)."""
    import numpy as np
    schluessel = ("_richtung", achse, float(deflection), float(angle))
    if k.get(schluessel) is not None:
        return k[schluessel]
    us, vs, P, N, maske = _proben(k)
    m = len(us) - 1
    d, a = float(deflection), float(angle)
    PA = np.array([[P[i][j] for j in range(m + 1)] for i in range(m + 1)])
    NA = np.array([[N[i][j] if N[i][j] is not None else (0.0, 0.0, 0.0)
                    for j in range(m + 1)] for i in range(m + 1)])
    MA = np.array(maske, bool)
    if achse == 1:
        PA, NA, MA = PA.transpose(1, 0, 2), NA.transpose(1, 0, 2), MA.T
    # PA[i, j]: i laengs der Richtung, j die Reihe
    seg = PA[1:] - PA[:-1]                       # (m, m+1, 3)
    lang = np.linalg.norm(seg, axis=2)           # (m, m+1)
    # Ab 1.47.5: Abschnitte unter 1e-9 der laengsten sind Rauschen (Pol).
    # GEMESSEN (Kugelkappe als B-Spline, NurbsConvert, 10.10.2026): Auf der
    # Polreihe lagen die Stichproben nur bis auf 1e-15 mm beieinander; die
    # Knicke dazwischen waren zufaellig, Bedarf 465 statt rund 50 Linien.
    kurz = lang <= 1e-9 * max(float(lang.max()), 1e-300)
    seg[kurz] = 0.0
    lang = np.where(kurz, 0.0, lang)

    def winkel(x, y):
        nx_, ny_ = np.linalg.norm(x, axis=-1), np.linalg.norm(y, axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            c = np.einsum("...k,...k->...", x, y) / (nx_ * ny_)
        w = np.arccos(np.clip(np.nan_to_num(c, nan=1.0), -1.0, 1.0))
        w[(nx_ <= 0.0) | (ny_ <= 0.0)] = 0.0
        return w
    rho = np.zeros((m + 1, m + 1))
    l_mid = 0.5 * (lang[:-1] + lang[1:])         # (m-1, m+1)
    knick = winkel(seg[:-1], seg[1:])
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = np.where(l_mid > 0.0, knick / l_mid, 0.0)
    dichte = np.maximum(kappa / a, np.sqrt(np.maximum(kappa, 0.0) / (8.0 * d)))
    rho[1:-1] = dichte
    rho[0], rho[-1] = rho[1], rho[-2]
    r = np.maximum(rho[:-1], rho[1:]) * lang     # (m, m+1)
    nw = winkel(NA[:-1], NA[1:]) / a
    r = np.maximum(r, nw)
    gilt = MA[:-1] | MA[1:]                      # (m, m+1)
    r = np.where(gilt, r, 0.0)
    lg = np.where(gilt, lang, 0.0)
    bedarf = [float(x) for x in r.max(axis=1)]
    laenge = [float(x) for x in lg.max(axis=1)]
    k[schluessel] = (bedarf, laenge)
    return bedarf, laenge


def _linien_werte(k, achse, faktor, deflection, angle, pflicht=()):
    """Innere Linien einer Richtung: so viele wie der Bedarf (mal
    `faktor`), verteilt nach Bedarf; Pflichtstellen (Knoten fester
    Nachbarkanten) ziehen nahe Linien auf sich."""
    from .patch import distribute, need_of
    bedarf, laenge = _richtung(k, achse, deflection, angle)
    us, vs = k["_proben"][0], k["_proben"][1]
    werte = us if achse == 0 else vs
    cum_s, cum_r = [0.0], [0.0]
    for b, l in zip(bedarf, laenge):
        cum_s.append(cum_s[-1] + l)
        cum_r.append(cum_r[-1] + b * faktor)
    n = need_of(cum_r[-1])
    if n > MAX_LINES:
        raise ClipError("zu viele Linien")
    out = []
    for x in distribute(cum_s, cum_r, n):
        i = min(int(x), len(werte) - 2)
        out.append(werte[i] + (x - i) * (werte[i + 1] - werte[i]))
    if pflicht and out:
        lo, hi = werte[0], werte[-1]
        grenzen = [lo] + out + [hi]
        neu = list(out)
        belegt = set()
        for w in sorted(pflicht):
            if not lo < w < hi:
                continue
            i = bisect.bisect_left(neu, w)
            best = None
            for j in (i - 1, i):
                if 0 <= j < len(neu) and j not in belegt:
                    weite = 0.35 * min(grenzen[j + 1] - grenzen[j],
                                       grenzen[j + 2] - grenzen[j + 1])
                    if abs(neu[j] - w) <= weite and \
                            (best is None or abs(neu[j] - w) < best[0]):
                        best = (abs(neu[j] - w), j)
            if best is not None:
                neu[best[1]] = w
                belegt.add(best[1])
        out = sorted(neu)
        # Das Ziehen macht Abschnitte laenger. GEMESSEN (Kugelzone mit
        # Querbohrung, 10.10.2026): ein Abschnitt 1,4 mal so lang wie
        # die anderen, Pfeil doppelt so gross -- und die Pruefung verlangte
        # dann ueberall doppelt so viele Linien. Stattdessen werden nur
        # die zu langen Abschnitte geteilt.
        total_s = cum_s[-1]
        extra = max(0.0, n - cum_r[-1])
        g = [r + (extra * s_ / total_s if total_s > 0.0 else 0.0)
             for r, s_ in zip(cum_r, cum_s)]

        def g_von(w):
            x = (w - werte[0]) / (werte[-1] - werte[0]) * (len(werte) - 1)
            i = min(max(int(math.floor(x)), 0), len(werte) - 2)
            return g[i] + (x - i) * (g[i + 1] - g[i])
        grenzen = [werte[0]] + out + [werte[-1]]
        dazu = []
        for a_, b_ in zip(grenzen, grenzen[1:]):
            bed = g_von(b_) - g_von(a_)
            teile = int(math.ceil(bed - SEGMENT_SLACK))
            for t in range(1, teile):
                dazu.append(a_ + (b_ - a_) * t / float(teile))
        if dazu:
            out = sorted(out + dazu)
            if len(out) > MAX_LINES:
                raise ClipError("zu viele Linien")
    return out


def _pruefen_rechnen(k, us_, vs_, deflection, angle) -> Tuple[float, float, float]:
    """Pfeil, Winkel und Verdrillung der Rasterzellen im Gebiet als
    Verhaeltnis zum Erlaubten: (laengs u, laengs v, Diagonale). Alle Zellen,
    deren Mitte im Gebiet liegt oder die mindestens zwei Ecken darin haben.
    GEMESSEN (Torus mit Querbohrung, 10.10.2026): Mit einer Stichprobe jeder
    n-ten Zelle sprang das Ergebnis mit der Zahl der Linien hin und her, die
    Linien wurden in sieben Runden von 61 auf 147 erhoeht.

    Pfeil = Abstand der Flaeche in der (u, v)-Mitte einer Seite (oder der
    kuerzeren Diagonale) von der Sehnenmitte, laengs der Flaechennormale
    (wie step2.patch). Winkel = Knick der Normalen zwischen den Ecken."""
    import numpy as np
    from .occ import cls
    gp_Pnt, gp_Vec = cls("gp", "gp_Pnt"), cls("gp", "gp_Vec")
    ad = k["surface"]
    gu = np.array([k["umin"]] + list(us_) + [k["umax"]], float)
    gv = np.array([k["vmin"]] + list(vs_) + [k["vmax"]], float)
    nx, ny = len(gu) - 1, len(gv) - 1
    cu, cv = 0.5 * (gu[:-1] + gu[1:]), 0.5 * (gv[:-1] + gv[1:])
    UC, VC = np.meshgrid(cu, cv, indexing="ij")
    UN, VN = np.meshgrid(gu, gv, indexing="ij")
    m_mid = _inside_np(UC.ravel(), VC.ravel(), k).reshape(nx, ny)
    m_kn = _inside_np(UN.ravel(), VN.ravel(), k).reshape(nx + 1, ny + 1)
    ecken = (m_kn[:-1, :-1].astype(int) + m_kn[1:, :-1] + m_kn[1:, 1:]
             + m_kn[:-1, 1:])
    maske = m_mid | (ecken >= 2)
    # Schmale Raster (eine oder zwei Zellen quer): lange Zellen in schmalen,
    # schraeg liegenden Gebieten haben Mitte und Ecken oft draussen. Dann
    # zaehlt jede Zelle, die das Gebiet an einer von 5 x 5 Stellen trifft.
    # GEMESSEN (Testmodell E, 10.10.2026): Kegelstreifen mit 6 x 0 Linien wurden
    # sonst nicht geprueft und fielen erst beim Bau durch. Fuer alle Raster
    # (Kundenmodell Flaeche 1044, BSpline): 6 x 18 -> 22 x 51 Linien, weil Zellen
    # mit einem Zipfel im Gebiet ueber die Beschnittkante hinaus gemessen
    # werden, und trotzdem 0.109 mm Abweichung. Darum nur bei schmalen.
    if min(nx, ny) <= 2 and nx * ny <= 400:
        for fu_ in (0.1, 0.3, 0.5, 0.7, 0.9):
            for fv_ in (0.1, 0.3, 0.5, 0.7, 0.9):
                pu = gu[:-1] + fu_ * (gu[1:] - gu[:-1])
                pv = gv[:-1] + fv_ * (gv[1:] - gv[:-1])
                PU, PV = np.meshgrid(pu, pv, indexing="ij")
                maske = maske | _inside_np(PU.ravel(), PV.ravel(),
                                           k).reshape(nx, ny)

    if not maske.any():
        return 0.0, 0.0, 0.0

    l_min = max(1e-14, 1e-9 * k["scale"][0] * k["scale"][1])

    def werte(us, vs):
        P = np.empty((len(us), 3))
        N = np.zeros((len(us), 3))
        for t, (u, v) in enumerate(zip(us, vs)):
            p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
            ad.D1(float(u), float(v), p, du, dv)
            P[t] = (p.X(), p.Y(), p.Z())
            nv = du.Crossed(dv)
            l = nv.Magnitude()
            if l > l_min:
                N[t] = (nv.X() / l, nv.Y() / l, nv.Z() / l)
        return P, N
    kn = np.zeros((nx + 1, ny + 1), bool)
    kn[:-1, :-1] |= maske
    kn[1:, :-1] |= maske
    kn[1:, 1:] |= maske
    kn[:-1, 1:] |= maske
    PK = np.zeros((nx + 1, ny + 1, 3))
    NK = np.zeros((nx + 1, ny + 1, 3))
    ii, jj = np.nonzero(kn)
    P_, N_ = werte(gu[ii], gv[jj])
    PK[ii, jj], NK[ii, jj] = P_, N_
    d, a = float(deflection), float(angle)

    def pfeil(Q, NQ, A, B):
        M = 0.5 * (A + B)
        s_ = np.abs(np.einsum("ij,ij->i", Q - M, NQ))
        ohne = np.linalg.norm(NQ, axis=1) < 0.5
        s_[ohne] = np.linalg.norm((Q - M)[ohne], axis=1)
        return s_

    def knick(N1, N2):
        c = np.clip(np.einsum("ij,ij->i", N1, N2), -1.0, 1.0)
        w = np.arccos(c)
        w[(np.linalg.norm(N1, axis=1) < 0.5) | (np.linalg.norm(N2, axis=1) < 0.5)] = 0.0
        return w
    # Seiten laengs u: (i, j)-(i+1, j), gebraucht, wo eine Nachbarzelle zaehlt
    su = np.zeros((nx, ny + 1), bool)
    su[:, :-1] |= maske
    su[:, 1:] |= maske
    ii, jj = np.nonzero(su)
    Q, NQ = werte(cu[ii], gv[jj])
    fx = max(float(np.max(pfeil(Q, NQ, PK[ii, jj], PK[ii + 1, jj]))) / d,
             float(np.max(knick(NK[ii, jj], NK[ii + 1, jj]))) / a)
    sv = np.zeros((nx + 1, ny), bool)
    sv[:-1, :] |= maske
    sv[1:, :] |= maske
    ii, jj = np.nonzero(sv)
    Q, NQ = werte(gu[ii], cv[jj])
    fy = max(float(np.max(pfeil(Q, NQ, PK[ii, jj], PK[ii, jj + 1]))) / d,
             float(np.max(knick(NK[ii, jj], NK[ii, jj + 1]))) / a)
    # Diagonale: die kuerzere (so teilt `build` eine Zelle), Mitte in (u, v)
    ii, jj = np.nonzero(maske)
    Q, NQ = werte(cu[ii], cv[jj])
    p00, p10 = PK[ii, jj], PK[ii + 1, jj]
    p11, p01 = PK[ii + 1, jj + 1], PK[ii, jj + 1]
    erste = np.linalg.norm(p00 - p11, axis=1) <= np.linalg.norm(p10 - p01, axis=1)
    A = np.where(erste[:, None], p00, p10)
    B = np.where(erste[:, None], p11, p01)
    fd = float(np.max(pfeil(Q, NQ, A, B))) / d
    return fx, fy, fd


def _kreuzungen(o, a, b, werte, achse, delta, auf_stichprobe=True):
    """Kurvenparameter, an denen die Parameterkurve eines Vorkommens die
    Linien kreuzt: [(t, Linie)]. Bisektion je monotonem Stueck.

    `auf_stichprobe` (ab 1.47.5): auch Linien, die genau auf einer
    Stichprobe liegen (nicht an den Enden); bis 1.47.4 fielen sie durch den
    strengen Vergleich. GEMESSEN (10.10.2026): Die 63 gleichmaessigen
    u-Linien einer Kegelspitze lagen genau auf den Stichproben der Polkante
    (2 pi i / 64), gefunden wurden 3. Ein Polring auf halber Hoehe lag genau
    auf der Mitte der Kegelnaht; die Naht bekam keinen Knoten an der Linie,
    sondern ihren Mittelpunkt fuer BRepMesh, und das Netz riss (4 offene
    Kanten)."""
    def w(t):
        return _uv(o, t)[achse]
    ts = [a + (b - a) * i / 64.0 for i in range(65)]
    ws = [w(t) for t in ts]
    i = 0
    while i < len(ts) - 1 and len(ts) < 8192:
        if abs(ws[i + 1] - ws[i]) > delta / 8.0:
            tm = 0.5 * (ts[i] + ts[i + 1])
            ts.insert(i + 1, tm)
            ws.insert(i + 1, w(tm))
        else:
            i += 1
    out = []
    if auf_stichprobe:
        for i in range(1, len(ts) - 1):
            j = bisect.bisect_left(werte, ws[i])
            if j < len(werte) and werte[j] == ws[i]:
                out.append((ts[i], j))
    for i in range(len(ts) - 1):
        w0, w1 = ws[i], ws[i + 1]
        if w0 == w1:
            continue
        lo_w, hi_w = min(w0, w1), max(w0, w1)
        j0 = bisect.bisect_right(werte, lo_w)
        j1 = bisect.bisect_left(werte, hi_w)
        for kk in range(j0, j1):
            c = werte[kk]
            if not (lo_w < c < hi_w):
                continue
            lo, hi = ts[i], ts[i + 1]
            vz = 1.0 if w0 < w1 else -1.0
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if vz * (w(mid) - c) < 0.0:
                    lo = mid
                else:
                    hi = mid
            out.append((0.5 * (lo + hi), kk))
    return out


def _snaps(werte, lo, hi) -> List[float]:
    g = [lo] + list(werte) + [hi]
    return [LINE_SNAP * min(g[i + 1] - g[i], g[i + 2] - g[i + 1])
            for i in range(len(werte))]


def _pflicht(k, fest_ids):
    """Knoten fester Nachbarkanten als Pflichtstellen: laeuft die Kante
    eher laengs u, enden dort u-Linien (ihr u-Wert), sonst v-Linien."""
    su, sv = k["scale"]
    pu, pv = [], []
    for o in _occs(k):
        rec = o["rec"]
        if id(rec) not in fest_ids or not rec.get("params"):
            continue
        q = [_uv(o, t) for t in rec["params"]]
        for i, p in enumerate(q):
            nb = [q[j] for j in (i - 1, i + 1) if 0 <= j < len(q)]
            du = max(abs(x[0] - p[0]) for x in nb) * su if nb else 0.0
            dv = max(abs(x[1] - p[1]) for x in nb) * sv if nb else 0.0
            # laengs u: dort enden u-Linien; schraeg (bis Faktor 2): beide
            if du >= 0.5 * dv:
                pu.append(p[0])
            if dv >= 0.5 * du:
                pv.append(p[1])
    return pu, pv


def _laeuft(k, o):
    """Laeuft die Kante auf einer Parameterlinie? (Achse der Linien, die sie
    kreuzen, Anteil an der Ausdehnung in dieser Achse, von, bis) oder None.
    Achse 1: die Kante laeuft laengs v, v-Linien kreuzen sie."""
    su, sv = k["scale"]
    us = [p[0] for p in o["uv"]]
    vs = [p[1] for p in o["uv"]]
    du = (max(us) - min(us)) * su
    dv = (max(vs) - min(vs)) * sv
    if dv > KOPPEL_GERADE * du:
        spanne = k["vmax"] - k["vmin"]
        return (1, (max(vs) - min(vs)) / spanne if spanne > 0 else 0.0,
                min(vs), max(vs))
    if du > KOPPEL_GERADE * dv:
        spanne = k["umax"] - k["umin"]
        return (0, (max(us) - min(us)) / spanne if spanne > 0 else 0.0,
                min(us), max(us))
    return None


def _koppeln(cands, fest_ids, deflection, angle) -> None:
    """Zwei beschnittene Flaechen an einer gemeinsamen Kante, die in beiden
    auf einer Parameterlinie liegt (halbierte Rohre, geteilte Freiform-
    flaechen): Die Linien quer zur Kante werden gleich gelegt -- die der
    Flaeche mit mehr Linien dort, wenn die andere damit ihre Pruefung
    besteht. Sonst kreuzen beide Liniensaetze die Kante, und jede Zelle
    daran bekommt einen fremden Randpunkt. GEMESSEN (Kundenmodell, Feder aus zwei
    Halbrohren, 10.10.2026): 185 und 190 Linien laengs, 384 N-Gons und 399
    Dreiecke je Haelfte."""
    vorkommen: Dict[int, list] = {}
    for k in cands:
        if k.get("bad") or "us" not in k:
            continue
        for o in _occs(k):
            if id(o["rec"]) in fest_ids:
                continue
            vorkommen.setdefault(id(o["rec"]), []).append((k, o))
    paare = []
    for lst in vorkommen.values():
        if len(lst) != 2 or lst[0][0] is lst[1][0]:
            continue
        (ka, oa), (kb, ob) = lst
        la, lb = _laeuft(ka, oa), _laeuft(kb, ob)
        if la is None or lb is None or \
                min(la[1], lb[1]) < KOPPEL_ANTEIL:
            continue
        paare.append((min(la[1], lb[1]), ka, oa, la, kb, ob, lb))
    paare.sort(key=lambda x: -x[0])
    fest = set()

    def werte(k, achse):
        return k["us"] if achse == 0 else k["vs"]

    def im_bereich(k, l):
        return sum(1 for w in werte(k, l[0]) if l[2] < w < l[3])

    def uebertragen(m, om, lm, sk, osk, ls):
        """Linien des Meisters m an der Kante in die Flaeche sk."""
        wm = werte(m, lm[0])
        g = [m["umin"] if lm[0] == 0 else m["vmin"]] + list(wm) + \
            [m["umax"] if lm[0] == 0 else m["vmax"]]
        delta = max(min(b_ - a_ for a_, b_ in zip(g, g[1:])), 1e-12)
        ts = [t for t, _i in _kreuzungen(om, om["a2"], om["b2"], wm,
                                         lm[0], delta)]
        neu = [_uv(osk, t)[ls[0]] for t in ts]
        lo, hi = ls[2], ls[3]
        alt = werte(sk, ls[0])
        rand = 0.25 * (hi - lo) / max(1, len(neu) + 1)
        kombi = sorted(set(neu + [w for w in alt
                                  if w < lo - rand or w > hi + rand]))
        us_t = kombi if ls[0] == 0 else sk["us"]
        vs_t = sk["vs"] if ls[0] == 0 else kombi
        fx, fy, fd = _pruefen(sk, us_t, vs_t, deflection, angle)
        if max(fx, fy, fd) > 1.0:
            return False
        sk["us"], sk["vs"] = us_t, vs_t
        sk["snap_u"] = _snaps(us_t, sk["umin"], sk["umax"])
        sk["snap_v"] = _snaps(vs_t, sk["vmin"], sk["vmax"])
        return True
    for _a, ka, oa, la, kb, ob, lb in paare:
        a_fest, b_fest = (id(ka), la[0]) in fest, (id(kb), lb[0]) in fest
        if a_fest and b_fest:
            continue
        reihen = [(ka, oa, la, kb, ob, lb), (kb, ob, lb, ka, oa, la)]
        if b_fest or (not a_fest and im_bereich(kb, lb) > im_bereich(ka, la)):
            reihen.reverse()
        if a_fest or b_fest:
            reihen = reihen[:1]
        for m, om, lm, sk, osk, ls in reihen:
            try:
                if uebertragen(m, om, lm, sk, osk, ls):
                    fest.add((id(m), lm[0]))
                    fest.add((id(sk), ls[0]))
                    break
            except Exception:
                continue


def _pol_gerade(k) -> None:
    """Ab 1.47.5: Die Linien, die eine Polkante kreuzen, teilen sie in eine
    gerade Zahl Stuecke (Faecher am Pol), damit `pol_quads` je zwei zu einem
    Quad legen kann. Sonst kommt eine Linie dazu, mitten in die breiteste
    Luecke (feiner wird das Raster dadurch nur)."""
    for o in _occs(k):
        if not o["rec"].get("pol"):
            continue
        achse = o["pol_achse"]
        name = "us" if achse == 0 else "vs"
        werte = list(k[name])
        ws = [p[achse] for p in o["uv"]]
        lo, hi = min(ws), max(ws)
        innen = [w for w in werte if lo < w < hi]
        if len(innen) % 2 == 1:
            continue                            # gerade Zahl Stuecke
        g = [lo] + innen + [hi]
        i = max(range(len(g) - 1), key=lambda j: g[j + 1] - g[j])
        werte = sorted(werte + [0.5 * (g[i] + g[i + 1])])
        if len(werte) > MAX_LINES:
            return
        k[name] = werte
        if achse == 0:
            k["snap_u"] = _snaps(werte, k["umin"], k["umax"])
        else:
            k["snap_v"] = _snaps(werte, k["vmin"], k["vmax"])


#: Ab 1.47.5: Polring -- die Linie quer zu den Faechern, die dem Pol am
#: naechsten liegt, darf hoechstens so weit weg sein, dass die andere
#: Diagonale zweier Faecher (`pol_quads`) POL_RING mal die Deflection neben
#: der Flaeche liegt; sonst kommt eine Linie dazu (`_pol_ring`).
POL_RING = 0.7


def _pol_abw(ad, fest, ws, achse):
    """Groesster Abstand der Flaeche von den Sehnen ueber je zwei Faecher
    (Punkte auf den Linien `ws` bei `fest` in der anderen Richtung), laengs
    der Flaechennormale in der Mitte."""
    from .occ import cls
    gp_Pnt, gp_Vec = cls("gp", "gp_Pnt"), cls("gp", "gp_Vec")

    def uv(w):
        return (w, fest) if achse == 0 else (fest, w)
    ps = [_xyz(ad.Value(*uv(w))) for w in ws]
    worst = 0.0
    for i in range(len(ws) - 2):
        p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
        ad.D1(*uv(0.5 * (ws[i] + ws[i + 2])), p, du, dv)
        nv = du.Crossed(dv)
        l = nv.Magnitude()
        m = [0.5 * (ps[i][j] + ps[i + 2][j]) for j in range(3)]
        d = [p.X() - m[0], p.Y() - m[1], p.Z() - m[2]]
        if l > 1e-14:
            worst = max(worst, abs(d[0] * nv.X() + d[1] * nv.Y()
                                   + d[2] * nv.Z()) / l)
        else:
            worst = max(worst, math.sqrt(sum(x * x for x in d)))
    return worst


def _reichweite(k, w, achse, wp):
    """Wo trifft die Linie `w` (Achse `achse`) vom Pol (`wp` in der anderen
    Richtung) aus zuerst den Rand? Koordinate in der anderen Richtung oder
    None. Ueber den groben Umlauf (`_poly_uv`)."""
    b = 1 - achse
    best = None
    for poly in _poly_uv(k):
        n = len(poly)
        for i in range(n):
            p, q = poly[i], poly[(i + 1) % n]
            if (p[achse] - w) * (q[achse] - w) > 0.0 or p[achse] == q[achse]:
                continue
            t = (w - p[achse]) / (q[achse] - p[achse])
            x = p[b] + t * (q[b] - p[b])
            d = abs(x - wp)
            if d <= 1e-9 * (1.0 + abs(wp)):
                continue
            if best is None or d < abs(best - wp):
                best = x
    return best


def _pol_ring(k, deflection) -> None:
    """Ab 1.47.5: Polring. Je zwei Faecher am Pol werden ein Quad, wenn die
    andere Diagonale nah genug an der Flaeche liegt und das Quad konvex ist.
    Beides haengt an der Linie quer zu den Faechern, die dem Pol am
    naechsten liegt:

    * Gibt es eine, und liegt die andere Diagonale dort mehr als eine
      Deflection neben der Flaeche, kommt naeher am Pol eine Linie dazu
      (so weit weg wie moeglich, POL_RING mal die Deflection).
    * Gibt es keine, reichen die Faecher bis an den Rand. Sind dort mehr als
      ein Viertel der Paare nicht konvex oder zu weit von der Flaeche, kommt
      eine Linie dazu, hoechstens auf halbem Weg zum naechsten Randpunkt.
      GEMESSEN (Testmodell E, 10.10.2026): Kegel mit Spitze, vom Sechskant
      beschnitten -- der Rand biegt sich zwischen den Ecken zur Spitze hin,
      42 von 48 Paaren waren nicht konvex. Kegelspitze mit Querbohrung
      (selbst gebaut): kein Paar hielt die Toleranz."""
    from .occ import cls
    ad = k["surface"]
    grenze = POL_RING * float(deflection)
    for o in _occs(k):
        if not o["rec"].get("pol"):
            continue
        a = o["pol_achse"]                      # Linien dieser Achse: Faecher
        b = 1 - a                               # Linien dieser Achse: Ringe
        quer = "us" if a == 0 else "vs"
        ring = "vs" if b == 1 else "us"
        wp = o["uv"][0][b]
        ws_ = [p[a] for p in o["uv"]]
        lo, hi = min(ws_), max(ws_)
        g = [lo] + [w for w in k[quer] if lo < w < hi] + [hi]
        if len(g) < 3:
            continue
        b_lo = k["vmin"] if b == 1 else k["umin"]
        b_hi = k["vmax"] if b == 1 else k["umax"]
        oben = abs(wp - b_hi) <= abs(wp - b_lo)
        if oben:
            vorhanden = [w for w in k[ring] if w < wp]
            naechste = max(vorhanden) if vorhanden else None
        else:
            vorhanden = [w for w in k[ring] if w > wp]
            naechste = min(vorhanden) if vorhanden else None
        if naechste is not None:
            if _pol_abw(ad, naechste, g, a) <= grenze / POL_RING:
                continue
            x0 = naechste
        else:
            innen = g[1:-1]
            weit = [_reichweite(k, w, a, wp) for w in innen]
            if len(innen) < 3 or any(x is None for x in weit):
                continue

            def uv(w, x):
                return (w, x) if a == 0 else (x, w)
            pol = _xyz(ad.Value(*uv(innen[0], wp)))
            ps = [_xyz(ad.Value(*uv(w, x))) for w, x in zip(innen, weit)]
            schlecht = 0
            gp_Pnt, gp_Vec = cls("gp", "gp_Pnt"), cls("gp", "gp_Vec")
            for i in range(len(innen) - 2):
                q = [ps[i + 1], ps[i + 2], pol, ps[i]]
                if not _konvex_3d([0, 1, 2, 3], q):
                    schlecht += 1
                    continue
                p_, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
                ad.D1(*uv(0.5 * (innen[i] + innen[i + 2]),
                          0.5 * (weit[i] + weit[i + 2])), p_, du, dv)
                nv = du.Crossed(dv)
                l = nv.Magnitude()
                m = [0.5 * (ps[i][j] + ps[i + 2][j]) for j in range(3)]
                if l > 1e-14 and abs((p_.X() - m[0]) * nv.X()
                                     + (p_.Y() - m[1]) * nv.Y()
                                     + (p_.Z() - m[2]) * nv.Z()) / l \
                        > float(deflection):
                    schlecht += 1
            if schlecht * 4 <= len(innen) - 2:
                continue
            nah = min(weit, key=lambda x: abs(x - wp))
            x0 = 0.5 * (wp + nah)
            if _pol_abw(ad, x0, g, a) <= grenze:
                x1 = x0
                x0 = None
        if x0 is not None:
            x1 = wp                             # x0 zu weit, x1 der Pol
            for _ in range(30):
                xm = 0.5 * (x0 + x1)
                if _pol_abw(ad, xm, g, a) > grenze:
                    x0 = xm
                else:
                    x1 = xm
        if abs(x1 - wp) <= 1e-6 * abs(b_hi - b_lo):
            continue
        werte = sorted(list(k[ring]) + [x1])
        if len(werte) > MAX_LINES:
            continue
        k[ring] = werte
        if ring == "us":
            k["snap_u"] = _snaps(werte, k["umin"], k["umax"])
        else:
            k["snap_v"] = _snaps(werte, k["vmin"], k["vmax"])


def lines(cands, fest_ids, deflection, angle, zusatz: bool = True) -> None:
    """Linien jeder Flaeche und ihre Kreuzungen mit den Kanten
    (`o["kreuz"]`, Kurvenparameter). Die Kreuzungen auf Kanten, die eine
    andere Flaeche teilt (Trimmkanten getrimmter Zylinder), stehen zusaetzlich
    in `rec["zusatz"]`. `fest_ids`: Kanten, deren Teilung schon feststeht
    (Pflichtstellen fuer die Linien). Flaechen, bei denen etwas nicht passt,
    bekommen `bad`."""
    for k in cands:
        if k.get("bad"):
            continue
        try:
            pu, pv = _pflicht(k, fest_ids)
            fu = fv = 1.0
            for _runde in range(RUNDEN):
                us_ = _linien_werte(k, 0, fu, deflection, angle, pu)
                vs_ = _linien_werte(k, 1, fv, deflection, angle, pv)
                fx, fy, fd = _pruefen(k, us_, vs_, deflection, angle)
                if fx <= 1.0 and fy <= 1.0 and fd <= 1.0:
                    break
                # Pfeil waechst mit dem Quadrat der Zellgroesse: Wurzel,
                # mit wenig Zugabe (sonst schiesst die Zahl ueber das Ziel).
                # Die Diagonale haengt an beiden Richtungen.
                gu = max(fx, fd)
                gv = max(fy, fd)
                if gu > 1.0:
                    fu *= max(1.08, 1.03 * math.sqrt(gu))
                if gv > 1.0:
                    fv *= max(1.08, 1.03 * math.sqrt(gv))
            else:
                raise ClipError("Raster zu grob")
            k["us"], k["vs"] = us_, vs_
            k["snap_u"] = _snaps(us_, k["umin"], k["umax"])
            k["snap_v"] = _snaps(vs_, k["vmin"], k["vmax"])
        except Exception as exc:
            k["bad"] = "Raster: %s" % exc
            continue
    if KOPPELN:
        _koppeln(cands, fest_ids, deflection, angle)
    if POL_QUADS:
        for k in cands:
            if not k.get("bad"):
                _pol_gerade(k)
                try:
                    _pol_ring(k, deflection)
                except Exception:
                    pass
    for k in cands:
        if k.get("bad"):
            continue
        try:
            for o in _occs(k):
                if id(o["rec"]) in fest_ids:
                    o["kreuz"] = []
                    continue
                kr = []
                for achse, werte in ((0, k["us"]), (1, k["vs"])):
                    if not werte:
                        continue
                    g = [k["umin"] if achse == 0 else k["vmin"]] + \
                        list(werte) + [k["umax"] if achse == 0 else k["vmax"]]
                    delta = min(b - a for a, b in zip(g, g[1:]))
                    kr += _kreuzungen(o, o["a2"], o["b2"], werte,
                                      achse, max(delta, 1e-12))
                o["kreuz"] = [t for t, _i in kr]
        except Exception as exc:
            k["bad"] = "Kreuzungen: %s" % exc
            continue
    if not zusatz:
        return
    for k in cands:
        if k.get("bad"):
            continue
        for o in _occs(k):
            if o.get("kreuz") and not o["rec"].get("pol"):
                rec = o["rec"]
                rec.setdefault("zusatz", []).extend(o["kreuz"])
    # Fuer Nachbarn, die selbst teilen (Seiten vierseitiger Flaechen,
    # step2.patch): die Kreuzungen als Pflichtstellen, zusammengefasst wie
    # in `params`, und daraus eine Mindestzahl Segmente.
    from . import trim as T
    for k in cands:
        if k.get("bad"):
            continue
        for o in _occs(k):
            rec = o["rec"]
            if not rec.get("zusatz") or "clip_ts" in rec:
                continue
            a, b = rec["a"], rec["b"]
            lo, hi = min(a, b), max(a, b)
            span = hi - lo
            c = rec["curve"]

            def weit(s_, t_):
                x, y = _xyz(c.Value(s_)), _xyz(c.Value(t_))
                return math.sqrt(sum((x[i] - y[i]) ** 2 for i in range(3)))
            zus = [lo]
            for t in sorted(rec["zusatz"]):
                if min(t - lo, hi - t) <= 1e-9 * span:
                    continue
                if weit(zus[-1], t) > T.MERGE_FRACTION * deflection:
                    zus.append(t)
            if len(zus) > 1 and weit(zus[-1], hi) <= \
                    T.MERGE_FRACTION * deflection:
                zus.pop()
            rec["clip_ts"] = zus[1:]
            rec["clip_min"] = len(zus)


def params(cands, fest_ids, deflection, angle) -> None:
    """Teilung der freien Kanten (`rec["params"]`, nach `lines` und dem
    Teilen der Trimmkanten): Enden und alle Kreuzungen, dann verfeinert
    auf die Toleranz. Kanten in `fest_ids` behalten ihre Teilung."""
    from . import trim as T
    kanten: Dict[int, tuple] = {}
    for k in cands:
        if k.get("bad"):
            continue
        for o in _occs(k):
            if id(o["rec"]) in fest_ids:
                continue
            kanten.setdefault(id(o["rec"]), (o["rec"], []))[1].append((k, o))
    for rec, vorkommen in kanten.values():
        brauchbar = [(k, o) for k, o in vorkommen if not k.get("bad")]
        if not brauchbar:
            continue
        if rec.get("pol"):
            # Polkante (ab 1.47.5): Enden und die Kreuzungen der Linien; im
            # Raum alle derselbe Punkt, getrennt wird nach dem Parameter.
            a, b = min(rec["a"], rec["b"]), max(rec["a"], rec["b"])
            span = b - a
            ts = [a]
            for t in sorted(t for _k, o in brauchbar for t in o.get("kreuz", ())):
                if t - ts[-1] > 1e-9 * span and b - t > 1e-9 * span:
                    ts.append(t)
            ts.append(b)
            rec["params"] = ts
            rec["clip"] = True
            continue
        try:
            a, b = rec["a"], rec["b"]
            span = abs(b - a)
            c = rec["curve"]
            ts = sorted({t for _k, o in brauchbar for t in o.get("kreuz", ())
                         if min(abs(t - a), abs(t - b)) > 1e-9 * span})

            def weit(s_, t_):
                x, y = _xyz(c.Value(s_)), _xyz(c.Value(t_))
                return math.sqrt(sum((x[i] - y[i]) ** 2 for i in range(3)))
            # Kreuzungen naeher als MERGE_FRACTION * Deflection: eine
            zus = [a]
            for t in ts:
                if weit(zus[-1], t) > T.MERGE_FRACTION * deflection:
                    zus.append(t)
            if len(zus) > 1 and weit(zus[-1], b) <= \
                    T.MERGE_FRACTION * deflection:
                zus.pop()
            zus.append(b)
            ts = T._refine(rec, zus, T.TRIM_DEFLECTION * deflection,
                           T.TRIM_ANGLE * angle)
            if rec.get("clip_naht") and len(ts) == 2:
                # GEMESSEN (Kundenmodell, 10.10.2026, pythonOCC 7.9 auf dem Mac):
                # Zwei Kegelstreifen ohne v-Linien (Naht mit nur zwei
                # Punkten) wurden von BRepMesh neu vernetzt. Der Mittelpunkt
                # steht nur im Netz fuer BRepMesh, nicht in den Polygonen
                # (siehe `build`).
                ts = [ts[0], 0.5 * (ts[0] + ts[1]), ts[1]]
                rec["clip_naht_mitte"] = ts[1]
            for x, y in zip(ts, ts[1:]):
                if not y > x:
                    raise ClipError("Teilung nicht steigend")
            rec["params"] = ts
            rec["clip"] = True
        except Exception as exc:
            rec["params"] = None
            for k, _o in vorkommen:
                k["bad"] = "Teilung: %s" % exc


def _darf(ad, grenze):
    """Rueckruf fuer `zerlege`: Liegen die Seiten und Diagonalen des
    Rechtecks (u0..u1, v0..v1) hoechstens `grenze` von der Flaeche? Dann
    darf eine kleine Zelle auch ueber MERGE_SPAN hinaus zusammengelegt
    werden. GEMESSEN (10.10.2026): Mit der festen Grenze allein blieben am
    Kundenteil Ecken- und Randzellen einzeln, wo die Flaeche flach genug
    war (Kundenmodell: 72 statt 24 Dreiecke im N-Gon-Modus). Die
    Pruefung allein (ohne MERGE_SPAN) war zu streng: Testmodell C 771
    statt 550 Dreiecke."""
    from .occ import cls
    gp_Pnt, gp_Vec = cls("gp", "gp_Pnt"), cls("gp", "gp_Vec")
    cache = {}

    def wert(u, v):
        key = (u, v)
        r = cache.get(key)
        if r is None:
            r = _xyz(ad.Value(u, v))
            cache[key] = r
        return r

    def pfeil(a, b):
        p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
        mu, mv = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
        ad.D1(mu, mv, p, du, dv)
        pa, pb = wert(*a), wert(*b)
        m = [p.X() - 0.5 * (pa[0] + pb[0]), p.Y() - 0.5 * (pa[1] + pb[1]),
             p.Z() - 0.5 * (pa[2] + pb[2])]
        nv = du.Crossed(dv)
        l = nv.Magnitude()
        if l <= 1e-14:
            return math.sqrt(sum(x * x for x in m))
        return abs(m[0] * nv.X() + m[1] * nv.Y() + m[2] * nv.Z()) / l

    def darf(u0, u1, v0, v1):
        c = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
        try:
            return all(pfeil(c[i], c[j]) <= grenze for i, j in
                       ((0, 1), (3, 2), (0, 3), (1, 2), (0, 2), (1, 3)))
        except Exception:
            return False
    return darf


def _quad_faecher(rot, xy):
    """Faechersicheres N-Gon (Faecherecke vorn) als Faecher aus Quads:
    (0, 1, 2, 3), (0, 3, 4, 5) ... und bei ungerader Eckenzahl ein Dreieck.
    None, wenn ein Quad nicht deutlich konvex ist. GEMESSEN (Kissen mit
    Loch, 10.10.2026): Das Zusammenlegen der Faecherdreiecke liess je
    Randzelle im Mittel zwei Dreiecke uebrig."""
    from . import trim as T
    n = len(rot)
    out = []
    i = 1
    while i + 2 < n:
        q = [rot[0], rot[i], rot[i + 1], rot[i + 2]]
        pts = [xy[x] for x in q]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        eps = 1e-6 * ((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2)
        if any(T._cross(pts[k - 1], pts[k], pts[(k + 1) % 4]) <= eps
               for k in range(4)):
            return None
        out.append(q)
        i += 2
    if i + 1 < n:
        out.append([rot[0], rot[i], rot[i + 1]])
    return out


def _max_abw(ps3, uvs, tris, ad, rand, pole=None) -> float:
    """Wie `abweichung`, ohne Grenze: groesster Abstand (Schwerpunkte und
    innere Kanten) fuer einige Dreiecke. Dreiecke mit zwei Knoten desselben
    Pols (`pole`, ab 1.47.5) haben im Raum keine Flaeche und zaehlen nicht."""
    from .occ import cls
    gp_Pnt, gp_Vec = cls("gp", "gp_Pnt"), cls("gp", "gp_Vec")
    worst = 0.0
    for a, b, c in tris:
        if pole and any(x in pole and y in pole and pole[x] == pole[y]
                        for x, y in ((a, b), (b, c), (c, a))):
            continue
        pa, pb, pc = ps3[a], ps3[b], ps3[c]
        u = (uvs[a][0] + uvs[b][0] + uvs[c][0]) / 3.0
        v = (uvs[a][1] + uvs[b][1] + uvs[c][1]) / 3.0
        q = _xyz(ad.Value(u, v))
        d1 = [pb[i] - pa[i] for i in range(3)]
        d2 = [pc[i] - pa[i] for i in range(3)]
        nq = (d1[1] * d2[2] - d1[2] * d2[1], d1[2] * d2[0] - d1[0] * d2[2],
              d1[0] * d2[1] - d1[1] * d2[0])
        ln = math.sqrt(sum(x * x for x in nq))
        if ln > 0.0:
            worst = max(worst, abs(sum((q[i] - pa[i]) * nq[i]
                                       for i in range(3))) / ln)
        for x, y in ((a, b), (b, c), (c, a)):
            if (min(x, y), max(x, y)) in rand:
                continue
            p, du, dv_ = gp_Pnt(), gp_Vec(), gp_Vec()
            ad.D1(0.5 * (uvs[x][0] + uvs[y][0]), 0.5 * (uvs[x][1] + uvs[y][1]),
                  p, du, dv_)
            nv = du.Crossed(dv_)
            l = nv.Magnitude()
            if l <= 1e-14:
                continue
            m = [0.5 * (ps3[x][i] + ps3[y][i]) for i in range(3)]
            worst = max(worst, abs((p.X() - m[0]) * nv.X()
                                   + (p.Y() - m[1]) * nv.Y()
                                   + (p.Z() - m[2]) * nv.Z()) / l)
    return worst


def _pol_pruefer(ad, ps3, uvs, pole, achsen, grenze):
    """Pruefung fuer `pol_quads` (ab 1.47.5): Liegt die andere Diagonale
    x1-y2 des Quads (y1, y2, Pol, x1) hoechstens `grenze` neben der Flaeche
    (Dreiecke (x1, y1, y2) und (x1, y2, Pol), Schwerpunkt und Kante x1-y2)?
    Der Pol ist in (u, v) eine Linie; fuer das Dreieck mit dem Pol gilt die
    Stelle auf ihr gegenueber der Mitte von x1 und y2 (`achsen`: Pol ->
    Richtung der Polkante, 0 laengs u)."""
    def pruefe(q):
        y1, y2, p_, x1 = q
        d = _max_abw(ps3, uvs, [(x1, y1, y2)], ad, set())
        if d > grenze:
            return False
        ax = achsen.get(pole[p_], 0)
        m = 0.5 * (uvs[x1][ax] + uvs[y2][ax])
        up = (m, uvs[p_][1]) if ax == 0 else (uvs[p_][0], m)
        u = (uvs[x1][0] + uvs[y2][0] + up[0]) / 3.0
        v = (uvs[x1][1] + uvs[y2][1] + up[1]) / 3.0
        pa, pb, pc = ps3[x1], ps3[y2], ps3[p_]
        d1 = [pb[i] - pa[i] for i in range(3)]
        d2 = [pc[i] - pa[i] for i in range(3)]
        nq = (d1[1] * d2[2] - d1[2] * d2[1], d1[2] * d2[0] - d1[0] * d2[2],
              d1[0] * d2[1] - d1[1] * d2[0])
        ln = math.sqrt(sum(x * x for x in nq))
        if ln <= 0.0:
            return False
        qq = _xyz(ad.Value(u, v))
        return abs(sum((qq[i] - pa[i]) * nq[i] for i in range(3))) / ln <= grenze
    return pruefe


#: Ab 1.48.2: Ist eine Randzelle von ihrem Mittelpunkt aus nicht
#: sternfoermig, wird der Stern um die Mitte ihres Kerns gelegt (der Teil
#: der Zelle, von dem aus jeder Randpunkt zu sehen ist). GEMESSEN
#: (Kundenteil Kundenmodell, 12.10.2026): die linke Kuppelhaelfte hatte
#: eine Zelle mit 12 Knoten (11 am Rand), Sehne 11,8 mm lang, 0,157 mm neben
#: der Flaeche (Grenze 0,15) -- die Flaeche fiel an BRepMesh, die rechte
#: Haelfte nicht.
STERN_KERN = True


def _kern(pts, eps):
    """Kern eines Polygons (Punkte gegen den Uhrzeiger): Schnitt der linken
    Halbebenen aller Kanten, als Polygon; [] wenn leer."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    k = [(min(xs), min(ys)), (max(xs), min(ys)), (max(xs), max(ys)),
         (min(xs), max(ys))]
    n = len(pts)
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        dx, dy = b[0] - a[0], b[1] - a[1]

        def seite(p):
            return dx * (p[1] - a[1]) - dy * (p[0] - a[0])
        neu = []
        for j in range(len(k)):
            p, q = k[j], k[(j + 1) % len(k)]
            sp_, sq = seite(p), seite(q)
            if sp_ >= eps:
                neu.append(p)
            if (sp_ >= eps) != (sq >= eps):
                t = (eps - sp_) / (sq - sp_)
                neu.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
        k = neu
        if len(k) < 3:
            return []
    return k


def _schwerpunkt(pts):
    a = cx = cy = 0.0
    n = len(pts)
    for i in range(n):
        (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % n]
        w = x0 * y1 - x1 * y0
        a += w
        cx += (x0 + x1) * w
        cy += (y0 + y1) * w
    if abs(a) <= 1e-300:
        return None
    return (cx / (3.0 * a), cy / (3.0 * a))


def _stern(umriss, xy, uvs, neu_id, scale):
    """Zelle als Stern um ihren Mittelpunkt (in (u, v)): Dreiecke und
    Quads (Mitte, v_i, v_i+1, v_i+2), wo konvex. Ist die Zelle von der
    Mitte aus nicht sternfoermig, um die Mitte ihres Kerns (`STERN_KERN`);
    None, wenn es auch das nicht gibt."""
    from . import trim as T
    n = len(umriss)
    cu = sum(uvs[x][0] for x in umriss) / n
    cv = sum(uvs[x][1] for x in umriss) / n
    c = (cu * scale[0], cv * scale[1])
    xs = [xy[x][0] for x in umriss]
    ys = [xy[x][1] for x in umriss]
    eps = 1e-9 * ((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2)

    def stern_von(c):
        return all(T._cross(c, xy[umriss[i]], xy[umriss[(i + 1) % n]]) > eps
                   for i in range(n))
    if not stern_von(c):
        if not STERN_KERN:
            return None
        pts = [xy[x] for x in umriss]
        breite = max(max(xs) - min(xs), max(ys) - min(ys))
        kern = _kern(pts, 1e-6 * breite * breite)
        c = _schwerpunkt(kern) if len(kern) >= 3 else None
        if c is None or not stern_von(c):
            return None
        cu, cv = c[0] / scale[0], c[1] / scale[1]
    tris = [(neu_id, umriss[i], umriss[(i + 1) % n]) for i in range(n)]
    quads = []
    i = 0
    while i < n:
        if i + 1 < n:
            a_, b_, c_ = umriss[i], umriss[i + 1], umriss[(i + 2) % n]
            pts = [c, xy[a_], xy[b_], xy[c_]]
            if all(T._cross(pts[k - 1], pts[k], pts[(k + 1) % 4]) > eps
                   for k in range(4)):
                quads.append([neu_id, a_, b_, c_])
                i += 2
                continue
        quads.append([neu_id, umriss[i], umriss[(i + 1) % n]])
        i += 1
    return tris, quads, (cu, cv)


def _anteile(kette, xy, c, zyklisch):
    """Lage der Punkte einer Kette als Anteil 0..1: nach dem Winkel um c
    (gegen den Uhrzeiger, streng steigend; zyklisch: genau einmal herum,
    ab dem ersten Punkt) oder, wenn das nicht geht und die Kette offen ist,
    nach der Laenge. None, wenn beides nicht geht."""
    zwei_pi = 2.0 * math.pi
    ws = [math.atan2(xy[p][1] - c[1], xy[p][0] - c[0]) for p in kette]
    out = [0.0]
    n = len(ws) + (1 if zyklisch else 0)
    for i in range(1, n):
        d = (ws[i % len(ws)] - ws[i - 1] + math.pi) % zwei_pi - math.pi
        if d <= 1e-9:
            out = None
            break
        out.append(out[-1] + d / zwei_pi)
    if out is not None:
        if zyklisch:
            if abs(out.pop() - 1.0) > 1e-6:
                return None
            return out
        if out[-1] <= 0.0:
            return None
        return [x / out[-1] for x in out]
    if zyklisch:
        return None
    s_ = [0.0]
    for p, q in zip(kette, kette[1:]):
        s_.append(s_[-1] + math.hypot(xy[q][0] - xy[p][0],
                                      xy[q][1] - xy[p][1]))
    if s_[-1] <= 0.0:
        return None
    return [x / s_[-1] for x in s_]


def _reissverschluss_kurz(unten, oben, pts):
    """Polygone zwischen zwei Ketten von Knoten (gleiche Laufrichtung, das
    Gebiet links von `unten`, gemeinsamer Anfang und gemeinsames Ende als
    Querkanten): der Weg mit der kleinsten Summe der Querkanten, bei dem
    kein Dreieck umklappt (dynamische Programmierung ueber alle Paare);
    zwei verschiedene Schritte nacheinander werden ein Quad, wenn es konvex
    ist. Sind alle Dreiecke positiv und der Rand ist der Zellrand, ueberdeckt
    das Netz die Zelle genau einmal. None, wenn es keinen Weg gibt.

    (Der Reissverschluss nach Anteilen, step2.streifen, faechert an duennen
    Umrissen von einer Ecke aus bis hinter das Loch, und ein gieriges
    Vorruecken bleibt an nicht sternfoermigen Umrissen haengen: GEMESSEN am
    Kundenteil Kundenmodell, 10.10.2026, 8 von 38 Zellen mit Loch.)"""
    def fl(a_, b_, c_):
        pa, pb, pc = pts[a_], pts[b_], pts[c_]
        return (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * \
            (pc[0] - pa[0])

    def weit(a_, b_):
        return math.hypot(pts[a_][0] - pts[b_][0], pts[a_][1] - pts[b_][1])
    nb, nt = len(unten), len(oben)
    if nb * nt > RING_DP_MAX:
        return None
    inf = float("inf")
    # Zustand (i, j, letzter Schritt); zwei gleiche Schritte nacheinander
    # kosten RING_GLEICH mal die Querkante mehr (sie ergeben Dreiecke)
    kosten = {(0, 0, ""): 0.0}
    woher: Dict[Tuple[int, int, str], Tuple[int, int, str]] = {}
    for i in range(nb):
        for j in range(nt):
            for letzt in ("", "u", "o"):
                k_ = kosten.get((i, j, letzt))
                if k_ is None:
                    continue
                for art in ("u", "o"):
                    if art == "u":
                        if i + 1 >= nb or \
                                fl(unten[i], unten[i + 1], oben[j]) <= 0.0:
                            continue
                        ziel_ = (i + 1, j, "u")
                        w = weit(unten[i + 1], oben[j])
                    else:
                        if j + 1 >= nt or \
                                fl(unten[i], oben[j + 1], oben[j]) <= 0.0:
                            continue
                        ziel_ = (i, j + 1, "o")
                        w = weit(unten[i], oben[j + 1])
                    n_ = k_ + w * (1.0 + (RING_GLEICH if art == letzt
                                          else 0.0))
                    if n_ < kosten.get(ziel_, inf):
                        kosten[ziel_] = n_
                        woher[ziel_] = (i, j, letzt)
    enden = [z for z in ((nb - 1, nt - 1, "u"), (nb - 1, nt - 1, "o"))
             if z in kosten]
    if not enden:
        return None
    z = min(enden, key=lambda z_: kosten[z_])
    schritte = []
    while z[0] > 0 or z[1] > 0:
        v = woher[z]
        schritte.append((z[2], v[0], v[1]))
        z = v
    schritte.reverse()
    out: List[Tuple[int, ...]] = []
    k = 0
    while k < len(schritte):
        art, i, j = schritte[k]
        if k + 1 < len(schritte) and schritte[k + 1][0] != art:
            q = (unten[i], unten[i + 1], oben[j + 1], oben[j])
            if len(set(q)) == 4 and all(fl(q[x - 1], q[x], q[(x + 1) % 4]) > 0.0
                                        for x in range(4)):
                out.append(q)
                k += 2
                continue
        if art == "u":
            out.append((unten[i], unten[i + 1], oben[j]))
        else:
            out.append((unten[i], oben[j + 1], oben[j]))
        k += 1
    return out


def _zug_pruefen(loops, pts):
    """Polygone eines Reissverschlusses: nicht konvexe Quads als zwei
    Dreiecke (an der Diagonale, die geht); None, wenn ein Dreieck
    umklappt."""
    def fl(a_, b_, c_):
        pa, pb, pc = pts[a_], pts[b_], pts[c_]
        return (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * \
            (pc[0] - pa[0])
    out: List[Tuple[int, ...]] = []
    for l in loops:
        if len(l) == 3:
            if fl(*l) <= 0.0:
                return None
            out.append(tuple(l))
            continue
        if all(fl(l[x - 1], l[x], l[(x + 1) % 4]) > 0.0 for x in range(4)):
            out.append(tuple(l))
            continue
        for a_, b_, c_, d_ in ((0, 1, 2, 3), (1, 2, 3, 0)):
            t1, t2 = (l[a_], l[b_], l[c_]), (l[a_], l[c_], l[d_])
            if fl(*t1) > 0.0 and fl(*t2) > 0.0:
                out += [t1, t2]
                break
        else:
            return None
    return out


def _ohren(kette, pts, c, richtung, alle):
    """Schneidet von einer geschlossenen Kette (Gebiet links) Ohren ab, bis
    sie um c monoton laeuft (richtung +1: gegen den Uhrzeiger, -1: mit
    ihm). Ein Ohr ist eine konvexe Ecke, in deren Dreieck kein anderer
    Knoten aus `alle` liegt. Rueckgabe (Kette, Dreiecke) oder None.

    GEMESSEN (Kundenteil Kundenmodell, 10.10.2026): Bei 6 von 7
    Zellen, deren Ring keinen Weg fand, lief der Umriss von der Lochmitte aus
    gesehen stellenweise rueckwaerts (bis 14 Kanten) -- dort sieht kein
    Lochknoten den Umriss, und ein Reissverschluss allein geht nicht."""
    k = list(kette)
    tris: List[Tuple[int, int, int]] = []

    def w(p):
        return math.atan2(pts[p][1] - c[1], pts[p][0] - c[0])

    def fl(a_, b_, c_):
        pa, pb, pc = pts[a_], pts[b_], pts[c_]
        return (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * \
            (pc[0] - pa[0])

    def frei(a_, b_, c_):
        for q in alle:
            if q in (a_, b_, c_):
                continue
            if fl(a_, b_, q) >= 0.0 and fl(b_, c_, q) >= 0.0 and \
                    fl(c_, a_, q) >= 0.0:
                return False
        return True
    for _runde in range(len(kette)):
        n = len(k)
        if n < 3:
            return None
        ws = [w(p) for p in k]
        rueck = [i for i in range(n)
                 if richtung * ((ws[(i + 1) % n] - ws[i] + math.pi) %
                                (2.0 * math.pi) - math.pi) <= 1e-9]
        if not rueck:
            return k, tris
        schnitt = None
        for i in rueck:
            for v in (i, (i + 1) % n):
                a_, b_, c_ = k[v - 1], k[v], k[(v + 1) % n]
                if fl(a_, b_, c_) > 0.0 and frei(a_, b_, c_):
                    schnitt = v
                    break
            if schnitt is not None:
                break
        if schnitt is None:
            return None
        tris.append((k[schnitt - 1], k[schnitt], k[(schnitt + 1) % n]))
        del k[schnitt]
    return None


def _ring(umriss, loch, xy, zentrum=None):
    """Ring aus Quads um ein Loch in einer Zelle (O-Grid): eine Lage Quads
    laengs des Lochs (neue Knoten, um etwa eine Teilung nach aussen
    versetzt), dann ein Reissverschluss bis zum Umriss -- nach dem Winkel
    um die Lochmitte, wenn dabei nichts umklappt, sonst nach der kuerzeren
    Querkante (`_reissverschluss_kurz`).

    Ohne `zentrum`: `loch` ist ein ganzes Loch in der Zelle (im
    Uhrzeigersinn, `umriss` gegen ihn). Mit `zentrum` (Lochmitte): `loch`
    ist ein Bogen des Lochs, der im Umriss liegt (eine Linie kreuzt das
    Loch); seine Enden bleiben, wo sie sind (auf den Linien).

    Rueckgabe (Dreiecke, Polygone, neue Knoten {-1: (x, y), -2: ...}) oder
    None, wenn etwas umklappt oder nicht passt.

    GEMESSEN (Kundenteil Kundenmodell, 10.10.2026): 12 Torusflaechen
    mit je einem Loch und ohne Linien (eine Zelle, Umriss 42 bis 72 Punkte,
    Loch 43 bis 55) ergaben per Ohrenschneiden je rund 100 Dreiecke und 50
    bis 56 Polygone -- Sterne um die Loecher. Selbst gebaute
    Torusscheibe mit Bohrung, eine Linie durch das Loch: zwei halbe Ringe,
    je ein Faecher."""
    geschlossen = zentrum is None
    m = len(loch)
    if m < 3 or len(umriss) < (3 if geschlossen else m + 1):
        return None

    def fl_poly(kette, pts):
        return 0.5 * sum(pts[kette[i - 1]][0] * pts[kette[i]][1] -
                         pts[kette[i]][0] * pts[kette[i - 1]][1]
                         for i in range(len(kette)))
    if geschlossen:
        a_loch = fl_poly(loch, xy)
        if a_loch >= 0.0:
            return None
        # Schwerpunkt des Lochs
        cx = cy = 0.0
        for i in range(m):
            (x0, y0), (x1, y1) = xy[loch[i - 1]], xy[loch[i]]
            w = x0 * y1 - x1 * y0
            cx += (x0 + x1) * w
            cy += (y0 + y1) * w
        c = (cx / (6.0 * a_loch), cy / (6.0 * a_loch))
        rest = list(umriss)
        rest_seg = [(umriss[i - 1], umriss[i]) for i in range(len(umriss))]
        bogen_seg = range(m)
    else:
        a_loch = 0.0
        c = zentrum
        pos = umriss.index(loch[0]) if loch[0] in umriss else -1
        rot = list(umriss[pos:]) + list(umriss[:pos])
        if pos < 0 or rot[:m] != list(loch):
            return None
        rest = rot[m:]                       # vom Bogenende zum Bogenanfang
        # ohne die beiden Linien an den Bogenenden (sie laufen vom Loch weg;
        # ob die Lage sie kreuzt, zeigt die Pruefung unten)
        rest_seg = list(zip(rest, rest[1:]))
        bogen_seg = range(1, m)
    duenn = len(rest) < RING_DICHTE * m
    if duenn and geschlossen:
        return None
    teilung = sum(math.hypot(xy[loch[i]][0] - xy[loch[i - 1]][0],
                             xy[loch[i]][1] - xy[loch[i - 1]][1])
                  for i in bogen_seg) / len(bogen_seg)
    if teilung <= 0.0:
        return None

    def abstand(p, a_, b_):
        ax, ay = xy[a_]
        bx, by = xy[b_]
        dx, dy = bx - ax, by - ay
        ll = dx * dx + dy * dy
        t = 0.0 if ll <= 0 else max(0.0, min(1.0, ((p[0] - ax) * dx +
                                                   (p[1] - ay) * dy) / ll))
        return math.hypot(p[0] - ax - t * dx, p[1] - ay - t * dy)
    innere = range(m) if geschlossen else range(1, m - 1)
    frei = min((abstand(xy[loch[i]], a_, b_) for i in innere
                for a_, b_ in rest_seg), default=0.0)
    d = min(RING_BREITE * frei, teilung)
    if d < RING_MIN * teilung or duenn:
        # duenner Rest an einem Bogen: nur der Reissverschluss, der den
        # Bogen auf die Ecken verteilt statt ihn von einer aus zu faechern
        d = 0.0
    r_ = _ring_lage(umriss, loch, xy, c, rest, geschlossen, bogen_seg,
                    innere, d, teilung, a_loch)
    if r_ is None and d > 0.0:
        r_ = _ring_lage(umriss, loch, xy, c, rest, geschlossen, bogen_seg,
                        innere, 0.0, teilung, a_loch)
    return r_


def _ring_lage(umriss, loch, xy, c, rest, geschlossen, bogen_seg, innere, d,
               teilung, a_loch):
    """`_ring` mit einer Lage im Abstand d (0: ohne Lage)."""
    from .streifen import reissverschluss
    m = len(loch)

    def fl(a_, b_, c_, pts):
        pa, pb, pc = pts[a_], pts[b_], pts[c_]
        return (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * \
            (pc[0] - pa[0])

    def fl_poly(kette, pts):
        return 0.5 * sum(pts[kette[i - 1]][0] * pts[kette[i]][1] -
                         pts[kette[i]][0] * pts[kette[i - 1]][1]
                         for i in range(len(kette)))
    pts = dict(xy)
    neue: Dict[int, Tuple[float, float]] = {}
    lage = list(loch)
    if d > 0.0:
        for i in innere:
            p, vor, nach = xy[loch[i]], xy[loch[i - 1]], xy[loch[(i + 1) % m]]
            tx, ty = nach[0] - vor[0], nach[1] - vor[1]
            ll = math.hypot(tx, ty)
            if ll <= 0.0:
                return None
            # Loch im Uhrzeigersinn: aussen liegt links
            q = (p[0] - d * ty / ll, p[1] + d * tx / ll)
            nid = -1 - len(neue)
            neue[nid] = q
            pts[nid] = q
            lage[i] = nid
    loops: List[Tuple[int, ...]] = []
    if neue:
        for i in bogen_seg:
            l_ = []
            for x in (loch[i - 1], loch[i], lage[i], lage[i - 1]):
                if x not in l_:
                    l_.append(x)
            loops.append(tuple(l_))
    # Reissverschluss Rest gegen die Lage (beide gegen den Uhrzeigersinn),
    # nach dem Winkel und nach der kuerzesten Summe der Querkanten; der mit
    # weniger Dreiecken gewinnt
    innen = list(reversed(lage))
    zuege = []
    ohren: List[Tuple[int, ...]] = []
    if geschlossen:
        # nicht monoton um die Lochmitte: Ohren abschneiden (`_ohren`)
        alle = set(rest) | set(lage)
        g_a = _ohren(rest, pts, c, 1, alle)
        g_i = _ohren(lage, pts, c, -1, alle)
        if g_a is not None and g_i is not None and (g_a[1] or g_i[1]):
            rest = g_a[0]
            innen = list(reversed(g_i[0]))
            ohren = [tuple(t_) for t_ in g_a[1] + g_i[1]]
            m = len(innen)
        # Anfang: der Lochknoten in Richtung des ersten Umrisspunkts, und
        # das naechste Paar ueberhaupt (an nicht sternfoermigen Umrissen
        # kreuzt die erste Querkante sonst den Umriss; GEMESSEN Kundenmodell
        # Teil, 10.10.2026: 7 von 38 Zellen mit Loch fanden keinen Weg)
        starts = []
        w0 = math.atan2(pts[rest[0]][1] - c[1], pts[rest[0]][0] - c[0])
        if _anteile(rest, pts, c, True) is not None:
            wi = [(math.atan2(pts[p][1] - c[1], pts[p][0] - c[0]) - w0)
                  % (2.0 * math.pi) for p in innen]
            starts.append((0, min(range(m), key=lambda i_: min(
                wi[i_], 2.0 * math.pi - wi[i_]))))
        paar = min(((math.hypot(pts[a_][0] - pts[b_][0],
                                pts[a_][1] - pts[b_][1]), s_, k_)
                    for s_, a_ in enumerate(rest)
                    for k_, b_ in enumerate(innen)))
        if (paar[1], paar[2]) not in starts:
            starts.append((paar[1], paar[2]))
        for s0, k0 in starts:
            r_ = rest[s0:] + rest[:s0]
            i_ = innen[k0:] + innen[:k0]
            unten_k, oben_k = r_ + [r_[0]], i_ + [i_[0]]
            fa = _anteile(r_, pts, c, True)
            fi = _anteile(i_, pts, c, True)
            if fa is not None and fi is not None:
                wa = math.atan2(pts[r_[0]][1] - c[1], pts[r_[0]][0] - c[0])
                wb = math.atan2(pts[i_[0]][1] - c[1], pts[i_[0]][0] - c[0])
                v = ((wb - wa + math.pi) % (2.0 * math.pi) - math.pi) / \
                    (2.0 * math.pi)
                zuege.append(_zug_pruefen(reissverschluss(
                    list(zip(fa + [1.0], unten_k)),
                    list(zip([x + v for x in fi] + [1.0 + v], oben_k))), pts))
            zuege.append(_reissverschluss_kurz(unten_k, oben_k, pts))
    else:
        unten_k, oben_k = rest, innen
        fa = _anteile(rest, pts, c, False) if len(rest) > 1 else [0.0]
        fi = _anteile(innen, pts, c, False)
        if fa is not None and fi is not None:
            zuege.append(_zug_pruefen(reissverschluss(
                list(zip(fa, unten_k)), list(zip(fi, oben_k))), pts))
        zuege.append(_reissverschluss_kurz(unten_k, oben_k, pts))
    zuege = [z_ for z_ in zuege if z_ is not None]
    if not zuege:
        return None
    zug = min(zuege, key=lambda z_: sum(1 for l in z_ if len(l) == 3))
    zug = zug + ohren
    loops += zug
    tris = []
    for l in loops:
        if len(set(l)) != len(l) or len(l) < 3:
            return None
        for i in range(1, len(l) - 1):
            if fl(l[0], l[i], l[i + 1], pts) <= 1e-12 * teilung * teilung:
                return None
            tris.append((l[0], l[i], l[i + 1]))
    # vollstaendig: Flaeche der Dreiecke = Flaeche der Zelle
    soll = fl_poly(umriss, pts) + a_loch
    ist = 0.5 * sum(fl(a_, b_, c_, pts) for a_, b_, c_ in tris)
    if abs(ist - soll) > 1e-6 * abs(soll):
        return None
    return tris, loops, neue


def _lochbogen(umriss, loch_von, loops) -> Optional[List[int]]:
    """Laengster Bogen eines Lochs im Umriss einer Zelle (Knoten, die im
    Loch aufeinander folgen), mit mindestens RING_BOGEN Knoten -- oder
    None."""
    n = len(umriss)
    if not loch_von or n < 4:
        return None

    def folgt(i):
        a_, b_ = umriss[i], umriss[(i + 1) % n]
        if a_ not in loch_von or b_ not in loch_von:
            return False
        la, pa = loch_von[a_]
        lb, pb = loch_von[b_]
        return la == lb and (pa + 1) % len(loops[la]) == pb
    f = [folgt(i) for i in range(n)]
    if all(f) or not any(f):
        return None
    start = next(i for i in range(n) if not f[i - 1])
    best: List[int] = []
    lauf: List[int] = []
    for k_ in range(n):
        i = (start + k_) % n
        if f[i]:
            if not lauf:
                lauf = [umriss[i]]
            lauf.append(umriss[(i + 1) % n])
        else:
            if len(lauf) > len(best):
                best = lauf
            lauf = []
    if len(lauf) > len(best):
        best = lauf
    return best if len(best) >= RING_BOGEN else None


def _kerbe(umriss, aussen, xy) -> Optional[List[int]]:
    """Ab 1.54 (KERBEN): Bogen einer Kerbe des Aussenrands im Umriss einer
    Zelle -- Knoten des Aussenrands, die dort aufeinander folgen, ohne Ecke
    nach aussen (Drehung nach links ueber KERBE_ECKE), mit mindestens
    RING_BOGEN Knoten und nach innen gedreht (Summe der Drehungen nach
    rechts mindestens KERBE_DREHUNG; wie ein Lochbogen). Von mehreren der
    am staerksten gedrehte -- oder None."""
    n = len(umriss)
    m = len(aussen)
    if n < 4 or m < 3:
        return None
    pos = {k: i for i, k in enumerate(aussen)}

    def folgt(i):
        a_, b_ = umriss[i], umriss[(i + 1) % n]
        return a_ in pos and b_ in pos and (pos[a_] + 1) % m == pos[b_]
    f = [folgt(i) for i in range(n)]
    if all(f) or not any(f):
        return None
    start = next(i for i in range(n) if not f[i - 1])
    laeufe: List[List[int]] = []
    lauf: List[int] = []
    for k_ in range(n):
        i = (start + k_) % n
        if f[i]:
            if not lauf:
                lauf = [umriss[i]]
            lauf.append(umriss[(i + 1) % n])
        else:
            if lauf:
                laeufe.append(lauf)
            lauf = []
    if lauf:
        laeufe.append(lauf)

    def drehung(a_, b_, c_):
        (ax, ay), (bx, by), (cx, cy) = xy[a_], xy[b_], xy[c_]
        e1x, e1y, e2x, e2y = bx - ax, by - ay, cx - bx, cy - by
        return math.atan2(e1x * e2y - e1y * e2x, e1x * e2x + e1y * e2y)
    ecke = math.radians(KERBE_ECKE)
    best, best_d = None, -math.radians(KERBE_DREHUNG)
    for lauf in laeufe:
        # an Ecken nach aussen (Schlitzeingang) teilen
        stuecke, st = [], [lauf[0]]
        for i in range(1, len(lauf) - 1):
            st.append(lauf[i])
            if drehung(lauf[i - 1], lauf[i], lauf[i + 1]) > ecke:
                stuecke.append(st)
                st = [lauf[i]]
        st.append(lauf[-1])
        stuecke.append(st)
        for st in stuecke:
            if len(st) < RING_BOGEN:
                continue
            d = sum(drehung(st[i - 1], st[i], st[i + 1])
                    for i in range(1, len(st) - 1))
            if d <= best_d:
                best, best_d = st, d
    return best


def _kerbenmitte(bogen, xy):
    """Ersatz-Mitte einer Kerbe ohne Kreis: Schwerpunkt der Flaeche zwischen
    Bogen und Sehne."""
    a2 = cx = cy = 0.0
    k = len(bogen)
    for i in range(k):
        (x0, y0), (x1, y1) = xy[bogen[i - 1]], xy[bogen[i]]
        w = x0 * y1 - x1 * y0
        a2 += w
        cx += (x0 + x1) * w
        cy += (y0 + y1) * w
    if abs(a2) <= 1e-30:
        return (sum(xy[p][0] for p in bogen) / k, sum(xy[p][1] for p in bogen) / k)
    return (cx / (3.0 * a2), cy / (3.0 * a2))


def _bogenmitte(bogen, xy, sonst):
    """Mitte des Kreises durch Anfang, Mitte und Ende des Bogens, wenn alle
    Punkte auf ihm liegen (Kreisloch, Ende eines Langlochs), sonst `sonst`
    (Schwerpunkt des Lochs)."""
    (ax, ay), (bx, by), (cx, cy) = (xy[bogen[0]], xy[bogen[len(bogen) // 2]],
                                    xy[bogen[-1]])
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) <= 1e-30:
        return sonst
    a2, b2, c2 = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
    mx = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    my = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    r = math.hypot(ax - mx, ay - my)
    if r <= 0.0 or any(abs(math.hypot(xy[p][0] - mx, xy[p][1] - my) - r)
                       > 0.02 * r for p in bogen):
        return sonst
    return (mx, my)


def _wertung(loops) -> Tuple[int, int]:
    """(Dreiecke, groesste Zahl Polygone an einem Knoten): kleiner ist
    besser."""
    an: Dict[int, int] = {}
    for l in loops:
        for n in l:
            an[n] = an.get(n, 0) + 1
    return (sum(1 for l in loops if len(l) == 3), max(an.values()) if an else 0)


def _ngons_aus(loops, pts, max_ecken=6):
    """N-Gons aus den Polygonen eines Rings: jedes Dreieck geht in einem
    Nachbarn auf, wenn das Ergebnis konvex bleibt und hoechstens
    `max_ecken` Ecken hat (im N-Gon-Modus sind Fuenf- und Sechsecke
    sauberer als Dreiecke zwischen den Speichen)."""
    def fl(a_, b_, c_):
        pa, pb, pc = pts[a_], pts[b_], pts[c_]
        return (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * \
            (pc[0] - pa[0])
    aktiv: Dict[int, List[int]] = {i: list(l) for i, l in enumerate(loops)}
    kante: Dict[Tuple[int, int], int] = {}
    for i, l in aktiv.items():
        for k in range(len(l)):
            kante[(l[k], l[(k + 1) % len(l)])] = i
    for i in range(len(loops)):
        l = aktiv.get(i)
        if l is None or len(l) != 3:
            continue
        for k in range(3):
            a_, b_ = l[k], l[(k + 1) % 3]
            j = kante.get((b_, a_))
            if j is None or j == i or j not in aktiv:
                continue
            neu = _vereint(l, aktiv[j], a_, b_)
            if neu is None or len(neu) > max_ecken or not all(
                    fl(neu[x - 1], neu[x], neu[(x + 1) % len(neu)]) > 0.0
                    for x in range(len(neu))):
                continue
            del aktiv[i]
            aktiv[j] = neu
            for x in range(len(neu)):
                kante[(neu[x], neu[(x + 1) % len(neu)])] = j
            break
    return [tuple(l) for _i, l in sorted(aktiv.items())]


def _konvex_3d(loop, ps) -> bool:
    """Ist das Polygon im Raum konvex (in der Ebene seiner Newell-Normale,
    kleine Knicke bis 1e-6 der Groesse erlaubt)? Sonst zeichnen
    manche Programme es verdreht."""
    n = len(loop)
    P = [ps[i] for i in loop]
    nx = ny = nz = 0.0
    for i in range(n):
        a_, b_ = P[i], P[(i + 1) % n]
        nx += (a_[1] - b_[1]) * (a_[2] + b_[2])
        ny += (a_[2] - b_[2]) * (a_[0] + b_[0])
        nz += (a_[0] - b_[0]) * (a_[1] + b_[1])
    ln = math.sqrt(nx * nx + ny * ny + nz * nz)
    if ln <= 0.0:
        return False
    nx, ny, nz = nx / ln, ny / ln, nz / ln
    h = (1.0, 0.0, 0.0) if abs(nx) < 0.9 else (0.0, 1.0, 0.0)
    ex = (ny * h[2] - nz * h[1], nz * h[0] - nx * h[2], nx * h[1] - ny * h[0])
    le = math.sqrt(sum(x * x for x in ex))
    ex = tuple(x / le for x in ex)
    ey = (ny * ex[2] - nz * ex[1], nz * ex[0] - nx * ex[2],
          nx * ex[1] - ny * ex[0])
    q = [(sum(p[k] * ex[k] for k in range(3)), sum(p[k] * ey[k] for k in range(3)))
         for p in P]
    groesse = max(math.hypot(q[i][0] - q[0][0], q[i][1] - q[0][1])
                  for i in range(n)) or 1.0
    for i in range(n):
        a_, b_, c_ = q[i - 1], q[i], q[(i + 1) % n]
        k = (b_[0] - a_[0]) * (c_[1] - a_[1]) - (b_[1] - a_[1]) * (c_[0] - a_[0])
        if k < -1e-6 * groesse * groesse:
            return False
    return True


def _ring_einbauen(umriss, loch, xy, ad, scale, points, uvs, ps3, rand,
                   ziel, zentrum=None, vorher=None):
    """`_ring` mit echten Knoten: die neuen Knoten liegen auf der Flaeche.
    Liegt ein Dreieck weiter als `ziel` von ihr oder ist der Ring nicht
    besser als `vorher` (Dreiecke, N-Gons, Quads der Zelle wie bisher;
    `_wertung` der Quads: weniger Dreiecke, bei gleich vielen ein kleinerer
    Faecher), bleibt es beim Alten (None). Sonst kommen die Knoten dazu
    (points, uvs, ps3, xy) und die Rueckgabe ist (Dreiecke, N-Gons, Quads).
    Ohne neue Knoten und war die Zelle bisher ein einziges N-Gon, bleibt
    das N-Gon.

    GEMESSEN (selbst gebautes Kissen mit Bohrung, 10.10.2026): In feinen
    Rastern, deren Linien ein Loch kreuzen, haben die Zellen nur kurze
    Boegen; dort machte der Ring mehr Dreiecke (202 statt 176) -- daher der
    Vergleich. Kundenteil Kundenmodell: am Ende eines Langlochs in
    einer B-Spline-Flaeche trafen sich 17 Dreiecke an einem Knoten (Faecher
    von einer Zellecke ueber den Bogen; Bogen 10 Knoten, Rest der Zelle 4)."""
    r_ = _ring(umriss, loch, xy, zentrum)
    if r_ is None:
        return None
    t_r, l_r, neue = r_
    if vorher is not None and vorher[2] is not None and \
            _wertung(l_r) >= _wertung(vorher[2]):
        return None
    xy_t = dict(xy)
    xy_t.update(neue)
    n_r = _ngons_aus(l_r, xy_t)
    if zentrum is not None and neue and vorher is not None and \
            vorher[1] is not None and \
            _wertung(n_r)[0] > _wertung(vorher[1])[0]:
        # Bogen mit Lage: im N-Gon-Modus nicht mehr Dreiecke als bisher
        # (GEMESSEN, selbst gebautes Kissen mit Bohrung, 10.10.2026: sonst
        # 10 statt 2). Ganze Loecher bekommen den Ring immer -- dort waren
        # es die Sterne.
        return None
    su, sv = scale
    nummer: Dict[int, int] = {}
    uvs_t, ps_t = list(uvs), list(ps3)
    for nid in sorted(neue, reverse=True):          # -1, -2, ...
        x, y = neue[nid]
        uv_ = (x / su, y / sv)
        nummer[nid] = len(uvs_t)
        uvs_t.append(uv_)
        ps_t.append(_xyz(ad.Value(uv_[0], uv_[1])))
    t_r = [tuple(nummer.get(n, n) for n in t_) for t_ in t_r]
    l_r = [tuple(nummer.get(n, n) for n in l) for l in l_r]
    n_r = [tuple(nummer.get(n, n) for n in l) for l in n_r]
    if _max_abw(ps_t, uvs_t, t_r, ad, rand) > ziel:
        return None
    # im Raum nicht verdreht (GEMESSEN Kundenmodell, 10.10.2026: ohne
    # diese Pruefung 3 Quads, die sich in ihrer Ebene selbst kreuzten)
    if not all(_konvex_3d(l, ps_t) for l in l_r + n_r):
        return None
    for nid in sorted(neue, reverse=True):
        i_ = nummer[nid]
        if i_ != len(points):
            raise ClipError("Ring: Knotennummer")
        points.append(ad.Value(uvs_t[i_][0], uvs_t[i_][1]))
        uvs.append(uvs_t[i_])
        ps3.append(ps_t[i_])
        xy[i_] = neue[nid]
    if not neue and vorher is not None and vorher[1] is not None and \
            (len(vorher[1]) == 1 or _wertung(vorher[1]) <= _wertung(n_r)):
        # ohne neue Knoten: im N-Gon-Modus bleibt die Zelle, wie sie war,
        # wenn sie dort nicht schlechter ist (GEMESSEN Testmodell B,
        # 10.10.2026: sonst 48 Dreiecke mehr im N-Gon-Modus)
        return t_r, vorher[1], l_r
    return t_r, n_r, l_r


def _zelle(umriss, loecher, xy):
    """Dreiecke, N-Gon- und Quad-Schleifen einer Zelle. Wie
    step2.trim.mesh_piece, aber das Zerlegen in faechersichere Stuecke nur
    fuer kleine Zellen: GEMESSEN (Testmodell C, 10.10.2026) kostete es an
    Randzellen mit vielen Kantenpunkten 11 von 17 s; dort gleich
    Ohrenschneiden."""
    from . import trim as T
    if not loecher:
        apex = T.fan_apex(umriss, xy)
        if apex is not None:
            rot = list(umriss[apex:]) + list(umriss[:apex])
            tris = [(rot[0], rot[i], rot[i + 1]) for i in range(1, len(rot) - 1)]
            if len(rot) <= 4:
                quads = [rot]
            else:
                quads = T._merge(tris, xy, 4)
                facher = _quad_faecher(rot, xy)
                if facher is not None and \
                        sum(1 for q in facher if len(q) == 3) < \
                        sum(1 for q in quads if len(q) == 3):
                    quads = facher
            return tris, [rot], quads
        if len(umriss) <= 12:
            return T.mesh_piece(umriss, [], xy)
    tris = T.triangulate(umriss, loecher, xy)
    return tris, T._merge(tris, xy, 256), T._merge(tris, xy, 4)


def build(k, deflection, angle) -> dict:
    """Knoten, Dreiecke, Schleifen und Kantenzuordnung einer Flaeche (Format
    wie step2.trim.build). ClipError, wenn es nicht passt.

    Scheitert eine Flaeche mit Mittelpunkt auf der Kegelnaht (siehe
    `params`), noch einmal ohne ihn. GEMESSEN (Testmodell E, 10.10.2026): Zwei
    Kegel mit vielen Aussparungen am Rand fielen mit dem Mittelpunkt durch
    (0,118 mm an einer langen Diagonale vom Mittelpunkt aus), ohne ihn nicht.
    """
    try:
        return _build(k, deflection, angle)
    except ClipError:
        naht = {id(o["rec"]): o["rec"] for occs in k.get("loops", ())
                for o in occs if o["rec"] is not None and
                o["rec"].get("clip_naht_mitte") is not None}
        if not naht or k.get("bad"):
            raise
        for rec in naht.values():
            m = rec.pop("clip_naht_mitte")
            rec["params"] = [t for t in rec["params"] if t != m]
        return _build(k, deflection, angle)


def _build(k, deflection, angle) -> dict:
    from . import trim as T
    if k.get("bad"):
        raise ClipError(k["bad"])
    ad = k["surface"]
    su, sv = k["scale"]
    points: list = []
    uvs: list = []
    loops: List[List[int]] = []
    edges = []
    naht_mitte: set = set()
    pol_von: Dict[int, int] = {}
    pol_achse: Dict[int, int] = {}
    for occs in k["loops"]:
        loop: List[int] = []
        for i, o in enumerate(occs):
            rec = o["rec"]
            params = rec.get("params")
            if not params or len(params) < 2:
                raise ClipError("Kante ohne Teilung")
            ids: List[Optional[int]] = [None] * len(params)
            order = list(range(len(params)))
            if o["rev"]:
                order.reverse()
            for pos_, j in enumerate(order):
                q = _uv(o, params[j])
                if pos_ == 0 and loop:
                    ids[j] = loop[-1]
                    continue
                if pos_ == len(order) - 1 and i == len(occs) - 1:
                    ids[j] = loop[0]
                    continue
                ids[j] = len(points)
                points.append(rec["curve"].Value(params[j]))
                uvs.append(q)
                loop.append(ids[j])
                if rec.get("clip_naht_mitte") == params[j]:
                    naht_mitte.add(ids[j])
            edges.append((o["edge"], ids, list(params)))
            if rec.get("pol"):
                # Ab 1.47.5: alle Knoten der Polkante (auch die Enden, die
                # sie mit den Nachbarkanten teilt) liegen auf dem Pol.
                for n_ in ids:
                    pol_von[n_] = len(pol_achse)
                pol_achse[len(pol_achse)] = o["pol_achse"]
        if len(loop) < 3:
            raise ClipError("Rand zu kurz")
        loops.append(loop)
    xy = {n: (uvs[n][0] * su, uvs[n][1] * sv) for n in range(len(points))}
    fl = [_area2(l, xy) for l in loops]
    aussen = max(range(len(loops)), key=lambda i: abs(fl[i]))
    for i, l in enumerate(loops):
        if (i == aussen) != (fl[i] > 0.0):
            l.reverse()
    loops.insert(0, loops.pop(aussen))
    uv = {n: uvs[n] for n in range(len(points))}
    lage_u = T.positions(loops, uv, k["us"], k["snap_u"]) if k["us"] else {}
    uv_t = {n: (p[1], p[0]) for n, p in uv.items()}
    lage_v = T.positions(loops, uv_t, k["vs"], k["snap_v"]) if k["vs"] else {}
    auf_u = {n: p[1] for n, p in lage_u.items() if p[0] == "r"}
    auf_v = {n: p[1] for n, p in lage_v.items() if p[0] == "r"}
    zellen, neu = zerlege(loops, uv, k["us"], k["vs"], auf_u, auf_v,
                          (su, sv), (k["umin"], k["umax"], k["vmin"],
                                     k["vmax"]),
                          darf=_darf(ad, float(deflection)))
    n_rand = len(points)
    # neue Knoten fortlaufend nummerieren (zusammengelegte Zellen lassen
    # Luecken)
    umn = {}
    for n in sorted(neu):
        umn[n] = len(points)
        u, v = neu[n]
        points.append(ad.Value(u, v))
        uvs.append((u, v))
        xy[umn[n]] = (u * su, v * sv)
    if umn:
        zellen = [([umn.get(n, n) for n in z], [[umn.get(n, n) for n in h]
                                                for h in hs])
                  for z, hs in zellen]
    tris: list = []
    ngons: list = []
    quads: list = []
    naht_zellen: list = []
    rand_kanten = set()
    for l in loops:
        for i in range(len(l)):
            x, y = l[i], l[(i + 1) % len(l)]
            rand_kanten.add((min(x, y), max(x, y)))
    ps3 = [_xyz(p) for p in points]
    ziel = float(deflection)
    # Loecher: Knoten -> (Loch, Stelle), Mitte (Schwerpunkt) je Loch
    loch_von: Dict[int, Tuple[int, int]] = {}
    mitten: Dict[int, Tuple[float, float]] = {}
    for li in range(1, len(loops)):
        l = loops[li]
        a_l = _area2(l, xy)
        if a_l == 0.0:
            continue
        cx = cy = 0.0
        for i in range(len(l)):
            (x0, y0), (x1, y1) = xy[l[i - 1]], xy[l[i]]
            w = x0 * y1 - x1 * y0
            cx += (x0 + x1) * w
            cy += (y0 + y1) * w
        mitten[li] = (cx / (3.0 * a_l), cy / (3.0 * a_l))
        for pos, n in enumerate(l):
            loch_von[n] = (li, pos)
    for umriss, loecher in zellen:
        try:
            t, n_, q = _zelle(umriss, loecher, xy)
            fehler_z = None
        except T.TrimError as exc:
            t = n_ = q = None
            fehler_z = exc
        ring = None
        if RINGE and len(loecher) <= 1 and not (
                naht_mitte and any(n in naht_mitte for n in umriss)):
            # Zelle mit einem Loch oder einem Bogen eines Lochs: Ring aus
            # Quads (siehe `_ring`), wenn er besser ist (`_wertung`) und nah
            # genug an der Flaeche liegt.
            # Ein Fehler im Ring kostet nur den Ring, nicht die Flaeche
            # (`_ring_einbauen` aendert die Knotenlisten erst ganz am Ende).
            vorher = (t, n_, q)
            n_vorher = len(points)
            try:
                if loecher:
                    ring = _ring_einbauen(umriss, loecher[0], xy, ad,
                                          (su, sv), points, uvs, ps3,
                                          rand_kanten, ziel, vorher=vorher)
                else:
                    bogen = _lochbogen(umriss, loch_von, loops)
                    if bogen is not None:
                        ring = _ring_einbauen(
                            umriss, bogen, xy, ad, (su, sv), points, uvs,
                            ps3, rand_kanten, ziel, _bogenmitte(
                                bogen, xy, mitten[loch_von[bogen[0]][0]]),
                            vorher=vorher)
                    elif KERBEN and loops:
                        bogen = _kerbe(umriss, loops[0], xy)
                        if bogen is not None:
                            ring = _ring_einbauen(
                                umriss, bogen, xy, ad, (su, sv), points,
                                uvs, ps3, rand_kanten, ziel, _bogenmitte(
                                    bogen, xy, _kerbenmitte(bogen, xy)),
                                vorher=vorher)
            except Exception:
                if len(points) != n_vorher:
                    raise
                ring = None
        if ring is not None:
            t, n_, q = ring
        elif fehler_z is not None:
            raise ClipError(str(fehler_z))
        stern = False
        if not loecher and len(umriss) > 4:
            # Randzelle mit langen Diagonalen zu weit von der Flaeche:
            # Mittelpunkt dazu, Stern aus Quads (GEMESSEN, Kundenteil
            # 10.10.2026: die beiden groessten Freiformflaechen scheiterten
            # mit 0,075 mm an einer einzigen Randzelle).
            dv = _max_abw(ps3, uvs, t, ad, rand_kanten, pol_von)
            if dv > ziel and not any(n in pol_von for n in umriss):
                st_ = _stern(umriss, xy, uvs, len(points), (su, sv))
                if st_ is not None:
                    t2, q2, c_uv = st_
                    p_c = ad.Value(c_uv[0], c_uv[1])
                    uvs_neu = uvs + [c_uv]
                    ps_neu = ps3 + [_xyz(p_c)]
                    if _max_abw(ps_neu, uvs_neu, t2, ad, rand_kanten) < dv:
                        points.append(p_c)
                        uvs.append(c_uv)
                        ps3.append(_xyz(p_c))
                        xy[len(points) - 1] = (c_uv[0] * su, c_uv[1] * sv)
                        t, n_, q = t2, q2, q2
                        stern = True
        if naht_mitte and any(n in naht_mitte for n in umriss):
            # Polygone ohne den Mittelpunkt der Kegelnaht (siehe `params`),
            # auf beiden Seiten der Naht oder gar nicht.
            ohne = [n for n in umriss if n not in naht_mitte]
            ersatz = None
            if not stern and len(ohne) >= 3:
                try:
                    _t, n2, q2_ = _zelle(ohne, loecher, xy)
                    ersatz = (n2, q2_)
                except T.TrimError:
                    ersatz = None
            naht_zellen.append((len(ngons), len(n_), len(quads), len(q),
                                ersatz))
        tris += t
        ngons += n_
        quads += q
    if naht_zellen and all(z[4] is not None for z in naht_zellen):
        for i_n, l_n, i_q, l_q, (n2, q2_) in reversed(naht_zellen):
            ngons[i_n:i_n + l_n] = n2
            quads[i_q:i_q + l_q] = q2_
    try:
        T.check_mesh(loops, tris, xy)
    except T.TrimError as exc:
        raise ClipError(str(exc))
    abweichung(points, uvs, tris, ad, BUILD_CHECK * float(deflection),
               n_rand, rand_kanten, pol_von)
    if pol_von:
        # Ab 1.47.5: Polknoten je Schleife zusammenfassen, Faecher am Pol als
        # Quads (siehe `pol_quads`).
        if POL_QUADS:
            pruefe = _pol_pruefer(ad, ps3, uvs, pol_von, pol_achse, ziel)
            ngons, _n = pol_quads(ngons, pol_von, ps3, pruefe)
            quads, _n = pol_quads(quads, pol_von, ps3, pruefe)
        else:
            ngons = [pol_falten(l, pol_von) for l in ngons]
            quads = [pol_falten(l, pol_von) for l in quads]
        ngons = [l for l in ngons if len(l) >= 3]
        quads = [l for l in quads if len(l) >= 3]
    if PAAREN and any(len(l) == 3 for l in quads):
        # Ab 1.48: uebrige Dreiecke paarweise zu Quads (`dreiecke_paaren`);
        # jedes neue Quad haelt mit beiden Diagonalen die Deflection.
        def pruefe_paar(q):
            a_, b_, c_, d_ = q
            return max(_max_abw(ps3, uvs, [(a_, b_, c_), (a_, c_, d_)], ad,
                                rand_kanten, pol_von),
                       _max_abw(ps3, uvs, [(b_, c_, d_), (b_, d_, a_)], ad,
                                rand_kanten, pol_von)) <= ziel
        quads, _n = dreiecke_paaren(quads, xy, pruefe_paar)
    return {"points": points, "uv": uvs, "triangles": tris,
            "loops": [tuple(l) for l in ngons],
            "loops_quads": [tuple(l) for l in quads], "edges": edges}
