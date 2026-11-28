# -*- coding: utf-8 -*-
"""step2.aufraeumen -- Quad-Netz einer ebenen Flaeche aufraeumen (qk_cad 1.48.3).

`step2.ebene` vernetzt Ebenen, die in kein Raster-Layout passen, frei:
Delaunay, zu Quads gepaart, geglaettet. Das gibt fast nur Quads, aber ohne
Ordnung -- viele Punkte mit drei oder fuenf Kanten (Pole), das Netz sieht aus
wie Zellen. GEMESSEN (Kundenmodell, 12.10.2026, SubD, ohne Floater): 99 freie
Ebenen mit 10 959 Polygonen und 3 458 inneren Polen (32 %).

Hier lokale Umbauten wie beim Aufraeumen von Hand, jeder nur, wenn er die
Abweichung der Wertigkeiten (Kanten je Punkt) von ihrem Ideal verkleinert
und danach alle beteiligten Polygone konvex sind (Kinney 1997, "Cleanup of
quadrilateral meshes"):

* **Kante drehen** -- zwei Quads an einer Kante bilden ein Sechseck; die
  Kante wird zu einer der zwei anderen Diagonalen des Sechsecks.
* **Diagonale zusammenziehen** -- ein Quad mit zwei gegenueberliegenden
  Punkten mit drei Kanten verschwindet, die beiden Punkte werden einer (in
  der Mitte, oder auf dem Randpunkt, wenn einer am Rand liegt).
* **Doublet entfernen** -- ein innerer Punkt mit nur zwei Kanten
  verschwindet, seine zwei Quads werden eines.

Nach jedem Umbau ruecken die freien Punkte daran in die Mitte ihrer
Nachbarn; erst dann wird geprueft (sonst scheitert ein Drittel der Umbauten
an der Form der alten Zellen, gemessen an Testplatten 12.10.2026).

Ideal: innen 4 Kanten; am Rand nach dem Winkel des Gebiets (gerader Rand
3, rechte Ecke 2, einspringende Ecke 4). Randpunkte und geschuetzte Punkte
(Ringlagen um Loecher) bewegen sich nie; Polygone der Ringlagen bleiben.
Die Flaeche ist eben -- jede Lage der inneren Punkte ist exakt.

Reines Python, ohne CAD-Kernel testbar.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

#: An (ab 1.48.3).
AUFRAEUMEN = True
#: Hoechstens so viele Durchgaenge ueber alle Kanten und Quads.
RUNDEN = 8
#: Kleinster Innenwinkel (Grad) eines Polygons nach einem Umbau.
MIN_WINKEL = 12.0


def _konvex(l, xy, min_sin) -> bool:
    """Gegen den Uhrzeigersinn, konvex, jeder Innenwinkel ueber MIN_WINKEL
    und unter 180 - MIN_WINKEL."""
    n = len(l)
    if n < 3 or len(set(l)) != n:
        return False
    for i in range(n):
        a, b, c = xy[l[i - 1]], xy[l[i]], xy[l[(i + 1) % n]]
        e1x, e1y = a[0] - b[0], a[1] - b[1]
        e2x, e2y = c[0] - b[0], c[1] - b[1]
        l1 = math.hypot(e1x, e1y)
        l2 = math.hypot(e2x, e2y)
        if l1 <= 0.0 or l2 <= 0.0:
            return False
        s = (e2x * e1y - e2y * e1x) / (l1 * l2)
        if s < min_sin:
            return False
    return True


def ideale_wertigkeit(loops: Sequence[Sequence[int]], xy) -> Dict[int, int]:
    """Je Randpunkt die ideale Zahl Kanten: Quads, die in den Winkel des
    Gebiets passen (Gebiet links der Schleife), plus 1."""
    out: Dict[int, int] = {}
    for l in loops:
        n = len(l)
        for i in range(n):
            q, p, r = xy[l[i - 1]], xy[l[i]], xy[l[(i + 1) % n]]
            d1 = (p[0] - q[0], p[1] - q[1])
            d2 = (r[0] - p[0], r[1] - p[1])
            dreh = math.atan2(d1[0] * d2[1] - d1[1] * d2[0],
                              d1[0] * d2[0] + d1[1] * d2[1])
            winkel = math.pi - dreh                      # Innenwinkel
            quads = int(round(winkel / (0.5 * math.pi)))
            out[l[i]] = max(1, min(4, quads)) + 1
    return out


class _Netz:
    def __init__(self, polys, xy):
        self.polys: List[Optional[list]] = [list(l) for l in polys]
        self.xy = xy
        self.kante: Dict[Tuple[int, int], int] = {}     # gerichtet -> Polygon
        self.an: Dict[int, Set[int]] = {}               # Punkt -> Polygone
        for k, l in enumerate(self.polys):
            self._ein(k, l)

    def _ein(self, k, l):
        for i in range(len(l)):
            self.kante[(l[i], l[(i + 1) % len(l)])] = k
            self.an.setdefault(l[i], set()).add(k)

    def _aus(self, k):
        l = self.polys[k]
        if l is None:
            return
        for i in range(len(l)):
            e = (l[i], l[(i + 1) % len(l)])
            if self.kante.get(e) == k:
                del self.kante[e]
            s = self.an.get(l[i])
            if s is not None:
                s.discard(k)
                if not s:
                    del self.an[l[i]]
        self.polys[k] = None

    def setzen(self, k, l):
        self._aus(k)
        if l is not None:
            self.polys[k] = list(l)
            self._ein(k, l)

    def nachbarn(self, v) -> Set[int]:
        out = set()
        for k in self.an.get(v, ()):
            l = self.polys[k]
            i = l.index(v)
            out.add(l[i - 1])
            out.add(l[(i + 1) % len(l)])
        return out

    def wertigkeit(self, v) -> int:
        return len(self.nachbarn(v))


def aufraeumen(polys, xy, rand: Iterable[int], ideal: Dict[int, int],
               geschuetzt: Iterable[int] = (), feste_polys: Iterable[int] = (),
               runden: int = RUNDEN) -> Tuple[list, Dict[str, int]]:
    """Polygone (gegen den Uhrzeigersinn, 3 oder 4 Ecken) einer ebenen
    Flaeche aufraeumen. `xy`: Liste der Punkte, wird fuer verschobene Punkte
    geaendert. `rand`: Randpunkte (fest, Ideal aus `ideal`); `geschuetzt`:
    weitere feste Punkte (Lage bleibt, Ideal 4); `feste_polys`: Nummern von
    Polygonen, die bleiben (Ringlagen). Rueckgabe (Polygone, Zaehler)."""
    rand = set(rand)
    fest = rand | set(geschuetzt)
    netz = _Netz(polys, xy)
    bleibt = set(feste_polys)
    min_sin = math.sin(math.radians(MIN_WINKEL))
    zahl = {"drehen": 0, "zusammen": 0, "doublet": 0}

    def soll(v):
        return ideal.get(v, 4) if v in rand else 4

    def kosten(werte):
        return sum((w - soll(v)) ** 2 for v, w in werte.items())

    def frei_poly(k):
        return k not in bleibt and netz.polys[k] is not None

    def versuch(aenderung: Dict[int, Optional[list]], punkte, lage=None) -> bool:
        """Polygone setzen (None: weg), freie `punkte` in die Mitte ihrer
        Nachbarn (oder an `lage`), dann pruefen; sonst alles zurueck."""
        alt_p = {k: netz.polys[k] for k in aenderung}
        for k, l in aenderung.items():
            netz.setzen(k, l)
        alt_xy = {}
        for v in punkte:
            if v in fest or v not in netz.an:
                continue
            alt_xy[v] = xy[v]
            if lage is not None and v in lage:
                xy[v] = lage[v]
            else:
                nb = netz.nachbarn(v)
                xy[v] = (sum(xy[q][0] for q in nb) / len(nb),
                         sum(xy[q][1] for q in nb) / len(nb))
        pruef = {k for k, l in aenderung.items() if l is not None}
        for v in alt_xy:
            pruef |= netz.an.get(v, set())
        if all(_konvex(netz.polys[k], xy, min_sin) for k in pruef):
            return True
        for v, p in alt_xy.items():
            xy[v] = p
        for k in aenderung:
            netz.setzen(k, alt_p[k])
        return False

    for _r in range(runden):
        geaendert = 0
        # 0. Doublets: innerer Punkt mit zwei Kanten
        for v in list(netz.an):
            if v in fest:
                continue
            ks = [x for x in netz.an.get(v, ()) if netz.polys[x] is not None]
            if len(ks) != 2 or any(not frei_poly(x) for x in ks):
                continue
            P, Q = netz.polys[ks[0]], netz.polys[ks[1]]
            if len(P) != 4 or len(Q) != 4:
                continue
            i, j = P.index(v), Q.index(v)
            a, x_, b = P[(i + 1) % 4], P[(i + 2) % 4], P[(i + 3) % 4]
            if Q[(j + 1) % 4] != b or Q[(j + 3) % 4] != a:
                continue
            y_ = Q[(j + 2) % 4]
            neu = [a, x_, b, y_]
            if len(set(neu)) != 4:
                continue
            if versuch({ks[0]: neu, ks[1]: None}, (a, b, x_, y_)):
                zahl["doublet"] += 1
                geaendert += 1
        # 1. Kanten drehen
        for (u, v) in list(netz.kante):
            p = netz.kante.get((u, v))
            if u > v or p is None:
                continue
            q = netz.kante.get((v, u))
            if q is None or not frei_poly(p) or not frei_poly(q):
                continue
            P, Q = netz.polys[p], netz.polys[q]
            if len(P) != 4 or len(Q) != 4:
                continue
            i = P.index(u)
            if P[(i + 1) % 4] != v:
                continue
            p2, p3 = P[(i + 2) % 4], P[(i + 3) % 4]
            j = Q.index(v)
            q2, q3 = Q[(j + 2) % 4], Q[(j + 3) % 4]
            if len({u, v, p2, p3, q2, q3}) != 6:
                continue
            w = {x: netz.wertigkeit(x) for x in (u, v, p2, p3, q2, q3)}
            vorher = kosten(w)
            optionen = []
            for a, b, n1, n2 in ((q2, p2, [q2, q3, v, p2], [p2, p3, u, q2]),
                                 (q3, p3, [q3, v, p2, p3], [p3, u, q2, q3])):
                if (a, b) in netz.kante or (b, a) in netz.kante:
                    continue                    # Kante gibt es schon
                w2 = dict(w)
                w2[u] -= 1
                w2[v] -= 1
                w2[a] += 1
                w2[b] += 1
                if min(w2[u], w2[v]) < 2:
                    continue
                k2 = kosten(w2)
                if k2 < vorher:
                    optionen.append((k2, n1, n2))
            for _k2, n1, n2 in sorted(optionen, key=lambda o: o[0]):
                if versuch({p: n1, q: n2}, (u, v, p2, p3, q2, q3)):
                    zahl["drehen"] += 1
                    geaendert += 1
                    break
        # 2. Diagonalen zusammenziehen
        for k in range(len(netz.polys)):
            if not frei_poly(k) or len(netz.polys[k]) != 4:
                continue
            l = list(netz.polys[k])
            for s in (0, 1):
                a, b, c, d = l[s], l[s + 1], l[(s + 2) % 4], l[(s + 3) % 4]
                if a in fest and c in fest:
                    continue
                um = (netz.an.get(a, set()) | netz.an.get(c, set())) - {k}
                if any(not frei_poly(x) for x in um):
                    continue
                if any(a in netz.polys[x] and c in netz.polys[x] for x in um):
                    continue
                na, nc = netz.nachbarn(a), netz.nachbarn(c)
                if (na & nc) - {b, d}:
                    continue
                if c in fest:
                    ziel, weg = c, a
                else:
                    ziel, weg = a, c
                w = {a: len(na), c: len(nc), b: netz.wertigkeit(b),
                     d: netz.wertigkeit(d)}
                w2 = {ziel: w[a] + w[c] - 2, b: w[b] - 1, d: w[d] - 1}
                if min(w2[b], w2[d]) < 2 or kosten(w2) >= kosten(w):
                    continue
                aenderung = {k: None}
                for x in um:
                    aenderung[x] = [ziel if y == weg else y for y in netz.polys[x]]
                mitte = {ziel: (0.5 * (xy[a][0] + xy[c][0]),
                                0.5 * (xy[a][1] + xy[c][1]))}
                if versuch(aenderung, (ziel,), mitte) or \
                        versuch(aenderung, (ziel,)):
                    zahl["zusammen"] += 1
                    geaendert += 1
                    break
        if not geaendert:
            break
    return [l for l in netz.polys if l is not None], zahl


def pole(polys, rand: Iterable[int], ideal: Dict[int, int]) -> int:
    """Zahl der Punkte, deren Wertigkeit nicht ideal ist (zum Messen)."""
    rand = set(rand)
    nb: Dict[int, set] = {}
    for l in polys:
        for i in range(len(l)):
            a, b = l[i], l[(i + 1) % len(l)]
            nb.setdefault(a, set()).add(b)
            nb.setdefault(b, set()).add(a)
    return sum(1 for v, s in nb.items()
               if len(s) != (ideal.get(v, 4) if v in rand else 4))
