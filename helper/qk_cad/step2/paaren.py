"""Stufe 2: N-Gons und Dreiecke im fertigen Netz paaren (qk_cad 1.53).

Fuer das SubD-Netz mit Stuetzkanten (`step2.subd.kontrollnetz_stuetz`):
Neben harten Kanten entstehen dort N-Gons, wo eine Stuetzkante in einem
Polygon endet (an Ecken mit drei harten Kanten, an Punkten, die eine harte
Kante nur beruehren), und die Dreiecke des Netzes bleiben. GEMESSEN
(Kundenteil Kundenmodell, 14 Prototypen, 12.10.2026): 73 167 Polygone, davon
2 749 N-Gons und 2 569 Dreiecke.

1. **Ungerade Polygone paaren** (Dreieck, Fuenfeck, ...): zwei ungerade
   Polygone derselben Gruppe (CAD-Flaeche), die eine Kante teilen oder
   ueber hoechstens `TIEFE` Quads verbunden sind, werden zusammen gerade
   -- jedes Quad auf dem Weg wird an einer Diagonale geteilt, die eine
   Haelfte geht an das Polygon davor, die andere weiter. Das gerade
   Ergebnis wird in Quads geteilt (2.).
2. **Gerade N-Gons teilen** (6, 8, ... Ecken): beste Zerlegung in Quads
   nur ueber Diagonalen (keine neuen Punkte), nach dem kleinsten Winkel.

Jedes neue Quad muss konvex sein, Innenwinkel zwischen MIN_WINKEL und
MAX_WINKEL, und darf hoechstens MAX_KNICK geknickt sein (Winkel zwischen
den Normalen seiner beiden Dreiecke, beide Diagonalen) -- sonst bleibt es,
wie es war. Feste Polygone (die Streifen an harten Kanten) werden nicht
angefasst. Keine neuen Punkte: Die Rueckrechnung und die UVs sehen nur
andere Polygone.

Reine Rechnung (numpy), ohne CAD-Kernel testbar."""
from __future__ import annotations

import math
from collections import deque
from typing import Dict, List, Optional, Sequence

import numpy as np

#: Kleinster und groesster Innenwinkel (Grad) eines neuen Quads.
MIN_WINKEL = 15.0
MAX_WINKEL = 175.0
#: Groesster Knick (Grad) zwischen den beiden Dreiecken eines neuen Quads.
#: GEMESSEN (Kundenmodell, Stuetzkanten, 12.10.2026): ohne Grenze lagen 1 % der
#: neuen Quads ueber 44 Grad (bis 88 Grad, ueber eine Rundung gefaltet).
MAX_KNICK = 30.0
#: Hoechstens so viele Quads zwischen zwei ungeraden Polygonen. Laengere
#: Wege machen aus einer Reihe gerader Quads eine Reihe schiefer (GEMESSEN,
#: Kundenmodell, Rand der Kuppel: zwei Fuenfecke ueber zehn Quads verbunden, alle
#: zehn danach schraeg). GEMESSEN (Kundenmodell, 14 Prototypen): Tiefe 0 / 1 / 2
#: / 8 -- N-Gons 1 252 / 1 201 / 1 143 / 977 (vorher 2 749).
TIEFE = 1
#: Hoechstens so viele Zustaende je Suche.
ZUSTAENDE = 200
#: Ein festes ungerades Polygon (Dreieck im Streifen an einer Ecke,
#: step2.subd.STUETZ_ECKDREIECK) und ein ungerader fester direkter Nachbar
#: derselben Gruppe werden ein festes Quad (das Eckquad, das man von Hand
#: setzen wuerde).
FEST_PAARE = True
#: ... auch mit einem Nachbarn, der nicht fest ist. GEMESSEN (Motor-c,
#: Stuetzkanten, 12.10.2026): nur 26 Dreiecke weniger (313 -> 287), alle
#: 0,2 mm klein im Streifen, N-Gons und freie Dreiecke gleich, Grenzflaeche
#: gleich -- dafuer ein Polygon, das den Streifen an der Ecke verlaesst.
#: Darum aus: der Streifen an harten Kanten bleibt duenn.
FEST_FREI = False
#: Stand dieses Verfahrens; steht mit Stuetzkanten in der Kennung der
#: Vernetzung (pipeline, "subd_paaren").
PAAREN_REV = 1


def winkel(P, poly) -> Optional[List[float]]:
    """Innenwinkel (Grad) eines Polygons, gemessen um seine mittlere
    Normale; None, wenn eine Ecke nicht konvex ist oder entartet."""
    Q = P[list(poly)]
    n = len(poly)
    N = np.zeros(3)
    for i in range(n):
        N += np.cross(Q[i], Q[(i + 1) % n])
    ln = float(np.linalg.norm(N))
    if ln <= 0.0:
        return None
    N /= ln
    out = []
    for i in range(n):
        a, b, c = Q[i - 1], Q[i], Q[(i + 1) % n]
        e1, e2 = a - b, c - b
        l1, l2 = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
        if l1 <= 0.0 or l2 <= 0.0:
            return None
        if float(np.cross(e2, e1) @ N) <= 0.0:
            return None
        cosw = float(e1 @ e2) / (l1 * l2)
        out.append(math.degrees(math.acos(max(-1.0, min(1.0, cosw)))))
    return out


def knick(Q) -> float:
    """Groesster Winkel (Grad) zwischen den Normalen der beiden Dreiecke
    eines Quads, ueber beide Diagonalen."""
    w = 0.0
    for a, b, c, d in ((0, 1, 2, 3), (1, 2, 3, 0)):
        n1 = np.cross(Q[b] - Q[a], Q[c] - Q[a])
        n2 = np.cross(Q[c] - Q[a], Q[d] - Q[a])
        l = float(np.linalg.norm(n1) * np.linalg.norm(n2))
        if l <= 0.0:
            return 180.0
        w = max(w, math.degrees(math.acos(max(-1.0, min(1.0, float(n1 @ n2) / l)))))
    return w


def guete(P, quad) -> Optional[float]:
    """Kleinster Innenwinkel eines neuen Quads, None wenn es nicht gut ist
    (siehe oben)."""
    w = winkel(P, quad)
    if w is None or min(w) < MIN_WINKEL or max(w) > MAX_WINKEL:
        return None
    if knick(P[list(quad)]) > MAX_KNICK:
        return None
    return min(w)


def zerlege_gerade(P, poly) -> Optional[List[List[int]]]:
    """Beste Zerlegung eines Polygons mit gerader Eckenzahl in Quads (nur
    Diagonalen, groesster kleinster Winkel). None, wenn keine gute geht."""
    n = len(poly)
    if n % 2 or n < 4:
        return None
    if n == 4:
        return [list(poly)] if guete(P, poly) is not None else None
    memo: Dict[tuple, tuple] = {}

    def best(i, j):
        # Teilpolygon poly[i..j] (die Kante j -> i schliesst), j - i ungerade
        if j - i == 1:
            return (float("inf"), [])
        key = (i, j)
        if key in memo:
            return memo[key]
        res = (-1.0, None)
        for a in range(i + 1, j, 2):
            for b in range(a + 1, j, 2):
                q = [poly[i], poly[a], poly[b], poly[j]]
                g = guete(P, q)
                if g is None:
                    continue
                l1, l2, l3 = best(i, a), best(a, b), best(b, j)
                if l1[1] is None or l2[1] is None or l3[1] is None:
                    continue
                m = min(g, l1[0], l2[0], l3[0])
                if m > res[0]:
                    res = (m, [q] + l1[1] + l2[1] + l3[1])
        memo[key] = res
        return res
    _g, qs = best(0, n - 1)
    return qs if qs else None


def _teile_quad(q, x, y):
    """Die zwei Zerlegungen des Quads q (mit der Kante y -> x): je
    (Dreieck an der Kante y -> x, uebriges Dreieck)."""
    i = q.index(y)
    A, B, C, D = q[i], q[(i + 1) % 4], q[(i + 2) % 4], q[(i + 3) % 4]
    return [([A, B, C], [A, C, D]), ([A, B, D], [B, C, D])]


def vereinige(r, s, x, y) -> Optional[list]:
    """Polygone r (mit der Kante x -> y) und s (mit y -> x) an der
    gemeinsamen Kante vereinigen; None, wenn sie nicht passen oder ein
    Punkt doppelt vorkaeme."""
    try:
        i = r.index(y)
        j = s.index(x)
    except ValueError:
        return None
    r_ = list(r[i:]) + list(r[:i])          # y ... x
    s_ = list(s[j:]) + list(s[:j])          # x ... y
    if r_[-1] != x or s_[-1] != y:
        return None
    out = r_ + s_[1:-1]
    if len(set(out)) != len(out):
        return None
    return out


def naehte(F: Sequence[Sequence[int]], T: Sequence[Sequence[int]]) -> set:
    """Ab 1.55: Kanten (Paare von Punktnummern, kleinere zuerst), an denen
    die beiden Polygone verschiedene Eckennummern tragen -- `T` je Polygon
    je Ecke z. B. die UV-Nummer: an einer UV-Naht (Zylinder, Kugel) hat
    derselbe Punkt auf beiden Seiten eine andere UV. Ueber eine solche
    Kante gepaart, laege ein Quad quer ueber der ganzen UV-Insel."""
    seite: Dict[tuple, tuple] = {}
    out = set()
    for f, t in zip(F, T):
        n = len(f)
        for k in range(n):
            a, b = f[k], f[(k + 1) % n]
            ta, tb = t[k], t[(k + 1) % n]
            key = (a, b) if a < b else (b, a)
            uv = (ta, tb) if a < b else (tb, ta)
            alt = seite.get(key)
            if alt is None:
                seite[key] = uv
            elif alt != uv:
                out.add(key)
    return out


def aufraeumen(P, F: Sequence[Sequence[int]], gruppe=None, fest=(),
               tiefe: Optional[int] = None, sperre=()):
    """Ungerade Polygone paaren und gerade N-Gons teilen (siehe oben).

    `P` Punkte (n, 3); `F` Polygone (Punktnummern ab 0, gleicher Umlauf);
    `gruppe` je Polygon eine Gruppe (nur innerhalb einer Gruppe wird
    gepaart, z. B. die CAD-Flaeche); `fest` Polygone, die bleiben;
    `sperre` (ab 1.55) Kanten (Paare von Punktnummern), ueber die nicht
    gepaart wird (harte Kanten, UV-Naehte).

    Rueckgabe (Polygone, Quellen, Kennzahlen): Quellen je neuem Polygon die
    Nummern der alten Polygone in `F`, aus denen es besteht (das mit den
    meisten Ecken zuerst)."""
    tiefe = TIEFE if tiefe is None else tiefe
    P = np.asarray(P, float)
    F = [list(f) for f in F]
    n0 = len(F)
    gruppe = list(gruppe) if gruppe is not None else [0] * n0
    fest = set(fest)
    sperre = {(min(a, b), max(a, b)) for a, b in sperre}
    quellen = [frozenset([i]) for i in range(n0)]
    lebt = [True] * n0
    besitzer: Dict[tuple, int] = {}
    for i, f in enumerate(F):
        for k in range(len(f)):
            besitzer[(f[k], f[(k + 1) % len(f)])] = i
    zahl = {"ngons_vorher": sum(1 for f in F if len(f) > 4),
            "dreiecke_vorher": sum(1 for f in F if len(f) == 3),
            "gepaart": 0, "geteilt": 0}

    def neu_poly(poly, qu, gr):
        F.append(list(poly))
        quellen.append(qu)
        gruppe.append(gr)
        lebt.append(True)
        i = len(F) - 1
        for k in range(len(poly)):
            besitzer[(poly[k], poly[(k + 1) % len(poly)])] = i

    def weg(i):
        lebt[i] = False
        f = F[i]
        for k in range(len(f)):
            if besitzer.get((f[k], f[(k + 1) % len(f)])) == i:
                del besitzer[(f[k], f[(k + 1) % len(f)])]

    def ungerade(i):
        return lebt[i] and len(F[i]) % 2 == 1 and (i not in fest or FEST_PAARE)

    # 1. ungerade Polygone paaren -- in fester Reihenfolge (die Nummern),
    # damit dasselbe Netz immer dasselbe Ergebnis gibt
    aenderung = True
    while aenderung:
        aenderung = False
        for start in range(len(F)):
            if not ungerade(start):
                continue
            gr = gruppe[start]
            if start in fest:
                # festes ungerades Polygon: nur mit einem ungeraden direkten
                # Nachbarn derselben Gruppe (zwei Dreiecke an einer Ecke ->
                # Eckquad); das Ergebnis bleibt fest
                f = F[start]
                for k in range(len(f)):
                    x, y = f[k], f[(k + 1) % len(f)]
                    p = besitzer.get((y, x))
                    if p is None or p == start or not lebt[p] \
                            or gruppe[p] != gr or len(F[p]) % 2 == 0 \
                            or (not FEST_FREI and p not in fest) \
                            or (min(x, y), max(x, y)) in sperre:
                        continue
                    ganz = vereinige(f, F[p], x, y)
                    qs = zerlege_gerade(P, ganz) if ganz is not None else None
                    if qs is None:
                        continue
                    weg(start)
                    weg(p)
                    for q in qs:
                        neu_poly(q, quellen[start] | quellen[p], gr)
                        fest.add(len(F) - 1)
                    zahl["gepaart_fest"] = zahl.get("gepaart_fest", 0) + 1
                    aenderung = True
                    break
                continue
            # Zustand: (offenes Polygon, Herkunft, Schritte, benutzt)
            schlange = deque([(F[start], start, [], frozenset([start]))])
            treffer = None
            zustaende = 0
            gesehen = set()
            while schlange and treffer is None and zustaende < ZUSTAENDE:
                zustaende += 1
                r, von, schritte, benutzt = schlange.popleft()
                if len(schritte) > tiefe:
                    continue
                m = len(r)
                for k in range(m):
                    x, y = r[k], r[(k + 1) % m]
                    p = besitzer.get((y, x))
                    if p is None or p in benutzt or not lebt[p] or p in fest \
                            or gruppe[p] != gr or (min(x, y), max(x, y)) in sperre:
                        continue
                    nachbar = F[p]
                    if len(nachbar) % 2 == 1:
                        ganz = vereinige(r, nachbar, x, y)
                        if ganz is None:
                            continue
                        qs = zerlege_gerade(P, ganz)
                        if qs is None:
                            continue
                        treffer = (schritte + [(qs, (von, p))], benutzt | {p})
                        break
                    if len(nachbar) != 4:
                        continue
                    for a, b in _teile_quad(nachbar, x, y):
                        schl = (p, tuple(sorted(b)))
                        if schl in gesehen:
                            continue
                        neu_q = vereinige(r, a, x, y)
                        if neu_q is None:
                            continue
                        qs = zerlege_gerade(P, neu_q)
                        if qs is None:
                            continue
                        gesehen.add(schl)
                        schlange.append((b, p, schritte + [(qs, (von, p))],
                                         benutzt | {p}))
            if treffer is None:
                continue
            schritte, benutzt = treffer
            for i in benutzt:
                weg(i)
            for qs, (a, b) in schritte:
                for q in qs:
                    neu_poly(q, quellen[a] | quellen[b], gruppe[b])
            zahl["gepaart"] += 1
            aenderung = True
    # 2. gerade N-Gons teilen
    for i in range(len(F)):
        if not lebt[i] or i in fest or len(F[i]) < 6 or len(F[i]) % 2:
            continue
        qs = zerlege_gerade(P, F[i])
        if qs is None:
            continue
        weg(i)
        for q in qs:
            neu_poly(q, quellen[i], gruppe[i])
        zahl["geteilt"] += 1
    out_f, out_q = [], []
    alt = [set(f) for f in F[:n0]]
    for i in range(len(F)):
        if not lebt[i]:
            continue
        f = F[i]
        qs_ = sorted(quellen[i], key=lambda j: (-sum(1 for v in f if v in alt[j]), j))
        out_f.append(f)
        out_q.append(qs_)
    zahl["ngons"] = sum(1 for f in out_f if len(f) > 4)
    zahl["dreiecke"] = sum(1 for f in out_f if len(f) == 3)
    return out_f, out_q, zahl
