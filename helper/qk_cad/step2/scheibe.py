# -*- coding: utf-8 -*-
"""step2.scheibe -- runde Deckel als Quad-Gitter (qk_cad 1.49).

Rueckmeldung (12.10.2026, Bild eines Raendelknopf-Deckels mit freiem Netz und
eines Zylinderdeckels mit Gitter): "koennte sowas auch als quad grid
geloest werden?"

Ein glatter runder Deckel wird schon als Raster vernetzt
(`step2.ebene_raster`, Layout "scheibe": Quadrat in der Mitte, vier
Felder darum). Ein Umriss mit Ecken -- Raendel, Zaehne, Vieleck mit vielen
Ecken -- faellt dort heraus (einspringende Ecken) und kam bis 1.48.3 ins
freie Netz (`step2.ebene`): Zellen ohne Ordnung, viele Pole.

Hier ein Gitter wie von Hand (Grid Fill):

1. **Sternfoermig und rund:** eine Randschleife, von ihrer Mitte aus
   ueberall sichtbar (Winkel steigen rundum), Radius hoechstens
   `RUND_MAX` mal schwankend.
1a. **Zahnkranz (Raendel):** liegt jeder Randpunkt auf dem Kopf- oder dem
   Fusskreis und hat jeder Kopf zwei Punkte, wird jeder Zahn ein Quad
   (Flanke, Kopf, Flanke, Sehne) und das Vieleck der Fusspunkte innen wie
   ein glatter Deckel vernetzt (`_zahnkranz`). Knopf der Kundenmodell: 36 Zaehne
   -> 36 Zahn-Quads + Lage + Gitter 9 x 9, nur die vier Gitterecken sind
   Pole.
2. **Kranz:** vom Rand nach innen Lagen auf Kreisen um die Mitte, jede
   ein Uebergang 2:1 (je vier Abschnitte werden zwei, sechs Quads -- wie
   `ebene._lage` "halb"), solange die Abschnitte dabei nicht groesser
   werden als das Groessenfeld dort erlaubt. Die erste Lage faengt die
   Zaehne auf: Ihre inneren Punkte liegen schon auf einem Kreis.
   Beginnt ein Zahn an einer Ecke, beginnen die Bloecke dort (jeder Zahn
   gleich).
3. **Gitter:** im innersten Kreis (Zahl der Punkte gerade) ein Raster aus
   transfiniter Interpolation (Coons), Seiten a, b, a, b mit a + b = halbe
   Punktzahl, Ecken auf den Diagonalen; dann geglaettet.
4. **Ring mit Nabe** (`vernetze_ring`): Zahnkranz aussen, rundes Loch um
   dieselbe Mitte. Zahn-Quads, dann Baender auf Kreisen bis zum Loch, je
   Band hoechstens 2:1 (Bloecke 4 -> 2 bzw. 2 -> 4 Abschnitte gleichmaessig
   verteilt, dazwischen 1:1). Knopf der Kundenmodell, Ringseite: 36 Fusspunkte ->
   24 -> 16 an der Nabe.

Jedes Polygon muss konvex sein, sonst ScheibeError (dann wie bisher frei).
Reines Python, ohne CAD-Kernel testbar.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

#: An (ab 1.49).
SCHEIBE = True
#: Radius am Rand hoechstens so viel mal verschieden (Raendel: 7,6 / 7,27).
RUND_MAX = 1.35
#: Mindestens so viele Randpunkte (darunter reicht das freie Netz).
MIN_PUNKTE = 12
#: Innerster Kreis: mindestens so viele Punkte (Gitter 2 x 2 bei 8).
MIN_KERN = 8
#: ... und mindestens dieser Anteil des kleinsten Randradius bleibt fuer
#: das Gitter (sonst werden die Lagen zu flach).
KERN_RADIUS = 0.3
#: Hoehe einer Uebergangslage in Abschnittslaengen (wie ebene._lage).
LAGE_HOEHE = 2.0
#: Hoechstens so viel mal so viele Polygone wie das freie Netz (sonst bleibt
#: es frei). GEMESSEN (12.10.2026): Kreise 32/48/64 Punkte 96/108/160 gegen
#: 72/141/197; Raendeldeckel der Kundenmodell mit Bloecken 2:1 (erste Fassung) 291
#: gegen 190 (1,5), als Zahnkranz 153 gegen 184; ein unregelmaessig geteilter
#: Raendel 460 gegen 219 (2,1 -- bleibt frei).
MEHR = 1.6
#: Innerster Kreis hoechstens so viele Punkte (Gitter hoechstens 10 x 10);
#: mehr Randpunkte (Raendel) werden vorher 2:1 abgebaut.
KERN_MAX = 40
#: Hoehe der Randlage (ohne Uebergang) in Abschnittslaengen.
RING_HOEHE = 1.0
#: Glaetten des Gitters (Runden, nur innere Gitterpunkte) ...
GLAETTEN = 20
#: ... dann aller neuen Punkte, solange alles konvex bleibt.
GLAETTEN_ALLE = 5
#: Kleinster Innenwinkel eines Polygons (Grad).
MIN_WINKEL = 8.0
#: Zwei Randpunkte mit fast gleichem Winkel (radiale Flanke): die Lagen
#: verteilen ihre Punkte dann nach der Bogenlaenge (Bogenmass).
WINKEL_MIN = 1e-3
#: Immer nach der Bogenlaenge (gleichmaessige Kreise auch bei Zaehnen).
BOGEN_WINKEL = True
#: Zahnkranz: je Zahn ein Quad (Fuss, Kopf, Kopf, Fuss), innen das Vieleck
#: der Fusspunkte. GEMESSEN (12.10.2026, Knopf der Kundenmodell, Deckel f0143:
#: 36 Zaehne, Kopf zwei Punkte, Fuss einer, 108 Randpunkte): 2:1-Bloecke
#: ueber vier Abschnitte passen nicht zu drei Punkten je Zahn -- 291 Quads,
#: 82 Pole mit Wertigkeit 3 und 37 mit 6; frei 1.48.3: 184 Quads, 38 Pole.
ZAHNKRANZ = True
#: Zaehne: Kopf und Fuss radial mindestens so weit auseinander (Anteil des
#: mittleren Randabschnitts), sonst ist der Rand glatt.
ZAHN_TIEFE = 0.3
#: Jeder Randpunkt auf Kopf- oder Fusskreis, Abweichung hoechstens dieser
#: Anteil der Zahnhoehe.
ZAHN_TOL = 0.2
#: Mindestens so viele Zaehne.
MIN_ZAEHNE = 8
#: Ring: Zahnkranz aussen, rundes Loch in der Mitte (Raendelknopf mit Nabe).
#: Zahn-Quads, dann Baender auf Kreisen bis zum Loch; je Band hoechstens
#: 2:1, die Bloecke (4 -> 2 bzw. 2 -> 4 Abschnitte) gleichmaessig verteilt,
#: dazwischen Quads 1:1 -- so treffen sich keine zwei Bloecke (keine
#: Wertigkeit 6). GEMESSEN (12.10.2026, Knopf der Kundenmodell, Ringseite f0145: 36
#: Fusspunkte, Nabe 16): frei 1.48.3 148 Quads, 14 Pole, Innenwinkel 13 bis
#: 174 Grad; als Ring 116 Quads (36 -> 24 -> 16), 32 Pole mit 3 oder 5
#: Kanten, 43 bis 134 Grad.
ZAHNRING = True
#: Loch: Mitte hoechstens so weit von der Mitte des Zahnkranzes (Anteil des
#: Lochradius), Radius hoechstens RUND_MAX mal schwankend.
LOCH_MITTE = 0.15
#: Glaetten der neuen Punkte im Ring auf ihren Kreisen (Runden, nur solange
#: alles konvex). GEMESSEN (12.10.2026, Ringseite f0145): ohne 116 Quads,
#: kleinster Winkel 43 Grad, Bloecke symmetrisch; 10 Runden 38 Grad, Bloecke
#: schief -- aus.
GLAETTEN_RING = 0


class ScheibeError(ValueError):
    pass


def _flaeche_mitte(P) -> Tuple[float, float, float]:
    a = cx = cy = 0.0
    n = len(P)
    for i in range(n):
        x0, y0 = P[i]
        x1, y1 = P[(i + 1) % n]
        c = x0 * y1 - x1 * y0
        a += c
        cx += (x0 + x1) * c
        cy += (y0 + y1) * c
    a *= 0.5
    if abs(a) < 1e-30:
        return 0.0, 0.0, 0.0
    return a, cx / (6.0 * a), cy / (6.0 * a)


def _konvex(q, xy) -> bool:
    n = len(q)
    s_min = math.sin(math.radians(MIN_WINKEL))
    for i in range(n):
        a, b, c = xy[q[i - 1]], xy[q[i]], xy[q[(i + 1) % n]]
        e1 = (a[0] - b[0], a[1] - b[1])
        e2 = (c[0] - b[0], c[1] - b[1])
        l1, l2 = math.hypot(*e1), math.hypot(*e2)
        if l1 <= 0 or l2 <= 0:
            return False
        if (e2[0] * e1[1] - e2[1] * e1[0]) / (l1 * l2) < s_min:
            return False
    return True


def pruefe(punkte, loop) -> Optional[dict]:
    """Mitte, Winkel, Radien, wenn die Schleife eine runde, sternfoermige
    Scheibe umschliesst; sonst None."""
    n = len(loop)
    if n < MIN_PUNKTE or n % 2:
        return None
    P = [tuple(punkte[i]) for i in loop]
    a, cx, cy = _flaeche_mitte(P)
    if a <= 0:
        return None
    th, rho = [], []
    for x, y in P:
        th.append(math.atan2(y - cy, x - cx))
        rho.append(math.hypot(x - cx, y - cy))
    if min(rho) <= 0 or max(rho) > RUND_MAX * min(rho):
        return None
    summe = 0.0
    d_min = math.pi
    for k in range(n):
        d = (th[(k + 1) % n] - th[k]) % (2 * math.pi)
        if d > 2 * math.pi - 1e-7:
            d = 0.0                         # gleicher Winkel (Rundung)
        if d >= math.pi:
            return None
        d_min = min(d_min, d)
        summe += d
    if abs(summe - 2 * math.pi) > 1e-6:
        return None
    if BOGEN_WINKEL or d_min < WINKEL_MIN:
        # Winkel der neuen Lagen nach der Bogenlaenge des Rands: Zaehne mit
        # steilen Flanken haben sonst Punkte fast gleichen Winkels, und die
        # Kreise darunter werden ungleich geteilt
        L = [math.hypot(P[(k + 1) % n][0] - P[k][0], P[(k + 1) % n][1] - P[k][1])
             for k in range(n)]
        U = sum(L)
        if U <= 0:
            return None
        th_neu, acc = [], 0.0
        for k in range(n):
            th_neu.append(th[0] + 2 * math.pi * acc / U)
            acc += L[k]
        th = th_neu
    return {"mitte": (cx, cy), "winkel": th, "radius": rho, "flaeche": a}


def _ecken(P) -> List[bool]:
    """Ecke = Knick ueber 20 Grad (fuer den Beginn der Bloecke)."""
    n = len(P)
    out = []
    for k in range(n):
        a, b, c = P[k - 1], P[k], P[(k + 1) % n]
        d1 = (b[0] - a[0], b[1] - a[1])
        d2 = (c[0] - b[0], c[1] - b[1])
        w = abs(math.atan2(d1[0] * d2[1] - d1[1] * d2[0], d1[0] * d2[0] + d1[1] * d2[1]))
        out.append(w > math.radians(20.0))
    return out


def _zahnkranz(punkte, loop) -> Optional[Tuple[list, list]]:
    """Zahnkranz (Raendel): jeder Randpunkt liegt auf dem Kopf- oder dem
    Fusskreis, jeder Kopf hat zwei Punkte, jeder Fuss gleich viele (einen
    oder zwei). Dann ist jeder Zahn ein Quad (Fuss davor, Kopf, Kopf, Fuss
    danach) -- Flanke, Kopf, Flanke und die Sehne innen --, und innen bleibt
    das Vieleck der Fusspunkte. Rueckgabe (Quads, innere Schleife) oder None."""
    if not ZAHNKRANZ:
        return None
    info = pruefe(punkte, loop)
    if info is None:
        return None
    n = len(loop)
    rho = info["radius"]
    r0, r1 = min(rho), max(rho)
    P = [tuple(punkte[i]) for i in loop]
    s0 = sum(math.hypot(P[(k + 1) % n][0] - P[k][0], P[(k + 1) % n][1] - P[k][1])
             for k in range(n)) / n
    if r1 - r0 < ZAHN_TIEFE * s0:
        return None
    tol = ZAHN_TOL * (r1 - r0)
    kopf = []
    for r in rho:
        if r1 - r <= tol:
            kopf.append(True)
        elif r - r0 <= tol:
            kopf.append(False)
        else:
            return None                     # Punkt auf halber Hoehe
    if all(kopf) or not any(kopf):
        return None
    s = next(k for k in range(n) if kopf[k] and not kopf[k - 1])
    laeufe = []                             # (Kopf?, Punkte) ab einem Kopf
    k = 0
    while k < n:
        art, L = kopf[(s + k) % n], 0
        while k < n and kopf[(s + k) % n] == art:
            L += 1
            k += 1
        laeufe.append((art, L))
    koepfe = [L for a, L in laeufe if a]
    fuesse = [L for a, L in laeufe if not a]
    if (set(koepfe) != {2} or len(set(fuesse)) != 1 or fuesse[0] not in (1, 2)
            or len(koepfe) < MIN_ZAEHNE):
        return None
    xy = [tuple(p) for p in punkte]
    quads, innen = [], []
    for k in range(n):
        j = (s + k) % n
        if not kopf[j]:
            innen.append(loop[j])
        elif not kopf[j - 1]:               # Kopf beginnt: Zahn-Quad
            q = [loop[j - 1], loop[j], loop[(j + 1) % n], loop[(j + 2) % n]]
            if not _konvex(q, xy):
                return None
            quads.append(q)
    return quads, innen


def _plan_zahlen(n_a, n_i) -> Optional[List[int]]:
    """Punktzahlen der Kreise vom Fusskreis (n_a) bis zum Loch (n_i): je
    Band hoechstens 2:1 und gerade Differenz, moeglichst gleiche
    Verhaeltnisse. None, wenn es nicht aufgeht."""
    if n_a == n_i:
        return [n_a, n_i]
    fein, grob = max(n_a, n_i), min(n_a, n_i)
    for b in range(1, 6):
        q = (grob / float(fein)) ** (1.0 / b)
        if q < 0.5 - 1e-9:
            continue
        z = [fein] + [int(round(fein * q ** s / 2.0)) * 2 for s in range(1, b)] + [grob]
        if all(z[s + 1] <= z[s] and 2 * z[s + 1] >= z[s] and (z[s] - z[s + 1]) % 2 == 0
               for s in range(b)):
            return z if n_a >= n_i else z[::-1]
    return None


def _band_elemente(n, m, start) -> List[Tuple[str, int, int]]:
    """Elemente eines Bands von Kreis A (n Abschnitte) zu Kreis B (m):
    (Art, erster Abschnitt auf A, erster auf B) im Umlauf ab `start`. Art
    "b": Block (4 -> 2 Abschnitte, wenn n > m, sonst 2 -> 4), gleichmaessig
    verteilt; "e": ein Abschnitt 1:1."""
    if n == m:
        return [("e", (start + i) % n, i) for i in range(n)]
    red = n > m
    k = abs(n - m) // 2
    la, lb = (4, 2) if red else (2, 4)
    beginn = {(start + int(round(j * n / float(k)))) % n for j in range(k)}
    if len(beginn) != k:
        raise ScheibeError("Bloecke fallen zusammen")
    els, i, b = [], 0, 0
    while i < n:
        a0 = (start + i) % n
        if a0 in beginn:
            els.append(("b", a0, b))
            i += la
            b += lb
        else:
            els.append(("e", a0, b))
            i += 1
            b += 1
    if i != n or b != m:
        raise ScheibeError("Band geht nicht auf")
    return els


def _dw(a, b) -> float:
    return (a - b + math.pi) % (2 * math.pi) - math.pi


def _mittel_w(a, b) -> float:
    return a + 0.5 * _dw(b, a)


def _innen_winkel(wA, els, n, m, red) -> List[float]:
    """Winkel der Punkte auf Kreis B, wie sie die Elemente von A her legen."""
    wB = [0.0] * m
    for art, a0, b0 in els:
        if art == "e":
            wB[b0 % m] = wA[a0 % n]
        elif red:
            wB[b0 % m] = wA[a0 % n]
            wB[(b0 + 1) % m] = wA[(a0 + 2) % n]
        else:
            w0, w1, w2 = wA[a0 % n], wA[(a0 + 1) % n], wA[(a0 + 2) % n]
            for j, w in enumerate((w0, _mittel_w(w0, w1), w1, _mittel_w(w1, w2))):
                wB[(b0 + j) % m] = w
    return wB


def _ring_gleich(wA, els, n, m) -> List[float]:
    """Winkel eines freien Zwischenkreises: gleichmaessig verteilt, gedreht
    so, dass die Elemente von A her am wenigsten verdreht sind."""
    sx = sy = 0.0
    for _art, a0, b0 in els:
        d = wA[a0 % n] - 2 * math.pi * b0 / m
        sx += math.cos(d)
        sy += math.sin(d)
    phi = math.atan2(sy, sx)
    return [phi + 2 * math.pi * j / m for j in range(m)]


def vernetze_ring(punkte, loops, h_max=None, gradient=0.5) -> Tuple[list, list]:
    """Ring: aussen ein Zahnkranz (`_zahnkranz`), innen ein rundes Loch um
    dieselbe Mitte. Je Zahn ein Quad, dann Baender auf Kreisen vom Fusskreis
    bis zum Loch (`_plan_zahlen`, `_band_elemente`); Anfang der Bloecke und
    Zuordnung zum Loch so, dass die Kreise am wenigsten verdreht sind.
    `loops`: Umriss gegen, Loch im Uhrzeigersinn. Rueckgabe wie `vernetze`;
    ScheibeError, wenn es nicht passt."""
    if not (ZAHNKRANZ and ZAHNRING) or len(loops) != 2:
        raise ScheibeError("kein Ring")
    zk = _zahnkranz(punkte, loops[0])
    if zk is None:
        raise ScheibeError("aussen kein Zahnkranz")
    quads, fuss = list(zk[0]), zk[1]
    xy = [tuple(p) for p in punkte]
    loch = list(loops[1])[::-1]
    _a, cx, cy = _flaeche_mitte([xy[i] for i in loops[0]])
    a_l, lx, ly = _flaeche_mitte([xy[i] for i in loch])
    if a_l <= 0:
        raise ScheibeError("Loch falsch herum")
    r_l = [math.hypot(xy[i][0] - cx, xy[i][1] - cy) for i in loch]
    r_f = [math.hypot(xy[i][0] - cx, xy[i][1] - cy) for i in fuss]
    r_i, r_a = sum(r_l) / len(r_l), sum(r_f) / len(r_f)
    if math.hypot(lx - cx, ly - cy) > LOCH_MITTE * r_i:
        raise ScheibeError("Loch nicht in der Mitte")
    if min(r_l) <= 0 or max(r_l) > RUND_MAX * min(r_l):
        raise ScheibeError("Loch nicht rund")
    if max(r_l) >= 0.95 * min(r_f):
        raise ScheibeError("kein Platz zwischen Fusskreis und Loch")
    zahlen = _plan_zahlen(len(fuss), len(loch))
    if zahlen is None:
        raise ScheibeError("Zahlen %d -> %d gehen nicht auf" % (len(fuss), len(loch)))
    # Hoehe je Band wie von Hand: Uebergang zwei Lagen, 1:1 eine (in
    # Abschnittslaengen); mehr Platz -> Lagen 1:1 am groben Ende, viel
    # weniger -> frei
    r_m = 0.5 * (r_a + r_i)

    def hoehen(z):
        return [(LAGE_HOEHE if z[s] != z[s + 1] else RING_HOEHE)
                * 0.5 * (2 * math.pi * r_m / z[s] + 2 * math.pi * r_m / z[s + 1])
                for s in range(len(z) - 1)]
    luecke = r_a - r_i
    s_grob = 2 * math.pi * r_m / min(zahlen)
    if luecke > sum(hoehen(zahlen)) + s_grob:
        extra = int(round((luecke - sum(hoehen(zahlen))) / s_grob))
        if zahlen[-1] <= zahlen[0]:
            zahlen = zahlen + [zahlen[-1]] * extra
        else:
            zahlen = [zahlen[0]] * extra + zahlen
    if luecke < 0.25 * sum(hoehen(zahlen)):
        raise ScheibeError("zu eng fuer die Uebergaenge")
    b = len(zahlen) - 1
    gew = hoehen(zahlen)
    radien = [r_a]
    for s in range(b):
        radien.append(radien[-1] - luecke * gew[s] / sum(gew))
    radien[-1] = r_i

    def winkel(i):
        return math.atan2(xy[i][1] - cy, xy[i][0] - cx)
    w_fuss = [winkel(i) for i in fuss]
    w_loch = [winkel(i) for i in loch]
    n_i = len(loch)

    # Anfaenge der Bloecke (erstes und letztes Band) und Versatz am Loch:
    # kleinste Verdrehung (Summe der Winkelabstaende im Quadrat)
    best = None
    for s0 in range(zahlen[0] if b > 1 else 1):
        wA = w_fuss
        anf = [s0] + [0] * (b - 1)
        for s in range(b - 1):
            n_, m_ = zahlen[s], zahlen[s + 1]
            els = _band_elemente(n_, m_, anf[s])
            wA = _ring_gleich(wA, els, n_, m_)
        n_, m_ = zahlen[b - 1], zahlen[b]
        for s_l in range(n_):
            els = _band_elemente(n_, m_, s_l)
            wB = _innen_winkel(wA, els, n_, m_, n_ > m_)
            for t in range(n_i):
                k = sum(_dw(wB[j], w_loch[(t + j) % n_i]) ** 2 for j in range(m_))
                if best is None or k < best[0]:
                    best = (k, anf[:b - 1] + [s_l], t)
    _k, anf, t = best

    def neu(r, w):
        xy.append((cx + r * math.cos(w), cy + r * math.sin(w)))
        return len(xy) - 1
    A, wA = list(fuss), list(w_fuss)
    for s in range(b):
        n_, m_ = zahlen[s], zahlen[s + 1]
        red = n_ > m_
        els = _band_elemente(n_, m_, anf[s])
        if s == b - 1:
            wB = [w_loch[(t + j) % n_i] for j in range(m_)]
        else:
            wB = _ring_gleich(wA, els, n_, m_)
        rA, rB = radien[s], radien[s + 1]
        rM = 0.5 * (rA + rB)
        if s == b - 1:
            B = [loch[(t + j) % n_i] for j in range(m_)]
        else:
            B = [neu(rB, wB[j]) for j in range(m_)]
        for art, a0, b0 in els:
            if art == "e":
                quads.append([A[a0 % n_], A[(a0 + 1) % n_], B[(b0 + 1) % m_], B[b0 % m_]])
            elif red:
                p = [A[(a0 + i) % n_] for i in range(5)]
                w = [wA[(a0 + i) % n_] for i in range(5)]
                q0, q2, q4 = B[b0 % m_], B[(b0 + 1) % m_], B[(b0 + 2) % m_]
                v0, v2, v4 = wB[b0 % m_], wB[(b0 + 1) % m_], wB[(b0 + 2) % m_]
                m1 = neu(rM, _mittel_w(w[1], _mittel_w(v0, v2)))
                x2 = neu(rM, _mittel_w(w[2], v2))
                m3 = neu(rM, _mittel_w(w[3], _mittel_w(v2, v4)))
                quads += [[p[0], p[1], m1, q0], [p[1], p[2], x2, m1],
                          [p[2], p[3], m3, x2], [p[3], p[4], q4, m3],
                          [q0, m1, x2, q2], [x2, m3, q4, q2]]
            else:
                P = [A[(a0 + i) % n_] for i in range(3)]
                Q = [B[(b0 + i) % m_] for i in range(5)]
                wq = [wB[(b0 + i) % m_] for i in range(5)]
                wp = [wA[(a0 + i) % n_] for i in range(3)]
                M1 = neu(rM, _mittel_w(wq[1], _mittel_w(wp[0], wp[1])))
                X2 = neu(rM, _mittel_w(wq[2], wp[1]))
                M3 = neu(rM, _mittel_w(wq[3], _mittel_w(wp[1], wp[2])))
                quads += [[Q[0], Q[1], M1, P[0]], [Q[1], Q[2], X2, M1],
                          [Q[2], Q[3], M3, X2], [Q[3], Q[4], P[2], M3],
                          [P[0], M1, X2, P[1]], [X2, M3, P[2], P[1]]]
        A, wA = B, wB
    # gegen den Uhrzeigersinn
    for j, q in enumerate(quads):
        if sum(xy[q[i]][0] * xy[q[(i + 1) % 4]][1] - xy[q[(i + 1) % 4]][0] * xy[q[i]][1]
               for i in range(4)) < 0:
            quads[j] = q[::-1]
    _glaetten_kreis(quads, xy, len(punkte), cx, cy, GLAETTEN_RING)
    for q in quads:
        if not _konvex(q, xy):
            raise ScheibeError("Polygon nicht konvex")
    return xy, quads


def _glaetten_kreis(quads, xy, n_fest, cx, cy, runden) -> None:
    """Neue Punkte (ab n_fest) zur Mitte ihrer Nachbarn, aber auf ihrem
    Kreis um (cx, cy) -- die Kreise bleiben rund, nur die Teilung wird
    gleichmaessiger. Nur, solange die Polygone daran konvex bleiben."""
    nb, an = {}, {}
    for k, q in enumerate(quads):
        for i in range(len(q)):
            a, b = q[i], q[(i + 1) % len(q)]
            nb.setdefault(a, set()).add(b)
            nb.setdefault(b, set()).add(a)
            an.setdefault(a, []).append(k)
    for _r in range(runden):
        for p in nb:
            if p < n_fest:
                continue
            r = math.hypot(xy[p][0] - cx, xy[p][1] - cy)
            mx = sum(xy[q][0] for q in nb[p]) / len(nb[p])
            my = sum(xy[q][1] for q in nb[p]) / len(nb[p])
            w = math.atan2(my - cy, mx - cx)
            alt = xy[p]
            xy[p] = (cx + r * math.cos(w), cy + r * math.sin(w))
            if not all(_konvex(quads[k], xy) for k in an[p]):
                xy[p] = alt


def vernetze(punkte, loop, h_max=None, gradient=0.5) -> Tuple[list, list]:
    """Quad-Gitter fuer eine runde Scheibe. `punkte`: alle Randpunkte (x, y),
    `loop`: ihre Nummern gegen den Uhrzeigersinn. Rueckgabe (Punkte: Rand
    zuerst mit unveraenderten Nummern, dann neue; Quads). ScheibeError,
    wenn es nicht passt. Zahnkranz: je Zahn ein Quad, dann das Vieleck der
    Fusspunkte wie eine glatte Scheibe. Sonst erst ohne, dann mit einer
    Lage 1:1 am Rand (faengt Zaehne auf, deren Teilung nicht zu den Bloecken
    passt)."""
    zk = _zahnkranz(punkte, loop)
    if zk is not None:
        try:
            xy, quads = _vernetze(punkte, zk[1], h_max, gradient, erst_ring=False)
            return xy, zk[0] + quads
        except ScheibeError:
            pass
    P = [tuple(punkte[i]) for i in loop]
    ecken = _ecken(P)
    # Uebergaenge direkt am Rand nur, wenn die Bloecke zu vier Abschnitten
    # ueberall gleich liegen: glatter Rand oder lauter Ecken (jeder Zahn
    # gleich, Zahl durch 4 teilbar) -- sonst erst eine Lage 1:1.
    direkt = (not any(ecken)) or (all(ecken) and len(P) % 4 == 0)
    if direkt:
        try:
            return _vernetze(punkte, loop, h_max, gradient, erst_ring=False)
        except ScheibeError:
            pass
    return _vernetze(punkte, loop, h_max, gradient, erst_ring=True)


def _vernetze(punkte, loop, h_max, gradient, erst_ring) -> Tuple[list, list]:
    info = pruefe(punkte, loop)
    if info is None:
        raise ScheibeError("keine runde Scheibe")
    cx, cy = info["mitte"]
    th, rho = info["winkel"], info["radius"]
    n = len(loop)
    xy = [tuple(p) for p in punkte]
    P = [xy[i] for i in loop]
    seg = [math.hypot(P[(k + 1) % n][0] - P[k][0], P[(k + 1) % n][1] - P[k][1])
           for k in range(n)]
    s0 = sum(seg) / n
    r_min = min(rho)
    r_mitt = sum(rho) / n
    if h_max is None:
        h_max = 0.25 * 2.0 * r_mitt

    def h_erlaubt(r):
        return min(h_max, s0 + gradient * max(0.0, r_mitt - r))

    # Blockbeginn an einer Ecke (Zaehne gleich), sonst bei Winkel ~ 0
    ecken = _ecken(P)
    start = 0
    if any(ecken):
        start = ecken.index(True)
    quads: List[List[int]] = []
    # aktuelle Lage: Knotennummern und Winkel; Radius je Knoten
    akt = [loop[(start + k) % n] for k in range(n)]
    akt_w = [th[(start + k) % n] for k in range(n)]
    akt_r = [rho[(start + k) % n] for k in range(n)]
    r_akt = min(akt_r)

    def neu(r, w):
        xy.append((cx + r * math.cos(w), cy + r * math.sin(w)))
        return len(xy) - 1

    ring_davor = set()
    if erst_ring and max(akt_r) > 1.001 * r_akt:
        # eine Lage 1:1 vom gezahnten Rand auf einen Kreis
        r_neu = r_akt - RING_HOEHE * s0
        if r_neu < KERN_RADIUS * r_min:
            raise ScheibeError("kein Platz fuer die Randlage")
        neue = [neu(r_neu, akt_w[k]) for k in range(n)]
        for k in range(n):
            quads.append([akt[k], akt[(k + 1) % n], neue[(k + 1) % n], neue[k]])
        ring_davor.update(neue)
        akt = neue
        r_akt = r_neu

    # Planen: Uebergaenge 2:1 nur, solange der innerste Kreis mehr als
    # KERN_MAX Punkte haette (sonst wird das Gitter dicht) -- und nur, wenn
    # die Abschnitte dabei nicht groesser werden als das Groessenfeld dort
    # erlaubt und genug Radius fuer das Gitter bleibt.
    stufen = [(len(akt), r_akt)]
    m_, r_ = len(akt), r_akt
    while m_ > KERN_MAX:
        if m_ // 4 == 0:
            break
        m_neu = 2 * (m_ // 4) + (m_ % 4)
        if m_neu < MIN_KERN or m_neu % 2:
            break
        r_neu = r_ - LAGE_HOEHE * 2 * math.pi * r_ / m_
        if r_neu < KERN_RADIUS * r_min:
            break
        if 2 * math.pi * r_neu / m_neu > h_erlaubt(r_neu):
            break
        stufen.append((m_neu, r_neu))
        m_, r_ = m_neu, r_neu
    tiefe = len(stufen) - 1
    for _schritt in range(tiefe):
        m = len(akt)
        m_neu = 2 * (m // 4) + (m % 4)
        s_akt = 2 * math.pi * r_akt / m
        r_neu = r_akt - LAGE_HOEHE * s_akt
        r_m = 0.5 * (r_akt + r_neu)
        neue, neue_w = [], []
        bloecke = m // 4
        for j in range(bloecke):
            i0 = 4 * j
            p = [akt[(i0 + t) % m] for t in range(5)]
            w = [akt_w[(i0 + t) % m] for t in range(5)]
            if j == 0:
                q0 = neu(r_neu, w[0])
                neue.append(q0)
                neue_w.append(w[0])
            else:
                q0 = neue[-1]
            q2 = neu(r_neu, w[2])
            neue.append(q2)
            neue_w.append(w[2])
            if j == bloecke - 1 and m % 4 == 0:
                q4 = neue[0]
            else:
                q4 = neu(r_neu, w[4])
                neue.append(q4)
                neue_w.append(w[4])
            m1 = neu(r_m, w[1])
            x2 = neu(r_m, w[2])
            m3 = neu(r_m, w[3])
            quads += [[p[0], p[1], m1, q0], [p[1], p[2], x2, m1],
                      [p[2], p[3], m3, x2], [p[3], p[4], q4, m3],
                      [q0, m1, x2, q2], [x2, m3, q4, q2]]
        # Rest (m % 4 = 2): zwei Abschnitte 1:1, doppelt hoch
        for k in range(4 * bloecke, m):
            a_, b_ = akt[k % m], akt[(k + 1) % m]
            qa = neue[-1]
            if (k + 1) % m == 0:
                qb = neue[0]
            else:
                qb = neu(r_neu, akt_w[(k + 1) % m])
                neue.append(qb)
                neue_w.append(akt_w[(k + 1) % m])
            quads.append([a_, b_, qb, qa])
        if len(neue) != m_neu:
            raise ScheibeError("Lage mit %d statt %d Punkten" % (len(neue), m_neu))
        akt, akt_w = neue, neue_w
        r_akt = r_neu
    # Ohne Uebergang (glatter Deckel, wenige Randpunkte): eine Lage 1:1
    # vor dem Gitter, wie von Hand -- die Ecken des Gitters liegen dann
    # innen und das Glaetten zieht sie zum abgerundeten Quadrat.
    beweglich = set(ring_davor)
    if tiefe == 0 and not ring_davor:
        m = len(akt)
        s_akt = 2 * math.pi * r_akt / m
        r_neu = r_akt - RING_HOEHE * max(s_akt, s0)
        if r_neu < KERN_RADIUS * r_min:
            raise ScheibeError("kein Platz fuer die Randlage")
        neue = [neu(r_neu, akt_w[k]) for k in range(m)]
        beweglich.update(neue)
        for k in range(m):
            quads.append([akt[k], akt[(k + 1) % m], neue[(k + 1) % m], neue[k]])
        akt = neue
        r_akt = r_neu
    # Gitter im innersten Kreis
    m = len(akt)
    if m < MIN_KERN or m % 2:
        raise ScheibeError("Kern mit %d Punkten" % m)
    halb = m // 2
    a = (halb + 1) // 2
    b = halb - a
    if b < 1:
        raise ScheibeError("Kern zu klein")
    # Ecke 0 nahe 225 Grad (unten links), damit die Diagonalen gerade
    # liegen
    ziel = math.radians(225.0)
    i0 = min(range(m), key=lambda i: abs((akt_w[i] - ziel + math.pi) % (2 * math.pi) - math.pi))
    ring = [akt[(i0 + k) % m] for k in range(m)]
    # Seiten: unten 0..a, rechts a..a+b, oben a+b..2a+b (rueckwaerts),
    # links 2a+b..m (rueckwaerts)
    G = {}
    for i in range(a + 1):
        G[(i, 0)] = ring[i]
        G[(i, b)] = ring[(2 * a + b - i) % m]
    for j in range(b + 1):
        G[(a, j)] = ring[a + j]
        G[(0, j)] = ring[(m - j) % m]
    X = {}
    for key, v in G.items():
        X[key] = xy[v]
    c00, c10, c11, c01 = X[(0, 0)], X[(a, 0)], X[(a, b)], X[(0, b)]
    innen = {}
    for i in range(1, a):
        u = i / float(a)
        for j in range(1, b):
            v = j / float(b)
            B, T = X[(i, 0)], X[(i, b)]
            L_, R = X[(0, j)], X[(a, j)]
            x = ((1 - v) * B[0] + v * T[0] + (1 - u) * L_[0] + u * R[0]
                 - ((1 - u) * (1 - v) * c00[0] + u * (1 - v) * c10[0]
                    + u * v * c11[0] + (1 - u) * v * c01[0]))
            y = ((1 - v) * B[1] + v * T[1] + (1 - u) * L_[1] + u * R[1]
                 - ((1 - u) * (1 - v) * c00[1] + u * (1 - v) * c10[1]
                    + u * v * c11[1] + (1 - u) * v * c01[1]))
            xy.append((x, y))
            G[(i, j)] = len(xy) - 1
            innen[(i, j)] = len(xy) - 1
    # Gitter zuerst fuer sich glaetten (Laplace, Rand des Kerns fest), dann
    # alle neuen Punkte, nur solange alles konvex bleibt (ebene._glaetten)
    for _r in range(GLAETTEN):
        for (i, j), v in innen.items():
            nb = [G[(i - 1, j)], G[(i + 1, j)], G[(i, j - 1)], G[(i, j + 1)]]
            xy[v] = (sum(xy[x][0] for x in nb) / 4.0, sum(xy[x][1] for x in nb) / 4.0)
    for i in range(a):
        for j in range(b):
            quads.append([G[(i, j)], G[(i + 1, j)], G[(i + 1, j + 1)], G[(i, j + 1)]])
    # Die Kreise der Uebergaenge bleiben, wie sie sind (regelmaessig); die
    # Randlage und das Gitter werden zusammen geglaettet.
    from . import ebene as _eb
    beweglich.update(innen.values())
    fest = set(range(len(xy))) - beweglich
    _eb._glaetten(quads, xy, fest, GLAETTEN_ALLE)
    for q in quads:
        if not _konvex(q, xy):
            raise ScheibeError("Polygon nicht konvex")
    return xy, quads
