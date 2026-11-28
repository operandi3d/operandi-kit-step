"""step2.band -- schmale Ebenen als Band: Leiter von Seite zu Seite (qk_cad 1.66).

Rueckmeldung (23.10.2026, Kundenmodell): "die topologie wird in manchen
bereichen unnoetig dense, der edgeflow komisch ... spinnennetzartig, obwohl
ein sauberer Edgeflow, der um die Form herumfliesst, moeglich waere". Seine
Auswahl: 122 von 138 Polygonen in schmalen Ebenen -- Schluesselloch-Steg
f0288 (Fluss-Layout, acht Ringe um das Loch, Polsaeule), Rahmenleiste f0322,
U- und S-Stege f0188, f0011 (frei: Delaunay, gepaart).

Ein Modeller legt so eine Flaeche als Band an: eine Reihe Quads (bei
breiten Baendern mehrere), Sprossen quer von Seite zu Seite. Haben die
Seiten verschieden viele Punkte, sitzt dort ein einzelnes Dreieck statt
eines Faechers. Hier:

1. **Seiten finden.** Ring (Umriss und ein Loch): die beiden Schleifen.
   Offenes Band (nur ein Umriss): beschraenkte Delaunay-Triangulierung, ihr
   duales Netz ist ein Baum; dessen laengster Weg laeuft von Spitze zu
   Spitze (Chordal Axis nach Prasad 1997, nur die Idee). Die Spitzen teilen
   den Umriss in die Seiten A und B.
2. **Schmal?** Jeder Punkt hoechstens STREUUNG x die mittlere Breite von
   der Gegenseite, Breite hoechstens SCHLANK x Laenge.
3. **Leiter.** Dynamische Programmierung ueber die Punktfolgen beider
   Seiten (wie die Triangulierung zwischen zwei Konturen von Fuchs, Kedem,
   Uselton 1977, eigene Umsetzung): Schritt Quad (beide Seiten weiter) oder
   Dreieck (eine Seite). Kosten: Abweichung der Ecken von 90 Grad, Dreiecke
   mit DREIECK_KOSTEN. Sprossen muessen im Gebiet liegen.
4. **Reihen.** Breite durch mittlere Randlaenge, gerundet, hoechstens
   MAX_REIHEN: die Sprossen werden gleichmaessig geteilt; an einem Dreieck
   laufen die Reihen zusammen (das Dreieck liegt an der Seite mit weniger
   Punkten).

Reines Python, ohne CAD-Kernel testbar. Scheitert etwas: BandError.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

#: An (ab 1.66). Aus: Ebenen wie bis 1.65.
BAND = True
#: Jeder Randpunkt hoechstens STREUUNG x die mittlere Breite von der
#: Gegenseite (sonst Zweige, Ausbuchtungen: kein Band).
STREUUNG = 3.0
#: Groesste Breite hoechstens SCHLANK x Laenge des Bands.
SCHLANK = 0.3
#: Kosten eines Dreiecks (ein Quad mit 90 Grad kostet 0).
DREIECK_KOSTEN = 1.0
#: Kosten eines Quads (Abweichung / SCHIEF_GRAD)^2: ab SCHIEF_GRAD Abweichung
#: ist ein Dreieck billiger als ein schiefes Quad.
SCHIEF_GRAD = 45.0
#: Hoechstens so viele Reihen quer.
MAX_REIHEN = 3
#: Ab so viel mal der mittleren Randlaenge eine zweite Reihe (dritte bei
#: 2 x, ...): Reihen = rund(Breite / (REIHE_AB x Randlaenge)).
REIHE_AB = 2.0
#: Fenster der Zuordnung (Punkte je Seite um die Projektion).
FENSTER = 8
#: Schlechteste Ecke eines Quads (Grad von 90), sonst nicht erlaubt.
QUAD_GRENZE = 75.0
#: Hoechstens so viele Dreiecke hintereinander an einem Punkt (sonst ein
#: Faecher: breite Platte statt Band; GEMESSEN Kundenmodell: Pole
#: der Valenz 13).
FAECHER_MAX = 6
#: Mittlere Abweichung der Quads von 90 Grad hoechstens (sonst ist es kein
#: Band, sondern eine breite Flaeche mit schraegen Sprossen).
MITTEL_GRENZE = 60.0

GRUENDE: Dict[str, int] = {}


class BandError(ValueError):
    pass


def _nein(grund):
    GRUENDE[grund] = GRUENDE.get(grund, 0) + 1
    raise BandError(grund)


# ------------------------------------------------------------- Geometrie
def _orient(a, b, c) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _schneiden(p, q, r, s) -> bool:
    o1, o2 = _orient(p, q, r), _orient(p, q, s)
    o3, o4 = _orient(r, s, p), _orient(r, s, q)
    return o1 * o2 < 0.0 and o3 * o4 < 0.0


def _dist_seg(p, a, b) -> Tuple[float, float]:
    """(Abstand, Anteil t) von p zur Strecke a-b."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 <= 0 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / L2))
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy), t


def _projektion(p, xy, folge) -> Tuple[float, float]:
    """(Abstand, Bruchindex) des naechsten Punkts der Polylinie `folge`."""
    best = (float("inf"), 0.0)
    for j in range(len(folge) - 1):
        d, t = _dist_seg(p, xy[folge[j]], xy[folge[j + 1]])
        if d < best[0]:
            best = (d, j + t)
    return best


def _laenge(xy, folge) -> float:
    return sum(math.hypot(xy[folge[j + 1]][0] - xy[folge[j]][0],
                          xy[folge[j + 1]][1] - xy[folge[j]][1])
               for j in range(len(folge) - 1))


def _flaeche(xy, poly) -> float:
    return 0.5 * sum(xy[poly[i - 1]][0] * xy[poly[i]][1] - xy[poly[i]][0] * xy[poly[i - 1]][1]
                     for i in range(len(poly)))


def _abweichung(xy, poly) -> Optional[float]:
    """Groesste Abweichung einer Ecke von 90 Grad (Grad), None wenn nicht
    konvex (gegen den Uhrzeigersinn) oder entartet. Dreiecke: Abweichung
    von 60 Grad."""
    n = len(poly)
    soll = 90.0 if n == 4 else 60.0
    worst = 0.0
    for i in range(n):
        a, b, c = xy[poly[i - 1]], xy[poly[i]], xy[poly[(i + 1) % n]]
        if _orient(a, b, c) <= 0.0:
            return None
        e1 = (a[0] - b[0], a[1] - b[1])
        e2 = (c[0] - b[0], c[1] - b[1])
        ll = math.hypot(*e1) * math.hypot(*e2)
        if ll <= 0.0:
            return None
        w = math.degrees(math.acos(max(-1.0, min(1.0, (e1[0] * e2[0] + e1[1] * e2[1]) / ll))))
        worst = max(worst, abs(w - soll))
    return worst


class _Raster:
    """Randstrecken in Eimern (Schnittpruefung der Sprossen)."""

    def __init__(self, xy, kanten, zelle):
        self.xy = xy
        self.z = max(zelle, 1e-12)
        self.e: Dict[Tuple[int, int], list] = {}
        for a, b in kanten:
            for key in self._zellen(xy[a], xy[b]):
                self.e.setdefault(key, []).append((a, b))

    def _zellen(self, p, q):
        z = self.z
        x0, x1 = sorted((p[0], q[0]))
        y0, y1 = sorted((p[1], q[1]))
        for i in range(int(math.floor(x0 / z)), int(math.floor(x1 / z)) + 1):
            for j in range(int(math.floor(y0 / z)), int(math.floor(y1 / z)) + 1):
                yield (i, j)

    def frei(self, a, b) -> bool:
        """Kreuzt die Strecke a-b keine Randkante (ausser an a, b)?"""
        xy = self.xy
        gesehen = set()
        for key in self._zellen(xy[a], xy[b]):
            for u, v in self.e.get(key, ()):
                if (u, v) in gesehen:
                    continue
                gesehen.add((u, v))
                if u in (a, b) or v in (a, b):
                    continue
                if _schneiden(xy[a], xy[b], xy[u], xy[v]):
                    return False
        return True


def _innen(p, xy, loops) -> bool:
    drin = False
    for l in loops:
        n = len(l)
        for i in range(n):
            a, b = xy[l[i]], xy[l[(i + 1) % n]]
            if (a[1] > p[1]) != (b[1] > p[1]):
                x = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
                if x > p[0]:
                    drin = not drin
    return drin


# ----------------------------------------------------------- Seiten finden
def _spitzen(xy, loop) -> Tuple[int, int]:
    """Die zwei Spitzen eines offenen Bands (Positionen in `loop`): Enden des
    laengsten Wegs im dualen Baum der beschraenkten Delaunay-Triangulierung."""
    from . import ebene as _e
    try:
        netz = _e._cdt(list(xy), [list(loop)])
    except _e.EbeneError as exc:
        _nein("CDT: %s" % str(exc)[:30])
    tris = dict(netz.tri)
    if len(tris) < 2:
        _nein("zu wenige Dreiecke")
    mitte = {t: ((xy[a][0] + xy[b][0] + xy[c][0]) / 3.0, (xy[a][1] + xy[b][1] + xy[c][1]) / 3.0)
             for t, (a, b, c) in tris.items()}
    nb: Dict[int, list] = {t: [] for t in tris}
    for t, (a, b, c) in tris.items():
        for u, v in ((a, b), (b, c), (c, a)):
            s = netz.kante.get((v, u))
            if s is not None and s in tris:
                nb[t].append(s)

    def weitester(start):
        dist = {start: 0.0}
        vor = {start: None}
        offen = [start]
        while offen:
            t = offen.pop()
            for s in nb[t]:
                if s not in dist:
                    dist[s] = dist[t] + math.hypot(mitte[s][0] - mitte[t][0], mitte[s][1] - mitte[t][1])
                    vor[s] = t
                    offen.append(s)
        if len(dist) != len(tris):
            _nein("Gebiet nicht zusammenhaengend")
        ende = max(dist, key=lambda t: dist[t])
        return ende, vor
    t0 = next(iter(tris))
    e1, _v = weitester(t0)
    e2, vor = weitester(e1)
    pos = {n: i for i, n in enumerate(loop)}

    def spitze(t, nachbar):
        a, b, c = tris[t]
        if nachbar is None:
            _nein("Weg ohne Nachbar")
        gemeinsam = set(tris[nachbar])
        rest = [n for n in (a, b, c) if n not in gemeinsam]
        if len(rest) != 1:
            _nein("Spitze unklar")
        return pos[rest[0]]
    # Nachbar von e2 auf dem Weg ist vor[e2]; Nachbar von e1: der erste
    # Schritt des Wegs von e2 aus
    t = e2
    while vor[t] is not None and vor[vor[t]] is not None:
        t = vor[t]
    s1 = spitze(e1, t if t != e1 else None)
    s2 = spitze(e2, vor[e2])
    if s1 == s2:
        _nein("eine Spitze")
    return s1, s2


def seiten(xy, loops) -> Tuple[List[int], List[int], bool]:
    """(A, B, ring): Punktfolgen der beiden Seiten gleicher Richtung.
    Offen: A und B beginnen an derselben Spitze und enden an der anderen.
    Ring: A = Umriss (gegen den Uhrzeigersinn), B = Loch (ebenso), noch
    nicht auf einen gemeinsamen Anfang gedreht."""
    if len(loops) == 1:
        loop = list(loops[0])
        s1, s2 = _spitzen(xy, loop)
        n = len(loop)
        A = [loop[(s1 + i) % n] for i in range((s2 - s1) % n + 1)]
        B = [loop[(s1 - i) % n] for i in range((s1 - s2) % n + 1)]
        return A, B, False
    if len(loops) == 2:
        return list(loops[0]), list(reversed(loops[1])), True
    _nein("mehr als ein Loch")


# --------------------------------------------------------------- Leiter
def _leiter(xy, A, B, raster, loops, ring):
    """Schritte (Liste von ("q"|"a"|"b", i, j) -- Zelle von Sprosse (i, j)
    zur naechsten) und die Startsprosse. A, B Punktfolgen; beim Ring sind
    beide schon gedreht und am Ende um den Anfang verlaengert."""
    n, m = len(A) - 1, len(B) - 1
    randkanten = {(min(u, v), max(u, v)) for l in loops for u, v in zip(l, l[1:] + l[:1])}
    if n < 1 or m < 1:
        _nein("Seite ohne Strecke")
    # Projektion jedes A-Punkts auf B (Bruchindex) fuer das Fenster
    proj = [_projektion(xy[a], xy, B)[1] for a in A]
    # Anfang und Ende liegen fest (beim Ring ist das Ende der Anfang: die
    # Projektion faellt sonst auf das angehaengte Ende)
    proj[0], proj[-1] = 0.0, float(m)
    # monoton machen (Ausreisser an Spitzen)
    for i in range(1, len(proj)):
        proj[i] = max(proj[i], proj[i - 1])
    INF = float("inf")
    kosten: Dict[Tuple[int, int], float] = {}
    zurueck: Dict[Tuple[int, int], tuple] = {}
    sprosse_ok: Dict[Tuple[int, int], bool] = {}

    def ok(i, j):
        key = (i, j)
        r = sprosse_ok.get(key)
        if r is None:
            a, b = A[i], B[j]
            if a == b or (min(a, b), max(a, b)) in randkanten:
                r = True
            else:
                r = raster.frei(a, b)
                if r:
                    p = ((xy[a][0] + xy[b][0]) * 0.5, (xy[a][1] + xy[b][1]) * 0.5)
                    r = _innen(p, xy, loops)
            sprosse_ok[key] = r
        return r

    def im_fenster(i, j):
        return abs(j - proj[i]) <= FENSTER + 1

    starts = [(0, 0)]
    if not ring:
        starts += [(0, 1), (1, 0)]
    for s in starts:
        if s[0] <= n and s[1] <= m and ok(*s):
            kosten[s] = 0.0
            zurueck[s] = None
    # Reihenfolge: nach i + j (jeder Schritt erhoeht i + j)
    for summe in range(0, n + m + 1):
        for i in range(max(0, summe - m), min(n, summe) + 1):
            j = summe - i
            c0 = kosten.get((i, j))
            if c0 is None:
                continue
            for art, di, dj in (("q", 1, 1), ("a", 1, 0), ("b", 0, 1)):
                i2, j2 = i + di, j + dj
                if i2 > n or j2 > m:
                    continue
                if not im_fenster(i2, j2) and not (i2 == n and j2 == m):
                    continue
                if not ok(i2, j2):
                    continue
                if art == "q":
                    cell = [A[i], A[i2], B[j2], B[j]]
                elif art == "a":
                    cell = [A[i], A[i2], B[j]]
                else:
                    cell = [A[i], B[j2], B[j]]
                # entartete Zelle an der Spitze (A[0] == B[0]): Dreieck
                cell = [v for k_, v in enumerate(cell) if v != cell[k_ - 1]]
                if len(cell) < 3:
                    continue
                w = _abweichung(xy, cell)
                if w is None:
                    continue
                if len(cell) == 4:
                    if w > QUAD_GRENZE:
                        continue
                    c = (w / SCHIEF_GRAD) ** 2
                else:
                    c = DREIECK_KOSTEN + (w / SCHIEF_GRAD) ** 2
                c += c0
                if c < kosten.get((i2, j2), INF):
                    kosten[(i2, j2)] = c
                    zurueck[(i2, j2)] = (i, j, art, cell)
    ziele = [(n, m)]
    if not ring:
        ziele += [(n - 1, m), (n, m - 1)]
    ziele = [z for z in ziele if z in kosten]
    if not ziele:
        _nein("keine Leiter")
    z = min(ziele, key=lambda z: kosten[z])
    zellen = []
    while zurueck.get(z) is not None:
        i, j, art, cell = zurueck[z]
        zellen.append((art, (i, j), z, cell))
        z = (i, j)
    zellen.reverse()
    return zellen, kosten[(zellen[-1][2])] if zellen else 0.0


#: Ab 1.66: kleine Loecher im Band (hoechstens LOCH_BREITE x Breite; Kundenmodell
#: Rahmenleiste f0322 mit vier Bohrungen): die Zellen darum werden frei
#: vernetzt (step2.ebene), um das Loch eine Lage.
LOCH_BREITE = 2.5
#: Ring: das groesste Loch hat mindestens RING_ANTEIL der Umrissflaeche.
RING_ANTEIL = 0.3


#: Ab 1.66: Ausbuchtungen des Rands (Laschen; Kundenmodell Rahmenleiste f0322) --
#: Weg am Rand mindestens BUCHT_UMWEG x die Sehne, Sehne hoechstens
#: BUCHT_BREITE x Breite und im Gebiet: die Leiter laeuft ueber die Sehne.
BUCHTEN = True
BUCHT_UMWEG = 2.0
BUCHT_BREITE = 4.0


def _buchten(xy, seite, raster, loops, breite, ring, gegen=False):
    """(Seite ohne Buchten, Buchten als Punktfolgen von Sehnenende zu
    Sehnenende). Beim Ring ist die Seite geschlossen (letzter Punkt nicht
    wiederholt)."""
    n = len(seite)
    if n < 4:
        return seite, []
    cum = [0.0]
    for j in range(n - 1):
        cum.append(cum[-1] + math.hypot(xy[seite[j + 1]][0] - xy[seite[j]][0],
                                        xy[seite[j + 1]][1] - xy[seite[j]][1]))
    weg_bis = BUCHT_BREITE * breite * BUCHT_UMWEG * 2.0
    raus: List[Tuple[int, int]] = []
    i = 0
    while i < n - 2:
        best = None
        for k in range(i + 2, n):
            weg = cum[k] - cum[i]
            if weg > weg_bis:
                break
            a, b = seite[i], seite[k]
            sehne = math.hypot(xy[b][0] - xy[a][0], xy[b][1] - xy[a][1])
            if sehne <= 1e-12 or sehne > BUCHT_BREITE * breite or weg < BUCHT_UMWEG * sehne:
                continue
            if not raster.frei(a, b):
                continue
            m = ((xy[a][0] + xy[b][0]) * 0.5, (xy[a][1] + xy[b][1]) * 0.5)
            if not _innen(m, xy, loops):
                continue
            best = k
        if best is not None:
            raus.append((i, best))
            i = best
        else:
            i += 1
    if not raus:
        return seite, []
    neu: List[int] = []
    buchten: List[List[int]] = []
    j = 0
    for i, k in raus:
        neu.extend(seite[j:i + 1])
        b_ = seite[i:k + 1]
        buchten.append(list(reversed(b_)) if gegen else b_)
        j = k
    neu.extend(seite[j:])
    return neu, buchten


def _bucht_netz(alle, bucht):
    """Bucht (Punktfolge von Sehnenende zu Sehnenende, das Gebiet links)
    frei vernetzen; die Sehne bleibt ohne Zwischenpunkte."""
    from . import ebene as _e
    punkte = [alle[v] for v in bucht]
    loop = list(range(len(bucht)))
    if _flaeche(punkte, loop) < 0:
        loop.reverse()
    alt = _e.RAND_LAGE
    _e.RAND_LAGE = False
    try:
        a2, _t2, p2, _var = _e.vernetze(punkte, [loop], band=False, scheibe=False)
    except _e.EbeneError as exc:
        _nein("Bucht: %s" % str(exc)[:30])
    finally:
        _e.RAND_LAGE = alt
    karte = list(bucht)
    for p in a2[len(punkte):]:
        alle.append(tuple(p))
        karte.append(len(alle) - 1)
    return [[karte[v] for v in p] for p in p2]


def _kleine_loecher(xy, loops):
    """(Schleifen fuer die Leiter, kleine Loecher). Umriss zuerst."""
    if len(loops) <= 1:
        return loops, []
    aussen, loecher = loops[0], loops[1:]
    A0 = abs(_flaeche(xy, aussen))
    loecher = sorted(loecher, key=lambda l: -abs(_flaeche(xy, l)))
    if abs(_flaeche(xy, loecher[0])) >= RING_ANTEIL * A0:
        return [aussen, loecher[0]], loecher[1:]
    return [aussen], loecher


#: Ab 1.66.1: Stueck um ein kleines Loch als Ring-Leiter (sonst frei).
LOCH_LEITER = True


def _ring_leiter(xy, aussen, loch):
    """Polygone einer Leiter zwischen zwei geschlossenen Schleifen (aussen
    gegen, Loch im Uhrzeigersinn) ohne neue Punkte; BandError, wenn es
    keine gibt oder sie Faecher hat."""
    A = list(aussen)
    B = list(reversed(loch))
    loops = [list(aussen), list(loch)]
    best = None
    for ia, a in enumerate(A):
        for ib, b in enumerate(B):
            d = math.hypot(xy[a][0] - xy[b][0], xy[a][1] - xy[b][1])
            if best is None or d < best[0]:
                best = (d, ia, ib)
    _d, ia, ib = best
    A = A[ia:] + A[:ia] + [A[ia]]
    B = B[ib:] + B[:ib] + [B[ib]]
    kanten = [(l[i], l[(i + 1) % len(l)]) for l in loops for i in range(len(l))]
    xs = [p[0] for p in xy]
    ys = [p[1] for p in xy]
    zelle = max(max(xs) - min(xs), max(ys) - min(ys), 1e-9) / 8.0
    raster = _Raster(xy, kanten, zelle)
    zellen, _k = _leiter_f(xy, A, B, raster, loops, max(len(A), len(B)))
    lauf, art_vor, groesster = 0, None, 0
    for art, _s1, _s2, _c in zellen:
        lauf = lauf + 1 if art != "q" and art == art_vor else (1 if art != "q" else 0)
        art_vor = art
        groesster = max(groesster, lauf)
    if groesster > FAECHER_MAX // 2 + 1:
        _nein("Loch-Leiter Faecher")
    polys = [list(c) for _a, _s1, _s2, c in zellen]
    for p in polys:
        if _abweichung(xy, p) is None or _flaeche(xy, p) <= 0:
            _nein("Loch-Leiter kippt")
    return polys


def _leiter_f(xy, A, B, raster, loops, fenster):
    """`_leiter` (Ring) mit anderem Fenster."""
    global FENSTER
    alt = FENSTER
    FENSTER = fenster
    try:
        return _leiter(xy, A, B, raster, loops, True)
    finally:
        FENSTER = alt


def _ogrid(xy, aussen, loch):
    """O-Gitter um ein Loch (Ab 1.66.1): der Stueckrand (gegen den
    Uhrzeigersinn) an seinen vier spitzesten Ecken, das Loch (im
    Uhrzeigersinn) an vier Punkten geteilt, so dass die Viertel moeglichst
    gleich viele Strecken haben und in dieselbe Richtung zeigen; je Viertel
    eine Leiter, die Diagonalen Ecke--Lochpunkt sind die Sprossen dazwischen.
    Keine neuen Punkte. BandError, wenn es nicht geht."""
    n = len(aussen)
    if n < 4:
        _nein("O-Gitter: Stueck zu klein")
    wink = []
    for k in range(n):
        a, b, c = xy[aussen[k - 1]], xy[aussen[k]], xy[aussen[(k + 1) % n]]
        d1 = (b[0] - a[0], b[1] - a[1])
        d2 = (c[0] - b[0], c[1] - b[1])
        wink.append(math.atan2(d1[0] * d2[1] - d1[1] * d2[0], d1[0] * d2[0] + d1[1] * d2[1]))
    ecken = sorted(sorted(range(n), key=lambda k: -wink[k])[:4])
    if min(wink[k] for k in ecken) < math.radians(OGRID_ECKE):
        _nein("O-Gitter: keine vier Ecken")
    H = list(reversed(loch))
    m = len(H)
    if m < 4:
        _nein("O-Gitter: Loch zu grob")
    cx = sum(xy[v][0] for v in H) / m
    cy = sum(xy[v][1] for v in H) / m
    phi_e = [math.atan2(xy[aussen[k]][1] - cy, xy[aussen[k]][0] - cx) for k in ecken]
    phi_h = [math.atan2(xy[v][1] - cy, xy[v][0] - cx) for v in H]
    seg = [(ecken[(k + 1) % 4] - ecken[k]) % n for k in range(4)]
    schritt = 2.0 * math.pi / m

    def adiff(a, b):
        return abs((a - b + math.pi) % (2.0 * math.pi) - math.pi)
    # je Ecke nur Lochpunkte nahe ihrer Richtung (+-OGRID_SUCHE), sonst
    # waechst die Suche mit m^4 (1.66.1: Proto 7 ueber dem Zeitlimit)
    import itertools
    nah = []
    for k in range(4):
        h0 = min(range(m), key=lambda h: adiff(phi_h[h], phi_e[k]))
        nah.append([h0 + d for d in range(-OGRID_SUCHE, OGRID_SUCHE + 1)])
    best = None
    for hs in itertools.product(*nah):
        # aufsteigend um das Loch (zyklisch), jedes Viertel mindestens 1
        hs = list(hs)
        for k in range(1, 4):
            while hs[k] <= hs[k - 1]:
                hs[k] += m
        if hs[3] - hs[0] >= m:
            continue
        ls = [hs[k + 1] - hs[k] for k in range(3)] + [hs[0] + m - hs[3]]
        c = sum(abs(seg[k] - ls[k]) for k in range(4))
        c += OGRID_WINKEL * sum(adiff(phi_h[h % m], phi_e[k]) / schritt for k, h in enumerate(hs))
        if best is None or c < best[0]:
            best = (c, [h % m for h in hs])
    if best is None:
        _nein("O-Gitter: keine Teilung")
    hs = best[1]
    loops = [list(aussen), list(loch)]
    kanten = [(l[i], l[(i + 1) % len(l)]) for l in loops for i in range(len(l))]
    xs = [xy[v][0] for v in aussen]
    ys = [xy[v][1] for v in aussen]
    raster = _Raster(xy, kanten, max(max(xs) - min(xs), max(ys) - min(ys), 1e-9) / 8.0)
    polys = []
    for k in range(4):
        e0, e1 = ecken[k], ecken[(k + 1) % 4]
        A = [aussen[(e0 + t) % n] for t in range(seg[k] + 1)]
        laenge = (hs[(k + 1) % 4] - hs[k]) % m
        B = [H[(hs[k] + t) % m] for t in range(laenge + 1)]
        zellen, _c = _leiter_f(xy, A, B, raster, loops, max(len(A), len(B)))
        lauf, art_vor = 0, None
        for art, _s1, _s2, _cl in zellen:
            lauf = lauf + 1 if art != "q" and art == art_vor else (1 if art != "q" else 0)
            art_vor = art
            if lauf > FAECHER_MAX:
                _nein("O-Gitter: Faecher")
        polys += [list(c) for _a, _s1, _s2, c in zellen]
    for p in polys:
        if _abweichung(xy, p) is None or _flaeche(xy, p) <= 0:
            _nein("O-Gitter kippt")
    return polys


#: Ecken des Stuecks fuer das O-Gitter: Knick mindestens so viel Grad;
#: Gewicht der Richtungsabweichung (in Lochschritten) gegen Strecken.
OGRID_ECKE = 35.0
OGRID_WINKEL = 0.5
OGRID_SUCHE = 2


def _stueck(polys, weg):
    """Rand (gegen den Uhrzeigersinn) der Polygone `weg`; BandError, wenn
    er nicht eine einfache Schleife ist."""
    zahl: Dict[Tuple[int, int], int] = {}
    gerichtet = {}
    for i in weg:
        p = polys[i]
        for k_ in range(len(p)):
            a, b = p[k_], p[(k_ + 1) % len(p)]
            e = (min(a, b), max(a, b))
            zahl[e] = zahl.get(e, 0) + 1
            gerichtet[e] = (a, b)
    rand = [gerichtet[e] for e, c in zahl.items() if c == 1]
    nach = {}
    for a, b in rand:
        if a in nach:
            _nein("Stueck nicht einfach")
        nach[a] = b
    start = rand[0][0]
    kette = [start]
    while True:
        n_ = nach.get(kette[-1])
        if n_ is None:
            _nein("Stueck offen")
        if n_ == start:
            break
        kette.append(n_)
        if len(kette) > len(rand):
            _nein("Stueck nicht einfach")
    if len(kette) != len(rand):
        _nein("Stueck mit mehreren Raendern")
    return kette


def _loch_einsetzen(alle, polys, loch, n_rand=None):
    """Zellen um ein kleines Loch herausnehmen und das Stueck mit Loch neu
    vernetzen. Ab 1.66.1 mehrere Wege, der mit den kleinsten
    ebene.fluss_kosten (ganzes Netz) gilt: Stueck = Zellen, die das Loch
    beruehren (und mit ihren Nachbarn); darin O-Gitter, Ring-Leiter oder
    frei (step2.ebene)."""
    from . import ebene as _e
    if n_rand is None:
        n_rand = len(alle)
    lp = [alle[v] for v in loch]
    x0, x1 = min(p[0] for p in lp), max(p[0] for p in lp)
    y0, y1 = min(p[1] for p in lp), max(p[1] for p in lp)

    def trifft(p):
        q = [alle[v] for v in p]
        if max(c[0] for c in q) < x0 or min(c[0] for c in q) > x1 or \
                max(c[1] for c in q) < y0 or min(c[1] for c in q) > y1:
            return False
        if any(_innen(alle[v], alle, [loch]) for v in p):
            return True
        if any(_innen(c, alle, [p]) for c in lp):
            return True
        for i in range(len(p)):
            a, b = alle[p[i]], alle[p[(i + 1) % len(p)]]
            for j in range(len(loch)):
                if _schneiden(a, b, lp[j], lp[(j + 1) % len(loch)]):
                    return True
        return False
    weg0 = {i for i, p in enumerate(polys) if trifft(p)}
    if not weg0:
        _nein("Loch ausserhalb")
    an_punkt: Dict[int, set] = {}
    for i, p in enumerate(polys):
        for v in p:
            an_punkt.setdefault(v, set()).add(i)
    weg1 = weg0 | {j for i in weg0 for v in polys[i] for j in an_punkt[v]}
    kandidaten = []
    fehler = []
    for gr, weg in enumerate((weg0, weg1)):
        try:
            kette = _stueck(polys, weg)
        except BandError as exc:
            fehler.append(str(exc))
            continue
        punkte = [alle[v] for v in kette] + lp
        n_k = len(kette)
        l_aussen = list(range(n_k))
        l_loch = list(range(n_k, n_k + len(loch)))
        if _flaeche(punkte, l_loch) > 0:
            l_loch.reverse()
        wege = []
        if LOCH_LEITER:
            for nr, fn in ((0, _ogrid), (1, _ring_leiter)):
                try:
                    wege.append((nr, list(punkte), fn(punkte, l_aussen, l_loch)))
                except BandError as exc:
                    fehler.append(str(exc))
        # frei: ohne Lage am Aussenrand (SubD-Modus, ebene.RAND_LAGE) -- der
        # Rand des Stuecks sind Sprossen und Seiten der Leiter, keine Kante
        # der Flaeche (Kundenmodell: 266 statt 195 Polygone)
        alt = _e.RAND_LAGE
        _e.RAND_LAGE = False
        try:
            a2, _t2, p2, _var = _e.vernetze(punkte, [l_aussen, l_loch], band=False)
            wege.append((2, a2, p2))
        except _e.EbeneError as exc:
            fehler.append("Loch: %s" % str(exc)[:30])
        finally:
            _e.RAND_LAGE = alt
        for nr, a2, p2 in wege:
            alle_c = list(alle)
            karte = kette + list(loch)
            for p in a2[len(punkte):]:
                alle_c.append(tuple(p))
                karte.append(len(alle_c) - 1)
            polys_c = [p for i, p in enumerate(polys) if i not in weg] + \
                [[karte[v] for v in p] for p in p2]
            k_ = _e.fluss_kosten(alle_c, polys_c, n_rand)
            kandidaten.append((k_, nr, gr, alle_c, polys_c))
    if not kandidaten:
        _nein(fehler[-1] if fehler else "Loch")
    _k, _nr, _gr, alle_c, polys_c = min(kandidaten, key=lambda t: (t[0], t[1], t[2]))
    alle[:] = alle_c
    return polys_c


def ist_band(punkte, loops, schlank=None, breit=None) -> bool:
    """Schmal genug fuer ein Band (Seiten und Breite wie `vernetze`, ohne
    Leiter)? Fuer step2.ebene_raster vor dem Fluss-Layout, mit dicht
    abgetasteten Raendern."""
    if not BAND or not loops:
        return False
    try:
        xy, loops = _vorbereiten(punkte, loops)
        loops, klein = _kleine_loecher(xy, loops)
        _A, _B, _ring, breite, L, w_max = _breite(xy, loops, mit_max=True)
        for h_ in klein:
            xs_ = [xy[v][0] for v in h_]
            ys_ = [xy[v][1] for v in h_]
            if max(max(xs_) - min(xs_), max(ys_) - min(ys_)) > LOCH_BREITE * breite:
                return False
        if schlank is not None and w_max > schlank * L:
            return False
        if breit is not None:
            xs = [p[0] for p in xy]
            ys = [p[1] for p in xy]
            if breite > breit * max(max(xs) - min(xs), max(ys) - min(ys)):
                return False
    except BandError:
        return False
    return True


def _vorbereiten(punkte, loops):
    xy = [tuple(map(float, p)) for p in punkte]
    if not loops:
        _nein("Schleifen")
    # Umriss gegen, Loch im Uhrzeigersinn (wie step2.ebene)
    loops = [list(l) for l in loops]
    fl = [_flaeche(xy, l) for l in loops]
    ia = max(range(len(loops)), key=lambda i: abs(fl[i]))
    loops.insert(0, loops.pop(ia))
    fl.insert(0, fl.pop(ia))
    for i, l in enumerate(loops):
        if (i == 0) != (fl[i] > 0):
            l.reverse()
    return xy, loops


def _breite(xy, loops, mit_max=False):
    """(A, B, ring, Breite, Laenge[, groesste Breite]) oder BandError."""
    A, B, ring = seiten(xy, loops)
    dA = [_projektion(xy[a], xy, B)[0] for a in A]
    dB = [_projektion(xy[b], xy, A)[0] for b in B]
    d_all = sorted(x for x in dA + dB if x > 0)
    if not d_all:
        _nein("keine Breite")
    breite = d_all[len(d_all) // 2]
    if max(d_all) > STREUUNG * breite:
        _nein("Breite streut (Zweig?)")
    L = 0.5 * (_laenge(xy, A) + _laenge(xy, B))
    if ring:
        L += 0.5 * (math.hypot(xy[A[0]][0] - xy[A[-1]][0], xy[A[0]][1] - xy[A[-1]][1])
                    + math.hypot(xy[B[0]][0] - xy[B[-1]][0], xy[B[0]][1] - xy[B[-1]][1]))
    if max(d_all) > SCHLANK * L:
        _nein("nicht schlank")
    if mit_max:
        return A, B, ring, breite, L, max(d_all)
    return A, B, ring, breite, L


def vernetze(punkte, loops, reihen=None) -> Tuple[list, List[List[int]], dict]:
    """Band-Netz einer ebenen Flaeche. `punkte` (x, y) je Randpunkt,
    `loops` Umriss gegen den Uhrzeigersinn, hoechstens ein Loch im
    Uhrzeigersinn (Nummern in `punkte`). Rueckgabe (Punkte inkl. neuer,
    Polygone gegen den Uhrzeigersinn, Kennzahlen); BandError, wenn es kein
    Band ist."""
    if not BAND:
        _nein("aus")
    xy, alle_loops = _vorbereiten(punkte, loops)
    loops, klein = _kleine_loecher(xy, alle_loops)
    A, B, ring, breite, L = _breite(xy, loops)
    for h_ in klein:
        xs_ = [xy[v][0] for v in h_]
        ys_ = [xy[v][1] for v in h_]
        if max(max(xs_) - min(xs_), max(ys_) - min(ys_)) > LOCH_BREITE * breite:
            _nein("Loch zu gross")
    kanten = [(l[i], l[(i + 1) % len(l)]) for l in loops for i in range(len(l))]
    raster = _Raster(xy, kanten, max(breite, 1e-9))
    # Ausbuchtungen (Laschen am Rand) abschneiden: die Leiter laeuft ueber
    # die Sehne, die Bucht wird frei vernetzt
    if ring:
        # Anfang: naechstes Paar (Umriss, Loch) -- vor den Buchten, sonst
        # wird eine Bucht ueber den Anfang der Schleife nicht gefunden
        # (1.66.1, Kundenmodell: Lasche unten links, Faecher aus 10 Dreiecken)
        best = None
        for ia, a in enumerate(A):
            for ib, b in enumerate(B):
                d = math.hypot(xy[a][0] - xy[b][0], xy[a][1] - xy[b][1])
                if best is None or d < best[0]:
                    best = (d, ia, ib)
        _d, ia, ib = best
        A = A[ia:] + A[:ia]
        B = B[ib:] + B[:ib]
    buchten: List[List[int]] = []
    if BUCHTEN:
        A, bA = _buchten(xy, A, raster, loops, breite, ring)
        B, bB = _buchten(xy, B, raster, loops, breite, ring, gegen=True)
        buchten = bA + bB
    if ring:
        A = A + [A[0]]
        B = B + [B[0]]
    zellen, kosten_ = _leiter(xy, A, B, raster, loops, ring)
    # Faecher: viele Dreiecke hintereinander an einem Punkt der Gegenseite
    lauf, art_vor, groesster = 0, None, 0
    for art, _s1, _s2, _c in zellen:
        lauf = lauf + 1 if art != "q" and art == art_vor else (1 if art != "q" else 0)
        art_vor = art
        groesster = max(groesster, lauf)
    if groesster > FAECHER_MAX:
        _nein("Faecher")
    # Reihen
    seg = []
    for f in (A, B):
        for j in range(len(f) - 1):
            seg.append(math.hypot(xy[f[j + 1]][0] - xy[f[j]][0], xy[f[j + 1]][1] - xy[f[j]][1]))
    seg.sort()
    h = seg[len(seg) // 2] if seg else breite
    if reihen is None:
        reihen = max(1, min(MAX_REIHEN, int(round(breite / max(REIHE_AB * h, 1e-12)))))
    alle = list(xy)
    spross_pkt: Dict[Tuple[int, int], List[int]] = {}

    n_, m_ = len(A) - 1, len(B) - 1
    # Sprossen, die Randkanten sind (Enden), werden nicht geteilt -- der
    # Nachbar hat dort keinen Punkt; die Reihen laufen am Ende zusammen
    randkanten = {(min(u, v), max(u, v)) for l in loops for u, v in zip(l, l[1:] + l[:1])}

    def sprosse(i, j):
        key = (0, 0) if ring and (i, j) == (n_, m_) else (i, j)
        if key not in spross_pkt:
            a, b = A[i], B[j]
            ids = [a]
            if a != b and (min(a, b), max(a, b)) not in randkanten:
                for q in range(1, reihen):
                    f = q / float(reihen)
                    alle.append((xy[a][0] + f * (xy[b][0] - xy[a][0]),
                                 xy[a][1] + f * (xy[b][1] - xy[a][1])))
                    ids.append(len(alle) - 1)
            else:
                ids += [a] * (reihen - 1)
            ids.append(b)
            spross_pkt[key] = ids
        return spross_pkt[key]
    polys: List[List[int]] = []
    for art, s1, s2, _cell in zellen:
        r1, r2 = sprosse(*s1), sprosse(*s2)
        for q in range(reihen):
            p = [r1[q], r2[q], r2[q + 1], r1[q + 1]]
            # zusammenfallende Ecken (Dreieck an der Seite mit weniger
            # Punkten, Spitze)
            p = [v for k_, v in enumerate(p) if v != p[k_ - 1]]
            if len(p) >= 3:
                polys.append(p)
    abw = []
    for p in polys:
        w = _abweichung(alle, p)
        if w is None:
            _nein("Zelle kippt")
        if len(p) == 4:
            abw.append(w)
    if abw and sum(abw) / len(abw) > MITTEL_GRENZE:
        _nein("Leiter schief")
    # Buchten frei vernetzen (an der Sehne ohne Zwischenpunkte)
    for bucht in buchten:
        polys += _bucht_netz(alle, bucht)
    # kleine Loecher: Zellen darum herausnehmen, das Stueck frei vernetzen
    for h_ in klein:
        polys = _loch_einsetzen(alle, polys, h_, len(xy))
    if klein:
        loops = alle_loops
        randkanten = {(min(u, v), max(u, v)) for l in loops for u, v in zip(l, l[1:] + l[:1])}
    # dicht: jede Kante zweimal, ausser den Randkanten (genau einmal)
    zahl: Dict[Tuple[int, int], int] = {}
    for p in polys:
        for k_ in range(len(p)):
            e = (min(p[k_], p[k_ - 1]), max(p[k_], p[k_ - 1]))
            zahl[e] = zahl.get(e, 0) + 1
    if any(c != (1 if e in randkanten else 2) for e, c in zahl.items()) or \
            any(e not in zahl for e in randkanten):
        _nein("Riss")
    # Flaeche pruefen
    soll = sum(_flaeche(xy, l) for l in loops)
    ist = sum(_flaeche(alle, p) for p in polys)
    if abs(ist - soll) > 1e-6 * max(abs(soll), 1e-12):
        _nein("deckt nicht")
    kz = {"reihen": reihen, "ring": ring, "breite": breite, "laenge": L,
          "dreiecke": sum(1 for p in polys if len(p) == 3),
          "seiten": [len(A), len(B)], "kosten": round(kosten_, 3)}
    return alle, polys, kz
