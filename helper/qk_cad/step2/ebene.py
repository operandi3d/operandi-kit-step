"""step2.ebene -- ebene Flaechen im Modus Quads (qk_cad 1.48).

Bis 1.47 vernetzte BRepMesh jede Ebene, und `step2.polys` legte die
Dreiecke zu konvexen Vierecken zusammen. Um Bohrungen geht das nicht: Von
einer Ecke aus gesehen ist jeder Bohrungsrand konkav, die Faecher dort
lassen sich nicht paaren. GEMESSEN (10.10.2026, Modus Quads): Ebenen trugen
an der Kundenmodell 6 340 von 15 053 Dreiecken, am Testmodell B 21 065 von 44 573. Ohne
neue Punkte geht kaum etwas (konvexe Stuecke als Leiter: Testmodell B 19 231).

Hier bekommt die Ebene ein eigenes Netz mit inneren Punkten:

* **Groessenfeld:** an jedem festen Randpunkt die Laenge seiner Abschnitte,
  nach innen waechst sie um GRADIENT je Millimeter, hoechstens MAX_GROESSE
  mal die Ausdehnung.
* **Dreiecke:** beschraenkte Delaunay-Triangulierung des Randes, dann
  Umkreismittelpunkte einfuegen, bis jedes Dreieck zum Feld passt. Der Rand
  bleibt, wie er ist (seine Teilung teilen sich die Nachbarn).
* **Quads:** je zwei Dreiecke, bestes Paar zuerst (Ecken nahe 90 Grad);
  uebrige Dreiecke ueber Wege durch Quads (`clip.dreiecke_paaren`).
* **Glaetten:** innere Punkte zur Mitte ihrer Nachbarn, nur solange alle
  Polygone konvex bleiben. Die Flaeche ist eben -- jede Lage ist exakt.

Der Kern (`vernetze`) ist reines Python (numpy fuer das Groessenfeld) und
ohne CAD-Kernel testbar.
"""

from __future__ import annotations

import bisect
import math
from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple

#: Groessenfeld: Zuwachs je Laengeneinheit Abstand vom Rand.
GRADIENT = 0.5
#: Im SubD-Modus (RAND_LAGE gesetzt) eigener Wert -- bleibt vorerst wie
#: GRADIENT. GEMESSEN (12.10.2026): 0,8 gab an Testplatten 6 bis 37 %
#: weniger Polygone, aber an der Kundenmodell (Teil) lag die Grenzflaeche
#: neben einer Ebene 0,40 statt 0,07 mm von der CAD-Form: Wo die Ebene
#: glatt (ohne scharfe Kante) in eine Rundung laeuft, verteilt SubD den
#: Uebergang ueber die Breite der Polygone daneben. Groeber erst, wenn
#: glatte Raender eigene, kleine Abschnitte behalten.
GRADIENT_SUBD = 0.5
#: Ab 1.52 (SubD, nur echte Ebenen): Steigung des Groessenfelds von
#: Randpunkten an HARTEN Kanten (Kantengewicht). Dort haelt das
#: Kantengewicht die Ebene: Eine ebene Flaeche bleibt in SubD eben, egal wie
#: gross ihre Polygone sind. Punkte an weichen Kanten (die Ebene laeuft
#: tangential in eine Rundung, siehe oben) behalten GRADIENT_SUBD. Weich
#: oder hart wie in step2.weld (Normalen beider Flaechen auf der Kante,
#: step2.grid `weich`). None: wie bis 1.51 (ein Gradient fuer alle).
GRADIENT_HART = 0.8
#: Ab 1.52 (SubD, mit GRADIENT_HART): Randgroesse an harten Kanten robust --
#: mindestens der Median der Abschnitte ringsum (ROBUST_FENSTER je Seite).
#: Ein einzelnes kurzes Randstueck (Fensterecke, 0,3 mm) macht dann keine
#: Rosette aus Lage fuer Lage wachsenden Polygonen. 0: aus.
ROBUST_FENSTER = 3


def _gradient() -> float:
    return GRADIENT_SUBD if RAND_LAGE else GRADIENT
#: Groesste Kantenlaenge innen, Anteil an der Ausdehnung der Flaeche.
MAX_GROESSE = 0.25
#: Ein Dreieck wird verfeinert, wenn sein Umkreisradius mehr als
#: VERFEINERN mal das Feld an seinem Schwerpunkt ist.
VERFEINERN = 0.75
#: Hoechstens so viele neue Punkte je Flaeche (Schutz vor Endlosschleifen).
MAX_PUNKTE = 20000
#: Glaettungsrunden.
GLAETTEN = 5
#: Zweites Paaren nach dem Glaetten: kleinster Winkel (Grad) und Suchtiefe.
PAAR_WINKEL_NACH = 3.0
PAAR_TIEFE_NACH = 20
#: Hoechstens so viele Lagen aus Quads um jedes Loch (`ringlagen`, Folge
#: LAGEN); eine Lage entfaellt, wenn sie einem anderen Rand naeher als
#: RING_ABSTAND mal ihre Breite kaeme.
RING_LAGEN = 5
RING_ABSTAND = 1.2
#: Zwei neue Lagen verschiedener Loecher: Abstand ihrer Punkte mindestens
#: RING_NACHBAR mal die Summe der Versaetze.
RING_NACHBAR = 0.6
#: Ab 1.66: schmale Ebenen (Baender, Ringe) als Leiter (step2.band) vor dem
#: freien Netz.
BAND = True
#: Ab 1.48.3: freie Netze aufraeumen (step2.aufraeumen). Aus: wie 1.48.2.
AUFRAEUMEN = True
#: Stand der freien Vernetzung in der Kennung (step2.pipeline):
#: 1 (1.48 bis 1.48.2), 2 (1.48.3: aufgeraeumt, Lage am Aussenrand auch mit
#: Dreieck an einer Ecke), 3 (1.49: runde Scheiben als Gitter,
#: step2.scheibe), 4 (1.50: gewoelbte Flaechen als Ebene in ihrer
#: Abwicklung, step2.abwicklung), 5 (1.52: im SubD-Modus groeber an harten
#: Kanten, GRADIENT_HART, robuste Randgroesse), 6 (1.66: schmale Ebenen als
#: Leiter, step2.band), 7 (1.66.1: Baender mit kleinen Bohrungen als
#: O-Gitter, Laschen am Schleifenanfang).
EBENE_REV = 7


class EbeneError(ValueError):
    """Die Ebene passt nicht; sie bleibt bei BRepMesh."""


# ---------------------------------------------------------------- Geometrie
def _orient(a, b, c) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _incircle(a, b, c, d) -> float:
    """> 0, wenn d im Umkreis des Dreiecks a, b, c (gegen den Uhrzeigersinn)."""
    adx, ady = a[0] - d[0], a[1] - d[1]
    bdx, bdy = b[0] - d[0], b[1] - d[1]
    cdx, cdy = c[0] - d[0], c[1] - d[1]
    ad = adx * adx + ady * ady
    bd = bdx * bdx + bdy * bdy
    cd = cdx * cdx + cdy * cdy
    return (adx * (bdy * cd - bd * cdy) - ady * (bdx * cd - bd * cdx)
            + ad * (bdx * cdy - bdy * cdx))


def _umkreis(a, b, c):
    """(Mittelpunkt, Radius) oder None bei entartetem Dreieck."""
    d = 2.0 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
    if d == 0.0:
        return None
    a2 = a[0] * a[0] + a[1] * a[1]
    b2 = b[0] * b[0] + b[1] * b[1]
    c2 = c[0] * c[0] + c[1] * c[1]
    ux = (a2 * (b[1] - c[1]) + b2 * (c[1] - a[1]) + c2 * (a[1] - b[1])) / d
    uy = (a2 * (c[0] - b[0]) + b2 * (a[0] - c[0]) + c2 * (b[0] - a[0])) / d
    return (ux, uy), math.hypot(a[0] - ux, a[1] - uy)


def _schneiden(p, q, r, s) -> bool:
    """Schneiden sich die Strecken p-q und r-s echt (nicht an den Enden)?"""
    o1, o2 = _orient(p, q, r), _orient(p, q, s)
    o3, o4 = _orient(r, s, p), _orient(r, s, q)
    return o1 * o2 < 0.0 and o3 * o4 < 0.0


# ------------------------------------------------------ Triangulierung (CDT)
class _Netz:
    """Dreiecke mit gerichteten Kanten -> Dreieck. Punkte in `xy` (Liste)."""

    def __init__(self, xy):
        self.xy = xy
        self.tri: Dict[int, Tuple[int, int, int]] = {}
        self.kante: Dict[Tuple[int, int], int] = {}
        self.fest: set = set()                  # ungerichtete feste Kanten
        self.naechste = 0
        self.letzte = None

    def neu(self, a, b, c) -> int:
        t = self.naechste
        self.naechste += 1
        self.tri[t] = (a, b, c)
        self.kante[(a, b)] = t
        self.kante[(b, c)] = t
        self.kante[(c, a)] = t
        self.letzte = t
        return t

    def weg(self, t) -> None:
        a, b, c = self.tri.pop(t)
        for e in ((a, b), (b, c), (c, a)):
            if self.kante.get(e) == t:
                del self.kante[e]

    def ist_fest(self, a, b) -> bool:
        return (min(a, b), max(a, b)) in self.fest

    def finde(self, p, start=None, ueber_fest=True) -> Optional[int]:
        """Dreieck, das p enthaelt (Laufen ueber Nachbarn). Mit
        ueber_fest=False None, sobald eine feste Kante zu kreuzen waere."""
        t = start if start in self.tri else self.letzte
        if t not in self.tri:
            t = next(iter(self.tri))
        xy = self.xy
        for _schritt in range(100000):
            a, b, c = self.tri[t]
            for u, v in ((a, b), (b, c), (c, a)):
                if _orient(xy[u], xy[v], p) < 0.0:
                    if not ueber_fest and self.ist_fest(u, v):
                        return None
                    n = self.kante.get((v, u))
                    if n is None:
                        return None
                    t = n
                    break
            else:
                return t
        return None

    def einfuegen(self, i, t, achte_fest=False) -> List[int]:
        """Bowyer-Watson: Punkt i liegt in Dreieck t. Hoehle ueber alle
        Dreiecke, deren Umkreis i enthaelt (mit achte_fest nicht ueber feste
        Kanten hinweg). Rueckgabe: neue Dreiecke."""
        xy = self.xy
        p = xy[i]
        hoehle = {t}
        offen = [t]
        while offen:
            s = offen.pop()
            a, b, c = self.tri[s]
            for u, v in ((a, b), (b, c), (c, a)):
                if achte_fest and self.ist_fest(u, v):
                    continue
                n = self.kante.get((v, u))
                if n is None or n in hoehle:
                    continue
                x, y, z = self.tri[n]
                if _incircle(xy[x], xy[y], xy[z], p) > 0.0:
                    hoehle.add(n)
                    offen.append(n)
        rand = []
        for s in hoehle:
            a, b, c = self.tri[s]
            for u, v in ((a, b), (b, c), (c, a)):
                if self.kante.get((v, u)) not in hoehle:
                    rand.append((u, v))
        for s in hoehle:
            self.weg(s)
        neu = []
        for u, v in rand:
            if _orient(xy[u], xy[v], p) <= 0.0:
                raise EbeneError("Hoehle nicht sternfoermig")
            neu.append(self.neu(u, v, i))
        return neu

    def kreuzende(self, a, b) -> List[Tuple[int, int]]:
        """Kanten, die die Strecke a-b echt schneiden."""
        xy = self.xy
        out = []
        for (u, v) in self.kante:
            if u < v and (v, u) in self.kante and u not in (a, b) and \
                    v not in (a, b) and _schneiden(xy[a], xy[b], xy[u], xy[v]):
                out.append((u, v))
        return out

    def kippen(self, u, v) -> Optional[Tuple[int, int]]:
        """Kante u-v kippen (zwei Dreiecke u,v,w und v,u,z -> w,z). None,
        wenn das Viereck nicht konvex ist."""
        t1, t2 = self.kante.get((u, v)), self.kante.get((v, u))
        if t1 is None or t2 is None:
            return None
        w = [n for n in self.tri[t1] if n not in (u, v)][0]
        z = [n for n in self.tri[t2] if n not in (u, v)][0]
        xy = self.xy
        if _orient(xy[w], xy[z], xy[v]) <= 0.0 or \
                _orient(xy[z], xy[w], xy[u]) <= 0.0:
            return None
        self.weg(t1)
        self.weg(t2)
        self.neu(w, z, v)
        self.neu(z, w, u)
        return (w, z)


def _cdt(punkte, loops) -> _Netz:
    """Beschraenkte Delaunay-Triangulierung des Gebiets (Umriss gegen,
    Loecher im Uhrzeigersinn; `loops` Knotennummern in `punkte`)."""
    xs = [p[0] for p in punkte]
    ys = [p[1] for p in punkte]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    d = max(x1 - x0, y1 - y0) or 1.0
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    xy = list(punkte)
    s0 = len(xy)
    xy += [(cx - 20 * d, cy - 20 * d), (cx + 20 * d, cy - 20 * d),
           (cx, cy + 20 * d)]
    netz = _Netz(xy)
    netz.neu(s0, s0 + 1, s0 + 2)
    knoten = sorted({n for l in loops for n in l})
    # Reihenfolge entlang der Raender: Laufen bleibt kurz
    for i in knoten:
        t = netz.finde(xy[i])
        if t is None:
            # Laufen gescheitert (Rundung): alle Dreiecke durchsuchen
            p = xy[i]
            for s_, (a, b, c) in netz.tri.items():
                if _orient(xy[a], xy[b], p) >= 0.0 and \
                        _orient(xy[b], xy[c], p) >= 0.0 and \
                        _orient(xy[c], xy[a], p) >= 0.0:
                    t = s_
                    break
        if t is None:
            # Punkt auf einer Kante, die Rundung macht beide Nachbarn knapp
            # negativ (ab 1.48.1; GESEHEN an einem schraegen Rechteck um ein
            # Fenster, Punkte einer Geraden nicht genau auf einer Linie)
            p = xy[i]
            eps = -1e-12 * d * d
            for s_, (a, b, c) in netz.tri.items():
                if _orient(xy[a], xy[b], p) >= eps and \
                        _orient(xy[b], xy[c], p) >= eps and \
                        _orient(xy[c], xy[a], p) >= eps:
                    t = s_
                    break
        if t is None:
            raise EbeneError("Punkt nicht gefunden")
        netz.einfuegen(i, t)
    # Randkanten erzwingen (Sloan: kreuzende Kanten kippen)
    for l in loops:
        for k in range(len(l)):
            a, b = l[k], l[(k + 1) % len(l)]
            netz.fest.add((min(a, b), max(a, b)))
            if (a, b) in netz.kante or (b, a) in netz.kante:
                continue
            kreuz = deque(netz.kreuzende(a, b))
            runden = 0
            while kreuz:
                runden += 1
                if runden > 100000:
                    raise EbeneError("Randkante nicht erzwungen")
                u, v = kreuz.popleft()
                if (u, v) not in netz.kante:
                    continue
                neu = netz.kippen(u, v)
                if neu is None:
                    kreuz.append((u, v))
                    continue
                w, z = neu
                if w not in (a, b) and z not in (a, b) and \
                        _schneiden(xy[a], xy[b], xy[w], xy[z]):
                    kreuz.append((w, z))
            if (a, b) not in netz.kante and (b, a) not in netz.kante:
                raise EbeneError("Randkante fehlt")
    # Aussen und Loecher entfernen: Tiefe ueber feste Kanten
    tiefe: Dict[int, int] = {}
    offen = deque()
    for t, (a, b, c) in netz.tri.items():
        if a >= s0 or b >= s0 or c >= s0:
            tiefe[t] = 0
            offen.append(t)
    while offen:
        t = offen.popleft()
        a, b, c = netz.tri[t]
        for u, v in ((a, b), (b, c), (c, a)):
            n = netz.kante.get((v, u))
            if n is None or n in tiefe:
                continue
            tiefe[n] = tiefe[t] + (1 if netz.ist_fest(u, v) else 0)
            if netz.ist_fest(u, v):
                offen.append(n)
            else:
                offen.appendleft(n)
    for t in list(netz.tri):
        if tiefe.get(t, 0) % 2 == 0:
            netz.weg(t)
    if not netz.tri:
        raise EbeneError("kein Dreieck im Gebiet")
    return netz


# ------------------------------------------------------------ Groessenfeld
#: Ab so vielen Randpunkten sucht das Groessenfeld ueber Faecher (exakt,
#: ringweise nach aussen) statt ueber alle Punkte. GEMESSEN (Testmodell B, Streifen
#: 10 : 1 mit 20 Bohrungen, 10.10.2026): Eine Naeherung auf einem Gitter
#: 64 x 64 ueberschaetzte das Feld neben den Bohrungen; Quads ueberspannten
#: mehrere Lochabschnitte, 242 Dreiecke blieben.
FELD_PUNKTE = 300


def groessenfeld(randpunkte, laengen, gradient=GRADIENT, hoechstens=None):
    """h(x, y) = min_i (l_i + gradient * |p - p_i|), hoechstens `hoechstens`.
    Bei vielen Randpunkten ueber Faecher: Zellen ringweise um den Punkt, bis
    keine weitere Zelle das Minimum noch unterbieten kann."""
    import numpy as np
    P = np.asarray(randpunkte, float).reshape(-1, 2)
    L = np.asarray(laengen, float)
    if len(P) < FELD_PUNKTE:
        def h(x, y):
            d = np.hypot(P[:, 0] - x, P[:, 1] - y)
            w = float(np.min(L + gradient * d))
            return min(w, hoechstens) if hoechstens else w
        return h
    x0, y0 = P.min(axis=0)
    x1, y1 = P.max(axis=0)
    ausdehnung = max(x1 - x0, y1 - y0) or 1.0
    zelle = max(ausdehnung / 64.0, 1e-9)
    faecher: Dict[Tuple[int, int], list] = {}
    for (px, py), l in zip(P.tolist(), L.tolist()):
        faecher.setdefault((int((px - x0) // zelle), int((py - y0) // zelle)),
                           []).append((px, py, l))
    l_min = float(L.min())
    nx_ = int((x1 - x0) // zelle) + 1
    ny_ = int((y1 - y0) // zelle) + 1
    r_max = max(nx_, ny_) + 2

    def h(x, y):
        ix, iy = int((x - x0) // zelle), int((y - y0) // zelle)
        best = hoechstens if hoechstens else float("inf")
        for r in range(r_max):
            if r >= 2 and l_min + gradient * (r - 1) * zelle >= best:
                break
            for i in range(ix - r, ix + r + 1):
                for j in ((iy - r, iy + r) if abs(i - ix) != r
                          else range(iy - r, iy + r + 1)):
                    for px, py, l in faecher.get((i, j), ()):
                        w = l + gradient * math.hypot(px - x, py - y)
                        if w < best:
                            best = w
        return best
    return h


#: Ab 1.52: Nahe weichen Kanten waechst das Feld hoechstens um diesen Anteil
#: des Abstands zur naechsten weichen Kante ueber das Feld bis 1.51 hinaus
#: (`groessenfeld_weich`) -- erst ab WEICH_RUHE mal der Groesse dort.
#: GEMESSEN (Kundenmodell, 12.10.2026, alle 14 Protos, Polygone / Dreiecke / Pole):
#: WEICH_RUHE 0 33 132 / 2 650 / 3 215, 2,0 33 781 / 2 636 / 3 368 (1.51:
#: 34 705 / 2 584 / 3 564); Grenzflaeche Teil, Punkte an Ebenen und
#: ein Ring darum, ueber 0,1 mm 545 bzw. 533 (1.51: 534, 1.50: 545),
#: groesste Abstaende gleich; alle Punkte (WEICH_RUHE 0): 1 082 von 49 758
#: (1.51: 1 089 von 53 240).
WEICH_ZUWACHS = 0.25
WEICH_RUHE = 0.0


def groessenfeld_weich(randpunkte, laengen, weich, gradient, gradient_hart,
                       hoechstens=None, laengen_alt=None):
    """Ab 1.52: Groessenfeld mit zwei Steigungen -- von Punkten mit
    `weich[i]` (weiche Kante, die Ebene laeuft tangential in eine Rundung)
    `gradient`, von den anderen `gradient_hart`; das kleinere gilt. Nahe
    weicher Punkte hoechstens das Feld bis 1.51 (alle Punkte, `gradient`,
    `laengen_alt`) plus WEICH_ZUWACHS x (Abstand zum naechsten weichen Punkt
    minus WEICH_RUHE x Feld der weichen Punkte): Die Polygone an weichen
    Kanten bleiben so klein wie bisher, auch wo harte Kanten in der Naehe
    liegen (Ecken, schmale Stege)."""
    w = [i for i, x in enumerate(weich) if x]
    hs = [i for i, x in enumerate(weich) if not x]
    felder = []
    if w:
        felder.append(groessenfeld([randpunkte[i] for i in w], [laengen[i] for i in w],
                                   gradient, hoechstens))
    if hs:
        felder.append(groessenfeld([randpunkte[i] for i in hs], [laengen[i] for i in hs],
                                   gradient_hart, hoechstens))
    if w and hs:
        f_alt = groessenfeld(randpunkte, laengen_alt if laengen_alt is not None else laengen,
                             gradient, hoechstens)
        f_w = groessenfeld([randpunkte[i] for i in w], [0.0] * len(w), 1.0, None)
        f1, f2 = felder
        z, ruhe = WEICH_ZUWACHS, WEICH_RUHE

        def h(x, y):
            a = f1(x, y)
            return min(a, f2(x, y), f_alt(x, y) + z * max(0.0, f_w(x, y) - ruhe * a))
        return h
    return felder[0]


def laengen_robust(punkte, loops, laengen, weich, fenster=None) -> list:
    """Ab 1.52: Randgroesse je Punkt an harten Kanten mindestens der Median
    der 2 x `fenster` Abschnitte ringsum (weiche Punkte bleiben)."""
    fenster = ROBUST_FENSTER if fenster is None else fenster
    out = list(laengen)
    if not fenster:
        return out
    for l in loops:
        n = len(l)
        if n < 3:
            continue
        s = [math.hypot(punkte[l[(k + 1) % n]][0] - punkte[l[k]][0],
                        punkte[l[(k + 1) % n]][1] - punkte[l[k]][1]) for k in range(n)]
        for k in range(n):
            i = l[k]
            if weich[i]:
                continue
            fen = sorted(s[(k + j) % n] for j in range(-fenster, fenster))
            m = len(fen)
            med = fen[m // 2] if m % 2 else 0.5 * (fen[m // 2 - 1] + fen[m // 2])
            if med > out[i]:
                out[i] = med
    return out


def _weich_naechster(pr, punkte, weich) -> list:
    """Weich-Merkmal je Punkt von `pr` (Rand zuerst, dann neue Punkte der
    Lagen): neue Punkte wie der naechste Randpunkt."""
    out = [bool(x) for x in weich]
    if len(pr) <= len(punkte):
        return out
    import numpy as np
    P = np.asarray(punkte, float)
    W = np.asarray(out, bool)
    for q in pr[len(punkte):]:
        d = (P[:, 0] - q[0]) ** 2 + (P[:, 1] - q[1]) ** 2
        out.append(bool(W[int(np.argmin(d))]))
    return out


# --------------------------------------------------------------- Vernetzen
def _verfeinern(netz: _Netz, h, max_punkte=MAX_PUNKTE) -> int:
    """Umkreismittelpunkte einfuegen, bis jedes Dreieck zum Feld passt.
    Nie ueber feste Kanten hinweg, nie in den Durchmesserkreis einer
    festen Kante (der Rand bleibt). Rueckgabe: neue Punkte."""
    xy = netz.xy
    erledigt = set()
    neu = 0
    offen = deque(netz.tri.keys())
    while offen and neu < max_punkte:
        t = offen.popleft()
        if t not in netz.tri or t in erledigt:
            continue
        a, b, c = netz.tri[t]
        uk = _umkreis(xy[a], xy[b], xy[c])
        if uk is None:
            erledigt.add(t)
            continue
        m, r = uk
        sx = (xy[a][0] + xy[b][0] + xy[c][0]) / 3.0
        sy = (xy[a][1] + xy[b][1] + xy[c][1]) / 3.0
        if r <= VERFEINERN * h(sx, sy):
            erledigt.add(t)
            continue
        ziel = netz.finde(m, t, ueber_fest=False)
        if ziel is None:
            erledigt.add(t)
            continue
        # Durchmesserkreis fester Kanten in der Naehe: Statt des Umkreis-
        # mittelpunkts die Spitze eines fast gleichseitigen Dreiecks auf der
        # Randkante (der Rand bleibt ungeteilt). GEMESSEN (Testmodell B, Streifen
        # mit 20 Bohrungen zu 64 Punkten, 10.10.2026): sonst blieben lange
        # spitze Dreiecke vom Lochrand nach innen, 220 davon ohne Partner.
        schlecht = None
        for s in (t, ziel):
            for u, v in ((netz.tri[s][0], netz.tri[s][1]),
                         (netz.tri[s][1], netz.tri[s][2]),
                         (netz.tri[s][2], netz.tri[s][0])):
                if netz.ist_fest(u, v):
                    pu, pv = xy[u], xy[v]
                    mx, my = 0.5 * (pu[0] + pv[0]), 0.5 * (pu[1] + pv[1])
                    l_ = math.hypot(pu[0] - pv[0], pu[1] - pv[1])
                    if math.hypot(m[0] - mx, m[1] - my) < 0.5 * l_:
                        schlecht = (u, v, mx, my, l_)
        if schlecht is not None:
            u, v, mx, my, l_ = schlecht
            pu, pv = xy[u], xy[v]
            # links von u->v liegt das Gebiet (Dreieck u, v, w)
            nx_, ny_ = -(pv[1] - pu[1]) / l_, (pv[0] - pu[0]) / l_
            if netz.kante.get((u, v)) is None:
                nx_, ny_ = -nx_, -ny_
            m = (mx + 0.8 * l_ * nx_, my + 0.8 * l_ * ny_)
            ziel = netz.finde(m, t, ueber_fest=False)
            if ziel is None:
                erledigt.add(t)
                continue
            a2, b2, c2 = netz.tri[ziel]
            if min(math.hypot(m[0] - xy[q][0], m[1] - xy[q][1])
                   for q in (a2, b2, c2)) < 0.5 * l_:
                erledigt.add(t)
                continue
            gesperrt = False
            for u2, v2 in ((a2, b2), (b2, c2), (c2, a2)):
                if netz.ist_fest(u2, v2) and (u2, v2) != (u, v):
                    q1, q2 = xy[u2], xy[v2]
                    if math.hypot(m[0] - 0.5 * (q1[0] + q2[0]),
                                  m[1] - 0.5 * (q1[1] + q2[1])) < \
                            0.5 * math.hypot(q1[0] - q2[0], q1[1] - q2[1]):
                        gesperrt = True
            if gesperrt:
                erledigt.add(t)
                continue
        xy.append(m)
        i = len(xy) - 1
        try:
            neue = netz.einfuegen(i, ziel, achte_fest=True)
        except EbeneError:
            raise
        neu += 1
        offen.extend(neue)
    return neu


def _quad_guete(q, xy) -> Optional[float]:
    """Groesste Abweichung einer Ecke von 90 Grad (Grad), None wenn nicht
    konvex."""
    worst = 0.0
    for i in range(4):
        a, b, c = xy[q[i - 1]], xy[q[i]], xy[q[(i + 1) % 4]]
        e1 = (a[0] - b[0], a[1] - b[1])
        e2 = (c[0] - b[0], c[1] - b[1])
        if _orient(a, b, c) <= 0.0:
            return None
        l = math.hypot(*e1) * math.hypot(*e2)
        if l <= 0.0:
            return None
        w = math.degrees(math.acos(max(-1.0, min(1.0, (e1[0] * e2[0] + e1[1] * e2[1]) / l))))
        worst = max(worst, abs(w - 90.0))
    return worst


#: Paare mit einer Ecke weiter als so viele Grad von 90 werden nur genommen,
#: wenn nichts Besseres geht (zweite Runde ueber `dreiecke_paaren`).
PAAR_GRENZE = 60.0


def groesste_paarung(n, nachbarn, paar) -> List[int]:
    """Groesste Paarung in einem allgemeinen Graphen (Edmonds, Blueten),
    ausgehend von der Paarung `paar` (Liste, -1 = frei; wird veraendert).
    `nachbarn[v]`: Liste der Nachbarn. Rueckgabe: `paar`."""
    def lca(a, b, basis, vor):
        gesehen = set()
        while True:
            a = basis[a]
            gesehen.add(a)
            if paar[a] == -1:
                break
            a = vor[paar[a]]
        while True:
            b = basis[b]
            if b in gesehen:
                return b
            b = vor[paar[b]]

    def markiere(v, b, kind, basis, vor, bluete):
        while basis[v] != b:
            bluete.add(basis[v])
            bluete.add(basis[paar[v]])
            vor[v] = kind
            kind = paar[v]
            v = vor[paar[v]]

    def suche(wurzel):
        vor = {}
        basis = {}
        benutzt = {wurzel}
        besucht = [wurzel]

        def b_(x):
            return basis.get(x, x)

        def v_(x):
            return vor.get(x, -1)
        schlange = deque([wurzel])
        while schlange:
            v = schlange.popleft()
            for to in nachbarn[v]:
                if b_(v) == b_(to) or paar[v] == to:
                    continue
                if to == wurzel or (paar[to] != -1 and v_(paar[to]) != -1):
                    # Bluete
                    class _B(dict):
                        def __missing__(self, k):
                            return k

                    class _V(dict):
                        def __missing__(self, k):
                            return -1
                    bb, vv = _B(basis), _V(vor)
                    neue = lca(v, to, bb, vv)
                    bluete = set()
                    markiere(v, neue, to, bb, vv, bluete)
                    markiere(to, neue, v, bb, vv, bluete)
                    vor.update(vv)
                    for i in list(besucht):
                        if b_(i) in bluete:
                            basis[i] = neue
                    # auch Knoten, deren Basis sich gerade aendert
                    for i in list(bluete):
                        basis[i] = neue
                    for i in list(besucht) + list(bluete):
                        if b_(i) == neue and i not in benutzt:
                            benutzt.add(i)
                            besucht.append(i)
                            schlange.append(i)
                elif v_(to) == -1:
                    vor[to] = v
                    if paar[to] == -1:
                        return to, vor
                    t2 = paar[to]
                    if t2 not in benutzt:
                        benutzt.add(t2)
                        besucht.append(t2)
                        besucht.append(to)
                        schlange.append(t2)
        return -1, vor
    for wurzel in range(n):
        if paar[wurzel] != -1 or not nachbarn[wurzel]:
            continue
        ende, vor = suche(wurzel)
        while ende != -1:
            pv = vor[ende]
            ppv = paar[pv]
            paar[ende], paar[pv] = pv, ende
            ende = ppv
    return paar


#: Kleinster Winkel (Grad) eines Quads aus zwei Dreiecken beim Paaren.
PAAR_WINKEL = 6.0


def _paaren(netz: _Netz) -> List[List[int]]:
    """Dreiecke zu Quads: groesste Paarung (Edmonds, `groesste_paarung`)
    im Graphen der Dreiecke, verbunden ueber innere Kanten, deren beide
    Dreiecke ein konvexes Quad ohne Ecke unter PAAR_WINKEL ergeben;
    Startpaarung gierig, bestes Quad (Ecken nahe 90 Grad) zuerst."""
    from .clip import _paar_quad
    xy = netz.xy
    ids = list(netz.tri)
    nr = {t: i for i, t in enumerate(ids)}
    n = len(ids)
    nachbarn: List[list] = [[] for _ in range(n)]
    quad = {}
    kand = []
    s_min = math.sin(math.radians(PAAR_WINKEL))
    for (u, v), t1 in netz.kante.items():
        t2 = netz.kante.get((v, u))
        if t2 is None or t1 >= t2 or netz.ist_fest(u, v):
            continue
        q = _paar_quad(list(netz.tri[t1]), list(netz.tri[t2]), u, v)
        g = _quad_guete(q, xy)
        if g is None:
            continue
        # kein Winkel unter PAAR_WINKEL, keiner ueber 180 - PAAR_WINKEL
        ok = True
        for i in range(4):
            a_, b_, c_ = xy[q[i - 1]], xy[q[i]], xy[q[(i + 1) % 4]]
            e1 = (a_[0] - b_[0], a_[1] - b_[1])
            e2 = (c_[0] - b_[0], c_[1] - b_[1])
            l = math.hypot(*e1) * math.hypot(*e2)
            if l <= 0.0 or abs(e1[0] * e2[1] - e1[1] * e2[0]) / l < s_min:
                ok = False
                break
        if not ok:
            continue
        i1, i2 = nr[t1], nr[t2]
        nachbarn[i1].append(i2)
        nachbarn[i2].append(i1)
        quad[(min(i1, i2), max(i1, i2))] = q
        kand.append((g, i1, i2))
    kand.sort()
    paar = [-1] * n
    for _g, i1, i2 in kand:
        if paar[i1] == -1 and paar[i2] == -1:
            paar[i1], paar[i2] = i2, i1
    groesste_paarung(n, nachbarn, paar)
    out = []
    for i in range(n):
        j = paar[i]
        if j == -1:
            out.append(list(netz.tri[ids[i]]))
        elif i < j:
            out.append(quad[(i, j)])
    return out


def _glaetten(polys, xy, fest, runden=GLAETTEN) -> None:
    """Innere Punkte zur Mitte ihrer Nachbarn (Kanten der Polygone), nur
    wenn danach alle Polygone daran noch konvex sind."""
    nachbarn: Dict[int, set] = {}
    an: Dict[int, list] = {}
    for k, l in enumerate(polys):
        for i in range(len(l)):
            a, b = l[i], l[(i + 1) % len(l)]
            nachbarn.setdefault(a, set()).add(b)
            nachbarn.setdefault(b, set()).add(a)
            an.setdefault(a, []).append(k)

    def konvex(l):
        n = len(l)
        for i in range(n):
            if _orient(xy[l[i - 1]], xy[l[i]], xy[l[(i + 1) % n]]) <= 0.0:
                return False
        return True
    for _r in range(runden):
        for p in nachbarn:
            if p in fest:
                continue
            nb = nachbarn[p]
            mx = sum(xy[q][0] for q in nb) / len(nb)
            my = sum(xy[q][1] for q in nb) / len(nb)
            alt = xy[p]
            xy[p] = (mx, my)
            if not all(konvex(polys[k]) for k in an[p]):
                xy[p] = alt


def _abstand_strecke(p, a, b) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    l2 = dx * dx + dy * dy
    t = 0.0 if l2 <= 0.0 else max(0.0, min(1.0, ((p[0] - a[0]) * dx
                                                + (p[1] - a[1]) * dy) / l2))
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def _richtungen(xy, l):
    """Je Knoten der Schleife (Gebiet links): Versatzrichtung (Winkel-
    halbierende der linken Normalen), Faktor 1/cos des halben Knicks
    (hoechstens 2) und mittlere Abschnittslaenge. None, wenn entartet."""
    n = len(l)
    out = []
    for k in range(n):
        a, p, b = xy[l[k - 1]], xy[l[k]], xy[l[(k + 1) % n]]
        d1 = (p[0] - a[0], p[1] - a[1])
        d2 = (b[0] - p[0], b[1] - p[1])
        l1, l2 = math.hypot(*d1), math.hypot(*d2)
        if l1 <= 0.0 or l2 <= 0.0:
            return None
        n1 = (-d1[1] / l1, d1[0] / l1)
        n2 = (-d2[1] / l2, d2[0] / l2)
        m = (n1[0] + n2[0], n1[1] + n2[1])
        lm = math.hypot(*m)
        if lm <= 1e-9:
            return None
        m = (m[0] / lm, m[1] / lm)
        cos_h = m[0] * n1[0] + m[1] * n1[1]
        out.append((m, 1.0 / max(0.5, cos_h), 0.5 * (l1 + l2)))
    return out


def _lage(xy, l, art):
    """Eine Lage um die Schleife l (Gebiet links). art "ring": jeder Knoten
    um seine Abschnittslaenge versetzt, Quads (p_k, p_k+1, q_k+1, q_k).
    art "halb": Uebergang 2:1 -- je vier Abschnitte werden aussen zwei
    (sechs Quads, drei Punkte auf halber Hoehe), der Rest wie "ring", nur
    doppelt so hoch. Rueckgabe: (neue Punkte {Schluessel: (x, y)}, Quads
    aus Knoten oder Schluesseln, neue Schleife, Versatz je neuem Punkt)
    oder None."""
    r = _richtungen(xy, l)
    if r is None:
        return None
    n = len(l)

    def punkt(k, faktor):
        (mx, my), f, w = r[k]
        p = xy[l[k]]
        d = faktor * f * w
        return (p[0] + d * mx, p[1] + d * my), d
    neu, quads, schleife, weite = {}, [], [], {}

    def setze(key, k, faktor):
        if key not in neu:
            neu[key], weite[key] = punkt(k, faktor)
        return key
    if art == "ring":
        for k in range(n):
            setze(("q", k), k, 1.0)
        # An spitzen Ecken (rechter Winkel bei gleich langen Abschnitten)
        # fallen die versetzten Punkte zusammen: zu einem Punkt machen, die
        # zwei Dreiecke dort werden ein Eckquad [a, c, b, Q].
        vater = list(range(n))

        def wurzel(x):
            while vater[x] != x:
                vater[x] = vater[vater[x]]
                x = vater[x]
            return x
        for k in range(n):
            j = (k + 1) % n
            a, b = neu[("q", k)], neu[("q", j)]
            if math.hypot(a[0] - b[0], a[1] - b[1]) < 0.25 * min(
                    weite[("q", k)], weite[("q", j)]):
                vater[wurzel(j)] = wurzel(k)
        name = {k: ("q", wurzel(k)) for k in range(n)}
        if len(set(name.values())) < 3:
            return None
        stuecke = []
        for k in range(n):
            j = (k + 1) % n
            if name[k] == name[j]:
                stuecke.append([l[k], l[j], name[k]])
            else:
                stuecke.append([l[k], l[j], name[j], name[k]])
        k = 0
        fertig = []
        while k < len(stuecke):
            st = stuecke[k]
            if len(st) == 3:
                kette = list(st[:2])
                while k + 1 < len(stuecke) and len(stuecke[k + 1]) == 3 \
                        and stuecke[k + 1][2] == st[2]:
                    k += 1
                    kette.append(stuecke[k][1])
                fertig.append(kette + [st[2]])
            else:
                fertig.append(st)
            k += 1
        if len(fertig) > 1 and len(fertig[0]) >= 3 and len(fertig[-1]) >= 3 \
                and fertig[0][-1] == fertig[-1][-1] \
                and len(stuecke[0]) == 3 and len(stuecke[-1]) == 3:
            erst = fertig.pop(0)
            letzt = fertig.pop()
            fertig.append(letzt[:-1] + erst[1:])
        if any(len(q) > 4 for q in fertig):
            return None
        quads = fertig
        for k in range(n):
            if not schleife or schleife[-1] != name[k]:
                schleife.append(name[k])
        while len(schleife) > 1 and schleife[0] == schleife[-1]:
            schleife.pop()
        for key in list(neu):
            if key not in set(name.values()):
                del neu[key]
                weite.pop(key, None)
        return neu, quads, schleife, weite
    bloecke = n // 4
    if bloecke == 0:
        return None
    for j in range(bloecke):
        i0 = 4 * j
        p = [l[(i0 + t) % n] for t in range(5)]
        q0 = setze(("q", i0 % n), i0 % n, 2.0)
        q2 = setze(("q", i0 + 2), i0 + 2, 2.0)
        q4 = setze(("q", (i0 + 4) % n), (i0 + 4) % n, 2.0)
        m1 = setze(("m", i0 + 1), i0 + 1, 1.0)
        x2 = setze(("m", i0 + 2), i0 + 2, 1.0)
        m3 = setze(("m", i0 + 3), i0 + 3, 1.0)
        quads += [[p[0], p[1], m1, q0], [p[1], p[2], x2, m1],
                  [p[2], p[3], m3, x2], [p[3], p[4], q4, m3],
                  [q0, m1, x2, q2], [x2, m3, q4, q2]]
        schleife += [q0, q2]
    for k in range(4 * bloecke, n):
        setze(("q", k), k, 2.0)
        setze(("q", (k + 1) % n), (k + 1) % n, 2.0)
        quads.append([l[k], l[(k + 1) % n], ("q", (k + 1) % n), ("q", k)])
        schleife.append(("q", k))
    return neu, quads, schleife, weite


#: Folge der Lagen um ein Loch: Uebergaenge 2:1, solange Platz ist und die
#: Abschnitte kleiner als die groesste Kantenlaenge sind. GEMESSEN (Platte
#: 50 x 30 mit drei Bohrungen, 10.10.2026): erst ein ganzer Ring, dann 2:1
#: 539 Quads; gleich 2:1 407 Quads, beide 2 Dreiecke.
LAGEN = ("halb", "halb", "halb", "halb", "halb")


#: Im SubD-Modus (step2.obj setzt es fuer die Dauer des Vernetzens): eine
#: Lage Quads auch innen am Aussenrand, damit die Randpunkte keine Faecher
#: tragen -- dort laufen die Loops (und Stuetzkanten) sauber weiter.
RAND_LAGE = False


def ringlagen(punkte, loops, lagen=RING_LAGEN, max_groesse=None,
              aussen=False):
    """Lagen aus Quads um die Loecher (loops[1:], im Uhrzeigersinn; das
    Gebiet liegt links): erst ein Ring, dann Uebergaenge 2:1 (`_lage`,
    LAGEN). Eine Lage gilt nur, wenn alle ihre Quads konvex sind und kein
    neuer Punkt einem anderen Rand oder einer anderen neuen Lage naeher als
    RING_ABSTAND mal seinen Versatz kommt. `lagen` begrenzt die Zahl (0:
    keine); `max_groesse`: keine Lage mehr, wenn die Abschnitte schon so
    lang sind.

    Rueckgabe: (Punkte, Schleifen des Restgebiets, Quads der Lagen)."""
    xy = list(punkte)
    aktuell = [list(l) for l in loops]
    quads: List[List[int]] = []
    folge = list(LAGEN)[:max(0, lagen)] if lagen is not None else list(LAGEN)
    fertig = set()
    for schritt, art in enumerate(folge):
        geplant = {}
        for li in range(0 if aussen else 1, len(aktuell)):
            if li in fertig:
                continue
            if li == 0:
                # Aussenrand: genau eine Lage, gleich hoch wie die Abschnitte
                if schritt > 0:
                    fertig.add(0)
                    continue
                art_l = "ring"
            else:
                art_l = art
            l = aktuell[li]
            if len(l) < 3:
                continue
            if max_groesse:
                r = _richtungen(xy, l)
                if r is None or max(x[2] for x in r) >= max_groesse:
                    fertig.add(li)
                    continue
            lage = _lage(xy, l, art_l)
            if lage is None:
                fertig.add(li)
                continue
            geplant[li] = lage
        if not geplant:
            break
        import numpy as np
        seg_a, seg_b, seg_l = [], [], []
        for lj, l in enumerate(aktuell):
            for k in range(len(l)):
                seg_a.append(xy[l[k]])
                seg_b.append(xy[l[(k + 1) % len(l)]])
                seg_l.append(lj)
        SA, SB = np.array(seg_a, float), np.array(seg_b, float)
        SL = np.array(seg_l)
        D = SB - SA
        DD = np.maximum((D * D).sum(axis=1), 1e-300)

        def abstaende(P, auswahl):
            """Abstand jedes Punkts (Zeilen) zu den ausgewaehlten Rand-
            strecken (Spalten)."""
            sa, d, dd = SA[auswahl], D[auswahl], DD[auswahl]
            t = ((P[:, None, :] - sa[None, :, :]) * d[None, :, :]).sum(axis=2) / dd
            t = np.clip(t, 0.0, 1.0)
            F = sa[None, :, :] + t[:, :, None] * d[None, :, :] - P[:, None, :]
            return np.sqrt((F * F).sum(axis=2))
        bbox = {}
        for li_, (neu_, _q, _s, weite_) in geplant.items():
            P_ = np.array(list(neu_.values()), float)
            r_ = RING_ABSTAND * max(weite_.values())
            bbox[li_] = (P_.min(axis=0) - r_, P_.max(axis=0) + r_)
        gut = {}
        for li, (neu, qs, schl, weite) in geplant.items():
            def p_(x):
                return neu[x] if isinstance(x, tuple) else xy[x]
            # Ab 1.48.3 je Polygonlaenge: Die Lage am Aussenrand kann an einer
            # Ecke ein Dreieck haben (zwei versetzte Punkte fallen zusammen,
            # `_lage`). Bis 1.48.2 hier "% 4" -- IndexError, und die Ebene
            # fiel an BRepMesh.
            ok = all(_orient(p_(q[i - 1]), p_(q[i]), p_(q[(i + 1) % len(q)])) > 0.0
                     for q in qs for i in range(len(q)))
            schl_l = list(neu)
            P = np.array([neu[x] for x in schl_l], float)
            W = np.array([weite[x] for x in schl_l], float)
            if ok:
                rand_ = RING_ABSTAND * float(W.max())
                x0, y0 = P.min(axis=0) - rand_
                x1, y1 = P.max(axis=0) + rand_
                nah = (SL != li) & \
                    (np.minimum(SA[:, 0], SB[:, 0]) <= x1) & \
                    (np.maximum(SA[:, 0], SB[:, 0]) >= x0) & \
                    (np.minimum(SA[:, 1], SB[:, 1]) <= y1) & \
                    (np.maximum(SA[:, 1], SB[:, 1]) >= y0)
                if nah.any():
                    A = abstaende(P, nah)
                    if (A < RING_ABSTAND * W[:, None]).any():
                        ok = False
            if ok:
                for lj, (neu2, _q, _s, weite2) in geplant.items():
                    if lj == li:
                        continue
                    (a0, a1), (b0, b1) = bbox[li], bbox[lj]
                    if (a1 < b0).any() or (b1 < a0).any():
                        continue
                    k2 = list(neu2)
                    P2 = np.array([neu2[x] for x in k2], float)
                    W2 = np.array([weite2[x] for x in k2], float)
                    d = np.hypot(P[:, None, 0] - P2[None, :, 0],
                                 P[:, None, 1] - P2[None, :, 1])
                    if (d < RING_NACHBAR * (W[:, None] + W2[None, :])).any():
                        ok = False
                        break
            if ok:
                gut[li] = (neu, qs, schl)
            else:
                fertig.add(li)
        for li, (neu, qs, schl) in gut.items():
            nr = {}
            for key, q in neu.items():
                nr[key] = len(xy)
                xy.append(q)
            for q in qs:
                quads.append([nr[x] if isinstance(x, tuple) else x for x in q])
            aktuell[li] = [nr[x] for x in schl]
    return xy, aktuell, quads


def teile_strecke(a, b, h) -> List[float]:
    """Parameter (0..1) fuer die Punkte einer Strecke a-b nach dem
    Groessenfeld h (Enden 0 und 1): Schritte so lang wie das Feld an ihrem
    Anfang, dann gleichmaessig gestreckt, so dass der letzte genau endet."""
    L = math.hypot(b[0] - a[0], b[1] - a[1])
    if L <= 0.0:
        return [0.0, 1.0]
    pos = [0.0]
    s = 0.0
    for _i in range(100000):
        p = (a[0] + (b[0] - a[0]) * s / L, a[1] + (b[1] - a[1]) * s / L)
        schritt = max(1e-9 * L, h(p[0], p[1]))
        if s + schritt >= L:
            # Rest kleiner als ein halber Schritt: letzten Punkt weglassen
            if L - s < 0.5 * schritt and len(pos) > 1:
                pos.pop()
            break
        s += schritt
        pos.append(s)
    pos.append(L if len(pos) == 1 else max(pos[-1], s) + (L - s))
    f = 1.0 / pos[-1]
    return [x * f for x in pos]


#: Auswahl je Flaeche (`vernetze`): Kosten = Polygone + DREIECK_GEWICHT x
#: Dreiecke + SPLITTER_GEWICHT x Polygone mit einer Ecke unter SPLITTER_GRAD.
DREIECK_GEWICHT = 4.0
SPLITTER_GEWICHT = 4.0
SPLITTER_GRAD = 12.0

#: Einstellung im Kit (qk_mesh_planes, `--planes`): Name -> (Ebenen an,
#: Gewicht der Dreiecke und Splitter). Rueckmeldung, 11.10.2026: "Koennte man
#: sowas als Optionen anbieten?"
STUFEN = {"off": (False, 4.0), "light": (True, 2.0),
          "balanced": (True, 4.0), "quads": (True, 12.0),
          # ab 1.48.0 f: geordnet wie von Hand (step2.ebene_raster), wo es
          # nicht geht wie balanced
          "ordered": (True, 4.0)}
STUFE = "balanced"


def stufe_setzen(name) -> str:
    """Stufe fuer Ebenen im Modus Quads setzen (siehe STUFEN); unbekannte
    Namen gelten als "balanced". Rueckgabe: der gesetzte Name."""
    global EBENEN, DREIECK_GEWICHT, SPLITTER_GEWICHT, STUFE
    name = str(name or "balanced").lower()
    if name not in STUFEN:
        name = "balanced"
    an, gewicht = STUFEN[name]
    EBENEN = an
    DREIECK_GEWICHT = SPLITTER_GEWICHT = gewicht
    STUFE = name
    return name


def kosten(alle, polys) -> float:
    """Kosten eines Netzes fuer die Auswahl (siehe DREIECK_GEWICHT)."""
    grenze = math.cos(math.radians(SPLITTER_GRAD))
    splitter = 0
    for l in polys:
        n = len(l)
        for i in range(n):
            a, b, c = alle[l[i - 1]], alle[l[i]], alle[l[(i + 1) % n]]
            e1 = (a[0] - b[0], a[1] - b[1])
            e2 = (c[0] - b[0], c[1] - b[1])
            ll = math.hypot(*e1) * math.hypot(*e2)
            if ll > 0.0 and (e1[0] * e2[0] + e1[1] * e2[1]) / ll > grenze:
                splitter += 1
                break
    return (len(polys) + DREIECK_GEWICHT * sum(1 for l in polys if len(l) == 3)
            + SPLITTER_GEWICHT * splitter)


def _drin_np(X, Y, punkte, loops):
    """Gerade/ungerade-Test fuer viele Punkte (numpy)."""
    import numpy as np
    drin = np.zeros(X.shape, bool)
    for l in loops:
        A = np.array([punkte[n] for n in l], float)
        B = np.roll(A, -1, axis=0)
        for (ax, ay), (bx, by) in zip(A, B):
            if ay == by:
                continue
            quer = (ay > Y) != (by > Y)
            xs = ax + (Y - ay) * (bx - ax) / (by - ay)
            drin ^= quer & (xs > X)
    return drin


def schaetze_innen(punkte, loops, laengen=None, gradient=GRADIENT,
                   max_groesse=None, n=48) -> float:
    """Geschaetzte Zahl der Polygone mit inneren Punkten: Flaeche durch h^2,
    auf einem Gitter ueber das Gebiet summiert."""
    import numpy as np
    if laengen is None:
        laengen = [0.0] * len(punkte)
        zahl = [0] * len(punkte)
        for l in loops:
            for k in range(len(l)):
                a, b = l[k], l[(k + 1) % len(l)]
                d = math.hypot(punkte[a][0] - punkte[b][0],
                               punkte[a][1] - punkte[b][1])
                for x in (a, b):
                    laengen[x] += d
                    zahl[x] += 1
        laengen = [laengen[i] / max(1, zahl[i]) for i in range(len(punkte))]
    xs = [p[0] for p in punkte]
    ys = [p[1] for p in punkte]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    ausdehnung = max(x1 - x0, y1 - y0)
    if max_groesse is None:
        max_groesse = MAX_GROESSE * ausdehnung
    gx = x0 + (np.arange(n) + 0.5) * (x1 - x0) / n
    gy = y0 + (np.arange(n) + 0.5) * (y1 - y0) / n
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    drin = _drin_np(X, Y, punkte, loops)
    if not drin.any():
        return 0.0
    P = np.asarray(punkte, float)
    L = np.asarray(laengen, float)
    Q = np.stack([X[drin], Y[drin]], axis=1)
    H = np.full(len(Q), np.inf)
    for lo in range(0, len(P), 512):
        p, l_ = P[lo:lo + 512], L[lo:lo + 512]
        d = np.hypot(Q[:, None, 0] - p[None, :, 0], Q[:, None, 1] - p[None, :, 1])
        H = np.minimum(H, (l_[None, :] + gradient * d).min(axis=1))
    H = np.minimum(H, max_groesse)
    zelle = (x1 - x0) * (y1 - y0) / (n * n)
    return float(np.sum(zelle / np.maximum(H, 1e-12) ** 2))


def fluss_kosten(alle, polys, n_rand) -> float:
    """Ab 1.66: Polygone + FLUSS_DREIECK x Dreiecke + FLUSS_POL x Summe der
    Abweichungen von vier Kanten (innere Punkte; Randpunkte nur nach oben,
    Faecher) -- Mass fuer den Edge Flow (Band gegen freies Netz)."""
    nb: Dict[int, set] = {}
    for l in polys:
        for i in range(len(l)):
            a, b = l[i], l[(i + 1) % len(l)]
            nb.setdefault(a, set()).add(b)
            nb.setdefault(b, set()).add(a)
    # innen: jede Kante mehr oder weniger als vier; am Rand Faecher (mehr als
    # vier Kanten an einem Randpunkt)
    pole = sum(abs(len(s) - 4) for v, s in nb.items() if v >= n_rand)
    pole += sum(len(s) - 4 for v, s in nb.items() if v < n_rand and len(s) > 4)
    return (len(polys) + FLUSS_DREIECK * sum(1 for l in polys if len(l) == 3)
            + FLUSS_POL * pole)


#: Gewichte in `fluss_kosten`.
FLUSS_DREIECK = 2.0
FLUSS_POL = 3.0
#: Band, wenn seine Kosten hoechstens BAND_VORZUG x die des freien Netzes.
BAND_VORZUG = 1.0


def _dreiecke(alle, polys, n_rand):
    """Dreiecke zu Polygonen (Quads an der kuerzeren Diagonale); alle
    Punkte muessen benutzt sein, die ersten `n_rand` sind der Rand. Rueckgabe
    (Punkte, Dreiecke); EbeneError, wenn eines umklappt."""
    benutzt = {n for l in polys for n in l}
    if len(benutzt) != len(alle) or any(n not in benutzt for n in range(n_rand)):
        raise EbeneError("Punkte ohne Polygon")
    tris = []
    for l in polys:
        if len(l) == 3:
            tris.append(tuple(l))
        else:
            a, b, c, d = (alle[n] for n in l)
            if math.hypot(a[0] - c[0], a[1] - c[1]) <= \
                    math.hypot(b[0] - d[0], b[1] - d[1]):
                tris += [(l[0], l[1], l[2]), (l[0], l[2], l[3])]
            else:
                tris += [(l[1], l[2], l[3]), (l[1], l[3], l[0])]
    for t in tris:
        if _orient(alle[t[0]], alle[t[1]], alle[t[2]]) <= 0.0:
            raise EbeneError("Dreieck umgeklappt")
    return list(alle), tris


def vernetze(punkte, loops, laengen=None, gradient=GRADIENT,
             max_groesse=None, glaetten=GLAETTEN, lagen=RING_LAGEN,
             variante=None, scheibe=True, weich=None, band=True):
    """Netz einer ebenen Flaeche in zwei Varianten, die guenstigere gilt
    (`kosten`): "rand" -- nur die Randpunkte, Delaunay, gepaart (zwischen
    nahen Bohrungen entstehen so lange Leitern aus Quads); "innen" -- mit
    Lagen um die Loecher und inneren Punkten nach dem Groessenfeld.
    GEMESSEN (Lochscheibe, Lochscheibe mit 89 Bohrungen, 10.10.2026, Modus
    Quads): heute (BRepMesh, zusammengelegt) 2 792 Quads und 384 Dreiecke,
    mit inneren Punkten 13 135 und 458; an einer Platte mit drei Bohrungen
    dagegen 45 Quads und 86 Dreiecke (Faecher) gegen 407 und 2.
    `variante` erzwingt eine. Rueckgabe wie `_vernetze`, dazu die Variante.
    `scheibe` (ab 1.49): runde Umrisse ohne Loch zuerst als Gitter
    (step2.scheibe, Variante "scheibe")."""
    a = b = None
    # Ab 1.66: schmale Flaechen als Band (step2.band): Leiter von Seite zu
    # Seite statt Delaunay
    if band and BAND and loops and variante in (None, "innen", "innen_oder_rand"):
        from . import band as _bd
        try:
            xy_b, polys_b, _kz = _bd.vernetze(punkte, loops)
            alle_b, tris_b = _dreiecke(xy_b, polys_b, len(punkte))
            try:
                frei = vernetze(punkte, loops, laengen, gradient, max_groesse, glaetten,
                                lagen, variante, scheibe, weich, band=False)
            except EbeneError:
                frei = None
            # das Netz mit weniger unregelmaessigen Punkten (Pole, Dreiecke)
            kb_ = fluss_kosten(alle_b, polys_b, len(punkte))
            kf_ = fluss_kosten(frei[0], frei[2], len(punkte)) if frei is not None else None
            if frei is None or kb_ <= BAND_VORZUG * kf_:
                return alle_b, tris_b, polys_b, "band"
            return frei
        except (_bd.BandError, EbeneError):
            pass
    # Ab 1.49: runde Scheibe ohne Loch (auch mit Zaehnen, Raendel) als
    # Gitter wie von Hand (step2.scheibe) -- wenn sie nicht viel dichter
    # wird als das freie Netz (scheibe.MEHR); sonst wie bisher.
    if scheibe and len(loops) in (1, 2) and variante in (None, "innen", "innen_oder_rand"):
        from . import scheibe as _sch
        if _sch.SCHEIBE:
            try:
                if len(loops) == 1:
                    xy_s, quads_s = _sch.vernetze(punkte, loops[0], h_max=max_groesse,
                                                  gradient=gradient)
                else:
                    # Raendel mit Nabe: Zahnkranz aussen, rundes Loch
                    xy_s, quads_s = _sch.vernetze_ring(punkte, loops, h_max=max_groesse,
                                                       gradient=gradient)
                alle_s, tris_s = _dreiecke(xy_s, quads_s, len(punkte))
            except (_sch.ScheibeError, EbeneError):
                alle_s = None
            if alle_s is not None:
                # Vergleich mit dem freien Netz wie bis 1.51 (ohne `weich`):
                # die Scheibe soll nicht nur deshalb wegfallen, weil das
                # freie Netz ab 1.52 an harten Kanten groeber wird.
                try:
                    frei = vernetze(punkte, loops, laengen, gradient, max_groesse,
                                    glaetten, lagen, variante, scheibe=False, band=False)
                except EbeneError:
                    frei = None
                if frei is None or len(quads_s) <= _sch.MEHR * len(frei[2]):
                    return alle_s, tris_s, quads_s, "scheibe"
                if weich is not None:
                    try:
                        return vernetze(punkte, loops, laengen, gradient, max_groesse,
                                        glaetten, lagen, variante, scheibe=False,
                                        weich=weich, band=False)
                    except EbeneError:
                        pass
                return frei
    if variante is None and RAND_LAGE:
        variante = "innen_oder_rand"
    if variante == "innen_oder_rand":
        try:
            return _vernetze(punkte, loops, laengen, gradient, max_groesse,
                             glaetten, lagen, innen=True, weich=weich) + ("innen",)
        except EbeneError:
            variante = "rand"
    if variante in (None, "rand"):
        try:
            a = _vernetze(punkte, loops, laengen, gradient, max_groesse, 0, 0,
                          innen=False)
        except EbeneError:
            if variante == "rand":
                raise
    if variante == "rand" or (variante is None and a is not None and
                              not any(len(l) == 3 for l in a[2])):
        return a + ("rand",)
    if variante is None and a is not None and \
            schaetze_innen(punkte, loops, laengen, gradient, max_groesse) \
            >= kosten(a[0], a[2]):
        return a + ("rand",)
    try:
        b = _vernetze(punkte, loops, laengen, gradient, max_groesse, glaetten,
                      lagen, innen=True, weich=weich)
    except EbeneError:
        if a is None or variante == "innen":
            raise
        return a + ("rand",)
    if variante == "innen" or a is None:
        return b + ("innen",)
    return (a + ("rand",)) if kosten(a[0], a[2]) <= kosten(b[0], b[2]) \
        else (b + ("innen",))


def _vernetze(punkte, loops, laengen=None, gradient=GRADIENT,
              max_groesse=None, glaetten=GLAETTEN, lagen=RING_LAGEN,
              innen=True, weich=None):
    """Netz einer ebenen Flaeche.

    `punkte`: Randpunkte (x, y), Nummern wie in `loops`; `loops`: Umriss
    gegen, Loecher im Uhrzeigersinn. `laengen`: Groesse je Randpunkt (sonst
    die mittlere Laenge seiner Abschnitte). Rueckgabe: (alle Punkte (Rand
    zuerst, dann neue), Dreiecke, Polygone mit 3 oder 4 Ecken) -- die
    Dreiecke sind die Zerlegung der Polygone (Quads an der kuerzeren
    Diagonale). `weich` (ab 1.52, SubD): je Randpunkt, ob er an einer
    weichen Kante liegt -- dann Groessenfeld mit zwei Steigungen
    (`groessenfeld_weich`, GRADIENT_HART) und robuster Randgroesse an harten
    Kanten (`laengen_robust`); None wie bis 1.51."""
    rand = sorted({n for l in loops for n in l})
    if rand != list(range(len(punkte))):
        raise EbeneError("Randpunkte nicht fortlaufend")
    if laengen is None:
        laengen = [0.0] * len(punkte)
        zahl = [0] * len(punkte)
        for l in loops:
            for k in range(len(l)):
                a, b = l[k], l[(k + 1) % len(l)]
                d = math.hypot(punkte[a][0] - punkte[b][0],
                               punkte[a][1] - punkte[b][1])
                for x in (a, b):
                    laengen[x] += d
                    zahl[x] += 1
        laengen = [laengen[i] / max(1, zahl[i]) for i in range(len(punkte))]
    laengen_alt = list(laengen)
    if weich is not None and GRADIENT_HART is not None:
        weich = [bool(x) for x in weich]
        laengen = laengen_robust(punkte, loops, laengen, weich)
    else:
        weich = None
    xs = [p[0] for p in punkte]
    ys = [p[1] for p in punkte]
    ausdehnung = max(max(xs) - min(xs), max(ys) - min(ys))
    if max_groesse is None:
        max_groesse = MAX_GROESSE * ausdehnung
    # Ringlagen um die Loecher, dann das Restgebiet
    pr, loops_r, ring_quads = ringlagen(punkte, loops, lagen, max_groesse,
                                        aussen=RAND_LAGE and innen) \
        if (lagen or (RAND_LAGE and innen)) else \
        (list(punkte), [list(l) for l in loops], [])
    fest_knoten = set(range(len(pr)))
    laengen_r = list(laengen) + [0.0] * (len(pr) - len(punkte))
    for l in loops_r:
        for k in range(len(l)):
            if l[k] >= len(punkte):
                a, b, c = pr[l[k - 1]], pr[l[k]], pr[l[(k + 1) % len(l)]]
                laengen_r[l[k]] = 0.5 * (math.hypot(b[0] - a[0], b[1] - a[1])
                                         + math.hypot(c[0] - b[0], c[1] - b[1]))
    # Feld: von allen Randpunkten des Restgebiets (nur mit inneren Punkten)
    rest_knoten = sorted({n for l in loops_r for n in l})
    if innen and weich is not None:
        weich_r = _weich_naechster(pr, punkte, weich)
        alt_r = laengen_alt + laengen_r[len(punkte):]
        h = groessenfeld_weich([pr[n] for n in rest_knoten],
                               [laengen_r[n] for n in rest_knoten],
                               [weich_r[n] for n in rest_knoten], gradient,
                               GRADIENT_HART, max_groesse,
                               laengen_alt=[alt_r[n] for n in rest_knoten])
    else:
        h = groessenfeld([pr[n] for n in rest_knoten],
                         [laengen_r[n] for n in rest_knoten], gradient,
                         max_groesse) if innen else None
    # Restgebiet mit eigener Nummerierung triangulieren
    lokal = {n: i for i, n in enumerate(rest_knoten)}
    netz = _cdt([pr[n] for n in rest_knoten],
                [[lokal[n] for n in l] for l in loops_r])
    if innen:
        _verfeinern(netz, h)
    xy_l = netz.xy
    polys_l = _paaren(netz)
    s0 = len(rest_knoten)
    benutzt_l = sorted({n for l in polys_l for n in l})
    if any(s0 <= n < s0 + 3 for n in benutzt_l):
        raise EbeneError("Superdreieck im Netz")
    zurueck = {i: n for n, i in lokal.items()}
    xy = list(pr)
    for n in benutzt_l:
        if n >= s0 + 3:
            zurueck[n] = len(xy)
            xy.append(xy_l[n])
    polys = [[zurueck[n] for n in l] for l in polys_l] + ring_quads
    if glaetten:
        _glaetten(polys, xy, fest_knoten, glaetten)
    if any(len(l) == 3 for l in polys):
        # Nach dem Glaetten noch einmal paaren, jetzt ueber die ganze Flaeche
        # und mit kleinerem Mindestwinkel (das Glaetten richtet die neuen
        # Quads danach aus). GEMESSEN (as1-oc-214.stp, Platte mit Bohrung,
        # 10.10.2026): vor dem Glaetten blieben 10 Dreiecke, danach mit 8
        # Grad 6, mit 3 Grad 2.
        from . import clip as _clip
        alt_w = _clip.PAAR_WINKEL
        _clip.PAAR_WINKEL = PAAR_WINKEL_NACH
        try:
            polys, _n = _clip.dreiecke_paaren(
                polys, {i: p for i, p in enumerate(xy)}, tiefe=PAAR_TIEFE_NACH)
        finally:
            _clip.PAAR_WINKEL = alt_w
        if glaetten:
            _glaetten(polys, xy, fest_knoten, glaetten)
    # Ab 1.48.3: Pole abbauen (step2.aufraeumen) -- Kanten drehen,
    # Diagonalen zusammenziehen, Doublets entfernen
    from . import aufraeumen as _auf
    if _auf.AUFRAEUMEN and AUFRAEUMEN:
        ring_ids = set(range(len(punkte), len(pr)))
        rand_ids = set(range(len(punkte)))
        feste = [i for i, l in enumerate(polys)
                 if any(n in ring_ids for n in l)
                 and all(n in ring_ids or n in rand_ids for n in l)]
        polys, _z = _auf.aufraeumen(
            polys, xy, rand_ids, _auf.ideale_wertigkeit(loops, punkte),
            geschuetzt=ring_ids, feste_polys=feste)
        if glaetten:
            _glaetten(polys, xy, fest_knoten, glaetten)
    # fortlaufend nummerieren: Rand zuerst
    s0 = len(punkte)
    benutzt = sorted({n for l in polys for n in l})
    neu_nr = {}
    for n in range(s0):
        neu_nr[n] = n
    for n in benutzt:
        if n >= s0:
            neu_nr[n] = len(neu_nr)
    alle = [None] * len(neu_nr)
    for alt, nr in neu_nr.items():
        alle[nr] = xy[alt]
    polys = [[neu_nr[n] for n in l] for l in polys]
    tris = []
    for l in polys:
        if len(l) == 3:
            tris.append(tuple(l))
        else:
            a, b, c, d = (alle[n] for n in l)
            if math.hypot(a[0] - c[0], a[1] - c[1]) <= \
                    math.hypot(b[0] - d[0], b[1] - d[1]):
                tris += [(l[0], l[1], l[2]), (l[0], l[2], l[3])]
            else:
                tris += [(l[1], l[2], l[3]), (l[1], l[3], l[0])]
    for t in tris:
        if _orient(alle[t[0]], alle[t[1]], alle[t[2]]) <= 0.0:
            raise EbeneError("Dreieck umgeklappt")
    return alle, tris, polys


# --------------------------------------------------------------- mit Kernel
#: Ebenen im Modus Quads selbst vernetzen (step2.grid, nur mit mode
#: "quads"). Zum Vergleich abschaltbar.
EBENEN = True


def _xyz(p):
    return (p.X(), p.Y(), p.Z())


def _rand(face, env, why, abb=None):
    """Randschleifen einer Flaeche (Vorkommen mit pcurve, Datensatz,
    Richtung) oder None. `abb` (step2.abwicklung): pcurves in der
    Abwicklung."""
    from .occ import cls, static

    def nein(grund):
        if why is not None:
            why.append(grund)
        return None
    WireExplorer = cls("BRepTools", "BRepTools_WireExplorer")
    as_wire = static("TopoDS", "TopoDS", "Wire")
    FORWARD, REVERSED = env["FORWARD"], env["REVERSED"]
    loops = []
    wx = env["TopExp_Explorer"](face, env["WIRE"])
    while wx.More():
        wire = as_wire(wx.Current())
        wx.Next()
        occs = []
        we = WireExplorer(wire, face)
        while we.More():
            edge = we.Current()
            we.Next()
            if edge.Orientation() not in (FORWARD, REVERSED):
                return nein("innere Kante")
            if env["degenerated"](edge):
                return nein("Pol")
            c2 = env["BRepAdaptor_Curve2d"](edge, face)
            o = {"edge": edge, "c2": c2, "rec": env["record"](edge),
                 "rev": edge.Orientation() == REVERSED,
                 "a2": c2.FirstParameter(), "b2": c2.LastParameter()}
            if abb is not None:
                from . import abwicklung as _abw
                o["c2_uv"] = c2
                o["c2"] = _abw.Kurve2d(c2, abb)
            occs.append(o)
        if not occs:
            return nein("leerer Rand")
        loops.append(occs)
    if not loops:
        return nein("kein Rand")
    alle = [o for l in loops for o in l]
    for o in alle:
        if sum(1 for p in alle if p["edge"].IsSame(o["edge"])) > 1:
            return nein("Kante doppelt")
    return loops


def _schmal(face, loops, deflection):
    """(schmal?, Flaeche): mittlere Breite 2 x Flaeche / Umfang hoechstens
    2 x Deflection."""
    from .occ import cls, static
    GProp = cls("GProp", "GProp_GProps")
    g = GProp()
    static("BRepGProp", "BRepGProp", "SurfaceProperties")(face, g)
    umfang = 0.0
    for occs in loops:
        for o in occs:
            g2 = GProp()
            static("BRepGProp", "BRepGProp", "LinearProperties")(o["edge"], g2)
            umfang += abs(g2.Mass())
    schmal = umfang <= 0.0 or 2.0 * abs(g.Mass()) / umfang <= 2.0 * float(deflection)
    return schmal, abs(g.Mass())


def candidate(face, env, deflection, why=None) -> Optional[dict]:
    """Ebene mit beliebigem Rand (auch Loechern), ohne innere Kante, Naht
    oder Pol. Schmale Streifen (mittlere Breite hoechstens 2 x Deflection)
    bleiben bei step2.streifen. None, wenn sie nicht passt."""
    from .occ import const

    def nein(grund):
        if why is not None:
            why.append(grund)
        return None
    ad = env["BRepAdaptor_Surface"](face, True)
    if ad.GetType() != const("GeomAbs", "GeomAbs_Plane", "GeomAbs_SurfaceType"):
        return nein("Art")
    loops = _rand(face, env, why)
    if loops is None:
        return None
    schmal, fl = _schmal(face, loops, deflection)
    if schmal:
        return nein("schmal")
    # Ab 1.52: weiche oder harte Kante je Vorkommen (step2.grid `weich`,
    # nur im SubD-Modus bekannt)
    wf = env.get("weich")
    if wf is not None:
        for occs in loops:
            for o in occs:
                try:
                    o["weich"] = wf(o["edge"])
                except Exception:
                    o["weich"] = None
    pl = ad.Plane().Position()
    o_, x_, y_ = pl.Location(), pl.XDirection(), pl.YDirection()
    return {"face": face, "surface": ad, "loops": loops,
            "rahmen": (_xyz(o_), _xyz(x_), _xyz(y_)), "flaeche": fl}


#: Ab 1.50: gewoelbte Flaechen ueber ihre Abwicklung (step2.abwicklung) wie
#: Ebenen vernetzen -- Reihen parallel zu Rand und Loechern.
GEWOELBT = True


def candidate_gewoelbt(face, env, deflection, why=None, angle=None) -> Optional[dict]:
    """Gewoelbte Flaeche als Ebene in ihrer Abwicklung: pcurves und Flaeche
    umhuellt (`step2.abwicklung.Kurve2d`, `Flaeche`), sonst wie `candidate`.
    Dazu k["abb"] (Abbildung) und k["h_max"] (Groesse nach der Kruemmung:
    Sehnenfehler hoechstens `deflection`, Drehung je Abschnitt hoechstens
    `angle`). None, wenn sie nicht passt."""
    from . import abwicklung as _abw

    def nein(grund):
        if why is not None:
            why.append(grund)
        return None
    if not GEWOELBT:
        return nein("aus")
    from .occ import const
    ad = env["BRepAdaptor_Surface"](face, True)
    if ad.GetType() == const("GeomAbs", "GeomAbs_Plane", "GeomAbs_SurfaceType"):
        return nein("eben")
    # erst der Rand (billig), dann die Abwicklung
    if _rand(face, env, why) is None:
        return None
    try:
        lo_u, hi_u = ad.FirstUParameter(), ad.LastUParameter()
        lo_v, hi_v = ad.FirstVParameter(), ad.LastVParameter()
        pts = [ad.Value(lo_u + (hi_u - lo_u) * i / 4.0, lo_v + (hi_v - lo_v) * j / 4.0)
               for i in range(5) for j in range(5)]
        ausdehnung = max(max(p.X() for p in pts) - min(p.X() for p in pts),
                         max(p.Y() for p in pts) - min(p.Y() for p in pts),
                         max(p.Z() for p in pts) - min(p.Z() for p in pts))
        abb = _abw.abbildung(face, ad, max(ausdehnung, 1e-6))
    except _abw.AbwicklungError as exc:
        return nein("Abwicklung: %s" % exc)
    except Exception as exc:
        return nein("Abwicklung: %s" % str(exc)[:40])
    loops = _rand(face, env, why, abb)
    if loops is None:
        return None
    schmal, fl = _schmal(face, loops, deflection)
    if schmal:
        return nein("schmal")
    try:
        aus = ausrichtung(face, ad, loops)
    except Exception:
        aus = None
    return {"face": face, "surface": _abw.Flaeche(ad, abb), "loops": loops,
            "rahmen": None, "flaeche": fl, "abb": abb, "gewoelbt": abb.art,
            "h_max": abb.h_max(deflection, angle), "ausrichtung": aus}


#: Ab 1.50: Winkel (Grad), bis zu dem ein Randstueck als "laengs der
#: UV-Linien" gilt (`ausrichtung`).
AUSRICHTUNG_GRAD = 20.0


def ausrichtung(face, ad, loops, n=8):
    """Anteil (nach Laenge im Raum) der Raender, die laengs einer UV-Linie
    der Flaeche laufen (Tangente hoechstens AUSRICHTUNG_GRAD neben S_u oder
    S_v): (Anteil aussen, Anteil Loecher, Laenge aussen, Laenge Loecher).
    Laeuft der Umriss laengs der UV-Linien, folgt das beschnittene Raster
    (step2.clip) schon den Kanten; sonst schneidet der Rand seine Reihen
    schraeg."""
    from .occ import cls
    gp_Pnt = cls("gp", "gp_Pnt")
    gp_Vec = cls("gp", "gp_Vec")
    grenze = math.cos(math.radians(AUSRICHTUNG_GRAD))
    erg = []
    for occs in loops:
        L = Lg = 0.0
        for o in occs:
            c2 = o.get("c2_uv", o["c2"])
            a, b = o["a2"], o["b2"]
            for i in range(n):
                t = a + (b - a) * (i + 0.5) / n
                dt = (b - a) / n
                q0, q1 = c2.Value(t - 0.25 * dt), c2.Value(t + 0.25 * dt)
                du, dv = q1.X() - q0.X(), q1.Y() - q0.Y()
                q = c2.Value(t)
                P = gp_Pnt()
                Su, Sv = gp_Vec(), gp_Vec()
                ad.D1(q.X(), q.Y(), P, Su, Sv)
                tx = Su.X() * du + Sv.X() * dv
                ty = Su.Y() * du + Sv.Y() * dv
                tz = Su.Z() * du + Sv.Z() * dv
                lt = math.sqrt(tx * tx + ty * ty + tz * tz)
                if lt <= 0.0:
                    continue
                seg = 2.0 * lt
                L += seg
                for S in (Su, Sv):
                    ls = S.Magnitude()
                    if ls > 0 and abs(tx * S.X() + ty * S.Y() + tz * S.Z()) / (lt * ls) >= grenze:
                        Lg += seg
                        break
        erg.append((L, Lg))
    if not erg:
        return (0.0, 0.0, 0.0, 0.0)
    aussen = max(range(len(erg)), key=lambda i: erg[i][0])
    La, Lga = erg[aussen]
    Ll = sum(x[0] for i, x in enumerate(erg) if i != aussen)
    Lgl = sum(x[1] for i, x in enumerate(erg) if i != aussen)
    return (Lga / La if La > 0 else 0.0, Lgl / Ll if Ll > 0 else 0.0, La, Ll)


def _in_ebene(k, p):
    """Raumpunkt (x, y, z) -> (u, v) der Ebene."""
    o, x, y = k["rahmen"]
    d = (p[0] - o[0], p[1] - o[1], p[2] - o[2])
    return (d[0] * x[0] + d[1] * x[1] + d[2] * x[2],
            d[0] * y[0] + d[1] * y[1] + d[2] * y[2])


def _punkt(k, o, t, p3=None):
    """Punkt der Kante (Vorkommen `o`, Parameter `t`) in der Ebene von `k`:
    gewoelbt ueber die pcurve in der Abwicklung, eben wie bisher aus dem
    Raumpunkt."""
    if k.get("abb") is not None:
        q = o["c2"].Value(t)
        return (q.X(), q.Y())
    if p3 is None:
        p3 = _xyz(o["rec"]["curve"].Value(t))
    return _in_ebene(k, p3)


def _vorkommen(k, rec):
    """Vorkommen eines Kantendatensatzes im Rand von `k` (erstes)."""
    for occs in k["loops"]:
        for o in occs:
            if o["rec"] is rec:
                return o
    return None


def _feld(k, ist_fest, deflection):
    """Groessenfeld einer Ebene aus den Punkten ihrer festen Kanten; die
    Enden freier Kanten mit der Laenge der Kante (hoechstens das Maximum).
    Gewoelbt (ab 1.50): in der Abwicklung, hoechstens k["h_max"]."""
    pts, lang, wl = [], [], []
    us, vs = [], []
    for occs in k["loops"]:
        for o in occs:
            rec = o["rec"]
            c = rec["curve"]
            w_ = _weich_o(o)
            if ist_fest(rec):
                q = [_punkt(k, o, t, None if k.get("abb") is not None else _xyz(c.Value(t)))
                     for t in rec["params"]]
                for i, p in enumerate(q):
                    nb = [q[j] for j in (i - 1, i + 1) if 0 <= j < len(q)]
                    pts.append(p)
                    lang.append(sum(math.hypot(p[0] - r[0], p[1] - r[1])
                                    for r in nb) / max(1, len(nb)))
                    wl.append(w_)
            else:
                a = _punkt(k, o, rec["a"])
                b = _punkt(k, o, rec["b"])
                L = math.hypot(a[0] - b[0], a[1] - b[1])
                pts += [a, b]
                lang += [L, L]
                wl += [w_, w_]
            q = [_punkt(k, o, rec["a"] + (rec["b"] - rec["a"]) * i / 8.0) for i in range(9)]
            us += [p[0] for p in q]
            vs += [p[1] for p in q]
    ausdehnung = max(max(us) - min(us), max(vs) - min(vs))
    k["max_groesse"] = min(MAX_GROESSE * ausdehnung, k.get("h_max") or float("inf"))
    if BAND and BAND_GRADIENT is not None and _band(k):
        # Ab 1.66: im Band quer kaum wachsen -- freie Kanten (Ebene an
        # Ebene) bekommen so die Teilung der festen Gegenseite, die Leiter
        # kommt mit wenigen Dreiecken aus
        return groessenfeld(pts, lang, BAND_GRADIENT, k["max_groesse"])
    if _zwei(k):
        return groessenfeld_weich(pts, lang, wl, _gradient(), GRADIENT_HART,
                                  k["max_groesse"])
    return groessenfeld(pts, lang, _gradient(), k["max_groesse"])


#: Ab 1.66: Steigung des Groessenfelds in Baendern (step2.band). None: wie
#: andere Ebenen.
BAND_GRADIENT = None


def _band(k) -> bool:
    from . import ebene_raster as _er
    return _er._ist_band(k)


def _weich_o(o) -> bool:
    """Ab 1.52: Vorkommen an einer weichen Kante? Unbekannt (None) zaehlt
    als weich -- dort bleibt es wie bis 1.51."""
    return o.get("weich") is not False


def _zwei(k) -> bool:
    """Ab 1.52: Groessenfeld mit zwei Steigungen (GRADIENT_HART)? Nur im
    SubD-Modus (RAND_LAGE), nur fuer echte Ebenen (nicht gewoelbt) und nur,
    wenn die Kanten bekannt sind (step2.grid `weich`)."""
    return bool(RAND_LAGE and GRADIENT_HART is not None and k.get("abb") is None
                and any("weich" in o for occs in k["loops"] for o in occs))


def prepare(ebenen, fest_ids, deflection, angle) -> None:
    """Teilung der Kanten, die noch keine haben (vor allem Ebene an Ebene):
    Geraden nach dem Groessenfeld beider Ebenen (`teile_strecke`), andere
    Kurven auf die Toleranz (wie step2.clip.params). Dann die Zahl der
    Randknoten je Ebene gerade machen, wo es geht (`_paritaet`).
    Ebenen, bei denen etwas nicht passt, bekommen `bad`."""
    from . import trim as T

    def ist_fest(rec):
        return rec.get("params") and (id(rec) in fest_ids or rec.get("clip")
                                      or rec.get("ebene_fest"))
    felder = {}
    for k in ebenen:
        if k.get("bad"):
            continue
        try:
            felder[id(k)] = _feld(k, ist_fest, deflection)
        except Exception as exc:
            k["bad"] = "Feld: %s" % exc
    frei: Dict[int, list] = {}
    for k in ebenen:
        if k.get("bad"):
            continue
        for occs in k["loops"]:
            for o in occs:
                if not ist_fest(o["rec"]):
                    frei.setdefault(id(o["rec"]), [o["rec"]]).append(k)
    for eintrag in frei.values():
        rec, ks = eintrag[0], eintrag[1:]
        try:
            a, b = rec["a"], rec["b"]
            c = rec["curve"]
            if rec.get("kind") == "line":
                pa, pb = _xyz(c.Value(a)), _xyz(c.Value(b))
                L = math.sqrt(sum((pa[i] - pb[i]) ** 2 for i in range(3)))

                def h(x, y, pa=pa, pb=pb, L=L, rec=rec, a=a, b=b):
                    # x, y: Lage auf der Strecke (x in mm ab pa)
                    t = x / L if L > 0 else 0.0
                    p = tuple(pa[i] + (pb[i] - pa[i]) * t for i in range(3))
                    w = []
                    for kk in ks:
                        if kk.get("abb") is not None:
                            o = _vorkommen(kk, rec)
                            w.append(felder[id(kk)](*_punkt(kk, o, a + (b - a) * t)))
                        else:
                            w.append(felder[id(kk)](*_in_ebene(kk, p)))
                    return min(w)
                ts = teile_strecke((0.0, 0.0), (L, 0.0), h)
                rec["params"] = [a + (b - a) * t for t in ts]
            elif any(kk.get("abb") is not None for kk in ks):
                rec["params"] = T._refine(rec, _teile_kurve(rec, ks, felder),
                                          T.TRIM_DEFLECTION * deflection,
                                          T.TRIM_ANGLE * angle)
            else:
                rec["params"] = T._refine(rec, [a, b], T.TRIM_DEFLECTION * deflection,
                                          T.TRIM_ANGLE * angle)
            rec["ebene_fest"] = True
        except Exception as exc:
            for kk in ks:
                kk["bad"] = "Teilung: %s" % exc
    _paritaet([k for k in ebenen if not k.get("bad")], ist_fest, frei)


def _teile_kurve(rec, ks, felder, n=64) -> List[float]:
    """Ab 1.50: Teilung einer freien Kurve (keine Gerade) an gewoelbten
    Ebenen nach dem Groessenfeld der Ebenen (ueber die Bogenlaenge), nicht
    nur nach Pfeil und Winkel -- sonst bekaeme eine fast gerade lange Kante
    zwei Punkte, und innen reichte die Groesse nach der Kruemmung."""
    a, b = rec["a"], rec["b"]
    c = rec["curve"]
    ts = [a + (b - a) * i / float(n) for i in range(n + 1)]
    ps = [_xyz(c.Value(t)) for t in ts]
    s = [0.0]
    for i in range(n):
        s.append(s[-1] + math.sqrt(sum((ps[i + 1][j] - ps[i][j]) ** 2 for j in range(3))))
    S = s[-1]
    if S <= 0.0:
        return [a, b]

    def t_bei(x):
        x = min(max(x, 0.0), S)
        i = min(max(bisect.bisect_right(s, x) - 1, 0), n - 1)
        f = (x - s[i]) / (s[i + 1] - s[i]) if s[i + 1] > s[i] else 0.0
        return ts[i] + (ts[i + 1] - ts[i]) * f

    def h(x, y):
        t = t_bei(x)
        w = []
        for kk in ks:
            if kk.get("abb") is not None:
                w.append(felder[id(kk)](*_punkt(kk, _vorkommen(kk, rec), t)))
            else:
                w.append(felder[id(kk)](*_in_ebene(kk, _xyz(c.Value(t)))))
        return min(w)
    return [t_bei(f * S) for f in teile_strecke((0.0, 0.0), (S, 0.0), h)]


#: Randknoten je Ebene gerade machen (nur dann ist ein Netz ganz aus Quads
#: moeglich).
PARITAET = True


def _paritaet(ebenen, ist_fest, frei) -> None:
    """Ebenen mit ungerader Zahl Randknoten: Ein Punkt mehr auf einer
    eigenen Kante (in der Mitte ihres laengsten Abschnitts) aendert die
    Paritaet dieser Ebene und die des Nachbarn an der Kante. Gesucht wird
    (Breitensuche ueber Kanten, die diese Ebenen geteilt haben) der kuerzeste
    Weg zu einer anderen ungeraden Ebene oder zu einer Kante, deren anderer
    Nachbar keine solche Ebene ist; jede Kante auf dem Weg bekommt einen
    Punkt."""
    if not PARITAET:
        return

    def zahl(k):
        return sum(len(o["rec"]["params"]) - 1 for occs in k["loops"] for o in occs)
    nach_id = {id(k): k for k in ebenen}
    kanten_von: Dict[int, list] = {}            # Ebene -> [(rec, andere Ebene oder None)]
    for eintrag in frei.values():
        rec, ks = eintrag[0], [k for k in eintrag[1:] if id(k) in nach_id]
        if len(ks) == 2:
            kanten_von.setdefault(id(ks[0]), []).append((rec, ks[1]))
            kanten_von.setdefault(id(ks[1]), []).append((rec, ks[0]))
        elif len(ks) == 1:
            kanten_von.setdefault(id(ks[0]), []).append((rec, None))
    ungerade = {id(k) for k in ebenen if zahl(k) % 2}

    def teilen(rec):
        ts = rec["params"]
        i = max(range(len(ts) - 1), key=lambda j: abs(ts[j + 1] - ts[j]))
        rec["params"] = ts[:i + 1] + [0.5 * (ts[i] + ts[i + 1])] + ts[i + 1:]
    # In der Reihenfolge der Ebenen, nicht der Menge: ids sind Adressen, und
    # mit ihrer Reihenfolge wechselte das Netz von Lauf zu Lauf (gemessen:
    # Testmodell G 927 / 885 Polygone im Wechsel).
    for start in [id(k) for k in ebenen if id(k) in ungerade]:
        if start not in ungerade:
            continue
        vor = {start: None}
        schlange = deque([start])
        ziel = None
        while schlange and ziel is None:
            x = schlange.popleft()
            for rec, anderer in kanten_von.get(x, ()):
                if anderer is None:
                    ziel = (x, rec, None)
                    break
                y = id(anderer)
                if y in vor:
                    continue
                vor[y] = (x, rec)
                if y in ungerade:
                    ziel = (y, None, None)
                    break
                schlange.append(y)
        if ziel is None:
            continue
        x, rec_ende, _ = ziel
        if rec_ende is not None:
            teilen(rec_ende)
        while vor.get(x) is not None:
            px, rec = vor[x]
            teilen(rec)
            x = px
        ungerade.discard(start)
        if rec_ende is None:
            ungerade.discard(ziel[0])


def build(k, deflection) -> dict:
    """Knoten, Dreiecke, Schleifen und Kantenzuordnung einer Ebene (Format
    wie step2.clip.build); EbeneError, wenn es nicht passt."""
    if k.get("bad"):
        raise EbeneError(k["bad"])
    ad = k["surface"]
    points: list = []
    uvs: list = []
    uv_rand: list = []                      # gewoelbt: UV der Randknoten
    gewoelbt = k.get("abb") is not None
    loops: List[List[int]] = []
    edges = []
    weich_pt: List[bool] = []               # ab 1.52: Randpunkt an weicher Kante
    for occs in k["loops"]:
        loop: List[int] = []
        for i, o in enumerate(occs):
            rec = o["rec"]
            params = rec.get("params")
            if not params or len(params) < 2:
                raise EbeneError("Kante ohne Teilung")
            w_ = _weich_o(o)
            ids: List[Optional[int]] = [None] * len(params)
            order = list(range(len(params)))
            if o["rev"]:
                order.reverse()
            for pos_, j in enumerate(order):
                if pos_ == 0 and loop:
                    ids[j] = loop[-1]
                    weich_pt[loop[-1]] = weich_pt[loop[-1]] or w_
                    continue
                if pos_ == len(order) - 1 and i == len(occs) - 1:
                    ids[j] = loop[0]
                    weich_pt[loop[0]] = weich_pt[loop[0]] or w_
                    continue
                q = o["c2"].Value(params[j])
                ids[j] = len(points)
                points.append(rec["curve"].Value(params[j]))
                weich_pt.append(w_)
                uvs.append((q.X(), q.Y()))
                if gewoelbt:
                    q2 = o["c2_uv"].Value(params[j])
                    uv_rand.append((q2.X(), q2.Y()))
                loop.append(ids[j])
            edges.append((o["edge"], ids, list(params)))
        if len(loop) < 3:
            raise EbeneError("Rand zu kurz")
        loops.append(loop)

    def flaeche(l):
        return 0.5 * sum(uvs[l[i]][0] * uvs[l[(i + 1) % len(l)]][1]
                         - uvs[l[(i + 1) % len(l)]][0] * uvs[l[i]][1]
                         for i in range(len(l)))
    fl = [flaeche(l) for l in loops]
    aussen = max(range(len(loops)), key=lambda i: abs(fl[i]))
    for i, l in enumerate(loops):
        if (i == aussen) != (fl[i] > 0.0):
            l.reverse()
    loops.insert(0, loops.pop(aussen))
    soll = abs(fl[aussen]) - sum(abs(f) for i, f in enumerate(fl) if i != aussen)
    mg = k.get("max_groesse")
    if k.get("h_max") is not None:
        mg = min(mg if mg is not None else float("inf"), k["h_max"])
    alle, tris, polys, variante = vernetze(uvs, loops, gradient=_gradient(),
                                           max_groesse=mg,
                                           weich=weich_pt if _zwei(k) else None)
    k["variante"] = variante
    ist = sum(0.5 * _orient(alle[a], alle[b], alle[c]) for a, b, c in tris)
    if abs(ist - soll) > 1e-6 * max(abs(soll), 1e-12):
        raise EbeneError("Netz deckt die Flaeche nicht (%.6g statt %.6g)" % (ist, soll))
    for u, v in alle[len(points):]:
        points.append(ad.Value(u, v))
    netz = {"points": points, "uv": [tuple(p) for p in alle], "triangles": tris,
            "loops": [tuple(l) for l in polys],
            "loops_quads": [tuple(l) for l in polys], "edges": edges}
    if gewoelbt:
        gewoelbt_fertig(k, netz, uv_rand, deflection)
    return netz


#: Gewoelbt: die Mitte jedes Polygons (Mittel seiner Ecken) hoechstens so
#: weit neben der Flaeche (x Deflection; dort, wo die Mitte der Ecken in der
#: Abwicklung hinfaellt). Ein Quadrat mit der Hoechstgroesse h_max auf einer
#: Kugel kommt auf 2 x (Diagonale); darueber stimmt etwas nicht (Kruemmung
#: unterschaetzt, Abwicklung falsch) -- dann `EbeneError`, die Flaeche geht
#: den alten Weg.
GEWOELBT_ABWEICHUNG = 3.0


def gewoelbt_fertig(k, netz, uv_rand, deflection) -> float:
    """Netz einer gewoelbten Flaeche (Abwicklung) pruefen und die UV der
    Knoten von der Abwicklung zurueck auf die Flaeche rechnen (Randknoten:
    genau ihre pcurve-UV `uv_rand`). Rueckgabe: groesste Abweichung einer
    Polygonmitte / Deflection."""
    abb = k["abb"]
    xy = netz["uv"]
    pts = netz["points"]
    ad = k["surface"]
    schlimmst = 0.0
    for poly in netz["loops"]:
        cx = sum(xy[i][0] for i in poly) / len(poly)
        cy = sum(xy[i][1] for i in poly) / len(poly)
        m = [sum(_xyz(pts[i])[j] for i in poly) / len(poly) for j in range(3)]
        f = _xyz(ad.Value(cx, cy))
        d = math.sqrt(sum((m[j] - f[j]) ** 2 for j in range(3)))
        schlimmst = max(schlimmst, d / max(float(deflection), 1e-12))
    k["abweichung"] = schlimmst
    if schlimmst > GEWOELBT_ABWEICHUNG:
        raise EbeneError("gewoelbt: %.1f x Deflection neben der Flaeche" % schlimmst)
    n = len(uv_rand)
    netz["uv"] = list(uv_rand) + [abb.zu_uv(x, y) for x, y in xy[n:]]
    netz["gewoelbt"] = k.get("gewoelbt")
    return schlimmst
