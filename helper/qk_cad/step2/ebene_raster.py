"""step2.ebene_raster -- ebene Flaechen wie von Hand modelliert (qk_cad 1.48.0 f).

`step2.ebene` vernetzt Ebenen frei (Delaunay, zu Quads gepaart): dicht,
fast nur Quads, aber ohne Ordnung -- Edge Loops brechen am Rand jeder Ebene.
Ein Modeller legt Ebenen dagegen als wenige Felder mit geraden Reihen an.
Hier die drei haeufigsten Faelle (GEMESSEN 11.10.2026, Umriss ebener
Flaechen: Testmodell B 801 Rechtecke, 271 mit einem Loch von 2 167; Testmodell E 925
Rechtecke, 596 mit einem Loch, 596 nur aus Boegen von 3 194):

* **Viereck** -- vier Ecken (Knick ueber `ECKE_GRAD`), kein Loch: ein
  Raster (transfinite Interpolation, TFI), Reihen von Seite zu Seite.
* **Ring** -- vier Ecken oder ein glatter Umriss, genau ein Loch: vier
  Felder um das Loch, getrennt durch Sehnen von den Ecken zum Loch (wie man
  eine Platte mit Bohrung von Hand baut). Am Loch die Punkte, die von seiner
  Mitte aus in Richtung der Ecken liegen.
* **Scheibe** -- glatter Umriss ohne Loch (Deckel, Langloch-Boden): Quadrat
  in der Mitte, vier Felder darum.

Die Zahl der Abschnitte jeder Seite wird ueber alle Flaechen abgestimmt
(`patch.solve`, wie bei den vierseitigen Freiformflaechen): gegenueber-
liegende Seiten eines Felds gleich, feste Kanten (Kreise, Raster der
Nachbarn) bleiben. So laufen die Reihen ueber die Kanten in die Nachbarn
weiter. Kanten zwischen zwei Ebenen sind frei (Gerade -- jede Teilung ist
exakt); sie bekommen die Groesse `GROESSE` x Ausdehnung als Bedarf.

Was nicht passt (andere Umrisse, mehrere Loecher, ungleiche Zahlen, ein
kippendes Feld), bleibt bei `step2.ebene`.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

#: An (ab 1.48.0 f). Aus: alle Ebenen wie bisher (step2.ebene).
RASTER = True
#: Knick im Umriss (Grad), ab dem eine Stelle eine Ecke ist.
ECKE_GRAD = 30.0
#: Bedarf freier Kanten: Abschnittslaenge hoechstens GROESSE x Ausdehnung
#: der Flaeche (wie step2.ebene.MAX_GROESSE).
GROESSE = 0.25
#: Scheibe: Ecken des inneren Quadrats bei diesem Anteil von der Mitte zum
#: Rand.
KERN = 0.5
#: Eine freie Kante darf fuer den Ausgleich hoechstens so viel mal ihren
#: Bedarf bekommen (patch.solve). GEMESSEN (Testmodell G, 11.10.2026):
#: mit 50 trugen die Reihen die Dichte fester Kanten (Rundungen, 12 + 12 +
#: ... nebeneinander) durch ganze Ebenen, 926 -> 1 957 Polygone; dahinter
#: endet die Reihe in einem frei vernetzten Feld.
DECKEL = 2.0
#: Ring um Loch / Rand einer Scheibe radial wie von Hand (ab RASTER_REV 2):
#: Rechteckseite so dicht wie das Lochviertel, gerade Strahlen vom Loch zu
#: den Rasterlinien, mindestens RING_REIHEN Ringe (der erste ist die
#: Halteschleife am Loch). Abgebaut wird ausserhalb, in den Rasterzellen.
RADIAL = True
RING_REIHEN = 1
#: Lage des inneren Vierecks auf dem Weg Lochpunkt -> Rechteckecke
INNEN = 0.45
#: Kreisring (Layout "ring") auch mit Halteschleife + Abbau; aus: ein Ring
#: radial (gemessen Lochscheibe: Flansche 20 686 -> 50 276 Polygone mit, ohne
#: Gewinn -- schmale Ringe mit gleich vielen Abschnitten innen und aussen)
RING_ZWEI = False
#: Rechteckseite eines Lochs mindestens Lochviertel / BAND_TEILER Abschnitte
BAND_TEILER = 9
#: ... bis BAND_VOLL Abschnitte je Viertel gar kein Abbau: die Strahlen
#: laufen als Rasterlinien weiter (wie ein 8-, 12- oder 16-Eck von Hand)
BAND_VOLL = 4
#: Ab 1.48.1: Ring um ein Loch / Fenster im Fluss-Layout (step2.ebene_fluss)
#: bis zu so vielen Abschnitten je Lochseite als volles Band (Rechteckseite
#: so dicht wie das Loch, ein Ring Quads parallel zum Rand); abgebaut wird
#: draussen in den grossen Feldern. GESEHEN (Kappe, Fenster 30 x 18 mit
#: R3, 11.10.2026): Abbau im schmalen Ring gab Faecher an allen Ecken.
BAND_VOLL_FLUSS = 16
#: Uebergaenge 3:1 in der Mitte einer Reihe statt gleichmaessig verteilt
MITTE_ABBAU = True
#: Rechteck auf eine nahe Linie legen nur, wenn der Ring dann zwischen
#: SNAP_MIN und SNAP_MAX x der gewollten Breite bleibt (symmetrischer Ring)
SNAP_MIN = 0.6
SNAP_MAX = 1.6
#: Ohne RADIAL: Ring um ein Loch mit HALTE vollen Ringen am Loch (die
#: Halteschleife, gleich viele Abschnitte wie das Loch), dann Abbau 3:1 in
#: einem Band bis zur Rechteckseite; Reihenhoehen wie die Abschnitte
#: (annaehernd quadratisch), nicht gleichmaessig.
HALTE = 1
#: Stichproben je Kante fuer Ecken und Laengen.
PROBEN = 16

#: Ab 1.48.0 h (RASTER_REV 3): im SubD-Modus mit groben Kreisen
#: (step2.grid.SUBD_DEFL) Loecher und Scheiben wie von Hand ohne
#: Halteschleife: "Achteck im Kasten" -- vom Loch ein Ring Quads zum
#: Rechteck (bei 8 Segmenten 2 je Rechteckseite), sonst Abbau direkt am
#: Loch. Die scharfe Kante (Crease) haelt den Lochrand; eine Halteschleife
#: braucht SubD dafuer nicht. GESEHEN an einem Profi-Modell:
#: Motorplatte, Achteck im Quadrat, ein Ring; Tankdeckel 14-Eck, innen 3x3.
SUBD_EINFACH = True
HALTE_SUBD = 0
#: Nachbarloecher teilen sich eine Rechteckseite in der Stegmitte (ab
#: RASTER_REV 3, siehe `_kreuz_layout`).
STEG = True
#: ... wenn die Luecke zwischen den Loechern kleiner ist als STEG_WEIT x die
#: beiden Ringbreiten (1: die Rechtecke wuerden sich gerade beruehren).
STEG_WEIT = 1.5
#: ... und nur bei aehnlich grossen Loechern (Ringbreiten hoechstens so viel
#: mal verschieden); sonst wird das Rechteck des kleinen Lochs lang gezogen.
STEG_GROESSE = 2.0

#: 4 (1.48.1): Fluss-Layout (step2.ebene_fluss) fuer Ebenen mit schraegen
#:    Kanten, Boegen und Fenstern; Fenster im Rechteck mit vollem Ring;
#:    Groessenfeld fuer freie Kanten (FLUSS_GRADIENT); Felder mit zwei
#:    ungleichen Seitenpaaren in zwei Uebergaengen; Kreuzraster vor dem
#:    Fluss-Layout, wenn die Boegen nur Ecken sind (KREUZ_BOGEN_ANTEIL);
#:    Probelauf lehnt schlechte Fluss-Layouts ab (FLUSS_PRUEFEN).
#: 5 (1.48.2): Fluss-Layout mit weniger als vier Teilpunkten am Aussenrand
#:    baut statt mit IndexError abzubrechen.
#: 6 (1.48.3): frei vernetzte Ebenen und Felder aufgeraeumt
#:    (step2.aufraeumen, step2.ebene.EBENE_REV 2).
#: 7 (1.49): runde Scheiben mit Zaehnen (Raendel) als Gitter statt frei
#:    (step2.scheibe, step2.ebene.EBENE_REV 3); Ebenen mit Fasen-Boegen
#:    zuerst ans Fluss-Layout statt ins Kreuzraster (FASE_GRAD).
#: 8 (1.50): gewoelbte Ebenen (Abwicklung, Groesse hoechstens h_max);
#:    Fluss-Layouts mit vielen Splittern abgelehnt (FLUSS_SPLITTER_ANTEIL).
#: 9 (1.52): frei vernetzte Ebenen im SubD-Modus an harten Kanten groeber
#:    (step2.ebene.GRADIENT_HART, EBENE_REV 5) -- steht hier, weil die
#:    Kennung im Modus "ordered" nur RASTER_REV traegt.
#: 10 (1.65): Dichtesprung in einem Feld in einer Abbaureihe statt Reihe fuer
#:    Reihe (ABBAU_KOMPAKT), keine zwei 3:1-Muster nebeneinander.
#: 11 (1.66): lange schmale Ebenen (Baender) statt Fluss-Layout als Viereck
#:    von Ende zu Ende (BAND_LAYOUT); frei vernetzte Baender als Leiter
#:    (step2.band, step2.ebene.BAND) -- steht hier, weil die Kennung im
#:    Modus "ordered" nur RASTER_REV traegt.
#: 12 (1.66.1): Band-Ringe mit Laschen am Schleifenanfang und kleinen
#:    Bohrungen (O-Gitter, step2.band).
RASTER_REV = 12


def _subd() -> bool:
    """SubD-Vernetzung mit groben Kreisen gerade aktiv?"""
    from . import grid as _g
    return bool(SUBD_EINFACH and _g.SUBD_KREIS and _g.SUBD_DEFL)


def _radial() -> bool:
    """Ring um Loch / Scheibe radial mit Halteschleife (nicht im SubD-Modus)."""
    return RADIAL and not _subd()


def _halte() -> int:
    return HALTE_SUBD if _subd() else HALTE


class RasterError(ValueError):
    pass


# --------------------------------------------------------------- Hilfen 2D
def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1])


def _len(a):
    return math.hypot(a[0], a[1])


def _flaeche(pts) -> float:
    return 0.5 * sum(pts[i - 1][0] * pts[i][1] - pts[i][0] * pts[i - 1][1]
                     for i in range(len(pts)))


def _knick(d1, d2) -> float:
    """Drehung (Grad, mit Vorzeichen) von Richtung d1 nach d2."""
    return math.degrees(math.atan2(d1[0] * d2[1] - d1[1] * d2[0],
                                   d1[0] * d2[0] + d1[1] * d2[1]))


def _stueck_pts(o, t0=None, t1=None, n=PROBEN):
    """Punkte (u, v) eines Vorkommens zwischen t0 und t1 (Parameter der
    Kante), in Umlaufrichtung."""
    a, b = o["a2"], o["b2"]
    if t0 is None:
        t0, t1 = (b, a) if o["rev"] else (a, b)
    out = []
    for i in range(n + 1):
        q = o["c2"].Value(t0 + (t1 - t0) * i / float(n))
        out.append((q.X(), q.Y()))
    return out


class _Umlauf:
    """Ein Rand einer Ebene in Umlaufrichtung (aussen gegen, Loecher im
    Uhrzeigersinn): Vorkommen mit Anfangs-/Endparameter und Stichproben."""

    def __init__(self, occs, gegen_uhr: bool):
        teile = []
        for o in occs:
            t0, t1 = (o["b2"], o["a2"]) if o["rev"] else (o["a2"], o["b2"])
            teile.append([o, t0, t1, _stueck_pts(o)])
        pts = [p for t in teile for p in t[3][:-1]]
        if (_flaeche(pts) > 0) != gegen_uhr:
            teile = [[t[0], t[2], t[1], list(reversed(t[3]))]
                     for t in reversed(teile)]
        self.teile = teile                  # [occ, t_anfang, t_ende, pts]
        self.pts = [p for t in teile for p in t[3][:-1]]
        # Bogenlaenge je Teil
        self.laengen = [sum(_len(_sub(t[3][i + 1], t[3][i]))
                            for i in range(len(t[3]) - 1)) for t in teile]

    def ecken(self) -> List[Tuple[int, float]]:
        """(Teil-Nummer, Knick) an den Stoessen mit Knick ueber ECKE_GRAD
        (Ecke = Anfang des Teils)."""
        out = []
        n = len(self.teile)
        for i in range(n):
            p = self.teile[i - 1][3]
            q = self.teile[i][3]
            d1, d2 = _sub(p[-1], p[-2]), _sub(q[1], q[0])
            if _len(d1) <= 0 or _len(d2) <= 0:
                continue
            w = _knick(d1, d2)
            if abs(w) > ECKE_GRAD:
                out.append((i, w))
        return out

    def punkt_bei(self, s: float):
        """(Teil, Parameter) an Bogenlaenge s (0..Umfang) ab dem Anfang."""
        gesamt = sum(self.laengen)
        s = s % gesamt if gesamt > 0 else 0.0
        for i, L in enumerate(self.laengen):
            if s <= L or i == len(self.laengen) - 1:
                o, t0, t1, _p = self.teile[i]
                f = 0.0 if L <= 0 else min(1.0, s / L)
                return i, t0 + (t1 - t0) * f
            s -= L
        return len(self.teile) - 1, self.teile[-1][2]

    def uv(self, i, t):
        q = self.teile[i][0]["c2"].Value(t)
        return (q.X(), q.Y())


# ------------------------------------------------------------- Teilpunkte
def _schnapp(umlauf, i, t, toleranz):
    """Teilpunkt (Teil i, Parameter t) auf einen Stoss legen, wenn er nah
    daran liegt, auf einer festen Kante auf ihren naechsten Knoten.
    Rueckgabe (Teil, Parameter, ist_stoss)."""
    o, t0, t1, _p = umlauf.teile[i]
    L = umlauf.laengen[i]
    span = abs(t1 - t0) or 1.0
    f = abs(t - t0) / span
    if f * L <= toleranz:
        return i, t0, True
    if (1.0 - f) * L <= toleranz:
        j = (i + 1) % len(umlauf.teile)
        return j, umlauf.teile[j][1], True
    params = _knoten(o["rec"])
    if params:
        t = min(params, key=lambda x: abs(x - t))
        if abs(t - t0) < 1e-12 * span:
            return i, t0, True
        if abs(t - t1) < 1e-12 * span:
            j = (i + 1) % len(umlauf.teile)
            return j, umlauf.teile[j][1], True
    return i, t, False


def _ausdehnung(k, umlaeufe) -> float:
    us = [p[0] for u in umlaeufe for p in u.pts]
    vs = [p[1] for u in umlaeufe for p in u.pts]
    return max(max(us) - min(us), max(vs) - min(vs))


# ------------------------------------------------------------ Kreuzraster
#: Rechtwinklige Ebenen: Abweichung von der Achse (Grad), die noch zaehlt.
ACHS_GRAD = 0.5
#: Rand um runde Loecher im Kreuzraster: Anteil des halben Lochmasses
#: (zwischen Loch und umfassendem Rechteck liegt ein Ring aus vier Feldern).
RING = 0.8
RING_MIN = 0.15
#: Hoechstens so viele Zellen je Ebene (sonst bleibt sie bei step2.ebene).
MAX_ZELLEN = 600


def _gerade(teil, tol) -> bool:
    pts = teil[3]
    a, b = pts[0], pts[-1]
    d = _sub(b, a)
    L = _len(d)
    if L <= tol:
        return False
    return all(abs(d[0] * (p[1] - a[1]) - d[1] * (p[0] - a[0])) / L <= tol
               for p in pts)


def _innen(pt, poly) -> bool:
    """Punkt im Vieleck (gerade/ungerade)."""
    x, y = pt
    drin = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i - 1]
        x2, y2 = poly[i]
        if (y1 > y) != (y2 > y):
            if x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
                drin = not drin
    return drin


GRUENDE: Dict[str, int] = {}
#: Fehlersuche: Liste, in die build die Felder (Art, Polygone in uv) legt
_DEBUG_FELDER = None


def _nein(grund):
    GRUENDE[grund] = GRUENDE.get(grund, 0) + 1
    return None


def _kreuz_layout(k, fremd=None, nah_fremd=None, boegen=True) -> Optional[dict]:
    """Rechtwinklige Ebene (alle Raender des Umrisses gerade und parallel zu
    zwei Achsen): Linien durch alle Ecken des Umrisses, alle Ecken
    rechtwinkliger Loecher und die Rechtecke um runde Loecher, ueber die
    ganze Flaeche (wie verlaengerte Kanten von Hand). Zellen = Rechtecke;
    um runde Loecher ein Ring aus vier Feldern."""
    loops = k["loops"]
    roh = []
    for occs in loops:
        pts = [p for o in occs for p in _stueck_pts(o)[:-1]]
        roh.append(abs(_flaeche(pts)))
    ia = max(range(len(loops)), key=lambda i: roh[i])
    aussen = _Umlauf(loops[ia], True)
    loecher = [_Umlauf(l, False) for i, l in enumerate(loops) if i != ia]
    umlaeufe = [aussen] + loecher
    groesse = _ausdehnung(k, umlaeufe)
    if groesse <= 0:
        return None
    tol = 1e-5 * groesse
    gerade_ = {id(t) for t in aussen.teile if _gerade(t, tol)}
    aussen_ids = {id(t) for t in aussen.teile}
    if not gerade_:
        return _nein("Umriss nicht gerade")
    lang = max((t for t in aussen.teile if id(t) in gerade_),
               key=lambda t: _len(_sub(t[3][-1], t[3][0])))
    d = _sub(lang[3][-1], lang[3][0])
    ex = (d[0] / _len(d), d[1] / _len(d))
    ey = (-ex[1], ex[0])
    sin_tol = math.sin(math.radians(ACHS_GRAD))
    o0 = aussen.pts[0]

    def loc(p):
        q = _sub(p, o0)
        return (q[0] * ex[0] + q[1] * ex[1], q[0] * ey[0] + q[1] * ey[1])

    def achse(t):
        if id(t) in aussen_ids and id(t) not in gerade_:
            return None                     # Bogen im Umriss
        a, b = loc(t[3][0]), loc(t[3][-1])
        dx, dy = b[0] - a[0], b[1] - a[1]
        L = math.hypot(dx, dy)
        if abs(dy) / L <= sin_tol:
            return "h"
        if abs(dx) / L <= sin_tol:
            return "v"
        return None
    if any(achse(t) is None for t in aussen.teile if id(t) in gerade_):
        return _nein("Umriss schraeg")
    umriss = [loc(p) for p in aussen.pts]

    def ecken_von(umlauf):
        out = []
        for i, _w in umlauf.ecken():
            out.append(loc(umlauf.teile[i][3][0]))
        return out
    poly_a = ecken_von(aussen)
    X = {round(p[0], 9): True for p in poly_a}       # Wert -> echt
    Y = {round(p[1], 9): True for p in poly_a}
    # Boegen im Umriss (Verrundete Ecke, Halbkreis, Aussparung): je Folge
    # von Boegen ein Rechteck R um sie; darin ein freies Feld (Bogen +
    # Rasterlinien), aussen herum das Raster
    n_a = len(aussen.teile)
    krumm = [i for i, t in enumerate(aussen.teile) if id(t) not in gerade_]
    kurven = []
    if krumm and not boegen:
        return _nein("Umriss nicht gerade")
    if krumm:
        start = [i for i in krumm if (i - 1) % n_a not in krumm]
        if not start:
            return _nein("Umriss nicht gerade")
        for i0 in start:
            folge = [i0]
            while (folge[-1] + 1) % n_a in krumm:
                folge.append((folge[-1] + 1) % n_a)
            pts_ = [loc(p) for i in folge for p in aussen.teile[i][3]]
            R = (min(p[0] for p in pts_), min(p[1] for p in pts_),
                 max(p[0] for p in pts_), max(p[1] for p in pts_))
            A, B = pts_[0], pts_[-1]
            if R[2] - R[0] <= 10 * tol or R[3] - R[1] <= 10 * tol:
                return _nein("Bogen flach")
            for P_ in (A, B):
                if min(abs(P_[0] - R[0]), abs(P_[0] - R[2]),
                       abs(P_[1] - R[1]), abs(P_[1] - R[3])) > 10 * tol:
                    return _nein("Bogenende innen")
            kurven.append({"R": R, "A": A, "B": B, "pts": pts_,
                           "a": (i0, aussen.teile[i0][1], True),
                           "b": ((folge[-1] + 1) % n_a,
                                 aussen.teile[(folge[-1] + 1) % n_a][1], True)})
    if len(poly_a) + 2 * len(kurven) < 4:
        return _nein("Umriss < 4 Ecken")
    eckig, rund = [], []
    for r, l in enumerate(loecher, 1):
        if all(_gerade(t, tol) and achse(t) for t in l.teile):
            pl = ecken_von(l)
            if len(pl) < 4:
                return _nein("eckiges Loch < 4 Ecken")
            eckig.append((r, pl))
            for p in pl:
                X[round(p[0], 9)] = True
                Y[round(p[1], 9)] = True
        else:
            pts = [loc(p) for p in l.pts]
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            rund.append({"r": r, "bb": (min(xs), min(ys), max(xs), max(ys))})
    # Rechteck um einen Bogen: Seiten, die der Bogen innen beruehrt (Dom an
    # der Wand: Kreis tangential an R), ein Stueck nach aussen schieben --
    # sonst zerfaellt das freie Feld an den Beruehrpunkten
    eck_bb = [(min(p[0] for p in pl), min(p[1] for p in pl),
               max(p[0] for p in pl), max(p[1] for p in pl)) for _r, pl in eckig]
    for kv in kurven:
        R, pts_ = kv["R"], kv["pts"]
        # Punkte nah an A, B zaehlen nicht (ein tangentialer Bogen laeuft
        # dort an der Seite entlang)
        kurz_ = 0.1 * min(R[2] - R[0], R[3] - R[1])
        innen_ = [p for p in pts_[1:-1]
                  if _len(_sub(p, kv["A"])) > kurz_ and _len(_sub(p, kv["B"])) > kurz_]
        weg_ = [any(abs(p[0] - R[0]) <= 10 * tol for p in innen_),
                any(abs(p[1] - R[1]) <= 10 * tol for p in innen_),
                any(abs(p[0] - R[2]) <= 10 * tol for p in innen_),
                any(abs(p[1] - R[3]) <= 10 * tol for p in innen_)]
        ende_ = [any(abs(P_[0] - R[0]) <= 10 * tol for P_ in (kv["A"], kv["B"])),
                 any(abs(P_[1] - R[1]) <= 10 * tol for P_ in (kv["A"], kv["B"])),
                 any(abs(P_[0] - R[2]) <= 10 * tol for P_ in (kv["A"], kv["B"])),
                 any(abs(P_[1] - R[3]) <= 10 * tol for P_ in (kv["A"], kv["B"]))]
        if any(w and e for w, e in zip(weg_, ende_)):
            return _nein("Bogen beruehrt R am Ende")
        if any(weg_):
            eigen_ = {(round(p[0], 9), round(p[1], 9)) for p in pts_}
            andere = [p for p in umriss if (round(p[0], 9), round(p[1], 9)) not in eigen_]
            f_ = RING
            while True:
                m_ = f_ * 0.5 * min(R[2] - R[0], R[3] - R[1])
                R2 = (R[0] - m_ * weg_[0], R[1] - m_ * weg_[1],
                      R[2] + m_ * weg_[2], R[3] + m_ * weg_[3])
                e_ = 10 * tol
                ecken4 = [(R2[0] + e_, R2[1] + e_), (R2[2] - e_, R2[1] + e_),
                          (R2[2] - e_, R2[3] - e_), (R2[0] + e_, R2[3] - e_)]
                ok_ = (all(_innen(e, umriss) for e in ecken4)
                       and not any(R2[0] + e_ < p[0] < R2[2] - e_ and R2[1] + e_ < p[1] < R2[3] - e_
                                   for p in andere)
                       and not any(not (R2[2] <= b[0] or b[2] <= R2[0] or R2[3] <= b[1]
                                        or b[3] <= R2[1]) for b in eck_bb))
                if ok_:
                    break
                f_ *= 0.7
                if f_ < RING_MIN:
                    return _nein("kein Platz um Bogen")
            kv["R"] = R = R2
        for v in (R[0], R[2], kv["A"][0], kv["B"][0]):
            X.setdefault(round(v, 9), True)
        for v in (R[1], R[3], kv["A"][1], kv["B"][1]):
            Y.setdefault(round(v, 9), True)
    # Stoesse ohne Knick (zwei Kanten in einer Flucht, dort endet eine
    # Kante des Nachbarn): auch hier eine Linie -- jede Strecke des Rasters
    # liegt dann auf genau einer CAD-Kante
    for u in [aussen] + [loecher[r - 1] for r, _pl in eckig]:
        for j, t in enumerate(u.teile):
            a_ = achse(t)
            if a_ is not None and a_ == achse(u.teile[j - 1]):
                p_ = loc(t[3][0])
                if a_ == "h":
                    X.setdefault(round(p_[0], 9), True)
                else:
                    Y.setdefault(round(p_[1], 9), True)
    # Fast gerade Raender (Schraege bis ACHS_GRAD): beide Enden einer
    # Kante sind dieselbe Linie -- sonst entstehen Streifen von wenigen
    # Hundertstel Millimetern. Gruppen ueber die Kanten, Linie = Mittel.
    schief = 0.0
    for wx, achs_ in ((X, "v"), (Y, "h")):
        kz = 0 if achs_ == "v" else 1
        eltern_ = {v: v for v in wx}

        def wurzel_(v):
            eltern_.setdefault(v, v)
            while eltern_[v] != v:
                eltern_[v] = eltern_[eltern_[v]]
                v = eltern_[v]
            return v

        def eins(a_, b_):
            d_ = abs(a_ - b_)
            if a_ != b_:
                eltern_[wurzel_(a_)] = wurzel_(b_)
            return d_
        for u in [aussen] + [loecher[r - 1] for r, _pl in eckig]:
            n_ = len(u.teile)
            for j, t in enumerate(u.teile):
                a_, b_ = round(loc(t[3][0])[kz], 9), round(loc(t[3][-1])[kz], 9)
                if achse(t) == achs_:
                    schief = max(schief, eins(a_, b_))
                # Stoss: Ende des vorigen Teils = Anfang dieses (Luecken in
                # den Parameterkurven bis zur Kantentoleranz)
                e_ = round(loc(u.teile[j - 1][3][-1])[kz], 9) if n_ > 1 else a_
                schief = max(schief, eins(e_, a_))
        gruppen_ = {}
        for v in list(wx):
            gruppen_.setdefault(wurzel_(v), []).append(v)
        for g_ in gruppen_.values():
            if len(g_) > 1:
                m_ = round(sum(g_) / float(len(g_)), 9)
                for v in g_:
                    del wx[v]
                wx[m_] = True
    rand_tol = 10 * tol + schief
    # Linien der Nachbarebenen weiterfuehren: Teilpunkte, die eine andere
    # Ebene auf eine gemeinsame gerade Kante legt, werden hier zu Linien
    # quer zur Kante -- die Kantenschleife laeuft ueber die Kante weiter.
    if fremd:
        nah_f = nah_fremd if nah_fremd is not None else WEITER_NAH * groesse
        echt_x, echt_y = sorted(X), sorted(Y)
        for u in [aussen] + [loecher[r - 1] for r, _pl in eckig]:
            for i, t in enumerate(u.teile):
                ts = fremd.get(id(t[0]["rec"]))
                if not ts:
                    continue
                ax_ = achse(t)
                lo, hi = min(t[1], t[2]), max(t[1], t[2])
                span = (hi - lo) or 1.0
                for x in ts:
                    if not (lo + 1e-6 * span < x < hi - 1e-6 * span):
                        continue
                    p = loc(u.uv(i, x))
                    # nah an einer eigenen Linie: keine eigene Linie (sonst
                    # schmale Streifen), der Punkt bleibt ein Knoten am Rand
                    if ax_ == "h" and all(abs(p[0] - w) > nah_f for w in echt_x):
                        X.setdefault(round(p[0], 9), True)
                        echt_x.append(p[0])
                    elif ax_ == "v" and all(abs(p[1] - w) > nah_f for w in echt_y):
                        Y.setdefault(round(p[1], 9), True)
                        echt_y.append(p[1])
    # Rechtecke um runde Loecher: Rand RING x halbes Lochmass, kleiner,
    # wenn es eng wird (nicht ueber den Umriss, nicht in ein anderes Loch)
    hindernisse = [(min(p[0] for p in pl), min(p[1] for p in pl),
                    max(p[0] for p in pl), max(p[1] for p in pl))
                   for _r, pl in eckig] + [kv["R"] for kv in kurven]

    def ueberlapp(a, b, luft):
        return not (a[2] + luft <= b[0] or b[2] + luft <= a[0]
                    or a[3] + luft <= b[1] or b[3] + luft <= a[1])

    def im_umriss(b):
        e_ = 10 * tol                      # Seite darf auf dem Umriss liegen
        ecken4 = [(b[0] + e_, b[1] + e_), (b[2] - e_, b[1] + e_),
                  (b[2] - e_, b[3] - e_), (b[0] + e_, b[3] - e_)]
        if not all(_innen(e, umriss) for e in ecken4):
            return False
        # keine Umrissecke im Rechteck (einspringende Ecken)
        return not any(b[0] < p[0] < b[2] and b[1] < p[1] < b[3] for p in umriss)
    ax0 = min(p[0] for p in umriss)
    ay0 = min(p[1] for p in umriss)
    ax1 = max(p[0] for p in umriss)
    ay1 = max(p[1] for p in umriss)
    # Ab RASTER_REV 3: Nachbarloecher, deren Rechtecke sich beruehren
    # wuerden, teilen sich eine Seite in der Mitte des Stegs (wie ein
    # Lochblech von Hand: ein Steg, keine zwei Rechtecke mit einem schmalen
    # Streifen dazwischen). GEMESSEN (Lochblech 5 x 3, R3, Teilung 9):
    # vorher Streifen von 0,65 mm zwischen allen Rechtecken.
    geteilt: Dict[int, Dict[int, float]] = {id(h): {} for h in rund}
    if STEG:
        for a in rund:
            ax0_, ay0_, ax1_, ay1_ = a["bb"]
            ma = RING * 0.5 * min(ax1_ - ax0_, ay1_ - ay0_)
            for b in rund:
                if b is a:
                    continue
                bx0_, by0_, bx1_, by1_ = b["bb"]
                mb = RING * 0.5 * min(bx1_ - bx0_, by1_ - by0_)
                # (Seite von a, Seite von b, Luecke, quer ueberlappend)
                for sa, sb, luecke, quer in (
                        (2, 0, bx0_ - ax1_, min(ay1_, by1_) - max(ay0_, by0_)),
                        (3, 1, by0_ - ay1_, min(ax1_, bx1_) - max(ax0_, bx0_))):
                    if quer <= tol or not 2 * tol < luecke < STEG_WEIT * (ma + mb):
                        continue
                    if max(ma, mb) > STEG_GROESSE * min(ma, mb):
                        continue          # sehr verschieden grosse Loecher
                    mitte = (ax1_ + bx0_) / 2.0 if sa == 2 else (ay1_ + by0_) / 2.0
                    alt_a = geteilt[id(a)].get(sa)
                    if alt_a is None or (mitte < alt_a):
                        geteilt[id(a)][sa] = mitte
                    alt_b = geteilt[id(b)].get(sb)
                    if alt_b is None or (mitte > alt_b):
                        geteilt[id(b)][sb] = mitte
    nachbar_boxen = []
    for h in rund:
        x0, y0, x1, y1 = h["bb"]
        halb = 0.5 * min(x1 - x0, y1 - y0)
        f = RING
        teil = geteilt[id(h)]
        while True:
            m = f * halb
            m_min = RING_MIN * halb
            # Loch nah am Rand: Rechteck bis an den Umriss (gleiche Linien
            # wie auf der Gegenseite der Wand), wenn der Ring breit genug
            # bleibt
            box = [max(x0 - m, ax0) if x0 - ax0 >= m_min else x0 - m,
                   max(y0 - m, ay0) if y0 - ay0 >= m_min else y0 - m,
                   min(x1 + m, ax1) if ax1 - x1 >= m_min else x1 + m,
                   min(y1 + m, ay1) if ay1 - y1 >= m_min else y1 + m]
            for q_, v_ in teil.items():
                box[q_] = v_
            box = tuple(box)
            if im_umriss(box) and not any(ueberlapp(box, o, tol) for o in hindernisse) \
                    and not any(ueberlapp(box, o, -tol) for o in nachbar_boxen):
                break
            f *= 0.7
            if f < RING_MIN:
                return _nein("kein Platz um Loch")
        h["box"] = box
        h["box_alt"] = box
        h["m"] = m
        nachbar_boxen.append(box)
    for h in rund:
        X.setdefault(round(h["box"][0], 9), False)
        X.setdefault(round(h["box"][2], 9), False)
        Y.setdefault(round(h["box"][1], 9), False)
        Y.setdefault(round(h["box"][3], 9), False)

    # Linien zusammenlegen: virtuelle (Rechtecke um Loecher) auf nahe echte
    def zusammen(werte, nah):
        echt = sorted(v for v, e in werte.items() if e)
        abb = {}
        for v, e in werte.items():
            if e:
                abb[v] = v
                continue
            n = min(echt, key=lambda w: abs(w - v)) if echt else None
            abb[v] = n if n is not None and abs(n - v) <= nah else v
        # virtuelle Linien nah beieinander (Rechtecke zweier Loecher fast in
        # einer Flucht): eine gemeinsame Linie in der Mitte statt zwei
        # schmaler Streifen
        frei_ = sorted(v for v, e in werte.items() if not e and abb[v] == v)
        gruppe = []
        for v in frei_ + [None]:
            if v is not None and (not gruppe or v - gruppe[0] <= nah):
                gruppe.append(v)
                continue
            if len(gruppe) > 1:
                m = sum(gruppe) / float(len(gruppe))
                for g in gruppe:
                    abb[g] = m
            gruppe = [v] if v is not None else []
        return sorted(set(abb.values())), abb
    nah = 0.02 * groesse
    _xs, ax = zusammen(X, nah)
    _ys, ay = zusammen(Y, nah)
    for h in rund:
        b = h["box"]
        x0, y0, x1, y1 = h["bb"]
        m_min = RING_MIN * 0.5 * min(x1 - x0, y1 - y0)
        # auf eine nahe echte Linie legen, wenn der Ring breit genug bleibt
        nb = [ax[round(b[0], 9)], ay[round(b[1], 9)], ax[round(b[2], 9)], ay[round(b[3], 9)]]
        if _radial():
            # nur, wenn der Ring annaehernd gleich breit bleibt
            m_ = h["m"]
            for q_, rand_ in ((0, x0), (1, y0), (2, x1), (3, y1)):
                if not SNAP_MIN * m_ <= abs(nb[q_] - rand_) <= SNAP_MAX * m_ \
                        or abs(b[q_] - rand_) < 10 * tol:
                    nb[q_] = b[q_]
        if not nb[0] < x0 - m_min:
            nb[0] = b[0]
        if not nb[1] < y0 - m_min:
            nb[1] = b[1]
        if not nb[2] > x1 + m_min:
            nb[2] = b[2]
        if not nb[3] > y1 + m_min:
            nb[3] = b[3]
        h["box"] = tuple(nb)
        if not (h["box"][0] < x0 - tol and h["box"][2] > x1 + tol
                and h["box"][1] < y0 - tol and h["box"][3] > y1 + tol):
            return _nein("Rechteck um Loch zu eng")
    Xs = sorted({v for v, e in X.items() if e} | {x for h in rund for x in (h["box"][0], h["box"][2])})
    Ys = sorted({v for v, e in Y.items() if e} | {y for h in rund for y in (h["box"][1], h["box"][3])})
    # Linien, die zu nah beieinander liegen (zwei Loecher fast in einer
    # Flucht), ergeben schmale Streifen -- erlaubt, aber nicht doppelt
    def dedupe(vs):
        out = []
        for v in vs:
            if not out or v - out[-1] > tol:
                out.append(v)
        return out
    Xs, Ys = dedupe(Xs), dedupe(Ys)
    for h in rund:
        b = h["box"]
        h["box"] = (min(Xs, key=lambda v: abs(v - b[0])), min(Ys, key=lambda v: abs(v - b[1])),
                    min(Xs, key=lambda v: abs(v - b[2])), min(Ys, key=lambda v: abs(v - b[3])))
    # Rechtecke um Boegen auf die Linien, Weg um R von B nach A (innen)
    def ix(vs, v):
        i_ = min(range(len(vs)), key=lambda q: abs(vs[q] - v))
        return i_ if abs(vs[i_] - v) <= 10 * tol + schief else None
    for kv in kurven:
        R = kv["R"]
        i0_, j0_, i1_, j1_ = ix(Xs, R[0]), ix(Ys, R[1]), ix(Xs, R[2]), ix(Ys, R[3])
        pa_ = (ix(Xs, kv["A"][0]), ix(Ys, kv["A"][1]))
        pb_ = (ix(Xs, kv["B"][0]), ix(Ys, kv["B"][1]))
        if None in (i0_, j0_, i1_, j1_) + pa_ + pb_:
            return _nein("Bogen nicht auf Linien")
        ring_ = ([(i, j0_) for i in range(i0_, i1_)] + [(i1_, j) for j in range(j0_, j1_)]
                 + [(i, j1_) for i in range(i1_, i0_, -1)] + [(i0_, j) for j in range(j1_, j0_, -1)])
        if pa_ not in ring_ or pb_ not in ring_:
            return _nein("Bogenende nicht auf R")
        n_r = len(ring_)
        ib, ia_ = ring_.index(pb_), ring_.index(pa_)
        wege_ = []
        for schritt in (1, -1):
            weg = [ring_[ib]]
            q = ib
            while q != ia_:
                q = (q + schritt) % n_r
                weg.append(ring_[q])
            wege_.append(weg)

        def drin(weg):
            for g1, g2 in zip(weg, weg[1:]):
                m_ = (0.5 * (Xs[g1[0]] + Xs[g2[0]]), 0.5 * (Ys[g1[1]] + Ys[g2[1]]))
                if not _innen(m_, umriss) or any(
                        _innen(m_, [loc(p) for p in loecher[r - 1].pts]) for r, _pl in eckig):
                    return False
            return True
        gut_ = [w for w in wege_ if drin(w)]
        if len(gut_) != 1:
            return _nein("Weg um Bogen unklar")
        pfad = []
        for g1, g2 in zip(gut_[0], gut_[0][1:]):
            if g1[1] == g2[1]:
                pfad.append((("h", min(g1[0], g2[0]), g1[1]), g2[0] < g1[0]))
            else:
                pfad.append((("v", g1[0], min(g1[1], g2[1])), g2[1] < g1[1]))
        kv["pfad"] = pfad
        kv["zellen_R"] = (i0_, j0_, i1_, j1_)
    if (len(Xs) - 1) * (len(Ys) - 1) > MAX_ZELLEN:
        return _nein("zu viele Zellen")
    # Zellen
    zellen = set()
    for i in range(len(Xs) - 1):
        for j in range(len(Ys) - 1):
            c = (0.5 * (Xs[i] + Xs[i + 1]), 0.5 * (Ys[j] + Ys[j + 1]))
            if not _innen(c, umriss):
                continue
            if any(kv["zellen_R"][0] <= i < kv["zellen_R"][2]
                   and kv["zellen_R"][1] <= j < kv["zellen_R"][3] for kv in kurven):
                continue
            if any(_innen(c, pl) for _r, pl in eckig):
                continue
            if any(h["box"][0] < c[0] < h["box"][2] and h["box"][1] < c[1] < h["box"][3]
                   for h in rund):
                continue
            zellen.add((i, j))
    if not zellen:
        return None
    # Raender: Strecken der Zellen, die auf CAD-Kanten liegen
    gerade_teile = [(r, i, t) for r, u in enumerate(umlaeufe)
                    if r == 0 or any(r == e[0] for e in eckig)
                    for i, t in enumerate(u.teile) if achse(t) is not None]

    def auf_rand(p, q):
        """(Umlauf, Teil, t_p, t_q) der CAD-Kante, auf der die Strecke p-q
        liegt, oder None."""
        for r, i, t in gerade_teile:
            a, b = loc(t[3][0]), loc(t[3][-1])
            d = _sub(b, a)
            L2 = d[0] * d[0] + d[1] * d[1]
            ok = True
            fs = []
            for z in (p, q):
                w = _sub(z, a)
                f = (w[0] * d[0] + w[1] * d[1]) / L2
                abst = abs(d[0] * w[1] - d[1] * w[0]) / math.sqrt(L2)
                fe = 1e-9 + rand_tol / math.sqrt(L2)
                if abst > rand_tol or f < -fe or f > 1 + fe:
                    ok = False
                    break
                # an den Enden (Schraege, Luecken am Stoss): auf den Stoss
                if abs(f) * math.sqrt(L2) <= rand_tol:
                    f = 0.0
                elif abs(1.0 - f) * math.sqrt(L2) <= rand_tol:
                    f = 1.0
                fs.append(min(1.0, max(0.0, f)))
            if ok:
                t0, t1 = t[1], t[2]
                return (r, i, t0 + (t1 - t0) * fs[0], t0 + (t1 - t0) * fs[1])
        return None
    rand = {}
    pflicht = []

    def teil_param(r, i, t_):
        """Teilpunkt auf einer CAD-Kante: Stoss -> nichts; feste Kante ->
        muss ein Knoten sein; freie Kante -> Pflichtpunkt."""
        o, t0, t1, _p = umlaeufe[r].teile[i]
        span = abs(t1 - t0) or 1.0
        if abs(t_ - t0) <= 1e-9 * span:
            return t0
        if abs(t_ - t1) <= 1e-9 * span:
            return t1
        params = _knoten(o["rec"])
        if params:
            best = min(params, key=lambda x: abs(x - t_))
            if abs(best - t_) > 1e-6 * span:
                raise RasterError("Linie trifft feste Kante zwischen Knoten")
            pflicht.append((r, i, best))        # Stueckgrenze (Knoten da)
            return best
        pflicht.append((r, i, t_))
        return t_
    # alle Rasterstrecken, nicht nur die der Zellen: auch die Seiten der
    # Rechtecke um Loecher koennen auf dem Umriss liegen (Loch nah am Rand)
    strecken = [(("h", i, j), (Xs[i], Ys[j]), (Xs[i + 1], Ys[j]))
                for i in range(len(Xs) - 1) for j in range(len(Ys))]
    strecken += [(("v", i, j), (Xs[i], Ys[j]), (Xs[i], Ys[j + 1]))
                 for i in range(len(Xs)) for j in range(len(Ys) - 1)]
    # Linien aus Ecken (und von Nachbarn) sind echt; Rechtecke und Baender
    # um Loecher nicht -- ihre Punkte am Rand gibt _weiterfuehren nicht als
    # Linien an die Nachbarn weiter (sonst vervielfachen sich die Linien)
    echt_x = {round(v, 9) for v, e in X.items() if e}
    echt_y = {round(v, 9) for v, e in Y.items() if e}
    schwach = set()
    try:
        for name, p, q in strecken:
            hit = auf_rand(p, q)
            if hit is not None:
                r, it, tp, tq = hit
                vorher = len(pflicht)
                ta_ = teil_param(r, it, tp)
                if (round(p[0], 9) not in echt_x) if name[0] == "h" else (round(p[1], 9) not in echt_y):
                    schwach.update(pflicht[vorher:])
                vorher = len(pflicht)
                tb_ = teil_param(r, it, tq)
                if (round(q[0], 9) not in echt_x) if name[0] == "h" else (round(q[1], 9) not in echt_y):
                    schwach.update(pflicht[vorher:])
                rand[name] = (r, it, ta_, tb_)
    except RasterError:
        return _nein("Linie trifft feste Kante zwischen Knoten")
    # Ring um runde Loecher: Lochpunkte in Richtung der Rechteckecken
    for h in rund:
        l = umlaeufe[h["r"]]
        b = h["box"]
        mitte = (0.5 * (h["bb"][0] + h["bb"][2]), 0.5 * (h["bb"][1] + h["bb"][3]))
        ziele = [(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])]
        cands = []
        for i, t in enumerate(l.teile):
            params = _knoten(t[0]["rec"])
            if params:
                lo, hi = min(t[1], t[2]), max(t[1], t[2])
                ts = [x for x in params if lo - 1e-12 <= x <= hi + 1e-12]
            else:
                ts = [t[1] + (t[2] - t[1]) * j / float(PROBEN) for j in range(PROBEN)]
            for x in ts:
                cands.append((i, x))
        lt = []
        for z in ziele:
            wz = math.atan2(z[1] - mitte[1], z[0] - mitte[0])

            def abw(c):
                p_ = loc(l.uv(c[0], c[1]))
                w = math.atan2(p_[1] - mitte[1], p_[0] - mitte[0])
                return abs((w - wz + math.pi) % (2 * math.pi) - math.pi)
            ci, ct = min(cands, key=abw)
            ci, ct, stoss = _schnapp(l, ci, ct, 1e-9 * groesse)
            if not stoss:
                pflicht.append((h["r"], ci, ct))
            lt.append((ci, ct, stoss))
        if len({(i, round(t, 12)) for i, t, _s in lt}) != 4:
            return _nein("Lochpunkte doppelt")
        h["punkte"] = lt
        h["spalten"] = (Xs.index(b[0]), Xs.index(b[2]))
        h["zeilen"] = (Ys.index(b[1]), Ys.index(b[3]))
    return {"art": "kreuz", "umlaeufe": umlaeufe, "teil": {}, "groesse": groesse,
            "X": Xs, "Y": Ys, "zellen": sorted(zellen), "rand": rand,
            "rund": rund, "pflicht": pflicht, "kurven": kurven, "schwach": schwach,
            "rahmen": (o0, ex, ey)}


#: Ab 1.48.1: Ebene ohne Fenster, deren Boegen im Umriss nur Ecken sind
#: (Rechtecke um die Boegen hoechstens dieser Anteil der Flaeche): das
#: Kreuzraster mit Boegen vor dem Fluss-Layout. Seine Linien laufen ueber
#: die Kanten in die Nachbarebenen weiter (`_weiterfuehren`), die Seiten
#: gegenueber haben dieselben Zahlen. GEMESSEN (Testmodell G,
#: 11.10.2026): L-foermige Deckflaeche mit einer Ecke R5 -- im Fluss-Layout
#: drei Felder, deren Gegenseiten die Nachbarn verschieden geteilt hatten
#: (4 gegen 14 Abschnitte), frei vernetzt mit Dreiecken; 1.48.0 h hatte dort
#: das Kreuzraster mit geraden Reihen.
KREUZ_BOGEN_ANTEIL = 0.15


#: Ab 1.49: Ein Bogen im Umriss, der sich kaum dreht (Fase -- z. B. der
#: Schnitt einer Zahnflanke mit dem Kegel einer Fase am Raendel), bekommt
#: nur einen Abschnitt; das freie Feld um ihn im Kreuzraster hat dann drei
#: Punkte und wird zu Dreiecken. Dreht sich ein Bogen um weniger als so viele
#: Grad, geht die Ebene zuerst an das Fluss-Layout; scheitert es oder hat es
#: im Probelauf Dreiecke (`_fase_schlecht`), bleibt das Kreuzraster.
#: GEMESSEN (12.10.2026): Knopf der Kundenmodell -- 72 Zahnflanken im Kreuzraster je
#: 18 Polygone mit 4 Dreiecken, im Fluss-Layout je 10 Quads; sonst an den 14
#: Teilen keine Ebene betroffen (die Ecken R der Lasche Teil f0372 drehen
#: sich um 90 Grad und bleiben im Kreuzraster: 26 Quads statt 42 im
#: Fluss-Layout). Testmodell E: Schlitze im Lager im Fluss-Layout mit ebenso
#: vielen Dreiecken -> Kreuzraster wie 1.48.3. 0 = aus.
FASE_GRAD = 10.0


def _fase_schlecht(k) -> bool:
    """Fluss-Layout wegen einer Fase (statt Kreuzraster) hat im Probelauf
    Dreiecke -- dann lieber das Kreuzraster wie bis 1.48.3. GEMESSEN
    (12.10.2026, Testmodell E, Schlitze im Lager f2537 bis f2544): im
    Fluss-Layout ebenso viele Dreiecke wie im Kreuzraster (14 je Lager),
    aber die Lagerflaeche daneben 416 -> 526 Polygone."""
    st = k.get("raster_stat")
    return bool(st and st[1] > 0)


def _fasen(lay) -> bool:
    """Hat das Kreuzraster `lay` einen Bogen, der sich um weniger als
    FASE_GRAD dreht?"""
    if FASE_GRAD <= 0:
        return False
    for kv in lay.get("kurven") or ():
        pts = kv.get("pts") or ()
        d = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:])
             if math.hypot(b[0] - a[0], b[1] - a[1]) > 1e-12]
        if not d:
            continue
        drehung = 0.0
        for d1, d2 in zip(d, d[1:]):
            drehung += _knick(d1, d2)
        if abs(drehung) < FASE_GRAD:
            return True
    return False


def _bogen_anteil(lay) -> float:
    """Anteil der Rechtecke um Boegen im Umriss an der Flaeche eines
    Kreuzrasters (0 ohne Boegen)."""
    Xs, Ys = lay["X"], lay["Y"]

    def fl(i0, j0, i1, j1):
        return abs((Xs[i1] - Xs[i0]) * (Ys[j1] - Ys[j0]))
    a_z = sum(fl(i, j, i + 1, j + 1) for i, j in lay.get("zellen") or ())
    a_b = sum(fl(*kv["zellen_R"]) for kv in lay.get("kurven") or () if kv.get("zellen_R"))
    return a_b / max(a_z + a_b, 1e-30)


def layout(k, fluss=True) -> Optional[dict]:
    """Aufteilung einer Ebene (aus step2.ebene.candidate) oder None.
    Ergebnis: {"art", "umlaeufe", "teil": {Rand: [(Teil, t, Stoss)] x 4}}.
    `fluss` False: ohne Fluss-Layout (Probelauf in `prepare` hat es
    abgelehnt)."""
    from . import ebene_fluss as _fl
    # Ab 1.48.1: Ebenen mit einem Fenster (Loch aus Geraden und Boegen)
    # gleich ans Fluss-Layout -- das Kreuzraster baut zwischen dem Fenster und
    # seinem Rechteck ab (Faecher an den Ecken), das Fluss-Layout legt einen
    # vollen Ring Quads parallel zum Fenster. GESEHEN an Testmodell G
    # (Tasche mit R5, 11.10.2026). Der Umriss ist der groesste Rand, nicht
    # unbedingt der erste (Testmodell G: das Fenster kam zuerst).
    fenster = False
    if fluss and _fl.FLUSS and _fl.FENSTER_KASTEN and len(k["loops"]) > 1:
        roh = [abs(_flaeche([p for o in occs for p in _stueck_pts(o)[:-1]])) for occs in k["loops"]]
        ia = max(range(len(roh)), key=lambda i: roh[i])
        fenster = any(
            {o["rec"].get("kind") for o in occs if o.get("rec") is not None} >= {"line", "circle"}
            for i, occs in enumerate(k["loops"]) if i != ia)
    kr = None
    if not fenster:
        try:
            kr = _kreuz_layout(k, boegen=False)
        except Exception:
            kr = None
    if kr is not None:
        return kr
    try:
        einfach = _einfach_layout(k)
    except Exception:
        einfach = None
    if einfach is not None:
        return einfach
    # Boegen im Umriss: Raster mit freien Feldern an den Boegen
    try:
        kb = _kreuz_layout(k)
    except Exception:
        kb = None
    fase = False
    if kb is not None and not fenster and _bogen_anteil(kb) <= KREUZ_BOGEN_ANTEIL:
        if fluss and _fasen(kb):
            # erst das Fluss-Layout; scheitert es oder hat es Dreiecke
            # (Probelauf, `_fase_schlecht`), bleibt das Kreuzraster
            fase = True
            GRUENDE["Fluss statt Kreuz (Fase)"] = GRUENDE.get(
                "Fluss statt Kreuz (Fase)", 0) + 1
        else:
            GRUENDE["Kreuz statt Fluss (Boegen nur Ecken)"] = GRUENDE.get(
                "Kreuz statt Fluss (Boegen nur Ecken)", 0) + 1
            return kb
    # Ab 1.48.1: Linien nach dem Kreuzfeld (step2.ebene_fluss) -- Reihen
    # parallel zu allen Raendern, auch schraeg, mit Boegen und Fenstern
    if fluss and _fl.FLUSS:
        try:
            fl = _fl.layout(k)
        except Exception:
            fl = None
        if fl is not None:
            # Ab 1.66: schmale Flaechen (Baender) statt im Fluss-Layout als
            # ein Viereck von Ende zu Ende: die Seiten bekommen ueber
            # patch.solve gleich viele Abschnitte, das Raster ist eine Leiter
            # (das Fluss-Layout gab Ringe Reihe fuer Reihe, Polsaeulen und
            # Faecher; Kundenmodell). Nur hier: Flaechen ohne Fluss-Layout
            # gehen an step2.streifen oder frei (dort step2.band).
            if BAND_LAYOUT and _ist_band(k):
                try:
                    bl = _band_layout(k)
                except Exception:
                    bl = None
                if bl is not None:
                    GRUENDE["Band"] = GRUENDE.get("Band", 0) + 1
                    return bl
            if fase:
                fl["fase"] = True
            return fl
    return kb


#: Baender gehen nur am Fluss-Layout vorbei, wenn ihre groesste Breite
#: hoechstens BAND_SCHLANK x Laenge ist. Breitere Platten mit Schlitz
#: bleiben im Fluss-Layout (GEMESSEN Kundenmodell, 0,23: als Band ein
#: Faecher mit Polen der Valenz 16). Kundenmodell: Schluesselloch-Steg
#: f0288 0,06, S-Steg f0011 0,20.
BAND_SCHLANK = 0.21
#: ... und ihre mittlere Breite hoechstens BAND_BREIT x Ausdehnung (Kundenmodell
#: Proto 7 f0123, f0172, f0250: Platten mit Schlitz, 0,2; Proto 0 f0288
#: 0,04).
BAND_BREIT = 0.15
#: Stichproben je gebogener Kante fuer den Band-Test.
BAND_PROBEN = 6


#: Ab 1.66: Baender als Viereck von Ende zu Ende (`_band_layout`).
BAND_LAYOUT = True
#: Spitzes Ende (beide Randstuecke an der Spitze laenger als
#: BAND_ENDE x Breite): zweite Ecke so weit (x Breite) von der Spitze.
BAND_ENDE = 1.5
BAND_SPITZE = 0.5
#: Umrisse mit hoechstens so vielen Kanten nicht (step2.streifen).
BAND_MIN_TEILE = 4
#: Als Viereck nur lange Baender (groesste Breite hoechstens so viel x Laenge).
BAND_LAYOUT_SCHLANK = 0.1


def _band_layout(k) -> Optional[dict]:
    """Ab 1.66: offenes Band (ein Umriss, step2.band) als Viereck: Ecken an
    den beiden Enden (Endkante oder Spitze). Rueckgabe wie `_einfach_layout`
    (art "viereck", "band": True) oder None."""
    from . import band as _bd
    if len(k["loops"]) != 1:
        return None
    aussen = _Umlauf(k["loops"][0], True)
    if len(aussen.teile) <= BAND_MIN_TEILE:
        # vier Kanten: schmale Streifen baut step2.streifen (Sprossen,
        # Mittellinie; GEMESSEN Kundenmodell: als Band-Viereck 0,1 ->
        # 15 mm2 > 3 Grad)
        return None
    groesse = _ausdehnung(k, [aussen])
    if groesse <= 0:
        return None
    tol = 0.02 * groesse
    # Stichproben mit (Teil, Parameter)
    pts, ref = [], []
    for i, (o, t0, t1, _p) in enumerate(aussen.teile):
        n = 1 if (o.get("rec") or {}).get("kind") == "line" else BAND_PROBEN
        q = _stueck_pts(o, t0, t1, n)
        for j in range(n):
            pts.append(q[j])
            ref.append((i, t0 + (t1 - t0) * j / float(n)))
    loop = list(range(len(pts)))
    xy, loops = _bd._vorbereiten(pts, [loop])
    if loops[0] != loop:
        return None                       # Umlauf schon gegen den Uhrzeigersinn
    _A, _B, _ring, breite, L_, w_max = _bd._breite(xy, loops, mit_max=True)
    if w_max > BAND_LAYOUT_SCHLANK * L_:
        # kurze Baender (Uebergaenge in Rundungen) baut step2.streifen mit
        # Sprossen (GEMESSEN Kundenmodell: als Band-Viereck 0,1 -> 15
        # mm2 > 3 Grad)
        return None
    s1, s2 = _bd._spitzen(xy, loop)
    n = len(loop)

    def d(a, b):
        return math.hypot(xy[a][0] - xy[b][0], xy[a][1] - xy[b][1])

    def strecke(a, f):
        """Teilpunkt bei Anteil f auf dem Randstueck von Stichprobe a zur
        naechsten."""
        ia, ta = ref[a]
        ib, tb = ref[(a + 1) % n]
        if ib != ia:
            tb = aussen.teile[ia][2]
        return _schnapp(aussen, ia, ta + (tb - ta) * f, tol)
    ecken = []
    for s in (s1, s2):
        vor, nach = (s - 1) % n, (s + 1) % n
        dv, dn = d(s, vor), d(s, nach)
        spitze = strecke(s, 0.0)
        andere = vor if dv <= dn else nach
        schritt = -1 if andere == vor else 1
        kand = []
        if min(dv, dn) > BAND_ENDE * breite:
            # spitzes Ende: zweite Ecke kurz neben der Spitze, auf der
            # kuerzeren Seite
            f = min(0.5, BAND_SPITZE * breite / max(min(dv, dn), 1e-12))
            kand.append(strecke(s, f) if andere == nach else strecke(vor, 1.0 - f))
        # sonst die Endkante; schnappt der Punkt auf die Spitze (Knoten einer
        # festen Kante), die naechste Stichprobe
        kand += [strecke((s + schritt * q) % n, 0.0) for q in range(1, 2 * BAND_PROBEN + 1)]
        zweite = next((c for c in kand if (c[0], round(c[1], 12)) !=
                       (spitze[0], round(spitze[1], 12))), None)
        if zweite is None:
            return None
        ecken += [spitze, zweite]

    def lage(tp):
        i, t, _s = tp
        o_, t0, t1, _p = aussen.teile[i]
        span = (t1 - t0) or 1.0
        return i + max(0.0, min(1.0, (t - t0) / span))
    ecken = sorted(ecken, key=lage)
    if len({(i, round(t, 12)) for i, t, _s in ecken}) != 4:
        return None
    return {"art": "viereck", "umlaeufe": [aussen], "teil": {0: ecken},
            "groesse": groesse, "band": True}


def _ist_band(k) -> bool:
    from . import band as _bd
    from . import ebene as _e
    if not (_bd.BAND and _e.BAND) or len(k["loops"]) not in (1, 2):
        return False
    if "_band" in k:
        return k["_band"]
    try:
        pts: list = []
        loops = []
        for occs in k["loops"]:
            l = []
            for o in occs:
                gerade = (o.get("rec") or {}).get("kind") == "line"
                for p in _stueck_pts(o, n=1 if gerade else BAND_PROBEN)[:-1]:
                    l.append(len(pts))
                    pts.append(p)
            loops.append(l)
        erg = bool(_bd.ist_band(pts, loops, schlank=BAND_SCHLANK, breit=BAND_BREIT))
    except Exception:
        erg = False
    k["_band"] = erg
    return erg


def _einfach_layout(k) -> Optional[dict]:
    """Viereck, Scheibe, Ring (hoechstens ein Loch)."""
    loops = k["loops"]
    if len(loops) > 2:
        return None
    # aussen = groesste Flaeche (in u, v)
    roh = []
    for occs in loops:
        pts = [p for o in occs for p in _stueck_pts(o)[:-1]]
        roh.append(abs(_flaeche(pts)))
    ia = max(range(len(loops)), key=lambda i: roh[i])
    aussen = _Umlauf(loops[ia], True)
    loecher = [_Umlauf(l, False) for i, l in enumerate(loops) if i != ia]
    groesse = _ausdehnung(k, [aussen] + loecher)
    if groesse <= 0:
        return None
    tol = 0.02 * groesse
    ecken = aussen.ecken()
    if any(w < 0 for _i, w in ecken):
        return None                         # einspringende Ecke (L, U ...)
    teil = {}
    if len(ecken) == 4:
        teil[0] = [(i, aussen.teile[i][1], True) for i, _w in ecken]
        art = "viereck"
    elif len(ecken) in (2, 3):
        # zwei oder drei Ecken (Halbkreis, Langloch-Ende, Dreieck mit
        # Bogen): fehlende Ecken auf dem laengsten Weg zwischen zwei Ecken
        # gleichmaessig verteilt -- wie man einen Halbkreis von Hand als
        # Viereck aufteilt (Sehne gegen das mittlere Bogendrittel)
        U = sum(aussen.laengen)
        pos = []
        for i, _w in ecken:
            pos.append(sum(aussen.laengen[:i]))
        wege = [((pos[(j + 1) % len(pos)] - pos[j]) % U or U, j) for j in range(len(pos))]
        L_, j_ = max(wege)
        fehlt = 4 - len(ecken)
        neu_s = [pos[j_] + L_ * q / float(fehlt + 1) for q in range(1, fehlt + 1)]
        punkte_ = [(pos[j], (i, aussen.teile[i][1], True)) for j, (i, _w) in enumerate(ecken)]
        for s_ in neu_s:
            punkte_.append((s_ % U, _schnapp(aussen, *aussen.punkt_bei(s_), tol)))
        punkte_.sort(key=lambda x: x[0])
        teil[0] = [x[1] for x in punkte_]
        if len({(i, round(t, 12)) for i, t, _s in teil[0]}) != 4:
            return None
        art = "viereck"
    elif not ecken:
        # glatter Umriss: Viertel der Bogenlaenge, Start bei kleinstem u
        U = sum(aussen.laengen)
        s0 = 0.0
        best = None
        acc = 0.0
        for i, t in enumerate(aussen.teile):
            for j, p in enumerate(t[3][:-1]):
                if best is None or p[0] < best[0]:
                    best = (p[0], acc + aussen.laengen[i] * j / float(len(t[3]) - 1))
            acc += aussen.laengen[i]
        s0 = best[1] if best else 0.0
        teil[0] = [_schnapp(aussen, *aussen.punkt_bei(s0 + U * q / 4.0), tol)
                   for q in range(4)]
        art = "scheibe"
    else:
        return None
    if loecher:
        if len(loecher) != 1:
            return None
        loch = loecher[0]
        lecken = loch.ecken()
        ziel = [aussen.uv(i, t) for i, t, _s in teil[0]]
        mitte = (sum(p[0] for p in loch.pts) / len(loch.pts),
                 sum(p[1] for p in loch.pts) / len(loch.pts))
        if len(lecken) == 4 and all(w < 0 for _i, w in lecken):
            # eckiges Loch: seine Ecken den aeusseren zuordnen (Drehung)
            kand = [(i, loch.teile[i][1], True) for i, _w in lecken]
        else:
            if lecken:
                return None
            kand = None
        # je aeusserer Ecke der Lochpunkt in ihrer Richtung (von der Mitte)
        lt = []
        for z in ziel:
            w_z = math.atan2(z[1] - mitte[1], z[0] - mitte[0])
            if kand is not None:
                cands = kand
            else:
                cands = [(i, t[1] + (t[2] - t[1]) * j / float(PROBEN), False)
                         for i, t in enumerate(loch.teile) for j in range(PROBEN)]
            def abw(c):
                p = loch.uv(c[0], c[1])
                w = math.atan2(p[1] - mitte[1], p[0] - mitte[0])
                return abs((w - w_z + math.pi) % (2 * math.pi) - math.pi)
            c = min(cands, key=abw)
            lt.append(_schnapp(loch, c[0], c[1], tol) if kand is None else c)
        # vier verschiedene Lochpunkte, im Winkel um die Lochmitte in
        # derselben Reihenfolge (gegen den Uhrzeigersinn) wie die Ecken
        if len({(i, round(t, 12)) for i, t, _s in lt}) != 4:
            return None
        w = [math.atan2(p[1] - mitte[1], p[0] - mitte[0])
             for p in (loch.uv(i, t) for i, t, _s in lt)]
        dreh = [(w[(j + 1) % 4] - w[j]) % (2 * math.pi) for j in range(4)]
        if abs(sum(dreh) - 2 * math.pi) > 1e-6 or min(dreh) <= 0:
            return None
        teil[1] = lt
        art = "ring" if art in ("viereck", "scheibe") else art
    elif art == "scheibe" and _flaeche(aussen.pts) <= 0:
        return None
    return {"art": art, "umlaeufe": [aussen] + loecher, "teil": teil,
            "groesse": groesse}


# ---------------------------------------------------------- Stuecke, Seiten
def _stuecke_einer_seite(umlauf, a, b):
    """Teile von Teilpunkt a bis b (in Umlaufrichtung) als Liste
    (occ, t_von, t_bis). Ein Teilpunkt auf einem Stoss ist (Teil, Anfang)."""
    ia, ta, _ = a
    ib, tb, _ = b
    n = len(umlauf.teile)
    out = []
    i, t = ia, ta
    for _schritt in range(n + 2):
        o, t0, t1, _p = umlauf.teile[i]
        if i == ib and _vor(t0, t, tb, t1) and (out or tb != t or n == 1):
            if tb != t:
                out.append((o, t, tb))
            return out
        if t1 != t:
            out.append((o, t, t1))
        i = (i + 1) % n
        t = umlauf.teile[i][1]
    raise RasterError("Seite nicht geschlossen")


def _vor(t0, t, tb, t1) -> bool:
    """Liegt tb in Laufrichtung (t0 -> t1) hinter t (oder auf t)?"""
    if t1 >= t0:
        return t <= tb <= t1
    return t1 <= tb <= t


_FEST_IDS: set = set()


def _fest(rec) -> bool:
    """Teilung steht schon (Raster der Nachbarn, Kreise) -- wie
    step2.ebene.prepare. Eine Gerade zwischen zwei Ebenen hat vorlaeufig
    nur ihre Endpunkte und ist frei."""
    return bool(rec.get("params")) and (id(rec) in _FEST_IDS or rec.get("clip")
                                        or rec.get("ebene_fest"))


def _knoten(rec):
    return rec.get("params") if _fest(rec) else None


def prepare(ebenen, deflection, angle, fest_ids=()) -> None:
    """Aufteilungen finden, Zahlen abstimmen, Teilungen der freien Kanten
    setzen. Ebenen, die passen, bekommen k["raster"]; ihre Kanten sind
    danach fest (`ebene_fest`) und werden von step2.ebene nicht mehr
    geteilt."""
    if not RASTER:
        return
    global _FEST_IDS
    _FEST_IDS = set(fest_ids)
    from . import patch as P
    lays = []
    for k in ebenen:
        if k.get("bad"):
            continue
        try:
            lay = layout(k)
        except Exception:
            lay = None
        if lay is not None:
            lays.append((k, lay))
    if not lays:
        return
    _weiterfuehren(lays)
    # Teilungen vor dem Abstimmen (fuer einen zweiten Durchgang ohne die
    # Fluss-Layouts, die der Probelauf ablehnt)
    vorher: Dict[int, tuple] = {}
    for k in ebenen:
        for occs in k.get("loops") or ():
            for o in occs:
                rec = o.get("rec")
                if rec is not None and id(rec) not in vorher:
                    vorher[id(rec)] = (rec, list(rec["params"]) if rec.get("params") is not None
                                       else None, rec.get("ebene_fest"))
    fest_vorher = set(_FEST_IDS)
    for _durchgang in range(3):
        alle = list(lays)
        for _runde in range(4):
            ok = _abstimmen(lays, deflection, angle, P)
            if ok is True:
                break
            lays = [x for x in lays if id(x[0]) not in ok]
            if not lays:
                return
        # Probelauf: Ebenen, deren Raster sich nicht bauen laesst, gehen
        # jetzt schon an step2.ebene (das braucht sein prepare -- spaeter
        # waere es zu spaet und die Ebene bliebe BRepMesh)
        weg = set()
        for k, lay in lays:
            if not k.get("raster"):
                continue
            try:
                build(k, deflection)
            except Exception as exc:
                k.pop("raster", None)
                g_ = "Probelauf: %s" % str(exc)[:40]
                GRUENDE[g_] = GRUENDE.get(g_, 0) + 1
                continue
            if FLUSS_PRUEFEN and lay.get("art") == "fluss" and _fluss_schlecht(k):
                weg.add(id(k))
            elif lay.get("fase") and _fase_schlecht(k):
                GRUENDE["Fase: Fluss mit Dreiecken, Kreuz bleibt"] = GRUENDE.get(
                    "Fase: Fluss mit Dreiecken, Kreuz bleibt", 0) + 1
                weg.add(id(k))
        if not weg or _durchgang == 2:
            return
        # Ab 1.48.1: Fluss-Layouts, die vor allem frei vernetzt werden oder
        # viele Dreiecke haben, ablehnen -- alles zurueck, diese Ebenen wie
        # vor 1.48.1 (Kreuzraster mit Boegen oder step2.ebene), neu abstimmen
        GRUENDE["Fluss abgelehnt (Probelauf)"] = GRUENDE.get(
            "Fluss abgelehnt (Probelauf)", 0) + len(weg)
        for rec, params, fest_ in vorher.values():
            if params is None:
                rec.pop("params", None)
            else:
                rec["params"] = list(params)
            if fest_ is None:
                rec.pop("ebene_fest", None)
            else:
                rec["ebene_fest"] = fest_
        _FEST_IDS = set(fest_vorher)
        lays = []
        for k, lay in alle:
            for schl in ("raster", "raster_stat", "raster_frei", "variante"):
                k.pop(schl, None)
            if id(k) in weg:
                try:
                    lay = layout(k, fluss=False)
                except Exception:
                    lay = None
            if lay is not None:
                lays.append((k, lay))
        if not lays:
            return
        _weiterfuehren(lays)


#: Ab 1.48.1: Fluss-Layout im Probelauf pruefen. Abgelehnt, wenn mehr als
#: FLUSS_FREI_ANTEIL der Polygone aus frei vernetzten Feldern kommen oder
#: mehr als FLUSS_DREIECKE_ANTEIL Dreiecke sind (und mehr als
#: FLUSS_DREIECKE_MIN). GEMESSEN (Kundenteil Kundenmodell, 11.10.2026): schmale
#: Ringe und Baender, deren Gegenseiten die Nachbarn verschieden geteilt
#: hatten (46 gegen 78 Abschnitte), wurden ein freies Feld -- 263 Polygone
#: und 34 Dreiecke statt 109 und 0 mit step2.ebene; ein schmales Band gab
#: einer Geraden von 2,6 mm 20 Abschnitte, der getrimmte Zylinder daneben
#: fiel an BRepMesh.
FLUSS_PRUEFEN = True
FLUSS_FREI_ANTEIL = 0.5
FLUSS_DREIECKE_ANTEIL = 0.08
FLUSS_DREIECKE_MIN = 4


#: Ab 1.50: ... oder wenn mehr als FLUSS_SPLITTER_ANTEIL der Polygone (und
#: mehr als FLUSS_SPLITTER_MIN) eine Ecke unter SPLITTER_GRAD haben -- viele
#: Linien, die in eine spitze Ecke zusammenlaufen. GEMESSEN (Kundenmodell,
#: 12.10.2026, Polygone / Dreiecke Fluss -> frei): Innenseite der Kuppel
#: (Teil, gewoelbte Ebene 158) 23 Splitter, 163 / 3 -> 94 / 1; Ebene
#: 168 daneben 17, 127 / 1 -> 79 / 0. Mit wenigen Splittern ist der Fluss
#: besser: Proto 0 Ebene 55 (8 Splitter) 68 / 1 -> 60 / 7, Proto 7 Ebenen
#: 213 und 386 (je 8) 34 / 2 -> 48 / 9 und 51 / 12.
FLUSS_SPLITTER_ANTEIL = 0.1
FLUSS_SPLITTER_MIN = 12
SPLITTER_GRAD = 12.0


def _splitter(polys, xy) -> int:
    """Polygone mit einer Ecke unter SPLITTER_GRAD."""
    zahl = 0
    grenze = math.cos(math.radians(SPLITTER_GRAD))
    for p in polys:
        n = len(p)
        for i in range(n):
            a, b, c = xy[p[i - 1]], xy[p[i]], xy[p[(i + 1) % n]]
            u = (a[0] - b[0], a[1] - b[1])
            v = (c[0] - b[0], c[1] - b[1])
            lu, lv = math.hypot(*u), math.hypot(*v)
            if lu > 0 and lv > 0 and (u[0] * v[0] + u[1] * v[1]) / (lu * lv) > grenze:
                zahl += 1
                break
    return zahl


def _fluss_schlecht(k) -> bool:
    st = k.get("raster_stat")
    if not st or not st[0]:
        return False
    n, d, f = st[:3]
    sp = st[3] if len(st) > 3 else 0
    return f > FLUSS_FREI_ANTEIL * n or (d > FLUSS_DREIECKE_MIN and d > FLUSS_DREIECKE_ANTEIL * n) \
        or (sp > FLUSS_SPLITTER_MIN and sp > FLUSS_SPLITTER_ANTEIL * n)


#: Linien ueber Kanten zur Nachbarebene weiterfuehren (Runden)
WEITER = 4
#: ... aber nicht naeher als WEITER_NAH x Ausdehnung an eine eigene Linie
WEITER_NAH = 0.03
#: ... auch Linien der Rechtecke um Loecher (virtuelle Linien)
WEITER_VIRTUELL = True
#: ... und Linien der Fluss-Layouts (ab 1.48.1, aus). GEMESSEN (SubD 0,05,
#: 11.10.2026; Polygone / Dreiecke aus -> an): Bogenplatte 1442 / 22 ->
#: 1516 / 44, Kappe 1064 / 2 -> 1068 / 6, Testmodell G 953 / 6 ->
#: 1022 / 4 -- die zusaetzlichen Linien enden in den Nachbarn in Faechern.
FLUSS_WEITER = False


def _weiterfuehren(lays) -> None:
    """Kreuzraster neu aufteilen, bis die Linien aller Ebenen an ihren
    gemeinsamen Kanten zusammenpassen (oder WEITER Runden um sind). Eine
    Ebene, deren neue Aufteilung nicht geht (zu viele Zellen ...), behaelt
    die alte."""
    # Massstab fuer "zu nah": die groesste Ebene im Verbund (ueber gemeinsame
    # Kanten) -- sonst nimmt eine kleine Stirnflaeche jede Linie auf und
    # reicht sie als eigene weiter (schmale Streifen)
    eltern = list(range(len(lays)))

    def wurzel(i):
        while eltern[i] != i:
            eltern[i] = eltern[eltern[i]]
            i = eltern[i]
        return i
    erster: Dict[int, int] = {}
    for nr, (k, lay) in enumerate(lays):
        for u in lay["umlaeufe"]:
            for t in u.teile:
                rid = id(t[0]["rec"])
                if rid in erster:
                    eltern[wurzel(nr)] = wurzel(erster[rid])
                else:
                    erster[rid] = nr
    gross: Dict[int, float] = {}
    for nr, (k, lay) in enumerate(lays):
        w = wurzel(nr)
        gross[w] = max(gross.get(w, 0.0), lay["groesse"])
    for _runde in range(WEITER):
        punkte: Dict[int, Dict[int, set]] = {}
        for k, lay in lays:
            schwach_ = lay.get("schwach", ())
            for r, i, t in lay.get("pflicht", ()):
                if not WEITER_VIRTUELL and (r, i, t) in schwach_:
                    continue
                rec = lay["umlaeufe"][r].teile[i][0]["rec"]
                punkte.setdefault(id(rec), {}).setdefault(id(k), set()).add(round(t, 12))
            # Linien eines Fluss-Layouts (step2.ebene_fluss) im Kreuzraster
            # der Nachbarebene weiterfuehren (FLUSS_WEITER, aus: siehe dort).
            # GESEHEN (Testmodell G, 11.10.2026): ohne teilt der Fluss die
            # gemeinsame Kante an seinen Linien, das Kreuzraster gegenueber
            # gleichmaessig -- die Reihen der Nachbarebene laufen schraeg.
            if FLUSS_WEITER and lay.get("art") == "fluss":
                for r, pts_ in (lay.get("teil") or {}).items():
                    for i, t, stoss in pts_:
                        if stoss:
                            continue
                        rec = lay["umlaeufe"][r].teile[i][0]["rec"]
                        punkte.setdefault(id(rec), {}).setdefault(id(k), set()).add(round(t, 12))
        neu = False
        for nr, (k, lay) in enumerate(lays):
            if lay["art"] != "kreuz":
                continue
            eigene = {id(t[0]["rec"]) for u in lay["umlaeufe"] for t in u.teile}
            fremd = {}
            for rid in eigene:
                for kid, ts in punkte.get(rid, {}).items():
                    if kid != id(k):
                        fremd.setdefault(rid, set()).update(ts)
            if fremd == lay.get("fremd", {}):
                continue
            try:
                lay2 = _kreuz_layout(k, fremd, WEITER_NAH * gross[wurzel(nr)])
            except Exception:
                lay2 = None
            if lay2 is None:
                continue
            lay2["fremd"] = fremd
            lays[nr] = (k, lay2)
            if (lay2["X"], lay2["Y"]) != (lay["X"], lay["Y"]):
                neu = True
        if not neu:
            return


#: Ab 1.48.1: Im Fluss-Layout (step2.ebene_fluss) waechst die Zellgroesse
#: von den festen Kanten (Kreise, Fenster, Nachbarraster) nach innen um
#: diesen Anteil des Abstands, bis GROESSE x Ausdehnung -- wie ein Modeller
#: die Dichte von einem Loch nach aussen abbaut. Vorher galt fuer alle
#: freien Kanten eine Groesse (ein Viertel der Ebene): Felder zwischen
#: einem Fenster (11 Abschnitte je Seite) und einer freien Kante (2)
#: liessen sich nur frei vernetzen. GESEHEN an der Kappe (11.10.2026).
FLUSS_GRADIENT = 1.0


def _groessen_fluss(k, lay):
    """Groessenfeld h(u, v) einer Fluss-Ebene aus den festen Knoten ihrer
    Raender (Abstand zum Nachbarknoten), oder None."""
    from . import ebene as E
    pts, ls = [], []
    for occs in k["loops"]:
        for o in occs:
            rec = o.get("rec")
            if rec is None:
                continue
            ps = _knoten(rec)
            if not ps or len(ps) < 2:
                continue
            uv = []
            for t in ps:
                q = o["c2"].Value(t)
                uv.append((q.X(), q.Y()))
            for i in range(len(uv)):
                d = [_len(_sub(uv[j], uv[i])) for j in (i - 1, i + 1) if 0 <= j < len(uv)]
                d = [x for x in d if x > 0]
                if d:
                    pts.append(uv[i])
                    ls.append(min(d))
    if not pts:
        return None
    return E.groessenfeld(pts, ls, FLUSS_GRADIENT, _h_ziel(k, lay["groesse"]))


def _h_ziel(k, groesse) -> float:
    """Zielgroesse freier Abschnitte: GROESSE x Ausdehnung, an gewoelbten
    Ebenen (ab 1.50, step2.abwicklung) hoechstens k["h_max"]."""
    h = GROESSE * groesse
    if k.get("h_max") is not None:
        h = min(h, k["h_max"])
    return h


def _bedarf_fluss(hf, pts) -> int:
    """Abschnitte entlang einer Polylinie nach dem Groessenfeld."""
    n = 0.0
    for a, b in zip(pts, pts[1:]):
        L = _len(_sub(b, a))
        if L <= 0:
            continue
        h = hf(0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]))
        n += L / max(h, 1e-12)
    return max(1, int(math.ceil(n - 1e-6)))


def _abstimmen(lays, deflection, angle, P):
    """Ein Durchgang: Stuecke, Felder, solve. True oder Menge abgelehnter
    Ebenen (ids)."""
    # 1. Pflichtpunkte je Kante (Teilpunkte innerhalb einer Kante)
    pflicht: Dict[int, set] = {}
    recs: Dict[int, dict] = {}
    for k, lay in lays:
        for r, pts_ in lay["teil"].items():
            u = lay["umlaeufe"][r]
            for i, t, stoss in pts_:
                rec = u.teile[i][0]["rec"]
                recs[id(rec)] = rec
                if not stoss:
                    pflicht.setdefault(id(rec), set()).add(t)
        for r, i, t in lay.get("pflicht", ()):
            rec = lay["umlaeufe"][r].teile[i][0]["rec"]
            recs[id(rec)] = rec
            pflicht.setdefault(id(rec), set()).add(t)
    # Ab 1.48.1: Geraden von Rundungen (step2.grid Vorlauf): Punkte der
    # einen Seite auch auf der anderen (gleiches v), Stuecke beider Seiten
    # sind dieselbe Zahl (`alias`)
    streifen = []                           # (rec, Partner, Abbildung)
    paar_da = set()
    # alle Kanten der Ebenen (auch ohne Teilpunkte: eine Gerade ohne Linie
    # an ihr muss trotzdem dieselben Zahlen bekommen wie ihr Partner)
    for k, _lay in lays:
        for occs in k["loops"]:
            for o in occs:
                if o.get("rec") is not None and o["rec"].get("streifen"):
                    recs.setdefault(id(o["rec"]), o["rec"])
    for rid, rec in list(recs.items()):
        for rb, f in rec.get("streifen", ()):
            recs[id(rb)] = rb
            if (id(rec), id(rb)) not in paar_da:
                paar_da.add((id(rec), id(rb)))
                streifen.append((rec, rb, f))
            for rb2, f2 in rb.get("streifen", ()):
                if rb2 is rec and (id(rb), id(rec)) not in paar_da:
                    paar_da.add((id(rb), id(rec)))
                    streifen.append((rb, rec, f2))
    # Punkte aus step2.grid (Vorlauf ueber Rundungen, Stuetzpunkte an
    # Boegen) gelten fuer jede Kante
    for k, _lay in lays:
        for occs in k["loops"]:
            for o in occs:
                rec_ = o.get("rec")
                if rec_ is not None and rec_.get("pflicht_t"):
                    recs.setdefault(id(rec_), rec_)
                    for t in rec_["pflicht_t"]:
                        pflicht.setdefault(id(rec_), set()).add(t)
    for rec, _rb, _f in streifen:
        for t in rec.get("pflicht_t", ()):
            pflicht.setdefault(id(rec), set()).add(t)
    for _runde in range(3):
        neu_p = False
        for rec, rb, f in streifen:
            for t in list(pflicht.get(id(rec), ())):
                t2 = f(t)
                if t2 is None:
                    continue
                ziel = pflicht.setdefault(id(rb), set())
                tol = 1e-9 * (abs(rb["b"] - rb["a"]) or 1.0)
                if not any(abs(t2 - x) <= tol for x in ziel):
                    ziel.add(t2)
                    neu_p = True
        if not neu_p:
            break
    alias: Dict[Tuple[int, int], Tuple[int, int]] = {}
    partner_stuecke = []                    # (rec, rb, Zuordnung i -> i')
    # Reihenfolge der Kanten wie in den Ebenen (nicht nach id(): die haengt
    # von der Speicheradresse ab -- GEMESSEN 11.10.2026: dieselbe Bogenplatte
    # lief mal mit 1 241, mal mit 1 305 Polygonen)
    reihe: Dict[int, int] = {}
    for rid in recs:
        reihe.setdefault(rid, len(reihe))
    for rec, rb, f in streifen:
        if reihe[id(rec)] > reihe[id(rb)]:
            continue
        ga, gb = _grenzen(rec, pflicht), _grenzen(rb, pflicht)
        ab = [f(t) for t in ga]
        if len(ga) != len(gb) or len(ga) < 2 or any(x is None for x in ab):
            # Stuecke passen nicht zueinander (Punkt ausserhalb der Gegenseite,
            # z. B. Rundung mit schraegem Ende): beide Geraden bleiben, wie
            # die Rundung sie geteilt hat. GEMESSEN (Kundenteil, 11.10.2026):
            # sonst verschieden viele Knoten auf beiden Seiten, sechs
            # getrimmte Zylinder fielen auf BRepMesh zurueck.
            _FEST_IDS.update((id(rec), id(rb)))
            continue
        steigend = (ab[-1] - ab[0]) * (gb[-1] - gb[0]) > 0
        n_ = len(ga) - 1
        zuordnung = [(i, i if steigend else n_ - 1 - i) for i in range(n_)]
        for i, j in zuordnung:
            alias[(id(rb), j)] = (id(rec), i)
        partner_stuecke.append((rec, rb, zuordnung))
    # 2. Stuecke: je Kante Intervalle zwischen Pflichtpunkten
    stueck_id: Dict[Tuple[int, int], int] = {}
    stuecke = []                            # (rec, ta, tb)

    def stuecke_von(rec, t_von, t_bis):
        lo, hi = min(t_von, t_bis), max(t_von, t_bis)
        grenzen = _grenzen(rec, pflicht)
        # wie in _grenzen: Punkte naeher als 1e-9 der Kante sind einer
        eps = 2e-9 * (abs(rec["b"] - rec["a"]) or 1.0)
        out = []
        for a, b in zip(grenzen, grenzen[1:]):
            if a >= lo - eps and b <= hi + eps:
                # Nummer des Stuecks auf der Kante (ab 0, wie `alias`)
                key = (id(rec), len([g for g in grenzen if g < a + eps]) - 1)
                key_ = alias.get(key, key)
                if key_ not in stueck_id:
                    if key_ != key:
                        # Stueck der Partnerseite: unter der Kennung der
                        # ersten Seite fuehren
                        r1 = recs[key_[0]]
                        g1 = _grenzen(r1, pflicht)
                        stueck_id[key_] = len(stuecke)
                        stuecke.append((r1, g1[key_[1]], g1[key_[1] + 1]))
                    else:
                        stueck_id[key_] = len(stuecke)
                        stuecke.append((rec, a, b))
                out.append(stueck_id[key_])
        if t_bis < t_von:
            out.reverse()
        return out
    sehnen = []                             # (Ebene, Name, Laenge)
    uebergaenge = []                        # (Feld, dichte Seite, Gegenseite)
    patches = {}
    frei_p: Dict[int, list] = {}            # freie Felder: Kennungen am Rand
    band_loch: Dict[int, list] = {}         # Abbauring -> Lochviertel
    band_voll: Dict[int, int] = {}          # Abbauring -> eigenes BAND_VOLL
    hf_von: Dict[int, tuple] = {}           # Fluss-Ebene -> (Groessenfeld, Layout)
    felder = {}                             # Ebene -> [(patch-nr, Seiten mit Kennung)]
    for k, lay in lays:
        aussen = lay["umlaeufe"][0]
        sp = lay["teil"].get(0)

        def seite(umlauf, a, b):
            ids_ = []
            for o, t0, t1 in _stuecke_einer_seite(umlauf, a, b):
                recs[id(o["rec"])] = o["rec"]
                ids_ += [("s", x) for x in stuecke_von(o["rec"], t0, t1)]
            return ids_

        def sehne(name, laenge):
            sehnen.append((k, name, laenge))
            return [("c", len(sehnen) - 1)]
        if lay["art"] == "fluss":
            felder[id(k)] = []
            cache_fl: Dict[int, list] = {}
            if FLUSS_GRADIENT:
                try:
                    hf_von[id(k)] = (_groessen_fluss(k, lay), lay)
                except Exception:
                    pass

            def ch_fl(cid, lay=lay, cache_fl=cache_fl):
                if cid not in cache_fl:
                    pts_ = lay["sehnen_fl"][cid]
                    cache_fl[cid] = sehne(("fl", cid), sum(
                        _len(_sub(b_, a_)) for a_, b_ in zip(pts_, pts_[1:])))
                return cache_fl[cid]

            def ids_fl(e, lay=lay):
                if e[0] == "rand":
                    _w, ri, va, vb = e
                    return seite(lay["umlaeufe"][ri], lay["vtp"][va][1], lay["vtp"][vb][1])
                return ch_fl(e[1])
            for art_fl, daten in lay["felder_fl"]:
                nr = len(patches) + len(frei_p)
                if art_fl == "loch":
                    # Ring um ein Loch (Rechteck): wie im Kreuzraster -- die
                    # Rechteckseite gegenueber sich selbst, das Loch (fest)
                    # bestimmt die Reihen fuer den Abbau
                    s4 = [[x for e in side for x in ids_fl(e)] for side in daten]
                    patches[nr] = ([s4[0], s4[1], s4[0], s4[3]], (1, 1))
                    uebergaenge.append((nr, s4[2], s4[0]))
                    band_loch[nr] = s4[2]
                    band_voll[nr] = BAND_VOLL_FLUSS
                elif art_fl == "quad":
                    patches[nr] = ([[x for e in side for x in ids_fl(e)] for side in daten], (1, 1))
                else:
                    frei_p[nr] = [x for e in daten for x in ids_fl(e)]
                felder[id(k)].append(nr)
            continue
        if lay["art"] == "kreuz":
            eigene = _kreuz_felder(lay, seite, sehne, recs, stuecke_von)
            felder[id(k)] = []
            for s4 in eigene:
                nr = len(patches) + len(frei_p)
                if isinstance(s4, tuple) and s4[0] == "frei":
                    frei_p[nr] = s4[1]               # freies Feld (Bogen)
                    felder[id(k)].append(nr)
                    continue
                mins_ = (1, 1)
                if isinstance(s4, tuple) and s4[0] == "radial":
                    s4 = s4[1]
                    mins_ = (1, RING_REIHEN)
                elif isinstance(s4, tuple):         # Ring: (Seiten, dichte Seite[, Loch])
                    if len(s4) == 3:
                        s4, loch_ids, band_loch[nr] = s4
                    else:
                        s4, loch_ids = s4
                    uebergaenge.append((nr, loch_ids, s4[0]))
                patches[nr] = (s4, mins_)
                felder[id(k)].append(nr)
            continue
        A = [seite(aussen, sp[i], sp[(i + 1) % 4]) for i in range(4)]
        pa = [aussen.uv(i, t) for i, t, _s in sp]
        eigene = []
        if lay["art"] == "viereck":
            eigene.append([A[0], A[1], A[2], A[3]])
        elif lay["art"] == "scheibe":
            m = (sum(p[0] for p in pa) / 4.0, sum(p[1] for p in pa) / 4.0)
            q = [(m[0] + KERN * (p[0] - m[0]), m[1] + KERN * (p[1] - m[1]))
                 for p in pa]
            inn = [sehne(("inn", i), _len(_sub(q[(i + 1) % 4], q[i])))
                   for i in range(4)]
            eigene.append([inn[0], inn[1], inn[2], inn[3]])
            if _radial():
                # Halteschleife am Rand (radial, so dicht wie der Rand), dann
                # Abbau zum Kern (k x k Quads in der Mitte)
                w_ = INNEN * min(_len(_sub(pa[i], q[i])) for i in range(4))
                rad1 = [sehne(("rad1", i), w_) for i in range(4)]
                rad2 = [sehne(("rad2", i), _len(_sub(pa[i], q[i])) - w_) for i in range(4)]
                ring1 = [sehne(("ring1", i), _len(_sub(pa[(i + 1) % 4], pa[i])))
                         for i in range(4)]
                for i in range(4):
                    eigene.append(("radial", [ring1[i], rad1[(i + 1) % 4], A[i], rad1[i]]))
                    eigene.append(([inn[i], rad2[(i + 1) % 4], inn[i], rad2[i]], ring1[i], A[i]))
            else:
                rad = [sehne(("rad", i), _len(_sub(pa[i], q[i]))) for i in range(4)]
                for i in range(4):
                    eigene.append(([inn[i], rad[(i + 1) % 4], inn[i], rad[i]], A[i]))
            lay["kern"] = q
        if lay["umlaeufe"][1:]:
            loch = lay["umlaeufe"][1]
            lp = lay["teil"][1]
            ph = [loch.uv(i, t) for i, t, _s in lp]
            # Lochseite i: von lp[i+1] nach lp[i] im Umlauf (Uhrzeigersinn)
            H = [seite(loch, lp[(i + 1) % 4], lp[i]) for i in range(4)]
            eigene = []
            if RADIAL and RING_ZWEI:
                w_ = INNEN * min(_len(_sub(pa[i], ph[i])) for i in range(4))
                con1 = [sehne(("con1", i), w_) for i in range(4)]
                con2 = [sehne(("con2", i), _len(_sub(pa[i], ph[i])) - w_) for i in range(4)]
                ring1 = [sehne(("ring1", i), _len(_sub(ph[(i + 1) % 4], ph[i])))
                         for i in range(4)]
                for i in range(4):
                    eigene.append(("radial", [ring1[i], con1[(i + 1) % 4], H[i], con1[i]]))
                    eigene.append(([A[i], con2[(i + 1) % 4], A[i], con2[i]], ring1[i], H[i]))
            elif RADIAL:
                # Kreisring (Scheibe mit Loch, Flansch): ein Ring radial,
                # ungleiche Kreise bauen in Reihen ab (solve + Uebergang)
                con = [sehne(("con", i), _len(_sub(pa[i], ph[i]))) for i in range(4)]
                for i in range(4):
                    eigene.append(("radial1", [A[i], con[(i + 1) % 4], H[i], con[i]]))
            else:
                con = [sehne(("con", i), _len(_sub(pa[i], ph[i]))) for i in range(4)]
                for i in range(4):
                    eigene.append(([A[i], con[(i + 1) % 4], A[i], con[i]], H[i]))
        felder[id(k)] = []
        for s4 in eigene:
            nr = len(patches) + len(frei_p)
            mins_ = (1, 1)
            if isinstance(s4, tuple) and s4[0] in ("radial", "radial1"):
                mins_ = (1, RING_REIHEN if s4[0] == "radial" else 1)
                s4 = s4[1]
            elif isinstance(s4, tuple):
                if len(s4) == 3:
                    s4, dicht, band_loch[nr] = s4
                else:
                    s4, dicht = s4
                uebergaenge.append((nr, dicht, s4[0]))
            patches[nr] = (s4, mins_)
            felder[id(k)].append(nr)
    # 3. solve: Kennungen -> Zahlen
    def kenn(x):
        return x[1] if x[0] == "s" else len(stuecke) + x[1]
    need, fixed, weight = {}, {}, {}
    groesse_von = {id(k): lay["groesse"] for k, lay in lays}
    h_stueck: Dict[int, float] = {}
    for k, lay in lays:
        for nr in felder[id(k)]:
            for s_ in (patches[nr][0] if nr in patches else [frei_p[nr]]):
                for x in s_:
                    if x[0] == "s":
                        h = _h_ziel(k, groesse_von[id(k)])
                        h_stueck[x[1]] = min(h_stueck.get(x[1], h), h)
    # Fluss-Ebenen: Bedarf freier Kantenstuecke nach dem Groessenfeld
    need_fl: Dict[int, int] = {}
    for k, lay in lays:
        hf_ = hf_von.get(id(k))
        if not hf_ or hf_[0] is None:
            continue
        occ_von = {id(o["rec"]): o for occs in k["loops"] for o in occs if o.get("rec") is not None}
        for nr in felder[id(k)]:
            for s_ in (patches[nr][0] if nr in patches else [frei_p[nr]]):
                for x in s_:
                    if x[0] != "s" or x[1] in need_fl:
                        continue
                    rec, a, b = stuecke[x[1]]
                    o = occ_von.get(id(rec))
                    if o is None or _knoten(rec):
                        continue
                    pts_ = []
                    for i in range(9):
                        q = o["c2"].Value(a + (b - a) * i / 8.0)
                        pts_.append((q.X(), q.Y()))
                    need_fl[x[1]] = _bedarf_fluss(hf_[0], pts_)
    for sid, (rec, a, b) in enumerate(stuecke):
        params = _knoten(rec)
        if params:
            fixed[sid] = max(1, sum(1 for p_ in params if a + 1e-12 < p_ < b - 1e-12) + 1)
            continue
        L = _bogen(rec, a, b)
        weight[sid] = L
        n_kr = 1
        if rec.get("kind") != "line":
            try:
                gesamt = P._edge_need(rec, deflection, angle)
                n_kr = max(1, int(math.ceil(gesamt * abs(b - a)
                                            / max(abs(rec["b"] - rec["a"]), 1e-30))))
            except Exception:
                n_kr = 1
        need[sid] = max(n_kr, int(math.ceil(L / max(h_stueck.get(sid, L), 1e-30) - 1e-9)),
                        need_fl.get(sid, 0))
    for ci, (k, _name, L) in enumerate(sehnen):
        cid = len(stuecke) + ci
        weight[cid] = L
        need[cid] = max(1, int(math.ceil(L / _h_ziel(k, groesse_von[id(k)]) - 1e-9)))
        hf_ = hf_von.get(id(k))
        if hf_ and hf_[0] is not None and isinstance(_name, tuple) and _name[0] == "fl":
            need[cid] = max(need[cid], _bedarf_fluss(hf_[0], hf_[1]["sehnen_fl"][_name[1]]))
    pt = {nr: ([[kenn(x) for x in s_] for s_ in seiten], mins)
          for nr, (seiten, mins) in patches.items()}
    # Abbauring: Rechteckseite mindestens Lochviertel / BAND_TEILER -- ein
    # sauberer Abbau 3:1 (oder 2:1) statt von vielen auf einen Abschnitt
    for nr, ids_ in band_loch.items():
        q_ = sum(fixed.get(kenn(x), need.get(kenn(x), 1)) for x in ids_)
        seiten, mins = pt[nr]
        k_ = q_ if q_ <= band_voll.get(nr, BAND_VOLL) else int(math.ceil(q_ / float(BAND_TEILER)))
        pt[nr] = (seiten, (max(mins[0], k_), mins[1]))
        # Rechteckseite gleichmaessig teilen: kreuzen andere Linien die
        # Seite, bekommt jedes Stueck seinen Anteil (sonst 5 kurze und ein
        # langer Abschnitt, und der Abbau zum Ring geht nicht auf)
        frei_s = [e for e in seiten[0] if e not in fixed]
        L_s = sum(weight.get(e, 0.0) for e in seiten[0])
        if L_s > 0 and frei_s:
            h_ = L_s / float(k_)
            for e in frei_s:
                need[e] = max(need[e], int(round(weight.get(e, 0.0) / h_)), 1)
    # Uebergaenge: genug Reihen, um von der dichten Seite (Loch, Kreis) auf
    # die Gegenseite herunterzukommen (je Reihe auf etwa ein Drittel)
    for nr, dicht, gegen in uebergaenge:
        N = sum(fixed.get(kenn(x), need.get(kenn(x), 1)) for x in dicht)
        Mz = sum(fixed.get(kenn(x), need.get(kenn(x), 1)) for x in gegen)
        seiten, mins = pt[nr]
        halte_ = 0 if (_radial() or N == Mz) else _halte()
        pt[nr] = (seiten, (mins[0], max(mins[1], _reihen(N, Mz) + halte_)))
    # Felder, deren eines Paar ungleich bleibt, bauen ab (Uebergang 3:1) --
    # dafuer brauchen sie genug Reihen im anderen Paar; fehlen sie, mehr
    # Reihen verlangen und neu rechnen (wie man von Hand einen Loop mehr
    # zieht, um eine Reihe sauber zu beenden)
    for _runde in range(4):
        n, ungleich, abgelehnt = P.solve(pt, need, fixed, weight, cap_ratio=DECKEL)
        mehr = False
        for p_, paare in ungleich.items():
            if p_ in abgelehnt or len(paare) != 1:
                continue
            pr = next(iter(paare))
            seiten, mins = pt[p_]
            r = _reihen(sum(n[e] for e in seiten[pr]), sum(n[e] for e in seiten[pr + 2]))
            anders = 1 - pr
            K = max(sum(n[e] for e in seiten[anders]), sum(n[e] for e in seiten[anders + 2]))
            if K < r and mins[anders] < r:
                m2 = list(mins)
                m2[anders] = r
                pt[p_] = (seiten, tuple(m2))
                mehr = True
        # Uebergaenge (Ringe): Reihen nach den Zahlen nach solve -- die
        # dichte Seite (inneres Viereck) steht erst jetzt fest
        for nr, dicht, gegen in uebergaenge:
            if nr in abgelehnt:
                continue
            N = sum(n[kenn(x)] for x in dicht)
            Mz = sum(n[kenn(x)] for x in gegen)
            seiten, mins = pt[nr]
            r = _reihen(N, Mz) + (0 if (_radial() or N == Mz) else _halte())
            if mins[1] < r:
                pt[nr] = (seiten, (mins[0], r))
                mehr = True
        if not mehr:
            break
    # freie Felder nur fuer die Paritaet (Randknoten gerade): eine "Seite"
    # mit allem, gegenueber nichts
    pt_par = dict(pt)
    # Uebergaenge (Ring um ein Loch): fuer die Paritaet zaehlt die dichte
    # Seite gegen die Gegenseite, nicht die doppelt eingetragene Gegenseite
    for nr, dicht, _gegen in uebergaenge:
        seiten, mins = pt[nr]
        pt_par[nr] = ([seiten[0], seiten[1], [kenn(x) for x in dicht], seiten[3]], mins)
    for nr, ids_ in frei_p.items():
        pt_par[nr] = ([[kenn(x) for x in ids_], [], [], []], (1, 1))
    _beh = _paritaet(pt_par, n, fixed, abgelehnt)
    import os as _os
    if _os.environ.get("QK_RASTER_DEBUG"):
        def _d(p_, pr):
            sd = pt_par[p_][0]
            return (sum(n[e] for e in sd[pr]) - sum(n[e] for e in sd[pr + 2])) % 2
        print("PARITAET behoben", _beh, "ungerade danach",
              sum(1 for p_ in pt_par if p_ not in abgelehnt for pr in (0, 1) if _d(p_, pr)),
              "davon Uebergaenge", sum(1 for nr, _a, _b in uebergaenge if _d(nr, 0)))
    # Felder mit ungleichen Seiten werden frei vernetzt (step2.ebene im
    # Feld) -- die Reihen enden dort, statt die Dichte einer festen Kante
    # durch die ganze Flaeche und ihre Nachbarn zu tragen.
    # 4. Teilungen setzen (nur freie Kanten), Zahlen merken
    neu: Dict[int, list] = {}
    for sid, (rec, a, b) in enumerate(stuecke):
        if sid in fixed:
            continue
        m = n[sid]
        neu.setdefault(id(rec), []).append((a, b, m))
    # Partnerseiten der Rundungen: dieselben Zahlen je Stueck
    for rec, rb, zuordnung in partner_stuecke:
        if id(rec) not in neu:
            continue
        zahl_von_a = {(round(a, 12), round(b, 12)): m for a, b, m in neu[id(rec)]}
        ga, gb = _grenzen(rec, pflicht), _grenzen(rb, pflicht)
        teile_b = []
        for i, j in zuordnung:
            m = zahl_von_a.get((round(ga[i], 12), round(ga[i + 1], 12)))
            if m is None:
                teile_b = None
                break
            teile_b.append((gb[j], gb[j + 1], m))
        if teile_b:
            neu[id(rb)] = teile_b
    for rid, teile in neu.items():
        rec = recs[rid]
        teile.sort()
        grenzen = _grenzen(rec, pflicht)
        if len(teile) != len(grenzen) - 1:
            # Teile der Kante liegen nicht in einer Raster-Ebene: gleichmaessig
            # nach dem Bedarf der bekannten Teile auffuellen
            bekannt = {(round(a, 12), round(b, 12)): m for a, b, m in teile}
            teile = []
            for a, b in zip(grenzen, grenzen[1:]):
                m = bekannt.get((round(a, 12), round(b, 12)))
                if m is None:
                    m = max(1, int(round(_bogen(rec, a, b) / max(
                        min(h_stueck.values() or [1.0]), 1e-30))))
                teile.append((a, b, m))
        params = [rec["a"]]
        for a, b, m in teile:
            params += [a + (b - a) * j / float(m) for j in range(1, m + 1)]
        if rec["b"] < rec["a"]:
            params.sort(reverse=True)
        rec["params"] = params
        rec["ebene_fest"] = True
    for k, lay in lays:
        lay["soll_seiten"] = [[sum(n[e] for e in sd) for sd in pt_par[nr][0]]
                              for nr in felder[id(k)]]
        lay["frei_felder"] = {fi for fi, nr in enumerate(felder[id(k)])
                              if nr in abgelehnt or ungleich.get(nr) or nr in frei_p}
        lay["zahlen"] = {("c", ci): n[len(stuecke) + ci]
                         for ci, (kk, _nm, _L) in enumerate(sehnen) if kk is k}
        lay["sehnen"] = [(ci, nm) for ci, (kk, nm, _L) in enumerate(sehnen) if kk is k]
        k["raster"] = lay
    return True


def _uvp(lay, x, y):
    o0, ex, ey = lay["rahmen"]
    return (o0[0] + x * ex[0] + y * ey[0], o0[1] + x * ex[1] + y * ey[1])


def _kreuz_felder(lay, seite, sehne, recs, stuecke_von):
    """Felder des Kreuzrasters (Zellen und Ringe um runde Loecher) als vier
    Seiten aus Kennungen ("s", Stueck) / ("c", Sehne)."""
    X, Y = lay["X"], lay["Y"]
    chords = {}

    def ch(name, L):
        if name not in chords:
            chords[name] = sehne(name, L)
        return chords[name]

    def seg(name):
        if name in lay["rand"]:
            r, i, ta, tb = lay["rand"][name]
            o = lay["umlaeufe"][r].teile[i][0]
            recs[id(o["rec"])] = o["rec"]
            return [("s", x) for x in stuecke_von(o["rec"], ta, tb)]
        if name[0] == "h":
            L = X[name[1] + 1] - X[name[1]]
        else:
            L = Y[name[2] + 1] - Y[name[2]]
        return ch(name, L)
    eigene = []
    for (i, j) in lay["zellen"]:
        eigene.append([seg(("h", i, j)), seg(("v", i + 1, j)),
                       seg(("h", i, j + 1)), seg(("v", i, j))])
    for hb, h in enumerate(lay["rund"]):
        ia_, ib_ = h["spalten"]
        ja_, jb_ = h["zeilen"]
        S = [sum([seg(("h", i, ja_)) for i in range(ia_, ib_)], []),
             sum([seg(("v", ib_, j)) for j in range(ja_, jb_)], []),
             sum([seg(("h", i, jb_)) for i in range(ia_, ib_)], []),
             sum([seg(("v", ia_, j)) for j in range(ja_, jb_)], [])]
        l = lay["umlaeufe"][h["r"]]
        lp = h["punkte"]
        H = [seite(l, lp[(q + 1) % 4], lp[q]) for q in range(4)]
        b = h["box"]
        ecken = [_uvp(lay, b[0], b[1]), _uvp(lay, b[2], b[1]),
                 _uvp(lay, b[2], b[3]), _uvp(lay, b[0], b[3])]
        if not _radial():
            con = [ch(("con", hb, q), _len(_sub(ecken[q], l.uv(*lp[q][:2]))))
                   for q in range(4)]
            for q in range(4):
                # Lochseite entkoppelt: Uebergang vom Loch (dicht) zum Rechteck
                eigene.append(([S[q], con[(q + 1) % 4], S[q], con[q]], H[q]))
            continue
        # zwei Ringe: radial vom Loch zum inneren Viereck (so viele Abschnitte
        # wie das Lochviertel, gerade Strahlen, Halteschleife), dann Abbau
        # vom inneren Viereck zum Rechteck (Uebergang 3:1 zwischen geraden
        # Seiten) -- alles im Rechteck, das Raster aussen bleibt grob
        lpt = [l.uv(*lp[q][:2]) for q in range(4)]
        innen = [(lpt[q][0] + INNEN * (ecken[q][0] - lpt[q][0]),
                  lpt[q][1] + INNEN * (ecken[q][1] - lpt[q][1])) for q in range(4)]
        con1 = [ch(("con1", hb, q), _len(_sub(innen[q], lpt[q]))) for q in range(4)]
        con2 = [ch(("con2", hb, q), _len(_sub(ecken[q], innen[q]))) for q in range(4)]
        inn = [ch(("inn", hb, q), _len(_sub(innen[(q + 1) % 4], innen[q]))) for q in range(4)]
        for q in range(4):
            eigene.append(("radial", [inn[q], con1[(q + 1) % 4], H[q], con1[q]]))
            eigene.append(([S[q], con2[(q + 1) % 4], S[q], con2[q]], inn[q], H[q]))
    aussen = lay["umlaeufe"][0]
    for kv in lay.get("kurven", ()):
        ids_ = seite(aussen, kv["a"], kv["b"])
        for name, _rueck in kv["pfad"]:
            ids_ += seg(name)
        eigene.append(("frei", ids_))
    return eigene


def _reihen(N, M) -> int:
    """Reihen, die ein Uebergang 3:1 braucht, um von N auf M Abschnitte zu
    kommen (je Reihe hoechstens 2 x (n // 3) weniger)."""
    if N < M:
        N, M = M, N
    r, n = 1, N
    while n > M and r < 30:
        ab = 2 * (n // 3)
        if ab <= 0:
            break
        n = max(M, n - ab)
        r += 1
    return max(1, r - 1) if n <= M else r


def _grenzen(rec, pflicht):
    """Kantenanfang, -ende und Pflichtpunkte, sortiert; Punkte naeher als
    1e-9 der Kantenlaenge (im Parameter) zusammengelegt -- sonst entstehen
    Stuecke der Laenge 0 (gemessen an as1-oc-214: doppelte Knoten, das Feld
    liess sich nicht mehr schliessen)."""
    a, b = rec["a"], rec["b"]
    span = abs(b - a) or 1.0
    tol = 1e-9 * span
    out = []
    for t in sorted({a, b} | {x for x in pflicht.get(id(rec), set())
                              if min(a, b) + tol < x < max(a, b) - tol}):
        if not out or t - out[-1] > tol:
            out.append(t)
    return out


def _paritaet(pt, n, fixed, abgelehnt) -> int:
    """Felder mit ungleichen Seiten, deren Unterschied ungerade ist, lassen
    sich nicht nur aus Quads schliessen (Uebergang 3:1 baut je 2 ab). Ein
    Abschnitt mehr auf einer freien Kante aendert den Unterschied beider
    Felder an ihr; gesucht wird (Breitensuche) ein Weg zu einem anderen
    ungeraden Feld oder zu einer Kante ohne zweites Feld -- durch gerade
    Felder hindurch immer ueber die GEGENUEBERLIEGENDE Seite (dort bleibt
    der Unterschied gleich). Jede Kante auf dem Weg bekommt einen Abschnitt
    mehr. Rueckgabe: Zahl der behobenen Felder."""
    from collections import deque
    wo: Dict[int, list] = {}                # id -> [(patch, paar, seite)]
    for p, (seiten, _m) in pt.items():
        if p in abgelehnt:
            continue
        for s_, side in enumerate(seiten):
            for e in side:
                wo.setdefault(e, []).append((p, s_ % 2, s_))

    def diff(p, paar):
        seiten = pt[p][0]
        return sum(n[e] for e in seiten[paar]) - sum(n[e] for e in seiten[paar + 2])
    behoben = 0
    for p0 in list(pt):
        if p0 in abgelehnt:
            continue
        for paar in (0, 1):
            if diff(p0, paar) % 2 == 0:
                continue
            # Breitensuche: Zustand (patch, paar, Seite, ueber die betreten)
            start = (p0, paar, None)
            vor = {start: None}
            schlange = deque([start])
            ziel = None
            while schlange and ziel is None:
                zust = schlange.popleft()
                p, pr, ein = zust
                seiten = pt[p][0]
                kand = [pr, pr + 2] if ein is None else [(ein + 2) % 4]
                for s_ in kand:
                    for e in seiten[s_]:
                        if e in fixed:
                            continue
                        andere = [w for w in wo.get(e, ()) if w[0] != p]
                        if not andere:
                            ziel = (zust, e, None)
                            break
                        if len(andere) != 1:
                            continue
                        q, qpr, qs = andere[0]
                        nz = (q, qpr, qs)
                        if diff(q, qpr) % 2:
                            ziel = (zust, e, nz)
                            break
                        if nz in vor or any(k_[0] == q and k_[1] == qpr for k_ in vor):
                            continue
                        vor[nz] = (zust, e)
                        schlange.append(nz)
                    if ziel:
                        break
            if ziel is None:
                continue
            zust, e, _ende = ziel
            n[e] += 1
            while vor.get(zust) is not None:
                zust, e2 = vor[zust]
                n[e2] += 1
            behoben += 1
    return behoben


def _bogen(rec, a, b, n=16) -> float:
    c = rec["curve"]
    pts = []
    for i in range(n + 1):
        p = c.Value(a + (b - a) * i / float(n))
        pts.append((p.X(), p.Y(), p.Z()))
    return sum(math.sqrt(sum((pts[i + 1][j] - pts[i][j]) ** 2 for j in range(3)))
               for i in range(n))


# -------------------------------------------------------------------- build
def _coons(b_, r_, t_, l_):
    """Coons-Flaeche ueber vier Polylinien (u, v); Rueckgabe f(x, y)."""
    from . import patch as P
    sb, sr, st, sl = (P.cumulative(x) for x in (b_, r_, t_, l_))
    c00, c10, c11, c01 = b_[0], b_[-1], t_[-1], t_[0]

    def f(x, y):
        B = P._bei(b_, sb, x)
        T = P._bei(t_, st, x)
        L = P._bei(l_, sl, y)
        R = P._bei(r_, sr, y)
        return tuple((1 - y) * B[k] + y * T[k] + (1 - x) * L[k] + x * R[k]
                     - ((1 - x) * (1 - y) * c00[k] + x * (1 - y) * c10[k]
                        + x * y * c11[k] + (1 - x) * y * c01[k]) for k in (0, 1))
    return f


def _abbau(N, M, K, voll=0, frueh=False):
    """Abschnitte je Reihe von N auf M in K Reihen, je Reihe hoechstens
    2 x (n // 3) weniger (Uebergang 3:1), ein ungerader Rest mit einem
    Dreieck in der ersten Reihe. Erst gleichmaessig verteilt, sonst so frueh
    wie moeglich (`frueh`: umgekehrt -- erst so frueh wie moeglich, d.h. in
    moeglichst wenigen Reihen direkt nach den `voll` Halte-Reihen).
    Liste der Zahlen (K + 1) oder None."""
    d = N - M
    if d < 0:
        return None
    if d > 0 and K - voll < 1:
        voll = 0
    ungerade = d % 2
    for gleichmaessig in ((False, True) if frueh else (True, False)):
        zahlen, rest, ok = [N] * (voll + 1), d, True
        for r in range(voll, K):
            n_r = zahlen[-1]
            extra = 1 if (ungerade and r == voll) else 0
            kap = 2 * ((n_r - 2 * extra) // 3)
            if r == K - 1:
                ab = rest
            elif gleichmaessig:
                ab = extra + min(rest - extra, kap,
                                 2 * int(math.ceil((rest - extra) / 2.0 / (K - r))))
            else:
                ab = extra + min(rest - extra, kap)
            if ab < extra or (ab - extra) % 2 or ab - extra > kap:
                ok = False
                break
            zahlen.append(n_r - ab)
            rest -= ab
        if ok and rest == 0 and zahlen[-1] == M:
            return zahlen
    return None


def _uebergang(B, R, T, L, uv_von, neuer, voll=0):
    """Feld mit ungleich vielen Abschnitten unten und oben (links und rechts
    gleich, K Reihen): Reihe fuer Reihe weniger Abschnitte ueber Uebergaenge
    3:1 (vier Quads, zwei Punkte innen) -- wie man eine Reihe von Hand
    zusammenfuehrt. Rueckgabe Polygone oder None.

    Ab 1.65 erst mit der kompakten Abbaureihe (ABBAU_KOMPAKT), geht die
    nicht (Zellen kippen), wie bisher Reihe fuer Reihe. Neue Punkte erst bei
    Erfolg. GEMESSEN (Kundenmodell, 23.10.2026): ohne den Rueckweg fiel
    ein Feld an BRepMesh, im symmetrischen zweiten Lauf wurde dann eine
    vorgegebene Nachbarflaeche abgenommen -- ganzer Rueckfall auf den ersten
    Lauf."""
    for kompakt_ok in ((True, False) if ABBAU_KOMPAKT else (False,)):
        # vorlaeufige Nummern als Tupel: die Knoten des Aufrufers koennen
        # selbst vorlaeufig (negativ) sein (_zwei_uebergaenge)
        vorl: list = []

        def neuer_v(p):
            vorl.append(p)
            return ("v", len(vorl) - 1)

        def uv_v(i):
            return vorl[i[1]] if isinstance(i, tuple) else uv_von(i)
        q_ = _uebergang_bau(B, R, T, L, uv_v, neuer_v, voll, kompakt_ok)
        if q_ is None:
            continue
        if not kompakt_ok or _gut(q_, uv_v) or _gut([tuple(reversed(x)) for x in q_], uv_v):
            neu_ = {}
            for q in q_:
                for i in q:
                    if isinstance(i, tuple) and i not in neu_:
                        neu_[i] = neuer(vorl[i[1]])
            return [tuple(neu_.get(i, i) if isinstance(i, tuple) else i for i in q) for q in q_]
    return None


def _uebergang_bau(B, R, T, L, uv_von, neuer, voll=0, kompakt_ok=True):
    """Rechnung zu `_uebergang` (mit `kompakt_ok` die Abbaureihe)."""
    from . import patch as P
    N, M, K = len(B) - 1, len(T) - 1, len(L) - 1
    if len(R) != len(L) or K < 1 or N == M:
        return None
    if N < M:                                   # oben dichter: spiegeln
        out = _uebergang_bau(T, list(R[::-1]), B, list(L[::-1]), uv_von, neuer,
                             voll, kompakt_ok)
        return None if out is None else [tuple(reversed(q)) for q in out]
    b_, t_ = [uv_von(i) for i in B], [uv_von(i) for i in T]
    # 1.65: Dichtesprung (gleich lange Gegenseiten, aber z.B. 20 gegen 10
    # Abschnitte) in EINER Abbaureihe abbauen, die 3:1-Muster ueber die
    # Reihe verteilt, darueber reines Raster -- statt Reihe fuer Reihe
    # (das stapelte die Muster zu einer Polsaeule mit Faecher, Rueckmeldung
    # 23.10.2026 an der Kundenmodell-Wand). Echte Verjuengung (Trapez: oben kurz)
    # bleibt schrittweise.
    kompakt = False
    if ABBAU_KOMPAKT and kompakt_ok:
        lb, lt = _laenge(b_), _laenge(t_)
        if lb > 0 and lt > 0 and M > 0:
            kompakt = (lt / M) / (lb / N) >= ABBAU_KOMPAKT_SPRUNG
    zahlen = _abbau(N, M, K, voll, frueh=kompakt)
    if zahlen is None:
        return None
    r_, l_ = [uv_von(i) for i in R], [uv_von(i) for i in L]
    f = _coons(b_, r_, t_, l_)
    xb, xt = P.cumulative(b_), P.cumulative(t_)
    # Lage der Reihen wie die Knoten an den Seiten (die koennen gestuft sein)
    yl, yr = P.cumulative(l_), P.cumulative(r_)
    ys = [0.5 * (yl[r] + yr[r]) for r in range(K + 1)]
    def umtasten(x, n):
        """Teilung x (Anteile) auf n Abschnitte umgerechnet (nach Index)."""
        out = []
        for i in range(n + 1):
            t = i * (len(x) - 1) / float(n)
            j = min(int(t), len(x) - 2)
            out.append(x[j] + (x[j + 1] - x[j]) * (t - j))
        return out
    polys = []
    unten, xu = list(B), xb
    for r in range(K):
        n_u, n_o = len(unten) - 1, zahlen[r + 1]
        letzte = r == K - 1
        if letzte:
            xo = xt
        else:
            lam = 1.0 / (K - r)
            xo = [(1 - lam) * a_ + lam * b_
                  for a_, b_ in zip(umtasten(xu, n_o), umtasten(xt, n_o))]
        schritte = _zuordnung(xu, xo, (n_u - n_o) % 2)
        if schritte is None:
            return None
        if letzte:
            oben = list(T)
        else:
            oben = [L[r + 1]] + [neuer(f(xo[i], ys[r + 1])) for i in range(1, n_o)] + [R[r + 1]]
        ym = 0.5 * (ys[r] + ys[r + 1])
        iu = 0
        for io, st_ in enumerate(schritte):
            t0, t1 = oben[io], oben[io + 1]
            if st_ == 1:
                polys.append((unten[iu], unten[iu + 1], t1, t0))
            elif st_ == 2:                      # 2:1 mit einem Dreieck
                b0, b1, b2 = unten[iu:iu + 3]
                polys += [(b0, b1, t0), (b1, b2, t1, t0)]
            else:                               # 3:1, zwei Punkte innen
                b0, b1, b2, b3 = unten[iu:iu + 4]
                p = neuer(f(xu[iu + 1], ym))
                q = neuer(f(xu[iu + 2], ym))
                polys += [(b0, b1, p, t0), (b1, b2, q, p), (b2, b3, t1, q), (p, q, t1, t0)]
            iu += st_
        if iu != n_u:
            return None
        unten, xu = oben, xo
    return polys


#: 1.65: Dichtesprung in einer Abbaureihe (siehe _uebergang).
ABBAU_KOMPAKT = True
#: ... wenn die Abschnitte oben mindestens so viel laenger sind als unten.
ABBAU_KOMPAKT_SPRUNG = 1.4
#: Kosten (Anteil der Seite) fuer zwei Abbau-Muster direkt nebeneinander.
ABBAU_NACHBAR_STRAFE = 0.05


def _zuordnung(xu, xo, dreieck):
    """Je oberem Abschnitt 1 oder 3 untere (3:1), hoechstens einmal 2 (mit
    Dreieck, wenn der Unterschied ungerade ist) -- so, dass die oberen
    Knoten moeglichst ueber ihren unteren liegen. Ab 1.65: liegen danach
    zwei Abbau-Muster direkt nebeneinander (Pol 6), noch einmal mit Kosten
    dafuer (`_zuordnung_nachbar`); sonst genau wie bisher (gleiche Wahl bei
    Gleichstand -- gespiegelte Felder bleiben gespiegelt, tests/
    test_symmetrie.py)."""
    sch = _zuordnung_einfach(xu, xo, dreieck)
    if sch is None or not ABBAU_KOMPAKT:
        return sch
    if any(a != 1 and b != 1 for a, b in zip(sch, sch[1:])):
        sch2 = _zuordnung_nachbar(xu, xo, dreieck)
        if sch2 is not None:
            return sch2
    return sch


def _zuordnung_einfach(xu, xo, dreieck):
    """Je oberem Abschnitt 1 oder 3 untere (3:1), hoechstens einmal 2 (mit
    Dreieck, wenn der Unterschied ungerade ist) -- so, dass die oberen
    Knoten moeglichst ueber ihren unteren liegen (Anteile entlang der
    Seite). Kuerzeste Wege ueber (oberer Knoten, unterer Knoten, 2 schon).
    Rueckgabe Liste der Schritte oder None."""
    n_u, n_o = len(xu) - 1, len(xo) - 1
    INF = float("inf")
    # kosten[io][iu][z]
    best = [[[INF, INF] for _ in range(n_u + 1)] for _ in range(n_o + 1)]
    vor = {}
    best[0][0][0] = 0.0
    erlaubt = (1, 3, 2) if dreieck else (1, 3)
    for io in range(n_o):
        for iu in range(n_u + 1):
            for z in (0, 1):
                c = best[io][iu][z]
                if c == INF:
                    continue
                for st_ in erlaubt:
                    z2 = z + (1 if st_ == 2 else 0)
                    if z2 > 1:
                        continue
                    ju = iu + st_
                    if ju > n_u:
                        continue
                    # Ecken: lieber kein Abbau am ersten/letzten Abschnitt
                    strafe = 0.02 if st_ != 1 and io in (0, n_o - 1) else 0.0
                    c2 = c + abs(xo[io + 1] - xu[ju]) + strafe
                    if c2 < best[io + 1][ju][z2] - 1e-15:
                        best[io + 1][ju][z2] = c2
                        vor[(io + 1, ju, z2)] = (iu, z, st_)
    z_end = 1 if dreieck else 0
    if best[n_o][n_u][z_end] == INF:
        return None
    schritte = []
    io, iu, z = n_o, n_u, z_end
    while io > 0:
        iu0, z0, st_ = vor[(io, iu, z)]
        schritte.append(st_)
        io, iu, z = io - 1, iu0, z0
    return list(reversed(schritte))


def _zuordnung_nachbar(xu, xo, dreieck):
    """Je oberem Abschnitt 1 oder 3 untere (3:1), hoechstens einmal 2 (mit
    Dreieck, wenn der Unterschied ungerade ist) -- so, dass die oberen
    Knoten moeglichst ueber ihren unteren liegen (Anteile entlang der
    Seite). Kuerzeste Wege ueber (oberer Knoten, unterer Knoten, 2 schon,
    letzter Schritt Abbau). 1.65: zwei Abbau-Muster direkt nebeneinander
    kosten extra (ihr gemeinsamer oberer Knoten wird ein Pol 6).
    Rueckgabe Liste der Schritte oder None."""
    n_u, n_o = len(xu) - 1, len(xo) - 1
    INF = float("inf")
    # kosten[io][iu][z][l]: l = letzter Schritt war ein Abbau (3 oder 2)
    best = [[[[INF, INF], [INF, INF]] for _ in range(n_u + 1)] for _ in range(n_o + 1)]
    vor = {}
    best[0][0][0][0] = 0.0
    erlaubt = (1, 3, 2) if dreieck else (1, 3)
    nachbar = ABBAU_NACHBAR_STRAFE if ABBAU_KOMPAKT else 0.0
    for io in range(n_o):
        for iu in range(n_u + 1):
            for z in (0, 1):
                for l in (0, 1):
                    c = best[io][iu][z][l]
                    if c == INF:
                        continue
                    for st_ in erlaubt:
                        z2 = z + (1 if st_ == 2 else 0)
                        if z2 > 1:
                            continue
                        ju = iu + st_
                        if ju > n_u:
                            continue
                        l2 = 1 if st_ != 1 else 0
                        # Ecken: lieber kein Abbau am ersten/letzten Abschnitt
                        strafe = 0.02 if st_ != 1 and io in (0, n_o - 1) else 0.0
                        if l and l2:
                            strafe += nachbar
                        c2 = c + abs(xo[io + 1] - xu[ju]) + strafe
                        if c2 < best[io + 1][ju][z2][l2] - 1e-15:
                            best[io + 1][ju][z2][l2] = c2
                            vor[(io + 1, ju, z2, l2)] = (iu, z, l, st_)
    z_end = 1 if dreieck else 0
    l_end = min((0, 1), key=lambda l: best[n_o][n_u][z_end][l])
    if best[n_o][n_u][z_end][l_end] == INF:
        return None
    schritte = []
    io, iu, z, l = n_o, n_u, z_end, l_end
    while io > 0:
        iu0, z0, l0, st_ = vor[(io, iu, z, l)]
        schritte.append(st_)
        io, iu, z, l = io - 1, iu0, z0, l0
    return list(reversed(schritte))


def _x_bei(f, knoten, uv_von):
    """x (0..1) eines Knotens einer Reihe -- naeherungsweise ueber die
    Projektion auf die Unterkante (reicht fuer die Lage der Innenpunkte)."""
    p = uv_von(knoten)
    a, b = f(0.0, 0.0), f(1.0, 0.0)
    d = (b[0] - a[0], b[1] - a[1])
    L2 = d[0] * d[0] + d[1] * d[1]
    if L2 <= 0:
        return 0.5
    return min(1.0, max(0.0, ((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / L2))


def _gut(polys, uv_von) -> bool:
    """Alle Polygone gegen den Uhrzeigersinn und nicht verdreht (Quads: eine
    der beiden Diagonalen teilt in zwei positive Dreiecke)."""
    def a2(a, b, c):
        pa, pb, pc = uv_von(a), uv_von(b), uv_von(c)
        return (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
    for q in polys:
        if len(q) == 3:
            if a2(*q) <= 0:
                return False
        elif len(q) == 4:
            a, b, c, d = q
            if not ((a2(a, b, c) > 0 and a2(a, c, d) > 0)
                    or (a2(a, b, d) > 0 and a2(b, c, d) > 0)):
                return False
        else:
            if _flaeche([uv_von(i) for i in q]) <= 0:
                return False
    return True


def _frei(rand, uv_von, neuer, E):
    """Freies Feld (step2.ebene) innerhalb eines geschlossenen Rands
    (Knoten gegen den Uhrzeigersinn). RasterError, wenn es nicht geht."""
    pts_ = [uv_von(i) for i in rand]
    for variante in (None, "rand"):
        try:
            alle_f, _tr, polys_f, _var = E.vernetze(pts_, [list(range(len(rand)))],
                                                    variante=variante)
        except Exception:
            continue
        ids_f = list(rand) + [neuer(p) for p in alle_f[len(rand):]]
        out = [tuple(ids_f[x] for x in q) for q in polys_f]
        if _gut(out, uv_von):
            return out
    raise RasterError("freies Feld geht nicht")


def _stufen(L_dicht, n_dicht, L_duenn, n_duenn, K, voll):
    """Lage der Reihen eines Ringfelds (Anteile 0..1 von der dichten Seite,
    K + 1 Werte): Halteschleife(n) und Abbau 3:1 mit Reihenhoehe wie die
    Abschnittslaenge der Reihe -- annaehernd quadratische Quads. None, wenn
    es nichts abzubauen gibt (dann gleichmaessig)."""
    if K < 1 or n_dicht <= n_duenn:
        return None
    zahlen = _abbau(n_dicht, n_duenn, K, voll)
    if zahlen is None:
        return None
    h = []
    for r in range(K):
        t = (r + 0.5) / K
        h.append((L_dicht + (L_duenn - L_dicht) * t) / (0.5 * (zahlen[r] + zahlen[r + 1])))
    ges = sum(h)
    if ges <= 0:
        return None
    out, acc = [0.0], 0.0
    for x in h:
        acc += x
        out.append(acc / ges)
    out[-1] = 1.0
    return out


def _ring_anteile(profile):
    """Mittel der Profile beider Ringfelder an einer Sehne (von der dichten
    Seite gezaehlt); None, wenn keines."""
    pr = [p_ for p_ in profile if p_]
    if not pr or len({len(p_) for p_ in pr}) != 1:
        return pr[0] if pr else None
    return [sum(v) / len(pr) for v in zip(*pr)]


def _laenge(uvs):
    return sum(_len(_sub(b, a)) for a, b in zip(uvs, uvs[1:]))


def _feld(B, R, T, L, frei, uv_von, neuer, E, P, voll=0):
    """Polygone eines Felds: Raster (TFI) bei gleichen Gegenseiten, sonst
    Uebergang 3:1, sonst frei (step2.ebene); jedes Ergebnis wird geprueft.
    Rueckgabe (Polygone, Art); RasterError, wenn nichts geht."""
    # gleiche Gegenseiten: Raster, auch wenn solve das Feld abgelehnt hatte
    # (die Paritaet kann es danach ausgeglichen haben)
    if len(B) == len(T) and len(L) == len(R):
        b_, r_, t_, l_ = ([uv_von(i) for i in s_] for s_ in (B, R, T, L))
        g = P.tfi(b_, r_, t_, l_, P.cumulative(b_), P.cumulative(r_),
                  P.cumulative(t_), P.cumulative(l_))
        if not P.folds(g):
            nx, ny = len(B) - 1, len(L) - 1
            ids_g = []
            for j in range(ny + 1):
                zeile = []
                for i in range(nx + 1):
                    if j == 0:
                        zeile.append(B[i])
                    elif j == ny:
                        zeile.append(T[i])
                    elif i == 0:
                        zeile.append(L[j])
                    elif i == nx:
                        zeile.append(R[j])
                    else:
                        zeile.append(neuer(g[j][i]))
                ids_g.append(zeile)
            out = [(ids_g[j][i], ids_g[j][i + 1], ids_g[j + 1][i + 1], ids_g[j + 1][i])
                   for j in range(ny) for i in range(nx)]
            if _gut(out, uv_von):
                return out, "raster"
    if len(L) == len(R) and len(B) != len(T):
        q_ = _uebergang(B, R, T, L, uv_von, neuer, voll)
        if q_ is not None and _gut(q_, uv_von):
            return q_, "uebergang"
        import os as _os
        if _os.environ.get("QK_RASTER_DEBUG"):
            print("UEBERGANG", "None" if q_ is None else "nicht gut", len(B) - 1, len(T) - 1, len(L) - 1,
                  "B", [tuple(round(c, 2) for c in uv_von(i)) for i in B],
                  "T", [tuple(round(c, 2) for c in uv_von(i)) for i in T],
                  "L", [tuple(round(c, 2) for c in uv_von(i)) for i in L],
                  "R", [tuple(round(c, 2) for c in uv_von(i)) for i in R])
    if len(B) == len(T) and len(L) != len(R):
        q_ = _uebergang(R, list(reversed(T)), L, list(reversed(B)), uv_von, neuer, voll)
        if q_ is not None and _gut(q_, uv_von):
            return q_, "uebergang"
    if ZWEI_UEBERGAENGE and len(B) != len(T) and len(L) != len(R):
        # neue Punkte erst bei Erfolg anlegen (vorlaeufig negative Nummern)
        vorl: list = []

        def neuer_v(p):
            vorl.append(p)
            return -len(vorl)

        def uv_v(i):
            return vorl[-i - 1] if i < 0 else uv_von(i)
        q_ = _zwei_uebergaenge(B, R, T, L, uv_v, neuer_v, voll)
        if q_ is not None and _gut(q_, uv_v):
            neu_ = {}
            for q in q_:
                for i in q:
                    if i < 0 and i not in neu_:
                        neu_[i] = neuer(vorl[-i - 1])
            return [tuple(neu_.get(i, i) for i in q) for q in q_], "uebergang"
    rand = B + R[1:] + list(reversed(T))[1:] + list(reversed(L))[1:-1]
    try:
        return _frei(rand, uv_von, neuer, E), "frei"
    except RasterError:
        pass
    import os as _os
    if _os.environ.get("QK_RASTER_DEBUG"):
        print("FELD", len(B) - 1, len(R) - 1, len(T) - 1, len(L) - 1, "frei", frei)
        for nm, s_ in (("B", B), ("R", R), ("T", T), ("L", L)):
            print("   ", nm, [tuple(round(c, 2) for c in uv_von(i)) for i in s_])
    raise RasterError("Feld laesst sich nicht vernetzen")


#: Ab 1.48.1: Feld mit zwei ungleichen Seitenpaaren (z.B. dichter Bogen
#: an einer Seite, wenige Abschnitte gegenueber, und auch links/rechts
#: verschieden) in zwei Baender teilen: erst ein Uebergang quer, dann einer
#: laengs -- statt frei (Dreiecke gepaart). GEMESSEN (Testkoerper
#: Bogenplatte, 11.10.2026): Felder am Fenster mit Seiten 12/3/3/6 und
#: 14/4/2/5 wurden frei vernetzt.
ZWEI_UEBERGAENGE = True


def _zwei_uebergaenge(B, R, T, L, uv_von, neuer, voll=0):
    """Feld mit len(B) != len(T) und len(L) != len(R): Band an der dichten
    Seite von B/T mit k Reihen (Uebergang auf die duennere Zahl), der Rest
    hat dann gleiche Ober- und Unterseite und baut quer ab. Rueckgabe
    Polygone oder None."""
    from . import patch as P
    nb, nt, nl, nr = len(B) - 1, len(T) - 1, len(L) - 1, len(R) - 1
    if nb < nt:                                 # oben dichter: spiegeln
        q_ = _zwei_uebergaenge(T, R[::-1], B, L[::-1], uv_von, neuer, voll)
        return None if q_ is None else [tuple(reversed(q)) for q in q_]
    if min(nl, nr) < 2:
        return None
    b_, r_, t_, l_ = ([uv_von(i) for i in s_] for s_ in (B, R, T, L))
    f = _coons(b_, r_, t_, l_)
    sl, sr = P.cumulative(l_), P.cumulative(r_)
    xt = P.cumulative(t_)
    k_min = _reihen(nb, nt)
    for k in range(max(1, k_min), min(nl, nr)):
        # Linie quer in Hoehe k (Knoten L[k] -> R[k]), so viele Abschnitte
        # wie T, Lage der Punkte wie auf T
        y0, y1 = sl[k], sr[k]
        H = [L[k]] + [neuer(f(xt[i], y0 + (y1 - y0) * xt[i])) for i in range(1, nt)] + [R[k]]
        unten = _uebergang(B, R[:k + 1], H, L[:k + 1], uv_von, neuer, voll)
        if unten is None:
            continue
        oben_L, oben_R = L[k:], R[k:]
        oben = _uebergang(oben_R, list(reversed(T)), oben_L, list(reversed(H)), uv_von, neuer, voll)
        if oben is None:
            continue
        return unten + oben
    return None


def _params_von_bis(params, ta, tb):
    """Teilung einer Kante von ta bis tb (in dieser Richtung): die Knoten
    zwischen den naechsten Knoten zu ta und tb -- ta, tb koennen um
    Rundungsfehler neben den Knoten liegen."""
    ps = sorted(params)
    ia = min(range(len(ps)), key=lambda q: abs(ps[q] - ta))
    ib = min(range(len(ps)), key=lambda q: abs(ps[q] - tb))
    out = ps[min(ia, ib):max(ia, ib) + 1]
    if tb < ta:
        out.reverse()
    return out


def _kreuz_bauen(lay, kn, kette, neuer, uv_von):
    """Knotenlisten (B, R, T, L) aller Felder des Kreuzrasters."""
    X, Y = lay["X"], lay["Y"]
    zahl = {nm: lay["zahlen"][("c", ci)] for ci, nm in lay["sehnen"]}
    umlaeufe = lay["umlaeufe"]
    gk: Dict[Tuple[int, int], int] = {}
    cache: Dict[tuple, List[int]] = {}

    def rand_knoten(name, ende):
        r, i, ta, tb = lay["rand"][name]
        return kn(umlaeufe[r].teile[i][0], ta if ende == 0 else tb)

    def gnode(i, j):
        if (i, j) in gk:
            return gk[(i, j)]
        for name, ende in ((("h", i, j), 0), (("h", i - 1, j), 1),
                           (("v", i, j), 0), (("v", i, j - 1), 1)):
            if name in lay["rand"]:
                gk[(i, j)] = rand_knoten(name, ende)
                return gk[(i, j)]
        gk[(i, j)] = neuer(_uvp(lay, X[i], Y[j]))
        return gk[(i, j)]

    def linie(a, b, m, anteile=None):
        pa, pb = uv_von(a), uv_von(b)
        fs = anteile or [j / float(m) for j in range(m + 1)]
        return [a] + [neuer((pa[0] + (pb[0] - pa[0]) * fs[j],
                             pa[1] + (pb[1] - pa[1]) * fs[j]))
                      for j in range(1, m)] + [b]
    o0, ex_, ey_ = lay["rahmen"]

    def lokal(i_, k_):
        p_ = uv_von(i_)
        d_ = (p_[0] - o0[0], p_[1] - o0[1])
        return d_[0] * ex_[0] + d_[1] * ex_[1] if k_ == 0 else d_[0] * ey_[0] + d_[1] * ey_[1]
    verteilung: Dict[tuple, list] = {}

    def anteile_von(name, m):
        """Teilung einer Sehne wie die Randstrecken derselben Spalte
        (h) bzw. Zeile (v) mit gleicher Zahl -- die Linien laufen dann
        gerade durch, auch wenn ein Nachbar den Rand ungleich geteilt hat."""
        key = (name[0], name[1] if name[0] == "h" else name[2], m)
        if key in verteilung:
            return verteilung[key]
        summe, n_ = None, 0
        for nm, _v in lay["rand"].items():
            if nm[0] != name[0] or (nm[1] if nm[0] == "h" else nm[2]) != key[1]:
                continue
            ids_ = seg(nm)
            if len(ids_) != m + 1:
                continue
            k_ = 0 if nm[0] == "h" else 1
            w_ = [lokal(i_, k_) for i_ in ids_]
            L_ = w_[-1] - w_[0]
            if abs(L_) <= 0:
                continue
            fs = [(w - w_[0]) / L_ for w in w_]
            if any(fs[q + 1] <= fs[q] for q in range(m)):
                continue
            summe = fs if summe is None else [a_ + b_ for a_, b_ in zip(summe, fs)]
            n_ += 1
        verteilung[key] = [x / n_ for x in summe] if n_ else None
        return verteilung[key]

    def seg(name):
        """Knoten einer Zellkante, h: links -> rechts, v: unten -> oben."""
        if name in cache:
            return cache[name]
        if name in lay["rand"]:
            r, i, ta, tb = lay["rand"][name]
            o = umlaeufe[r].teile[i][0]
            ps = _params_von_bis(o["rec"]["params"], ta, tb)
            ids_ = [kn(o, p_) for p_ in ps]
        else:
            a = gnode(name[1], name[2])
            b = gnode(name[1] + 1, name[2]) if name[0] == "h" else \
                gnode(name[1], name[2] + 1)
            ids_ = linie(a, b, zahl[name], anteile_von(name, zahl[name]))
        cache[name] = ids_
        return ids_

    def kette_aus(namen, rueck=False):
        out = []
        for nm in namen:
            ids_ = seg(nm)
            if rueck:
                ids_ = list(reversed(ids_))
            out += ids_ if not out else ids_[1:]
        return out
    felder = []
    for (i, j) in lay["zellen"]:
        felder.append((seg(("h", i, j)), seg(("v", i + 1, j)),
                       seg(("h", i, j + 1)), seg(("v", i, j))))
    for hb, h in enumerate(lay["rund"]):
        ia_, ib_ = h["spalten"]
        ja_, jb_ = h["zeilen"]
        S = [kette_aus([("h", i, ja_) for i in range(ia_, ib_)]),
             kette_aus([("v", ib_, j) for j in range(ja_, jb_)]),
             kette_aus([("h", i, jb_) for i in reversed(range(ia_, ib_))], True),
             kette_aus([("v", ia_, j) for j in reversed(range(ja_, jb_))], True)]
        l = umlaeufe[h["r"]]
        lp = h["punkte"]
        H = [kette(l, lp[(q + 1) % 4], lp[q]) for q in range(4)]
        ecke_l = [H[(q - 1) % 4][0] for q in range(4)]
        if _radial():
            # zwei Ringe (siehe _kreuz_felder): inneres Viereck auf dem Weg
            # Lochpunkt -> Rechteckecke
            ecke_b = [S[q][0] for q in range(4)]
            # innerer Ring = Loch um die Breite w nach aussen versetzt
            # (konzentrisch, die Halteschleife), w = INNEN x schmalster Rand
            bb_, bx_ = h["bb"], h["box"]
            c_ = _uvp(lay, 0.5 * (bb_[0] + bb_[2]), 0.5 * (bb_[1] + bb_[3]))
            w_ = INNEN * min(bb_[0] - bx_[0], bb_[1] - bx_[1], bx_[2] - bb_[2], bx_[3] - bb_[3])

            def aus(i_):
                p_ = uv_von(i_)
                d_ = (p_[0] - c_[0], p_[1] - c_[1])
                L_ = math.hypot(*d_) or 1.0
                return (c_[0] + d_[0] * (L_ + w_) / L_, c_[1] + d_[1] * (L_ + w_) / L_)
            innen = [neuer(aus(ecke_l[q])) for q in range(4)]
            inn = []
            for q in range(4):
                m_ = zahl[("inn", hb, q)]
                hq = list(reversed(H[q]))
                if m_ == len(hq) - 1:
                    inn.append([innen[q]] + [neuer(aus(i_)) for i_ in hq[1:-1]]
                               + [innen[(q + 1) % 4]])
                else:
                    inn.append(linie(innen[q], innen[(q + 1) % 4], m_))
            con1 = [linie(innen[q], ecke_l[q], zahl[("con1", hb, q)]) for q in range(4)]
            prof = []
            for q in range(4):
                K_ = zahl[("con2", hb, q)]
                prof.append(_stufen(
                    _laenge([uv_von(i) for i in inn[q]]), len(inn[q]) - 1,
                    _laenge([uv_von(i) for i in S[q]]), len(S[q]) - 1, K_, 0))
            con2 = []
            for q in range(4):
                K_ = zahl[("con2", hb, q)]
                a_ = _ring_anteile([x for x in (prof[q], prof[(q - 1) % 4])
                                    if x and len(x) == K_ + 1])
                con2.append(linie(ecke_b[q], innen[q], K_,
                                  None if a_ is None else [1.0 - x for x in reversed(a_)]))
            for q in range(4):
                felder.append((inn[q], con1[(q + 1) % 4], list(reversed(H[q])), con1[q]))
                felder.append(("loch", S[q], con2[(q + 1) % 4], inn[q], con2[q]))
            continue
        prof = []
        for q in range(4):
            K_ = zahl[("con", hb, q)]
            prof.append(_stufen(
                _laenge([uv_von(i) for i in H[q]]), len(H[q]) - 1,
                _laenge([uv_von(i) for i in S[q]]), len(S[q]) - 1, K_, _halte()))
        con = []
        for q in range(4):
            K_ = zahl[("con", hb, q)]
            # Sehne vom Rechteck zum Loch; Profil der Felder q und q - 1
            a_ = _ring_anteile([x for x in (prof[q], prof[(q - 1) % 4])
                                if x and len(x) == K_ + 1])
            con.append(linie(S[q][0], ecke_l[q], K_,
                             None if a_ is None else [1.0 - x for x in reversed(a_)]))
        for q in range(4):
            felder.append(("loch", S[q], con[(q + 1) % 4], list(reversed(H[q])), con[q]))
    aussen = umlaeufe[0]
    for kv in lay.get("kurven", ()):
        ring_ = kette(aussen, kv["a"], kv["b"])
        for name, rueck in kv["pfad"]:
            ids_ = seg(name)
            ids_ = list(reversed(ids_)) if rueck else list(ids_)
            if ids_[0] != ring_[-1]:
                raise RasterError("Weg um Bogen reisst")
            ring_ += ids_[1:]
        if ring_[-1] != ring_[0]:
            raise RasterError("Weg um Bogen nicht geschlossen")
        felder.append(("ring", ring_[:-1]))
    return felder



def build(k, deflection) -> dict:
    """Netz einer Ebene mit k["raster"] im Format von step2.ebene.build.
    RasterError, wenn etwas nicht passt (dann step2.ebene)."""
    from . import ebene as E
    from . import patch as P
    lay = k.get("raster")
    if not lay:
        raise RasterError("kein Raster")
    ad = k["surface"]
    points: list = []
    uvs: list = []
    uv_rand: list = []                      # gewoelbt: UV der Randknoten
    gewoelbt = k.get("abb") is not None
    edges = []
    knoten: Dict[Tuple[int, float], int] = {}     # (id(rec), t) -> Knoten
    loops_ids: List[List[int]] = []
    for occs in k["loops"]:
        loop: List[int] = []
        for i, o in enumerate(occs):
            rec = o["rec"]
            params = rec.get("params")
            if not params or len(params) < 2:
                raise RasterError("Kante ohne Teilung")
            ids: List[Optional[int]] = [None] * len(params)
            order = list(range(len(params)))
            if o["rev"]:
                order.reverse()
            for pos_, j in enumerate(order):
                if pos_ == 0 and loop:
                    ids[j] = loop[-1]
                elif pos_ == len(order) - 1 and i == len(occs) - 1:
                    ids[j] = loop[0]
                else:
                    q = o["c2"].Value(params[j])
                    ids[j] = len(points)
                    points.append(rec["curve"].Value(params[j]))
                    uvs.append((q.X(), q.Y()))
                    if gewoelbt:
                        q2 = o["c2_uv"].Value(params[j])
                        uv_rand.append((q2.X(), q2.Y()))
                    loop.append(ids[j])
                knoten[(id(rec), round(params[j], 12))] = ids[j]
            edges.append((o["edge"], ids, list(params)))
        loops_ids.append(loop)

    def kn(occ, t):
        rec = occ["rec"]
        key = (id(rec), round(t, 12))
        if key in knoten:
            return knoten[key]
        best = min(rec["params"], key=lambda x: abs(x - t))
        return knoten[(id(rec), round(best, 12))]

    def kette(umlauf, a, b):
        """Knoten von Teilpunkt a bis b in Umlaufrichtung."""
        out = []
        for o, t0, t1 in _stuecke_einer_seite(umlauf, a, b):
            ps = _params_von_bis(o["rec"]["params"], t0, t1)
            ids_ = [kn(o, p_) for p_ in ps]
            out += ids_ if not out else ids_[1:]
        return out

    aussen = lay["umlaeufe"][0]
    sp = lay["teil"].get(0)
    # Die vier Seiten des Aussenrands nur fuer Viereck, Scheibe und Ring --
    # ein Fluss-Layout hat beliebig viele Teilpunkte. GEMESSEN (Kundenteil
    # Kundenmodell, 12.10.2026): eine Ebene mit drei Raendern hatte im Fluss-Layout
    # weniger als vier, IndexError statt Raster.
    A = [kette(aussen, sp[i], sp[(i + 1) % 4]) for i in range(4)] \
        if sp and len(sp) >= 4 and lay["art"] not in ("fluss", "kreuz") \
        else None
    neu_uv: List[Tuple[float, float]] = []
    basis = len(uvs)

    def neuer(p):
        neu_uv.append(p)
        return basis + len(neu_uv) - 1

    def uv_von(i):
        return uvs[i] if i < basis else neu_uv[i - basis]
    sehne_knoten: Dict[object, List[int]] = {}

    def zahl_von(name):
        return lay["zahlen"][("c", [ci for ci, nm in lay["sehnen"] if nm == name][0])]

    def sehne(name, a_id, b_id, anteile=None):
        m = zahl_von(name)
        pa, pb = uv_von(a_id), uv_von(b_id)
        fs = anteile if anteile and len(anteile) == m + 1 else [j / float(m) for j in range(m + 1)]
        ids_ = [a_id] + [neuer((pa[0] + (pb[0] - pa[0]) * fs[j],
                                pa[1] + (pb[1] - pa[1]) * fs[j]))
                         for j in range(1, m)] + [b_id]
        sehne_knoten[name] = ids_
        return ids_
    felder = []                                   # (B, R, T, L) Knotenlisten
    if lay["art"] == "fluss":
        from . import ebene_fluss as _fl
        zahl_fl = {nm: lay["zahlen"][("c", ci)] for ci, nm in lay["sehnen"]}
        try:
            felder = _fl.felder_bauen(lay, kn, kette, neuer, lambda nm: zahl_fl[nm])
        except _fl.FlussError as exc:
            raise RasterError(str(exc))
    elif lay["art"] == "kreuz":
        felder = _kreuz_bauen(lay, kn, kette, neuer, uv_von)
    elif lay["art"] == "viereck":
        felder.append((A[0], A[1], list(reversed(A[2])), list(reversed(A[3]))))
    elif lay["art"] == "scheibe":
        ecke = [A[i][0] for i in range(4)]
        q = [neuer(p) for p in lay["kern"]]
        inn = [sehne(("inn", i), q[i], q[(i + 1) % 4]) for i in range(4)]
        felder.append((inn[0], inn[1], list(reversed(inn[2])), list(reversed(inn[3]))))
        if _radial():
            pts_ = [uv_von(i) for i in ecke]
            m_ = (sum(p[0] for p in pts_) / 4.0, sum(p[1] for p in pts_) / 4.0)
            w_ = INNEN * min(_len(_sub(uv_von(ecke[i]), uv_von(q[i]))) for i in range(4))

            def ein(i_):
                p_ = uv_von(i_)
                d_ = (p_[0] - m_[0], p_[1] - m_[1])
                L_ = math.hypot(*d_) or 1.0
                f_ = max(0.0, (L_ - w_) / L_)
                return (m_[0] + d_[0] * f_, m_[1] + d_[1] * f_)
            p1 = [neuer(ein(ecke[i])) for i in range(4)]
            ring1 = []
            for i in range(4):
                n_ = zahl_von(("ring1", i))
                if n_ == len(A[i]) - 1:
                    ring1.append([p1[i]] + [neuer(ein(j)) for j in A[i][1:-1]] + [p1[(i + 1) % 4]])
                else:
                    ring1.append(sehne(("ring1", i), p1[i], p1[(i + 1) % 4]))
            rad1 = [sehne(("rad1", i), ecke[i], p1[i]) for i in range(4)]
            prof = [_stufen(_laenge([uv_von(j) for j in ring1[i]]), len(ring1[i]) - 1,
                            _laenge([uv_von(j) for j in inn[i]]), len(inn[i]) - 1,
                            zahl_von(("rad2", i)), 0) for i in range(4)]
            rad2 = []
            for i in range(4):
                a_ = _ring_anteile([x for x in (prof[i], prof[(i - 1) % 4])
                                    if x and len(x) == zahl_von(("rad2", i)) + 1])
                rad2.append(sehne(("rad2", i), p1[i], q[i], a_))
            for i in range(4):
                felder.append((A[i], rad1[(i + 1) % 4], ring1[i], rad1[i]))
                felder.append(("loch", ring1[i], rad2[(i + 1) % 4], inn[i], rad2[i]))
        else:
            rad = [sehne(("rad", i), ecke[i], q[i]) for i in range(4)]
            for i in range(4):
                felder.append(("loch", A[i], rad[(i + 1) % 4], inn[i], rad[i]))
    elif lay["art"] == "ring":
        loch = lay["umlaeufe"][1]
        lp = lay["teil"][1]
        H = [kette(loch, lp[(i + 1) % 4], lp[i]) for i in range(4)]   # Uhrzeigersinn
        ecke_a = [A[i][0] for i in range(4)]
        ecke_l = [H[(i - 1) % 4][0] for i in range(4)]                # lp[i]
        if RADIAL and RING_ZWEI:
            lpts = [uv_von(i) for i in sum((list(h_) for h_ in H), [])]
            c_ = (sum(p[0] for p in lpts) / len(lpts), sum(p[1] for p in lpts) / len(lpts))
            w_ = INNEN * min(_len(_sub(uv_von(ecke_a[i]), uv_von(ecke_l[i]))) for i in range(4))

            def aus(i_):
                p_ = uv_von(i_)
                d_ = (p_[0] - c_[0], p_[1] - c_[1])
                L_ = math.hypot(*d_) or 1.0
                return (c_[0] + d_[0] * (L_ + w_) / L_, c_[1] + d_[1] * (L_ + w_) / L_)
            p1 = [neuer(aus(ecke_l[i])) for i in range(4)]
            ring1 = []
            for i in range(4):
                hq = list(reversed(H[i]))
                if zahl_von(("ring1", i)) == len(hq) - 1:
                    ring1.append([p1[i]] + [neuer(aus(j)) for j in hq[1:-1]] + [p1[(i + 1) % 4]])
                else:
                    ring1.append(sehne(("ring1", i), p1[i], p1[(i + 1) % 4]))
            con1 = [sehne(("con1", i), p1[i], ecke_l[i]) for i in range(4)]
            prof = [_stufen(_laenge([uv_von(j) for j in ring1[i]]), len(ring1[i]) - 1,
                            _laenge([uv_von(j) for j in A[i]]), len(A[i]) - 1,
                            zahl_von(("con2", i)), 0) for i in range(4)]
            con2 = []
            for i in range(4):
                K_ = zahl_von(("con2", i))
                a_ = _ring_anteile([x for x in (prof[i], prof[(i - 1) % 4]) if x and len(x) == K_ + 1])
                con2.append(sehne(("con2", i), ecke_a[i], p1[i],
                                  None if a_ is None else [1.0 - x for x in reversed(a_)]))
            for i in range(4):
                felder.append(("loch", A[i], con2[(i + 1) % 4], ring1[i], con2[i]))
                felder.append((ring1[i], con1[(i + 1) % 4], list(reversed(H[i])), con1[i]))
        else:
            con = [sehne(("con", i), ecke_a[i], ecke_l[i]) for i in range(4)]
            for i in range(4):
                felder.append(("loch", A[i], con[(i + 1) % 4], list(reversed(H[i])), con[i]))
    polys = []
    frei_felder = lay.get("frei_felder") or set()
    zahl_frei = 0
    polys_frei = 0
    herkunft = []
    for fi, feld_ in enumerate(felder):
        if feld_[0] == "ring":
            q_ = _frei(list(feld_[1]), uv_von, neuer, E)
            if _DEBUG_FELDER is not None:
                _DEBUG_FELDER.append(("frei_layout", [[uv_von(i) for i in q] for q in q_], [len(feld_[1])]))
            GRUENDE["Feld bogen"] = GRUENDE.get("Feld bogen", 0) + 1
            zahl_frei += 1
            polys_frei += len(q_)
            polys.extend(q_)
            continue
        voll = 0
        if feld_[0] == "loch":
            feld_ = feld_[1:]
            voll = 0 if _radial() else _halte()
        B, R, T, L = (list(x) for x in feld_)
        if B[0] != L[0] or B[-1] != R[0] or T[0] != L[-1] or T[-1] != R[-1]:
            import os as _os
            if _os.environ.get("QK_RASTER_DEBUG"):
                print("   ECKEN Feld", fi, "von", len(felder), "Zellen", lay.get("zellen", [])[fi:fi + 1])
                for nm, s_ in (("B", B), ("R", R), ("T", T), ("L", L)):
                    print("   ECKEN", nm, s_, [tuple(round(c, 3) for c in uv_von(i)) for i in s_])
            raise RasterError("Ecken passen nicht")
        q_, art_ = _feld(B, R, T, L, fi in frei_felder, uv_von, neuer, E, P, voll)
        if _DEBUG_FELDER is not None:
            _DEBUG_FELDER.append((art_, [[uv_von(i) for i in q] for q in q_],
                                  [len(B) - 1, len(R) - 1, len(T) - 1, len(L) - 1]))
        GRUENDE["Feld " + art_] = GRUENDE.get("Feld " + art_, 0) + 1
        GRUENDE["Dreiecke " + art_] = GRUENDE.get("Dreiecke " + art_, 0) + sum(
            1 for q in q_ if len(q) == 3)
        import os as _os
        if _os.environ.get("QK_RASTER_DEBUG") and any(len(q) == 3 for q in q_):
            print("DREIECK", art_, "Feld", fi, "Seiten", len(B) - 1, len(R) - 1, len(T) - 1, len(L) - 1,
                  "frei" if fi in frei_felder else "", "soll", (lay.get("soll_seiten") or [None] * (fi + 1))[fi])
        if art_ != "raster":
            zahl_frei += 1
        if art_ == "frei":
            polys_frei += len(q_)
        polys.extend(q_)
        herkunft.extend((fi, q__) for q__ in q_)
    alle = list(uvs) + neu_uv
    # Rand des Netzes = Raender der Flaeche (sonst haengt ein Knoten am
    # Rand, den die Kante nicht hat -- verify nimmt die Flaeche dann ab)
    zaehl: Dict[Tuple[int, int], int] = {}
    for p_ in polys:
        for a_, b_ in zip(p_, p_[1:] + p_[:1]):
            kk = (min(a_, b_), max(a_, b_))
            zaehl[kk] = zaehl.get(kk, 0) + 1
    soll_rand = set()
    for l_ in loops_ids:
        for a_, b_ in zip(l_, l_[1:] + l_[:1]):
            soll_rand.add((min(a_, b_), max(a_, b_)))
    ist_rand = {kk for kk, n_ in zaehl.items() if n_ == 1}
    if ist_rand != soll_rand or any(n_ > 2 for n_ in zaehl.values()):
        import os as _os
        if _os.environ.get("QK_RASTER_DEBUG"):
            print("RAND", [[tuple(round(c, 3) for c in alle[i]) for i in kk]
                           for kk in ist_rand ^ soll_rand][:8])
            for kk in list(ist_rand - soll_rand)[:4]:
                print("   NUR IM NETZ", kk, [fi_ for fi_, q__ in herkunft if kk[0] in q__ and kk[1] in q__])
        raise RasterError("Rand passt nicht")
    # Umlauf wie die Raender (aussen gegen den Uhrzeigersinn)
    def fl(p):
        return 0.5 * sum(alle[p[i - 1]][0] * alle[p[i]][1]
                         - alle[p[i]][0] * alle[p[i - 1]][1] for i in range(len(p)))
    if any(fl(p) <= 0 for p in polys):
        raise RasterError("Polygon verkehrt")
    tris = [(p[0], p[q], p[q + 1]) for p in polys for q in range(1, len(p) - 1)]
    ist = sum(0.5 * E._orient(alle[a], alle[b], alle[c]) for a, b, c in tris)
    fl_ = sorted((abs(_flaeche([uvs[i] for i in l])) for l in loops_ids),
                 reverse=True)
    soll = fl_[0] - sum(fl_[1:]) if fl_ else 0.0
    if abs(ist - soll) > 1e-6 * max(abs(soll), 1e-12):
        raise RasterError("deckt die Flaeche nicht (%.6g statt %.6g)" % (ist, soll))
    for u, v in neu_uv:
        points.append(ad.Value(u, v))
    k["variante"] = "raster_" + lay["art"]
    k["raster_frei"] = zahl_frei
    # Polygone, Dreiecke, Polygone aus frei vernetzten Feldern (Probelauf)
    k["raster_stat"] = (len(polys), sum(1 for p in polys if len(p) == 3), polys_frei,
                        _splitter(polys, alle))
    netz = {"points": points, "uv": [tuple(p) for p in alle], "triangles": tris,
            "loops": [tuple(l) for l in polys],
            "loops_quads": [tuple(l) for l in polys], "edges": edges}
    if gewoelbt:
        # Randknoten zuerst (wie in `alle`), dann die neuen
        if len(uv_rand) != len(uvs):
            raise RasterError("gewoelbt: Rand passt nicht")
        E.gewoelbt_fertig(k, netz, uv_rand, deflection)
    return netz
