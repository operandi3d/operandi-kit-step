"""step2.patch -- vierseitige Flaechen als Raster (qk_cad 1.46).

Freiformflaechen (B-Spline, Extrusion, Rotation) und runde Flaechen, die
weder Rechteck (step2.grid) noch getrimmter Zylinder (step2.trim) sind,
haben in Produktmodellen meist VIER Seiten: vier Ecken, an denen der Rand
deutlich knickt, dazwischen je eine oder wenige Kanten. GEMESSEN
(10.10.2026, Kundenmodell, 14 Prototypen): 64 500 der 92 500 Dreiecke im Modus
quads liegen auf solchen Flaechen, B-Spline allein 52 500.

So wird vernetzt:

* **Ecken** sind Stellen im Umlauf, an denen die Tangente in 3D um mehr
  als CORNER_DEG knickt. Genau vier, ein Rand, keine Naht, kein Pol.
* **Gegenueberliegende Seiten bekommen gleich viele Punkte.** Jede Kante
  hat einen Bedarf aus Kruemmung und Toleranz (wie BRepMesh an Kanten:
  halber Winkel, halbe Deflection). Die Zahlen werden ueber alle
  Flaechen abgestimmt (`solve`): Seite 0 = Seite 2, Seite 1 = Seite 3,
  jede Kante mindestens ihr Bedarf. Kreise (step2.grid) und Kanten
  anderer Rasterflaechen stehen fest.
* **Das Innere** ist eine transfinite Interpolation (TFI) der vier Seiten
  in (u, v). Punkte auf der Flaeche; Pfeil und Winkel im Inneren werden
  geprueft und erhoehen die Zahl, wo noetig.
* **Ablegen** wie step2.grid: vor BRepMesh, BRepMesh uebernimmt die
  Kantenpunkte fuer die Nachbarn; Nachpruefung danach.

Grundsatz: VERLAESSLICHKEIT. Was nicht passt (Faltung, unvereinbare
Zahlen, Abweichung), bleibt bei BRepMesh.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

#: Ab 1.48.0 f: auch EBENEN mit vier Seiten als Raster (TFI) -- gerade,
#: geordnete Reihen wie von Hand; die Teilung gegenueberliegender Seiten wird
#: wie bei den uebrigen Flaechen abgestimmt, Loops laufen ueber die Kanten
#: in die Nachbarflaechen weiter.
EBENEN = False

#: Knick im Umlauf (Grad), ab dem eine Stelle als Ecke zaehlt.
CORNER_DEG = 30.0
#: Freie Kanten werden auf die Toleranz der FLAECHE geteilt, nicht auf die
#: halbe (BRepMesh an Kanten, Kreise in step2.grid): Im Raster sind Rand-
#: und Innenlinien gleichartig, und jede Randlinie wird zur Spalte durch
#: die ganze Flaeche (siehe auch step2.trim.TRIM_DEFLECTION).
EDGE_FACTOR = 1.0
#: Ein Abschnitt darf um diesen Bruchteil eines Segments zu lang sein.
SEGMENT_SLACK = 0.05
#: Hoechstens so viele Segmente je Seite; darueber bleibt die Flaeche bei
#: BRepMesh (eine Kopplung, die sich hochschaukelt).
MAX_SEGMENTS = 400
#: Eine freie Kante bekommt fuer den Ausgleich gegenueberliegender Seiten
#: hoechstens so viel mal ihren Bedarf (mindestens zwei mehr). Darueber
#: gleicht die Flaeche mit einer Reihe Dreiecke aus (siehe `solve`).
CAP_RATIO = 1.5
#: Stichproben je Kante fuer den Bedarf (mehr, wenn sie viele Segmente
#: braucht).
SAMPLES = 64
#: Raster fuer die Schaetzung des Bedarfs im Inneren (die Pruefung nach
#: dem Abstimmen faengt, was diese Schaetzung uebersieht).
PROBE = 12
#: So viele Zellen je Flaeche werden nach dem Abstimmen auf Pfeil und
#: Winkel geprueft (gleichmaessig verteilt).
CHECK_CELLS = 250
#: Runden aus Abstimmen und Pruefen; danach bleibt eine Flaeche, die noch
#: zu grob ist, bei BRepMesh.
RUNDEN = 5
#: Groesste Luecke zwischen den Parameterkurven an einem Kantenstoss, als
#: Anteil der Ausdehnung in (u, v).
UV_GAP = 5e-3
#: Eine Seite laeuft auf einer Parameterlinie, wenn sie sich in u oder v
#: hoechstens um diesen Anteil der Ausdehnung aendert. Liegen drei Seiten
#: so und die vierte um mindestens SCHRAEG schraeg, bleibt die Flaeche dem
#: beschnittenen Raster (step2.clip). 0 schaltet das ab.
ISO_TOL = 0.02
SCHRAEG = 0.04


#: Versuch 1.65 (aus): ein ungleiches Seitenpaar ueber Uebergaenge 3:1
#: abbauen (wie step2.ebene_raster) statt in einer Reihe Dreiecke
#: (`bruecke`); das andere Paar bekommt dafuer so viele Reihen, wie der
#: Abbau braucht. GEMESSEN (Kundenmodell, Kaefig 2, 23.10.2026): 232
#: Dreiecke weniger auf gewoelbten Flaechen, aber Flaeche mit
#: Normalenfehler > 3 Grad 415 -> 489 mm2, unruhig 3010 -> 3250 mm2 -- die
#: Pole der 3:1-Muster verteilen sich ueber die gewoelbte Flaeche, die eine
#: Reihe Dreiecke am Rand stoert die Reflexion weniger. Darum aus.
ABBAU = False


class PatchError(ValueError):
    """Die Flaeche passt nicht ins Schema; sie bleibt bei BRepMesh."""


# ------------------------------------------------------------ reine Rechnung
def corners(turns: Sequence[Optional[float]], limit: float) -> List[int]:
    """Indizes der Ecken: Knick > limit (Grad); None = unbekannt (Ecke)."""
    return [i for i, t in enumerate(turns) if t is None or t > limit]


def distribute(cum_s: Sequence[float], cum_rho: Sequence[float],
               n: int) -> List[float]:
    """Stellen (Index-Anteile in den Stichproben, 0..len-1) fuer n
    Segmente. `cum_s` Laenge ab Anfang, `cum_rho` Bedarf ab Anfang (beide
    an denselben Stichproben). Der Ueberschuss n - Bedarf wird gleichmaessig
    nach Laenge verteilt, so haelt jedes Segment seinen Bedarf."""
    total_s, total_r = cum_s[-1], cum_rho[-1]
    extra = max(0.0, n - total_r)
    if total_s <= 0.0:
        return [(len(cum_s) - 1) * k / float(n) for k in range(1, n)]
    g = [r + extra * s / total_s for r, s in zip(cum_rho, cum_s)]
    gesamt = g[-1]
    out = []
    j = 0
    for k in range(1, n):
        ziel = gesamt * k / float(n)
        while j < len(g) - 2 and g[j + 1] < ziel:
            j += 1
        d = g[j + 1] - g[j]
        t = 0.0 if d <= 0.0 else (ziel - g[j]) / d
        out.append(j + min(1.0, max(0.0, t)))
    return out


def need_of(total: float) -> int:
    return max(1, int(math.ceil(total - SEGMENT_SLACK)))


def density(kappa: float, d: float, a: float) -> float:
    """Punkte je Laenge fuer Kruemmung kappa: Pfeil d und Winkel a (wie
    GCPnts_TangentialDeflection: Bogen R * min(a, 2 acos(1 - d/R)))."""
    if kappa <= 0.0:
        return 0.0
    return max(kappa / a, math.sqrt(kappa / (8.0 * d)))


def polyline_need(pts, nrm, d: float, a: float) -> float:
    """Bedarf (Segmente) einer Linie aus Punkten und Flaechennormalen:
    Kruemmung aus dem Knick der Linie, Winkel auch aus dem Drehen der
    Normale."""
    n = len(pts)
    if n < 2:
        return 0.0

    def sub(p, q):
        return (p[0] - q[0], p[1] - q[1], p[2] - q[2])

    def norm(v):
        return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])

    def ang(u, v):
        lu, lv = norm(u), norm(v)
        if lu * lv <= 0.0:
            return 0.0
        c = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / (lu * lv)
        return math.acos(max(-1.0, min(1.0, c)))
    seg = [sub(pts[i + 1], pts[i]) for i in range(n - 1)]
    lang = [norm(s) for s in seg]
    rho = [0.0] * n
    for i in range(1, n - 1):
        l = 0.5 * (lang[i - 1] + lang[i])
        if l > 0.0:
            rho[i] = density(ang(seg[i - 1], seg[i]) / l, d, a)
    if n > 2:
        rho[0], rho[-1] = rho[1], rho[-2]
    total = 0.0
    for i in range(n - 1):
        r = max(rho[i], rho[i + 1])
        if nrm is not None and lang[i] > 0.0:
            r = max(r, ang(nrm[i], nrm[i + 1]) / (a * lang[i]))
        total += r * lang[i]
    return total


def cumulative(pts) -> List[float]:
    """Anteile 0..1 der Laenge entlang einer Punktfolge (2D oder 3D)."""
    s = [0.0]
    for p, q in zip(pts, pts[1:]):
        s.append(s[-1] + math.sqrt(sum((a - b) ** 2 for a, b in zip(p, q))))
    if s[-1] <= 0.0:
        return [i / float(max(1, len(pts) - 1)) for i in range(len(pts))]
    return [x / s[-1] for x in s]


def tfi(B, R, T, L, sB, sR, sT, sL):
    """Transfinite Interpolation. B (unten, links nach rechts), T (oben,
    links nach rechts), L (links, unten nach oben), R (rechts, unten nach
    oben): Punktlisten in (u, v), len(B) == len(T), len(L) == len(R),
    Ecken gemeinsam. s*: Anteile 0..1 entlang der Seiten. Rueckgabe:
    gitter[j][i] (j Zeile von unten, i Spalte von links)."""
    nx, ny = len(B) - 1, len(L) - 1
    c00, c10, c11, c01 = B[0], B[-1], T[-1], T[0]
    g = []
    for j in range(ny + 1):
        zeile = []
        for i in range(nx + 1):
            if j == 0:
                zeile.append(B[i])
                continue
            if j == ny:
                zeile.append(T[i])
                continue
            if i == 0:
                zeile.append(L[j])
                continue
            if i == nx:
                zeile.append(R[j])
                continue
            db, dl = sT[i] - sB[i], sR[j] - sL[j]
            nenner = 1.0 - dl * db
            x = (sB[i] + sL[j] * db) / nenner if abs(nenner) > 1e-12 else sB[i]
            y = sL[j] + x * dl
            p = []
            for k in (0, 1):
                p.append((1 - y) * B[i][k] + y * T[i][k] + (1 - x) * L[j][k]
                         + x * R[j][k]
                         - ((1 - x) * (1 - y) * c00[k] + x * (1 - y) * c10[k]
                            + x * y * c11[k] + (1 - x) * y * c01[k]))
            zeile.append((p[0], p[1]))
        g.append(zeile)
    return g


def _area2(a, b, c) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def folds(g, eps: float = 0.0) -> bool:
    """Kippt eine Zelle des Gitters in (u, v)? Alle Zellen muessen
    denselben Umlaufsinn haben (gegen den Uhrzeigersinn, im gespiegelten
    Arbeitsraum mit)."""
    gesamt = 0.0
    for j in range(len(g) - 1):
        for i in range(len(g[0]) - 1):
            a, b, c, d = g[j][i], g[j][i + 1], g[j + 1][i + 1], g[j + 1][i]
            gesamt += _area2(a, b, c) + _area2(a, c, d)
    sg = 1.0 if gesamt >= 0.0 else -1.0
    for j in range(len(g) - 1):
        for i in range(len(g[0]) - 1):
            a, b, c, d = g[j][i], g[j][i + 1], g[j + 1][i + 1], g[j + 1][i]
            if sg * (_area2(a, b, c) + _area2(a, c, d)) <= eps:
                return True
            if min(sg * _area2(a, b, c), sg * _area2(a, c, d)) <= eps and \
                    min(sg * _area2(a, b, d), sg * _area2(b, c, d)) <= eps:
                return True
    return False


def solve(patches, need: Dict[int, int], fixed: Dict[int, int],
          weight: Dict[int, float], cap_ratio: float = None,
          max_n: int = MAX_SEGMENTS):
    """Segmentzahlen je Kante.

    `patches`: {nr: (seiten, (m02, m13))} mit seiten = vier Listen von
    Kanten-Ids, m02/m13 Mindestzahl fuer das Paar 0/2 bzw. 1/3 (Inneres).
    `need`: Mindestzahl je freier Kante; `fixed`: feste Zahlen; `weight`:
    Laenge je freier Kante (wer zuerst mehr bekommt).

    Gegenueberliegende Seiten werden gleich gemacht, indem freie Kanten der
    kleineren Seite mehr Segmente bekommen -- aber hoechstens bis CAP_RATIO
    mal ihren Bedarf (sonst schaukelt sich eine Kette von Flaechen hoch,
    GEMESSEN Testmodell C 10.10.2026: 13 statt 7 Segmente auf einem
    Fluegel). Geht es nicht, bleibt das Paar UNGLEICH; die Flaeche gleicht
    dann in einer Reihe mit Dreiecken aus (`build`). Nur ein Paar je Flaeche
    darf ungleich sein.

    Rueckgabe (zahlen, ungleich, abgelehnt): ungleich {nr: {0 und/oder 1}}.
    """
    if cap_ratio is None:
        cap_ratio = CAP_RATIO
    # Grundzahl je Kante: ihr Bedarf und der Anteil am Bedarf des Inneren
    # jeder Flaeche, zu der sie gehoert. Der Deckel gilt darueber.
    def eigen_min(seiten, m, gegen):
        # Liegt gegenueber nur Festes (Kreis, Kante einer anderen
        # Rasterflaeche), ist dessen Zahl Teil des eigenen Bedarfs: eine
        # freie Kante gegenueber einem Kreis mit 64 Punkten bekommt 64,
        # ohne Deckel -- das ist keine Kette, die sich hochschaukelt.
        if all(e not in need for e in seiten[gegen]):
            return max(m, sum(fixed.get(e, 0) for e in seiten[gegen]))
        return m
    basis = dict(need)
    for seiten, mins in patches.values():
        for (a, b), m in (((0, 2), mins[0]), ((1, 3), mins[1])):
            for s_, gegen in ((seiten[a], b), (seiten[b], a)):
                frei = [e for e in s_ if e in need]
                if not frei:
                    continue
                fest_n = sum(fixed.get(e, 0) for e in s_ if e not in need)
                rest = max(0, eigen_min(seiten, m, gegen) - fest_n)
                gew = sum(weight.get(e, 1.0) for e in frei) or 1.0
                for e in frei:
                    anteil = int(math.ceil(rest * weight.get(e, 1.0) / gew))
                    basis[e] = max(basis[e], anteil)
    cap = {e: max(basis[e] + 2, int(math.ceil(basis[e] * cap_ratio)))
           for e in need}
    abgelehnt = set()
    for _runde in range(12):
        n = dict(need)
        n.update(fixed)
        aktiv = [p for p in patches if p not in abgelehnt]
        ungleich = {p: set() for p in aktiv}
        neu_ab = set()
        for _it in range(400):
            geaendert = False
            for p in aktiv:
                if p in neu_ab:
                    continue
                seiten, mins = patches[p]
                for pi, ((a, b), m) in enumerate((((0, 2), mins[0]),
                                                  ((1, 3), mins[1]))):
                    if pi in ungleich[p]:
                        continue
                    sa = sum(n[e] for e in seiten[a])
                    sb = sum(n[e] for e in seiten[b])
                    ziel = max(sa, sb, m)
                    for s_, summe, gegen in ((seiten[a], sa, b),
                                             (seiten[b], sb, a)):
                        fehlt = ziel - summe
                        if fehlt <= 0:
                            continue
                        # bis zum eigenen Bedarf ohne Deckel
                        eigen = max(0, eigen_min(seiten, m, gegen) - summe)
                        frei = [e for e in s_ if e not in fixed]
                        while fehlt > 0 and frei:
                            kand = [e for e in frei if eigen > 0
                                    or n[e] < cap[e]]
                            if not kand:
                                break
                            e = max(kand, key=lambda x: (weight.get(x, 1.0)
                                                         / n[x], -x))
                            n[e] += 1
                            fehlt -= 1
                            eigen -= 1
                            geaendert = True
                            if n[e] > max_n:
                                neu_ab.add(p)
                        if fehlt > 0:
                            ungleich[p].add(pi)
                if len(ungleich[p]) > 1:
                    neu_ab.add(p)
            if not geaendert:
                break
        else:
            # schaukelt: alle Flaechen mit offenen Paaren ablehnen
            for p in aktiv:
                seiten, mins = patches[p]
                for pi, (a, b) in enumerate(((0, 2), (1, 3))):
                    if pi not in ungleich[p] and \
                            sum(n[e] for e in seiten[a]) != \
                            sum(n[e] for e in seiten[b]):
                        neu_ab.add(p)
        for p in aktiv:
            seiten, mins = patches[p]
            for pi, (a, b) in enumerate(((0, 2), (1, 3))):
                gross = max(sum(n[e] for e in seiten[a]),
                            sum(n[e] for e in seiten[b]))
                if gross < mins[pi]:
                    neu_ab.add(p)
        if neu_ab:
            abgelehnt |= neu_ab
            continue
        return n, ungleich, abgelehnt
    n = dict(need)
    n.update(fixed)
    return n, {}, set(patches)


# --------------------------------------------------------------- mit Kernel
def _nein(why, grund):
    """None zurueck; den Grund in `why` (Liste) merken, falls gegeben."""
    if why is not None:
        why.append(grund)
    return None


def _xyz(p):
    return (p.X(), p.Y(), p.Z())


def candidate(face, env, why=None) -> Optional[dict]:
    """Vier Seiten, ein Rand, kein Pol, kein Ebenenstueck (Naht erlaubt).
    Gibt die Seiten (Listen von Vorkommen, Umlauf gegen den Uhrzeigersinn
    in (u, v)) zurueck oder None."""
    from .occ import cls, const, static

    ad = env["BRepAdaptor_Surface"](face, True)
    if ad.GetType() == const("GeomAbs", "GeomAbs_Plane",
                             "GeomAbs_SurfaceType") and not EBENEN:
        return _nein(why, 'Ebene')
    WireExplorer = cls("BRepTools", "BRepTools_WireExplorer")
    as_wire = static("TopoDS", "TopoDS", "Wire")
    gp_Pnt, gp_Vec = cls("gp", "gp_Pnt"), cls("gp", "gp_Vec")
    TopExp_Explorer = env["TopExp_Explorer"]
    FORWARD, REVERSED = env["FORWARD"], env["REVERSED"]
    wx = TopExp_Explorer(face, env["WIRE"])
    wires = []
    while wx.More():
        wires.append(as_wire(wx.Current()))
        wx.Next()
    if len(wires) != 1:
        return _nein(why, 'mehrere Raender')
    occs = []
    we = WireExplorer(wires[0], face)
    while we.More():
        edge = we.Current()
        we.Next()
        ori = edge.Orientation()
        if ori not in (FORWARD, REVERSED):
            return _nein(why, 'innere Kante')
        if env["degenerated"](edge):
            return _nein(why, 'Pol')  # Pol: noch nicht
        rec = env["record"](edge)
        c2 = env["BRepAdaptor_Curve2d"](edge, face)
        occs.append({"edge": edge, "rec": rec, "c2": c2,
                     "dir": -1 if ori == REVERSED else 1})
    if len(occs) < 4:
        return _nein(why, 'weniger als vier Kanten')
    # Naht: dieselbe Kante zweimal im Umlauf (Rohr, geschlossenes Profil).
    # Beide Vorkommen bekommen dieselbe Teilung (gleicher Datensatz); das
    # Ablegen in step2.grid erkennt das Paar.
    for o in occs:
        zahl = sum(1 for p in occs if p["edge"].IsSame(o["edge"]))
        if zahl > 2:
            return _nein(why, 'Kante dreimal im Umlauf')
        o["seam"] = zahl == 2

    def tangenten(o):
        c, a, b = o["rec"]["curve"], o["rec"]["a"], o["rec"]["b"]
        out = []
        for t in (a, b):
            p, v = gp_Pnt(), gp_Vec()
            c.D1(t, p, v)
            out.append((v.X(), v.Y(), v.Z()))
        if o["dir"] < 0:
            return tuple(-x for x in out[1]), tuple(-x for x in out[0])
        return out[0], out[1]

    def winkel(u, v):
        lu = math.sqrt(sum(x * x for x in u))
        lv = math.sqrt(sum(x * x for x in v))
        if lu * lv <= 0.0:
            return None                         # unbekannt: zaehlt als Ecke
        c = sum(x * y for x, y in zip(u, v)) / (lu * lv)
        return math.degrees(math.acos(max(-1.0, min(1.0, c))))
    tang = [tangenten(o) for o in occs]
    knicke = [winkel(tang[i - 1][1], tang[i][0]) for i in range(len(occs))]
    ecken = corners(knicke, CORNER_DEG)
    if len(ecken) != 4:
        return _nein(why, '%d Ecken' % len(ecken) if len(ecken) < 7
                     else 'mehr als 6 Ecken')
    # Umlauf in (u, v): dichte Punkte je Vorkommen, Richtung pruefen
    for o in occs:
        a2, b2 = o["c2"].FirstParameter(), o["c2"].LastParameter()
        pts = []
        for i in range(17):
            q = o["c2"].Value(a2 + (b2 - a2) * i / 16.0)
            pts.append((q.X(), q.Y()))
        if o["dir"] < 0:
            pts.reverse()
        o["uv"] = pts
    umlauf = [p for o in occs for p in o["uv"][:-1]]
    us = [p[0] for p in umlauf]
    vs = [p[1] for p in umlauf]
    groesse = max(max(us) - min(us), max(vs) - min(vs))
    if groesse <= 0.0:
        return _nein(why, 'Umlauf ohne Ausdehnung')
    # Luecken im Umlauf in (u, v): GEMESSEN (Lochscheibe, 10.10.2026) bis
    # 0,0019 der Ausdehnung zwischen den Parameterkurven zweier Kanten an
    # derselben Ecke (STEP-Ungenauigkeit). Die Knoten kommen aus den
    # 3D-Kurven; der Stoss nimmt den Wert der ersten Kante.
    for i, o in enumerate(occs):
        p, q = occs[i - 1]["uv"][-1], o["uv"][0]
        if abs(p[0] - q[0]) + abs(p[1] - q[1]) > UV_GAP * groesse:
            return _nein(why, 'Rand in (u, v) offen')
    fl = sum(_area2((0.0, 0.0), umlauf[i - 1], umlauf[i])
             for i in range(len(umlauf)))
    seiten = []
    n = len(occs)
    for i in range(4):
        von, bis = ecken[i], ecken[(i + 1) % 4]
        laenge = (bis - von) % n or n
        seiten.append([occs[(von + j) % n] for j in range(laenge)])
    if fl < 0.0:
        # Umlauf im Uhrzeigersinn: umdrehen (Seiten und Kanten)
        seiten = [list(reversed(s)) for s in reversed(seiten)]
        for o in occs:
            o["dir"] = -o["dir"]
            o["uv"] = list(reversed(o["uv"]))
    # Drei Seiten laufen auf Parameterlinien, die vierte quer dazu (Feder
    # mit geschliffenem Ende, angeschnittenes Rohr): Die TFI zieht die
    # Schraege durch die ganze Flaeche, die Reihen laufen schief um das
    # Rohr. Das beschnittene Raster (step2.clip) behaelt die Linien und
    # schneidet nur das schraege Ende ab. GEMESSEN (Kundenmodell Teil,
    # 10.10.2026): Feder aus zwei Halbrohren, geschliffene Seite 28,6 mm
    # gegen 1,26 mm am anderen Ende; die TFI ergab 19 470 Quads mit 52
    # statt rund 16 Teilen um den Draht, viele davon verdreht.
    if ISO_TOL > 0.0 and env.get("CLIP", False):
        ausdehnung_u = max(us) - min(us)
        ausdehnung_v = max(vs) - min(vs)
        if ausdehnung_u > 0.0 and ausdehnung_v > 0.0:
            schraeg = []
            for seite in seiten:
                pu = [p_[0] for p_ in _seite_uv(seite)]
                pv = [p_[1] for p_ in _seite_uv(seite)]
                schraeg.append(min((max(pu) - min(pu)) / ausdehnung_u,
                                   (max(pv) - min(pv)) / ausdehnung_v))
            gerade = sum(1 for x in schraeg if x <= ISO_TOL)
            if gerade == 3 and max(schraeg) >= SCHRAEG:
                return _nein(why, 'eine Seite schraeg zu den Linien')
    k = {"face": face, "surface": ad, "sides": seiten, "occs": occs,
         "groesse": groesse}
    # grobe Probe: kippt die TFI?
    try:
        g = _tfi_dicht(k, 8, 8)
    except Exception:
        return _nein(why, 'TFI-Fehler')
    if folds(g):
        return _nein(why, 'TFI kippt')
    return k


def _seite_uv(seite) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    for o in seite:
        pts += o["uv"] if not pts else o["uv"][1:]
    return pts


def _bei(pts, anteile, s):
    for i in range(1, len(anteile)):
        if anteile[i] >= s:
            d = anteile[i] - anteile[i - 1]
            t = 0.0 if d <= 0 else (s - anteile[i - 1]) / d
            a, b = pts[i - 1], pts[i]
            return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
    return pts[-1]


def _tfi_dicht(k, nx, ny):
    """TFI mit gleichmaessiger Teilung (Laenge in (u, v)) der Seiten."""
    s0, s1, s2, s3 = (_seite_uv(s) for s in k["sides"])
    B, R = s0, s1
    T, L = list(reversed(s2)), list(reversed(s3))
    aB, aR, aT, aL = (cumulative(x) for x in (B, R, T, L))
    xs = [i / float(nx) for i in range(nx + 1)]
    ys = [j / float(ny) for j in range(ny + 1)]
    b = [_bei(B, aB, x) for x in xs]
    t = [_bei(T, aT, x) for x in xs]
    l = [_bei(L, aL, y) for y in ys]
    r = [_bei(R, aR, y) for y in ys]
    return tfi(b, r, t, l, xs, ys, xs, ys)


def _edge_need(rec, deflection, angle) -> int:
    """`_edge_need_rechnen`, ueber die zwei Durchlaeufe von
    step2.grid.premesh gemerkt (step2.clip._MEMO)."""
    if rec.get("dens") is not None and rec["dens"][0] == (deflection, angle):
        return rec["dens"][4]
    from .clip import _gemerkt_form

    def rechne():
        n = _edge_need_rechnen(rec, deflection, angle)
        return n, rec["dens"]
    n, dens = _gemerkt_form("patch_kante", rec.get("edge"),
                            (float(rec["a"]), float(rec["b"]),
                             float(deflection), float(angle)), rechne)
    rec["dens"] = dens
    return n


def _edge_need_rechnen(rec, deflection, angle) -> int:
    """Bedarf einer freien Kante; merkt sich die Stichproben fuer die
    Teilung (`rec["dens"]`)."""
    if rec.get("dens") is not None and rec["dens"][0] == (deflection, angle):
        return rec["dens"][4]
    from .occ import cls
    gp_Pnt, gp_Vec = cls("gp", "gp_Pnt"), cls("gp", "gp_Vec")
    d, a = EDGE_FACTOR * float(deflection), EDGE_FACTOR * float(angle)
    c, t0, t1 = rec["curve"], rec["a"], rec["b"]
    m = SAMPLES
    for _versuch in range(3):
        ts = [t0 + (t1 - t0) * i / float(m) for i in range(m + 1)]
        ps, rho = [], []
        for t in ts:
            p, v1, v2 = gp_Pnt(), gp_Vec(), gp_Vec()
            c.D2(t, p, v1, v2)
            ps.append(_xyz(p))
            cr = v1.Crossed(v2).Magnitude()
            l1 = v1.Magnitude()
            kappa = cr / (l1 ** 3) if l1 > 1e-12 else 0.0
            rho.append(density(kappa, d, a))
        cum_s, cum_r = [0.0], [0.0]
        for i in range(m):
            l = math.sqrt(sum((x - y) ** 2 for x, y in zip(ps[i], ps[i + 1])))
            cum_s.append(cum_s[-1] + l)
            cum_r.append(cum_r[-1] + 0.5 * (rho[i] + rho[i + 1]) * l)
        need = need_of(cum_r[-1])
        if m >= 8 * need or m >= 2048:
            break
        m = min(2048, 8 * need)
    rec["dens"] = ((deflection, angle), ts, cum_s, cum_r, need)
    return need


def _edge_params(rec, n: int) -> List[float]:
    _key, ts, cum_s, cum_r, _need = rec["dens"]
    pflicht = rec.get("clip_ts")
    if pflicht and n >= len(pflicht) + 1:
        return _mit_pflicht(rec, n, pflicht)
    stellen = distribute(cum_s, cum_r, n)
    out = [rec["a"]]
    for x in stellen:
        i = min(int(x), len(ts) - 2)
        f = x - i
        out.append(ts[i] + f * (ts[i + 1] - ts[i]))
    out.append(rec["b"])
    return out


def _mit_pflicht(rec, n: int, pflicht) -> List[float]:
    """Teilung mit Pflichtstellen (ab 1.47: wo die Linien eines
    beschnittenen Rasters die Kante kreuzen, step2.clip). Fehlende Punkte
    kommen in die Abschnitte mit dem groessten Bedarf (wie `distribute`:
    Bedarf plus Ueberschuss nach Laenge), jeweils in deren Mitte."""
    import bisect as _bs
    _key, ts, cum_s, cum_r, _need = rec["dens"]
    total_s, total_r = cum_s[-1], cum_r[-1]
    extra = max(0.0, n - total_r)
    g = [r + (extra * s_ / total_s if total_s > 0.0 else 0.0)
         for r, s_ in zip(cum_r, cum_s)]

    def g_von(t):
        lo, hi = (ts[0], ts[-1]) if ts[0] <= ts[-1] else (ts[-1], ts[0])
        t = min(max(t, lo), hi)
        i = min(max(_bs.bisect_right(ts, t) - 1, 0), len(ts) - 2)
        a_, b_ = ts[i], ts[i + 1]
        f = (t - a_) / (b_ - a_) if b_ != a_ else 0.0
        return g[i] + f * (g[i + 1] - g[i])

    def t_von(x):
        i = min(max(_bs.bisect_right(g, x) - 1, 0), len(g) - 2)
        d = g[i + 1] - g[i]
        f = (x - g[i]) / d if d > 0.0 else 0.5
        return ts[i] + f * (ts[i + 1] - ts[i])
    a, b = rec["a"], rec["b"]
    out = [a] + sorted(pflicht) + [b]
    while len(out) - 1 < n:
        werte = [g_von(t) for t in out]
        i = max(range(len(out) - 1), key=lambda j: werte[j + 1] - werte[j])
        if werte[i + 1] - werte[i] <= 0.0:
            t = 0.5 * (out[i] + out[i + 1])
        else:
            t = t_von(0.5 * (werte[i] + werte[i + 1]))
            if not out[i] < t < out[i + 1]:
                t = 0.5 * (out[i] + out[i + 1])
        out.insert(i + 1, t)
    return out


def _interior_mins(k, deflection, angle) -> Tuple[int, int]:
    # Ab 1.48.2 (SubD): ein B-Spline-Zylinder, dessen Boegen nach der
    # Grenzflaeche grob geteilt sind (step2.grid, SUBD_TEIL_BSPLINE), braucht
    # innen keine Mindestzahl -- laengs gerade, quer tragen die Boegen die
    # Teilung; Pfeil und Winkel der flachen Zellen zaehlen im Kontrollnetz
    # nicht (wie bei echten Zylindern im Rechteck-Raster).
    if k.get("subd_rund"):
        return (1, 1)
    from .clip import _gemerkt_form
    return _gemerkt_form("patch_innen", k.get("face"),
                         (float(deflection), float(angle)),
                         lambda: _interior_mins_rechnen(k, deflection, angle))


def _interior_mins_rechnen(k, deflection, angle) -> Tuple[int, int]:
    """Bedarf der Linien im Inneren (volle Toleranz der Flaeche)."""
    from .occ import cls
    gp_Pnt, gp_Vec = cls("gp", "gp_Pnt"), cls("gp", "gp_Vec")
    ad = k["surface"]
    g = _tfi_dicht(k, PROBE, PROBE)
    pts, nrm = [], []
    for zeile in g:
        pz, nz = [], []
        for u, v in zeile:
            p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
            ad.D1(u, v, p, du, dv)
            nv = du.Crossed(dv)
            l = nv.Magnitude()
            pz.append(_xyz(p))
            nz.append((nv.X() / l, nv.Y() / l, nv.Z() / l) if l > 1e-14
                      else None)
        pts.append(pz)
        nrm.append(nz)

    def lauf(pp, nn):
        if any(x is None for x in nn):
            nn = None
        return polyline_need(pp, nn, float(deflection), float(angle))
    m_x = max(lauf(pts[j], nrm[j]) for j in range(1, PROBE))
    m_y = max(lauf([pts[j][i] for j in range(PROBE + 1)],
                   [nrm[j][i] for j in range(PROBE + 1)])
              for i in range(1, PROBE))
    return need_of(m_x), need_of(m_y)


def couple(cands, groups, max_ratio: float) -> None:
    """Gegenueberliegende Seiten aus je EINEM Kreis: Kreise koppeln."""
    for k in cands:
        s = k["sides"]
        for a, b in ((0, 2), (1, 3)):
            if len(s[a]) != 1 or len(s[b]) != 1:
                continue
            ra, rb = s[a][0]["rec"], s[b][0]["rec"]
            if ra["kind"] != "circle" or rb["kind"] != "circle":
                continue
            if max(ra["need"], rb["need"]) > max_ratio * min(ra["need"],
                                                               rb["need"]):
                continue
            groups.union(ra["group"], rb["group"])


def pre(cands, groups, bedarf, deflection, angle, ladder,
        max_ratio: float = 2.0) -> None:
    """Vor dem Teilen der Kreise: Bedarf freier Kanten und des Inneren;
    liegt einem einzelnen Kreis eine Seite gegenueber, die mehr braucht,
    bekommt die Kreisgruppe mehr Segmente -- hoechstens `max_ratio` mal so
    viele wie bisher. GEMESSEN (Testmodell B, 10.10.2026): Ohne
    Grenze verlangte ein kurzer Bogen gegenueber einer langen Seite
    Zehntausende Segmente je Vollkreis fuer die ganze Kreisgruppe; das
    Teilen allein dauerte 100 s. Darueber gleicht die Flaeche mit einer
    Uebergangsreihe aus."""
    for k in cands:
        if k.get("bad"):
            continue
        try:
            for o in k["occs"]:
                if o["rec"]["kind"] != "circle":
                    _edge_need(o["rec"], deflection, angle)
            k["mins"] = _interior_mins(k, deflection, angle)
        except Exception as exc:
            k["bad"] = "Bedarf: %s" % type(exc).__name__
            continue
        s = k["sides"]
        for (a, b), m in (((0, 2), k["mins"][0]), ((1, 3), k["mins"][1])):
            for x, y in ((a, b), (b, a)):
                if len(s[x]) != 1 or s[x][0]["rec"]["kind"] != "circle":
                    continue
                rec = s[x][0]["rec"]
                gegen = max([m] + [sum(_bedarf_rec(o["rec"]) for o in s[y])])
                span = abs(rec.get("span") or 0.0)
                if span <= 1e-9:
                    continue
                voll = int(math.ceil(gegen * 2.0 * math.pi / span - 1e-9))
                g = groups.find(rec["group"])
                alt = bedarf.get(g, 0)
                if alt < voll <= max_ratio * alt:
                    bedarf[g] = ladder(voll)


def _bedarf_rec(rec) -> int:
    if rec.get("dens") is not None:
        return rec["dens"][4]
    return 1


def prepare(cands, fest_ids, deflection, angle) -> None:
    """Nach dem Teilen der Kreise und der Trimmkanten: Zahlen abstimmen,
    Teilung der freien Kanten eintragen, Pfeil und Winkel im Inneren
    pruefen (erhoeht die Mindestzahl und stimmt neu ab)."""
    aktiv = [k for k in cands if not k.get("bad")]
    if not aktiv:
        return
    recs: Dict[int, dict] = {}
    for k in aktiv:
        for o in k["occs"]:
            recs[id(o["rec"])] = o["rec"]
    # Kanten mit derselben TShape (verschoben eingebaut, z. B. Boden und
    # Deckel eines Prismas): BRepMesh legt ihre Teilung nur einmal ab, also
    # muessen sie gleich geteilt werden -- eine Zahl fuer alle.
    vertreter = _partner(recs)
    fixed: Dict[int, int] = {}
    need: Dict[int, int] = {}
    weight: Dict[int, float] = {}
    konflikt = set()
    for rid, rec in recs.items():
        r = vertreter[rid]
        if rec["kind"] == "circle" or rid in fest_ids:
            ps = rec.get("params")
            n = len(ps) - 1 if ps and len(ps) >= 2 else -1
            if r in fixed and fixed[r] != n:
                konflikt.add(r)
            fixed[r] = n
        else:
            need[r] = max(need.get(r, 1), _edge_need(rec, deflection, angle),
                          rec.get("clip_min", 1))
            weight[r] = max(weight.get(r, 0.0), rec["dens"][2][-1])
    for r in fixed:
        need.pop(r, None)
        weight.pop(r, None)
    for k in aktiv:
        if any(fixed.get(vertreter[id(o["rec"])]) == -1 or
               vertreter[id(o["rec"])] in konflikt for o in k["occs"]):
            k["bad"] = "Kante ohne Teilung"
    for _runde in range(RUNDEN):
        patches = {}
        for nr, k in enumerate(aktiv):
            if k.get("bad"):
                continue
            seiten = [[vertreter[id(o["rec"])] for o in s] for s in k["sides"]]
            patches[nr] = (seiten, k["mins"])
        zahlen, ungleich, abgelehnt = solve(patches, need, fixed, weight)
        for nr in abgelehnt:
            aktiv[nr]["bad"] = "Seiten nicht abzustimmen"
        for nr, paare in ungleich.items():
            aktiv[nr]["ungleich"] = set(paare)
        teilung: Dict[int, List[float]] = {}
        for rid, rec in recs.items():
            r = vertreter[rid]
            if r in need:
                if r not in teilung:
                    teilung[r] = _edge_params(recs[r], zahlen[r]) \
                        if recs[r].get("dens") else None
                rec["n"] = zahlen[r]
                rec["params"] = list(teilung[r]) if teilung[r] is not None \
                    else _edge_params(rec, zahlen[r])
        nachbessern = False
        if ABBAU:
            nachbessern = _reihen_nachfordern(aktiv, patches, abgelehnt,
                                              zahlen, need)
        for nr in patches:
            if nr in abgelehnt:
                continue
            k = aktiv[nr]
            try:
                fx, fy = _check(k, deflection, angle)
            except PatchError as exc:
                k["bad"] = str(exc)
                continue
            if fx > 1.0 or fy > 1.0:
                m = list(k["mins"])
                n0 = max(sum(len(o["rec"]["params"]) - 1 for o in k["sides"][i])
                         for i in (0, 2))
                n1 = max(sum(len(o["rec"]["params"]) - 1 for o in k["sides"][i])
                         for i in (1, 3))
                if fx > 1.0:
                    m[0] = max(m[0], int(math.ceil(n0 * math.sqrt(fx) * 1.1)))
                if fy > 1.0:
                    m[1] = max(m[1], int(math.ceil(n1 * math.sqrt(fy) * 1.1)))
                k["mins"] = tuple(m)
                nachbessern = True
        if not nachbessern:
            return
    for k in aktiv:
        if not k.get("bad"):
            try:
                fx, fy = _check(k, deflection, angle)
            except PatchError as exc:
                k["bad"] = str(exc)
                continue
            if fx > 1.0 or fy > 1.0:
                k["bad"] = "Pfeil im Inneren"


def _reihen_nachfordern(aktiv, patches, abgelehnt, zahlen, need) -> bool:
    """Ungleiches Paar: das andere Paar braucht so viele Reihen, wie der
    Abbau 3:1 verlangt (step2.ebene_raster._reihen). Nur, wenn beide Seiten
    des anderen Paars eine freie Kante haben (sonst wuerde die Flaeche
    abgelehnt). True, wenn eine Mindestzahl gestiegen ist."""
    from .ebene_raster import _reihen
    mehr = False
    for nr, (seiten, mins) in patches.items():
        k = aktiv[nr]
        if nr in abgelehnt or k.get("bad") or k.get("abbau_aus"):
            continue
        for pi in k.get("ungleich") or ():
            a, b = (0, 2) if pi == 0 else (1, 3)
            na = sum(zahlen.get(e, 0) for e in seiten[a])
            nb = sum(zahlen.get(e, 0) for e in seiten[b])
            if min(na, nb) < 1 or na == nb:
                continue
            q = 1 - pi
            c, d = (0, 2) if q == 0 else (1, 3)
            if not (any(e in need for e in seiten[c]) and
                    any(e in need for e in seiten[d])):
                continue
            k_soll = _reihen(max(na, nb), min(na, nb))
            n_q = max(sum(zahlen.get(e, 0) for e in seiten[c]),
                      sum(zahlen.get(e, 0) for e in seiten[d]))
            if n_q < k_soll and mins[q] < k_soll and k_soll <= 12:
                m = list(k["mins"])
                m[q] = k_soll
                k["mins"] = tuple(m)
                mehr = True
    return mehr


def _partner(recs: Dict[int, dict]) -> Dict[int, int]:
    """Je Kante ein Vertreter fuer alle Kanten mit derselben TShape."""
    from .occ import cls
    Loc = cls("TopLoc", "TopLoc_Location")
    eimer: Dict[int, List[int]] = {}
    vertreter: Dict[int, int] = {}
    for rid, rec in recs.items():
        e0 = rec["edge"].Located(Loc())
        try:
            h = hash(e0)
        except TypeError:
            h = e0.HashCode(2147483647)
        for r2 in eimer.setdefault(h, []):
            if recs[r2]["edge"].IsPartner(rec["edge"]):
                vertreter[rid] = vertreter[r2]
                break
        else:
            vertreter[rid] = rid
        eimer[h].append(rid)
    return vertreter


def _knoten_seiten(k):
    """Je Seite die Knoten vom Anfang zum Ende der Seite (gegen den
    Uhrzeigersinn): (u, v, Kurvenparameter, Vorkommen, weitere (Vorkommen,
    Parameter) desselben Knotens an einem Kantenstoss)."""
    out = []
    for s in k["sides"]:
        reihe = []
        for o in s:
            rec = o["rec"]
            ps = list(rec["params"])
            if o["dir"] < 0:
                ps.reverse()
            for j, t in enumerate(ps):
                if j == 0 and reihe:
                    reihe[-1][4].append((o, t))
                    continue
                q = o["c2"].Value(t)
                reihe.append((q.X(), q.Y(), t, o, []))
        out.append(reihe)
    return out


def _interp(pts, anteile, f):
    """Punkt in (u, v) beim Anteil f entlang einer Knotenfolge."""
    return _bei(pts, anteile, f)


def _arbeitsraum(B, R, T, L, sB, sR, sT, sL):
    """Ordnet so, dass ein ungleiches Paar unten/oben liegt (Reihen).
    Rueckgabe (B, R, T, L, sB, sR, sT, sL, gespiegelt)."""
    if len(B) == len(T) and len(L) != len(R):
        # x und y tauschen: unten = links, oben = rechts, links = unten,
        # rechts = oben. Spiegelung: Umlauf danach umdrehen.
        return L, T, R, B, sL, sT, sR, sB, True
    if len(B) != len(T) and len(L) != len(R):
        raise PatchError("beide Richtungen ungleich")
    return B, R, T, L, sB, sR, sT, sL, False


def _seiten(k):
    """Knoten-Ids der vier Seiten im Arbeitsraum und die Zuordnung."""
    s0, s1, s2, s3 = _knoten_seiten(k)
    alle: List[tuple] = []

    def neu(p):
        alle.append(p)
        return len(alle) - 1
    if min(len(x) for x in (s0, s1, s2, s3)) < 2:
        raise PatchError("Seite ohne Segment")
    i0 = [neu(p) for p in s0]
    i1 = [i0[-1]] + [neu(p) for p in s1[1:]]
    i2 = [i1[-1]] + [neu(p) for p in s2[1:]]
    i3 = [i2[-1]] + [neu(p) for p in s3[1:-1]] + [i0[0]]
    # Ecken muessen in (u, v) zusammenpassen
    groesse = k.get("groesse", 1.0)
    for a, b in ((s0[-1], s1[0]), (s1[-1], s2[0]), (s2[-1], s3[0]),
                 (s3[-1], s0[0])):
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) > UV_GAP * groesse:
            raise PatchError("Ecken passen nicht")
    zuordnung: Dict[int, Dict[float, int]] = {}
    for liste, ids in ((s0, i0), (s1, i1), (s2, i2), (s3, i3)):
        for p, n in zip(liste, ids):
            zuordnung.setdefault(id(p[3]), {})[p[2]] = n
            for o2, t2 in p[4]:
                zuordnung.setdefault(id(o2), {})[t2] = n
    B, R = i0, i1
    T, L = list(reversed(i2)), list(reversed(i3))
    return alle, zuordnung, B, R, T, L


def _voll(k, alle, B, R, T, L):
    """TFI im Arbeitsraum (ungleiches Paar unten/oben): Gitter, Anteile,
    gespiegelt."""
    ad = k["surface"]

    def uv(n):
        return (alle[n][0], alle[n][1])

    def p3(n):
        return _xyz(ad.Value(alle[n][0], alle[n][1]))
    sB, sR, sT, sL = (cumulative([p3(n) for n in x]) for x in (B, R, T, L))
    B, R, T, L, sB, sR, sT, sL, gespiegelt = _arbeitsraum(
        B, R, T, L, sB, sR, sT, sL)
    if len(L) != len(R):
        raise PatchError("Seiten ungleich")
    Bu, Ru, Tu, Lu = ([uv(n) for n in x] for x in (B, R, T, L))
    nb, nt = len(B) - 1, len(T) - 1
    if nt < nb:
        Tf, sTf, Bf, sBf = [_interp(Tu, sT, f) for f in sB], sB, Bu, sB
    elif nb < nt:
        Bf, sBf, Tf, sTf = [_interp(Bu, sB, f) for f in sT], sT, Tu, sT
    else:
        Bf, sBf, Tf, sTf = Bu, sB, Tu, sT
    g = tfi(Bf, Ru, Tf, Lu, sBf, sR, sTf, sL)
    return g, (B, R, T, L), (sB, sR, sT, sL, sBf), gespiegelt


def _gitter(k):
    alle, _z, B, R, T, L = _seiten(k)
    g, _s, _a, _sp = _voll(k, alle, B, R, T, L)
    return g


def bruecke(unten, fu, oben, fo) -> List[Tuple[int, ...]]:
    """Eine Reihe zwischen zwei Knotenfolgen verschiedener Laenge
    (Anteile fu, fo von 0 bis 1): moeglichst viele Quads, wenig
    Schraeglage (dynamische Programmierung). Umlauf gegen den
    Uhrzeigersinn, wenn `unten` unten liegt (beide links nach rechts)."""
    nu, no = len(unten) - 1, len(oben) - 1
    h = 1.0 / max(nu, no, 1)
    inf = float("inf")
    kosten = [[inf] * (no + 1) for _ in range(nu + 1)]
    zurueck = [[None] * (no + 1) for _ in range(nu + 1)]
    kosten[0][0] = 0.0
    for i in range(nu + 1):
        for k in range(no + 1):
            c = kosten[i][k]
            if c == inf:
                continue
            if i < nu and k < no:
                sk = abs(fu[i + 1] - fo[k + 1]) / h
                nc = c + 0.5 * sk * sk
                if nc < kosten[i + 1][k + 1]:
                    kosten[i + 1][k + 1], zurueck[i + 1][k + 1] = nc, "q"
            if i < nu:
                sk = abs(fu[i + 1] - fo[k]) / h
                nc = c + 1.0 + 0.1 * sk * sk
                if nc < kosten[i + 1][k]:
                    kosten[i + 1][k], zurueck[i + 1][k] = nc, "u"
            if k < no:
                sk = abs(fu[i] - fo[k + 1]) / h
                nc = c + 1.0 + 0.1 * sk * sk
                if nc < kosten[i][k + 1]:
                    kosten[i][k + 1], zurueck[i][k + 1] = nc, "o"
    weg = []
    i, k = nu, no
    while (i, k) != (0, 0):
        m = zurueck[i][k]
        weg.append(m)
        if m == "q":
            i, k = i - 1, k - 1
        elif m == "u":
            i -= 1
        else:
            k -= 1
    weg.reverse()
    out: List[Tuple[int, ...]] = []
    i = k = 0
    for m in weg:
        if m == "q":
            out.append((unten[i], unten[i + 1], oben[k + 1], oben[k]))
            i, k = i + 1, k + 1
        elif m == "u":
            out.append((unten[i], unten[i + 1], oben[k]))
            i += 1
        else:
            out.append((unten[i], oben[k + 1], oben[k]))
            k += 1
    return out


def _check(k, deflection, angle) -> Tuple[float, float]:
    """Wie `_pruefen`, aber gemerkt: Haben sich die Zahlen der Seiten seit
    der letzten Pruefung nicht geaendert, gilt das alte Ergebnis.
    GEMESSEN (Kundenmodell, 10.10.2026): Die Pruefung war mit 13 von 25 s der
    groesste Posten; in spaeteren Runden aendern sich nur wenige Flaechen."""
    sig = tuple(len(o["rec"]["params"]) for s_ in k["sides"] for o in s_)
    alt = k.get("_check")
    if alt is not None and alt[0] == sig:
        if isinstance(alt[1], PatchError):
            raise alt[1]
        return alt[1]
    try:
        r = _pruefen(k, deflection, angle)
    except PatchError as exc:
        k["_check"] = (sig, exc)
        raise
    if k.get("subd_rund"):
        # Pfeil der flachen Zellen zaehlt im SubD-Kontrollnetz nicht (siehe
        # `_interior_mins`); Fehler wie gekippte Zellen bleiben
        r = (min(r[0], 1.0), min(r[1], 1.0))
    k["_check"] = (sig, r)
    return r


def _pruefen(k, deflection, angle) -> Tuple[float, float]:
    """`_pruefen_rechnen`, ueber die zwei Durchlaeufe von
    step2.grid.premesh gemerkt (gleiche Flaeche, gleiche Teilung der
    Seiten)."""
    from .clip import _gemerkt_form
    sig = tuple(tuple(o["rec"]["params"] or ()) + (o.get("dir"),)
                for s_ in k["sides"] for o in s_)
    return _gemerkt_form("patch_pruefen", k.get("face"),
                         (sig, float(deflection), float(angle)),
                         lambda: _pruefen_rechnen(k, deflection, angle))


def _pruefen_rechnen(k, deflection, angle) -> Tuple[float, float]:
    """Pfeil und Winkel im Inneren (Stichprobe): Verhaeltnis zum Erlaubten
    in x- (Seite 0/2) und y-Richtung (Seite 1/3)."""
    from .occ import cls
    gp_Pnt, gp_Vec = cls("gp", "gp_Pnt"), cls("gp", "gp_Vec")
    alle, _z, B, R, T, L = _seiten(k)
    g, _s, _a, gespiegelt = _voll(k, alle, B, R, T, L)
    if folds(g):
        raise PatchError("Raster kippt")
    ad = k["surface"]
    ny, nx = len(g) - 1, len(g[0]) - 1
    schritt = max(1, int(math.sqrt(nx * ny / float(CHECK_CELLS))))
    cache: Dict[Tuple[int, int], tuple] = {}

    def pn(i, j):
        r = cache.get((i, j))
        if r is None:
            u, v = g[j][i]
            p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
            ad.D1(u, v, p, du, dv)
            nv = du.Crossed(dv)
            l = nv.Magnitude()
            r = (_xyz(p), (nv.X() / l, nv.Y() / l, nv.Z() / l)
                 if l > 1e-14 else None)
            cache[(i, j)] = r
        return r

    def mitte(uv1, uv2, p1, p2):
        # Pfeil: Abstand der Sehnenmitte von der Flaeche, gemessen laengs
        # der Flaechennormale im (u, v)-Mittelpunkt. Nur die Normal-
        # komponente zaehlt -- bei ungleichmaessiger Parametrisierung liegt
        # der Flaechenpunkt seitlich oder laengs verschoben, das ist kein
        # Pfeil (GEMESSEN 10.10.2026, Kissen: sonst dreimal so viele Quads
        # bei einem Drittel der erlaubten Abweichung).
        p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
        ad.D1(0.5 * (uv1[0] + uv2[0]), 0.5 * (uv1[1] + uv2[1]), p, du, dv)
        nv = du.Crossed(dv)
        l = nv.Magnitude()
        q = _xyz(p)
        m = tuple(0.5 * (a + b) for a, b in zip(p1, p2))
        if l <= 1e-14:
            return math.sqrt(sum((x - y) ** 2 for x, y in zip(q, m)))
        return abs((q[0] - m[0]) * nv.X() + (q[1] - m[1]) * nv.Y()
                   + (q[2] - m[2]) * nv.Z()) / l

    def ang(n1, n2):
        if n1 is None or n2 is None:
            return 0.0
        c = sum(a * b for a, b in zip(n1, n2))
        return math.acos(max(-1.0, min(1.0, c)))
    fx = fy = 0.0
    d, a = float(deflection), float(angle)
    for j in range(0, ny + 1, schritt):
        for i in range(0, nx + 1, schritt):
            p, n = pn(i, j)
            if i < nx:
                q, m = pn(i + 1, j)
                fx = max(fx, mitte(g[j][i], g[j][i + 1], p, q) / d,
                         ang(n, m) / a)
            if j < ny:
                q, m = pn(i, j + 1)
                fy = max(fy, mitte(g[j][i], g[j + 1][i], p, q) / d,
                         ang(n, m) / a)
            if i < nx and j < ny:
                # Die Zelle wird an der kuerzeren Diagonale in zwei Dreiecke
                # geteilt (wie in `build`): Abstand der Flaeche in der Mitte
                # jedes Dreiecks von seiner Ebene. Faengt auch verdrillte
                # Zellen (Loft, GEMESSEN 10.10.2026: 0,076 mm bei 0,05).
                e3 = [pn(i, j)[0], pn(i + 1, j)[0], pn(i + 1, j + 1)[0],
                      pn(i, j + 1)[0]]
                e2 = [g[j][i], g[j][i + 1], g[j + 1][i + 1], g[j + 1][i]]

                def dist(p_, q_):
                    return math.sqrt(sum((x - y) ** 2 for x, y in zip(p_, q_)))
                if dist(e3[0], e3[2]) <= dist(e3[1], e3[3]):
                    dreiecke = ((0, 1, 2), (0, 2, 3))
                    dia = (0, 2)
                else:
                    dreiecke = ((0, 1, 3), (1, 2, 3))
                    dia = (1, 3)
                # Pfeil der Diagonale (GEMESSEN Loft: groesster Abstand
                # liegt in ihrer Mitte, nicht im Schwerpunkt)
                c = mitte(e2[dia[0]], e2[dia[1]], e3[dia[0]], e3[dia[1]]) / d
                for t_ in dreiecke:
                    pa = [e3[x] for x in t_]
                    ua = [e2[x] for x in t_]
                    q = _xyz(ad.Value(sum(x[0] for x in ua) / 3.0,
                                      sum(x[1] for x in ua) / 3.0))
                    d1 = tuple(b_ - a_ for a_, b_ in zip(pa[0], pa[1]))
                    d2 = tuple(b_ - a_ for a_, b_ in zip(pa[0], pa[2]))
                    nq = (d1[1] * d2[2] - d1[2] * d2[1],
                          d1[2] * d2[0] - d1[0] * d2[2],
                          d1[0] * d2[1] - d1[1] * d2[0])
                    ln = math.sqrt(sum(x * x for x in nq))
                    if ln <= 0.0:
                        continue
                    c = max(c, abs(sum((x - y) * z for x, y, z
                                       in zip(q, pa[0], nq))) / (ln * d))
                if c > 1.0:
                    # der laengeren Richtung zuschreiben
                    if dist(e3[0], e3[1]) >= dist(e3[0], e3[3]):
                        fx = max(fx, c)
                    else:
                        fy = max(fy, c)
    if gespiegelt:
        fx, fy = fy, fx
    return fx, fy


def build(k, deflection, angle) -> dict:
    """Knoten, Dreiecke, Schleifen und Kantenzuordnung (Format wie
    step2.grid._build). PatchError, wenn es nicht passt."""
    if k.get("bad"):
        raise PatchError(k["bad"])
    alle, zuordnung, B0, R0, T0, L0 = _seiten(k)
    g, (B, R, T, L), (sB, sR, sT, sL, sF), gespiegelt = _voll(
        k, alle, B0, R0, T0, L0)
    if folds(g):
        raise PatchError("Raster kippt")
    ad = k["surface"]
    ny, nx = len(g) - 1, len(g[0]) - 1
    points: list = []
    uvs: list = []
    for p in alle:
        points.append(p[3]["rec"]["curve"].Value(p[2]))
        uvs.append((p[0], p[1]))
    nb, nt = len(B) - 1, len(T) - 1
    loops_abbau = None
    if ABBAU and nb != nt and ny >= 1:
        loops_abbau = _abbau_loops(ad, points, uvs, B, R, T, L)
    # Reihen des Arbeitsraums: Knoten-Ids (unten, Mitte, oben)
    reihen: List[List[int]] = []
    for j in range(ny + 1 if loops_abbau is None else 0):
        if j == 0 and nb == nx:
            reihen.append(list(B))
            continue
        if j == ny and nt == nx:
            reihen.append(list(T))
            continue
        if j in (0, ny):
            reihen.append(None)                 # virtuell: kurze Seite
            continue
        zeile = [L[j]]
        for i in range(1, nx):
            u, v = g[j][i]
            zeile.append(len(points))
            points.append(ad.Value(u, v))
            uvs.append((u, v))
        zeile.append(R[j])
        reihen.append(zeile)
    loops: List[Tuple[int, ...]] = list(loops_abbau or [])
    for j in range(ny if loops_abbau is None else 0):
        unten, oben = reihen[j], reihen[j + 1]
        if unten is not None and oben is not None:
            for i in range(nx):
                loops.append((unten[i], unten[i + 1], oben[i + 1], oben[i]))
            continue
        # Uebergangsreihe zur kurzen Seite
        if unten is None:
            unten, fu = list(B), sB
        else:
            fu = sF
        if oben is None:
            oben, fo = list(T), sT
        else:
            fo = sF
        loops += bruecke(unten, fu, oben, fo)
    if gespiegelt:
        loops = [tuple(reversed(l)) for l in loops]
    # Kantenzuordnung: je Vorkommen die Knoten in Parameterreihenfolge
    edges = []
    for s in k["sides"]:
        for o in s:
            rec = o["rec"]
            m = zuordnung.get(id(o), {})
            reihe = [m.get(t) for t in rec["params"]]
            if any(x is None for x in reihe):
                raise PatchError("Kantenknoten fehlt")
            edges.append((o["edge"], reihe, list(rec["params"])))
    out_loops: List[Tuple[int, ...]] = []
    tris: List[Tuple[int, int, int]] = []

    def laenge(a, b):
        return points[a].Distance(points[b])
    for l in loops:
        if len(l) == 3:
            if _area2(uvs[l[0]], uvs[l[1]], uvs[l[2]]) <= 0.0:
                raise PatchError("Dreieck kippt")
            out_loops.append(l)
            tris.append(l)
            continue
        a, b, c, d = l
        ua, ub, uc, ud = uvs[a], uvs[b], uvs[c], uvs[d]
        erste = min(_area2(ua, ub, uc), _area2(ua, uc, ud)) > 0.0
        zweite = min(_area2(ua, ub, ud), _area2(ub, uc, ud)) > 0.0
        if erste and zweite:
            out_loops.append(l)
            if laenge(a, c) <= laenge(b, d):
                tris += [(a, b, c), (a, c, d)]
            else:
                tris += [(a, b, d), (b, c, d)]
        elif erste:
            out_loops += [(a, b, c), (a, c, d)]
            tris += [(a, b, c), (a, c, d)]
        elif zweite:
            out_loops += [(a, b, d), (b, c, d)]
            tris += [(a, b, d), (b, c, d)]
        else:
            raise PatchError("Zelle kippt")
    umlauf = list(B0[:-1]) + list(R0[:-1]) + list(reversed(T0))[:-1] + \
        list(reversed(L0))[:-1]
    _pruefe(umlauf, tris, uvs)
    return {"points": points, "uv": uvs, "triangles": tris,
            "loops": out_loops, "loops_quads": out_loops, "edges": edges}


def _abbau_loops(ad, points, uvs, B, R, T, L):
    """Ungleiches Paar unten/oben ueber Uebergaenge 3:1 (step2.ebene_raster
    ._uebergang) in (u, v). Neue Punkte auf der Flaeche; geht es nicht,
    bleiben `points`/`uvs` unveraendert und das Ergebnis ist None."""
    from .ebene_raster import _uebergang, _gut
    n0 = len(points)

    def uv_von(i):
        return uvs[i]

    def neuer(p):
        uvs.append((p[0], p[1]))
        points.append(ad.Value(p[0], p[1]))
        return len(points) - 1
    try:
        q = _uebergang(list(B), list(R), list(T), list(L), uv_von, neuer, 0)
    except Exception:
        q = None
    # Umlaufsinn in (u, v): je nach Parametrisierung im Uhrzeigersinn
    umlauf = list(B) + list(R[1:]) + list(reversed(T))[1:] + \
        list(reversed(L))[1:-1]
    a2 = 0.0
    for i in range(len(umlauf)):
        p, r = uvs[umlauf[i]], uvs[umlauf[(i + 1) % len(umlauf)]]
        a2 += p[0] * r[1] - p[1] * r[0]
    pruef = q if (q is None or a2 > 0) else [tuple(reversed(x)) for x in q]
    if q is None or not _gut(pruef, uv_von):
        del points[n0:]
        del uvs[n0:]
        return None
    return q


def _pruefe(umlauf, tris, uvs) -> None:
    """Flaeche der Dreiecke = Flaeche des Umlaufs in (u, v), jede
    Randkante einmal, jede innere zweimal."""
    soll = 0.0
    for i in range(len(umlauf)):
        soll += _area2((0.0, 0.0), uvs[umlauf[i - 1]], uvs[umlauf[i]])
    ist = sum(_area2(uvs[a], uvs[b], uvs[c]) for a, b, c in tris)
    if soll <= 0.0 or abs(ist - soll) > 1e-7 * abs(soll):
        raise PatchError("Flaeche stimmt nicht")
    zaehl: Dict[Tuple[int, int], int] = {}
    for t in tris:
        for x, y in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            key = (min(x, y), max(x, y))
            zaehl[key] = zaehl.get(key, 0) + 1
    rand = {(min(umlauf[i - 1], umlauf[i]), max(umlauf[i - 1], umlauf[i]))
            for i in range(len(umlauf))}
    for key, z in zaehl.items():
        if z != (1 if key in rand else 2):
            raise PatchError("Kanten nicht paarig")
    if any(key not in zaehl for key in rand):
        raise PatchError("Randkante ohne Dreieck")
