"""Stufe 2: schmale ebene Streifen zwischen zwei Rasterflaechen (qk_cad 1.47.2).

Eine Ebene, die nur ein schmaler Streifen zwischen zwei langen Kanten ist
(Sichel zwischen einem Kreis und einer Freiformkante, Ring von 0,001 mm
Breite zwischen zwei fast gleichen Boegen), bekommt von BRepMesh kein Netz,
wenn die beiden Kanten verschieden geteilt sind: Die Sehnen liegen weiter
neben den Kanten, als der Streifen breit ist, die beiden Linienzuege
kreuzen sich, und BRepMesh gibt auf. GEMESSEN (10.10.2026): Kundenteil
Kundenmodell, Ebene 3,4 mm2 zwischen einem Kreis (20 Punkte) und einer
B-Spline-Kante (18 Punkte), 0,044 mm breit, Rand kreuzt sich 8-mal; dafuer
wurden drei Rasterflaechen abgenommen, darunter die linke Haelfte der
Kuppel. Testmodell B: 8 Ebenen von 0,00025 mm Breite zwischen zwei
Boegen mit 9 und 8 Punkten.

Solche Streifen werden hier selbst vernetzt: ein Reissverschluss zwischen
den beiden Kantenzuegen, Quads wo beide Seiten weiterruecken, sonst
Dreiecke. Die Kantenpunkte stammen aus den Nachbarflaechen (ihre Teilung
steht fest), das Netz passt also. Ist der Streifen breiter als
BREITE * Deflection oder passt sein Rand nicht in das Schema (zwei lange
Kantenzuege, an den Enden hoechstens je eine kurze Kante mit zwei
Punkten), bleibt er bei BRepMesh.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

#: Hoechste mittlere Breite (2 * Flaeche / Umfang) als Vielfaches der
#: Deflection.
BREITE = 2.0
#: Eine Kante ist kurz (Ende des Streifens), wenn sie hoechstens so viele
#: Streifenbreiten lang ist und hoechstens 5 % des Umfangs ausmacht.
KURZ = 20.0
#: Ab 1.56: lange schmale Ebenen (`candidate(..., lang=True)`, aus den
#: freien Ebenen im Modus Quads/SubD): ein Streifen auch breiter als
#: BREITE x Deflection, wenn er hoechstens LANG_BREITE x so breit ist wie
#: die mittlere Teilung seiner langen Kanten und mindestens LANG_VERHAELTNIS
#: x so lang wie breit -- eine Reihe Quads quer statt eines freien Netzes.
#: Rueckmeldung (13.10.2026, Kundenmodell, Ebene 1023 -- 21 x 2,3 mm zwischen
#: zwei Kegeln): "die polys an dieser stelle sehr unguenstig und schraeg".
#: Die Enden duerfen dann aus mehreren kurzen Kanten bestehen. GEMESSEN
#: (Kundenmodell, 13.10.2026): mit 1,5 wurden auch Boegen (U-foermige
#: Ebenen, 1,4 mm breit bei 1 mm Teilung) eine Reihe mit vielen Dreiecken
#: (6 -> 14); 0,5 nimmt nur Streifen mit grob geteilten Seiten (Ebene 1023:
#: 2,3 mm breit, Teilung 13,7 mm -- 10 Polygone mit 4 Dreiecken -> 3 Quads).
LANG = True
LANG_BREITE = 0.5
LANG_VERHAELTNIS = 5.0
#: Groesster Innenwinkel eines Quads im langen Streifen (step2.paaren).
LANG_MAX_WINKEL = 179.5
#: Ab 1.57: auch schmale gewoelbte Baender (Zylinder-, Kegel-, Freiform-
#: stuecke zwischen zwei Flaechen, sonst getrimmt / vierseitig vernetzt)
#: als Streifen -- so laufen die Reihen eines Bands ueber die CAD-Grenzen
#: (Ebene, Biegung, Ebene) ohne Faecher und Dreiecke. Rueckmeldung
#: (13.10.2026, Kundenmodell): Die Biegung am Ende des Streifens (Zylinder
#: 1024: 8 Polygone, 4 Dreiecke) zog die Linien schraeg auf einen Punkt
#: mit fuenf Kanten.
LANG_GEWOELBT = True
#: Ein vierseitiges Band darf hoechstens so viel x breiter sein als die
#: Teilung seiner langen Kanten (eine Reihe Quads quer).
LANG_BAND_BREITE = 1.5


class StreifenError(Exception):
    pass


def _xyz(p):
    return (p.X(), p.Y(), p.Z())


def _laenge(pts) -> float:
    return sum(math.sqrt(sum((b[i] - a[i]) ** 2 for i in range(3)))
               for a, b in zip(pts, pts[1:]))


def reissverschluss(unten: List[Tuple[float, int]],
                    oben: List[Tuple[float, int]]) -> List[Tuple[int, ...]]:
    """Polygone zwischen zwei Ketten (Anteil 0..1, Knoten), gleiche
    Laufrichtung. Rueckt abwechselnd vor, je nachdem welcher naechste Punkt
    weniger weit ist; zwei verschiedene Schritte nacheinander ergeben ein
    Quad, sonst ein Dreieck. Gemeinsame Endknoten (Spitze) sind erlaubt."""
    schritte = []
    i = j = 0
    nb, nt = len(unten), len(oben)
    while i < nb - 1 or j < nt - 1:
        if j >= nt - 1 or (i < nb - 1 and unten[i + 1][0] <= oben[j + 1][0]):
            schritte.append(("u", i, j))
            i += 1
        else:
            schritte.append(("o", i, j))
            j += 1
    out: List[Tuple[int, ...]] = []
    k = 0
    while k < len(schritte):
        art, i, j = schritte[k]
        if k + 1 < len(schritte) and schritte[k + 1][0] != art:
            # Quad aus zwei Schritten
            loop = (unten[i][1], unten[i + 1][1], oben[j + 1][1], oben[j][1])
            k += 2
        elif art == "u":
            loop = (unten[i][1], unten[i + 1][1], oben[j][1])
            k += 1
        else:
            loop = (unten[i][1], oben[j + 1][1], oben[j][1])
            k += 1
        sauber = []
        for n in loop:
            if n not in sauber:
                sauber.append(n)
        if len(sauber) >= 3:
            out.append(tuple(sauber))
    return out


def enden(face, env, deflection) -> list:
    """Ab 1.50: die kurzen geraden Enden eines schmalen Streifens (nur aus
    der Geometrie, vor jeder Teilung; dasselbe Mass wie `candidate`). Sie
    sollen nur ihre zwei Endpunkte bekommen -- teilt eine Nachbarebene sie
    (Groessenfeld, Paritaet), nimmt `candidate` den Streifen nicht mehr
    ("Ende mit Zwischenpunkten"). GEMESSEN (Kundenmodell, 12.10.2026):
    zwei Streifen an den Enden der Kuppelflaechen fielen so an BRepMesh."""
    from .occ import cls, const, static
    ad = env["BRepAdaptor_Surface"](face, True)
    if ad.GetType() != const("GeomAbs", "GeomAbs_Plane", "GeomAbs_SurfaceType"):
        return []
    wx = env["TopExp_Explorer"](face, env["WIRE"])
    wires = []
    while wx.More():
        wires.append(wx.Current())
        wx.Next()
    if len(wires) != 1:
        return []
    WireExplorer = cls("BRepTools", "BRepTools_WireExplorer")
    as_wire = static("TopoDS", "TopoDS", "Wire")
    teile = []
    we = WireExplorer(as_wire(wires[0]), face)
    while we.More():
        edge = we.Current()
        we.Next()
        if env["degenerated"](edge):
            return []
        rec = env["record"](edge)
        c, a, b = rec["curve"], rec["a"], rec["b"]
        pts = [_xyz(c.Value(a + (b - a) * i / 16.0)) for i in range(17)]
        teile.append((edge, rec, _laenge(pts)))
    if len(teile) < 3:
        return []
    umfang = sum(t[2] for t in teile)
    GProp = cls("GProp", "GProp_GProps")
    g = GProp()
    static("BRepGProp", "BRepGProp", "SurfaceProperties")(face, g)
    if umfang <= 0.0:
        return []
    breite = 2.0 * abs(g.Mass()) / umfang
    if breite > BREITE * float(deflection):
        return []
    grenze = min(KURZ * max(breite, 1e-9), 0.05 * umfang)
    return [e for e, rec, L in teile if L <= grenze and rec.get("kind") == "line"]


def _lang_ok(laeufe_lang, breite, band=False, nach_sprossen=False) -> bool:
    """Lange schmale Ebene (LANG_BREITE, LANG_VERHAELTNIS): mittlere
    Teilung der beiden langen Kantenzuege und ihre Laenge. `band` (ab 1.57,
    vierseitiges gewoelbtes Band): nur hoechstens LANG_BAND_BREITE x so
    breit wie die Teilung -- ob es eine Leiter wird, prueft der Aufrufer.
    `nach_sprossen` (ab 1.58): nur die Laenge."""
    laenge = segmente = 0
    for lauf in laeufe_lang:
        for t in lauf:
            laenge += t["laenge"]
            segmente += max(1, len(t["pts"]) - 1)
    if segmente == 0 or breite <= 0.0:
        return False
    teilung = laenge / segmente
    if nach_sprossen:
        # (ab 1.58) Teilung kommt von den eigenen Sprossen (SPROSSEN)
        return 0.5 * laenge >= LANG_VERHAELTNIS * breite
    if band:
        return breite <= LANG_BAND_BREITE * teilung
    return (breite <= LANG_BREITE * teilung
            and 0.5 * laenge >= LANG_VERHAELTNIS * breite)


#: Ab 1.57: In langen Streifen bekommt jeder Punkt einer langen Seite
#: einen Partner auf der anderen (Sprosse quer, wie von Hand: eine Leiter).
#: Nur auf Kanten einer beschnittenen Rasterflaeche (clip, deren Rand nimmt
#: Zusatzpunkte) und nicht auf vorgegebenen Kanten (Symmetrie). Ein Partner
#: fehlt, wenn auf der anderen Seite kein Punkt naeher als LEITER_TOL x der
#: kleineren Nachbarteilung liegt. Rueckmeldung (13.10.2026, nach 1.56.0, Ebene
#: 1023 der Kundenmodell): "deutlich besser, aber immer noch nicht genial"
#: -- ein Strich laengs durch den Streifen und ein Punkt mit fuenf Kanten.
LEITER = True
LEITER_TOL = 0.3


def _kette_punkte(lauf):
    """[(Bogenlaenge, Teil, Index im Umlauf)] eines Laufs (Umlaufrichtung),
    ohne doppelte Endpunkte."""
    out = []
    s_ = 0.0
    letzt = None
    for t in lauf:
        for i, p in enumerate(t["pts"]):
            if letzt is not None:
                if i == 0:
                    continue
                s_ += math.sqrt(sum((p[x] - letzt[x]) ** 2 for x in range(3)))
            out.append((s_, t, i))
            letzt = p
    return out


def leiter(k) -> int:
    """Fehlende Partnerpunkte auf den langen Kanten eintragen (LEITER).
    Aendert `rec["params"]` der Kanten; danach muss `candidate` neu laufen.
    Rueckgabe: Zahl der neuen Punkte."""
    if not LEITER or not k.get("lang_modus") or len(k.get("lang") or ()) != 2:
        return 0
    A = _kette_punkte(k["lang"][0])
    B = _kette_punkte(k["lang"][1])
    if len(A) < 2 or len(B) < 2:
        return 0
    la, lb = A[-1][0], B[-1][0]
    if la <= 0 or lb <= 0:
        return 0
    # gleiche Richtung: B laeuft im Umlauf gegen A
    fa = [s_ / la for s_, _t, _i in A]
    fb = [1.0 - s_ / lb for s_, _t, _i in B]

    def fehlend(von, nach):
        out = []
        for f in von[1:-1]:
            if any(abs(f - g) < 1e-9 for g in nach):
                continue
            # Nachbarteilung um f auf der Zielseite
            g_s = sorted(nach)
            j = next((x for x in range(1, len(g_s)) if g_s[x] >= f), len(g_s) - 1)
            gap = g_s[j] - g_s[j - 1]
            v = sorted(von)
            i = v.index(f)
            gap = min(gap, v[i] - v[i - 1], v[i + 1] - v[i])
            if min(abs(f - g) for g in nach) > LEITER_TOL * gap:
                out.append(f)
        return out

    def einfuegen(kette, laenge, f, umgekehrt):
        ziel = (1.0 - f) * laenge if umgekehrt else f * laenge
        for (s0, t0, i0), (s1, t1, i1) in zip(kette, kette[1:]):
            if s0 <= ziel <= s1:
                if t1 is not t0:
                    return False            # genau an einer Ecke
                rec = t0["rec"]
                if rec.get("vorgabe") is not None or not rec.get("clip"):
                    return False
                order = t0["order"]
                ps = rec["params"]
                p0, p1 = ps[order[i0]], ps[order[i1]]
                w = (ziel - s0) / (s1 - s0) if s1 > s0 else 0.5
                neu = p0 + w * (p1 - p0)
                rec["params"] = sorted(list(ps) + [neu]) if ps[-1] >= ps[0] \
                    else sorted(list(ps) + [neu], reverse=True)
                return True
        return False
    n = 0
    for f in fehlend(fa, fb):
        n += einfuegen(B, lb, f, True)
    for f in fehlend(fb, fa):
        n += einfuegen(A, la, f, False)
    return n


#: Ab 1.58: Sprossen quer an beiden Enden langer ebener Streifen mit zwei
#: Reihen (beide Enden mit einem Punkt in der Mitte, siehe MITTELLINIE):
#: erste Sprosse SPROSSEN_START x Breite vom Ende, jede weitere um
#: SPROSSEN_FAKTOR weiter weg (hoechstens SPROSSEN_STUFEN). Die Gegenpunkte liegen
#: senkrecht gegenueber (Fusspunkt), nicht beim gleichen Anteil der Laenge
#: -- an einem gestuften Ende ist eine Seite 2 mm laenger. Nur auf Kanten,
#: die keine Flaeche mit festem Gitter teilt (`erlaubt`, step2.grid). Rueckmeldung
#: (13.10.2026, Kundenmodell, Ebene 1023 nach 1.57.0): "Die Ecke ist nicht
#: gleichmaessig rund und geht in der Mitte nach innen" -- Quads von 20 mm
#: neben 1 mm an der Biegung.
SPROSSEN = True
SPROSSEN_START = 0.5
SPROSSEN_FAKTOR = 1.6
#: Hoechstens so viele Stufen je Ende (None: bis zur Mitte, dann die Mitte
#: gleichmaessig, SPROSSEN_MITTE). GEMESSEN (Kundenmodell, Floater 25,
#: 13.10.2026; Polygone / Dreiecke / Grenzflaeche max, q99, Punkte ueber
#: 0,1 mm), 1.57.0: 8 839 / 555 / 0,320 / 0,071 / 98;
#:   1 Stufe:             8 894 / 569 / 0,264 / 0,068 / 42
#:   2 Stufen:            8 949 / 583 / 0,264 / 0,068 / 42
#:   bis zur Mitte:       9 115 / 625 / 0,264 / 0,068 / 46
#: Jeder neue Punkt auf der Kante kostet die beschnittene Nachbarflaeche
#: etwa ein halbes Dreieck; ist sie schmal (eine Zelle breit), laufen alle
#: Punkte in einem Faecher zu einer Ecke. Genauer wird es mit mehr Sprossen
#: nicht -- also eine Stufe: quadratische Quads am Uebergang, dazwischen
#: zwei lange Reihen.
SPROSSEN_STUFEN = 1
SPROSSEN_MITTE = False


def _fuss(dicht, p):
    """Naechster Punkt eines dichten Linienzugs: (Bogenlaenge, Abstand)."""
    best = None
    for (s0, p0), (s1, p1) in zip(dicht, dicht[1:]):
        d = [p1[i] - p0[i] for i in range(3)]
        dd = sum(x * x for x in d)
        w = 0.0 if dd <= 0 else max(0.0, min(1.0, sum((p[i] - p0[i]) * d[i] for i in range(3)) / dd))
        q = [p0[i] + w * d[i] for i in range(3)]
        a = math.sqrt(sum((p[i] - q[i]) ** 2 for i in range(3)))
        if best is None or a < best[1]:
            best = (s0 + w * (s1 - s0), a)
    return best


def _einfuegen(kette, ziel, erlaubt, orig) -> bool:
    """Punkt bei Bogenlaenge `ziel` (Kette aus `_kette_punkte`) in die
    Kante eintragen."""
    for (s0, t0, i0), (s1, t1, i1) in zip(kette, kette[1:]):
        if s0 <= ziel <= s1:
            if t1 is not t0:
                return False
            rec = t0["rec"]
            if rec.get("vorgabe") is not None or not erlaubt(rec):
                return False
            order = t0["order"]
            ps = rec["params"]
            ps0 = orig.setdefault(id(rec), list(ps))
            p0, p1 = ps0[order[i0]], ps0[order[i1]]
            w = (ziel - s0) / (s1 - s0) if s1 > s0 else 0.5
            neu = p0 + w * (p1 - p0)
            rec["params"] = sorted(list(ps) + [neu]) if ps[-1] >= ps[0] \
                else sorted(list(ps) + [neu], reverse=True)
            return True
    return False


def sprossen(k, erlaubt) -> int:
    """Sprossen an den Enden eintragen (SPROSSEN). Aendert `rec["params"]`;
    danach muss `candidate` neu laufen. Rueckgabe: Zahl der neuen Punkte."""
    if not SPROSSEN or not k.get("lang_modus") or k.get("band") \
            or k.get("typ", "plane") != "plane" or len(k.get("lang") or ()) != 2:
        return 0
    e1, e2 = k.get("enden") or [[], []]
    if not e1 or not e2:
        return 0
    if sum(len(t["pts"]) - 1 for t in e1) < 2 or sum(len(t["pts"]) - 1 for t in e2) < 2:
        return 0                            # nur Streifen mit zwei Reihen
    b = float(k.get("breite") or 0.0)
    A = _kette_punkte(k["lang"][0])
    B = _kette_punkte(k["lang"][1])
    da, db = _dicht(k["lang"][0]), _dicht(k["lang"][1])
    la, lb = da[-1][0], db[-1][0]
    if b <= 0 or min(la, lb) < 4 * b:
        return 0
    # Grundseite: die kuerzere (am gestuften Ende liegt ihr Ende weiter innen)
    if la <= lb:
        G, dg, lg, K, dk = A, da, la, B, db
    else:
        G, dg, lg, K, dk = B, db, lb, A, da
    pos = []
    x, g = 0.0, SPROSSEN_START * b
    while x + g <= 0.5 * lg - 0.5 * g and (SPROSSEN_STUFEN is None
                                           or len(pos) < SPROSSEN_STUFEN):
        x += g
        pos.append(x)
        g *= SPROSSEN_FAKTOR
    # die Mitte zwischen den Stufen gleichmaessig, Abstand hoechstens die
    # naechste Stufe (sonst Quads von 7 mm neben 3 mm, GEMESSEN Kundenmodell)
    mitte = []
    if pos and SPROSSEN_MITTE:
        rest = lg - 2 * pos[-1]
        n_m = int(math.ceil(rest / g - 1e-9))
        mitte = [pos[-1] + rest * i / n_m for i in range(1, n_m)]
    ziele = sorted(set([round(x, 9) for x in pos] + [round(lg - x, 9) for x in pos]
                       + [round(x, 9) for x in mitte]))
    if not ziele:
        return 0
    tol = 0.25 * SPROSSEN_START * b
    sg = [s_ for s_, _t, _i in G]
    sk = [s_ for s_, _t, _i in K]
    plan_g = [z for z in ziele if min(abs(z - v) for v in sg) > tol]
    # Gegenpunkte: jeder Punkt der Grundseite senkrecht gegenueber; die der
    # Enden der Grundseite (gestuftes Ende) nur, wenn die Zahl der
    # Randpunkte dann gerade ist (sonst geht es nicht ganz in Quads auf)
    plan_k, plan_k_ende = [], []
    for z in sorted(sg + plan_g):
        p = _bei(dg, z / lg if lg > 0 else 0.0)
        f = _fuss(dk, p)
        if f is None or f[0] <= tol or f[0] >= dk[-1][0] - tol:
            continue
        if min(abs(f[0] - v) for v in sk + plan_k + plan_k_ende) > tol:
            (plan_k_ende if z in (sg[0], sg[-1]) else plan_k).append(f[0])
    rand = sum(len(t["pts"]) - 1 for t in k["teile"])
    while plan_k_ende and (rand + len(plan_g) + len(plan_k) + len(plan_k_ende)) % 2:
        plan_k_ende.pop()
    if (rand + len(plan_g) + len(plan_k) + len(plan_k_ende)) % 2:
        return 0
    orig: Dict[int, list] = {}
    n = 0
    for z in plan_g:
        n += _einfuegen(G, z, erlaubt, orig)
    for z in plan_k + plan_k_ende:
        n += _einfuegen(K, z, erlaubt, orig)
    return n


#: Hoechstens so viel x Deflection darf die Flaeche in der Mitte eines
#: Polygons von seinen Ecken abweichen (gewoelbte Baender). GEMESSEN (Kundenmodell
#: Proto 7, 13.10.2026): mit 1,0 lagen zwei Zylinder und zwei B-Spline-
#: Rundungen 0,117 mm daneben (Punkte ueber 0,1 mm 15 -> 23).
BAND_ABWEICHUNG = 0.5


def quad_abweichung(k, netz) -> float:
    """Ab 1.57: groesster Abstand der Flaeche (in der Mitte jedes Polygons,
    Mittel der (u, v)) vom Mittel seiner Ecken -- wie weit eine Reihe quer
    eine Rundung abschneidet. GEMESSEN (Kundenmodell, 13.10.2026): Baender
    ohne diese Pruefung, Grenzflaeche q99 0,055 -> 0,070 mm, Punkte ueber
    0,1 mm 15 -> 105 (B-Spline-Rundungen mit einer statt zwei Reihen)."""
    ad = k["surface"]
    m = 0.0
    for l in netz["loops"]:
        u = sum(netz["uv"][n][0] for n in l) / len(l)
        v = sum(netz["uv"][n][1] for n in l) / len(l)
        p = ad.Value(u, v)
        c = [sum(_xyz(netz["points"][n])[i] for n in l) / len(l) for i in range(3)]
        m = max(m, math.sqrt((p.X() - c[0]) ** 2 + (p.Y() - c[1]) ** 2 + (p.Z() - c[2]) ** 2))
    return m


def leiter_gleich(k) -> bool:
    """Beide langen Seiten gleich oft geteilt (eine Leiter)."""
    n = [sum(max(1, len(t["pts"]) - 1) for t in lauf) for lauf in k["lang"]]
    return len(n) == 2 and n[0] == n[1]


def candidate(face, env, deflection, lang=False, nach_sprossen=False) -> Optional[dict]:
    """Schmale Ebene, deren Kanten alle schon geteilt sind (Nachbarn mit
    Raster). Gibt die beiden Kantenzuege zurueck oder None. `lang` (ab
    1.56): lange schmale Ebene nach LANG_BREITE / LANG_VERHAELTNIS statt
    nach der Deflection (siehe oben)."""
    from .occ import cls, const, static
    lang_flag = bool(lang)
    ad = env["BRepAdaptor_Surface"](face, True)
    eben = ad.GetType() == const("GeomAbs", "GeomAbs_Plane", "GeomAbs_SurfaceType")
    if not eben and not (lang_flag and LANG_GEWOELBT):
        return None
    TopExp_Explorer = env["TopExp_Explorer"]
    wx = TopExp_Explorer(face, env["WIRE"])
    wires = []
    while wx.More():
        wires.append(wx.Current())
        wx.Next()
    if len(wires) != 1:
        return None
    WireExplorer = cls("BRepTools", "BRepTools_WireExplorer")
    as_wire = static("TopoDS", "TopoDS", "Wire")
    teile = []
    we = WireExplorer(as_wire(wires[0]), face)
    while we.More():
        edge = we.Current()
        we.Next()
        if edge.Orientation() not in (env["FORWARD"], env["REVERSED"]):
            return None
        if env["degenerated"](edge):
            return None
        rec = env["record"](edge)
        params = rec.get("params")
        if (not params or len(params) < 2) and rec.get("kind") == "line":
            # Gerade ohne Raster-Nachbarn (Ende des Streifens gegen eine
            # andere Ebene): zwei Punkte, wie BRepMesh sie auch setzt.
            rec["params"] = params = [rec["a"], rec["b"]]
            rec["streifen"] = True
        if not params or len(params) < 2:
            return None                     # Kante nicht von einem Raster
        c2 = env["BRepAdaptor_Curve2d"](edge, face)
        order = list(range(len(params)))
        if edge.Orientation() == env["REVERSED"]:
            order.reverse()
        pts = [_xyz(rec["curve"].Value(params[j])) for j in order]
        uvs = []
        for j in order:
            q = c2.Value(params[j])
            uvs.append((q.X(), q.Y()))
        teile.append({"edge": edge, "rec": rec, "order": order, "pts": pts,
                      "uv": uvs, "laenge": _laenge(pts)})
    if len(teile) < 2:
        return None
    umfang = sum(t["laenge"] for t in teile)
    poly = [p for t in teile for p in t["uv"][:-1]]
    flaeche = 0.5 * abs(sum(poly[i - 1][0] * poly[i][1]
                            - poly[i][0] * poly[i - 1][1]
                            for i in range(len(poly))))
    if not eben:
        # gewoelbt (ab 1.57): Flaeche im Raum, nicht in (u, v)
        GProp = cls("GProp", "GProp_GProps")
        g_ = GProp()
        static("BRepGProp", "BRepGProp", "SurfaceProperties")(face, g_)
        flaeche = abs(g_.Mass())
        # keine Naht (eine Kante zweimal im Rand)
        if len({id(t["rec"]) for t in teile}) != len(teile):
            return None
    if umfang <= 0.0:
        return None
    breite = 2.0 * flaeche / umfang
    if not lang_flag and breite > BREITE * float(deflection):
        return None
    grenze = min(KURZ * max(breite, 1e-9), 0.05 * umfang)
    if lang_flag:
        # Enden: kurz im Verhaeltnis zur Laenge (die Breite ist hier gross)
        grenze = max(grenze, min(1.5 * breite, 0.1 * umfang))
    kurz = [t["laenge"] <= grenze for t in teile]
    band = False
    if lang_flag and not eben and not any(kurz) and len(teile) == 4:
        # Ab 1.57: vierseitiges gewoelbtes Band -- die Enden sind das
        # kuerzere Paar gegenueberliegender Kanten
        l_ = [t["laenge"] for t in teile]
        if l_[0] + l_[2] <= l_[1] + l_[3]:
            kurz = [True, False, True, False]
        else:
            kurz = [False, True, False, True]
        band = True
    n = len(teile)
    if all(kurz):
        return None
    if any(kurz):
        start = next(i for i in range(n) if not kurz[i] and kurz[i - 1])
    else:
        start = 0
    reihe = [teile[(start + i) % n] for i in range(n)]
    art = [kurz[(start + i) % n] for i in range(n)]
    laeufe: List[Tuple[bool, list]] = []
    for t, a in zip(reihe, art):
        if laeufe and laeufe[-1][0] == a:
            laeufe[-1][1].append(t)
        else:
            laeufe.append((a, [t]))
    lang = [l for a, l in laeufe if not a]
    kurze = [l for a, l in laeufe if a]
    if len(lang) == 1 and len(kurze) <= 1:
        # Spitze(n): den langen Lauf an der schaerfsten Umkehr teilen
        lauf = lang[0]
        if len(lauf) < 2:
            return None
        if not kurze and len(lauf) != 2:
            return None
        best, k_ = None, None
        for i in range(1, len(lauf)):
            p0, p1 = lauf[i - 1]["pts"][-2], lauf[i - 1]["pts"][-1]
            q0, q1 = lauf[i]["pts"][0], lauf[i]["pts"][1]
            d1 = [p1[x] - p0[x] for x in range(3)]
            d2 = [q1[x] - q0[x] for x in range(3)]
            l1 = math.sqrt(sum(x * x for x in d1))
            l2 = math.sqrt(sum(x * x for x in d2))
            c = sum(x * y for x, y in zip(d1, d2)) / (l1 * l2) \
                if l1 * l2 > 0 else 1.0
            if best is None or c < best:
                best, k_ = c, i
        if best is None or best > -0.5:
            return None                     # keine Spitze
        lang = [lauf[:k_], lauf[k_:]]
    if len(lang) != 2 or len(kurze) > 2:
        return None
    if lang_flag and not _lang_ok(lang, breite, band, nach_sprossen):
        return None
    if any(len(l) != 1 or len(l[0]["pts"]) != 2 for l in kurze):
        if not lang_flag:
            return None                     # Ende mit Zwischenpunkten
    # Laeufe in Umlaufreihenfolge: lang[0], Ende 1, lang[1], Ende 2
    enden_ = [[], []]
    if lang_flag and len(laeufe) == 4 and not laeufe[0][0]:
        enden_ = [laeufe[1][1], laeufe[3][1]]
    return {"face": face, "surface": ad, "teile": teile, "lang": lang,
            "breite": breite, "enden": enden_, "lang_modus": lang_flag,
            "band": band, "typ": "plane" if eben else "other"}


#: Ab 1.57.1: Lange ebene Streifen, deren beide Enden einen Mittelpunkt
#: haben (Ende aus zwei Segmenten, oder ein gestuftes Ende mit einem Punkt
#: in der Mitte der Breite), bekommen eine Mittellinie mit Punkten gegenueber
#: jedem Punkt der langen Seiten: zwei Reihen, die ohne Knick in die
#: Gitter der Baender an den Enden laufen. Rueckmeldung (13.10.2026, Kundenmodell
#: Teil, nach 1.57.0): "Die Ecke ist nicht gleichmaessig rund und geht
#: in der Mitte nach innen" -- der Mittelpunkt am Uebergang Streifen /
#: Biegung lag zwischen Quads von 1 und 24 mm und wurde von der
#: Rueckrechnung 0,85 mm verschoben.
MITTELLINIE = True


def _dicht(lauf, n=32):
    """Dichter Linienzug eines Laufs auf den Kantenkurven (Umlaufrichtung):
    [(Bogenlaenge, (x, y, z))]."""
    out = []
    s_ = 0.0
    alt = None
    for t in lauf:
        rec = t["rec"]
        ps = [rec["params"][j] for j in t["order"]]
        for a, b in zip(ps, ps[1:]):
            for i in range(n + (1 if (t is lauf[-1] and b == ps[-1]) else 0)):
                p = _xyz(rec["curve"].Value(a + (b - a) * i / float(n)))
                if alt is not None:
                    s_ += math.sqrt(sum((p[x] - alt[x]) ** 2 for x in range(3)))
                out.append((s_, p))
                alt = p
    return out


def _bei(dicht, f):
    """Punkt bei Anteil f der Laenge."""
    L = dicht[-1][0] or 1.0
    z = f * L
    for (s0, p0), (s1, p1) in zip(dicht, dicht[1:]):
        if s0 <= z <= s1:
            w = (z - s0) / (s1 - s0) if s1 > s0 else 0.0
            return tuple(p0[i] + w * (p1[i] - p0[i]) for i in range(3))
    return dicht[-1][1] if f > 0.5 else dicht[0][1]


def _mittellinie(k, kette, points, uvs, knoten_von):
    """Zwei Reihen ueber eine Mittellinie (MITTELLINIE). Rueckgabe Polygone
    oder None."""
    import numpy as _np
    from . import paaren as _pa
    ad = k["surface"]
    if k.get("typ", "plane") != "plane":
        return None
    pl = ad.Plane()
    o_, xd, yd = pl.Location(), pl.XAxis().Direction(), pl.YAxis().Direction()

    def uv_von(p):
        d = (p[0] - o_.X(), p[1] - o_.Y(), p[2] - o_.Z())
        return (d[0] * xd.X() + d[1] * xd.Y() + d[2] * xd.Z(),
                d[0] * yd.X() + d[1] * yd.Y() + d[2] * yd.Z())
    A = kette(k["lang"][0])
    E1 = kette(k["enden"][0])
    B = kette(k["lang"][1])
    E2 = kette(k["enden"][1])
    if not (A[-1] == E1[0] and E1[-1] == B[0] and B[-1] == E2[0] and E2[-1] == A[0]):
        return None
    if len(E1) < 3 or len(E2) < 3:
        return None
    P = _np.array([_xyz(q) for q in points])
    da, db = _dicht(k["lang"][0]), _dicht(k["lang"][1])
    la, lb = da[-1][0], db[-1][0]

    def wahl(kette_):
        """Innerer Punkt eines Endes nahe der Mitte der Breite."""
        best = None
        for j in range(1, len(kette_) - 1):
            q = P[kette_[j]]
            dA = min(float(_np.linalg.norm(q - _np.array(p_))) for _s, p_ in da)
            dB = min(float(_np.linalg.norm(q - _np.array(p_))) for _s, p_ in db)
            if min(dA, dB) <= 0.25 * max(dA, dB):
                continue
            w = abs(dA - dB) / (dA + dB)
            if best is None or w < best[0]:
                best = (w, j)
        return None if best is None else best[1]
    j1, j2 = wahl(E1), wahl(E2)
    if j1 is None or j2 is None:
        return None
    m1, m2 = E1[j1], E2[j2]
    # Mittellinie von m2 (Seite von A[0]) nach m1: zu jedem inneren Punkt
    # einer langen Seite die Mitte zum Fusspunkt gegenueber (ab 1.58
    # senkrecht statt beim gleichen Anteil der Laenge)
    paare = []
    for j in A[1:-1]:
        p = tuple(float(x) for x in P[j])
        fb_ = _fuss(db, p)
        q = _bei(db, fb_[0] / lb if lb > 0 else 0.0)
        paare.append((_fuss(da, p)[0], tuple(0.5 * (p[i] + q[i]) for i in range(3))))
    for j in B[1:-1]:
        p = tuple(float(x) for x in P[j])
        fa_ = _fuss(da, p)
        q = _bei(da, fa_[0] / la if la > 0 else 0.0)
        paare.append((fa_[0], tuple(0.5 * (p[i] + q[i]) for i in range(3))))
    paare.sort()
    breite = float(k.get("breite") or 0.0) or 1.0
    tol = 0.15 * breite
    zus = []
    for s_, q in paare:
        if min(float(_np.linalg.norm(_np.array(q) - P[m])) for m in (m1, m2)) <= tol:
            continue
        if zus and s_ - zus[-1][0] <= tol:
            alt = zus[-1][1]
            zus[-1] = (0.5 * (zus[-1][0] + s_), tuple(0.5 * (alt[i] + q[i]) for i in range(3)))
            continue
        zus.append((s_, q))
    # Laenge der Haelften ohne Mittellinie; gerade Knotenzahl je Haelfte:
    # sonst einen Mittelpunkt weniger (den mit dem kleinsten Abstand)
    n1 = len(E2[j2:-1] + A + E1[1:j1]) + 1
    if (n1 + len(zus)) % 2:
        if not zus:
            return None
        ab = [min(f - (zus[i - 1][0] if i else 0.0),
                  (zus[i + 1][0] if i + 1 < len(zus) else la) - f)
              for i, (f, _q) in enumerate(zus)]
        zus = [x for i, x in enumerate(zus) if i != ab.index(min(ab))]
    M = [m2]
    for _s, q in zus:
        M.append(knoten_von(q, uv_von(q)))
    M.append(m1)
    # Haelfte A: E2[j2..] + A[1..] + E1[1..j1] + M rueckwaerts (ohne Enden)
    h1 = E2[j2:-1] + A + E1[1:j1] + list(reversed(M))[:-1]
    h2 = E1[j1:-1] + B + E2[1:j2] + M[:-1]
    P2 = _np.array([_xyz(q) for q in points])
    out = []
    alt_w = _pa.MAX_WINKEL
    _pa.MAX_WINKEL = max(alt_w, LANG_MAX_WINKEL)
    try:
        for h in (h1, h2):
            if len(h) % 2 or len(set(h)) != len(h) or len(h) > 28:
                return None
            qs = _pa.zerlege_gerade(P2, h)
            if not qs:
                return None
            out += [tuple(q) for q in qs]
    finally:
        _pa.MAX_WINKEL = alt_w
    return out


def build(k) -> dict:
    """Knoten, Dreiecke, Polygone, Kantenzuordnung (Format wie
    step2.trim.build)."""
    points: list = []
    uvs: list = []
    from .occ import cls
    gp_Pnt = cls("gp", "gp_Pnt")

    def knoten_von(p, uv):
        i = len(points)
        points.append(gp_Pnt(*p))
        uvs.append(uv)
        return i
    # Ecken ueber den Umlauf: Ende einer Kante = Anfang der naechsten (die
    # 3D-Kurven enden in STEP-Daten oft nur fast am selben Punkt; GEMESSEN
    # Kundenmodell, 10.10.2026: mit einem Schluessel aus gerundeten
    # Koordinaten bekam jede Ecke zwei Knoten).
    edges = []
    ids_von: Dict[int, List[int]] = {}
    teile = k["teile"]
    erster = None
    for nr_, t in enumerate(teile):
        ids_umlauf = []
        for pos, (p, uv) in enumerate(zip(t["pts"], t["uv"])):
            if pos == 0 and nr_ > 0:
                ids_umlauf.append(ids_von[id(teile[nr_ - 1])][-1])
            elif pos == len(t["pts"]) - 1 and nr_ == len(teile) - 1:
                ids_umlauf.append(erster)
            else:
                ids_umlauf.append(knoten_von(p, uv))
            if erster is None:
                erster = ids_umlauf[0]
        ids = [0] * len(t["order"])
        for pos, j in enumerate(t["order"]):
            ids[j] = ids_umlauf[pos]
        edges.append((t["edge"], ids, list(t["rec"]["params"])))
        ids_von[id(t)] = ids_umlauf

    def kette(lauf):
        out: List[int] = []
        for t in lauf:
            for n in ids_von[id(t)]:
                if not out or out[-1] != n:
                    out.append(n)
        return out
    a = kette(k["lang"][0])
    b = list(reversed(kette(k["lang"][1])))
    e1, e2 = (k.get("enden") or [[], []])
    if any(len(l) > 1 or (l and len(l[0]["pts"]) != 2) for l in (e1, e2)):
        # Ab 1.56 (lange Streifen): Enden mit Zwischenpunkten gehoeren zur
        # Kette a -- dann teilen a und b beide Endpunkte (Spitze)
        a = kette(list(e2) + list(k["lang"][0]) + list(e1))

    def anteile(kette_):
        ps = [_xyz(points[n]) for n in kette_]
        s = [0.0]
        for p, q in zip(ps, ps[1:]):
            s.append(s[-1] + math.sqrt(sum((q[i] - p[i]) ** 2
                                           for i in range(3))))
        g = s[-1] or 1.0
        return [(x / g, n) for x, n in zip(s, kette_)]
    loops = None
    mittellinie = False
    enden_k = k.get("enden") or [[], []]
    if MITTELLINIE and k.get("lang_modus") and not k.get("band") \
            and len(enden_k) == 2 and all(enden_k):
        n_vor = len(points)
        try:
            loops = _mittellinie(k, kette, points, uvs, knoten_von)
        except Exception:
            loops = None
        if loops is None:
            del points[n_vor:]
            del uvs[n_vor:]
    mittellinie = loops is not None
    if k.get("band") and len(enden_k) == 2 and all(enden_k):
        # Ab 1.57: vierseitiges Band mit gleich geteilten Gegenseiten und
        # mehr als einem Segment quer: ein Gitter (Coons-Flaeche in (u, v)),
        # Innenpunkte auf der Flaeche
        A_ = kette(k["lang"][0])
        E1 = kette(enden_k[0])
        B_ = kette(k["lang"][1])
        E2 = kette(enden_k[1])
        n_, m_ = len(A_) - 1, len(E1) - 1
        if (m_ >= 2 and len(B_) - 1 == n_ and len(E2) - 1 == m_ and n_ >= 1
                and A_[-1] == E1[0] and E1[-1] == B_[0] and B_[-1] == E2[0]
                and E2[-1] == A_[0]):
            G = [[None] * (m_ + 1) for _ in range(n_ + 1)]
            for i in range(n_ + 1):
                G[i][0] = A_[i]
                G[i][m_] = B_[n_ - i]
            for j in range(m_ + 1):
                G[n_][j] = E1[j]
                G[0][j] = E2[m_ - j]
            ad = k["surface"]

            def uv_(n):
                return uvs[n]
            for i in range(1, n_):
                for j in range(1, m_):
                    s_, t_ = i / float(n_), j / float(m_)
                    w = []
                    for x in (0, 1):
                        w.append((1 - t_) * uv_(G[i][0])[x] + t_ * uv_(G[i][m_])[x]
                                 + (1 - s_) * uv_(G[0][j])[x] + s_ * uv_(G[n_][j])[x]
                                 - ((1 - s_) * (1 - t_) * uv_(G[0][0])[x]
                                    + s_ * (1 - t_) * uv_(G[n_][0])[x]
                                    + (1 - s_) * t_ * uv_(G[0][m_])[x]
                                    + s_ * t_ * uv_(G[n_][m_])[x]))
                    q = ad.Value(w[0], w[1])
                    G[i][j] = knoten_von(_xyz(q), (w[0], w[1]))
            loops = [(G[i][j], G[i + 1][j], G[i + 1][j + 1], G[i][j + 1])
                     for i in range(n_) for j in range(m_)]
    if loops is None and k.get("lang_modus"):
        # Ab 1.56: lange Streifen -- gerade Randzahl: beste Zerlegung des
        # ganzen Rands in Quads nur ueber Diagonalen (step2.paaren, groesster
        # kleinster Winkel). Der Reissverschluss gab bei verschieden
        # geteilten Seiten lange spitze Dreiecke (Kundenmodell, Ebene
        # zwischen zwei Kegeln: oben 1, unten 2 Segmente).
        rand: List[int] = []
        for t in teile:
            for n in ids_von[id(t)]:
                if not rand or rand[-1] != n:
                    rand.append(n)
        if len(rand) > 1 and rand[-1] == rand[0]:
            rand.pop()
        if len(rand) % 2 == 0 and len(set(rand)) == len(rand) and len(rand) <= 24:
            try:
                import numpy as _np
                from . import paaren as _pa
                P_ = _np.array([_xyz(p_) for p_ in points])
                # Punkte auf geraden Kanten liegen fast gestreckt (bis 180
                # Grad) -- im Streifen erlaubt, die Ebene bleibt eben
                alt_w = _pa.MAX_WINKEL
                _pa.MAX_WINKEL = max(alt_w, LANG_MAX_WINKEL)
                try:
                    qs = _pa.zerlege_gerade(P_, rand)
                finally:
                    _pa.MAX_WINKEL = alt_w
                if qs:
                    loops = [tuple(q) for q in qs]
            except Exception:
                loops = None
    if loops is None:
        loops = reissverschluss(anteile(a), anteile(b))
    if not loops:
        raise StreifenError("leer")

    def flaeche2(loop):
        return sum(uvs[loop[i - 1]][0] * uvs[loop[i]][1]
                   - uvs[loop[i]][0] * uvs[loop[i - 1]][1]
                   for i in range(len(loop)))
    if sum(flaeche2(l) for l in loops) < 0.0:
        loops = [tuple(reversed(l)) for l in loops]
    tris = [(l[0], l[i], l[i + 1]) for l in loops for i in range(1, len(l) - 1)]
    # jeder Randknoten muss vorkommen, und der Netzrand ist genau der Rand
    benutzt = {n for t in tris for n in t}
    if len(benutzt) != len(points):
        raise StreifenError("Knoten ohne Dreieck")
    from .weld import boundary_matches
    seg = [(x, y) for _e, ids, _p in edges for x, y in zip(ids, ids[1:])]
    if not boundary_matches(tris, seg):
        raise StreifenError("Rand passt nicht")
    return {"points": points, "uv": uvs, "triangles": tris,
            "loops": loops, "loops_quads": loops, "edges": edges,
            "mittellinie": mittellinie}
