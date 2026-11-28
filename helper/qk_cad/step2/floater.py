# -*- coding: utf-8 -*-
"""step2.floater -- kleine aufgesetzte Details als Floater (qk_cad 1.48.0 e,
Abtrennen neu in 1.48.3).

Im Hard-Surface-Modellieren liegen kleine Details (Zapfen, Stege,
Schriftplatten, Logos, Schrift, Skalen) oft als eigene, NICHT verbundene
Geometrie auf der Flaeche ("Floater"): Der Grundkoerper bleibt einfach und
laesst sich leicht weiterbearbeiten, die Details lassen sich verschieben
oder weglassen.

Hier aus der CAD-Form:

1. **Kandidaten.** Eine Flaeche F hat einen inneren Rand W (Innenkontur).
   Die Flaechen jenseits von W, zusammenhaengend ueber gemeinsame Kanten
   und ohne F zu ueberqueren, bilden ein Merkmal. Es zaehlt nur, wenn es F
   ausschliesslich ueber W beruehrt, mit seinem Fuss nicht fast bis an den
   Rand von F reicht (`RAND_ANTEIL`), klein ist (Kastendiagonale hoechstens
   `MAX_MM` und hoechstens `MAX_ANTEIL` der Teilegroesse, hoechstens
   `MAX_FLAECHEN` Flaechen) und AUF F sitzt: Schwerpunkt auf der
   Aussenseite von F und -- seit 1.48.3 -- positives Volumen zwischen den
   Detailflaechen und F. Zapfen ja, Taschen, Gravuren und Bohrungen nein
   (die bleiben im Grundkoerper). Durchgehende Bohrungen fallen von selbst
   heraus -- ihre Wand fuehrt zur Gegenseite und damit ins ganze Teil.
2. **Abtrennen** (ab 1.48.3): F verliert den Innenrand W, die
   Detailflaechen fallen weg -- ein Umbau der Topologie
   (`BRepTools_ReShape`), keine Boolesche Operation. F ist danach
   dieselbe Flaeche ohne das Loch, alle Kanten bleiben unveraendert. Das
   Ergebnis gilt nur, wenn es ein gueltiger, geschlossener Koerper mit
   genau den uebrigen Flaechen ist; sonst bleibt das Teil unveraendert
   (Rueckfall, Grund in den Kennzahlen).
3. Die Merkmale kommen als offene Flaechenverbaende zurueck; vernetzt
   werden sie wie der Rest (step2.obj), als eigene Inseln im selben
   Objekt. Ihr offener Rand liegt genau auf F.
4. Ab 1.52.1 in einem zweiten Durchgang auch Details ueber der Naht
   zweier Flaechen (kein Innenrand, siehe "Details auf der Naht" unten):
   Ziffern und Striche am Ende eines Skalenbands (Torus -> Kugel).

Bohrungen und Taschen bleiben. Gravuren (Vertiefungen hinter einem
inneren Rand von F: Schrift, Zeichen, kleine Sackloecher) bis `GRAVUR_MM`
werden ab 1.48.3 geschlossen -- derselbe Umbau, nur ohne Insel: F bekommt
das Loch zurueck, die Vertiefung faellt weg (Volumen negativ, siehe
`_detailvolumen`). Durchgehende Bohrungen beruehren die Gegenseite und
bleiben immer. Vorgabe: beides aus (`MAX_MM` = `GRAVUR_MM` = 0).

Bis 1.48.2 trennte `BRepAlgoAPI_Defeaturing` die Details ab. GEMESSEN
(Kundenmodell, 12.10.2026): 19 erhabene Buchstaben auf einer Ebene --
jeder einzeln entfernt aenderte das Volumen um Werte, die nicht zum
Buchstaben passten (abgelehnt), zusammen kein gueltiger Koerper. Dazu
waren die Kaesten von Details auf einem Torus falsch: `BRepBndLib.Add`
lieferte fuer 2,3 bis 2,5 mm grosse Ziffern 66,7 bis 67,6 mm Diagonale
(der Kasten des halben Torus) -- alle 53 Ziffern und Striche der Skala
galten als zu gross. Jetzt `AddOptimal` (enger Kasten).
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

from .occ import cls, const, static

#: Groesste Kastendiagonale eines Details in mm (0 = Floater aus).
MAX_MM = 0.0
#: Ab 1.48.3: Gravuren (Vertiefungen, die F nur ueber ihren Rand W
#: beruehren: Schrift, Markierungen, kleine Sackloecher) bis zu dieser
#: Kastendiagonale in mm schliessen -- F bekommt das Loch zurueck, die
#: Vertiefung faellt weg (keine Insel). 0 = aus.
GRAVUR_MM = 0.0
#: ... und hoechstens dieser Anteil der Kastendiagonale des Teils.
MAX_ANTEIL = 0.25
#: ... und hoechstens so viele Flaechen.
MAX_FLAECHEN = 200
#: Der Fuss eines Details (sein innerer Rand auf F) muss mindestens diesen
#: Anteil seiner Kastendiagonale vom Aussenrand von F entfernt sein -- ein
#: Detail SITZT auf der Flaeche. GEMESSEN (11.10.2026): Zapfen, Stege,
#: Schraubdome, Typenschild, Nocken (Testmodell B) 0,30 bis 2,2; tragende Laschen
#: und Augen am Ende eines Hebels (Testmodell E) 0,01 bis 0,06 -- die fuellen
#: ihre Grundflaeche fast ganz aus und sind keine Details.
RAND_ANTEIL = 0.15
#: Hoechstens so viele Details je Teil (sonst keine -- Laufzeit).
MAX_DETAILS = 400
#: Ab 1.48.3: Details mit diesem Vielfachen der Toleranz (und des Winkels)
#: vernetzen -- Schrift und Skalen sind klein, ihr Rand traegt sonst die
#: meisten Punkte. 1 = wie der Grundkoerper. GEMESSEN (Kundenmodell,
#: SubD, 5 mm, 12.10.2026): 1 -> 5 660 Polygone, 2 -> 4 951 (groesste
#: Abweichung der Grenzflaeche bleibt bei 0,1 mm), 3 -> 4 886, aber
#: Buchstaben 0,2 mm daneben (so hoch sind sie).
DETAIL_FAKTOR = 2.0
#: 3 ab 1.52.1: Details ueber der Naht zweier Flaechen (`NAHT`).
#: 4 ab 1.54.0: Innenflaechen auf F bleiben weg (`GEGEN`).
FLOATER_REV = 5
#: Ab 1.54.0: Flaechen eines Details, die ganz auf F liegen -- die
#: Innenflaeche einer Ziffer "0", "6", "8" oder eines Rings auf Hoehe von F
#: --, gehoeren nicht zum Floater: F deckt sie nach dem Abtrennen schon ab
#: (F verliert den ganzen Innenrand). GEMESSEN (Ring R 3 / 1,5 auf einer
#: Platte, 13.10.2026): bis 1.53 lag die Kreisflaeche R 1,5 zweimal auf
#: z = 3 -- im Floater und in F (z-fighting beim Rendern). Der Floater ist
#: ohnehin unten offen; ohne die Flaeche endet auch seine Innenwand offen
#: auf F.
GEGEN = True
#: Abstand (mm), bis zu dem ein Punkt der Flaeche als auf F gilt.
GEGEN_TOL = 0.01
#: Punkte je Kante fuer die Pruefung.
GEGEN_PUNKTE = 5


def aktiv() -> bool:
    return MAX_MM > 0 or GRAVUR_MM > 0


def _box(shapes):
    """Enger Kasten (AddOptimal); aeltere Bindungen ohne AddOptimal: Add."""
    Bnd_Box = cls("Bnd", "Bnd_Box")
    b = Bnd_Box()
    try:
        add = static("BRepBndLib", "BRepBndLib", "AddOptimal")
        for s in shapes:
            add(s, b, False, False)
    except Exception:
        b = Bnd_Box()
        add = static("BRepBndLib", "BRepBndLib", "Add")
        for s in shapes:
            add(s, b, False)
    if b.IsVoid():
        return None
    lo, hi = b.CornerMin(), b.CornerMax()      # Get() ist in OCP 8 anders
    return (lo.X(), lo.Y(), lo.Z(), hi.X(), hi.Y(), hi.Z())


def _diag(k):
    if k is None:
        return 0.0
    return math.sqrt((k[3] - k[0]) ** 2 + (k[4] - k[1]) ** 2 + (k[5] - k[2]) ** 2)


def _schwerpunkt(faces):
    GProp = cls("GProp", "GProp_GProps")
    surf = static("BRepGProp", "BRepGProp", "SurfaceProperties")
    g = GProp()
    for f in faces:
        h = GProp()
        surf(f, h)
        g.Add(h)
    c = g.CentreOfMass()
    return c, g.Mass()


def _aussen(face, punkt) -> float:
    """Abstand des Punkts von F mit Vorzeichen: > 0 auf der Aussenseite
    (Richtung der Flaechennormale, Orientierung der Flaeche beachtet)."""
    surface = static("BRep", "BRep_Tool", "Surface")(face)
    Proj = cls("GeomAPI", "GeomAPI_ProjectPointOnSurf")
    pr = Proj(punkt, surface)
    if pr.NbPoints() == 0:
        return 0.0
    u, v = pr.LowerDistanceParameters()
    gp_Pnt, gp_Vec = cls("gp", "gp_Pnt"), cls("gp", "gp_Vec")
    p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    surface.D1(u, v, p, du, dv)
    n = du.Crossed(dv)
    if n.Magnitude() < 1e-12:
        return 0.0
    n.Normalize()
    if face.Orientation() == const("TopAbs", "TopAbs_REVERSED",
                                   "TopAbs_Orientation"):
        n.Reverse()
    d = gp_Vec(p, punkt)
    return d.Dot(n)


def _deckel(face, wire):
    """Der Teil von F innerhalb von W als eigene Flaeche (dieselbe Flaeche,
    W als Aussenrand), nach innen gerichtet: zusammen mit den
    Detailflaechen eine geschlossene Huelle um das Detail."""
    as_face = static("TopoDS", "TopoDS", "Face")
    BB = cls("BRep", "BRep_Builder")
    d = as_face(face.EmptyCopied())
    BB().Add(d, wire.Reversed())
    d.Reverse()
    return d


def _detailvolumen(face, wire, faces) -> float:
    """Volumen des Details mit Vorzeichen: > 0 fuer ein aufgesetztes Detail
    (das Material gehoert zum Koerper), < 0 fuer eine Vertiefung. Die
    Detailflaechen und der Deckel auf F (`_deckel`) bilden eine
    geschlossene Huelle; deren Volumen ist genau das, um das der Koerper
    beim Abtrennen kleiner wird. (Ein Volumen ueber die offenen
    Detailflaechen allein taugt nicht: `BRepGProp` liefert fuer einzelne
    ebene Flaechen 0, gemessen 12.10.2026.)"""
    GProp = cls("GProp", "GProp_GProps")
    vol = static("BRepGProp", "BRepGProp", "VolumeProperties")
    g = GProp()
    vol(_verbund(list(faces) + [_deckel(face, wire)]), g, False)
    return g.Mass()


def kandidaten(solid, max_mm=None, stats=None, gravur_mm=None,
               teil=None) -> List[Dict]:
    """Positive kleine Merkmale eines Koerpers (siehe Moduldoku), mit
    `gravur_mm` > 0 auch Gravuren bis zu dieser Groesse. Jeder Eintrag:
    {"basis": Flaechennummer von F, "flaeche": F, "wire": W, "faces":
    [Flaechen], "nummern": [...], "diag": mm, "gravur": bool}."""
    max_mm = MAX_MM if max_mm is None else max_mm
    gravur_mm = GRAVUR_MM if gravur_mm is None else gravur_mm
    stats = {} if stats is None else stats
    TopExp_Explorer = cls("TopExp", "TopExp_Explorer")
    outer_wire = static("BRepTools", "BRepTools", "OuterWire")
    as_face = static("TopoDS", "TopoDS", "Face")
    as_wire = static("TopoDS", "TopoDS", "Wire")
    FACE = const("TopAbs", "TopAbs_FACE", "TopAbs_ShapeEnum")
    EDGE = const("TopAbs", "TopAbs_EDGE", "TopAbs_ShapeEnum")
    WIRE = const("TopAbs", "TopAbs_WIRE", "TopAbs_ShapeEnum")

    # Nummern fuer Flaechen und Kanten ohne TopTools-Maps (die heissen in
    # OCP 8 anders): Eimer nach Hash, darin IsSame -- wie step2.weld.
    eimer: Dict[int, list] = {}

    def kante_nr(e):
        try:
            h = hash(e)
        except TypeError:
            h = e.HashCode(2147483647)
        liste = eimer.setdefault(h, [])
        for e2, nr in liste:
            if e2.IsSame(e):
                return nr
        nr = sum(len(v) for v in eimer.values())
        liste.append((e, nr))
        return nr

    faces = []
    ex = TopExp_Explorer(solid, FACE)
    while ex.More():
        f = as_face(ex.Current())
        ex.Next()
        if not any(f.IsSame(g) for g in faces[-1:]):
            faces.append(f)
    kanten_von: List[set] = []
    flaechen_an: Dict[int, set] = {}
    for i, f in enumerate(faces):
        ks = set()
        ex = TopExp_Explorer(f, EDGE)
        while ex.More():
            nr = kante_nr(ex.Current())
            ex.Next()
            ks.add(nr)
            flaechen_an.setdefault(nr, set()).add(i)
        kanten_von.append(ks)
    if teil is None:
        teil = _diag(_box([solid]))
    grenze = min(max_mm, MAX_ANTEIL * teil) if teil > 0 else max_mm
    grenze_g = min(gravur_mm, MAX_ANTEIL * teil) if teil > 0 else gravur_mm
    out: List[Dict] = []
    gesehen = set()
    for i, f in enumerate(faces):
        try:
            aussen_w = outer_wire(f)
        except Exception:
            continue
        wx = TopExp_Explorer(f, WIRE)
        while wx.More():
            w = as_wire(wx.Current())
            wx.Next()
            if w.IsSame(aussen_w):
                continue
            stats["inner_wires"] = stats.get("inner_wires", 0) + 1
            wk = set()
            ex = TopExp_Explorer(w, EDGE)
            while ex.More():
                wk.add(kante_nr(ex.Current()))
                ex.Next()
            start = {g for e in wk for g in flaechen_an.get(e, ()) if g != i}
            komp, stapel, leck = set(start), list(start), False
            while stapel and not leck:
                g = stapel.pop()
                for e in kanten_von[g]:
                    for h in flaechen_an.get(e, ()):
                        if h == i:
                            if e not in wk:
                                leck = True       # beruehrt F woanders
                        elif h not in komp:
                            komp.add(h)
                            stapel.append(h)
                            if len(komp) > MAX_FLAECHEN:
                                leck = True
                if leck:
                    break
            if leck or not komp:
                stats["rejected_connected"] = stats.get("rejected_connected", 0) + 1
                continue
            schluessel = frozenset(komp)
            if schluessel in gesehen:
                continue
            gesehen.add(schluessel)
            ff = [faces[g] for g in sorted(komp)]
            d = _diag(_box(ff))
            if d > max(grenze, grenze_g):
                stats["rejected_size"] = stats.get("rejected_size", 0) + 1
                # Fuer die Meldung: kleinstes zu grosses Detail
                stats["smallest_rejected_mm"] = round(min(
                    stats.get("smallest_rejected_mm", d), d), 2)
                continue
            try:
                c, _a = _schwerpunkt(ff)
                s = _aussen(f, c)
            except Exception:
                s = 0.0
            if s <= 1e-6 * max(d, 1e-9):
                # Vertiefung: Gravur, wenn klein genug (der Rand von F
                # spielt keine Rolle -- W liegt ganz in F)
                if d <= grenze_g:
                    out.append({"basis": i, "flaeche": f, "wire": w,
                                "faces": ff, "nummern": sorted(komp),
                                "diag": d, "gravur": True})
                else:
                    stats["rejected_inside"] = stats.get("rejected_inside", 0) + 1
                continue
            if d > grenze:
                stats["rejected_size"] = stats.get("rejected_size", 0) + 1
                stats["smallest_rejected_mm"] = round(min(
                    stats.get("smallest_rejected_mm", d), d), 2)
                continue
            try:
                Dist = cls("BRepExtrema", "BRepExtrema_DistShapeShape")
                rand = Dist(w, aussen_w).Value()
                fuss = _diag(_box([w]))
            except Exception:
                rand, fuss = 0.0, 1.0
            if rand < RAND_ANTEIL * fuss:
                stats["rejected_edge"] = stats.get("rejected_edge", 0) + 1
                continue
            out.append({"basis": i, "flaeche": f, "wire": w, "faces": ff,
                        "nummern": sorted(komp), "diag": d, "gravur": False})
    # Verschachtelt (Detail auf Detail): nur das aeussere behalten
    out.sort(key=lambda k: -len(k["nummern"]))
    belegt, rein = set(), []
    for k in out:
        if belegt & set(k["nummern"]) or k["basis"] in belegt:
            continue
        belegt |= set(k["nummern"])
        rein.append(k)
    return rein


def _volumen(shape) -> float:
    GProp = cls("GProp", "GProp_GProps")
    vol = static("BRepGProp", "BRepGProp", "VolumeProperties")
    g = GProp()
    vol(shape, g)
    return g.Mass()


def _gueltig(shape) -> bool:
    try:
        A = cls("BRepCheck", "BRepCheck_Analyzer")
        return bool(A(shape).IsValid())
    except Exception:
        return True


def _offene_kanten(shape) -> int:
    """Kanten mit nur einer Flaeche -- ohne entartete Kanten (Kegelspitze,
    Kugelpol), die gehoeren immer nur zu einer. GEMESSEN (Kundenmodell,
    12.10.2026): mit ihnen zaehlten Teil 4 und Teil 16 solche
    Kanten schon VOR dem Umbau, und jeder Floater fiel durch; ohne sie 0.
    Verglichen wird trotzdem mit dem Koerper vor dem Umbau."""
    TopExp_Explorer = cls("TopExp", "TopExp_Explorer")
    FACE = const("TopAbs", "TopAbs_FACE", "TopAbs_ShapeEnum")
    EDGE = const("TopAbs", "TopAbs_EDGE", "TopAbs_ShapeEnum")
    as_face = static("TopoDS", "TopoDS", "Face")
    as_edge = static("TopoDS", "TopoDS", "Edge")
    entartet = static("BRep", "BRep_Tool", "Degenerated")
    eimer: Dict[int, list] = {}
    ex = TopExp_Explorer(shape, FACE)
    while ex.More():
        f = as_face(ex.Current())
        ex.Next()
        ee = TopExp_Explorer(f, EDGE)
        while ee.More():
            e = ee.Current()
            ee.Next()
            try:
                if entartet(as_edge(e)):
                    continue
            except Exception:
                pass
            try:
                h = hash(e)
            except TypeError:
                h = e.HashCode(2147483647)
            liste = eimer.setdefault(h, [])
            for eintrag in liste:
                if eintrag[0].IsSame(e):
                    eintrag[1] += 1
                    break
            else:
                liste.append([e, 1])
    return sum(1 for liste in eimer.values() for _e, n in liste if n == 1)


def _auf_grund(g, grund, tol=None) -> bool:
    """Ab 1.54.0: Liegt die Flaeche g ganz auf einer der Flaechen in
    `grund` (gleiche Lage, gleiche Richtung)? Punkte auf allen Kanten von g
    und ein Punkt auf der Flaeche von g (Schwerpunkt, auf g projiziert)
    hoechstens `tol` von der Flaeche, Normalen gleich gerichtet."""
    tol = GEGEN_TOL if tol is None else tol
    TopExp_Explorer = cls("TopExp", "TopExp_Explorer")
    Curve = cls("BRepAdaptor", "BRepAdaptor_Curve")
    Props = cls("GProp", "GProp_GProps")
    Proj = cls("GeomAPI", "GeomAPI_ProjectPointOnSurf")
    EDGE = const("TopAbs", "TopAbs_EDGE", "TopAbs_ShapeEnum")
    as_edge = static("TopoDS", "TopoDS", "Edge")
    surface = static("BRep", "BRep_Tool", "Surface")
    flaeche = static("BRepGProp", "BRepGProp", "SurfaceProperties")
    punkte = []
    ex = TopExp_Explorer(g, EDGE)
    while ex.More():
        e = as_edge(ex.Current())
        ex.Next()
        try:
            c = Curve(e)
            a, b = c.FirstParameter(), c.LastParameter()
        except Exception:
            return False
        n = max(2, GEGEN_PUNKTE)
        for i in range(n):
            punkte.append(c.Value(a + (b - a) * i / (n - 1)))
    if not punkte:
        return False
    try:
        pr = Props()
        flaeche(g, pr)
        pj = Proj(pr.CentreOfMass(), surface(g))
        if pj.NbPoints() == 0:
            return False
        mitte = pj.NearestPoint()
        n_g = _normale(g, mitte)
    except Exception:
        return False
    if n_g is None:
        return False
    for f in grund:
        if f is None:
            continue
        try:
            geom = surface(f)
        except Exception:
            continue
        if _flaechenabstand(geom, mitte) > tol:
            continue
        if any(_flaechenabstand(geom, p) > tol for p in punkte):
            continue
        try:
            n_f = _normale(f, mitte)
        except Exception:
            n_f = None
        if n_f is None:
            continue
        if n_f[0] * n_g[0] + n_f[1] * n_g[1] + n_f[2] * n_g[2] > 0.999:
            return True
    return False


def _floater_flaechen(k, stats=None) -> list:
    """Ab 1.54.0 (GEGEN): die Flaechen des Details ohne die, die auf F
    liegen (bei Naht-Details: auf einer der beiden Flaechen). Bleibt nichts
    uebrig, alle."""
    ff = list(k["faces"])
    if not GEGEN:
        return ff
    grund = [k.get("flaeche"), k.get("flaeche2")]
    rest = []
    for g in ff:
        try:
            weg = _auf_grund(g, grund)
        except Exception:
            weg = False
        if not weg:
            rest.append(g)
    if not rest or len(rest) == len(ff):
        return ff
    if stats is not None:
        stats["counter_faces"] = stats.get("counter_faces", 0) + len(ff) - len(rest)
    return rest


def _verbund(faces):
    BB = cls("BRep", "BRep_Builder")
    Comp = cls("TopoDS", "TopoDS_Compound")
    c = Comp()
    b = BB()
    b.MakeCompound(c)
    for f in faces:
        b.Add(c, f)
    return c


def _ohne(solid, ks):
    """Der Koerper ohne diese Details: Innenrand W raus aus F, Detail-
    flaechen raus (BRepTools_ReShape). Rueckgabe Form oder None."""
    RS = cls("BRepTools", "BRepTools_ReShape")
    SHAPE = const("TopAbs", "TopAbs_SHAPE", "TopAbs_ShapeEnum")
    rs = RS()
    for k in ks:
        rs.Remove(k["wire"])
        for f in k["faces"]:
            rs.Remove(f)
    neu = rs.Apply(solid, SHAPE)
    if neu is None or neu.IsNull():
        return None
    return neu


def _zahl_flaechen(shape) -> int:
    TopExp_Explorer = cls("TopExp", "TopExp_Explorer")
    FACE = const("TopAbs", "TopAbs_FACE", "TopAbs_ShapeEnum")
    n = 0
    ex = TopExp_Explorer(shape, FACE)
    while ex.More():
        n += 1
        ex.Next()
    return n


def _pruefe(solid, ks, offen0=None, umbau=None):
    """(neue Form, None) oder (None, Grund). Der Umbau ist ohne Rechnung
    an der Geometrie -- geprueft wird, dass eine gueltige, geschlossene
    Solid mit genau den uebrigen Flaechen herauskommt. `umbau`: `_ohne`
    (Vorgabe) oder ab 1.52.1 `_ohne_naht`.

    Das Volumen des ganzen Koerpers taugt dafuer NICHT. GEMESSEN (Kundenmodell
    Teil, 50 599 mm3, 12.10.2026): einzelne Buchstaben mit 0,41 bis
    0,56 mm3 aendern das berechnete Volumen um -1,8 bis +3,2 mm3, die 29
    Ziffern auf dem Torus (4,7 mm3) um -27,8 mm3 -- die numerische
    Integration der grossen Flaechen streut staerker, als die Details
    wiegen. Das Detailvolumen selbst (geschlossene Huelle, `_detailvolumen`)
    ist genau."""
    try:
        neu = (umbau or _ohne)(solid, ks)
    except Exception as exc:
        return None, ("%s: %s" % (type(exc).__name__, exc))[:200]
    if neu is None:
        return None, "Umbau ohne Ergebnis"
    SOLID = const("TopAbs", "TopAbs_SOLID", "TopAbs_ShapeEnum")
    if neu.ShapeType() != SOLID:
        return None, "Umbau ergibt keine Solid"
    soll = _zahl_flaechen(solid) - sum(len(k["faces"]) for k in ks)
    ist = _zahl_flaechen(neu)
    if ist != soll:
        return None, "Grundkoerper mit %d statt %d Flaechen" % (ist, soll)
    if not _gueltig(neu):
        return None, "Grundkoerper ungueltig"
    offen = _offene_kanten(neu)
    if offen0 is None:
        offen0 = _offene_kanten(solid)
    if offen > offen0:
        return None, "Grundkoerper offen (%d Kanten, vorher %d)" % (offen, offen0)
    return neu, None


def _kastenvolumen(k):
    b = _box(k["faces"])
    if b is None:
        return 0.0
    return max(b[3] - b[0], 0) * max(b[4] - b[1], 0) * max(b[5] - b[2], 0)


# ---------------------------------------------------------------------------
# Ab 1.52.1: Details auf der Naht zweier Flaechen
# ---------------------------------------------------------------------------
#
# Ein Detail, das ueber der Grenze zweier Flaechen F1 und F2 sitzt (Ziffern
# am Ende eines Skalenbands: Torus -> Kugel), hat keinen Innenrand: sein Fuss
# ist auf F1 eine Kerbe im Rand (Lauf L1 von Va nach Vb) und auf F2 ebenso
# (L2 von Vb nach Va). Die Naht F1|F2 ist dort unterbrochen -- die Kante
# davor endet in Va, die danach beginnt in Vb. Abtrennen: eine neue Kante N
# von Va nach Vb auf der Naht (Brueckenkante), F1 bekommt N statt L1, F2 N
# statt L2, die Detailflaechen fallen weg -- wieder nur ein Umbau der
# Topologie, keine Boolesche Operation. N muss auf beiden Flaechen liegen
# (`NAHT_TOL`), sonst bleibt das Detail dran.

#: Ab 1.52.1: Details ueber der Naht zweier Flaechen ebenfalls abtrennen.
NAHT = True
#: Groesster Abstand (mm) der Brueckenkante von beiden Flaechen.
NAHT_TOL = 0.01
#: Die Brueckenkante ist hoechstens so viel laenger als ihre Sehne.
NAHT_LAENGE = 3.0
#: Abtastpunkte je Brueckenkante (Abstand, Laenge).
NAHT_PUNKTE = 24
#: Nur ueber tangentialen Naehten: Die Normalen von F1 und F2 liegen an
#: beiden Enden der Luecke hoechstens so weit (Grad) auseinander. Eine
#: Rippe in der Ecke zwischen Boden und Wand sitzt auch "ueber einer Naht",
#: ist aber kein Detail auf der Flaeche (test_floater: Schraubdom mit Rippe
#: zur Wand bleibt). Kundenmodell: Torus -> Kugel, tangential.
NAHT_WINKEL = 5.0


def _topologie(solid):
    """Flaechen (wie im Koerper orientiert), Kantennummer je Kante, Kanten
    je Flaeche, Flaechen je Kante -- ohne TopTools-Maps (wie `kandidaten`)."""
    TopExp_Explorer = cls("TopExp", "TopExp_Explorer")
    as_face = static("TopoDS", "TopoDS", "Face")
    FACE = const("TopAbs", "TopAbs_FACE", "TopAbs_ShapeEnum")
    EDGE = const("TopAbs", "TopAbs_EDGE", "TopAbs_ShapeEnum")
    eimer: Dict[int, list] = {}
    zahl = [0]

    def kante_nr(e):
        try:
            h = hash(e)
        except TypeError:
            h = e.HashCode(2147483647)
        liste = eimer.setdefault(h, [])
        for e2, nr in liste:
            if e2.IsSame(e):
                return nr
        nr = zahl[0]
        zahl[0] += 1
        liste.append((e, nr))
        return nr

    faces = []
    ex = TopExp_Explorer(solid, FACE)
    while ex.More():
        f = as_face(ex.Current())
        ex.Next()
        if not any(f.IsSame(g) for g in faces[-1:]):
            faces.append(f)
    kanten_von: List[set] = []
    flaechen_an: Dict[int, set] = {}
    for i, f in enumerate(faces):
        ks = set()
        ex = TopExp_Explorer(f, EDGE)
        while ex.More():
            nr = kante_nr(ex.Current())
            ex.Next()
            ks.add(nr)
            flaechen_an.setdefault(nr, set()).add(i)
        kanten_von.append(ks)
    return faces, kante_nr, kanten_von, flaechen_an


def _umlaeufe(face, kante_nr):
    """Je Rand der Flaeche die Kanten in Laufrichtung (BRepTools_WireExplorer,
    orientiert wie im Rand): [(Rand, [(Kante, Nummer), ...]), ...]. Ein Rand,
    den der WireExplorer nicht ganz durchlaeuft, bekommt eine leere Liste
    (an ihm wird nichts geaendert)."""
    TopExp_Explorer = cls("TopExp", "TopExp_Explorer")
    WireExplorer = cls("BRepTools", "BRepTools_WireExplorer")
    as_wire = static("TopoDS", "TopoDS", "Wire")
    WIRE = const("TopAbs", "TopAbs_WIRE", "TopAbs_ShapeEnum")
    EDGE = const("TopAbs", "TopAbs_EDGE", "TopAbs_ShapeEnum")
    out = []
    wx = TopExp_Explorer(face, WIRE)
    while wx.More():
        w = as_wire(wx.Current())
        wx.Next()
        n_alle = 0
        ex = TopExp_Explorer(w, EDGE)
        while ex.More():
            n_alle += 1
            ex.Next()
        lauf = []
        try:
            we = WireExplorer(w, face)
            while we.More():
                e = we.Current()
                we.Next()
                lauf.append((e, kante_nr(e)))
        except Exception:
            lauf = []
        out.append((w, lauf if len(lauf) == n_alle else []))
    return out


def _ecke(e, ende):
    """Erster bzw. letzter Punkt der Kante in ihrer Orientierung."""
    fn = static("TopExp", "TopExp", "LastVertex" if ende else "FirstVertex")
    return fn(e, True)


_PNT = []


def _pnt(v):
    if not _PNT:
        _PNT.append(static("BRep", "BRep_Tool", "Pnt"))
    return _PNT[0](v)


def _normale(face, p):
    """Einheitsnormale der Flaeche (Orientierung beachtet) am Fusspunkt von
    p, als (x, y, z); None, wenn es keine gibt."""
    surface = static("BRep", "BRep_Tool", "Surface")(face)
    Proj = cls("GeomAPI", "GeomAPI_ProjectPointOnSurf")
    pr = Proj(p, surface)
    if pr.NbPoints() == 0:
        return None
    u, v = pr.LowerDistanceParameters()
    gp_Pnt, gp_Vec = cls("gp", "gp_Pnt"), cls("gp", "gp_Vec")
    q, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    surface.D1(u, v, q, du, dv)
    n = du.Crossed(dv)
    if n.Magnitude() < 1e-12:
        return None
    n.Normalize()
    if face.Orientation() == const("TopAbs", "TopAbs_REVERSED",
                                   "TopAbs_Orientation"):
        n.Reverse()
    return (n.X(), n.Y(), n.Z())


def _nahtwinkel(f1, f2, punkte) -> float:
    """Groesster Winkel (Grad) zwischen den Normalen von F1 und F2 an den
    Punkten; 180, wenn eine fehlt."""
    w = 0.0
    for p in punkte:
        try:
            a, b = _normale(f1, p), _normale(f2, p)
        except Exception:
            a = b = None
        if a is None or b is None:
            return 180.0
        c = max(-1.0, min(1.0, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))
        w = max(w, math.degrees(math.acos(c)))
    return w


def _flaechenabstand(geom, p) -> float:
    Proj = cls("GeomAPI", "GeomAPI_ProjectPointOnSurf")
    try:
        pr = Proj(p, geom)
        if pr.NbPoints() == 0:
            return float("inf")
        return pr.LowerDistance()
    except Exception:
        return float("inf")


def _feld_pnt(n):
    try:
        H = cls("TColgp", "TColgp_HArray1OfPnt")
    except Exception:                                   # OCP 8
        from .occ import mod
        H = getattr(mod("OCP.collections"), "HArray1_gp_Pnt")
    return H(1, n)


def _kante(geom, v1, v2, p1=None, p2=None):
    Make = cls("BRepBuilderAPI", "BRepBuilderAPI_MakeEdge")
    try:
        mk = Make(geom, v1, v2) if p1 is None else Make(geom, v1, v2, p1, p2)
        if not mk.IsDone():
            return None
        return mk.Edge()
    except Exception:
        return None


def _bruecke_analytisch(e, vorwaerts, am_ende, v_anker, v_ziel):
    """Gerade oder Kreis der Kante e ueber den Anker hinaus bis zum Ziel.
    Der Anker liegt in Laufrichtung am Ende der Kante (am_ende) oder an
    ihrem Anfang. Rueckgabe Kante (orientiert wie die Kurve) oder None."""
    Adaptor = cls("BRepAdaptor", "BRepAdaptor_Curve")
    LINE = const("GeomAbs", "GeomAbs_Line", "GeomAbs_CurveType")
    CIRCLE = const("GeomAbs", "GeomAbs_Circle", "GeomAbs_CurveType")
    param = static("ElCLib", "ElCLib", "Parameter")
    ad = Adaptor(e)
    typ = ad.GetType()
    if vorwaerts == am_ende:
        ta, s = ad.LastParameter(), 1.0
    else:
        ta, s = ad.FirstParameter(), -1.0
    pz = _pnt(v_ziel)
    if typ == LINE:
        lin = ad.Line()
        tz = param(lin, pz)
        if s * (tz - ta) <= 0:
            return None
        geom = cls("Geom", "Geom_Line")(lin)
    elif typ == CIRCLE:
        circ = ad.Circle()
        tz = param(circ, pz)
        zwei_pi = 2.0 * math.pi
        for _ in range(4):
            if s * (tz - ta) <= 0:
                tz += s * zwei_pi
        for _ in range(4):
            if s * (tz - ta) > zwei_pi:
                tz -= s * zwei_pi
        geom = cls("Geom", "Geom_Circle")(circ)
    else:
        return None
    if s > 0:
        return _kante(geom, v_anker, v_ziel, ta, tz)
    return _kante(geom, v_ziel, v_anker, tz, ta)


def _bruecke_uv(face, ea, eb, va, vb, gerade):
    """Bruecke als Kurve in der Parameterebene von `face` von va nach vb:
    gerade oder kubisch mit den Richtungen der Nahtkanten an va und vb
    (Hermite). Die Kanten ea (endet in va) und eb (beginnt in vb) sind
    orientiert wie im Umlauf von F1. Rueckgabe Kante va -> vb oder None."""
    C2 = cls("BRepAdaptor", "BRepAdaptor_Curve2d")
    S = cls("BRepAdaptor", "BRepAdaptor_Surface")
    gp_Pnt2d, gp_Vec2d = cls("gp", "gp_Pnt2d"), cls("gp", "gp_Vec2d")
    FORWARD = const("TopAbs", "TopAbs_FORWARD", "TopAbs_Orientation")
    try:
        ca, cb = C2(ea, face), C2(eb, face)
    except Exception:
        return None
    fa = ea.Orientation() == FORWARD
    fb = eb.Orientation() == FORWARD
    ta = ca.LastParameter() if fa else ca.FirstParameter()
    tb = cb.FirstParameter() if fb else cb.LastParameter()
    pa, va2, pb, vb2 = gp_Pnt2d(), gp_Vec2d(), gp_Pnt2d(), gp_Vec2d()
    ca.D1(ta, pa, va2)
    cb.D1(tb, pb, vb2)
    ua, wa = pa.X(), pa.Y()
    ub, wb = pb.X(), pb.Y()
    sf = S(face, False)
    # periodische Flaechen: vb in die Periode von va
    if sf.IsUPeriodic():
        per = sf.UPeriod()
        ub += per * round((ua - ub) / per)
    if sf.IsVPeriodic():
        per = sf.VPeriod()
        wb += per * round((wa - wb) / per)
    sehne = math.hypot(ub - ua, wb - wa)
    if sehne <= 1e-12:
        return None
    q = [(ua, wa), None, None, (ub, wb)]
    if gerade:
        q[1] = (ua + (ub - ua) / 3.0, wa + (wb - wa) / 3.0)
        q[2] = (ua + 2.0 * (ub - ua) / 3.0, wa + 2.0 * (wb - wa) / 3.0)
    else:
        da = (va2.X(), va2.Y()) if fa else (-va2.X(), -va2.Y())
        db = (vb2.X(), vb2.Y()) if fb else (-vb2.X(), -vb2.Y())
        la, lb = math.hypot(*da), math.hypot(*db)
        if la <= 1e-12 or lb <= 1e-12:
            return None
        k = sehne / 3.0
        q[1] = (ua + da[0] / la * k, wa + da[1] / la * k)
        q[2] = (ub - db[0] / lb * k, wb - db[1] / lb * k)
    n = NAHT_PUNKTE + 1
    feld = _feld_pnt(n)
    for i in range(n):
        t = i / float(n - 1)
        a, b, c, d = (1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t ** 3
        u = a * q[0][0] + b * q[1][0] + c * q[2][0] + d * q[3][0]
        w = a * q[0][1] + b * q[1][1] + c * q[2][1] + d * q[3][1]
        if i == 0:
            p = _pnt(va)
        elif i == n - 1:
            p = _pnt(vb)
        else:
            p = sf.Value(u, w)
        feld.SetValue(i + 1, p)
    try:
        Interp = cls("GeomAPI", "GeomAPI_Interpolate")
        it = Interp(feld, False, 1e-7)
        it.Perform()
        if not it.IsDone():
            return None
        return _kante(it.Curve(), va, vb)
    except Exception:
        return None


def _abweichung(kante, geoms):
    """(groesster Abstand der Kante von den Flaechen, Laenge)."""
    Adaptor = cls("BRepAdaptor", "BRepAdaptor_Curve")
    ad = Adaptor(kante)
    a, b = ad.FirstParameter(), ad.LastParameter()
    m = 0.0
    laenge = 0.0
    alt = None
    n = NAHT_PUNKTE
    for i in range(n + 1):
        p = ad.Value(a + (b - a) * i / float(n))
        if alt is not None:
            laenge += alt.Distance(p)
        alt = p
        for g in geoms:
            m = max(m, _flaechenabstand(g, p))
    return m, laenge


def _bruecke(f1, f2, ea, eb, va, vb):
    """Brueckenkante von va nach vb auf der Naht F1|F2 (siehe oben).
    Versuche: Gerade/Kreis der Nahtkante davor oder danach weiter, Kurve in
    der Parameterebene von F1 oder F2 (gerade, Hermite). Genommen wird die
    mit dem kleinsten Abstand von beiden Flaechen, wenn er hoechstens
    NAHT_TOL ist und die Kante hoechstens NAHT_LAENGE x so lang wie ihre
    Sehne. Rueckgabe (Kante, orientiert va -> vb; Abstand; Art) oder
    (None, Abstand, Grund)."""
    FORWARD = const("TopAbs", "TopAbs_FORWARD", "TopAbs_Orientation")
    surf = static("BRep", "BRep_Tool", "Surface")
    pa, pb = _pnt(va), _pnt(vb)
    sehne = pa.Distance(pb)
    if sehne <= 1e-6:
        return None, 0.0, "Luecke null"
    geoms = (surf(f1), surf(f2))
    versuche = []
    for art, mache in (
            ("davor", lambda: _bruecke_analytisch(
                ea, ea.Orientation() == FORWARD, True, va, vb)),
            ("danach", lambda: _bruecke_analytisch(
                eb, eb.Orientation() == FORWARD, False, vb, va)),
            ("uv1", lambda: _bruecke_uv(f1, ea, eb, va, vb, True)),
            ("uv2", lambda: _bruecke_uv(f2, ea, eb, va, vb, True)),
            ("uv1h", lambda: _bruecke_uv(f1, ea, eb, va, vb, False)),
            ("uv2h", lambda: _bruecke_uv(f2, ea, eb, va, vb, False))):
        try:
            k = mache()
        except Exception:
            k = None
        if k is None:
            continue
        try:
            dev, laenge = _abweichung(k, geoms)
        except Exception:
            continue
        if laenge > NAHT_LAENGE * sehne:
            continue
        versuche.append((dev, art, k))
        if dev <= 1e-6:
            break
    if not versuche:
        return None, float("inf"), "keine Kurve"
    versuche.sort(key=lambda t: t[0])
    dev, art, k = versuche[0]
    if dev > NAHT_TOL:
        return None, dev, "Abstand"
    # va -> vb orientieren
    if not _ecke(k, False).IsSame(va):
        k = static("TopoDS", "TopoDS", "Edge")(k.Reversed())
    # Parameterkurven auf beiden Flaechen, Toleranz
    Fix = cls("ShapeFix", "ShapeFix_Edge")
    tol_e = static("BRep", "BRep_Tool", "Tolerance")
    fx = Fix()
    for f in (f1, f2):
        fx.FixAddPCurve(k, f, False, max(dev, 1e-7))
    try:
        fx.FixSameParameter(k)
    except Exception:
        pass
    tol = max(1.5 * dev, tol_e(ea), tol_e(eb), 1e-7)
    if tol_e(k) < tol:
        cls("BRep", "BRep_Builder")().UpdateEdge(k, tol)
    # Periodische Flaechen: die Parameterkurve liegt nach der Projektion
    # oft eine Periode neben den Nachbarkanten. GEMESSEN (Kundenmodell
    # Teil, 12.10.2026): "1" und "5" auf Kugel 45 -- die Huelle
    # ergab 692 und 175 mm3 statt 0,1 bis 0,2.
    for f in (f1, f2):
        if not _pkurve_angleichen(k, f, ea, va, tol):
            return None, dev, "Periode"
    # Parameterkurven nachpruefen: an einem Pol der Flaeche (Kugel) gibt es
    # keine passende -- dann lieber kein Floater.
    try:
        pk = _pkurven_abweichung(k, (f1, f2))
    except Exception:
        pk = float("inf")
    if pk > max(NAHT_TOL, 2.0 * tol):
        return None, pk, "Parameterkurve"
    return k, dev, art


def _uv_ende(kante, face, ende):
    """(u, v) der Kante auf der Flaeche an ihrem Ende in Laufrichtung."""
    FORWARD = const("TopAbs", "TopAbs_FORWARD", "TopAbs_Orientation")
    c2 = cls("BRepAdaptor", "BRepAdaptor_Curve2d")(kante, face)
    vor = kante.Orientation() == FORWARD
    t = c2.LastParameter() if vor == ende else c2.FirstParameter()
    q = c2.Value(t)
    return q.X(), q.Y()


def _pkurve(kante, face):
    """Parameterkurve der Kante auf der Flaeche. Ab 1.54.1 fuer beide
    Bindungen: OCP nimmt (Kante, Flaeche, erster, letzter) und gibt die
    Kurve; pythonOCC 7.9 nimmt (Kante, Flaeche) und gibt (Kurve, erster,
    letzter). GEMESSEN (Kundenmodell, Testrechner mit pythonOCC
    7.9.0, 13.10.2026): mit dem Aufruf fuer OCP scheiterte hier jede
    Verschiebung um eine Periode -- die "70" der Skala auf Kugel 45 blieb
    ohne Brueckenkante (seam_no_bridge 2, in der VM mit OCP 0)."""
    f = static("BRep", "BRep_Tool", "CurveOnSurface")
    try:
        r = f(kante, face, 0.0, 0.0)
    except TypeError:
        r = f(kante, face)
    if isinstance(r, (tuple, list)):
        r = r[0]
    if r is None:
        raise ValueError("keine Parameterkurve")
    return r


def _pkurve_angleichen(kante, face, ea, va, tol) -> bool:
    """Parameterkurve der Brueckenkante (Laufrichtung va -> ...) auf einer
    periodischen Flaeche um ganze Perioden so verschieben, dass sie in va
    an die Kante ea anschliesst (wie im Rand der Flaeche). False, wenn das
    nicht geht."""
    S = cls("BRepAdaptor", "BRepAdaptor_Surface")(face, False)
    pu = S.UPeriod() if S.IsUPeriodic() else 0.0
    pv = S.VPeriod() if S.IsVPeriodic() else 0.0
    if not pu and not pv:
        return True
    ua, wa = _uv_ende(ea, face, True)
    un, wn = _uv_ende(kante, face, False)
    du = pu * round((ua - un) / pu) if pu else 0.0
    dv = pv * round((wa - wn) / pv) if pv else 0.0
    if du == 0.0 and dv == 0.0:
        return True
    try:
        c2d = _pkurve(kante, face)
        # an Ort und Stelle verschieben: `Translated` liefert unter
        # pythonOCC eine Geom2d_Geometry, die UpdateEdge nicht nimmt
        c2d.Translate(cls("gp", "gp_Vec2d")(du, dv))
        cls("BRep", "BRep_Builder")().UpdateEdge(kante, c2d, face, tol)
    except Exception:
        return False
    un, wn = _uv_ende(kante, face, False)
    return abs(un - ua) < 0.25 * (pu or 1e9) and abs(wn - wa) < 0.25 * (pv or 1e9)


def _pkurven_abweichung(kante, faces) -> float:
    """Groesster Abstand zwischen der 3D-Kurve der Kante und ihren
    Parameterkurven auf den Flaechen (gleiche Parameter)."""
    C3 = cls("BRepAdaptor", "BRepAdaptor_Curve")
    C2 = cls("BRepAdaptor", "BRepAdaptor_Curve2d")
    S = cls("BRepAdaptor", "BRepAdaptor_Surface")
    c3 = C3(kante)
    a, b = c3.FirstParameter(), c3.LastParameter()
    m = 0.0
    for f in faces:
        c2, sf = C2(kante, f), S(f, False)
        for i in range(NAHT_PUNKTE + 1):
            t = a + (b - a) * i / float(NAHT_PUNKTE)
            q = c2.Value(t)
            m = max(m, sf.Value(q.X(), q.Y()).Distance(c3.Value(t)))
    return m


def _deckel_naht(face, lauf, n_lauf):
    """Der Fuss des Details auf einer der beiden Flaechen: Brueckenkante
    (in Laufrichtung der Flaeche) und die Kerbe rueckwaerts, nach innen
    gerichtet (wie `_deckel`)."""
    as_face = static("TopoDS", "TopoDS", "Face")
    Wire = cls("TopoDS", "TopoDS_Wire")
    BB = cls("BRep", "BRep_Builder")
    b = BB()
    d = as_face(face.EmptyCopied())
    w = Wire()
    b.MakeWire(w)
    b.Add(w, n_lauf)
    for e in lauf:
        b.Add(w, e.Reversed())
    w.Closed(True)
    b.Add(d, w)
    d.Reverse()
    return d


def kandidaten_naht(solid, max_mm=None, stats=None, gravur_mm=None,
                    teil=None) -> List[Dict]:
    """Details ueber der Naht zweier Flaechen (siehe oben), mit fertiger
    Brueckenkante und Volumen. Eintrag wie bei `kandidaten`, dazu "naht":
    {Flaechennummer: (Flaeche, [Kerbe in Laufrichtung], Brueckenkante in
    Laufrichtung)} fuer beide Flaechen und "abstand" (mm, Brueckenkante)."""
    max_mm = MAX_MM if max_mm is None else max_mm
    gravur_mm = GRAVUR_MM if gravur_mm is None else gravur_mm
    stats = {} if stats is None else stats
    faces, kante_nr, kanten_von, flaechen_an = _topologie(solid)
    if teil is None:
        teil = _diag(_box([solid]))
    grenze = min(max_mm, MAX_ANTEIL * teil) if teil > 0 else max_mm
    grenze_g = min(gravur_mm, MAX_ANTEIL * teil) if teil > 0 else gravur_mm
    gmax = max(grenze, grenze_g)
    if gmax <= 0:
        return []
    umlauf_cache: Dict[int, list] = {}

    def umlaeufe(i):
        """[(Rand, [(Kante, Nummer)], [Nachbarflaeche oder None])]."""
        if i not in umlauf_cache:
            umlauf_cache[i] = [(w, lauf, [nachbar(i, nr) for _e, nr in lauf])
                               for w, lauf in _umlaeufe(faces[i], kante_nr)]
        return umlauf_cache[i]

    # Kaesten: unterwegs nur die Ecken (billig, untere Schranke der
    # Groesse), den engen Kasten (AddOptimal, teuer) nur fuer fertige
    # Kandidaten. GEMESSEN (Testmodell E, 10 665 Flaechen, 12.10.2026): mit
    # engen Kaesten unterwegs 211 536 AddOptimal-Aufrufe, 44 von 53 s.
    TopExp_Explorer = cls("TopExp", "TopExp_Explorer")
    VERTEX = const("TopAbs", "TopAbs_VERTEX", "TopAbs_ShapeEnum")
    as_vertex = static("TopoDS", "TopoDS", "Vertex")
    fbox: Dict[int, tuple] = {}

    def ecken_diag(shapes):
        xs = []
        for sh in shapes:
            ex = TopExp_Explorer(sh, VERTEX)
            while ex.More():
                p = _pnt(as_vertex(ex.Current()))
                ex.Next()
                xs.append((p.X(), p.Y(), p.Z()))
        if not xs:
            return 0.0
        return _diag(tuple(min(x[q] for x in xs) for q in range(3))
                     + tuple(max(x[q] for x in xs) for q in range(3)))

    def vereinigt(kaesten):
        ks = [k for k in kaesten if k is not None]
        if not ks:
            return None
        return tuple(min(k[q] for k in ks) for q in range(3)) + tuple(
            max(k[q] for k in ks) for q in range(3, 6))

    fecken: Dict[int, float] = {}

    def fklein(g):
        """Ecken der Flaeche passen in die Grenze (untere Schranke)."""
        if g not in fecken:
            fecken[g] = ecken_diag([faces[g]])
        return fecken[g] <= gmax

    def fkasten(g):
        if g not in fbox:
            fbox[g] = _box([faces[g]])
        return fbox[g]

    def nachbar(i, nr):
        fs = flaechen_an.get(nr, set()) - {i}
        return next(iter(fs)) if len(fs) == 1 and i in flaechen_an.get(nr, ()) else None

    def zaehle(key):
        stats[key] = stats.get(key, 0) + 1

    out: List[Dict] = []
    roh: List[Dict] = []
    gesehen = set()
    for i in range(len(faces)):
        for _w, lauf, nb in umlaeufe(i):
            n = len(lauf)
            if n < 3:
                continue
            for k in range(n):
                j = nb[k]
                if j is None or nb[(k + 1) % n] == j:
                    continue
                run, r, ok = [], (k + 1) % n, True
                while nb[r] != j:
                    if nb[r] is None or nb[r] == i or len(run) > n:
                        ok = False
                        break
                    run.append(r)
                    r = (r + 1) % n
                if not ok or not run:
                    continue
                L1 = [lauf[q][0] for q in run]
                if ecken_diag(L1) > gmax:
                    continue
                ea, eb = lauf[k][0], lauf[r][0]
                va, vb = _ecke(ea, True), _ecke(eb, False)
                if va.IsSame(vb):
                    continue
                # Gegenstueck auf F2: von eb (rueckwaerts) bis ea
                nr_a, nr_b = lauf[k][1], lauf[r][1]
                L2 = None
                for _w2, lauf2, nb2 in umlaeufe(j):
                    m = len(lauf2)
                    pos = [q for q in range(m) if lauf2[q][1] == nr_b]
                    if len(pos) != 1:
                        continue
                    q, run2, ok2 = (pos[0] + 1) % m, [], True
                    while lauf2[q][1] != nr_a:
                        g = nb2[q]
                        if g is None or g in (i, j) or len(run2) > m:
                            ok2 = False
                            break
                        run2.append(q)
                        q = (q + 1) % m
                    if not ok2 or not run2:
                        continue
                    L2 = [lauf2[x][0] for x in run2]
                    if not (_ecke(L2[0], False).IsSame(vb)
                            and _ecke(L2[-1], True).IsSame(va)):
                        L2 = None
                        continue
                    break
                if L2 is None:
                    continue
                fuss = {kante_nr(e) for e in L1 + L2}
                start = {g for nr in fuss for g in flaechen_an.get(nr, ())
                         if g not in (i, j)}
                komp, stapel, leck = set(), list(start), False
                while stapel and not leck:
                    g = stapel.pop()
                    if g in komp:
                        continue
                    if not fklein(g):
                        leck = True
                        break
                    komp.add(g)
                    if len(komp) > MAX_FLAECHEN:
                        leck = True
                        break
                    for e in kanten_von[g]:
                        for h in flaechen_an.get(e, ()):
                            if h in (i, j):
                                if e not in fuss:
                                    leck = True
                            elif h != g and h not in komp:
                                stapel.append(h)
                if leck or not komp:
                    continue
                schluessel = frozenset(komp)
                if schluessel in gesehen:
                    continue
                gesehen.add(schluessel)
                # nur ueber tangentialen Naehten (NAHT_WINKEL) -- hier erst,
                # die Projektionen sind teuer
                if _nahtwinkel(faces[i], faces[j], (_pnt(va), _pnt(vb))) \
                        > NAHT_WINKEL:
                    continue
                zaehle("seam_candidates")
                ff = [faces[g] for g in sorted(komp)]
                d = _diag(vereinigt([fkasten(g) for g in komp]))
                if d > gmax:
                    zaehle("seam_rejected_size")
                    continue
                f1, f2 = faces[i], faces[j]
                N, dev, art = _bruecke(f1, f2, ea, eb, va, vb)
                if N is None:
                    zaehle("seam_no_bridge")
                    if dev < float("inf"):           # kleinster Abstand
                        stats["seam_no_bridge_mm"] = round(min(
                            stats.get("seam_no_bridge_mm", dev), dev), 4)
                    continue
                N2 = static("TopoDS", "TopoDS", "Edge")(N.Reversed())
                try:
                    huelle = ff + [_deckel_naht(f1, L1, N), _deckel_naht(f2, L2, N2)]
                    GProp = cls("GProp", "GProp_GProps")
                    vol = static("BRepGProp", "BRepGProp", "VolumeProperties")
                    g = GProp()
                    vol(_verbund(huelle), g, False)
                    vd = g.Mass()
                except Exception:
                    vd = 0.0
                gravur = vd < 0
                if gravur and grenze_g <= 0:
                    zaehle("seam_rejected_inside")       # Gravuren aus
                    continue
                if (d > grenze_g) if gravur else (d > grenze):
                    zaehle("seam_rejected_size")
                    continue
                k_ = {"basis": i, "basis2": j, "flaeche": f1, "flaeche2": f2,
                      "faces": ff, "nummern": sorted(komp), "diag": d,
                      "gravur": gravur, "volumen": vd, "abstand": dev,
                      "art": art,
                      "naht": {i: (f1, L1, N), j: (f2, L2, N2)},
                      "fuss": fuss, "fusskanten": L1 + L2}
                wert = -vd if gravur else vd
                if not (0 < wert <= 1.01 * _kastenvolumen(k_)):
                    zaehle("seam_rejected_volume")
                    continue
                roh.append(k_)
    # Rand: der Fuss bleibt vom Aussenrand von F1 und F2 weg (wie bei den
    # Details hinter einem Innenrand). Die Naht F1|F2 und die Fuesse der
    # anderen Naht-Details zaehlen nicht -- die fallen ja auch weg.
    # GEMESSEN (Kundenmodell, 12.10.2026): "1" und "5" stehen 0,30 mm
    # auseinander (Fuss 2,4 mm) -- gegeneinander gemessen fielen beide durch.
    outer_wire = static("BRepTools", "BRepTools", "OuterWire")
    Dist = cls("BRepExtrema", "BRepExtrema_DistShapeShape")
    alle_fuss = set()
    for k_ in roh:
        alle_fuss |= k_["fuss"]
    for k_ in roh:
        i, j = k_["basis"], k_["basis2"]
        try:
            naht = kanten_von[i] & kanten_von[j]
            rest = []
            for g in (i, j):
                aw = outer_wire(faces[g])
                for w, lauf, _nb in umlaeufe(g):
                    if not w.IsSame(aw):
                        continue
                    for e, nr in lauf:
                        if nr not in alle_fuss and nr not in naht:
                            rest.append(e)
            if rest:
                fk = k_["fusskanten"]
                rand = Dist(_verbund(fk), _verbund(rest)).Value()
                if rand < RAND_ANTEIL * _diag(_box(fk)):
                    zaehle("seam_rejected_edge")
                    continue
        except Exception:
            zaehle("seam_rejected_edge")
            continue
        out.append(k_)
    # Ueberlappende (gemeinsame Flaechen): nur das groessere
    out.sort(key=lambda k: -len(k["nummern"]))
    belegt, rein = set(), []
    for k in out:
        if belegt & set(k["nummern"]) or {k["basis"], k["basis2"]} & belegt:
            continue
        belegt |= set(k["nummern"])
        rein.append(k)
    return rein


def _neue_flaeche(face, ersatz):
    """Die Flaeche mit Brueckenkanten statt Kerben: ersatz = [(Kerbe in
    Laufrichtung, Brueckenkante in Laufrichtung), ...]. Raender ohne Kerbe
    bleiben, wie sie sind."""
    TopExp_Explorer = cls("TopExp", "TopExp_Explorer")
    WireExplorer = cls("BRepTools", "BRepTools_WireExplorer")
    as_face = static("TopoDS", "TopoDS", "Face")
    as_wire = static("TopoDS", "TopoDS", "Wire")
    Wire = cls("TopoDS", "TopoDS_Wire")
    WIRE = const("TopAbs", "TopAbs_WIRE", "TopAbs_ShapeEnum")
    BB = cls("BRep", "BRep_Builder")
    b = BB()
    nf = as_face(face.EmptyCopied())
    weg = [e for L, _n in ersatz for e in L]
    wx = TopExp_Explorer(face, WIRE)
    while wx.More():
        w = as_wire(wx.Current())
        wx.Next()
        lauf = []
        we = WireExplorer(w, face)
        while we.More():
            lauf.append(we.Current())
            we.Next()
        if not any(e.IsSame(x) for e in lauf for x in weg):
            b.Add(nf, w)
            continue
        nw = Wire()
        b.MakeWire(nw)
        for e in lauf:
            if not any(e.IsSame(x) for x in weg):
                b.Add(nw, e)
        for L, n_ in ersatz:
            if any(L[0].IsSame(e) for e in lauf):
                b.Add(nw, n_)
        nw.Closed(True)
        b.Add(nf, nw)
    return nf


def _ohne_naht(solid, ks):
    """Der Koerper ohne diese Naht-Details: beide Flaechen mit Brueckenkante
    statt Kerbe, Detailflaechen raus (BRepTools_ReShape)."""
    RS = cls("BRepTools", "BRepTools_ReShape")
    SHAPE = const("TopAbs", "TopAbs_SHAPE", "TopAbs_ShapeEnum")
    rs = RS()
    je: Dict[int, list] = {}
    for k in ks:
        for nr, (f, L, n_) in k["naht"].items():
            je.setdefault(nr, [f, []])[1].append((L, n_))
        for f in k["faces"]:
            rs.Remove(f)
    for nr, (f, ersatz) in je.items():
        rs.Replace(f, _neue_flaeche(f, ersatz))
    neu = rs.Apply(solid, SHAPE)
    if neu is None or neu.IsNull():
        return None
    return neu


def _trenne_naht(solid, max_mm, stats, gravur_mm, teil=None):
    """Zweiter Durchgang (ab 1.52.1): Details ueber einer Naht. Rueckgabe
    (Koerper, [Detail-Verbund]); bei Fehlern der Koerper unveraendert."""
    ks = kandidaten_naht(solid, max_mm, stats, gravur_mm, teil)
    if not ks:
        return solid, []
    offen0 = _offene_kanten(solid)
    neu, grund = _pruefe(solid, ks, offen0, _ohne_naht)
    gut = ks
    if neu is None:
        behalten = []
        for k in ks:
            n1, _g1 = _pruefe(solid, [k], offen0, _ohne_naht)
            if n1 is not None:
                behalten.append(k)
            else:
                stats["seam_rejected_check"] = stats.get("seam_rejected_check", 0) + 1
        if behalten:
            neu, grund = _pruefe(solid, behalten, offen0, _ohne_naht)
        if neu is None:
            stats["seam_error"] = str(grund)
            return solid, []
        gut = behalten
    auf = [k for k in gut if not k.get("gravur")]
    grav = [k for k in gut if k.get("gravur")]
    stats["seam_bridge_mm"] = round(max(k["abstand"] for k in gut), 5)
    if auf:
        stats["seam_details"] = stats.get("seam_details", 0) + len(auf)
        stats["details"] = stats.get("details", 0) + len(auf)
        stats["detail_faces"] = stats.get("detail_faces", 0) + sum(
            len(k["faces"]) for k in auf)
        stats["volume_removed"] = stats.get("volume_removed", 0.0) + sum(
            k["volumen"] for k in auf)
    if grav:
        stats["seam_engravings"] = stats.get("seam_engravings", 0) + len(grav)
        stats["engravings_closed"] = stats.get("engravings_closed", 0) + len(grav)
        stats["volume_filled"] = stats.get("volume_filled", 0.0) - sum(
            k["volumen"] for k in grav)
    return neu, [_verbund(_floater_flaechen(k, stats)) for k in auf]


def _teil_diag(solid, grenze) -> float:
    """Kastendiagonale des Teils fuer die Grenze MAX_ANTEIL x Teil. Der
    enge Kasten (AddOptimal) ist bei grossen Teilen teuer -- GEMESSEN
    (Testmodell E, 211 Solids, 12.10.2026): 33 s. Gebraucht wird er nur, wenn
    das Teil so klein ist, dass MAX_ANTEIL x Teil unter der Grenze liegt;
    sonst reicht der Kasten der Ecken (untere Schranke, gleiches Ergebnis)."""
    TopExp_Explorer = cls("TopExp", "TopExp_Explorer")
    VERTEX = const("TopAbs", "TopAbs_VERTEX", "TopAbs_ShapeEnum")
    as_vertex = static("TopoDS", "TopoDS", "Vertex")
    lo, hi = [float("inf")] * 3, [float("-inf")] * 3
    ex = TopExp_Explorer(solid, VERTEX)
    while ex.More():
        p = _pnt(as_vertex(ex.Current()))
        ex.Next()
        for q, x in enumerate((p.X(), p.Y(), p.Z())):
            lo[q] = min(lo[q], x)
            hi[q] = max(hi[q], x)
    if lo[0] <= hi[0]:
        unten = _diag(tuple(lo) + tuple(hi))
        if MAX_ANTEIL * unten >= grenze:
            return unten
    return _diag(_box([solid]))


def trenne_koerper(solid, max_mm=None, stats=None, gravur_mm=None):
    """(Grundkoerper, [Detail-Verbund], Kennzahlen) fuer einen Koerper.
    Ohne Details oder bei einem Fehler: (solid, [], ...).

    Erst die Details hinter einem Innenrand (`_trenne_innen`), ab 1.52.1
    danach am Ergebnis die Details ueber einer Naht (`_trenne_naht`). Geht
    der zweite Durchgang schief, bleibt das Ergebnis des ersten."""
    stats = {} if stats is None else stats
    mm = MAX_MM if max_mm is None else max_mm
    gmm = GRAVUR_MM if gravur_mm is None else gravur_mm
    teil = _teil_diag(solid, max(mm, gmm))
    basis, details, stats = _trenne_innen(solid, max_mm, stats, gravur_mm,
                                          teil)
    if not NAHT:
        return basis, details, stats
    try:
        b2, d2 = _trenne_naht(basis, max_mm, stats, gravur_mm, teil)
    except Exception as exc:
        stats["seam_error"] = ("%s: %s" % (type(exc).__name__, exc))[:200]
        b2, d2 = basis, []
    return b2, details + d2, stats


def _trenne_innen(solid, max_mm=None, stats=None, gravur_mm=None,
                  teil=None):
    """Details hinter einem Innenrand (bis 1.52.0 `trenne_koerper`).

    Jedes Merkmal gilt nur, wenn sein Volumen (geschlossene Huelle aus
    Detailflaechen und Deckel, `_detailvolumen`) positiv ist und hoechstens
    das seines Kastens. GEMESSEN (Lochscheibe, 11.10.2026): 12 Senkungen lagen
    nach dem Schwerpunkt auf der Aussenseite ihrer Grundflaeche, sind aber
    Vertiefungen -- ihr Volumen ist negativ. Danach alle zusammen in einem
    Umbau (`_pruefe`); besteht der nicht, wird je Grundflaeche einzeln
    geprueft und nur behalten, was fuer sich besteht."""
    stats = {} if stats is None else stats
    ks = kandidaten(solid, max_mm, stats, gravur_mm, teil)
    stats["candidates"] = stats.get("candidates", 0) + len(ks)
    if not ks:
        return solid, [], stats
    if len(ks) > MAX_DETAILS:
        stats["skipped_too_many"] = len(ks)
        return solid, [], stats
    gut = []
    for k in ks:
        try:
            vd = _detailvolumen(k["flaeche"], k["wire"], k["faces"])
        except Exception:
            vd = 0.0
        # aufgesetzt: Volumen positiv; Gravur: negativ (die Huelle umschliesst
        # Luft), beide hoechstens so gross wie ihr Kasten
        wert = -vd if k.get("gravur") else vd
        if not (0 < wert <= 1.01 * _kastenvolumen(k)):
            stats["rejected_volume"] = stats.get("rejected_volume", 0) + 1
            continue
        k["volumen"] = vd
        gut.append(k)
    if not gut:
        return solid, [], stats
    offen0 = _offene_kanten(solid)
    neu, grund = _pruefe(solid, gut, offen0)
    if neu is None:
        # Je Grundflaeche einzeln: was fuer sich besteht, bleibt
        gruppen: Dict[int, list] = {}
        for k in gut:
            gruppen.setdefault(k["basis"], []).append(k)
        behalten = []
        for b in sorted(gruppen):
            n1, _g1 = _pruefe(solid, gruppen[b], offen0)
            if n1 is not None:
                behalten.extend(gruppen[b])
            else:
                stats["rejected_group"] = stats.get("rejected_group", 0) + len(gruppen[b])
        if behalten:
            neu, grund = _pruefe(solid, behalten, offen0)
        if neu is None:
            stats["error"] = str(grund)
            return solid, [], stats
        gut = behalten
    auf = [k for k in gut if not k.get("gravur")]
    grav = [k for k in gut if k.get("gravur")]
    if auf:
        stats["details"] = stats.get("details", 0) + len(auf)
        stats["detail_faces"] = stats.get("detail_faces", 0) + sum(
            len(k["faces"]) for k in auf)
        stats["volume_removed"] = stats.get("volume_removed", 0.0) + sum(
            k["volumen"] for k in auf)
    if grav:
        stats["engravings_closed"] = stats.get("engravings_closed", 0) + len(grav)
        stats["volume_filled"] = stats.get("volume_filled", 0.0) - sum(
            k["volumen"] for k in grav)
    return neu, [_verbund(_floater_flaechen(k, stats)) for k in auf], stats


def trenne(shape, max_mm=None, gravur_mm=None):
    """Wie `trenne_koerper` fuer jede Solid einer Form; der Rest (Schalen,
    lose Flaechen) bleibt. Rueckgabe (Form, [Detail-Verbund], Kennzahlen).
    Ohne Aenderung kommt die Form selbst zurueck."""
    stats: Dict = {"solids": 0}
    max_mm = MAX_MM if max_mm is None else max_mm
    gravur_mm = GRAVUR_MM if gravur_mm is None else gravur_mm
    if max_mm <= 0 and gravur_mm <= 0:
        return shape, [], stats
    TopExp_Explorer = cls("TopExp", "TopExp_Explorer")
    SOLID = const("TopAbs", "TopAbs_SOLID", "TopAbs_ShapeEnum")
    as_solid = static("TopoDS", "TopoDS", "Solid")
    solids = []
    ex = TopExp_Explorer(shape, SOLID)
    while ex.More():
        solids.append(as_solid(ex.Current()))
        ex.Next()
    if not solids:
        return shape, [], stats
    details, basen, geaendert = [], [], False
    for s in solids:
        stats["solids"] += 1
        try:
            b, ds, _st = trenne_koerper(s, max_mm, stats, gravur_mm)
        except Exception as exc:
            stats["error"] = ("%s: %s" % (type(exc).__name__, exc))[:200]
            b, ds = s, []
        basen.append(b)
        details.extend(ds)
        geaendert = geaendert or bool(ds) or (b is not s)
    if not geaendert:
        return shape, [], stats
    # Alles, was keine Solid ist (Schalen, lose Flaechen), bleibt dabei
    BB = cls("BRep", "BRep_Builder")
    Comp = cls("TopoDS", "TopoDS_Compound")
    c = Comp()
    b_ = BB()
    b_.MakeCompound(c)
    for b in basen:
        b_.Add(c, b)
    FACE = const("TopAbs", "TopAbs_FACE", "TopAbs_ShapeEnum")
    SHELL = const("TopAbs", "TopAbs_SHELL", "TopAbs_ShapeEnum")
    ex = TopExp_Explorer(shape, SHELL, SOLID)
    while ex.More():
        b_.Add(c, ex.Current())
        ex.Next()
    ex = TopExp_Explorer(shape, FACE, SHELL)
    while ex.More():
        b_.Add(c, ex.Current())
        ex.Next()
    return c, details, stats
