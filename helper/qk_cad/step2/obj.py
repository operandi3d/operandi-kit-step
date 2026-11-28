"""step2.obj -- OBJ schreiben aus einer OCCT-Vernetzung.

Dient als Rueckfallebene, wenn MoI nicht erreichbar ist, und als
pruefbarer Bezug: Die MoI-Seite laesst sich hier nicht ausfuehren (macOS-
Anwendung, eigene Lizenz), dieser Weg schon. Damit steht die Kette
auch ohne MoI, und die Meshing-Einstellungen von MoI koennen
spaeter dagegen verglichen werden.

Zwei Dinge, an denen so ein Schreiber ueblicherweise scheitert:

* **Flaechenorientierung.** Eine mit TopAbs_REVERSED gefuehrte Flaeche
  liefert ihre Dreiecke in umgekehrter Reihenfolge. Wer das ignoriert,
  bekommt ein Mesh mit teilweise nach innen zeigenden Normalen -- im
  Viewport oft unauffaellig, im Renderer schwarz.
* **Knoten je Flaeche.** Die Vernetzung liegt PRO FLAECHE vor, mit
  eigener Nummerierung. Die Indizes muessen beim Zusammenfuegen versetzt
  werden, sonst zeigt jedes Dreieck der zweiten Flaeche auf die Punkte
  der ersten.
"""

from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

from .occ import cls, const, static
from .polys import triangle_count
from . import uv as _uv


def tessellate(shape, deflection: float = 0.1, angle: float = 0.35,
               parallel: bool = True, structured: bool = False, mode=None):
    """Legt eine Dreiecksvernetzung auf die Form.

    `deflection` ist der groesste Abstand zwischen Sehne und Flaeche in
    Modelleinheiten (hier Millimeter) -- der eigentliche Qualitaetsregler.
    `angle` begrenzt zusaetzlich den Winkel zwischen benachbarten
    Normalen, was bei kleinen Rundungen den Ausschlag gibt.
    """
    clean = static("BRepTools", "BRepTools", "Clean")
    fein: list = []
    for _runde in range(3):
        plan = _tessellate(shape, deflection, angle, parallel, structured,
                           mode, fein)
        # Ab 1.48.2 (SubD): grob geteilte Kanten an BRepMesh-Flaechen fein
        # und noch einmal (step2.grid.GROB_NUR_RASTER)
        try:
            from . import grid as _gr
            neu = (_gr.grob_an_brepmesh(shape, plan)
                   if plan is not None and _gr.SUBD_DEFL
                   and _gr.GROB_NUR_RASTER else [])
        except Exception:
            neu = []
        if not neu or _runde == 2:
            break
        fein = fein + list(neu)
        plan.stats["grob_fein"] = len(fein)
        clean(shape)
    if plan is not None and fein:
        plan.stats["grob_fein"] = len(fein)
    if structured and plan is not None:
        # Ab 1.51: symmetrische Teile symmetrisch (step2.symmetrie)
        try:
            from . import symmetrie as _sym
            if _sym.aktiv(mode):
                plan = _symmetrisch(shape, plan, deflection, angle, parallel,
                                    mode, fein)
        except Exception as exc:
            clean(shape)
            plan = _tessellate(shape, deflection, angle, parallel, structured,
                               mode, fein)
            if plan is not None:
                plan.stats["sym"] = {"fehler": ("%s: %s" % (
                    type(exc).__name__, exc))[:160]}
    return plan


def _symmetrisch(shape, plan, deflection, angle, parallel, mode, fein):
    """Ab 1.51: Spiegelebene und Flaechenpaare suchen; je Paar das Netz der
    besseren Seite gespiegelt vorgeben und noch einmal vernetzen (alle
    anderen Flaechen richten sich nach den vorgegebenen Kanten). Passt etwas
    nicht, gilt der erste Lauf. Rueckgabe: der Plan, dessen Netz auf der
    Form liegt."""
    from . import symmetrie as _sym, grid as _gr
    clean = static("BRepTools", "BRepTools", "Clean")
    sym = _sym.finde(shape, deflection)
    if sym is None:
        plan.stats["sym"] = {"ebene": None}
        return plan
    vg = _sym.vorgaben(shape, plan, sym)
    if vg is None:
        plan.stats["sym"] = dict(sym.stats)
        return plan
    vorher = _sym.guete_je_flaeche(plan)
    try:
        rueck = _sym.wiederholung(shape, plan)
    except Exception:
        rueck = None
    grund = None
    schlechter = 0
    letzter = max(1, int(_sym.VERSUCHE)) - 1
    for _versuch in range(letzter + 1):
        clean(shape)
        plan2 = _tessellate(shape, deflection, angle, parallel, True, mode,
                            fein, vorgabe=vg)
        if plan2 is None:
            grund = "zweiter Lauf ohne Raster"
            break
        weg = [f for f, _n, _j in vg.flaechen if plan2.finde(f) is None]
        if weg:
            grund = "%d vorgegebene Flaechen abgenommen" % len(weg)
        if not weg and _gr.SUBD_DEFL and _gr.GROB_NUR_RASTER:
            weg = _sym.an_kanten(vg, _gr.grob_an_brepmesh(shape, plan2))
            if weg:
                grund = "grobe Kante an BRepMesh"
        if not weg:
            k1, k2 = _sym.kosten(vorher, plan2)
            schlecht = _sym.schlechter(vg, vorher, plan2)
            billig = k2 <= k1 * (1.0 + _sym.KOSTEN_MEHR)
            if billig and (not schlecht or _versuch == letzter):
                st = dict(sym.stats)
                st["vorgegeben"] = len(vg.flaechen)
                st["gespiegelt"] = len(vg.paare)
                st["kosten"] = [round(k1), round(k2)]
                if _versuch:
                    st["versuche"] = _versuch + 1
                if schlechter:
                    st["nachbarn_schlechter"] = schlechter
                if schlecht:
                    st["schlechter_geblieben"] = len(schlecht)
                plan2.stats["sym"] = st
                return plan2
            # Flaechen, die durch die Vorgaben schlechter wurden, behalten ihr
            # Netz aus dem ersten Lauf; die Paare, die dort nicht passen,
            # fallen weg (SCHLECHTER_*). Noch einmal.
            schlechter += len(schlecht)
            grund = ("zu teuer (%d statt %d)" % (k2, k1)) if not billig \
                else "Nachbarn schlechter"
            if not schlecht or _versuch == letzter:
                break
            vg = _sym.festhalten(vg, schlecht, rueck)
            if vg is None:
                break
            continue
        vg = vg.ohne(weg)
        if vg is None:
            break
    # Rueckfall: der erste Lauf -- wiederholt aus seinen Netzen (schnell);
    # passt das nicht genau, noch einmal geplant
    plan1 = None
    if rueck is not None:
        clean(shape)
        plan1 = _tessellate(shape, deflection, angle, parallel, True, mode,
                            fein, vorgabe=rueck)
        if plan1 is not None and (len(plan1.entries) != len(plan.entries) or any(
                plan1.finde(e_[0]) is None for e_ in plan.entries)):
            plan1 = None
        if plan1 is not None:
            # Kennzahlen des ersten Laufs (sonst stuenden dort die Vorgaben)
            plan1.stats = dict(plan.stats)
    wiederholt = plan1 is not None
    if plan1 is None:
        clean(shape)
        plan1 = _tessellate(shape, deflection, angle, parallel, True, mode, fein)
    st = dict(sym.stats)
    st["rueckfall"] = grund or "keine Vorgabe uebrig"
    st["rueckfall_wiederholt"] = wiederholt
    if plan1 is not None:
        plan1.stats["sym"] = st
    return plan1


def _tessellate(shape, deflection, angle, parallel, structured, mode, fein,
                vorgabe=None):
    BRepMesh_IncrementalMesh = cls("BRepMesh", "BRepMesh_IncrementalMesh")
    clean = static("BRepTools", "BRepTools", "Clean")
    clean(shape)
    plan = None
    if structured:
        # Ab 1.44: Zylinder, Kegel, Kugel, Torus vorab als Raster ablegen
        # (step2.grid). BRepMesh laesst sie stehen und passt die
        # Nachbarflaechen an ihre Kantenpunkte an.
        try:
            from .grid import premesh
            plan = premesh(shape, deflection, angle, mode, fein=fein,
                           vorgabe=vorgabe)
        except Exception:
            clean(shape)
            plan = None
    BRepMesh_IncrementalMesh(shape, deflection, False, angle, parallel)
    if plan is not None:
        # Rasterflaechen, die nicht zu ihren Nachbarn passen (BRepMesh hat
        # dort eine Kante neu unterteilt), wieder abnehmen und von BRepMesh
        # nachvernetzen lassen. Bleibt etwas uebrig: ganz ohne Raster.
        try:
            from .grid import verify, drop
            for _runde in range(3):
                schlecht = verify(shape, plan)
                if not schlecht:
                    break
                drop(plan, schlecht)
                BRepMesh_IncrementalMesh(shape, deflection, False, angle,
                                         parallel)
            else:
                if verify(shape, plan):
                    raise RuntimeError("Raster passt nicht")
        except Exception:
            clean(shape)
            plan = None
            BRepMesh_IncrementalMesh(shape, deflection, False, angle,
                                     parallel)
    return plan


#: Z-up (CAD) -> Y-up (DCC): x->x, y->z, z->-y. Dieselbe Matrix wie
#: step0.particles.ZUP_TO_YUP; Determinante +1, die Wicklung der
#: Dreiecke bleibt also unberuehrt.
def to_yup(vector):
    x, y, z = vector
    return (x, z, -y)


def triangles(shape, scale: float = 1.0,
              up: str = "Z") -> Tuple[list, list, list]:
    """Wie polygons(..., mode="triangles") -- nur Dreiecke."""
    return polygons(shape, scale, up, "triangles")


def _is_plane(face) -> bool:
    try:
        BRepAdaptor_Surface = cls("BRepAdaptor", "BRepAdaptor_Surface")
        plane = const("GeomAbs", "GeomAbs_Plane", "GeomAbs_SurfaceType")
        return BRepAdaptor_Surface(face, True).GetType() == plane
    except Exception:
        return False


def polygons(shape, scale: float = 1.0, up: str = "Z",
             mode: str = "triangles") -> Tuple[list, list, list]:
    """Liest die Vernetzung aus und gibt (Punkte, Normalen, Dreiecke).

    `scale` skaliert die Punkte -- 0.001 wandelt Millimeter in Meter, die
    Szeneneinheit. Die Partikelpositionen werden im Kit mit
    demselben Faktor skaliert; laufen beide auseinander, stehen die Teile
    tausendfach zu gross an der richtigen Stelle.

    `up` dreht die Hochachse. Das ist kein Schoenheitsfehler, sondern
    Pflicht, wenn step0 mit `up="Y"` laeuft: Dort werden die
    INSTANZMATRIZEN umgerechnet (R = C*R*C^T, t = C*t). Bleibt die
    Geometrie in CAD-Lage, steht jedes Teil am richtigen Platz und um
    genau 90 Grad verkehrt -- ein Fehler, der lange nach einem Problem
    der Transform-Map aussieht.

    Beide Seiten muessen dieselbe Hochachse haben. Welche, steht in
    `manifest_step2.json` unter "up"; das Kit liest es dort und laesst
    seinen eigenen Ausgleich dann weg.
    """
    from .polys import regroup
    mode = str(mode or "triangles").lower()
    convert = str(up).upper() == "Y"
    TopExp_Explorer = cls("TopExp", "TopExp_Explorer")
    as_face = static("TopoDS", "TopoDS", "Face")
    triangulation_of = static("BRep", "BRep_Tool", "Triangulation")
    TopLoc_Location = cls("TopLoc", "TopLoc_Location")
    FACE = const("TopAbs", "TopAbs_FACE", "TopAbs_ShapeEnum")
    REVERSED = const("TopAbs", "TopAbs_REVERSED", "TopAbs_Orientation")

    points: list = []
    normals: list = []
    faces: list = []

    exp = TopExp_Explorer(shape, FACE)
    while exp.More():
        face = as_face(exp.Current())
        loc = TopLoc_Location()
        tri = triangulation_of(face, loc)
        if tri is None:
            exp.Next()
            continue

        trsf = loc.Transformation()
        offset = len(points)
        reversed_face = face.Orientation() == REVERSED

        n_nodes = tri.NbNodes()
        for i in range(1, n_nodes + 1):
            p = tri.Node(i).Transformed(trsf)
            point = (p.X() * scale, p.Y() * scale, p.Z() * scale)
            points.append(to_yup(point) if convert else point)

        has_normals = False
        try:
            has_normals = tri.HasNormals()
        except Exception:
            has_normals = False
        if has_normals:
            for i in range(1, n_nodes + 1):
                d = tri.Normal(i).Transformed(trsf)
                sign = -1.0 if reversed_face else 1.0
                normal = (d.X() * sign, d.Y() * sign, d.Z() * sign)
                normals.append(to_yup(normal) if convert else normal)
        else:
            normals.extend([None] * n_nodes)

        dreiecke = []
        for i in range(1, tri.NbTriangles() + 1):
            a, b, c = tri.Triangle(i).Get()
            if reversed_face:
                a, c = c, a                 # Wicklung drehen
            dreiecke.append((a + offset, b + offset, c + offset))
        if mode == "triangles":
            faces.extend(dreiecke)
        else:
            # Nur Dreiecke DIESER Flaeche zusammenlegen -- keine Punkte
            # verschieben (siehe step2.polys).
            # OBJ zaehlt ab 1, die Punktliste ab 0.
            null = [(a - 1, b - 1, c - 1) for a, b, c in dreiecke]
            faces.extend(tuple(i + 1 for i in p) for p in regroup(
                points, null, _is_plane(face), mode))
        exp.Next()

    return points, normals, faces


def safe_object_name(index: int, name: str) -> str:
    """Objektname mit vorangestelltem Prototyp-Index.

    Der Index steckt IM NAMEN, damit die Zuordnung nach dem Import nicht von der
    Reihenfolge abhaengt, in der die Meshes nach dem Import auftauchen.
    Alles ausser Buchstaben, Ziffern und Unterstrich faellt weg --
    Klammern und Leerzeichen ueberleben den Weg durch OBJ nicht
    unveraendert.
    """
    clean = []
    for ch in (name or ""):
        clean.append(ch if (ch.isalnum() and ord(ch) < 128) else "_")
    stem = "".join(clean).strip("_")[:48]
    return "p%04d_%s" % (index, stem) if stem else "p%04d" % index


#: Materialname fuer Teile ohne Farbe in der Datei. EIN Name fuer alle,
#: damit der Shader-Tree nicht mit 44 leeren Materialien vollsteht.
UNCOLOURED = "qk_no_colour"


def material_name(colour) -> str:
    """Materialname aus der Farbe: gleiche Farbe -> gleiches Material.

    Die Farbe steckt im Namen (Hex), damit zwei Prototypen mit derselben
    Farbe unter EINEM Material landen und der Name nach dem Import
    noch sagt, welche Farbe gemeint war.
    """
    if not colour:
        return UNCOLOURED
    r, g, b = (max(0.0, min(1.0, float(v))) for v in colour)
    return "qk_col_%02X%02X%02X" % (round(r * 255), round(g * 255), round(b * 255))


def write_mtl(path: str, materials: Dict[str, object]) -> str:
    """Schreibt eine .mtl neben die OBJ. `materials`: name -> rgb|None."""
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# step2 -- Materialien aus STYLED_ITEM/COLOUR_RGB\n")
        for name in sorted(materials):
            rgb = materials[name]
            fh.write("newmtl %s\n" % name)
            if rgb:
                fh.write("Kd %.4f %.4f %.4f\n" % tuple(rgb))
            else:
                fh.write("Kd 0.6000 0.6000 0.6000\n")
            fh.write("Ka 0 0 0\nKs 0 0 0\n")
    return path


def use_grid(polys, grid=True) -> bool:
    """Raster nur zusammen mit Quads oder N-Gons. Im Dreiecksmodus bleibt
    das Netz wie bisher -- laufende Projekte aendern sich nicht ungefragt."""
    return bool(grid) and str(polys or "triangles").lower() != "triangles"


def _problems(stats) -> int:
    return sum(int(stats.get(k) or 0) for k in
               ("edge_mismatch", "faces_incomplete", "faces_without_mesh"))


def is_subd(polys) -> bool:
    """SubD-Modus (ab 1.48): Netz wie Quads, dann Kontrollnetz fuer
    Catmull-Clark (step2.subd)."""
    return str(polys or "").lower() == "subd"


#: Ab 1.66.3: Punkte der Stuetzreihen an harten Kanten (subd.hart_stuetz)
#: auf die CAD-Flaeche legen statt auf die Sehne. GEMESSEN (Kundenmodell,
#: 24.10.2026): kleine Kegel R 1,9 mm mit 45-Grad-Spalten (f0161 usw.) --
#: die 0,5 mm breite Stuetzspalte lag flach (0,2 Grad Knick zur Nachbar-
#: spalte, dann 36 Grad), an ihr 21 Grad daneben, je Kegel 24 mm2 > 3 Grad.
STUETZ_AUF_FLAECHE = True
#: ... hoechstens so weit verschieben (x subd.HART_STUETZ_MM).
STUETZ_AUF_FLAECHE_MAX = 0.6


def _stuetz_auf_flaeche(shape, up, scale, points, polys, poly_face, face_types,
                        neu) -> int:
    """Neue Punkte (Indizes `neu`) auf ihre gewoelbte CAD-Flaeche legen.
    `points` Liste (wird geaendert), `polys` Listen ab 0, `poly_face` je
    Polygon die Flaeche (Reihenfolge des TopExp_Explorer). Rueckgabe: Zahl
    der verschobenen Punkte."""
    from . import subd as _sd
    Ex = cls("TopExp", "TopExp_Explorer")
    FACE = const("TopAbs", "TopAbs_FACE", "TopAbs_ShapeEnum")
    as_face = static("TopoDS", "TopoDS", "Face")
    surface_of = static("BRep", "BRep_Tool", "Surface")
    Proj = cls("GeomAPI", "GeomAPI_ProjectPointOnSurf")
    gp_Pnt = cls("gp", "gp_Pnt")
    flaechen = []
    ex = Ex(shape, FACE)
    while ex.More():
        flaechen.append(as_face(ex.Current()))
        ex.Next()
    an: Dict[int, set] = {}
    neu = set(neu)
    for k, f in enumerate(polys):
        for v in f:
            if v in neu:
                an.setdefault(v, set()).add(poly_face[k])
    y_up = str(up).upper() == "Y"
    grenze = STUETZ_AUF_FLAECHE_MAX * _sd.HART_STUETZ_MM
    flaechen_cache: Dict[int, object] = {}
    zahl = 0
    for v, fs in an.items():
        rund = [f_ for f_ in fs if f_ is not None and 0 <= f_ < len(flaechen)
                and not str(face_types[f_]).startswith("Ebene")]
        if len(rund) != 1:
            continue
        f_ = rund[0]
        if f_ not in flaechen_cache:
            try:
                flaechen_cache[f_] = surface_of(flaechen[f_])
            except Exception:
                flaechen_cache[f_] = None
        srf = flaechen_cache[f_]
        if srf is None:
            continue
        x, y, z = (c / float(scale) for c in points[v])
        if y_up:
            x, y, z = x, -z, y
        try:
            pr = Proj(gp_Pnt(x, y, z), srf)
            if pr.NbPoints() == 0:
                continue
            q = pr.NearestPoint()
        except Exception:
            continue
        qx, qy, qz = q.X(), q.Y(), q.Z()
        if ((qx - x) ** 2 + (qy - y) ** 2 + (qz - z) ** 2) ** 0.5 > grenze:
            continue
        if y_up:
            qx, qy, qz = qx, qz, -qy
        points[v] = (qx * scale, qy * scale, qz * scale)
        zahl += 1
    return zahl


def _subd(points, faces, stats, scale=1.0, normals=None, shape=None, up="Z"):
    """Kontrollnetz fuer den SubD-Modus. Rueckgabe (Punkte, Polygone,
    scharfe Kanten ab 0, Knickecken ab 0, Kennzahlen). Nur fuer ein
    verschweisstes Netz; sonst unveraendert und ohne Kanten.

    `subd.KANTEN` "crease": harte Kanten als scharfe Kanten (Kantengewicht
    100 %); "stuetz": Stuetzkanten im Abstand `subd.STUETZ_MM` (mm, mal
    `scale` in Einheiten der Punkte), keine scharfen Kanten -- das Netz
    traegt die Rundung selbst. Dann werden auch UVs und Flaechennummern in
    `stats` auf das neue Netz umgeschrieben (step2.uv.nach_stuetz)."""
    if not _is_welded(faces):
        return points, faces, [], [], {"fitted": False,
                                       "fit_error": "nicht verschweisst"}
    from . import subd as _sd
    if _sd.KANTEN == "stuetz":
        herkunft = {}
        # Ab 1.53: gepaart wird nur innerhalb einer CAD-Flaeche
        gruppen = stats.get("poly_face")
        if gruppen is not None and len(gruppen) != len(faces):
            gruppen = None
        pts, polys, info = _sd.kontrollnetz_stuetz(
            points, faces, stats.get("hard_edges") or [],
            _sd.STUETZ_MM * scale, herkunft=herkunft,
            ecken=stats.get("hard_corners") or [], gruppen=gruppen)
        neu = [tuple((v + 1, 1) for v in l) for l in polys]
        _uv_nach_stuetz(stats, faces, polys, herkunft)
        return pts, neu, [], [], info
    n_vor_stuetz = len(points)
    neu_flag = [False] * len(points)       # Punkt aus einer Stuetzreihe?
    for mitte in ((True, False) if _sd.HART_STUETZ_MITTE else (False,)):
        if not (_sd.HART_STUETZ and stats.get("poly_face") is not None
                and stats.get("face_types") is not None
                and len(stats["poly_face"]) == len(faces)):
            break
        # Ab 1.65.1: Stuetzreihen an harten Kanten gewoelbter Flaechen
        # (subd.hart_stuetz); vorher (mitte) Streifen, die nur ein Quad breit
        # zwischen zwei harten Kanten liegen, in der Mitte teilen
        schluessel = "hart_mitte" if mitte else "hart_stuetz"
        try:
            F0 = [[e[0] - 1 for e in p] for p in faces]
            hart0 = {_sd._kante(a - 1, b - 1)
                     for a, b in stats.get("hard_edges") or []}
            eben = [str(t).startswith("Ebene") for t in stats["face_types"]]
            knick0 = {v - 1 for v in stats.get("hard_corners") or []}
            eckn = None
            if normals and (mitte or not _sd.HART_STUETZ_MITTE):
                eckn = [[normals[e[1] - 1] if isinstance(e, tuple) and len(e) > 1
                         and 0 < e[1] <= len(normals) else None for e in p]
                        for p in faces]
            erg = _sd.hart_stuetz(points, F0, hart0, stats["poly_face"], eben,
                                  _sd.HART_STUETZ_MM * scale, knick=knick0,
                                  geordnet=stats.get("face_structured"),
                                  regel=[str(t).split("_")[0] in _sd.HART_STUETZ_ARTEN
                                         for t in stats["face_types"]],
                                  rund=[r is not None and 0.0 < r <= _sd.RUND_STUETZ_R
                                        for r in (stats.get("face_radius") or [])],
                                  eck_normalen=eckn, mitte=mitte)
            if erg is not None:
                Pn, Fn, eltern, herkunft, hart_neu, hkz = erg
                pf_alt = list(stats["poly_face"])
                _uv_nach_stuetz(stats, faces, Fn, herkunft)
                if stats.get("poly_face") is None:
                    stats["poly_face"] = [pf_alt[e] for e in eltern]
                benutzt = sorted({v for f in Fn for v in f})
                neu_nr = {v: i for i, v in enumerate(benutzt)}
                stats["hard_edges"] = sorted(
                    (neu_nr[a] + 1, neu_nr[b] + 1) for a, b in hart_neu
                    if a in neu_nr and b in neu_nr)
                if stats.get("hard_corners"):
                    stats["hard_corners"] = [neu_nr[v - 1] + 1
                                             for v in stats["hard_corners"]
                                             if (v - 1) in neu_nr]
                # Mittelpunkte werden zurueckgerechnet (sie liegen auf der
                # Sehne, nicht auf der Flaeche), Stuetzpunkte fest -- und mit
                # ihnen die Punkte der harten Kante daneben: Rueckgerechnet
                # wanderten diese, und die 0,5 mm schmale Reihe kippte um bis
                # zu 88 Grad (Kundenmodell, Kegelstreifen: je 6-7 mm2 > 20
                # Grad, unter der 3-Grad-Kennzahl kaum zu sehen)
                n_alt = len(neu_flag)
                kante_pkt = {a for e_ in hart_neu for a in e_}
                nah = set()
                if not mitte:
                    for f in Fn:
                        if any(x >= n_alt for x in f):
                            nah.update(x for x in f if x < n_alt and x in kante_pkt)
                neu_flag = [(v >= n_alt and not mitte)
                            or (v < n_alt and (neu_flag[v] or v in nah))
                            for v in benutzt]
                points = [tuple(map(float, Pn[v])) for v in benutzt]
                faces = [tuple((neu_nr[v] + 1, 1) for v in f) for f in Fn]
                if STUETZ_AUF_FLAECHE and shape is not None and not mitte \
                        and stats.get("poly_face") is not None:
                    try:
                        hkz["auf_flaeche"] = _stuetz_auf_flaeche(
                            shape, up, scale, points,
                            [[neu_nr[v] for v in f] for f in Fn],
                            stats["poly_face"], stats["face_types"],
                            [neu_nr[v] for v in benutzt if v >= n_alt])
                    except Exception as exc:
                        hkz["auf_flaeche"] = "Fehler: %s" % (str(exc)[:80],)
                stats[schluessel] = hkz
        except Exception as exc:                   # Rueckfall: ohne
            stats[schluessel] = {"fehler": ("%s: %s" % (
                type(exc).__name__, exc))[:200]}
    if _sd.RUND_STUETZ and stats.get("poly_face") is not None \
            and stats.get("face_radius") is not None \
            and len(stats["poly_face"]) == len(faces):
        # Ab 1.64: Stuetzreihen neben kleinen Rundungen (subd.rund_stuetz)
        try:
            F0 = [[e[0] - 1 for e in p] for p in faces]
            hart0 = {_sd._kante(a - 1, b - 1)
                     for a, b in stats.get("hard_edges") or []}
            erg = _sd.rund_stuetz(points, F0, hart0, stats["poly_face"],
                                  stats["face_radius"],
                                  _sd.RUND_STUETZ_MM * scale)
            if erg is not None:
                Pn, Fn, eltern, herkunft, hart_neu, rkz = erg
                pf_alt = list(stats["poly_face"])
                _uv_nach_stuetz(stats, faces, Fn, herkunft)
                if stats.get("poly_face") is None:
                    stats["poly_face"] = [pf_alt[e] for e in eltern]
                # unbenutzte Punkte (auf ihren Kettenendpunkt zurueckgefallen)
                # heraus, Nummern neu
                benutzt = sorted({v for f in Fn for v in f})
                neu_nr = {v: i for i, v in enumerate(benutzt)}
                stats["hard_edges"] = sorted(
                    (neu_nr[a] + 1, neu_nr[b] + 1) for a, b in hart_neu
                    if a in neu_nr and b in neu_nr)
                if stats.get("hard_corners"):
                    stats["hard_corners"] = [neu_nr[v - 1] + 1
                                             for v in stats["hard_corners"]
                                             if (v - 1) in neu_nr]
                # Punkte der Rundungsreihen werden zurueckgerechnet (fest
                # gehalten zogen sie die Nachbarflaechen ein: Kundenmodell
                # 15 -> 132 mm2 > 3 Grad)
                # ausser, sie liegen in einem Polygon mit einem Punkt der
                # Reihe an der harten Kante (dort faltete die Rueckrechnung,
                # Kundenmodell: 94 Grad)
                alt_n = len(neu_flag)
                nah = set()
                for f in Fn:
                    if any(v < alt_n and neu_flag[v] for v in f):
                        nah.update(v for v in f if v >= alt_n)
                neu_flag = [(v < alt_n and neu_flag[v]) or v in nah for v in benutzt]
                points = [tuple(map(float, Pn[v])) for v in benutzt]
                faces = [tuple((neu_nr[v] + 1, 1) for v in f) for f in Fn]
                stats["rund_stuetz"] = rkz
        except Exception as exc:                   # Rueckfall: ohne
            stats["rund_stuetz"] = {"fehler": ("%s: %s" % (
                type(exc).__name__, exc))[:200]}
    if len(points) > n_vor_stuetz and _sd.SPLITTER_MM > 0:
        # Ab 1.65.1: wo zwei Stuetzreihen aufeinandertreffen, koennen zwei
        # neue Punkte fast aufeinander liegen -- zusammenlegen
        try:
            points, faces, skz = _splitter_weg(points, faces, stats, n_vor_stuetz,
                                               _sd.SPLITTER_MM * scale,
                                               neu_flag)
            if skz:
                neu_flag = skz.pop("_neu_flag")
            if skz:
                stats["splitter"] = skz
        except Exception as exc:
            stats["splitter"] = {"fehler": ("%s: %s" % (
                type(exc).__name__, exc))[:200]}
    kz = None
    if _sd.KANTEN_PAAREN:
        # Ab 1.55: Dreiecke paaren, vor der Rueckrechnung (CAD-Lage)
        faces, kz = _paaren_kanten(points, faces, stats)
    fest = [i for i, x in enumerate(neu_flag) if x] \
        if (_sd.STUETZ_FEST and len(neu_flag) == len(points)) else []
    pts, sch, eck, info = _sd.kontrollnetz(points, faces,
                                           stats.get("hard_edges") or [],
                                           stats.get("hard_corners") or [],
                                           fest=fest)
    if fest:
        info["stuetz_fest"] = len(fest)
    if kz is not None:
        info["paaren"] = kz
    if stats.get("rund_stuetz") is not None:
        info["rund_stuetz"] = stats["rund_stuetz"]
    if stats.get("hart_stuetz") is not None:
        info["hart_stuetz"] = stats["hart_stuetz"]
    return pts, faces, sch, eck, info


def _splitter_weg(points, faces, stats, n_alt, grenze, neu_flag=None):
    """Ab 1.65.1: Kanten kuerzer als `grenze` mit mindestens einem neuen Punkt
    (Nummer >= n_alt, aus den Stuetzreihen) zusammenziehen. Polygone mit
    weniger als drei Punkten fallen weg (mit ihren UV- und
    Flaechen-Eintraegen); harte Kanten und Knickecken werden umgeschrieben.
    Rueckgabe (Punkte, Polygone, Kennzahlen oder None)."""
    import math as _m
    F = [[e[0] - 1 for e in p] for p in faces]
    eltern = list(range(len(points)))

    def wurzel(v):
        while eltern[v] != v:
            eltern[v] = eltern[eltern[v]]
            v = eltern[v]
        return v
    zahl = 0
    for f in F:
        for j in range(len(f)):
            a, b = f[j], f[(j + 1) % len(f)]
            if a < n_alt and b < n_alt:
                continue
            pa, pb = points[a], points[b]
            if _m.sqrt(sum((pa[i] - pb[i]) ** 2 for i in range(3))) >= grenze:
                continue
            ra, rb = wurzel(a), wurzel(b)
            if ra == rb:
                continue
            # der alte Punkt bleibt (seine Lage liegt auf der CAD-Form)
            if rb < ra:
                ra, rb = rb, ra
            eltern[rb] = ra
            zahl += 1
    if not zahl:
        return points, faces, None
    puv = stats.get("poly_uv")
    pf = stats.get("poly_face")
    uv_ok = puv is not None and len(puv) == len(F)
    F2, uv2, pf2 = [], [], []
    for k, f in enumerate(F):
        g, t = [], []
        for j, v in enumerate(f):
            w = wurzel(v)
            if g and g[-1] == w:
                continue
            g.append(w)
            if uv_ok:
                t.append(puv[k][j])
        while len(g) > 1 and g[0] == g[-1]:
            g.pop()
            if uv_ok:
                t.pop()
        if len(set(g)) < 3 or len(set(g)) != len(g):
            continue
        F2.append(g)
        if uv_ok:
            uv2.append(tuple(t))
        if pf is not None:
            pf2.append(pf[k])
    benutzt = sorted({v for f in F2 for v in f})
    neu_nr = {v: i for i, v in enumerate(benutzt)}
    hart = set()
    for a, b in stats.get("hard_edges") or []:
        x, y = wurzel(a - 1), wurzel(b - 1)
        if x != y and x in neu_nr and y in neu_nr:
            x, y = neu_nr[x] + 1, neu_nr[y] + 1
            hart.add((min(x, y), max(x, y)))
    stats["hard_edges"] = sorted(hart)
    if stats.get("hard_corners"):
        stats["hard_corners"] = sorted({neu_nr[wurzel(v - 1)] + 1
                                        for v in stats["hard_corners"]
                                        if wurzel(v - 1) in neu_nr})
    if uv_ok:
        stats["poly_uv"] = uv2
    if pf is not None:
        stats["poly_face"] = pf2
    pts = [tuple(map(float, points[v])) for v in benutzt]
    fs = [tuple((neu_nr[v] + 1, 1) for v in f) for f in F2]
    nf = [bool(neu_flag[v]) for v in benutzt] if neu_flag is not None \
        and len(neu_flag) == len(points) else [False] * len(pts)
    return pts, fs, {"zusammen": zahl, "polygone_weg": len(F) - len(F2),
                     "_neu_flag": nf}


def _paaren_kanten(points, faces, stats):
    """Ab 1.55 (`subd.KANTEN_PAAREN`): Dreiecke des Netzes mit
    Kantengewicht paaren (`subd.paaren_kanten`), nur innerhalb einer
    CAD-Flaeche (`stats["poly_face"]`), nicht ueber harte Kanten und
    UV-Naehte. Normalen und UVs je Ecke kommen aus dem alten Polygon mit
    diesem Punkt, `poly_uv` und `poly_face` in `stats` werden
    umgeschrieben. Rueckgabe (Polygone, Kennzahlen); geht etwas schief,
    bleibt das Netz, und der Grund steht in den Kennzahlen."""
    from . import subd as _sd
    try:
        pf = stats.get("poly_face")
        if pf is None or len(pf) != len(faces):
            return faces, {"aus": "keine Flaechennummern"}
        puv = stats.get("poly_uv")
        uv_ok = puv is not None and len(puv) == len(faces) and all(
            len(t) == len(p) for t, p in zip(puv, faces))
        F = [[e[0] - 1 for e in p] for p in faces]
        daten = [[[e[1] for e in p] for p in faces]]
        if uv_ok:
            daten.append([list(t) for t in puv])
        hart = [(a - 1, b - 1) for a, b in stats.get("hard_edges") or []]
        F3, quellen, daten3, kz = _sd.paaren_kanten(points, F, hart, pf,
                                                    daten)
        neu = [tuple((v + 1, n) for v, n in zip(f, nn))
               for f, nn in zip(F3, daten3[0])]
        stats["poly_face"] = [pf[q[0]] for q in quellen]
        if uv_ok:
            stats["poly_uv"] = [tuple(t) for t in daten3[1]]
        return neu, kz
    except Exception as exc:                       # Rueckfall: ungepaart
        return faces, {"fehler": ("%s: %s" % (type(exc).__name__, exc))[:200]}


def _uv_nach_stuetz(stats, faces, polys, herkunft):
    """UVs und Flaechennummern auf das Netz mit Stuetzkanten uebertragen;
    geht das nicht, entfallen sie (das Netz bleibt)."""
    try:
        alt_uv, alt_face = stats.get("poly_uv"), stats.get("poly_face")
        # ab 1.55 (gestufte Stuetzschleifen) Stufe fuer Stufe
        stufen = herkunft.get("stufen") or [herkunft]
        if alt_uv is None or len(alt_uv) != len(faces) \
                or len(stufen[-1].get("eltern") or ()) != len(polys):
            raise ValueError("keine passenden UVs")
        uvs = stats["uv"]
        for k, st in enumerate(stufen):
            ziel = polys if k == len(stufen) - 1 else stufen[k + 1]["polys"]
            uvs, alt_uv, alt_face = _uv.nach_stuetz(
                st["polys"], alt_uv, alt_face, uvs, ziel,
                st["eltern"], st["auf"], st["punkte"],
                st.get("innen"), eltern_alle=st.get("eltern_alle"))
        stats.update({"uv": uvs, "poly_uv": alt_uv, "poly_face": alt_face})
    except Exception as exc:
        for k in ("uv", "poly_uv", "poly_face"):
            stats.pop(k, None)
        stats["uv_error"] = ("%s: %s" % (type(exc).__name__, exc))[:200]


def _uv_daten(stats, faces):
    """(UVs, UV-Nummern je Polygon) fuer die OBJ-Datei oder (None, None):
    nur verschweisst, nur wenn sie zu den Polygonen passen, nicht im Modus
    "off". Im Modus "packed" werden die Inseln in 0..1 gelegt."""
    if not _uv.aktiv() or not _is_welded(faces):
        return None, None
    uvs, puv = stats.get("uv"), stats.get("poly_uv")
    if uvs is None or puv is None or len(puv) != len(faces) or any(
            len(t) != len(p) for t, p in zip(puv, faces)):
        return None, None
    if _uv.MODUS == "packed":
        uvs = _uv.packen(uvs, puv, stats.get("poly_face") or [0] * len(puv))
    return uvs, puv


def _parts_daten(stats, faces):
    """Eintrag fuer `.parts.json` oder None."""
    if not _uv.PARTS or not _is_welded(faces):
        return None
    pf = stats.get("poly_face")
    if pf is None or len(pf) != len(faces):
        return None
    return _uv.eintrag(pf, stats.get("face_types") or [], len(faces))


def _subd_eintrag(points, faces, sch, eck) -> Dict:
    """Eintrag fuer `.creases.json`. Neben den Punktnummern (`creases`,
    `corners`) jede scharfe Kante und jede Ecke ueber Polygon und Ecke
    (`edges`: [Polygon, Ecke] -- die Kante von Ecke j zu Ecke j + 1;
    `corner_refs` ebenso). Ein
    OBJ-Import darf die PUNKTE umnummerieren, behaelt aber Reihenfolge und
    Umlauf der Polygone. Ueber die Lage zuordnen geht nicht sicher: Punkte
    koennen naeher als 1 Mikrometer beieinander liegen (die Genauigkeit
    der OBJ-Datei)."""
    wo: Dict[Tuple[int, int], Tuple[int, int]] = {}
    ecke_von: Dict[int, Tuple[int, int]] = {}
    for k, poly in enumerate(faces):
        # verschweisst: (Punkt, Normale) ab 1; sonst Punktnummern ab 0
        ids = [e[0] - 1 if isinstance(e, tuple) else e for e in poly]
        n = len(ids)
        for j in range(n):
            a, b = ids[j], ids[(j + 1) % n]
            wo.setdefault((min(a, b), max(a, b)), (k, j))
            ecke_von.setdefault(a, (k, j))
    return {"points": len(points), "polygons": len(faces),
            "creases": [list(e) for e in sch],
            "edges": [list(wo[tuple(e)]) for e in sch if tuple(e) in wo],
            "corners": list(eck),
            "corner_refs": [list(ecke_von[v]) for v in eck if v in ecke_von]}


def write_creases(path: str, objects: Dict[str, Dict]) -> str:
    """Scharfe Kanten je Objekt neben die OBJ-Datei (`<name>.creases.json`):
    {"objects": {Objektname: Eintrag aus `_subd_eintrag`}}, Nummern ab 0
    innerhalb des Objekts. OBJ selbst kennt keine Kantengewichte."""
    import json
    from .subd import SUBD_REV, GEWICHT
    ziel = os.path.splitext(path)[0] + ".creases.json"
    with open(ziel, "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"subd_rev": SUBD_REV, "weight": GEWICHT,
                   "scheme": "catmull-clark", "objects": objects}, fh)
    return ziel


def _mesh_checked(shape, deflection, angle, scale, up, polys, weld, grid):
    """Vernetzt und liest aus. Mit Raster wird gegengeprueft: Meldet die
    Pruefung dann mehr Befunde als ohne, gilt das Netz ohne Raster.

    SubD (ab 1.48): Netz wie Quads, verschweisst; groeber um
    `subd.NETZ_FAKTOR` (die Grenzflaeche wird zurueckgerechnet und liegt
    trotzdem nah an der CAD-Form) und mit einer Lage Quads am Aussenrand
    jeder Ebene (`ebene.RAND_LAGE`)."""
    if is_subd(polys):
        from . import subd as _sd, ebene as _eb, grid as _gr
        f = max(1.0, float(_sd.NETZ_FAKTOR))
        alt, alt_k = _eb.RAND_LAGE, _gr.SUBD_DEFL
        _eb.RAND_LAGE = True
        # 1.48.0 h: Kreise nach der Grenzkurve (grid.subd_segments) -- erst
        # nur mit scharfen Kanten: Mit Stuetzkanten hielt das grobe Netz die
        # Form nicht (Zylinder R10: Mantel R 9,10 bis 10,17). Ab 1.48.2 auch
        # mit Stuetzkanten (`subd.GROB_STUETZ`): Ecken der Stuetzkanten nur
        # an Knicken der CAD-Kanten, ein Stuetzpunkt je Seite (subd).
        # GEMESSEN (12.10.2026): Mantel R 10,004 bis 10,017, Platte mit
        # Bohrungen 1 300 -> 412 Polygone bei 0,0085 statt 0,0005 mm.
        grob = _sd.KANTEN == "crease" or _sd.GROB_STUETZ
        _gr.SUBD_DEFL = float(deflection) if grob else None
        try:
            return _mesh_checked(shape, deflection * f,
                                 min(angle * f, max(angle, 1.0)), scale, up,
                                 "quads", True, grid)
        finally:
            _eb.RAND_LAGE, _gr.SUBD_DEFL = alt, alt_k
    structured = use_grid(polys, grid) and weld
    plan = tessellate(shape, deflection, angle, structured=structured,
                      mode=polys)
    ergebnis = _mesh(shape, scale, up, polys, weld, plan)
    stats = ergebnis[3]
    if plan is not None:
        stats["grid"] = dict(plan.stats)
        try:
            # Ab 1.65.1: welche CAD-Flaechen (Nummern wie poly_face) hat das
            # Raster vernetzt (nicht BRepMesh)? Fuer subd.hart_stuetz.
            stats["face_structured"] = _strukturiert(shape, plan)
        except Exception:
            pass
        if int(stats.get("edge_mismatch") or 0) > 0 or not ergebnis[2]:
            tessellate(shape, deflection, angle, structured=False)
            ohne = _mesh(shape, scale, up, polys, weld, None)
            if ohne[2] and (not ergebnis[2] or _problems(ohne[3]) < _problems(stats)
                            or (_problems(ohne[3]) == _problems(stats)
                                and int(ohne[3].get("open_edges") or 0)
                                < int(stats.get("open_edges") or 0))):
                ohne[3]["grid_dropped"] = (
                    "mit Raster %d Befunde, ohne %d"
                    % (_problems(stats), _problems(ohne[3])))
                return ohne
    return ergebnis


def _strukturiert(shape, plan) -> list:
    """Nummern (Reihenfolge des TopExp_Explorer, wie stats["poly_face"])
    der Flaechen mit Netz aus dem Raster-Plan."""
    Ex = cls("TopExp", "TopExp_Explorer")
    FACE = const("TopAbs", "TopAbs_FACE", "TopAbs_ShapeEnum")

    def h(f):
        try:
            return hash(f)
        except TypeError:
            return f.HashCode(2147483647)
    eimer: Dict[int, list] = {}
    for e_ in plan.entries:
        eimer.setdefault(h(e_[0]), []).append(e_[0])
    out = []
    ex = Ex(shape, FACE)
    i = 0
    while ex.More():
        f = ex.Current()
        if any(f.IsSame(g) for g in eimer.get(h(f), ())):
            out.append(i)
        ex.Next()
        i += 1
    return out


def _netz_einzeln(shape, deflection, angle, scale, up, polys, weld, grid):
    """Vernetzen und (SubD) Kontrollnetz fuer eine Form. Rueckgabe
    (Punkte, Normalen, Polygone, Kennzahlen, scharfe Kanten, Knickecken,
    SubD-Kennzahlen)."""
    points, normals, faces, stats = _mesh_checked(
        shape, deflection, angle, scale, up, polys, weld, grid)
    sch, eck, sinfo = [], [], None
    if is_subd(polys) and faces:
        points, faces, sch, eck, sinfo = _subd(points, faces, stats, scale,
                                               normals, shape=shape, up=up)
    return points, normals, faces, stats, sch, eck, sinfo


def _netz(shape, deflection, angle, scale, up, polys, weld, grid):
    """Wie `_netz_einzeln`; mit Floatern (step2.floater, ab 1.48.0 e)
    werden kleine aufgesetzte Details abgetrennt, Grundkoerper und Details
    einzeln vernetzt und als getrennte Inseln in EIN Netz gelegt (Parts
    "f<Nr>_Detail<NN>_<Art>"). Geht dabei etwas schief, kommt das Netz der
    unveraenderten Form (Grund in stats["floater"])."""
    from . import floater as _fl
    if not _fl.aktiv():
        return _netz_einzeln(shape, deflection, angle, scale, up, polys,
                             weld, grid)
    try:
        basis, details, fst = _fl.trenne(shape)
    except Exception as exc:
        basis, details = shape, []
        fst = {"error": ("%s: %s" % (type(exc).__name__, exc))[:200]}
    if not details:
        # Ab 1.48.3: nur Gravuren geschlossen -> der geaenderte Koerper
        erg = _netz_einzeln(basis if basis is not None else shape,
                            deflection, angle, scale, up, polys, weld, grid)
        # Ab 1.48.3 auch ohne Details ein Eintrag: warum keine (zu gross,
        # Vertiefung, ...) -- sonst sieht "an, aber nichts passiert" aus
        # wie "aus".
        info = {"details": 0}
        for key in ("error", "candidates", "rejected_size",
                    "smallest_rejected_mm", "rejected_inside",
                    "rejected_volume", "rejected_edge", "skipped_too_many",
                    "engravings_closed") + _NAHT_KEYS:
            if fst.get(key):
                info[key] = fst[key]
        erg[3]["floater"] = info
        return erg
    teile = [_netz_einzeln(basis, deflection, angle, scale, up, polys, weld,
                           grid)]
    # Ab 1.48.3: Details groeber (floater.DETAIL_FAKTOR x Toleranz)
    fd = max(1.0, float(getattr(_fl, "DETAIL_FAKTOR", 1.0)))
    teile += [_netz_einzeln(d, deflection * fd, angle * fd, scale, up, polys,
                            weld, grid) for d in details]
    if any(not t[2] or not _is_welded(t[2]) for t in teile):
        erg = _netz_einzeln(shape, deflection, angle, scale, up, polys,
                            weld, grid)
        erg[3]["floater"] = {"details": 0,
                             "error": "Detail nicht verschweisst vernetzt"}
        return erg
    return _zusammen(teile, fst)


def _zusammen(teile, fst):
    """Netze (aus `_netz_einzeln`) als getrennte Inseln zusammenlegen:
    Nummern versetzt, UVs und Flaechen (Parts) mitgefuehrt."""
    points, normals, faces, sch, eck = [], [], [], [], []
    stats = dict(teile[0][3])
    uvs, puv, pf, arten = [], [], [], []
    uv_ok = True
    for k, (p, n, f, st, s_, e_, _si) in enumerate(teile):
        po, no = len(points), len(normals)
        points.extend(p)
        normals.extend(n)
        faces.extend(tuple((v + po, m + no) for v, m in poly) for poly in f)
        sch.extend((a + po, b + po) for a, b in s_)
        eck.extend(v + po for v in e_)
        u, pu, ff = st.get("uv"), st.get("poly_uv"), st.get("poly_face")
        if u is None or pu is None or ff is None or len(pu) != len(f):
            uv_ok = False
            continue
        to, fo = len(uvs), len(arten)
        uvs.extend(u)
        puv.extend(tuple(t + to for t in q) for q in pu)
        pf.extend(x + fo for x in ff)
        namen = st.get("face_types") or []
        if k == 0:
            arten.extend(namen)
        else:
            arten.extend("Detail%02d_%s" % (k, a) for a in namen)
    for key in ("uv", "poly_uv", "poly_face", "face_types"):
        stats.pop(key, None)
    if uv_ok:
        stats.update({"uv": uvs, "poly_uv": puv, "poly_face": pf,
                      "face_types": arten})
    sinfo = teile[0][6]
    if sinfo is not None:
        sinfo = dict(sinfo)
        sinfo["details_fitted"] = sum(1 for t in teile[1:]
                                      if t[6] and t[6].get("fitted"))
    stats["floater"] = {"details": len(teile) - 1,
                        "detail_polygons": sum(len(t[2]) for t in teile[1:]),
                        "detail_faces": fst.get("detail_faces", 0)}
    if fst.get("engravings_closed"):
        stats["floater"]["engravings_closed"] = fst["engravings_closed"]
    for key in _NAHT_KEYS:
        if fst.get(key):
            stats["floater"][key] = fst[key]
    return points, normals, faces, stats, sch, eck, sinfo


#: Ab 1.52.1: Kennzahlen der Details ueber einer Naht (step2.floater) in der
#: Meldung -- abgetrennt, gefunden, ohne Brueckenkante, Fehler; ab 1.54.0
#: auch die Innenflaechen, die auf F liegen und wegfallen ("counter_faces").
_NAHT_KEYS = ("seam_details", "seam_engravings", "seam_candidates",
              "seam_no_bridge", "seam_error", "counter_faces")


def _mesh(shape, scale, up, polys, weld=True, plan=None):
    """(Punkte, Normalen, Polygone, Kennzahlen).

    `weld` (ab 1.43, Vorgabe): Punkte ueber die Kanten verschweisst,
    Normalen aus der exakten Flaeche; ein Polygon ist dann eine Folge von
    (Punkt, Normale). Geht dabei etwas schief, kommt das Netz wie bis 1.40
    zurueck (Inseln je Flaeche, Polygon = Folge von Punkten) -- nie
    kaputt, und der Grund steht in den Kennzahlen.
    """
    grund = None
    if weld:
        try:
            from .weld import welded
            return welded(shape, scale, up, polys, plan)
        except Exception as exc:                    # Rueckfall wie bis 1.40
            grund = "%s: %s" % (type(exc).__name__, exc)
    if str(polys or "triangles").lower() == "triangles":
        points, normals, faces = triangles(shape, scale, up)
    else:
        points, normals, faces = polygons(shape, scale, up, polys)
    stats = {"welded": False}
    if grund:
        stats["weld_error"] = grund[:200]
    return points, normals, faces, stats


def _is_welded(faces) -> bool:
    return bool(faces) and isinstance(faces[0][0], tuple)


def _face_line(poly, offset, with_normals, n_offset=None, uv=None,
               t_offset=0):
    """Eine f-Zeile. Verschweisst: Ecken (Punkt, Normale) mit getrennten
    Zaehlern; sonst teilen sich Punkt und Normale die Nummer. `uv` (ab
    1.48): UV-Nummern ab 0 je Ecke, versetzt um `t_offset`."""
    if n_offset is None:
        n_offset = offset
    if poly and isinstance(poly[0], tuple):
        if uv is not None:
            if with_normals:
                return "f " + " ".join(
                    "%d/%d/%d" % (v + offset, t + 1 + t_offset, n + n_offset)
                    for (v, n), t in zip(poly, uv)) + "\n"
            return "f " + " ".join("%d/%d" % (v + offset, t + 1 + t_offset)
                                   for (v, _n), t in zip(poly, uv)) + "\n"
        if with_normals:
            return "f " + " ".join("%d//%d" % (v + offset, n + n_offset)
                                   for v, n in poly) + "\n"
        return "f " + " ".join("%d" % (v + offset) for v, _n in poly) + "\n"
    ids = [i + offset for i in poly]
    if with_normals:
        return "f " + " ".join("%d//%d" % (i, i - offset + n_offset)
                               for i in ids) + "\n"
    return "f " + " ".join("%d" % i for i in ids) + "\n"


def write_combined_obj(entries, path: str, scale: float = 1.0,
                       with_normals: bool = True, up: str = "Z",
                       colours: Optional[Dict[int, object]] = None,
                       polys: str = "triangles", weld: bool = True,
                       grid: bool = True) -> Dict:
    """Schreibt mehrere vernetzte Prototypen in EINE OBJ-Datei.

    Der Grund liegt beim Import: Ein OBJ-Import legt oft je DATEI einen
    Ordner (`grouplocator`) an. 63 Dateien ergeben 63 Ordner, 63
    Importaufrufe und eine Reihenfolge, die man hinterher muehsam
    ausliest. Eine Datei mit 63 `o`-Gruppen ergibt einen Ordner, einen
    Aufruf und Namen, aus denen sich der Prototyp direkt ablesen laesst.

    `entries` ist eine Folge von (index, name, shape, deflection, angle).

    OBJ zaehlt Eckpunkte GLOBAL und ab 1. Beim Aneinanderhaengen mehrerer
    Objekte muessen die Indizes deshalb versetzt werden -- sonst zeigen
    die Flaechen des zweiten Objekts auf die Punkte des ersten.

    Normalen werden EINMAL FUER DIE GANZE DATEI entschieden, nicht je
    Objekt. Der Grund ist derselbe Versatz: `v` und `vn` teilen sich hier
    einen Zaehler. Schriebe ein Objekt ohne Normalen keine `vn`-Zeilen,
    liefen beide auseinander, und alle folgenden Normalverweise zeigten
    ins Leere (`f 4//4` bei nur drei `vn`-Zeilen). Fehlt einem Objekt
    eine Normale, wird sie durch (0,0,1) ersetzt -- eine falsche Normale
    ist harmlos, ein ungueltiger Index nicht.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    written = []
    v_offset = 0
    n_offset = 0                         # ab 1.43: Normalen zaehlen getrennt
    t_offset = 0                         # ab 1.48: UVs zaehlen getrennt
    teile: Dict[str, Dict] = {}
    entries = list(entries)
    colours = colours or {}
    mtl_path = os.path.splitext(path)[0] + ".mtl"
    materials: Dict[str, object] = {}

    subd = is_subd(polys)
    if subd:
        with_normals = False            # Normalen kommen aus der Grenzflaeche
    kanten: Dict[str, Dict] = {}
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# step2 -- Sammeldatei, ein Objekt je Prototyp\n")
        fh.write("# Der Name traegt den Prototyp-Index: p<index>_<name>\n")
        fh.write("# scale=%g up=%s\n" % (scale, str(up).upper()))
        fh.write("mtllib %s\n" % os.path.basename(mtl_path))

        for index, name, shape, deflection, angle in entries:
            points, normals, faces, stats, sch, eck, sinfo = _netz(
                shape, deflection, angle, scale, up, polys, weld, grid)
            if not faces:
                written.append({"index": index, "error": "keine Dreiecke"})
                continue

            obj_name = safe_object_name(index, name)
            if subd:
                kanten[obj_name] = _subd_eintrag(points, faces, sch, eck)
            uvs, puv = _uv_daten(stats, faces)
            pe = _parts_daten(stats, faces)
            if pe is not None:
                teile[obj_name] = pe

            fh.write("o %s\n" % obj_name)
            mat = material_name(colours.get(index))
            materials[mat] = colours.get(index)
            fh.write("usemtl %s\n" % mat)
            for x, y, z in points:
                fh.write("v %.6f %.6f %.6f\n" % (x, y, z))
            if with_normals:
                # Ohne Verschweissen: immer so viele vn-Zeilen wie
                # v-Zeilen (siehe Docstring). Verschweisst zaehlen die
                # Normalen getrennt; jede f-Zeile nennt beide Nummern.
                for n in normals:
                    fh.write("vn %.6f %.6f %.6f\n"
                             % (n if n is not None else (0.0, 0.0, 1.0)))
            if uvs is not None:
                for u, v in uvs:
                    fh.write("vt %.6f %.6f\n" % (u, v))
                for poly, t in zip(faces, puv):
                    fh.write(_face_line(poly, v_offset, with_normals,
                                        n_offset, t, t_offset))
                t_offset += len(uvs)
            else:
                for poly in faces:
                    fh.write(_face_line(poly, v_offset, with_normals,
                                        n_offset))

            v_offset += len(points)
            if with_normals:
                n_offset += len(normals)
            eintrag = {"index": index, "object": obj_name,
                       "vertices": len(points),
                       "polygons": len(faces),
                       "triangles": triangle_count(faces),
                       "welded": _is_welded(faces)}
            if stats.get("weld_error"):
                eintrag["weld_error"] = stats["weld_error"]
            if subd:
                eintrag["subd"] = sinfo
            eintrag["uvs"] = len(uvs) if uvs is not None else 0
            if stats.get("floater"):
                eintrag["floater"] = stats["floater"]
            if stats.get("uv_error"):
                eintrag["uv_error"] = stats["uv_error"]
            if pe is not None:
                eintrag["parts"] = len({t[0] for t in pe["parts"]})
            written.append(eintrag)

    write_mtl(mtl_path, materials)
    extra = {}
    if subd:
        extra["creases"] = write_creases(path, kanten)
    if teile:
        extra["parts"] = _uv.write_parts(path, teile)
    return {"path": path, "objects": written, "up": str(up).upper(), **extra,
            "mtl": mtl_path, "materials": sorted(materials),
            "vertices": v_offset,
            "triangles": sum(w.get("triangles", 0) for w in written),
            "bytes": os.path.getsize(path)}


def write_obj(shape, path: str, deflection: float = 0.1, angle: float = 0.35,
              scale: float = 1.0, name: str = "part",
              with_normals: bool = True, up: str = "Z",
              colour=None, polys: str = "triangles",
              weld: bool = True, grid: bool = True) -> Dict:
    """Vernetzt und schreibt eine OBJ-Datei (+ .mtl). Gibt Kennzahlen zurueck.

    `weld` (ab 1.43): verschweisstes Netz mit exakten Normalen, siehe
    `step2.weld`. Die Kennzahlen tragen dann unter "check" die Pruefung
    gegen die exakte Form (offene Kanten, Flaeche, Volumen).

    `polys`: triangles | quads | ngons (siehe step2.polys). "triangles" in
    den Kennzahlen bleibt die Zahl der Renderdreiecke -- die Kosten-
    schaetzung des Kits rechnet damit.
    """
    points, normals, faces, stats, sch, eck, sinfo = _netz(
        shape, deflection, angle, scale, up, polys, weld, grid)
    if not faces:
        raise RuntimeError("Vernetzung ergab keine Dreiecke")

    subd = is_subd(polys)
    if subd:
        with_normals = False            # Normalen kommen aus der Grenzflaeche
    use_normals = with_normals and any(n is not None for n in normals)
    uvs, puv = _uv_daten(stats, faces)
    pe = _parts_daten(stats, faces)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# step2 -- %s\n" % name)
        fh.write("# deflection=%g angle=%g scale=%g up=%s\n"
                 % (deflection, angle, scale, str(up).upper()))
        mtl_path = os.path.splitext(path)[0] + ".mtl"
        mat = material_name(colour)
        fh.write("mtllib %s\n" % os.path.basename(mtl_path))
        fh.write("o %s\n" % name)
        fh.write("usemtl %s\n" % mat)
        for x, y, z in points:
            fh.write("v %.6f %.6f %.6f\n" % (x, y, z))
        if use_normals:
            for n in normals:
                if n is None:
                    fh.write("vn 0.000000 0.000000 1.000000\n")
                else:
                    fh.write("vn %.6f %.6f %.6f\n" % n)
        if uvs is not None:
            for u, v in uvs:
                fh.write("vt %.6f %.6f\n" % (u, v))
            for poly, t in zip(faces, puv):
                fh.write(_face_line(poly, 0, use_normals, None, t))
        else:
            for poly in faces:
                fh.write(_face_line(poly, 0, use_normals))

    write_mtl(mtl_path, {mat: colour})
    info = {"vertices": len(points), "triangles": triangle_count(faces),
            "polygons": len(faces), "polys": str(polys),
            "normals": bool(use_normals), "bytes": os.path.getsize(path),
            "material": mat, "colour": list(colour) if colour else None,
            "welded": _is_welded(faces)}
    if _is_welded(faces):
        info["check"] = _check_against_brep(shape, stats, scale)
    elif stats.get("weld_error"):
        info["weld_error"] = stats["weld_error"]
    if subd:
        info["subd"] = sinfo
        info["creases"] = write_creases(
            path, {name: _subd_eintrag(points, faces, sch, eck)})
    info["uvs"] = len(uvs) if uvs is not None else 0
    if stats.get("floater"):
        info["floater"] = stats["floater"]
    if stats.get("uv_error"):
        info["uv_error"] = stats["uv_error"]
    if pe is not None:
        info["parts"] = _uv.write_parts(path, {name: pe})
    return info


def _check_against_brep(shape, stats, scale) -> Dict:
    """Kennzahlen des Netzes neben denen der exakten Form (in mm).

    Kein Urteil, nur Zahlen fuers Manifest: Ein Netz aus Sehnen weicht
    immer etwas ab -- an Aussenrundungen ist es kleiner als die Form (bei
    0,05 mm an einem 30-mm-Zylinder rund 0,2 % Volumen), an Bohrungen
    groesser. Verkehrte oder fehlende Flaechen liegen Groessenordnungen
    darueber.
    """
    out = {k: stats[k] for k in ("faces", "faces_structured", "grid",
                                 "grid_dropped", "faces_without_mesh",
                                 "faces_incomplete", "edge_mismatch", "normals_estimated",
                                 "polygons_dropped", "open_edges",
                                 "nonmanifold_edges") if k in stats}
    out["weld_gap_mm"] = stats.get("weld_gap", 0.0) / scale
    try:
        from .weld import brep_reference
        ref = brep_reference(shape)
        area = stats.get("area", 0.0) / (scale * scale)
        vol = stats.get("volume", 0.0) / (scale ** 3)
        out["area_mm2"] = area
        out["volume_mm3"] = vol
        if ref.get("brep_area"):
            out["area_ratio"] = area / ref["brep_area"]
        if ref.get("brep_volume") and abs(ref["brep_volume"]) > 1e-9:
            # Betrag: Eine gespiegelt platzierte Form meldet ihr Volumen
            # negativ, das Netz zeigt trotzdem nach aussen. Ein negatives
            # Verhaeltnis heisst also: das NETZ ist verkehrt herum.
            out["volume_ratio"] = vol / abs(ref["brep_volume"])
    except Exception:
        pass
    return out
