"""step2.grid -- Zylinder, Kegel, Kugel und Torus als Raster (qk_cad 1.44).

Phase 1 des eigenen Vernetzers (siehe claude/qk_cad_mesher_konzept.md).
BRepMesh trianguliert jede Flaeche fuer sich und kennt keine Reihen. Hier
bekommen die Flaechen, deren Rand in Flaechenkoordinaten ein Rechteck ist
(Bohrungswand, Rohr, Fase an einer Bohrung, Verrundung um eine runde
Kante, Kugel), ein Raster aus Quads:

* **Kanten zuerst.** Jede Kreiskante bekommt eine Segmentzahl aus Radius
  und Toleranz, aufgerundet auf eine Leiter (8, 12, 16 ... 32, 40 ... 64,
  80 ...). Gleiche Radien haben damit ueberall dieselbe Zahl.
* **Gegenueberliegende Raender gleich.** Die Kreise an beiden Enden einer
  Flaeche werden gekoppelt und nehmen die groessere Zahl -- am Kegel einer
  Fase laufen die Quads dann durch, statt mit Dreiecken auszugleichen.
* **Lange Quads.** Entlang gerader Mantellinien wird nicht unterteilt.

Wie das mit BRepMesh zusammengeht (GEMESSEN, OCCT 7.9.3 und 8.0.1): Hat
eine Flaeche schon ein Netz samt Kantenzuordnung, laesst BRepMesh sie
stehen und uebernimmt fuer die Nachbarflaechen GENAU diese Kantenpunkte
(`BRepMesh_EdgeTessellationExtractor`). Die Rasterflaechen werden deshalb
VOR dem BRepMesh-Lauf abgelegt; alles andere vernetzt BRepMesh wie bisher,
passend dazu. Eine vorab abgelegte Kantenunterteilung allein (Polygon3D)
uebernimmt BRepMesh dagegen nicht.

Ab 1.45 kommen Zylinder und Kegel mit beliebigem Rand dazu (schraeges
Rohrende, Querbohrung, Langloch): `step2.trim`, im selben Lauf gekoppelt,
geteilt und abgelegt. Abschaltbar mit `TRIM = False` (`--no-trim`).
Ab 1.46 vierseitige Flaechen jeder Art (B-Spline, Extrusion, Torus mit
schraegem Rand ...): `step2.patch`, abschaltbar mit `PATCH = False`
(`--no-patch`). Ab 1.47 alle uebrigen gewoelbten Flaechen (Loch, drei
oder mehr als vier Seiten) als beschnittenes Raster ihrer Parameterlinien:
`step2.clip`, abschaltbar mit `CLIP = False` (`--no-clip`).

Grundsatz wie in step2.polys: VERLAESSLICHKEIT. Passt eine Flaeche nicht
ins Schema, bleibt sie bei BRepMesh. Scheitert etwas, wird die ganze Form
ohne Raster vernetzt -- das Netz ist dann wie in 1.43, nie kaputt.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

#: Hochzaehlen, wenn sich das Ergebnis bei gleicher Einstellung aendert.
#: 3 (1.45): getrimmte Zylinder und Kegel (step2.trim).
#: 4 (1.46): vierseitige Flaechen (step2.patch).
#: 5 (1.47): beschnittene Raster (step2.clip).
#: 6 (1.47.1): fast gleiche Kantenenden sind eine Ecke (`_build`).
#: 7 (1.47.2): schmale ebene Streifen (step2.streifen), gekoppelte Linien,
#:    schraege vierseitige Flaechen als beschnittenes Raster, N-Gons mit
#:    konvexer erster Ecke.
#: 8 (1.47.3): Ringe aus Quads um Loecher in beschnittenen Rastern.
#: 9 (1.47.4): kleine Nachbarn ohne Raster halten beschnittene Flaechen
#:    nicht auf; vierseitige Flaechen, deren Seiten sich nicht abstimmen
#:    lassen, werden beschnittene Raster.
#: 10 (1.47.5): Flaechen mit Pol als beschnittenes Raster, Faecher am Pol
#:    als Quads (auch Kugel und Kegelspitze).
#: 11 (1.48.1): Querlinien ueber getrimmte Rundungen (step2.trim), Linien
#:    der Ebenen ueber Rundungen weitergefuehrt (FLUSS_VORLAUF, nur schmale
#:    Streifen), Teilkreise im SubD-Modus nach der Grenzflaeche (SUBD_TEIL,
#:    nur an schlichten Zylindern und Kegeln), Stuetzpunkte an Geraden
#:    neben Boegen (STUETZ_TANGENTE).
#: 12 (1.48.2): Teilkreise auch an B-Spline-Zylindern/-Kegeln vierseitiger
#:    Flaechen (SUBD_TEIL_BSPLINE, Erkennung aus Stichproben), grobe Kanten
#:    nur zwischen eigenen Rastern (GROB_NUR_RASTER), Stern um den Kern in
#:    beschnittenen Randzellen (step2.clip.STERN_KERN).
#: 13 (1.50): gewoelbte Flaechen mit Loch als Ebene in ihrer Abwicklung
#:    (step2.abwicklung, GEWOELBT_*), kurze Enden schmaler Streifen daneben
#:    fest (STREIFEN_ENDEN).
#: 14 (1.54): Kerben des Aussenrands beschnittener Raster mit halbem Ring
#:    (step2.clip.KERBEN).
#: 15 (1.56): lange schmale freie Ebenen als Streifen (step2.streifen.LANG).
#: 16 (1.57): auch schmale gewoelbte Baender, Sprossen quer (streifen.LANG_GEWOELBT, LEITER).
#: 17 (1.58): lange ebene Streifen mit zwei Reihen ueber eine Mittellinie,
#:    gestufte Sprossen an den Enden (streifen.MITTELLINIE, SPROSSEN).
#: 18 (1.65): Kugelkappen und Kugelecken als Quad-Felder (step2.kappe),
#:    Kreise der Kappen grob.
#: 19 (1.66.2): fast gerade "Kreise" (gemessene B-Splines) als Trimmkanten
#:    getrimmter Zylinder und Kegel (step2.trim.FAST_GERADE), Mantelstuecke
#:    so fein wie Teilkreise (trim.TEIL_MANTEL).
#: 20 (1.66.4): im SubD-Modus mindestens 12 Segmente je Vollkreis
#:    (SUBD_MIN_SEGMENTS).
GRID_REV = 21

#: Eine B-Spline-Kante gegenueber einem Kreis (vierseitige Flaeche), die
#: hoechstens KREIS_TOLERANZ * Deflection (und 1e-4 des Radius) von einem
#: Kreis abweicht, gilt als Kreis (`_measure`, `premesh`).
KREIS_TOLERANZ = 0.2

#: Schmale ebene Streifen zwischen Rasterflaechen selbst vernetzen
#: (step2.streifen, ab 1.47.2).
STREIFEN = True

#: Getrimmte Zylinder und Kegel (step2.trim) mit vernetzen. Zum Vergleich
#: abschaltbar; die Rechteck-Raster aus 1.44 bleiben davon unberuehrt.
TRIM = True
#: Flaechenarten, die BRepMesh vernetzt und an die eine getrimmte Flaeche
#: trotzdem grenzen darf (ausser anderen Rasterflaechen). Begruendung und
#: Messung bei der Pruefung in `premesh`. None: keine Einschraenkung.
TRIM_NEIGHBOURS = ("Plane",)
#: Ab 1.47.4: Ein gewoelbter Nachbar ohne Raster, der hoechstens so gross
#: ist (Anteil an der Flaeche), haelt eine beschnittene Flaeche nicht auf
#: (siehe `premesh`). 0 schaltet das ab. GEMESSEN (Kundenteil Kundenmodell
#: Teil, 10.10.2026): Zwei B-Spline-Flaechen mit Pol (je 26 mm2)
#: hielten die vier groessten Flaechen auf (2 x 5 465, 2 x 2 468 mm2); die
#: blieben bei BRepMesh, 44 bis 46 % der inneren Knoten ohne vier Polygone.
#: Mit der Regel: Raster, 5 %, keine Flaeche abgenommen. Testmodell B
#: eine Flaeche mehr abgenommen (29 -> 30), Testmodell E keine.
NACHBAR_KLEIN = 0.05
#: Vierseitige Flaechen jeder Art ausser Ebenen (step2.patch, ab 1.46).
#: Zum Vergleich abschaltbar (`--no-patch`).
PATCH = True
#: Ab 1.47.4: vierseitige Flaechen, deren Seiten sich nicht abstimmen
#: lassen, als beschnittenes Raster statt mit BRepMesh (`premesh`).
PATCH_ZU_CLIP = True
#: Uebrige gewoelbte Flaechen als beschnittenes Raster (step2.clip, ab
#: 1.47). Zum Vergleich abschaltbar (`--no-clip`).
CLIP = True
#: Ab 1.50 (nur mit Ebenen, mode "quads"): gewoelbte Flaechen mit Loch
#: (Fenster, Ausschnitt), die kein Rechteck-Raster, keine getrimmte und keine
#: vierseitige Flaeche sind, vor den beschnittenen Rastern als Ebene in ihrer
#: Abwicklung (step2.ebene.candidate_gewoelbt): Reihen parallel zu Rand und
#: Loch statt eines UV-Rasters, das der Rand zerschneidet. Rueckmeldung
#: (12.10.2026, Kuppel von Teil, gruene Linien). Scheitert so eine
#: Flaeche spaeter, geht es einmal von vorn, sie wird wieder beschnittenes
#: Raster (`premesh`). Nicht fuer Zylinder und Kegel: Die Ebenen-Verfahren
#: teilen in beide Richtungen gleich fein (Groesse nach der Kruemmung um die
#: Achse), das Raster laengs der Achse nur nach dem Rand. GEMESSEN
#: (Testmodell E, 12.10.2026): fuenf Zylinderbaender mit Loch je 24 Polygone /
#: 6 Dreiecke -> 104 / 0 mit 28 Polen, die Nachbarn doppelt so fein.
GEWOELBT_LOCH = True
#: Ab 1.50: gewoelbte Flaechen, die sonst kein Verfahren nimmt (bisher
#: BRepMesh), ebenso. Aus: An der Kundenmodell und an Testmodell E wurde so keine
#: Flaeche eine gewoelbte Ebene -- ungemessen, also nicht eingeschaltet.
GEWOELBT_REST = False
#: Ab 1.50: kurze gerade Enden schmaler ebener Streifen (step2.streifen)
#: bekommen von den Ebenen daneben keine Zwischenpunkte.
STREIFEN_ENDEN = True

#: BRepMesh uebergibt dem Kantenabtaster den halben Winkel und die halbe
#: Deflection (gemessen, siehe step2.weld). Derselbe Faktor hier, damit das
#: Raster so fein ist wie das bisherige Netz und nicht groeber.
EDGE_FACTOR = 0.5

#: Kreise an gegenueberliegenden Raendern werden nur gekoppelt, wenn ihre
#: Segmentzahlen hoechstens um diesen Faktor auseinanderliegen. Darueber
#: (flacher Kegel mit sehr verschiedenen Radien) waere die Kopplung teuer;
#: die Flaeche gleicht dann mit Dreiecken aus.
COUPLE_MAX_RATIO = 2.0

#: Kreise, die ueber eine Rasterflaeche gekoppelt sind und um dieselbe
#: Achse laufen, bekommen ihre Punkte auf DENSELBEN Winkeln -- nicht jeder
#: fuer sich gleichmaessig zwischen seinen Enden. GEMESSEN (Testmodell D,
#: 10.10.2026): Ist der Kreis an einem Ende einer Bohrung in zwei
#: Boegen geteilt und am anderen nicht, lagen die Punkte sonst um einen
#: Bruchteil versetzt, und aus 64 Quads wurden 1 Quad und 127 Dreiecke.
#: Kantenenden, die enger als SNAP mal die Teilung beieinander liegen,
#: gelten als eine Stelle; ein gemeinsamer Punkt, der einem eigenen
#: Kantenende naeher kommt als KEEP_OFF mal die Teilung, entfaellt.
SNAP = 0.15
KEEP_OFF = 0.25
#: "Dieselbe Achse" mit Luft. GEMESSEN (Testmodell D, 10.10.2026): Die Kreise
#: an beiden Enden EINER Bohrung (R = 4, 34 mm lang) haben Achsen, die um
#: 4 Millionstel Radiant gegeneinander geneigt und um 0,03 Tausendstel
#: Millimeter versetzt sind; ihre Enden treffen sich auf 0,0005 rad genau.
#: Ein zu Unrecht als gleich erkanntes Achsenpaar schadet nicht -- jeder
#: Punkt liegt trotzdem exakt auf seinem eigenen Kreis.
AXIS_ANGLE = 1e-4           # rad
AXIS_OFFSET = 1e-3          # Anteil des Radius
#: Ein Abschnitt darf um diesen Bruchteil EINES Segments zu lang sein,
#: bevor er ein Segment mehr bekommt (sonst macht ein um 0,00002 rad
#: versetztes Kantenende aus 32 Segmenten 33).
SEGMENT_SLACK = 0.05
#: Liegen die Punkte zweier gegenueberliegender Ketten so nah uebereinander
#: (Anteil der Teilung), gelten sie als gleich: ein leicht schiefes Quad
#: statt zweier Dreiecke.
SKEW = 0.3

#: Kantenenden, die in (u, v) hoechstens ENDE_UV der Spanne und im Raum
#: hoechstens ENDE_3D * Deflection auseinander liegen, sind eine Ecke
#: (siehe `_build`). Die Naht eines ganzen Zylinders liegt eine volle
#: Spanne entfernt und bleibt getrennt. GEMESSEN (Kundenmodell, 10.10.2026): Die
#: 3D-Kurven von Gerade und Kreis enden dort bis 0,00072 mm auseinander,
#: in (u, v) hoechstens 2,2e-6 rad.
ENDE_UV = 1e-3
ENDE_3D = 0.1

MIN_SEGMENTS = 8
TWO_PI = 2.0 * math.pi
#: Ab 1.66.4: im SubD-Modus (SUBD_DEFL gesetzt) mindestens so viele
#: Segmente je Vollkreis (vorher 8). GEMESSEN (Kundenmodell, 24.10.2026,
#: Einstellungen aus der Rueckmeldung, gegen 8): Proto 0 > 3 Grad 474 -> 360 mm2 (+5,8 %
#: Polygone), Proto 7 392 -> 328 (+0,7 %), Proto 8 133 -> 105 (+7,6 %),
#: Proto 13 37 -> 35 (-2,6 %) -- kleine Bohrungen, Zylinder und Kegel mit
#: 45-Grad-Spalten wichen an den Enden ihrer Spalten bis 6 Grad ab. Die
#: Symmetrie der Kundenmodell bleibt (gespiegelte Paare 105 -> 103); an
#: tests/test_symmetrie (Prisma mit geteilter Kante) faellt sie zurueck.
SUBD_MIN_SEGMENTS = 12


def _min_seg() -> int:
    return max(MIN_SEGMENTS, SUBD_MIN_SEGMENTS) if SUBD_DEFL else MIN_SEGMENTS

#: Ab 1.48.0 h: Kreise im SubD-Modus nach der Grenzkurve statt nach der
#: Sehne. Catmull-Clark macht aus einem n-Eck eine kubische B-Spline; legt
#: die Rueckrechnung (step2.subd.anpassen) die Grenzpunkte auf den Kreis,
#: weicht die Kurve dazwischen um hoechstens etwa SUBD_C / n^4 des Radius ab
#: (gerechnet: n = 8 -> 0,115 %, 12 -> 0,021 %, 16 -> 0,0064 %). So baut es
#: auch ein Modeller (gesehen an einem Profi-Modell: Bohrungen
#: 6, Loecher in Platten 8, Ventile 12-16 Segmente). Gesetzt nur waehrend
#: einer SubD-Vernetzung (step2.obj._mesh_checked): die Toleranz der Stufe
#: (mm), sonst None. Dann zaehlt der Winkel nicht -- die Grenzflaeche ist
#: glatt, egal wie grob das Kontrollnetz ist.
SUBD_DEFL = None
#: Ein- und ausschalten (zum Vergleich).
SUBD_KREIS = True
#: Nur an Kanten von Ebenen, Zylindern und Kegeln (siehe `_premesh`).
SUBD_NUR_EINFACH = True
#: Anteil der Toleranz, den die Kreisform verbrauchen darf.
SUBD_ANTEIL = 0.5
SUBD_C = 4.8
#: Ab 1.48.1: Teilkreise (Rundungen, Fensterecken, Langlochenden) im
#: SubD-Modus nach der Grenzflaeche statt nach dem Winkel der Stufe -- nur
#: an Kanten zwischen Ebenen, Zylindern und Kegeln (doppelt gekruemmte
#: Flaechen siehe oben). Ein Bogen, der tangential in eine Ebene laeuft,
#: weicht dort um etwa SUBD_TEIL_C x R x Winkel^2 ab (Kruemmungssprung,
#: den die B-Spline glaettet). GEMESSEN: Gehaeuse, Viertelzylinder R3 mit 2
#: Segmenten (45 Grad) 0,070 mm -> C = 0,038 (11.10.2026). Rueckmeldung
#: (11.10.2026): "warum machst du an den kanten der cutouts so dichte
#: geometrie? Da wuerde doch viel weniger reichen" -- vorher galt der
#: Winkel der Stufe (11,5 Grad): Fensterecke R2 8 Segmente, Langlochende
#: R2,5 16 Segmente, die die Ebenen daneben in Faechern abbauen mussten.
#: Je Viertelkreis eine gerade Zahl (Vielfache von 8 je Vollkreis): ein
#: Knoten in der Bogenmitte, dort setzen die Linien der Ebenen an. Mit den
#: Stuetzpunkten an den Geraden (STUETZ_TANGENTE) reicht C = 0,02.
#: GEMESSEN (SubD 0,05, 11.10.2026; Polygone / groesste Abweichung mm):
#:   C       Bogenplatte   Kappe        Ringband     Testmodell G
#:   0,04    1503 / 0,063  1064 / 0,015 1793 / 0,027  910 / 0,012
#:   0,02    1442 / 0,069   933 / 0,025 1226 / 0,045  805 / 0,021
#:   0,01    1233 / 0,092   597 / 0,053 1116 / 0,125  805 / 0,021
SUBD_TEIL = True
SUBD_TEIL_C = 0.02
#: Nur Boegen ab dieser Spanne (Grad): Viertel- und Halbkreise an Fenstern,
#: Langloechern und Rundungen. Kurze Boegen (z. B. Kreisabschnitt an einer
#: Sehne) bleiben beim Winkel der Stufe -- GEMESSEN (Lochscheibe, 11.10.2026):
#: kleine Ebenen aus Sehne und 60-Grad-Bogen bekamen sonst ungleiche Seiten,
#: 285 Dreiecke mehr.
SUBD_TEIL_SPANNE = 80.0
#: Ab 1.48.1: nur an schlichten Zylindern und Kegeln (hoechstens vier
#: Kanten, siehe `teil_ok`), nicht an beschnittenen. GEMESSEN (Lochscheibe,
#: 11.10.2026; Polygone / Dreiecke): ohne die Regel 28 336 / 1 132, mit
#: 29 913 / 1 074; nur Zylinder (auch keine schlichten Kegel) 30 101 / 1 122.
SUBD_TEIL_SCHLICHT = True
#: Ab 1.48.2: B-Spline-, Extrusions- und Drehflaechen, die bis 0,1 x
#: Toleranz ein Zylinder oder Kegel sind (`_bspline_form`, aus Stichproben),
#: zaehlen fuer die Teilkreise wie echte -- wenn sie als vierseitige Flaeche
#: (step2.patch) vernetzt werden. Viele STEP-Exporte schreiben Rundungen
#: und Schlitzenden so. GEMESSEN (Kundenteil Kundenmodell, 12.10.2026):
#: Schlitzende R2 als B-Spline mit 8 statt 2 Abschnitten je Viertelkreis,
#: kleine Eckrundung R1,1 mit 7 Abschnitten auf 1,5 mm -- die Rippen daneben
#: bauten die Dichte in Faechern ab.
SUBD_TEIL_BSPLINE = True
#: Versuch: alle Teilkreise im SubD-Modus grob (auch an Tori, B-Spline-
#: Rundungen um Ecken), wenn alle Flaechen an der Kante strukturiert
#: vernetzt werden; ab dieser Spanne (Grad).
SUBD_TEIL_BREIT = False
SUBD_TEIL_BREIT_SPANNE = 80.0


#: Stichproben je Richtung fuer `_bspline_form`.
FORM_PROBEN = 9


def _bspline_form(face, tol: float):
    """("zyl", r, Achspunkt, Richtung, "bspline") oder ("kegel", Winkel,
    Spitze, Richtung, "bspline"), wenn die Flaeche bis `tol` (mm) ein
    Zylinder oder Kegel ist, sonst None. Gemerkt je Form (step2.clip).

    Aus Stichproben (FORM_PROBEN x FORM_PROBEN Punkte mit Normalen), ohne
    die Erkennung von OCCT: GeomConvert_SurfToAnaSurf stuerzte unter OCP
    7.9.3 an Testmodell B-Flaechen ab (Speicherfehler, 1.46), und
    ShapeAnalysis_CanonicalRecognition rechnet mit ihr. Drehflaeche: Die
    Normalen schneiden die Achse; ihr Winkel zur Achse ist fest (Zylinder
    90 Grad). Achse = Richtung, zu der alle Normalen denselben Winkel haben
    (kleinster Eigenvektor der Streuung der Normalen), Achspunkt = Schnitt
    der Normalen quer zur Achse; dann Abstand zur Achse linear in der Hoehe
    (Kegel) oder fest (Zylinder), jede Stichprobe bis `tol`."""
    from .clip import _gemerkt_form

    def rechne():
        return _drehform(face, float(tol))
    try:
        return _gemerkt_form("bspline_form", face, (round(float(tol), 9),), rechne)
    except Exception:
        return None


def _drehform(face, tol: float):
    import numpy as np
    from .occ import cls
    Surf = cls("BRepAdaptor", "BRepAdaptor_Surface")
    gp_Pnt, gp_Vec = cls("gp", "gp_Pnt"), cls("gp", "gp_Vec")
    ad = Surf(face)
    u0, u1 = ad.FirstUParameter(), ad.LastUParameter()
    v0, v1 = ad.FirstVParameter(), ad.LastVParameter()
    n = FORM_PROBEN
    P, N = [], []
    for i in range(n):
        for j in range(n):
            u = u0 + (u1 - u0) * (i + 0.5) / n
            v = v0 + (v1 - v0) * (j + 0.5) / n
            p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
            ad.D1(u, v, p, du, dv)
            nv = du.Crossed(dv)
            m = nv.Magnitude()
            if m <= 1e-12:
                continue
            P.append((p.X(), p.Y(), p.Z()))
            N.append((nv.X() / m, nv.Y() / m, nv.Z() / m))
    if len(P) < 0.75 * n * n:
        return None
    P, N = np.array(P), np.array(N)
    groesse = float(np.ptp(P, axis=0).max())
    if groesse <= 10.0 * tol:
        return None
    # Achse: alle Normalen im selben Winkel zu ihr
    C = np.cov((N - N.mean(axis=0)).T)
    w, V = np.linalg.eigh(C)
    a = V[:, 0]
    if w[1] <= 1e-8:                    # Normalen fast gleich: eben
        return None
    s_ = N @ a
    # Achspunkt: Schnitt der Normalen, quer zur Achse (kleinste Quadrate)
    e1 = np.cross(a, [1.0, 0.0, 0.0])
    if np.linalg.norm(e1) < 0.5:
        e1 = np.cross(a, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    p2 = np.stack([P @ e1, P @ e2], axis=1)
    n2 = np.stack([N @ e1, N @ e2], axis=1)
    ln = np.linalg.norm(n2, axis=1)
    gut = ln > 1e-6
    if gut.sum() < 0.75 * len(P):
        return None
    n2 = n2[gut] / ln[gut][:, None]
    q = np.stack([-n2[:, 1], n2[:, 0]], axis=1)         # quer zur Normale
    A = q
    b = (q * p2[gut]).sum(axis=1)
    c2, *_r = np.linalg.lstsq(A, b, rcond=None)
    c = c2[0] * e1 + c2[1] * e2
    d = P - c
    t = d @ a
    rho = np.linalg.norm(d - np.outer(t, a), axis=1)
    if abs(float(s_.mean())) <= 1e-6 + 0.0 * tol and float(np.ptp(rho)) <= 2 * tol:
        r = float(rho.mean())
        if np.abs(rho - r).max() > tol or r <= tol:
            return None
        return ("zyl", r, tuple(map(float, c)), tuple(map(float, a)), "bspline")
    # Kegel: rho = rho0 + k t
    M = np.stack([np.ones_like(t), t], axis=1)
    (r0, k), *_r = np.linalg.lstsq(M, rho, rcond=None)
    if np.abs(rho - (r0 + k * t)).max() > tol or abs(k) <= 1e-9:
        return None
    if k < 0:
        a, k, t = -a, -k, -t
        r0 = float(r0)
    spitze = c - (r0 / k) * a
    return ("kegel", float(math.atan(k)), tuple(map(float, spitze)),
            tuple(map(float, a)), "bspline")


def subd_teil_segments(radius: float, deflection: float) -> int:
    """Segmente je VOLLKREIS fuer einen Teilkreis (Bogen, der tangential in
    eine Ebene oder Wand laeuft) als SubD-Kontrollnetz: Winkel je Segment
    hoechstens sqrt(SUBD_ANTEIL * deflection / (SUBD_TEIL_C * R)),
    aufgerundet auf Vielfache von 8, mindestens MIN_SEGMENTS (SubD-Modus:
    SUBD_MIN_SEGMENTS)."""
    d = SUBD_ANTEIL * float(deflection)
    if radius <= 0.0 or d <= 0.0:
        return _min_seg()
    w = math.sqrt(d / (SUBD_TEIL_C * float(radius)))
    n = int(math.ceil(TWO_PI / w - 1e-9))
    return max(_min_seg(), 8 * int(math.ceil(n / 8.0)))


def subd_segments(radius: float, deflection: float) -> int:
    """Segmente fuer einen VOLLEN Kreis als SubD-Kontrollnetz: so wenige,
    dass die Grenzkurve hoechstens SUBD_ANTEIL * deflection vom Kreis
    abweicht, mindestens MIN_SEGMENTS (SubD-Modus: SUBD_MIN_SEGMENTS)."""
    d = SUBD_ANTEIL * float(deflection)
    if radius <= 0.0 or d <= 0.0:
        return _min_seg()
    n = (SUBD_C * float(radius) / d) ** 0.25
    return max(_min_seg(), int(math.ceil(n - 1e-9)))


#: Ab 1.48.2: Ein grober Kreis braucht Platz in einer Ebene, die AUSSEN an
#: ihm liegt (Bohrung, Ring um ein Rohr): Seine Kontrollpunkte liegen um
#: p = R (1 / c - 1) weiter aussen (c: Grenzpunkt eines regelmaessigen
#: n-Ecks). Liegt dort ein anderer Rand naeher als SUBD_PLATZ x p, bleibt
#: der Kreis fein -- ausser der andere Rand ist ein Kreis um dieselbe Achse
#: mit derselben groben Teilung (dann wird der Ring ein Streifen aus Quads,
#: der stimmt: Rohr R30/R29, beide 12 Segmente, 0,006 mm). Liegt die Ebene
#: innen (Deckel, Ring innerhalb), stoert der grobe Kreis nicht (Rohr R30,
#: Ring 2 mm, innen feiner Kreis oder Sechskant: 0,006 mm).
#: GEMESSEN (12.10.2026, Grenzflaeche, Abstand zur CAD-Form): Bohrung R10
#: (8 Segmente, p 1,08 mm) 1,25 mm von einer Plattenkante 0,075 mm, 1,5 mm
#: 0,012 mm; R40 (12 Segmente, p 1,87) 1,4 mm 0,059 mm, 1,7 mm 0,008 mm;
#: Lochscheibe, Rohr R 46,5 (p 2,2) in einem Ring von 1,9 mm: 0,49 mm. 0 = aus.
SUBD_PLATZ = 1.5


def subd_platz(radius: float, n: int) -> float:
    """Platz (mm), den ein grober Kreis mit n Segmenten je Vollkreis in
    einer Ebene aussen an ihm braucht (siehe SUBD_PLATZ)."""
    n = max(3, int(n))
    p = radius * (6.0 / (4.0 + 2.0 * math.cos(2.0 * math.pi / n)) - 1.0)
    return SUBD_PLATZ * p


def _platz_daten(flaechen0, PLANE, CIRCLE, LINE, Curve, as_edge,
                 defl) -> list:
    """Fuer SUBD_PLATZ, einmal je Form: je Kreiskante einer Ebene, die
    AUSSEN am Kreis liegt, die kleinsten Abstaende zu den anderen Raendern
    der Ebene (ohne die anschliessenden Kanten). Eintraege (Kante, Radius,
    Mitte, Achse, [(Kante j, Abstand, Gerade?, (Radius, Mitte, Achse) oder
    None)])."""
    import numpy as np
    from .occ import cls, const
    Klass = cls("BRepClass", "BRepClass_FaceClassifier")
    gp_Pnt = cls("gp", "gp_Pnt")
    IN = const("TopAbs", "TopAbs_IN", "TopAbs_State")
    zug_von: Dict[int, list] = {}           # Kante -> (Kante, Linienzug, Art)

    def _h(e):
        try:
            return hash(e)
        except TypeError:
            return e.HashCode(2147483647)

    def zug(e, c):
        for x, z in zug_von.get(_h(e), ()):
            if x.IsSame(e):
                return z
        a, b = c.FirstParameter(), c.LastParameter()
        typ = c.GetType()
        m = 1 if typ == LINE else 32
        Q = np.array([_xyz(c.Value(a + (b - a) * k / float(m))) for k in range(m + 1)])
        form = None
        if typ == CIRCLE:
            k_ = c.Circle()
            form = (k_.Radius(), np.array(_xyz(k_.Location())),
                    np.array(_xyz(k_.Axis().Direction())))
        z = (Q, typ == LINE, form, a, b)
        zug_von.setdefault(_h(e), []).append((e, z))
        return z

    def abstand(P, Q):
        """Kleinster Abstand zweier Linienzuege (Punkte gegen Strecken, in
        beide Richtungen)."""
        best = float("inf")
        for X, Y in ((P, Q), (Q, P)):
            if len(Y) < 2:
                d_ = np.linalg.norm(X[:, None, :] - Y[None], axis=-1)
                best = min(best, float(d_.min()))
                continue
            A, D = Y[:-1], Y[1:] - Y[:-1]
            dd = np.maximum((D * D).sum(axis=1), 1e-30)
            t_ = np.clip(((X[:, None, :] - A[None]) * D[None]).sum(-1) / dd, 0.0, 1.0)
            f_ = np.linalg.norm(X[:, None, :] - (A[None] + t_[..., None] * D[None]), axis=-1)
            best = min(best, float(f_.min()))
        return best
    out = []
    for art0, ad0, kanten0 in flaechen0:
        if art0 != PLANE or ad0 is None:
            continue
        eig = []
        for e in kanten0:
            if not any(e.IsSame(x) for x in eig):
                eig.append(e)
        if len(eig) < 2:
            continue
        kurven = []
        for e in eig:
            try:
                kurven.append(Curve(as_edge(e)))
            except Exception:
                kurven.append(None)
        kreise = [i for i, c in enumerate(kurven)
                  if c is not None and c.GetType() == CIRCLE]
        if not kreise:
            continue
        zuege = [zug(e, c) if c is not None else None for e, c in zip(eig, kurven)]
        flaeche = ad0.Face()
        for i in kreise:
            c = kurven[i]
            Q_i, _g, form_i, a, b = zuege[i]
            r, mitte, achse = form_i
            # liegt die Ebene aussen am Kreis? (Punkt neben der Bogenmitte)
            pm = np.array(_xyz(c.Value(0.5 * (a + b))))
            u = pm - mitte
            u = u - (u @ achse) * achse
            lu = float(np.linalg.norm(u))
            if lu <= 0.0:
                continue
            d_ = min(0.05, 0.01 * r)
            try:
                aussen = Klass(flaeche, gp_Pnt(*map(float, pm + d_ * u / lu)),
                               0.1 * d_).State() == IN
            except Exception:
                aussen = True
            if not aussen:
                continue
            zu = abs(abs(b - a) - TWO_PI) < 1e-6
            if zu:
                P = np.array([_xyz(c.Value(a + (b - a) * k / 64.0)) for k in range(65)])
            else:
                P = np.array([_xyz(c.Value(a + (b - a) * (0.1 + 0.8 * k / 31.0)))
                              for k in range(32)])
            enden = Q_i[[0, -1]]
            # mehr Platz braucht der Kreis nie (grobste Teilung)
            hoechstens = subd_platz(r, ladder(subd_segments(r, defl)))
            lo, hi = P.min(axis=0) - hoechstens, P.max(axis=0) + hoechstens
            liste = []
            for j, z in enumerate(zuege):
                if j == i or z is None:
                    continue
                Q_j, gerade, form_j, _a, _b = z
                # Kasten: weiter weg als der groesste Bedarf -> zaehlt nie
                # (Linienzug der Kurve plus 1 % ihrer Ausdehnung Luft)
                luft = 0.01 * float(np.ptp(Q_j, axis=0).max())
                if (Q_j.min(axis=0) - luft > hi).any() or \
                        (Q_j.max(axis=0) + luft < lo).any():
                    continue
                if not zu and min(float(np.linalg.norm(Q_j[0] - enden, axis=1).min()),
                                  float(np.linalg.norm(Q_j[-1] - enden, axis=1).min())) \
                        <= 1e-6 * max(1.0, r):
                    continue                    # schliesst an den Bogen an
                d = abstand(P, Q_j)
                if d < hoechstens:
                    liste.append((eig[j], d, gerade, form_j))
            out.append((eig[i], r, mitte, achse, liste))
    return out


def _eng_an_ebenen(daten, defl, ist_fein) -> list:
    """Kreiskanten ohne Platz fuer die grobe Teilung in einer Ebene, die
    aussen an ihnen liegt (SUBD_PLATZ, Daten aus `_platz_daten`): ein anderer
    Rand naeher als `subd_platz` -- ausser ein Kreis um dieselbe Achse mit
    derselben groben Teilung. `ist_fein`: Kante fein (dann zaehlt fuer sie
    die Teilung der Teilkreise)."""
    import numpy as np

    def zahl(r_, fein_):
        return subd_teil_segments(r_, defl) if fein_ \
            else ladder(subd_segments(r_, defl))
    out = []
    for e_i, r, mitte, achse, liste in daten:
        fein_i = bool(ist_fein(e_i))
        n = zahl(r, fein_i)
        braucht = subd_platz(r, n)
        for e_j, d, _gerade, form_j in liste:
            if d >= braucht:
                continue
            if form_j is not None and not fein_i and not ist_fein(e_j):
                rj, mj, aj_ = form_j
                if float(np.linalg.norm(mj - mitte)) <= 1e-6 * max(1.0, r) + 1e-4 \
                        and abs(abs(float(aj_ @ achse)) - 1.0) <= 1e-9 \
                        and zahl(rj, False) == n:
                    continue                    # Ring mit gleicher Teilung
            out.append(e_i)
            break
    return out


def _kreuz3(u, v):
    return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0])


# ------------------------------------------------------------ reine Rechnung
#: Versuch (1.52): im SubD-Modus ganz kleine Kreise und Boegen (der Winkel
#: der Stufe reicht fuer 8 je Vollkreis, Radius bis etwa 1,3 mm bei
#: Einstellungen aus der Rueckmeldung) mit 8 statt 16 je Vollkreis -- nur zwischen zwei
#: gewoelbten Flaechen (siehe `_premesh`, `record`). GEMESSEN (12.10.2026,
#: SubD wie in der Rueckmeldung): Testmodell E 183 613 -> 162 250 Polygone, cylinder_head
#: 25 796 -> 21 690 (Grenzflaeche dort genauer, hoechstens 1,65 -> 1,48 mm;
#: Motor-c 0,69 -> 0,35 mm); Kundenmodell 33 132 -> 31 266 -- aber an Proto 0
#: lagen zwei Ebenen neben groeber gewordenen Zylindern 0,51 statt 0,26 mm
#: daneben (die groebere Teilung laeuft ueber die Zylinder bis an die
#: Ebene), darum vorerst aus.
SUBD_KLEIN = False


def segments_needed(radius: float, deflection: float, angle: float,
                    subd: bool = False, klein: bool = False) -> int:
    """Segmente fuer einen VOLLEN Kreis, wie BRepMesh sie waehlen wuerde.
    Mit `subd` im SubD-Modus (SUBD_DEFL gesetzt) nach `subd_segments`; mit
    `klein` (ab 1.52, SUBD_KLEIN) ganz kleine Kreise im SubD-Modus mit 8."""
    if subd and SUBD_KREIS and SUBD_DEFL:
        return subd_segments(radius, SUBD_DEFL)
    d = EDGE_FACTOR * float(deflection)
    klein = bool(klein and SUBD_DEFL)
    a = (1.0 if klein else EDGE_FACTOR) * float(angle)
    step = a
    if radius > 0.0 and d < radius:
        step = min(a, 2.0 * math.acos(1.0 - d / radius))
    if step <= 0.0:
        return _min_seg()
    n = max(_min_seg(), int(math.ceil(TWO_PI / step - 1e-9)))
    if klein:
        # nur die ganz kleinen: reicht der Winkel der Stufe fuer das
        # Minimum (8 je Vollkreis, 2 je Viertel), gilt das; sonst wie bisher
        if n > _min_seg():
            step = min(EDGE_FACTOR * float(angle), step)
            n = max(_min_seg(), int(math.ceil(TWO_PI / step - 1e-9)))
    return n


def ladder(n: int) -> int:
    """Rundet auf die Leiter auf: Vielfache von 4 bis 32, von 8 bis 64, von
    16 bis 128 und so fort. Kostet hoechstens ein Viertel mehr Segmente,
    macht aehnliche Radien gleich und legt Punkte auf die Viertelkreise."""
    n = max(_min_seg(), int(n))
    step, limit = 4, 32
    while n > limit:
        step, limit = step * 2, limit * 2
    return int(math.ceil(n / float(step))) * step


def arc_segments(n_full: int, span: float) -> int:
    """Segmente fuer einen Bogen der Spanne `span` (rad) bei `n_full` je
    Vollkreis."""
    return max(1, int(math.ceil(n_full * abs(span) / TWO_PI - 1e-9)))


def arc_targets(arcs: Sequence[Tuple[float, float]],
                n_full: int) -> List[List[float]]:
    """Gemeinsame Teilung fuer Boegen um dieselbe Achse.

    `arcs`: je Bogen (Anfangswinkel, Spanne) im selben Bezug, Spanne > 0.
    Rueckgabe: je Bogen die Winkel seiner INNEREN Punkte, gemessen ab
    seinem Anfang, aufsteigend.

    Alle Kantenenden zusammen teilen den Vollkreis in Abschnitte; jeder
    Abschnitt wird gleichmaessig geteilt. Weil jeder Bogen an solchen
    Stellen beginnt und endet, liegen die Punkte aller Boegen auf denselben
    Winkeln. Haben alle Boegen dieselben Enden, ist das Ergebnis die
    gleichmaessige Teilung.
    """
    delta = TWO_PI / float(n_full)
    snap = SNAP * delta
    enden = sorted(x % TWO_PI for lo, span in arcs for x in (lo, lo + span))
    stellen: List[float] = []
    for x in enden:
        if stellen and x - stellen[-1] <= snap:
            continue
        stellen.append(x)
    if len(stellen) > 1 and stellen[0] + TWO_PI - stellen[-1] <= snap:
        stellen.pop()
    raster: List[float] = []
    for i, x in enumerate(stellen):
        folgt = stellen[i + 1] if i + 1 < len(stellen) else stellen[0] + TWO_PI
        n = max(1, int(math.ceil((folgt - x) / delta - SEGMENT_SLACK)))
        raster.extend(x + (folgt - x) * j / float(n) for j in range(n))
    rand = KEEP_OFF * delta
    out = []
    for lo, span in arcs:
        out.append(sorted(o for o in ((g - lo) % TWO_PI for g in raster)
                          if rand < o < span - rand))
    return out


def tensor_loops(nu: int, nv: int) -> List[Tuple[int, int, int, int]]:
    """Quads eines Rasters mit (nu+1) x (nv+1) Knoten, Knoten (i, j) hat die
    Nummer j * (nu + 1) + i. Umlauf gegen den Uhrzeigersinn in (u, v)."""
    w = nu + 1
    return [(j * w + i, j * w + i + 1, (j + 1) * w + i + 1, (j + 1) * w + i)
            for j in range(nv) for i in range(nu)]


def bridge_loops(bottom: Sequence[Tuple[float, int]],
                 top: Sequence[Tuple[float, int]],
                 eps: float = 1e-9) -> List[Tuple[int, ...]]:
    """Eine Reihe zwischen zwei Ketten mit verschiedenen Punktzahlen.

    `bottom`, `top`: (u, Knoten), nach u aufsteigend, gleiche Enden. Wo
    die u-Werte uebereinstimmen, entsteht ein Quad, sonst ein Dreieck.
    """
    out: List[Tuple[int, ...]] = []
    i = j = 0
    nb, nt = len(bottom), len(top)
    while i < nb - 1 or j < nt - 1:
        if i < nb - 1 and j < nt - 1 and \
                abs(bottom[i + 1][0] - top[j + 1][0]) <= eps:
            out.append((bottom[i][1], bottom[i + 1][1],
                        top[j + 1][1], top[j][1]))
            i += 1
            j += 1
        elif j >= nt - 1 or (i < nb - 1
                             and bottom[i + 1][0] < top[j + 1][0]):
            out.append((bottom[i][1], bottom[i + 1][1], top[j][1]))
            i += 1
        else:
            out.append((bottom[i][1], top[j + 1][1], top[j][1]))
            j += 1
    return out


def fan(loop: Sequence[int]) -> List[Tuple[int, int, int]]:
    """Dreiecke eines konvexen Polygons."""
    return [(loop[0], loop[k], loop[k + 1]) for k in range(1, len(loop) - 1)]


class _Groups:
    def __init__(self) -> None:
        self.parent: List[int] = []

    def new(self) -> int:
        self.parent.append(len(self.parent))
        return len(self.parent) - 1

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def _ohne_lage(shape) -> int:
    """Schluessel einer Form ohne ihre Lage (gleich fuer IsPartner)."""
    from .occ import cls
    s0 = shape.Located(cls("TopLoc", "TopLoc_Location")())
    try:
        return hash(s0)
    except TypeError:
        return s0.HashCode(2147483647)


def _key(u: float, v: float) -> Tuple[float, float]:
    return (round(u, 8), round(v, 7))


# ------------------------------------------------------------------ der Plan
class Plan:
    """Was `premesh` abgelegt hat: je Rasterflaeche ihre Polygone."""

    def __init__(self) -> None:
        # (Flaeche, Knoten, Dreiecke, Schleifen, Schleifen je Modus)
        self.entries: List[tuple] = []
        self.stats = {"candidates": 0, "structured": 0, "skipped": 0,
                      "dropped": 0, "quads": 0, "triangles": 0,
                      "trim_candidates": 0, "trimmed": 0, "ngons": 0,
                      "patch_candidates": 0, "patched": 0,
                      "clip_candidates": 0, "clipped": 0}

    def finde(self, face) -> Optional[int]:
        """Nummer des Eintrags einer Flaeche (IsPartner) oder None. Ueber
        einen Index (Schluessel: Flaeche ohne Lage, also ihre TShape).
        GEMESSEN (Kundenteil, 10.10.2026): Die lineare Suche kostete mit
        584 Rasterflaechen bei 1 069 Flaechen 1,5 Millionen IsPartner-
        Aufrufe (2 s)."""
        n = len(self.entries)
        if getattr(self, "_index_n", -1) != n:
            index: Dict[int, List[int]] = {}
            for i, e in enumerate(self.entries):
                index.setdefault(_ohne_lage(e[0]), []).append(i)
            self._index, self._index_n = index, n
        for i in self._index.get(_ohne_lage(face), ()):
            if self.entries[i][0].IsPartner(face):
                return i
        return None

    def loops_for(self, face, tri, mode=None):
        """Schleifen einer Flaeche (Knotennummern ab 0, Umlauf wie die
        Dreiecke von OCC) -- oder None, wenn die Flaeche kein Raster hat
        oder BRepMesh unser Netz ersetzt hat. `mode` "quads": hoechstens
        vier Ecken (getrimmte Flaechen haben dafuer eigene Schleifen)."""
        i = self.finde(face)
        if i is None:
            return None
        f, n_nodes, n_tris, loops, je_modus = self.entries[i]
        if tri.NbNodes() == n_nodes and tri.NbTriangles() == n_tris:
            if str(mode).lower() == "quads" and je_modus.get("quads"):
                return je_modus["quads"]
            return loops
        return None


#: Ab 1.50: Eine gewoelbte Flaeche mit Loch bleibt beschnittenes Raster
#: (step2.clip), wenn ihr Umriss zu mindestens diesem Anteil laengs der
#: UV-Linien laeuft (`ebene.ausrichtung`) und es fuer ihre Abwicklung kein
#: Raster-Layout gibt (sie wuerde frei vernetzt). Dann folgt das Raster
#: schon den Kanten, das freie Netz nicht. GEMESSEN (Kundenmodell, 12.10.2026):
#: Kamm Teil (Proto 7, Flaechen 88/529, Umriss 0,93 laengs): Raster mit
#: geraden Reihen, 45 Dreiecke an den Fingern -- frei 6 Dreiecke, aber
#: unruhig, Rosetten an den Fingern; Kuppel (Proto 8, Flaechen 18/137: 0,44,
#: 158/160: 0,71, Fluss-Layout): als Ebene 194 -> 12 Dreiecke, Reihen am
#: Rand; Torus 389 (1,0, Ring-Layout) 16 / 8 -> 28 / 0.
GEWOELBT_AUSRICHTUNG = 0.85


def _gewoelbt_lohnt(k) -> bool:
    """Gewoelbte Ebene statt beschnittenem Raster? (GEWOELBT_AUSRICHTUNG)"""
    aus = k.get("ausrichtung")
    if not aus or aus[0] < GEWOELBT_AUSRICHTUNG:
        return True
    from . import ebene_raster as _er
    gruende, fest_ids = dict(_er.GRUENDE), _er._FEST_IDS
    _er._FEST_IDS = set()                   # noch keine Kante ist geteilt
    try:
        return _er.layout(k) is not None
    except Exception:
        return False
    finally:
        _er.GRUENDE.clear()
        _er.GRUENDE.update(gruende)
        _er._FEST_IDS = fest_ids


# --------------------------------------------------------------- mit Kernel
def _mit_loch(face) -> bool:
    """Mehr als ein Rand (Loch, Fenster)?"""
    from .occ import cls, const
    WIRE = const("TopAbs", "TopAbs_WIRE", "TopAbs_ShapeEnum")
    ex = cls("TopExp", "TopExp_Explorer")(face, WIRE)
    n = 0
    while ex.More():
        n += 1
        if n > 1:
            return True
        ex.Next()
    return False


class _Neustart(Exception):
    """`_premesh` noch einmal, ohne diese Flaechen als vierseitige (art
    "patch") bzw. als gewoelbte Ebenen (art "gewoelbt", ab 1.50)."""

    def __init__(self, flaechen, art="patch"):
        Exception.__init__(self, "Neustart")
        self.flaechen = flaechen
        self.art = art


def premesh(shape, deflection: float, angle: float,
            mode: Optional[str] = None, fein=(), vorgabe=None) -> Optional[Plan]:
    """Legt auf alle geeigneten Flaechen von `shape` ein Raster.

    Vor `BRepMesh_IncrementalMesh` aufrufen, auf einer bereinigten Form.
    Rueckgabe: der Plan fuer `step2.weld.welded` -- oder None, wenn nichts
    abgelegt wurde.

    Ab 1.47.4: Scheitern vierseitige Flaechen schon beim Abstimmen der
    Seiten (`patch.prepare`), geht es einmal von vorn, und diese Flaechen
    werden beschnittene Raster (siehe PATCH_ZU_CLIP). Bis dahin ist an der
    Form nichts geaendert.

    `mode` (ab 1.48): mit "quads" werden auch Ebenen selbst vernetzt
    (step2.ebene); sonst bleiben sie bei BRepMesh und step2.polys.

    `fein` (ab 1.48.2): Kanten, die im SubD-Modus nicht grob geteilt werden
    duerfen (siehe GROB_NUR_RASTER, step2.obj.tessellate).

    `vorgabe` (ab 1.51, step2.symmetrie.Vorgabe): vorgegebene Flaechen mit
    fertigem Netz; ihre Kanten haben eine feste Teilung, nach der sich alle
    anderen Flaechen richten (zweiter Lauf beim symmetrischen Vernetzen).
    """
    from . import clip as _clip
    ohne: list = []
    ohne_g: list = []
    _clip._MEMO = {}
    try:
        for _versuch in range(3):
            try:
                plan = _premesh(shape, deflection, angle, ohne,
                                neustart=not ohne, mode=mode, fein=fein,
                                ohne_gewoelbt=ohne_g,
                                neustart_gewoelbt=not ohne_g,
                                vorgabe=vorgabe)
            except _Neustart as n:
                if n.art == "gewoelbt":
                    ohne_g = list(n.flaechen)
                else:
                    ohne = list(n.flaechen)
                continue
            if plan is not None and ohne:
                plan.stats["patch_zu_clip"] = len(ohne)
            if plan is not None and ohne_g:
                plan.stats["gewoelbt_zu_clip"] = len(ohne_g)
            return plan
        return None
    finally:
        _clip._MEMO = None


def _premesh(shape, deflection: float, angle: float, ohne_patch=(),
             neustart: bool = False, mode: Optional[str] = None, fein=(),
             ohne_gewoelbt=(), neustart_gewoelbt: bool = False,
             vorgabe=None) -> Optional[Plan]:
    from .occ import cls, const, static

    TopExp_Explorer = cls("TopExp", "TopExp_Explorer")
    as_face = static("TopoDS", "TopoDS", "Face")
    as_edge = static("TopoDS", "TopoDS", "Edge")
    degenerated = static("BRep", "BRep_Tool", "Degenerated")
    is_closed = static("BRep", "BRep_Tool", "IsClosed")
    triangulation_of = static("BRep", "BRep_Tool", "Triangulation")
    BRepAdaptor_Surface = cls("BRepAdaptor", "BRepAdaptor_Surface")
    BRepAdaptor_Curve = cls("BRepAdaptor", "BRepAdaptor_Curve")
    BRepAdaptor_Curve2d = cls("BRepAdaptor", "BRepAdaptor_Curve2d")
    TopLoc_Location = cls("TopLoc", "TopLoc_Location")
    Poly_Triangulation = cls("Poly", "Poly_Triangulation")
    Poly_Triangle = cls("Poly", "Poly_Triangle")
    Poly_PolygonOnTriangulation = cls("Poly", "Poly_PolygonOnTriangulation")
    BRep_Builder = cls("BRep", "BRep_Builder")
    GProp_GProps = cls("GProp", "GProp_GProps")
    surface_props = static("BRepGProp", "BRepGProp", "SurfaceProperties")
    gp_Pnt2d = cls("gp", "gp_Pnt2d")
    FACE = const("TopAbs", "TopAbs_FACE", "TopAbs_ShapeEnum")
    EDGE = const("TopAbs", "TopAbs_EDGE", "TopAbs_ShapeEnum")
    WIRE = const("TopAbs", "TopAbs_WIRE", "TopAbs_ShapeEnum")
    FORWARD = const("TopAbs", "TopAbs_FORWARD", "TopAbs_Orientation")
    REVERSED = const("TopAbs", "TopAbs_REVERSED", "TopAbs_Orientation")
    CIRCLE = const("GeomAbs", "GeomAbs_Circle", "GeomAbs_CurveType")
    LINE = const("GeomAbs", "GeomAbs_Line", "GeomAbs_CurveType")
    CONE = const("GeomAbs", "GeomAbs_Cone", "GeomAbs_SurfaceType")
    ROUND = (const("GeomAbs", "GeomAbs_Cylinder", "GeomAbs_SurfaceType"),
             CONE,
             const("GeomAbs", "GeomAbs_Sphere", "GeomAbs_SurfaceType"),
             const("GeomAbs", "GeomAbs_Torus", "GeomAbs_SurfaceType"))

    plan = Plan()
    groups = _Groups()
    kanten: Dict[int, list] = {}            # Kante -> Datensatz

    # 1.48.0 h: SubD-Kreise nur an Kanten, deren Flaechen hoechstens in EINER
    # Richtung gewoelbt sind (Ebene, Zylinder, Kegel). GEMESSEN (11.10.2026,
    # 0,05 mm, n = 8 je Vollkreis): Zylinder R10 0,017 mm, Platte mit
    # Bohrungen 0,009 mm -- aber Torus 20/5 0,31 mm, Kugel R10 0,10 mm,
    # verrundeter Quader 0,59 mm. Die Rueckrechnung legt nur die Grenzpunkte
    # quer zur Flaeche auf die Form; bei doppelter Kruemmung wandern sie
    # dabei in der Flaeche, und die grobe Flaeche dazwischen weicht ab.
    doppelt: Dict[int, list] = {}
    eng_l: list = []                        # Kreise ohne Platz (SUBD_PLATZ)
    kappe_kanten: list = []                 # Kreise von Kugelkappen (1.65)
    nach_kante: Dict[int, list] = {}
    faces0: Dict[int, list] = {}            # Flaeche -> Index in flaechen0
    einfach0: List[bool] = []
    rundum0: List[bool] = []
    flaechen0: list = []
    faces_l0: list = []                     # ab 1.52: Flaeche je Eintrag
    ANALYT0: list = []                      # ab 1.66.6: Ebene, Zylinder, Kegel

    def _h(e):
        try:
            return hash(e)
        except TypeError:
            return e.HashCode(2147483647)

    def _in(e, d) -> bool:
        return any(e.IsSame(x) for x in d.get(_h(e), ()))

    if SUBD_KREIS and SUBD_DEFL and SUBD_NUR_EINFACH:
        PLANE0 = const("GeomAbs", "GeomAbs_Plane", "GeomAbs_SurfaceType")
        flaechen0 = []                  # (Art, Adapter, Kanten)
        fx0 = TopExp_Explorer(shape, FACE)
        while fx0.More():
            f0 = as_face(fx0.Current())
            fx0.Next()
            try:
                ad0 = BRepAdaptor_Surface(f0)
                art0 = ad0.GetType()
            except Exception:
                ad0, art0 = None, None
            kanten0 = []
            ex0 = TopExp_Explorer(f0, EDGE)
            while ex0.More():
                kanten0.append(ex0.Current())
                ex0.Next()
            for e0 in kanten0:
                nach_kante.setdefault(_h(e0), []).append((e0, len(flaechen0)))
            flaechen0.append((art0, ad0, kanten0))
            faces_l0.append(f0)
            faces0.setdefault(_h(f0), []).append((f0, len(flaechen0) - 1))

        tol0 = 0.1 * float(SUBD_DEFL)
        for n_ in ("Plane", "Cylinder", "Cone"):
            try:
                ANALYT0.append(const("GeomAbs", "GeomAbs_" + n_, "GeomAbs_SurfaceType"))
            except Exception:
                pass
        FREI_ARTEN = []
        for n_ in ("BSplineSurface", "BezierSurface", "SurfaceOfExtrusion",
                   "SurfaceOfRevolution"):
            try:
                FREI_ARTEN.append(const("GeomAbs", "GeomAbs_" + n_, "GeomAbs_SurfaceType"))
            except Exception:
                pass

        def _form(art0, ad0):
            """("zyl", r, Achspunkt, Richtung) oder ("kegel", Winkel, Spitze,
            Richtung) oder None. Echte Zylinder und Kegel; ab 1.48.2 auch
            B-Spline-, Extrusions- und Drehflaechen, die bis tol0 ein Zylinder
            oder Kegel sind (5. Eintrag "bspline", siehe SUBD_TEIL_BSPLINE).
            Die zaehlen nur fuer Teilkreise an vierseitigen Flaechen
            (step2.patch), nicht fuer ganze Kreise: B-Spline-Zylinder
            (as1-oc-214) vernetzt dort die freie Vernetzung -- mit 4 Punkten
            je Halbkreis wurden daraus Dreiecksfaecher (1 608 Dreiecke,
            0,21 mm; gemessen 11.10.2026)."""
            try:
                if art0 == ROUND[0]:
                    c = ad0.Cylinder()
                    return ("zyl", c.Radius(), _xyz(c.Location()),
                            _xyz(c.Axis().Direction()))
                if art0 == CONE:
                    c = ad0.Cone()
                    return ("kegel", c.SemiAngle(), _xyz(c.Apex()),
                            _xyz(c.Axis().Direction()))
                if SUBD_TEIL and SUBD_TEIL_BSPLINE and art0 in FREI_ARTEN:
                    return _bspline_form(ad0.Face(), tol0)
            except Exception:
                return None
            return None

        formen0 = [_form(a0, d0) for a0, d0, _k in flaechen0]
        einfach0 = [a0 == PLANE0 or f0 is not None
                    for (a0, _d0, _k), f0 in zip(flaechen0, formen0)]
        rundum0 = []
        for i0, (_a0, _d0, kanten0) in enumerate(flaechen0):
            rundum0.append(all(einfach0[j] for e0 in kanten0
                               for x, j in nach_kante.get(_h(e0), ()) if x.IsSame(e0)))

        def _gleich(i, j) -> bool:
            """Zwei Zylinder (Kegel) derselben Form -- die Haelften einer
            Bohrung, wie viele STEP-Exporte sie schreiben."""
            f1, f2 = formen0[i], formen0[j]
            if f1 is None or f2 is None or f1[0] != f2[0]:
                return False
            d1, d2 = f1[3], f2[3]
            quer_ = _kreuz3(d1, d2)
            if math.sqrt(sum(x * x for x in quer_)) > 1e-5:
                return False
            if f1[0] == "zyl":
                if abs(f1[1] - f2[1]) > max(tol0, 1e-6 * f1[1]):
                    return False
                v_ = tuple(f2[2][k] - f1[2][k] for k in range(3))
                return math.sqrt(sum(x * x for x in _kreuz3(v_, d1))) <= tol0
            return abs(f1[1] - f2[1]) <= 1e-6 and math.sqrt(sum(
                (f1[2][k] - f2[2][k]) ** 2 for k in range(3))) <= tol0

        def _umlauf(e0, form) -> bool:
            """Laeuft die Kante um die Achse (konstante Hoehe), statt laengs?"""
            try:
                c = BRepAdaptor_Curve(as_edge(e0))
                ta, tb = c.FirstParameter(), c.LastParameter()
                hs = []
                for k in range(9):
                    p = _xyz(c.Value(ta + (tb - ta) * k / 8.0))
                    hs.append(sum((p[i] - form[2][i]) * form[3][i] for i in range(3)))
                return max(hs) - min(hs) <= tol0
            except Exception:
                return False

        # Zylinder und Kegel nur als ganzer Umlauf (Bohrung, Welle; auch
        # aus Haelften): jede Kante laengs der Achse ist eine Naht oder
        # grenzt an ein Stueck derselben Form. GEMESSEN (Gehaeuse,
        # 11.10.2026): Rundungen R3 als Viertelzylinder mit 2 Segmenten,
        # tangential an die Ebenen: 0,070 mm statt 0,007 mm.
        runde = []                      # Kanten guter Zylinder und Kegel
        from . import kappe as _kappe
        for i, (art0, ad0, kanten0) in enumerate(flaechen0):
            if art0 == PLANE0:
                continue
            # Ab 1.65: Kugelkappe mit einem Kreis (Kuppe, Noppe) -- grober
            # Kreis, innen eine Quad-Scheibe (step2.kappe)
            if _kappe.ist_kappe(art0, ad0, kanten0, ROUND[2], CIRCLE,
                                BRepAdaptor_Curve, as_edge):
                kappe_kanten.extend(kanten0)
                continue
            form = formen0[i]
            # B-Spline-Zylinder (erkannt) nicht fuer ganze Kreise (siehe _form)
            gut = form is not None and len(form) < 5
            if gut:
                for e0 in kanten0:
                    if _umlauf(e0, form):
                        continue
                    andere = [j for x, j in nach_kante.get(_h(e0), ())
                              if j != i and x.IsSame(e0)]
                    if any(not _gleich(i, j) for j in andere):
                        gut = False
                        break
            if gut:
                runde.append(kanten0)
                continue
            for e0 in kanten0:
                doppelt.setdefault(_h(e0), []).append(e0)
        # Ab 1.48.2: Kanten an Flaechen, die BRepMesh vernetzt hat (`fein`,
        # aus step2.obj.tessellate), sind fein -- samt ihrem Zylinder.
        for e0 in fein:
            if not _in(e0, doppelt):
                doppelt.setdefault(_h(e0), []).append(e0)
        # Ein Zylinder, der an einer Kante fein geteilt wird, wird es ganz
        # (sonst passen die Teilungen seiner beiden Raender nicht zueinander;
        # gemessen am Gehaeuse: Zapfen mit verrundetem Fuss, 122 statt 20
        # Dreiecke). Bis nichts mehr dazukommt. Ab 1.48.2 im Wechsel mit
        # den Kreisen ohne Platz in einer Ebene daneben (SUBD_PLATZ).
        from . import clip as _clip_m
        platz_daten = None
        for _runde_platz in range(4):
            neu0 = True
            while neu0:
                neu0 = False
                for kanten0 in runde:
                    if any(_in(e0, doppelt) for e0 in kanten0) and \
                            not all(_in(e0, doppelt) for e0 in kanten0):
                        for e0 in kanten0:
                            if not _in(e0, doppelt):
                                doppelt.setdefault(_h(e0), []).append(e0)
                        neu0 = True
            if SUBD_PLATZ <= 0:
                break
            try:
                if platz_daten is None:
                    # einmal je Form (auch ueber den zweiten Durchlauf von
                    # `premesh`, step2.clip._MEMO)
                    memo_ = getattr(_clip_m, "_MEMO", None)
                    platz_daten = memo_.get("platz") if memo_ is not None else None
                    if platz_daten is None:
                        platz_daten = _platz_daten(flaechen0, PLANE0, CIRCLE,
                                                   LINE, BRepAdaptor_Curve,
                                                   as_edge, float(SUBD_DEFL))
                        if memo_ is not None:
                            memo_["platz"] = platz_daten
                eng0 = _eng_an_ebenen(platz_daten, float(SUBD_DEFL),
                                      lambda e_: _in(e_, doppelt))
            except Exception:
                eng0 = []
            # Ein Zylinder oder Kegel an einer solchen Kante wird ganz fein
            # (auch beschnittene: sonst passen seine Teilkreise nicht mehr
            # zueinander; GEMESSEN am Kundenteil Teil, 12.10.2026: drei
            # getrimmte Zylinder fielen an BRepMesh)
            for e0 in list(eng0):
                for x, j in nach_kante.get(_h(e0), ()):
                    if x.IsSame(e0) and formen0[j] is not None:
                        for e1 in flaechen0[j][2]:
                            if not any(e1.IsSame(y) for y in eng0):
                                eng0.append(e1)
            dazu = False
            for e0 in eng0:
                if not any(e0.IsSame(x) for x in eng_l):
                    eng_l.append(e0)
                    dazu = True
                if not _in(e0, doppelt):
                    doppelt.setdefault(_h(e0), []).append(e0)
                    dazu = True
            plan.stats["subd_eng"] = len(eng_l)
            if not dazu:
                break

    fein_d: Dict[int, list] = {}
    for e0 in list(fein) + eng_l:
        fein_d.setdefault(_h(e0), []).append(e0)

    def subd_ok(edge, h) -> bool:
        return bool(SUBD_KREIS and SUBD_DEFL) and not _in(edge, doppelt) \
            and not _in(edge, fein_d)

    def _schlicht(j) -> bool:
        """Zylinder oder Kegel mit hoechstens vier Kanten (Viertel-,
        Halbzylinder, Bohrung, Fase) -- nicht beschnitten."""
        if not SUBD_TEIL_SCHLICHT:
            return True
        if formen0[j] is None:
            return False
        eigen = []
        for e0 in flaechen0[j][2]:
            if not any(e0.IsSame(x) for x in eigen):
                eigen.append(e0)
                if len(eigen) > 4:
                    return False
        return True

    def teil_ok(edge) -> bool:
        """Teilkreis nach der Grenzflaeche (SUBD_TEIL): an der Kante nur
        Ebenen und schlichte Zylinder und Kegel (`_schlicht`)."""
        if not (SUBD_TEIL and SUBD_KREIS and SUBD_DEFL and SUBD_NUR_EINFACH):
            return False
        if _in(edge, fein_d):
            return False
        fl = [j for x, j in nach_kante.get(_h(edge), ()) if x.IsSame(edge)]
        # die runden Flaechen an der Kante muessen ringsum nur einfache
        # Nachbarn haben -- sonst bekommt ihr anderes Ende den Winkel der
        # Stufe, die Teilungen beider Enden passen nicht mehr zusammen
        # (GEMESSEN Lochscheibe, 11.10.2026: Rundungen an Tori, 13 Dreiecke je
        # Flaeche statt Quads). Beschnittene Zylinder und Kegel vernetzen
        # step2.clip und step2.trim mit flachen Zellen; deren Pruefung
        # (1,5 x Toleranz) haelt der grobe Bogen nicht -- GEMESSEN
        # (Kundenteil Kundenmodell, 11.10.2026): Kegelring R58 mit 13 Kanten, 7,5
        # Grad je Segment, Zelle 0,19 mm neben der Flaeche, fiel an BRepMesh.
        return bool(fl) and all(einfach0[j] and (flaechen0[j][0] == PLANE0
                                                 or (rundum0[j] and _schlicht(j)))
                                for j in fl)

    def klein_ok(edge) -> bool:
        """Ab 1.52 (SUBD_KLEIN): ganz kleiner Kreis mit 8 Segmenten -- nur
        zwischen zwei gewoelbten Flaechen; an einer Ebene (tangential) weicht
        die Grenzflaeche der Ebene sonst sichtbar ab."""
        if not (SUBD_KLEIN and SUBD_DEFL and flaechen0):
            return False
        fl = [j for x, j in nach_kante.get(_h(edge), ()) if x.IsSame(edge)]
        return bool(fl) and all(flaechen0[j][0] != PLANE0 for j in fl)

    def record(edge):
        try:
            h = hash(edge)
        except TypeError:
            h = edge.HashCode(2147483647)
        eimer = kanten.setdefault(h, [])
        for rec in eimer:
            if rec["edge"].IsSame(edge):
                return rec
        c = BRepAdaptor_Curve(edge)
        typ = c.GetType()
        rec = {"edge": edge, "curve": c, "a": c.FirstParameter(),
               "b": c.LastParameter(), "kind": None, "min": 1,
               "table": None}
        if flaechen0 and ANALYT0:
            # ab 1.66.6: liegen an der Kante nur Ebenen, Zylinder, Kegel?
            # (step2.trim.TRIM_SUBD_SPALTE)
            fl_ = [j for x, j in nach_kante.get(_h(edge), ()) if x.IsSame(edge)]
            rec["nur_analytisch"] = bool(fl_) and all(flaechen0[j][0] in ANALYT0 for j in fl_)
        if typ == CIRCLE:
            kreis = c.Circle()
            rec["kind"] = "circle"
            rec["radius"] = kreis.Radius()
            rec["span"] = abs(rec["b"] - rec["a"])
            rec["center"] = _xyz(kreis.Location())
            rec["axis"] = _xyz(kreis.Axis().Direction())
        elif typ == LINE:
            rec["kind"] = "line"
        else:
            # Viele STEP-Exporte schreiben Kreise und Geraden als B-Spline.
            # Was zaehlt, ist die Form: gemessen statt nach dem Typ gefragt.
            _measure(rec)
        if rec["kind"] == "circle":
            rec["subd_grob"] = bool(SUBD_DEFL) and subd_ok(edge, h)
            if not subd_ok(edge, h) and teil_ok(edge) \
                    and rec["span"] >= math.radians(SUBD_TEIL_SPANNE):
                rec["subd_grob"] = True
                rec["need"] = ladder(subd_teil_segments(rec["radius"], SUBD_DEFL))
                # B-Spline-Zylinder an der Kante: nur wenn sie vierseitig
                # vernetzt werden (Pruefung nach den Kandidaten)
                bs = [j for x, j in nach_kante.get(_h(edge), ())
                      if x.IsSame(edge) and formen0[j] is not None and len(formen0[j]) >= 5]
                if bs:
                    rec["teil_bspline"] = sorted(set(bs))
            elif SUBD_TEIL_BREIT and SUBD_TEIL and SUBD_DEFL and not subd_ok(edge, h) \
                    and rec["span"] >= math.radians(SUBD_TEIL_BREIT_SPANNE):
                # Versuch (SUBD_TEIL_BREIT): alle Teilkreise grob, wenn beide
                # Flaechen strukturiert vernetzt werden (Pruefung nach den
                # Kandidaten, sonst Winkel der Stufe)
                rec["need"] = ladder(subd_teil_segments(rec["radius"], SUBD_DEFL))
                rec["teil_breit"] = True
                rec["subd_grob"] = True
            else:
                rec["need"] = ladder(segments_needed(rec["radius"], deflection,
                                                     angle, subd_ok(edge, h),
                                                     klein_ok(edge)))
                if rec["subd_grob"] and any(edge.IsSame(x) for x in kappe_kanten):
                    from . import kappe as _kappe_r
                    rec["need"] = max(rec["need"], ladder(_kappe_r.MIN_PUNKTE))
            rec["group"] = groups.new()
        if vorgabe is not None:
            # Ab 1.51: Kante einer vorgegebenen Flaeche -- feste Teilung
            vp = vorgabe.kante(edge)
            if vp is not None and len(vp) >= 2:
                vp = list(vp)
                if (vp[-1] - vp[0]) * (rec["b"] - rec["a"]) < 0.0:
                    vp.reverse()
                rec["vorgabe"] = vp
                rec["params"] = list(vp)
                rec["n"] = rec["min"] = len(vp) - 1
                if rec["kind"] == "circle":
                    nv = vorgabe.kreis_n(edge) if hasattr(vorgabe, "kreis_n") else None
                    rec["need"] = int(nv) if nv else max(1, int(round(
                        (len(vp) - 1) * TWO_PI / max(rec["span"], 1e-12))))
        eimer.append(rec)
        return rec

    def weich(edge) -> Optional[bool]:
        """Ab 1.52: Laufen die beiden Flaechen an der Kante tangential
        ineinander (Normalen an drei Stellen hoechstens
        weld.SMOOTH_ANGLE_DEG auseinander, wie die harten Kanten in
        step2.weld)? None: unbekannt (nicht im SubD-Modus, offene Kante,
        Naht). Einmal je Kante gerechnet (rec["weich"])."""
        rec = record(edge)
        if "weich" in rec:
            return rec["weich"]
        rec["weich"] = None
        if not flaechen0:
            return None
        fl = [j for x, j in nach_kante.get(_h(edge), ()) if x.IsSame(edge)]
        if len(fl) != 2 or fl[0] == fl[1]:
            return None
        if all(flaechen0[j][0] == PLANE0 for j in fl):
            # Ebene an Ebene: auch tangential (in einer Ebene) bleibt SubD
            # dort eben -- nichts zu schuetzen, gilt wie hart.
            rec["weich"] = False
            return False
        try:
            from .weld import SMOOTH_ANGLE_DEG
            gp_Pnt_ = cls("gp", "gp_Pnt")
            gp_Vec_ = cls("gp", "gp_Vec")
            grenze = math.cos(math.radians(SMOOTH_ANGLE_DEG))
            gesehen_ = 0
            for s_ in (0.2, 0.5, 0.8):
                ns = []
                for j in fl:
                    f_ = faces_l0[j]
                    ad_ = flaechen0[j][1]
                    c2_ = BRepAdaptor_Curve2d(edge, f_)
                    t_ = c2_.FirstParameter() + s_ * (c2_.LastParameter() - c2_.FirstParameter())
                    q_ = c2_.Value(t_)
                    P_, Su_, Sv_ = gp_Pnt_(), gp_Vec_(), gp_Vec_()
                    ad_.D1(q_.X(), q_.Y(), P_, Su_, Sv_)
                    n_ = Su_.Crossed(Sv_)
                    ln_ = n_.Magnitude()
                    if ln_ <= 1e-12:
                        break
                    sg_ = -1.0 if f_.Orientation() == REVERSED else 1.0
                    ns.append((sg_ * n_.X() / ln_, sg_ * n_.Y() / ln_, sg_ * n_.Z() / ln_))
                if len(ns) != 2:
                    continue
                gesehen_ += 1
                if ns[0][0] * ns[1][0] + ns[0][1] * ns[1][1] + ns[0][2] * ns[1][2] < grenze:
                    rec["weich"] = False
                    return False
            rec["weich"] = True if gesehen_ else None
        except Exception:
            rec["weich"] = None
        return rec["weich"]

    env = {"BRepAdaptor_Surface": BRepAdaptor_Surface,
           "BRepAdaptor_Curve2d": BRepAdaptor_Curve2d,
           "TopExp_Explorer": TopExp_Explorer, "as_edge": as_edge,
           "degenerated": degenerated, "record": record, "weich": weich,
           "ROUND": ROUND, "CONE": CONE, "EDGE": EDGE, "WIRE": WIRE,
           "FORWARD": FORWARD, "REVERSED": REVERSED, "CLIP": CLIP}

    # 1. Kandidaten: runde Flaeche, ein Rand, alle Kanten laengs u oder v.
    #    Ab 1.45 dazu Zylinder und Kegel mit beliebigem Rand (step2.trim).
    from . import trim as _trim
    from . import patch as _patch
    from . import clip as _clip
    from . import ebene as _ebene
    mit_ebenen = _ebene.EBENEN and str(mode or "").lower() == "quads"
    kandidaten = []
    getrimmt = []
    flicken = []
    geschnitten = []
    ebenen = []
    gegeben: list = []                      # ab 1.51: vorgegebene Flaechen
    gesehen: List[object] = []
    gesehen_idx: Dict[int, list] = {}
    nachbarn: Dict[int, list] = {}          # Kante -> Flaechen (fuer trim)
    erlaubte_arten = []
    for name in (TRIM_NEIGHBOURS or ()):
        try:
            erlaubte_arten.append(const("GeomAbs", "GeomAbs_" + name,
                                        "GeomAbs_SurfaceType"))
        except Exception:
            pass
    fx = TopExp_Explorer(shape, FACE)
    while fx.More():
        face = as_face(fx.Current())
        fx.Next()
        schl = _ohne_lage(face)
        if any(face.IsPartner(g) for g in gesehen_idx.get(schl, ())):
            continue
        gesehen.append(face)
        gesehen_idx.setdefault(schl, []).append(face)
        if TRIM or CLIP:
            ex = TopExp_Explorer(face, EDGE)
            while ex.More():
                e = ex.Current()
                ex.Next()
                try:
                    h = hash(e)
                except TypeError:
                    h = e.HashCode(2147483647)
                eimer = nachbarn.setdefault(h, [])
                if not any(e.IsSame(x) and face.IsSame(f) for x, f in eimer):
                    eimer.append((e, face))
        if vorgabe is not None and vorgabe.gegeben(face):
            # Ab 1.51: vorgegebene Flaeche (symmetrisch, Netz steht fest)
            gegeben.append(face)
            continue
        if vorgabe is not None and getattr(vorgabe, "auslassen", None) \
                and vorgabe.auslassen(face):
            continue                        # ab 1.51: nur fuer BRepMesh
        try:
            k = _candidate(face, env)
        except Exception:
            k = None
        if k is not None:
            kandidaten.append(k)
            continue
        if TRIM:
            try:
                k = _trim.candidate(face, env)
            except Exception:
                k = None
            if k is not None:
                getrimmt.append(k)
                continue
        if PATCH and not any(face.IsPartner(f) for f in ohne_patch):
            try:
                k = _patch.candidate(face, env)
            except Exception:
                k = None
            if k is not None:
                flicken.append(k)
                continue
        gewoelbt_ok = mit_ebenen and not any(face.IsPartner(f) for f in ohne_gewoelbt)
        if gewoelbt_ok and GEWOELBT_LOCH and _mit_loch(face) \
                and BRepAdaptor_Surface(face, True).GetType() not in ROUND[:2]:
            try:
                k = _ebene.candidate_gewoelbt(face, env, deflection, angle=angle)
                if k is not None and not _gewoelbt_lohnt(k):
                    plan.stats["gewoelbt_clip_laengs"] = plan.stats.get(
                        "gewoelbt_clip_laengs", 0) + 1
                    k = None
            except Exception:
                k = None
            if k is not None:
                k["gewoelbt_weg"] = "loch"
                ebenen.append(k)
                continue
        if CLIP:
            try:
                k = _clip.candidate(face, env)
            except Exception:
                k = None
            if k is not None:
                geschnitten.append(k)
                continue
        if mit_ebenen:
            why_e: list = []
            try:
                k = _ebene.candidate(face, env, deflection, why_e)
            except Exception:
                k = None
            if k is not None:
                ebenen.append(k)
                continue
            if STREIFEN_ENDEN and "schmal" in why_e:
                # Ab 1.50: kurze gerade Enden schmaler Streifen nicht teilen
                try:
                    from . import streifen as _st
                    for e_ in _st.enden(face, env, deflection):
                        env["record"](e_)["streifen_ende"] = True
                except Exception:
                    pass
        if gewoelbt_ok and GEWOELBT_REST:
            try:
                k = _ebene.candidate_gewoelbt(face, env, deflection, angle=angle)
            except Exception:
                k = None
            if k is not None:
                k["gewoelbt_weg"] = "rest"
                ebenen.append(k)
    plan.stats["candidates"] = len(kandidaten)
    plan.stats["trim_candidates"] = len(getrimmt)
    plan.stats["patch_candidates"] = len(flicken)
    plan.stats["clip_candidates"] = len(geschnitten)
    plan.stats["ebene_candidates"] = len(ebenen)
    gewoelbte = [k for k in ebenen if k.get("abb") is not None]
    plan.stats["gewoelbt_candidates"] = len(gewoelbte)
    # Ab 1.48.2: grobe Teilkreise an B-Spline-Zylindern nur, wenn diese als
    # vierseitige Flaeche (step2.patch) vernetzt werden -- sonst Winkel der
    # Stufe wie bisher. Die vierseitigen bekommen dann innen keine
    # Mindestzahl aus Pfeil und Winkel (k["subd_rund"], siehe patch).
    if SUBD_TEIL_BSPLINE and faces0:
        def index0(f):
            return next((j for g, j in faces0.get(_h(f), ()) if g.IsSame(f)), None)
        als_patch = {index0(k["face"]): k for k in flicken}
        zahl_bs = 0
        for eimer in kanten.values():
            for rec in eimer:
                tf = rec.get("teil_bspline")
                if not tf:
                    continue
                if all(j in als_patch for j in tf):
                    zahl_bs += 1
                    continue
                rec.pop("teil_bspline")
                rec["need"] = ladder(segments_needed(rec["radius"], deflection, angle,
                                                     subd_ok(rec["edge"], _h(rec["edge"]))))
        for j, k in als_patch.items():
            if j is None or formen0[j] is None or len(formen0[j]) < 5:
                continue
            # Form fuer die Kopplung der Geraden (Rundung, `_streifen_paare`)
            k["subd_form"] = formen0[j]
            kreise = [o["rec"] for o in k["occs"] if o["rec"]["kind"] == "circle"]
            if kreise and all(j in (r.get("teil_bspline") or ()) for r in kreise):
                k["subd_rund"] = True
        plan.stats["teil_bspline"] = zahl_bs
    if SUBD_TEIL_BREIT:
        strukturiert = set()
        for k in kandidaten + getrimmt + flicken + geschnitten + ebenen:
            strukturiert.add(_h(k["face"]))
        alle_k = {}
        for k in kandidaten + getrimmt + flicken + geschnitten + ebenen:
            alle_k.setdefault(_h(k["face"]), []).append(k["face"])
        zahl_b = 0
        for eimer in kanten.values():
            for rec in eimer:
                if not rec.get("teil_breit"):
                    continue
                fl_ = [f for e2, f in nachbarn.get(_h(rec["edge"]), ()) if e2.IsSame(rec["edge"])]
                if fl_ and all(any(f.IsSame(g) for g in alle_k.get(_h(f), ())) for f in fl_):
                    zahl_b += 1
                    continue
                rec.pop("teil_breit")
                rec["need"] = ladder(segments_needed(rec["radius"], deflection, angle,
                                                     subd_ok(rec["edge"], _h(rec["edge"]))))
        plan.stats["teil_breit"] = zahl_b
    raster_flaechen: Dict[int, list] = {}
    for k in kandidaten + getrimmt + flicken + geschnitten + ebenen:
        try:
            h = hash(k["face"])
        except TypeError:
            h = k["face"].HashCode(2147483647)
        raster_flaechen.setdefault(h, []).append(k["face"])
    for f_ in gegeben:
        raster_flaechen.setdefault(_h(f_), []).append(f_)

    def ist_raster(f):
        try:
            h = hash(f)
        except TypeError:
            h = f.HashCode(2147483647)
        return any(f.IsPartner(r) for r in raster_flaechen.get(h, ()))

    def fremde(edge, face=None, mit_flaeche=False):
        """Arten der Nachbarflaechen einer Kante, die BRepMesh vernetzt
        (mit_flaeche: Paare (Art, Flaeche))."""
        try:
            h = hash(edge)
        except TypeError:
            h = edge.HashCode(2147483647)
        out = []
        for e2, f2 in nachbarn.get(h, ()):
            if not e2.IsSame(edge) or (face is not None and f2.IsSame(face)):
                continue
            if ist_raster(f2):
                continue
            try:
                t = BRepAdaptor_Surface(f2, True).GetType()
            except Exception:
                t = None
            out.append((t, f2) if mit_flaeche else t)
        return out

    if getrimmt and TRIM_NEIGHBOURS is not None:
        # Trimmkanten nur gegen Ebenen und andere Rasterflaechen. GEMESSEN
        # (10.10.2026): Gegen Flaechen, die BRepMesh vernetzt und die
        # gewoelbt sind (B-Spline, Torus, Kegel, Kugel), haengt das Ergebnis
        # vom Modell ab. Testmodell E: Dort setzt BRepMesh
        # auf solchen Kanten viel mehr Punkte (eine 7 mm lange Kante: 667,
        # aus dem Raster 41) und fuellt die Nachbarflaeche mit wenigen
        # Kantenpunkten mit Dreiecken auf (2 634 -> 7 914); in Summe +22 000
        # Dreiecke auf B-Spline-Flaechen und +5 600 auf Kegeln gegen -21 000
        # auf den Zylindern selbst. Die Kante so fein wie BRepMesh plus die
        # Kreuzungen zu teilen, machte es schlimmer (+21 000 und +18 000).
        # Testmodell B wurde mit denselben Nachbarn dagegen besser.
        # Zu unberechenbar -- solche Flaechen bleiben bei BRepMesh.
        for k in getrimmt:
            for occs in k["loops"]:
                for o in occs:
                    if o["cls"] == "trim" and any(
                            t not in erlaubte_arten
                            for t in fremde(o["edge"], k["face"])):
                        k["bad"] = "Nachbar ohne Raster"
        plan.stats["trim_neighbour"] = sum(
            1 for k in getrimmt if k.get("bad") == "Nachbar ohne Raster")
    flaechen_mm2: Dict[int, float] = {}

    def mm2(f):
        key = _ohne_lage(f)
        if key not in flaechen_mm2:
            try:
                g = GProp_GProps()
                surface_props(f, g)
                flaechen_mm2[key] = abs(g.Mass())
            except Exception:
                flaechen_mm2[key] = float("inf")
        return flaechen_mm2[key]

    def klein(f2, face):
        """Ab 1.47.4: ein kleiner gewoelbter Nachbar ohne Raster (siehe
        NACHBAR_KLEIN) haelt eine grosse beschnittene Flaeche nicht auf."""
        return NACHBAR_KLEIN > 0.0 and mm2(f2) <= NACHBAR_KLEIN * mm2(face)

    if geschnitten and TRIM_NEIGHBOURS is not None:
        # Dieselbe Regel fuer beschnittene Raster (Begruendung oben): jede
        # Kante gegen eine Ebene oder eine andere Rasterflaeche.
        for k in geschnitten:
            for o in _clip._occs(k):
                if any(t not in erlaubte_arten and not klein(f2, k["face"])
                       for t, f2 in fremde(o["edge"], k["face"], True)):
                    k["bad"] = "Nachbar ohne Raster"
                    break
        plan.stats["clip_neighbour"] = sum(
            1 for k in geschnitten if k.get("bad") == "Nachbar ohne Raster")
    if ebenen:
        # Ab 1.48: Ebenen nur gegen Ebenen und Rasterflaechen (wie oben).
        for k in ebenen:
            for occs in k["loops"]:
                for o in occs:
                    if any(t not in erlaubte_arten and not klein(f2, k["face"])
                           for t, f2 in fremde(o["edge"], k["face"], True)):
                        k["bad"] = "Nachbar ohne Raster"
        plan.stats["ebene_neighbour"] = sum(
            1 for k in ebenen if k.get("bad") == "Nachbar ohne Raster")
    if not kandidaten and not getrimmt and not flicken and not geschnitten \
            and not ebenen and not gegeben:
        return None
    # Ab 1.65: Kugelkappen (step2.kappe) nicht ins beschnittene Raster --
    # sie bekommen eine Quad-Scheibe; ihr Kreis ist grob (siehe oben).
    from . import kappe as _kappe_m
    kappen = [k for k in geschnitten if _kappe_m.passt(k)]
    if kappen:
        geschnitten = [k for k in geschnitten if not any(k is x for x in kappen)]
        plan.stats["kappen"] = len(kappen)
    # Ab 1.48.1: Linien der Ebenen ueber Rundungen weiterfuehren (Vorlauf,
    # bevor die Geraden geteilt werden; siehe `_fluss_vorlauf`)
    if ebenen and FLUSS_VORLAUF:
        try:
            plan.stats["fluss_vorlauf"] = _fluss_vorlauf(ebenen, kandidaten, getrimmt, flicken)
        except Exception:
            pass
    if ebenen and SUBD_DEFL and STUETZ_TANGENTE:
        try:
            plan.stats["stuetz_tangente"] = _stuetzpunkte(ebenen)
        except Exception:
            pass

    # Ab 1.47.2: Liegt in einer vierseitigen Flaeche einem Kreis eine
    # einzelne B-Spline-Kante gegenueber, die fast ein Kreis ist, gilt sie
    # als Kreis -- dann werden beide gekoppelt und gleichmaessig geteilt,
    # und die Linien dazwischen laufen gerade (siehe `_measure`). Nur hier:
    # GEMESSEN (10.10.2026) kostete dieselbe Toleranz fuer alle Kanten am
    # Testmodell C 2 500 und an Kundenmodell 2 300 Polygone mehr (feinere
    # Kreisteilung, wo vorher die Flaeche selbst geteilt hat).
    if KREIS_TOLERANZ > 0.0:
        for k in flicken:
            seiten = k["sides"]
            for a_, b_ in ((0, 2), (1, 3)):
                if len(seiten[a_]) != 1 or len(seiten[b_]) != 1:
                    continue
                ra, rb = seiten[a_][0]["rec"], seiten[b_][0]["rec"]
                for x, y in ((ra, rb), (rb, ra)):
                    if x["kind"] != "circle" or y["kind"] is not None \
                            or y.get("vorgabe") is not None:
                        continue
                    _measure(y, KREIS_TOLERANZ * deflection)
                    if y["kind"] == "circle":
                        y["need"] = ladder(segments_needed(
                            y["radius"], deflection, angle,
                            subd_ok(y["edge"], _h(y["edge"]))))
                        y["group"] = groups.new()

    # 2. Gegenueberliegende Kreise koppeln
    for k in kandidaten:
        for seiten in (("bottom", "top"), ("left", "right")):
            kreise = [o["rec"] for s in seiten for o in k[s]
                      if o["rec"] is not None and o["rec"]["kind"] == "circle"]
            if len(kreise) < 2:
                continue
            zahlen = [r["need"] for r in kreise]
            if max(zahlen) > COUPLE_MAX_RATIO * min(zahlen):
                continue
            for r in kreise[1:]:
                groups.union(kreise[0]["group"], r["group"])
    _trim.couple(getrimmt, groups, COUPLE_MAX_RATIO)
    _patch.couple(flicken, groups, COUPLE_MAX_RATIO)
    bedarf: Dict[int, int] = {}
    # Ab 1.51: Gruppen mit einem vorgegebenen Kreis haben dessen Zahl
    bedarf_v: Dict[int, int] = {}
    for eimer in kanten.values():
        for rec in eimer:
            if rec["kind"] == "circle":
                g = groups.find(rec["group"])
                bedarf[g] = max(bedarf.get(g, 0), rec["need"])
                if rec.get("vorgabe") is not None:
                    bedarf_v[g] = rec["need"]
    bedarf.update(bedarf_v)
    if flicken:
        try:
            _patch.pre(flicken, groups, bedarf, deflection, angle, ladder,
                       COUPLE_MAX_RATIO)
        except Exception:
            flicken = []
        if bedarf_v:
            bedarf.update({groups.find(g): n for g, n in bedarf_v.items()})
    gekoppelt: Dict[int, list] = {}
    for eimer in kanten.values():
        for rec in eimer:
            if rec["kind"] == "circle":
                gekoppelt.setdefault(groups.find(rec["group"]),
                                     []).append(rec)
            elif rec.get("vorgabe") is not None:
                rec["params"] = list(rec["vorgabe"])
                rec["n"] = len(rec["params"]) - 1
            elif rec["kind"] == "line":
                rec["n"] = max(1, rec["min"])
                rec["params"] = _params(rec)
                if rec.get("pflicht_t"):
                    rec["params"] = _mit_pflicht(rec)
    for g, recs in gekoppelt.items():
        for r in recs:
            r["n_full"] = bedarf[g]
        fest_v = [r for r in recs if r.get("vorgabe") is not None]
        if not fest_v:
            _divide_circles(recs, bedarf[g])
            continue
        frei_v = [r for r in recs if r.get("vorgabe") is None]
        if frei_v:
            _divide_circles(frei_v, bedarf[g])
            _kreise_ausrichten(frei_v, fest_v)
        for r in fest_v:
            r["params"] = list(r["vorgabe"])
            r["n"] = len(r["params"]) - 1
    if vorgabe is not None and kandidaten:
        plan.stats["linien_angeglichen"] = _linien_angleichen(kandidaten)
    # Feste Teilung: Kanten der Rechteck-Raster und alle Kreise; ab 1.51
    # die Kanten vorgegebener Flaechen.
    fest = set()
    for k in kandidaten:
        fest.update(id(o["rec"]) for o in k["occurrences"]
                    if o["rec"] is not None)
    for eimer in kanten.values():
        for rec in eimer:
            if rec["kind"] == "circle" or rec.get("vorgabe") is not None:
                fest.add(id(rec))
    if geschnitten:
        # Ab 1.47 zuerst die Linien beschnittener Raster (step2.clip): Ihre Kreuzungen gehen in die Teilung der Trimmkanten
        # ein (step2.trim) und geben den Seiten vierseitiger Flaechen eine
        # Mindestzahl (step2.patch). GEMESSEN (Kissen mit Loch, 10.10.2026):
        # Ohne das hatte die gerade Oberkante einer vierseitigen Nachbar-
        # flaeche nur ihre zwei Enden; die Randzellen wurden ein Faecher
        # ueber die ganze Breite, 0,24 mm neben der Flaeche. Die Seiten
        # gleich ganz dem Raster zu ueberlassen, machte die vierseitigen
        # Flaechen unabstimmbar (Testmodell C: 8 940 von 9 760 Polygonen
        # vierseitiger B-Spline-Flaechen fielen an BRepMesh zurueck).
        vorher = set(fest)
        for k in getrimmt:
            if not k.get("bad"):
                vorher.update(id(o["rec"]) for occs in k["loops"]
                              for o in occs if o["cls"] != "trim")
        try:
            _clip.lines(geschnitten, vorher, deflection, angle)
        except Exception:
            geschnitten = []
    if getrimmt:
        try:
            _trim.prepare(getrimmt, groups, bedarf, deflection, angle)
        except Exception:
            getrimmt = []
    for k in getrimmt:
        if not k.get("bad"):
            fest.update(id(o["rec"]) for occs in k["loops"] for o in occs)
    if flicken:
        # Kanten der anderen Rasterflaechen stehen fest; ihre Teilung
        # uebernimmt die vierseitige Flaeche.
        try:
            _patch.prepare(flicken, fest, deflection, angle)
        except Exception:
            flicken = []
        if neustart and PATCH_ZU_CLIP and CLIP:
            # GEMESSEN (Kundenteil Kundenmodell, 10.10.2026): sechs
            # Kegel mit "Seiten nicht abzustimmen" blieben bei BRepMesh, 60 %
            # ihrer inneren Knoten ohne vier Polygone.
            weiter = []
            for k in flicken:
                if not k.get("bad"):
                    continue
                try:
                    if _clip.candidate(k["face"], env) is not None:
                        weiter.append(k["face"])
                except Exception:
                    pass
            if weiter:
                raise _Neustart(weiter)
        for k in flicken:
            if not k.get("bad"):
                fest.update(id(o["rec"]) for s_ in k["sides"] for o in s_)
    if geschnitten:
        # Die freien Kanten teilen. Die Linien bleiben: Trimmkanten und
        # Seiten vierseitiger Flaechen haben Knoten an ihren Kreuzungen.
        try:
            _clip.params(geschnitten, fest, deflection, angle)
        except Exception:
            geschnitten = []
    if ebenen and STREIFEN_ENDEN:
        # Ab 1.50: kurze gerade Enden schmaler Streifen (step2.streifen.enden)
        # an gewoelbten Ebenen behalten ihre zwei Endpunkte. Nur dort:
        # GEMESSEN (Kundenmodell, 12.10.2026) an allen Ebenen kamen an Teil
        # (Proto 13) 23 Polygone und 6 Dreiecke dazu (die Nachbarebenen
        # verloren Spielraum fuer Teilung und Paritaet), an der Kuppel
        # (Proto 8) wurden vier Streifen wieder Streifen.
        for k in ebenen:
            if k.get("abb") is None:
                continue
            for occs in k["loops"]:
                for o in occs:
                    rec = o["rec"]
                    if rec.get("streifen_ende") and id(rec) not in fest \
                            and not rec.get("clip") and not rec.get("ebene_fest"):
                        rec["params"] = [rec["a"], rec["b"]]
                        rec["ebene_fest"] = True
    if ebenen:
        # Ab 1.48: Kanten der Ebenen, die noch keine Teilung haben (Ebene an
        # Ebene), nach dem Groessenfeld teilen; Zahl der Randknoten gerade.
        # Ab 1.48.0 f: Ebenen wie von Hand (Viereck, Ring um ein Loch,
        # Scheibe) als Raster -- zuerst, ihre Kanten sind danach fest.
        from . import ebene_raster as _raster
        if _ebene.STUFE == "ordered":
            # Geraden von Rundungen (Vorlauf) sind fuer die Ebenen frei:
            # ihre Teilung wird ueber beide Seiten der Rundung abgestimmt
            fest_r = set(fest)
            if FLUSS_VORLAUF:
                for eimer in kanten.values():
                    for rec in eimer:
                        if rec.get("streifen") and rec.get("kind") == "line" \
                                and rec.get("vorgabe") is None:
                            fest_r.discard(id(rec))
            try:
                _raster.prepare(ebenen, deflection, angle, fest_r)
            except Exception:
                for k in ebenen:
                    k.pop("raster", None)
        try:
            _ebene.prepare([k for k in ebenen if not k.get("raster")],
                           set(fest), deflection, angle)
        except Exception:
            ebenen = [k for k in ebenen if k.get("raster")]
        # Ab 1.52: weiche / harte Randkanten freier Ebenen (SubD, siehe
        # ebene.GRADIENT_HART) -- nur gezaehlt
        n_w = n_hart = 0
        for k in ebenen:
            if k.get("raster"):
                continue
            for occs in k["loops"]:
                for o in occs:
                    if o.get("weich") is True:
                        n_w += 1
                    elif o.get("weich") is False:
                        n_hart += 1
        if n_w or n_hart:
            plan.stats["ebene_weich"] = n_w
            plan.stats["ebene_hart"] = n_hart

    # Ab 1.47.2: schmale ebene Streifen zwischen Rasterflaechen selbst
    # vernetzen (step2.streifen); BRepMesh laesst sie sonst leer.
    streifen = []
    if STREIFEN:
        from . import streifen as _streifen
        for face in gesehen:
            if ist_raster(face):
                continue
            try:
                k = _streifen.candidate(face, env, deflection)
            except Exception:
                k = None
            if k is not None:
                streifen.append(k)
    plan.stats["streifen_candidates"] = len(streifen)
    if STREIFEN and getattr(_streifen, "LANG", False):
        # Ab 1.56: lange schmale freie Ebenen als Streifen (eine Reihe Quads
        # quer, step2.streifen.LANG) -- ihre Kanten sind jetzt geteilt.
        # Ab 1.57 auch schmale gewoelbte Baender (getrimmt, vierseitig;
        # streifen.LANG_GEWOELBT) und mit Sprossen quer (streifen.LEITER).
        def _streifen_eben(ks):
            from .occ import const as _const
            return ks["surface"].GetType() == _const("GeomAbs", "GeomAbs_Plane",
                                                     "GeomAbs_SurfaceType")

        # Ab 1.58 (streifen.SPROSSEN): neue Punkte nur auf Kanten, die eine
        # beschnittene Rasterflaeche (clip, ihr Rand nimmt Zusatzpunkte) mit
        # dem Streifen teilt -- keine Flaeche mit festem Gitter, keine andere
        # Ebene und kein anderer Streifen.
        from collections import Counter as _Counter

        def _eigene(k_):
            ids = set()
            for o in k_.get("occurrences") or ():
                if isinstance(o, dict) and o.get("rec") is not None:
                    ids.add(id(o["rec"]))
            for occs_ in k_.get("loops") or ():
                for o in occs_:
                    if isinstance(o, dict) and o.get("rec") is not None:
                        ids.add(id(o["rec"]))
            for s_ in k_.get("sides") or ():
                for o in s_:
                    if isinstance(o, dict) and o.get("rec") is not None:
                        ids.add(id(o["rec"]))
            for t in k_.get("teile") or ():
                if t.get("rec") is not None:
                    ids.add(id(t["rec"]))
            return ids
        _clip_kanten = set()
        for k_ in geschnitten:
            if not k_.get("bad"):
                _clip_kanten |= _eigene(k_)
        _andere = _Counter()
        for k_ in list(kandidaten) + [x for x in getrimmt if not x.get("bad")] + \
                [x for x in flicken if not x.get("bad")] + list(ebenen) + list(streifen):
            _andere.update(_eigene(k_))
        _selbst = [set()]

        def _sprosse_erlaubt(rec):
            n_ = _andere.get(id(rec), 0) - (1 if id(rec) in _selbst[0] else 0)
            return n_ <= 0 and id(rec) in _clip_kanten and bool(rec.get("params"))

        def _lang_versuch(k, nur_vorgabe=False):
            face = k["face"]
            ks = None if nur_vorgabe else \
                _streifen.candidate(face, env, deflection, lang=True)
            if ks is None and vorgabe is not None and getattr(_streifen, "SPROSSEN", False):
                # Zweiter Lauf (Symmetrie): die Sprossen stehen schon in den
                # vorgegebenen Kanten -- als Streifen nur mit Mittellinie.
                # GEMESSEN (Kundenmodell, 13.10.2026): sonst wurden die
                # Gegenstuecke freie Ebenen, Mittelpunkte gleichmaessig
                # verteilt, Sprossen als "V".
                ks = _streifen.candidate(face, env, deflection, lang=True,
                                         nach_sprossen=True)
                if ks is not None:
                    try:
                        nz = _streifen.build(ks)
                    except Exception:
                        nz = None
                    if nz is not None and nz.get("mittellinie") and \
                            all(len(l) == 4 for l in nz["loops"]):
                        plan.stats["streifen_sprossen"] = \
                            plan.stats.get("streifen_sprossen", 0) + 1
                        return ks
                return None
            if ks is None:
                return None
            alt_p = [(t["rec"], list(t["rec"]["params"])) for t in ks["teile"]]
            if getattr(_streifen, "SPROSSEN", False):
                _selbst[0] = _eigene(k)
                if _streifen.sprossen(ks, _sprosse_erlaubt):
                    ks3 = _streifen.candidate(face, env, deflection, lang=True,
                                              nach_sprossen=True)
                    nz3 = _streifen.build(ks3) if ks3 is not None else None
                    if nz3 is not None and all(len(l) == 4 for l in nz3["loops"]):
                        plan.stats["streifen_sprossen"] = \
                            plan.stats.get("streifen_sprossen", 0) + 1
                        return ks3
                    for rec_, ps_ in alt_p:
                        rec_["params"] = ps_
                    ks = _streifen.candidate(face, env, deflection, lang=True)
                    if ks is None:
                        return None
            if _streifen.leiter(ks):
                ks2 = _streifen.candidate(face, env, deflection, lang=True)
                nz2 = _streifen.build(ks2) if ks2 is not None else None
                if nz2 is not None and all(len(l) == 4 for l in nz2["loops"]) \
                        and (not ks2.get("band") or _streifen.leiter_gleich(ks2)) \
                        and (_streifen_eben(ks2) or
                             _streifen.quad_abweichung(ks2, nz2)
                             <= _streifen.BAND_ABWEICHUNG * deflection):
                    plan.stats["streifen_leiter"] = plan.stats.get("streifen_leiter", 0) + 1
                    return ks2
                for rec_, ps_ in alt_p:
                    rec_["params"] = ps_
                ks = _streifen.candidate(face, env, deflection, lang=True)
                if ks is None:
                    return None
            # nur ganz aus Quads, sonst bleibt das alte Verfahren.
            # GEMESSEN (Kundenmodell, Ebene 126, Ring-Bogen mit vielen
            # Punkten an den Enden, 13.10.2026): Reissverschluss 9 -> 27
            # Dreiecke
            nz = _streifen.build(ks)
            if any(len(l) != 4 for l in nz["loops"]):
                return None
            if ks.get("band") and not _streifen.leiter_gleich(ks):
                return None                 # Band nur als Leiter
            if not _streifen_eben(ks) and \
                    _streifen.quad_abweichung(ks, nz) > _streifen.BAND_ABWEICHUNG * deflection:
                return None                 # Rundung braucht mehr Reihen
            return ks

        def _lang_liste(liste, darf, stat, nur_vorgabe=lambda k: False):
            bleiben = []
            for k in liste:
                ks = None
                if darf(k):
                    alt_p = [(o["rec"], list(o["rec"].get("params") or ()))
                             for occs in k.get("loops") or () for o in occs
                             if o.get("rec") is not None]
                    try:
                        ks = _lang_versuch(k, nur_vorgabe(k))
                    except Exception:
                        ks = None
                    if ks is None:
                        for rec_, ps_ in alt_p:
                            if ps_:
                                rec_["params"] = ps_
                if ks is not None:
                    streifen.append(ks)
                    plan.stats[stat] = plan.stats.get(stat, 0) + 1
                else:
                    bleiben.append(k)
            return bleiben
        # Ab 1.58: im zweiten Lauf (Symmetrie) auch Ebenen, die ein Raster
        # geworden waeren -- mit den vorgegebenen Sprossen passen Streifen mit
        # zwei Reihen auch dort hinein (GEMESSEN Kundenmodell, 13.10.2026:
        # Mittelpunkte gleichmaessig, Sprossen als "V"). Nur ueber die
        # Mittellinie (`_lang_versuch`, nur_vorgabe).
        ebenen = _lang_liste(
            ebenen, lambda k: (not k.get("raster") or (vorgabe is not None and getattr(
                _streifen, "SPROSSEN", False))) and k.get("abb") is None,
            "streifen_lang", lambda k: bool(k.get("raster")))
        if getattr(_streifen, "LANG_GEWOELBT", False):
            getrimmt = _lang_liste(getrimmt, lambda k: not k.get("bad"), "streifen_band")
            flicken = _lang_liste(flicken, lambda k: not k.get("bad"), "streifen_band")

    # Ab 1.51: Kanten vorgegebener Flaechen behalten ihre Teilung (Netz der
    # Schutz: hat ein Verfahren sie doch geaendert, gilt die Vorgabe, und
    # die Flaeche faellt spaeter bei der Pruefung heraus).
    if vorgabe is not None:
        ueber = 0
        for eimer in kanten.values():
            for rec in eimer:
                vp = rec.get("vorgabe")
                if vp is not None and list(rec.get("params") or ()) != vp:
                    rec["params"] = list(vp)
                    rec["n"] = len(vp) - 1
                    ueber += 1
        plan.stats["vorgabe_ueberschrieben"] = ueber

    # 3. Netze bauen (noch nichts an der Form aendern)
    fertig = []
    from . import kappe as _kappe_m

    def _als_ecke(k):
        """Ab 1.65: Kugelecke (drei Boegen) als drei Quad-Felder, auch wenn
        sie als Raster oder vierseitig vernetzt wuerde (dort laufen alle
        Linien in den Pol der Kugel). None, wenn nicht."""
        if not (_kappe_m.AN and _kappe_m.ECKE) or k.get("bad"):
            return None
        try:
            kc = _clip.candidate(k["face"], env)
            if kc is None or not _kappe_m.passt_ecke(kc):
                return None
            netz_ = _kappe_m.ecke_build(kc)
        except Exception:
            return None
        netz_["clip"] = True
        plan.stats["ecken"] = plan.stats.get("ecken", 0) + 1
        return netz_
    for k in kandidaten:
        netz = _als_ecke(k)
        if netz is not None:
            fertig.append((k, netz))
            continue
        try:
            netz = _build(k, deflection, angle)
        except Exception:
            netz = None
        if netz is None:
            plan.stats["skipped"] += 1
        else:
            fertig.append((k, netz))
    for k in getrimmt:
        try:
            netz = _trim.build(k, deflection, angle)
        except Exception:
            netz = None
        if netz is None:
            plan.stats["skipped"] += 1
        else:
            netz["trimmed"] = True
            fertig.append((k, netz))
    for k in flicken:
        netz = _als_ecke(k)
        if netz is not None:
            fertig.append((k, netz))
            continue
        try:
            netz = _patch.build(k, deflection, angle)
        except Exception:
            netz = None
        if netz is None:
            plan.stats["skipped"] += 1
        else:
            netz["patch"] = True
            fertig.append((k, netz))
    for k in geschnitten:
        netz = None
        if _kappe_m.AN and _kappe_m.ECKE and _kappe_m.passt_ecke(k) and not k.get("bad"):
            # Ab 1.65: Kugelecke als drei Quad-Felder (step2.kappe)
            try:
                netz = _kappe_m.ecke_build(k)
                netz["clip"] = True
                plan.stats["ecken"] = plan.stats.get("ecken", 0) + 1
            except Exception:
                netz = None
        try:
            if netz is None:
                netz = _clip.build(k, deflection, angle)
        except Exception:
            netz = None
        if netz is None:
            plan.stats["skipped"] += 1
        else:
            netz["clip"] = True
            fertig.append((k, netz))
    for k in kappen:
        netz = None
        if not k.get("bad"):
            try:
                netz = _kappe_m.build(k)
            except Exception:
                netz = None
        if netz is None:
            plan.stats["skipped"] += 1
            plan.stats["kappe_fehler"] = plan.stats.get("kappe_fehler", 0) + 1
        else:
            netz["clip"] = True
            fertig.append((k, netz))
    for k in ebenen:
        netz = None
        if k.get("raster"):
            try:
                netz = _raster.build(k, deflection)
                plan.stats["ebene_raster"] = plan.stats.get("ebene_raster", 0) + 1
                if k.get("variante") == "raster_fluss":
                    plan.stats["ebene_fluss"] = plan.stats.get("ebene_fluss", 0) + 1
                plan.stats["ebene_raster_frei"] = plan.stats.get(
                    "ebene_raster_frei", 0) + int(k.get("raster_frei") or 0)
            except Exception as exc:
                plan.stats["ebene_raster_fehler"] = plan.stats.get(
                    "ebene_raster_fehler", 0) + 1
                k["raster_fehler"] = str(exc)[:120]
                netz = None
        if netz is None:
            try:
                netz = _ebene.build(k, deflection)
            except Exception:
                netz = None
        if netz is None:
            plan.stats["skipped"] += 1
            if k.get("abb") is not None:
                plan.stats["gewoelbt_fehler"] = plan.stats.get("gewoelbt_fehler", 0) + 1
        else:
            netz["ebene"] = True
            if k.get("variante") == "innen":
                plan.stats["ebene_innen"] = plan.stats.get("ebene_innen", 0) + 1
            if k.get("abb") is not None:
                plan.stats["gewoelbt"] = plan.stats.get("gewoelbt", 0) + 1
                schl = "gewoelbt_" + str(k.get("gewoelbt"))
                plan.stats[schl] = plan.stats.get(schl, 0) + 1
                plan.stats["gewoelbt_abweichung"] = max(
                    plan.stats.get("gewoelbt_abweichung", 0.0),
                    round(float(k.get("abweichung") or 0.0), 2))
            fertig.append((k, netz))
    if neustart_gewoelbt and CLIP:
        # Ab 1.50: gewoelbte Ebenen mit Loch, die nicht gebaut wurden (ausser
        # wegen Nachbarn ohne Raster -- die haelt auch das beschnittene
        # Raster auf), noch einmal von vorn als beschnittenes Raster
        gebaut = {id(k_) for k_, _n in fertig}
        weiter = []
        for k in gewoelbte:
            if k.get("gewoelbt_weg") != "loch" or id(k) in gebaut \
                    or k.get("bad") == "Nachbar ohne Raster":
                continue
            try:
                if _clip.candidate(k["face"], env) is not None:
                    weiter.append(k["face"])
            except Exception:
                pass
        if weiter:
            raise _Neustart(weiter, "gewoelbt")
    for k in streifen:
        try:
            netz = _streifen.build(k)
        except Exception:
            netz = None
        if netz is not None and vorgabe is not None and any(
                len(ids_) != len(ps_) or any(i_ is None for i_ in ids_)
                for _e, ids_, ps_ in netz["edges"]):
            # Ab 1.65: im zweiten Lauf hat die Vorgabe eine Kante wieder auf
            # ihre Teilung gesetzt, die der Streifen vorher geaendert hatte
            # (Sprossen) -- sein Netz passt nicht mehr. Lieber BRepMesh fuer
            # den Streifen als die vorgegebene Nachbarflaeche verlieren
            # (sonst Rueckfall des ganzen symmetrischen Laufs; GEMESSEN Kundenmodell
            # Proto 7, 23.10.2026: Streifen 180 / Ebene 181).
            plan.stats["streifen_vorgabe_weg"] = plan.stats.get(
                "streifen_vorgabe_weg", 0) + 1
            netz = None
        if netz is None:
            plan.stats["skipped"] += 1
        else:
            netz["streifen"] = True
            fertig.append((k, netz))
    if vorgabe is not None:
        # Ab 1.51: vorgegebene Flaechen mit ihrem fertigen Netz
        for f_, netz_, je_ in vorgabe.flaechen:
            netz = dict(netz_)
            for key in ("trimmed", "patch", "clip", "streifen", "ebene",
                        "gewoelbt"):
                if je_.get(key):
                    netz[key] = True
            fertig.append(({"face": f_, "vorgabe": True}, netz))
        plan.stats["vorgabe"] = len(vorgabe.flaechen)
    if not fertig:
        return None

    # 4. Ablegen. Scheitert hier etwas, ist die Form halb belegt -- dann
    #    alles zurueck und ohne Raster weiter.
    try:
        builder = BRep_Builder()
        for k, netz in fertig:
            face = k["face"]
            # Naht = Kante, die in DIESER Flaeche zweimal vorkommt (und
            # geschlossen ist). Nicht BRep_Tool.IsClosed allein: GEMESSEN
            # (10.10.2026, mit ShapeUpgrade_ShapeDivideClosed halbierte
            # Langloch-Enden) meldet es auch die Trennkante zwischen zwei
            # Haelften derselben Flaeche als geschlossen, obwohl sie in jeder
            # Haelfte nur einmal liegt. Vorab geprueft: Passt etwas nicht,
            # bleibt nur DIESE Flaeche bei BRepMesh (bis 1.44 verlor die
            # ganze Form ihr Raster).
            naehte: List[list] = []
            einzeln: list = []
            for edge, ids, params in netz["edges"]:
                gleich = [e2 for e2, _i, _p in netz["edges"] if e2.IsSame(edge)]
                if len(gleich) == 2 and is_closed(edge, face):
                    for liste in naehte:
                        if liste[0][0].IsSame(edge):
                            liste.append((edge, ids, params))
                            break
                    else:
                        naehte.append([(edge, ids, params)])
                elif len(gleich) == 1:
                    einzeln.append((edge, ids, params))
                else:
                    naehte = None
                    break
            if naehte is None or any(len(l) != 2 for l in naehte):
                plan.stats["skipped"] += 1
                continue
            loc = face.Location()
            inv = loc.Transformation().Inverted()
            n_nodes, n_tris = len(netz["points"]), len(netz["triangles"])
            tri = Poly_Triangulation(n_nodes, n_tris, True)
            for i, (p, uv) in enumerate(zip(netz["points"], netz["uv"]), 1):
                tri.SetNode(i, p.Transformed(inv))
                tri.SetUVNode(i, gp_Pnt2d(uv[0], uv[1]))
            for i, (a, b, c) in enumerate(netz["triangles"], 1):
                tri.SetTriangle(i, Poly_Triangle(a + 1, b + 1, c + 1))
            tri.Deflection(EDGE_FACTOR * float(deflection))
            builder.UpdateFace(face, tri)

            def polygon(ids, params):
                poly = Poly_PolygonOnTriangulation(len(ids), True)
                for j, (i, t) in enumerate(zip(ids, params), 1):
                    poly.SetNode(j, i + 1)
                    poly.SetParameter(j, t)
                poly.Deflection(EDGE_FACTOR * float(deflection))
                return poly
            for edge, ids, params in einzeln:
                builder.UpdateEdge(edge, polygon(ids, params), tri, loc)
            for (e1, i1, t1), (_e2, i2, t2) in naehte:
                p1, p2 = polygon(i1, t1), polygon(i2, t2)
                vor, rueck = (p1, p2) if e1.Orientation() != REVERSED \
                    else (p2, p1)
                builder.UpdateEdge(as_edge(e1.Oriented(FORWARD)), vor, rueck,
                                   tri, loc)
            je_modus = {"trimmed": bool(netz.get("trimmed")),
                        "patch": bool(netz.get("patch")),
                        "clip": bool(netz.get("clip")),
                        "streifen": bool(netz.get("streifen")),
                        "ebene": bool(netz.get("ebene")),
                        "gewoelbt": bool(netz.get("gewoelbt")),
                        "vorgabe": bool(k.get("vorgabe")),
                        "gespiegelt": bool(netz.get("gespiegelt"))}
            if netz.get("loops_quads") is not None:
                je_modus["quads"] = netz["loops_quads"]
            plan.entries.append((face, n_nodes, n_tris, netz["loops"],
                                 je_modus))
            plan.stats["structured"] += 1
            if netz.get("trimmed"):
                plan.stats["trimmed"] += 1
            if netz.get("patch"):
                plan.stats["patched"] += 1
            if netz.get("clip"):
                plan.stats["clipped"] += 1
            if netz.get("streifen"):
                plan.stats["streifen"] = plan.stats.get("streifen", 0) + 1
            if netz.get("ebene"):
                plan.stats["ebenen"] = plan.stats.get("ebenen", 0) + 1
            plan.stats["quads"] += sum(1 for l in netz["loops"] if len(l) == 4)
            plan.stats["triangles"] += sum(1 for l in netz["loops"]
                                           if len(l) == 3)
            plan.stats["ngons"] += sum(1 for l in netz["loops"] if len(l) > 4)
    except Exception:
        static("BRepTools", "BRepTools", "Clean")(shape)
        return None
    # Ab 1.48.2: Kanten mit grober SubD-Teilung (fuer GROB_NUR_RASTER)
    plan.grob = [rec["edge"] for eimer in kanten.values() for rec in eimer
                 if rec.get("subd_grob")]
    # Ab 1.51: Segmente je Vollkreis der Kreise (fuer die Vorgaben eines
    # zweiten Laufs, step2.symmetrie)
    plan.kreise = [(rec["edge"], int(rec["n_full"])) for eimer in kanten.values()
                   for rec in eimer if rec.get("kind") == "circle" and rec.get("n_full")]
    if vorgabe is not None:
        for e_ in vorgabe.grob:
            if not any(e_.IsSame(x) for x in plan.grob):
                plan.grob.append(e_)
    return plan


#: Ab 1.48.2: Eine grob geteilte SubD-Kante (Kreis nach der Grenzkurve,
#: Teilkreis) darf nur an Flaechen liegen, die wir selbst vernetzen. Faellt
#: eine Flaeche daneben an BRepMesh, wird noch einmal vernetzt, diese Kanten
#: fein (step2.obj.tessellate). GEMESSEN (Kundenteil Kundenmodell, 12.10.2026): ein
#: Kegelband (1,1 mm breit, R 43) fiel an BRepMesh, eine Seite grob (12
#: Segmente, Kontrollpunkte 2 mm nach aussen), die andere fein -- Flaeche
#: nach zwei Unterteilungen bis 0,6 mm neben der CAD-Form.
GROB_NUR_RASTER = True


def grob_an_brepmesh(shape, plan) -> list:
    """Grob geteilte Kanten (`plan.grob`) an gewoelbten Flaechen ohne Raster.
    Ebenen zaehlen nicht: eine Ebene bleibt eben, wie sie auch vernetzt ist
    (die Kante ist scharf oder hat Stuetzkanten)."""
    from .occ import cls, const, static
    grob = getattr(plan, "grob", None) or []
    if not grob:
        return []
    TopExp_Explorer = cls("TopExp", "TopExp_Explorer")
    BRepAdaptor_Surface = cls("BRepAdaptor", "BRepAdaptor_Surface")
    as_face = static("TopoDS", "TopoDS", "Face")
    FACE = const("TopAbs", "TopAbs_FACE", "TopAbs_ShapeEnum")
    EDGE = const("TopAbs", "TopAbs_EDGE", "TopAbs_ShapeEnum")
    PLANE = const("GeomAbs", "GeomAbs_Plane", "GeomAbs_SurfaceType")

    def _h(e):
        try:
            return hash(e)
        except TypeError:
            return e.HashCode(2147483647)
    eimer: Dict[int, list] = {}
    for e in grob:
        eimer.setdefault(_h(e), []).append(e)
    out = []
    fx = TopExp_Explorer(shape, FACE)
    while fx.More():
        face = as_face(fx.Current())
        fx.Next()
        if plan.finde(face) is not None:
            continue
        try:
            if BRepAdaptor_Surface(face).GetType() == PLANE:
                continue
        except Exception:
            pass
        ex = TopExp_Explorer(face, EDGE)
        while ex.More():
            e = ex.Current()
            ex.Next()
            for g in eimer.get(_h(e), ()):
                if g.IsSame(e) and not any(g.IsSame(x) for x in out):
                    out.append(g)
    return out


def verify(shape, plan: Plan) -> List[int]:
    """Nach dem BRepMesh-Lauf: Welche Rasterflaechen passen NICHT zu ihren
    Nachbarn? Gibt ihre Nummern in `plan.entries` zurueck.

    GEMESSEN (09.10.2026, frei verfuegbare Baugruppe mit 4123 Flaechen):
    Findet BRepMesh in einer Nachbarflaeche eine Selbstueberschneidung,
    unterteilt es deren Kanten neu und feiner -- 46 statt unserer 26
    Punkte auf demselben Kreis. Ohne diese Pruefung bliebe dort ein Riss.

    GEMESSEN (10.10.2026, dieselbe Baugruppe): Eine 0,3 Tausendstel
    Millimeter schmale Ebene zwischen zwei fast gleichen Boegen bekommt
    KEIN Netz, wenn der eine Bogen von uns 8 und der andere von BRepMesh 7
    Segmente hat -- die beiden Linienzuege kreuzen sich. Bleibt eine
    Flaeche ohne Netz, werden deshalb ihre Raster-Nachbarn abgenommen.
    """
    from .occ import cls, const, static
    from .weld import boundary_matches

    TopExp_Explorer = cls("TopExp", "TopExp_Explorer")
    TopLoc_Location = cls("TopLoc", "TopLoc_Location")
    as_face = static("TopoDS", "TopoDS", "Face")
    as_edge = static("TopoDS", "TopoDS", "Edge")
    degenerated = static("BRep", "BRep_Tool", "Degenerated")
    triangulation_of = static("BRep", "BRep_Tool", "Triangulation")
    poly_on_tri = static("BRep", "BRep_Tool", "PolygonOnTriangulation")
    try:
        _tol = static("BRep", "BRep_Tool", "Tolerance")
    except Exception:
        _tol = None

    def kanten_tol(e):
        try:
            return float(_tol(e)) if _tol is not None else 0.0
        except Exception:
            return 0.0
    FACE = const("TopAbs", "TopAbs_FACE", "TopAbs_ShapeEnum")
    EDGE = const("TopAbs", "TopAbs_EDGE", "TopAbs_ShapeEnum")
    FORWARD = const("TopAbs", "TopAbs_FORWARD", "TopAbs_Orientation")
    REVERSED = const("TopAbs", "TopAbs_REVERSED", "TopAbs_Orientation")

    def nummer(face, tri):
        i = plan.finde(face)
        if i is None:
            return None
        _f, n_nodes, n_tris, _l, _m = plan.entries[i]
        if tri is not None and tri.NbNodes() == n_nodes \
                and tri.NbTriangles() == n_tris:
            return i
        return -1 - i                           # unser Netz wurde ersetzt

    schlecht = set()
    kanten: Dict[int, list] = {}
    ohne_netz: list = []
    fx = TopExp_Explorer(shape, FACE)
    while fx.More():
        face = as_face(fx.Current())
        fx.Next()
        loc = TopLoc_Location()
        tri = triangulation_of(face, loc)
        nr = nummer(face, tri)
        if nr is not None and nr < 0:
            schlecht.add(-1 - nr)
            nr = None
        if tri is None or tri.NbTriangles() == 0:
            ex = TopExp_Explorer(face, EDGE)
            while ex.More():
                ohne_netz.append(as_edge(ex.Current()))
                ex.Next()
            continue
        trsf = loc.Transformation()
        segmente, pole = [], []
        ex = TopExp_Explorer(face, EDGE)
        while ex.More():
            edge = as_edge(ex.Current())
            ex.Next()
            poly = poly_on_tri(edge, tri, loc)
            if poly is None:
                if nr is not None:
                    schlecht.add(nr)
                continue
            n = poly.NbNodes()
            if nr is not None:
                ids = [poly.Node(i) for i in range(1, n + 1)]
                paare = list(zip(ids, ids[1:]))
                if degenerated(edge):
                    pole.extend(paare)
                elif edge.Orientation() in (FORWARD, REVERSED):
                    segmente.extend(paare)
            if degenerated(edge):
                continue
            stellen = (1, (n + 1) // 2, n)
            try:
                param = tuple(poly.Parameter(i) for i in stellen) \
                    if poly.HasParameters() else None
            except Exception:
                param = None
            proben = tuple(_xyz(tri.Node(poly.Node(i)).Transformed(trsf))
                           for i in stellen) + (kanten_tol(edge), param)
            try:
                h = hash(edge)
            except TypeError:
                h = edge.HashCode(2147483647)
            eimer = kanten.setdefault(h, [])
            for eintrag in eimer:
                if eintrag[0].IsSame(edge):
                    eintrag[1].append((nr, n, proben))
                    break
            else:
                eimer.append((edge, [(nr, n, proben)]))
        if nr is not None:
            dreiecke = [tri.Triangle(i).Get()
                        for i in range(1, tri.NbTriangles() + 1)]
            if not boundary_matches(dreiecke, segmente, pole):
                schlecht.add(nr)

    def gleich(a, b):
        # GEMESSEN (Lochscheibe, 10.10.2026): An Nachbarn mit Torus- oder
        # B-Spline-Flaeche uebernimmt BRepMesh unsere Teilung (dieselben
        # Kurvenparameter), rechnet die Punkte aber ueber die eigene
        # Parameterkurve -- bis 0,002 mm neben unseren. Fuers Verschweissen
        # zaehlt nur die Zuordnung. Verglichen werden deshalb zuerst die
        # Parameter; nur ohne sie die Lage (innerhalb der Kantentoleranz).
        if a[4] is not None and b[4] is not None:
            pa, pb = a[4], b[4]
            weite = max(1e-12, abs(pa[2] - pa[0]))
            return all(abs(x - y) <= 1e-9 * weite for x, y in zip(pa, pb)) \
                or all(abs(x - y) <= 1e-9 * weite
                       for x, y in zip(pa, reversed(pb)))
        grenze = max(1e-6, 3.0 * a[3])

        def nah(p, q):
            return abs(p[0] - q[0]) + abs(p[1] - q[1]) + abs(p[2] - q[2]) \
                < grenze
        return (nah(a[0], b[0]) and nah(a[2], b[2]) and nah(a[1], b[1])) or \
            (nah(a[0], b[2]) and nah(a[2], b[0]))

    for edge in ohne_netz:
        try:
            h = hash(edge)
        except TypeError:
            h = edge.HashCode(2147483647)
        for anderer, vorkommen in kanten.get(h, ()):
            if anderer.IsSame(edge):
                schlecht.update(v[0] for v in vorkommen if v[0] is not None)
    for eimer in kanten.values():
        for _edge, vorkommen in eimer:
            if len(vorkommen) < 2 or all(v[0] is None for v in vorkommen):
                continue
            erster = vorkommen[0]
            if any(v[1] != erster[1] or not gleich(v[2], erster[2])
                   for v in vorkommen[1:]):
                schlecht.update(v[0] for v in vorkommen if v[0] is not None)
    return sorted(schlecht)


def drop(plan: Plan, numbers: Sequence[int]) -> None:
    """Nimmt Rasterflaechen wieder von der Form. Der naechste BRepMesh-Lauf
    vernetzt sie selbst, passend zu den Nachbarn."""
    from .occ import cls, const, static

    TopExp_Explorer = cls("TopExp", "TopExp_Explorer")
    TopLoc_Location = cls("TopLoc", "TopLoc_Location")
    as_edge = static("TopoDS", "TopoDS", "Edge")
    triangulation_of = static("BRep", "BRep_Tool", "Triangulation")
    nullify_face = static("BRepMesh", "BRepMesh_ShapeTool", "NullifyFace")
    nullify_edge = static("BRepMesh", "BRepMesh_ShapeTool", "NullifyEdge")
    EDGE = const("TopAbs", "TopAbs_EDGE", "TopAbs_ShapeEnum")
    for nr in sorted(set(numbers), reverse=True):
        face = plan.entries[nr][0]
        loc = TopLoc_Location()
        tri = triangulation_of(face, loc)
        if tri is not None:
            ex = TopExp_Explorer(face, EDGE)
            while ex.More():
                nullify_edge(as_edge(ex.Current()), tri, loc)
                ex.Next()
            nullify_face(face)
        for loop in plan.entries[nr][3]:
            if len(loop) == 4:
                plan.stats["quads"] -= 1
            elif len(loop) == 3:
                plan.stats["triangles"] -= 1
            else:
                plan.stats["ngons"] -= 1
        if plan.entries[nr][4].get("trimmed"):
            plan.stats["trimmed"] -= 1
        if plan.entries[nr][4].get("patch"):
            plan.stats["patched"] -= 1
        if plan.entries[nr][4].get("clip"):
            plan.stats["clipped"] -= 1
        if plan.entries[nr][4].get("streifen"):
            plan.stats["streifen"] = plan.stats.get("streifen", 0) - 1
        if plan.entries[nr][4].get("ebene"):
            plan.stats["ebenen"] = plan.stats.get("ebenen", 0) - 1
        del plan.entries[nr]
        plan.stats["structured"] -= 1
        plan.stats["dropped"] += 1


def _xyz(p):
    return (p.X(), p.Y(), p.Z())


def _measure(rec, toleranz: float = 0.0) -> None:
    """Ist die Kurve der Form nach eine Gerade oder ein Kreisbogen? Traegt
    `kind`, bei Kreisen `radius` und `span` ein und merkt sich eine Tabelle
    (Parameter, Laenge bzw. Winkel ab Anfang) fuer gleichmaessige Teilung.

    `toleranz` (mm, ab 1.47.2): so weit darf ein Kreis als B-Spline vom
    Kreis abweichen, hoechstens 1e-4 des Radius. Die Punkte liegen trotzdem
    auf der echten Kurve; es geht nur um gleichmaessige Teilung und die
    Kopplung gegenueberliegender Kreise. GEMESSEN (Kundenmodell,
    10.10.2026): Ring als Drehflaeche, eine Seite echter Kreis, die
    gegenueber ein B-Spline-Kreis R 110 mit 0,0068 mm Abweichung -- als
    freie Kante bekam er die Kreuzungen der Kuppel, die TFI verband sie mit
    den gleichmaessigen Punkten des Kreises, und die Quads lagen 37 Grad
    schief."""
    c, a, b = rec["curve"], rec["a"], rec["b"]
    m = 32
    ts = [a + (b - a) * i / float(m) for i in range(m + 1)]
    ps = [_xyz(c.Value(t)) for t in ts]

    def sub3(p, q):
        return (p[0] - q[0], p[1] - q[1], p[2] - q[2])

    def norm(v):
        return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])

    def cross(u, v):
        return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0])

    lang = sum(norm(sub3(ps[i + 1], ps[i])) for i in range(m))
    if lang <= 1e-12:
        return
    sehne = sub3(ps[m], ps[0])
    ls = norm(sehne)
    if ls > 1e-9:
        abw = max(norm(cross(sub3(p, ps[0]), sehne)) / ls for p in ps)
        if abw <= 1e-7 * lang + 1e-9:
            cum = [0.0]
            for i in range(m):
                cum.append(cum[-1] + norm(sub3(ps[i + 1], ps[i])))
            rec["kind"], rec["table"] = "line", (ts, cum)
            return
    # Kreis durch drei weit auseinanderliegende Punkte
    p0, p1, p2 = ps[0], ps[m // 3], ps[2 * m // 3]
    u, v = sub3(p1, p0), sub3(p2, p0)
    n = cross(u, v)
    nn = n[0] * n[0] + n[1] * n[1] + n[2] * n[2]
    if nn <= 1e-24:
        return
    uu = u[0] * u[0] + u[1] * u[1] + u[2] * u[2]
    vv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2]
    w = cross((uu * v[0] - vv * u[0], uu * v[1] - vv * u[1],
               uu * v[2] - vv * u[2]), n)
    mitte = (p0[0] + w[0] / (2 * nn), p0[1] + w[1] / (2 * nn),
             p0[2] + w[2] / (2 * nn))
    r = norm(sub3(p0, mitte))
    if r <= 1e-9:
        return
    nl = math.sqrt(nn)
    achse = (n[0] / nl, n[1] / nl, n[2] / nl)
    grenze = max(1e-6 * r + 1e-8, min(1e-4 * r, float(toleranz)))
    for p in ps:
        d = sub3(p, mitte)
        if abs(norm(d) - r) > grenze or \
                abs(d[0] * achse[0] + d[1] * achse[1] + d[2] * achse[2]) \
                > grenze:
            return
    cum = [0.0]
    for i in range(m):
        d0, d1 = sub3(ps[i], mitte), sub3(ps[i + 1], mitte)
        cr = cross(d0, d1)
        s = norm(cr)
        co = d0[0] * d1[0] + d0[1] * d1[1] + d0[2] * d1[2]
        cum.append(cum[-1] + math.atan2(s, co))
    # Ab 1.66.2: Pfeilhoehe und Laenge gemessener Kreise (step2.trim nimmt
    # fast gerade "Kreise" als Trimmkante, siehe trim.FAST_GERADE).
    rec["pfeil"] = r * (1.0 - math.cos(0.5 * cum[-1]))
    rec["laenge"] = lang
    rec["kind"], rec["radius"], rec["span"] = "circle", r, cum[-1]
    rec["table"] = (ts, cum)
    rec["center"] = mitte
    rec["axis"] = achse



def _divide_circles(recs, n_full: int) -> None:
    """Teilt die gekoppelten Kreise `recs` und traegt `params` ein. Kreise
    um dieselbe Achse bekommen ihre Punkte auf denselben Winkeln."""
    def dot(u, v):
        return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]

    def cross(u, v):
        return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0])

    achsen: list = []       # [Richtung, Punkt, Bezug, Querrichtung, Boegen]
    for rec in recs:
        try:
            c, a, span = rec["center"], rec["axis"], rec["span"]
            kurve = rec["curve"]
            p0 = _xyz(kurve.Value(rec["a"]))
            p1 = _xyz(kurve.Value(rec["a"] + (rec["b"] - rec["a"])
                                  * min(0.05, 0.5 / max(span, 1e-9))))
            d0 = (p0[0] - c[0], p0[1] - c[1], p0[2] - c[2])
            d1 = (p1[0] - c[0], p1[1] - c[1], p1[2] - c[2])
            l0 = math.sqrt(dot(d0, d0))
            achse = None
            for kand in achsen:
                if 1.0 - abs(dot(a, kand[0])) > 0.5 * AXIS_ANGLE ** 2:
                    continue
                dc = (c[0] - kand[1][0], c[1] - kand[1][1], c[2] - kand[1][2])
                quer = cross(dc, kand[0])
                tol = AXIS_OFFSET * max(1.0, rec["radius"]) \
                    + 2.0 * AXIS_ANGLE * abs(dot(dc, kand[0]))
                if dot(quer, quer) <= tol * tol:
                    achse = kand
                    break
            if achse is None:
                ref = (d0[0] / l0, d0[1] / l0, d0[2] / l0)
                achse = [a, c, ref, cross(a, ref), []]
                achsen.append(achse)
            theta = math.atan2(dot(d0, achse[3]), dot(d0, achse[2]))
            vorwaerts = dot(cross(d0, d1), achse[0]) >= 0.0
            achse[4].append((rec, theta if vorwaerts else theta - span,
                             vorwaerts))
        except Exception:
            rec["n"] = arc_segments(n_full, rec["span"])
            rec["params"] = _params(rec)
    for achse in achsen:
        boegen = achse[4]
        ziele = arc_targets([(lo, rec["span"]) for rec, lo, _v in boegen],
                            n_full)
        for (rec, _lo, vorwaerts), z in zip(boegen, ziele):
            if not vorwaerts:
                z = sorted(rec["span"] - x for x in z)
            rec["params"] = _params(rec, z)


def _winkel_rahmen(rec):
    """(Mitte, Achse, Bezug, Quer) eines Kreises fuer Winkelvergleiche."""
    c, a = rec["center"], rec["axis"]
    p0 = _xyz(rec["curve"].Value(rec["a"]))
    d0 = (p0[0] - c[0], p0[1] - c[1], p0[2] - c[2])
    l0 = math.sqrt(sum(x * x for x in d0)) or 1.0
    ref = (d0[0] / l0, d0[1] / l0, d0[2] / l0)
    q = _kreuz3(a, ref)
    return c, a, ref, q


def _winkel(p, c, ref, q) -> float:
    d = (p[0] - c[0], p[1] - c[1], p[2] - c[2])
    return math.atan2(sum(d[i] * q[i] for i in range(3)),
                      sum(d[i] * ref[i] for i in range(3)))


def _kreise_ausrichten(frei, fest) -> None:
    """Ab 1.51 (symmetrisch vernetzen): Kreise einer Gruppe, die nicht
    vorgegeben sind, bekommen die Winkel eines vorgegebenen Kreises um
    dieselbe Achse (Kante einer vorgegebenen Flaeche) -- sonst laufen die
    Linien der Flaeche dazwischen schief (Bohrung zwischen einer
    vorgegebenen und einer freien Ebene)."""
    def dot(u, v):
        return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
    for rec in frei:
        try:
            c, a, ref, q = _winkel_rahmen(rec)
            span = rec["span"]
            kurve = rec["curve"]
            p0 = _xyz(kurve.Value(rec["a"]))
            p1 = _xyz(kurve.Value(rec["a"] + (rec["b"] - rec["a"])
                                  * min(0.05, 0.5 / max(span, 1e-9))))
            d0 = tuple(p0[i] - c[i] for i in range(3))
            d1 = tuple(p1[i] - c[i] for i in range(3))
            vorwaerts = dot(_kreuz3(d0, d1), a) >= 0.0
        except Exception:
            continue
        for v in fest:
            try:
                cv, av = v["center"], v["axis"]
                if 1.0 - abs(dot(a, av)) > 0.5 * AXIS_ANGLE ** 2:
                    continue
                dc = (cv[0] - c[0], cv[1] - c[1], cv[2] - c[2])
                quer = _kreuz3(dc, a)
                tol = AXIS_OFFSET * max(1.0, rec["radius"]) \
                    + 2.0 * AXIS_ANGLE * abs(dot(dc, a))
                if dot(quer, quer) > tol * tol:
                    continue
                ws = [_winkel(_xyz(v["curve"].Value(t)), c, ref, q)
                      for t in v["params"]]
                als = [(w if vorwaerts else -w) % TWO_PI for w in ws]
                if v["span"] < TWO_PI - 1e-6:
                    # Bogen: muss den freien Bogen ganz ueberdecken (gleiche
                    # Enden bis auf die Fangweite)
                    eps = SNAP * TWO_PI / max(8.0, float(rec.get("n_full") or 8))
                    a0 = als[0] if als[0] <= TWO_PI - eps else als[0] - TWO_PI
                    a1 = als[-1] if als[-1] <= TWO_PI - eps else als[-1] - TWO_PI
                    lo_, hi_ = min(a0, a1), max(a0, a1)
                    if hi_ - lo_ > v["span"] + 1e-6:
                        lo_, hi_ = hi_ - TWO_PI, lo_
                    if not (lo_ <= eps and hi_ >= span - eps):
                        continue
                ziele = sorted(set(round(al, 12) for al in als
                                   if 1e-7 < al < span - 1e-7))
                if not ziele:
                    continue
                rec["n"] = len(ziele) + 1
                rec["params"] = _params(rec, ziele)
                rec["ausgerichtet"] = True
                break
            except Exception:
                continue


def _linien_angleichen(kandidaten, runden: int = 4) -> int:
    """Ab 1.51 (symmetrisch vernetzen): Liegt in einem Rechteck-Raster einer
    vorgegebenen Geraden eine freie gegenueber (Mantellinien einer Rundung
    zwischen einer gespiegelten und einer freien Flaeche), bekommt die freie
    dieselben Punkte (gleiche Flaechenparameter) -- sonst passen die Reihen
    nicht und die Rundung faellt an BRepMesh."""
    n = 0
    for _r in range(runden):
        neu = 0
        for k in kandidaten:
            for s1, s2, achse in (("left", "right", 1), ("bottom", "top", 0)):
                a_, b_ = k.get(s1) or [], k.get(s2) or []
                if len(a_) != 1 or len(b_) != 1:
                    continue
                oa, ob = a_[0], b_[0]
                ra, rb = oa["rec"], ob["rec"]
                if ra is None or rb is None or ra is rb:
                    continue
                if ra.get("kind") != "line" or rb.get("kind") != "line":
                    continue
                fa = ra.get("vorgabe") is not None or ra.get("angeglichen")
                fb = rb.get("vorgabe") is not None or rb.get("angeglichen")
                if fa == fb:
                    continue
                o_v, o_f, r_v, r_f = (oa, ob, ra, rb) if fa else (ob, oa, rb, ra)
                try:
                    def wert(o, t):
                        q = o["c2"].Value(t)
                        return q.Y() if achse else q.X()
                    werte = [wert(o_v, t) for t in r_v["params"]]
                    a2, b2 = o_f["a2"], o_f["b2"]
                    w_a, w_b = wert(o_f, a2), wert(o_f, b2)
                    if abs(w_b - w_a) < 1e-15:
                        continue
                    ts = []
                    for w in werte:
                        lo, hi = a2, b2
                        for _ in range(60):
                            mid = 0.5 * (lo + hi)
                            if (wert(o_f, mid) - w) * (w_b - w_a) < 0.0:
                                lo = mid
                            else:
                                hi = mid
                        ts.append(0.5 * (lo + hi))
                    ts.sort()
                    ts[0], ts[-1] = min(r_f["a"], r_f["b"]), max(r_f["a"], r_f["b"])
                    if any(not y > x for x, y in zip(ts, ts[1:])):
                        continue
                    if r_f["b"] < r_f["a"]:
                        ts.reverse()
                    r_f["params"] = ts
                    r_f["n"] = len(ts) - 1
                    r_f["angeglichen"] = True
                    neu += 1
                except Exception:
                    continue
        n += neu
        if not neu:
            break
    return n


def _params(rec, targets=None) -> List[float]:
    """Kurvenparameter der Kantenpunkte. `targets`: Winkel bzw. Laengen ab
    Kantenanfang fuer die inneren Punkte; ohne Angabe gleichmaessig in
    `rec["n"]` Teile."""
    a, b = rec["a"], rec["b"]
    if targets is None:
        n = rec["n"]
        if rec["table"] is None:
            return [a + (b - a) * j / float(n) for j in range(n + 1)]
        gesamt = rec["table"][1][-1]
        targets = [gesamt * j / float(n) for j in range(1, n)]
    if rec["table"] is None:
        # Kreis oder Gerade: der Parameter IST Winkel bzw. Laenge
        return [a] + [a + m for m in targets] + [b]
    ts, cum = rec["table"]
    c = rec["curve"]
    out = [a]
    seg = 0
    for ziel in targets:
        while seg < len(cum) - 2 and cum[seg + 1] < ziel:
            seg += 1
        lo, hi = ts[seg], ts[seg + 1]
        basis = cum[seg]
        p_lo = _xyz(c.Value(lo))
        mitte = rec.get("center")

        def mass(t):
            p = _xyz(c.Value(t))
            if mitte is None:
                return basis + math.sqrt(sum((p[i] - p_lo[i]) ** 2
                                             for i in range(3)))
            d0 = [p_lo[i] - mitte[i] for i in range(3)]
            d1 = [p[i] - mitte[i] for i in range(3)]
            cr = (d0[1] * d1[2] - d0[2] * d1[1], d0[2] * d1[0] - d0[0] * d1[2],
                  d0[0] * d1[1] - d0[1] * d1[0])
            return basis + math.atan2(
                math.sqrt(cr[0] ** 2 + cr[1] ** 2 + cr[2] ** 2),
                d0[0] * d1[0] + d0[1] * d1[1] + d0[2] * d1[2])

        for _ in range(48):
            mid = 0.5 * (lo + hi)
            if mass(mid) < ziel:
                lo = mid
            else:
                hi = mid
        out.append(0.5 * (lo + hi))
    out.append(b)
    return out


def _candidate(face, env) -> Optional[dict]:
    """Ist die Flaeche in (u, v) ein Rechteck aus Kreisen, Geraden und
    Polen? Gibt ihre vier Seiten zurueck oder None."""
    ad = env["BRepAdaptor_Surface"](face, True)
    typ = ad.GetType()
    if typ not in env["ROUND"]:
        return None
    TopExp_Explorer = env["TopExp_Explorer"]
    wx = TopExp_Explorer(face, env["WIRE"])
    n_wires = 0
    while wx.More():
        n_wires += 1
        wx.Next()
    if n_wires != 1:
        return None

    vorkommen = []
    ex = TopExp_Explorer(face, env["EDGE"])
    while ex.More():
        edge = env["as_edge"](ex.Current())
        ex.Next()
        if edge.Orientation() not in (env["FORWARD"], env["REVERSED"]):
            return None                         # innere Kante: kein Rechteck
        c2 = env["BRepAdaptor_Curve2d"](edge, face)
        a, b = c2.FirstParameter(), c2.LastParameter()
        us, vs = [], []
        for i in range(5):
            p = c2.Value(a + (b - a) * i / 4.0)
            us.append(p.X())
            vs.append(p.Y())
        du, dv = max(us) - min(us), max(vs) - min(vs)
        if min(du, dv) > 1e-6 * max(du, dv) + 1e-9:
            return None                         # schraege Randkurve
        pol = bool(env["degenerated"](edge))
        rec = None if pol else env["record"](edge)
        if rec is not None and rec["kind"] is None:
            return None                         # weder Kreis noch Gerade
        vorkommen.append({"edge": edge, "c2": c2, "rec": rec, "pole": pol,
                          "dir": "v" if dv <= du else "u",
                          "u": (us[0], us[-1]), "v": (vs[0], vs[-1]),
                          "a2": a, "b2": b})
    if len(vorkommen) < 3:
        return None
    umin = min(min(o["u"]) for o in vorkommen)
    umax = max(max(o["u"]) for o in vorkommen)
    vmin = min(min(o["v"]) for o in vorkommen)
    vmax = max(max(o["v"]) for o in vorkommen)
    if umax - umin < 1e-9 or vmax - vmin < 1e-9:
        return None
    eu, ev = 1e-6 * (umax - umin), 1e-6 * (vmax - vmin)
    seiten = {"bottom": [], "top": [], "left": [], "right": []}
    for o in vorkommen:
        if o["dir"] == "v":                     # v bleibt gleich: unten/oben
            v = o["v"][0]
            if abs(v - vmin) <= ev:
                seiten["bottom"].append(o)
            elif abs(v - vmax) <= ev:
                seiten["top"].append(o)
            else:
                return None
        else:
            u = o["u"][0]
            if abs(u - umin) <= eu:
                seiten["left"].append(o)
            elif abs(u - umax) <= eu:
                seiten["right"].append(o)
            else:
                return None
    for name, achse, spanne in (("bottom", "u", umax - umin),
                                ("top", "u", umax - umin),
                                ("left", "v", vmax - vmin),
                                ("right", "v", vmax - vmin)):
        laenge = sum(abs(o[achse][1] - o[achse][0]) for o in seiten[name])
        if abs(laenge - spanne) > 1e-5 * spanne:
            return None                         # Seite nicht lueckenlos
    if any(o["pole"] for o in seiten["left"] + seiten["right"]):
        return None
    # BRepMesh verwirft das Netz eines Kegels, wenn seine Naht nur zwei
    # Punkte hat (es will die Naht selbst unterteilen). Die Naht bekommt
    # deshalb einen Mittelpunkt. Er steht nur im Netz fuer BRepMesh; die
    # ausgegebenen Quads laufen ueber die ganze Hoehe (`merge_rows`).
    merge = False
    if typ == env["CONE"]:
        for o in seiten["left"]:
            if o["rec"]["kind"] == "line" and \
                    any(o["rec"] is p["rec"] for p in seiten["right"]):
                o["rec"]["min"] = max(o["rec"]["min"], 2)
                merge = True
    seiten["merge_rows"] = merge
    seiten.update({"face": face, "surface": ad, "umin": umin, "umax": umax,
                   "vmin": vmin, "vmax": vmax, "type": typ,
                   "occurrences": vorkommen})
    return seiten


def _build(k, deflection, angle) -> Optional[dict]:
    """Knoten, Dreiecke, Schleifen und Kantenzuordnung einer Rasterflaeche."""
    ad = k["surface"]
    index: Dict[Tuple[float, float], int] = {}
    points: list = []
    uvs: list = []

    def node(u, v, punkt=None):
        key = _key(u, v)
        i = index.get(key)
        if i is None:
            i = len(points)
            index[key] = i
            points.append(punkt if punkt is not None else ad.Value(u, v))
            uvs.append((u, v))
        return i

    # Kantenenden: Liegen die Enden zweier Parameterkurven nur fast
    # aufeinander, ist es trotzdem eine Ecke. GEMESSEN (Kundenteil Kundenmodell,
    # Prototyp 8, 10.10.2026): Bei 62 Zylindern, 3 Tori und 1 Kegel lagen
    # die Enden einer Geraden und eines Kreises in (u, v) knapp in
    # verschiedenen Rundungsstufen von `_key`. Die Ecke bekam zwei Knoten,
    # der Netzrand passte nicht mehr zur Kante, und alle 66 Flaechen wurden
    # nach BRepMesh wieder abgenommen (Dreiecke statt Quads).
    tol_u = ENDE_UV * (k["umax"] - k["umin"])
    tol_v = ENDE_UV * (k["vmax"] - k["vmin"])
    tol_3 = max(1e-6, ENDE_3D * deflection)
    enden: List[int] = []

    def ende(u, v, punkt):
        i = index.get(_key(u, v))
        if i is not None:
            return i
        for j in enden:
            uj, vj = uvs[j]
            if abs(uj - u) <= tol_u and abs(vj - v) <= tol_v and \
                    points[j].Distance(punkt) <= tol_3:
                index[_key(u, v)] = j
                return j
        i = node(u, v, punkt)
        enden.append(i)
        return i

    # Randknoten aus den Kanten
    kanten_ids = []
    for o in k["occurrences"]:
        if o["pole"]:
            continue
        rec = o["rec"]
        ids, params = [], []
        letzt = len(rec["params"]) - 1
        for n_, t in enumerate(rec["params"]):
            q = o["c2"].Value(t)
            if n_ in (0, letzt):
                ids.append(ende(q.X(), q.Y(), rec["curve"].Value(t)))
            else:
                ids.append(node(q.X(), q.Y(), rec["curve"].Value(t)))
            params.append(t)
        kanten_ids.append((o, ids, params))

    def kette(name, achse):
        """Sortierte (Wert, Knoten) einer Seite -- oder None fuer einen Pol."""
        if all(o["pole"] for o in k[name]):
            return None
        if any(o["pole"] for o in k[name]):
            raise ValueError("Seite halb Pol")
        fest = {"bottom": k["vmin"], "top": k["vmax"],
                "left": k["umin"], "right": k["umax"]}[name]
        werte = {}
        for o, ids, _p in kanten_ids:
            if not any(o is s for s in k[name]):
                continue
            for i in ids:
                u, v = uvs[i]
                werte[round(u if achse == "u" else v, 8)] = i
        return sorted(werte.items())

    unten, oben = kette("bottom", "u"), kette("top", "u")
    links, rechts = kette("left", "v"), kette("right", "v")
    if links is None or rechts is None:
        return None
    vs = [w for w, _i in links]
    if len(vs) != len(rechts) or any(abs(a - b[0]) > 1e-7
                                     for a, b in zip(vs, rechts)):
        return None
    reihen = len(vs) - 1

    def us_von(kette_):
        return [w for w, _i in kette_]

    def teilung(kette_):
        d = sorted(y[0] - x[0] for x, y in zip(kette_, kette_[1:]))
        return d[len(d) // 2] if d else 0.0
    eps = 1e-7

    if unten is None and oben is None:
        # Kugel: beide Raender sind Pole -- Teilung aus dem Radius
        radius = ad.Sphere().Radius()
        n = arc_segments(ladder(segments_needed(radius, deflection, angle)),
                         k["umax"] - k["umin"])
        u0, u1 = uvs[links[0][1]][0], uvs[rechts[0][1]][0]
        us = [u0 + (u1 - u0) * i / float(n) for i in range(n + 1)]
        gleich = True
    elif unten is None:
        us, gleich = us_von(oben), True
    elif oben is None:
        us, gleich = us_von(unten), True
    else:
        # Punkte, die fast uebereinander liegen (zwei Kantenenden dicht
        # beieinander), gelten als gleich.
        eps = max(eps, SKEW * min(teilung(unten), teilung(oben)))
        us = us_von(unten)
        ob = us_von(oben)
        gleich = len(us) == len(ob) and all(abs(a - b) <= eps
                                            for a, b in zip(us, ob))

    loops: List[Tuple[int, ...]] = []
    raster = None
    netz_dreiecke = None
    if gleich:
        # Randknoten stammen aus den Kanten (damit die Nachbarn sie
        # teilen), nur das Innere und die Pole werden neu ausgewertet.
        nu = len(us) - 1
        raster = [[None] * (nu + 1) for _ in vs]
        for j in range(len(vs)):
            raster[j][0], raster[j][nu] = links[j][1], rechts[j][1]
        if unten is not None:
            for i in range(nu + 1):
                raster[0][i] = unten[i][1]
        if oben is not None:
            for i in range(nu + 1):
                raster[reihen][i] = oben[i][1]
        for j in range(len(vs)):
            v = uvs[links[j][1]][1]
            for i in range(nu + 1):
                if raster[j][i] is None:
                    raster[j][i] = node(us[i], v)
        for j in range(reihen):
            for i in range(nu):
                loops.append((raster[j][i], raster[j][i + 1],
                              raster[j + 1][i + 1], raster[j + 1][i]))
        if k.get("merge_rows") and reihen == 2:
            # Kegel mit Naht: BRepMesh sieht zwei Reihen, ausgegeben wird
            # eine. Die Knoten der Mittelreihe bleiben ohne Polygon.
            netz_dreiecke = [d for loop in loops for d in fan(loop)]
            loops = [(raster[0][i], raster[0][i + 1],
                      raster[2][i + 1], raster[2][i]) for i in range(nu)]
    else:
        # Verschiedene Teilung oben und unten (nicht gekoppelte Kreise):
        # eine Reihe, die mit Dreiecken ausgleicht.
        if reihen == 1:
            loops = bridge_loops(unten, oben, eps)
        elif k.get("merge_rows") and reihen == 2:
            # Kegel mit Naht: BRepMesh braucht den Mittelpunkt der Naht.
            # Im Netz fuer BRepMesh liegt deshalb eine Mittelreihe mit der
            # Teilung von unten; ausgegeben wird die Bruecke unten-oben.
            vm = uvs[links[1][1]][1]
            mitte = [(u, node(u, vm)) for u, _i in unten]
            mitte[0] = (mitte[0][0], links[1][1])
            mitte[-1] = (mitte[-1][0], rechts[1][1])
            innen = [(unten[i][1], unten[i + 1][1], mitte[i + 1][1],
                      mitte[i][1]) for i in range(len(unten) - 1)]
            innen += bridge_loops(mitte, oben, eps)
            netz_dreiecke = [d for loop in innen for d in fan(loop)]
            loops = bridge_loops(unten, oben, eps)
        else:
            return None

    # Pole: Kantenzuordnung ueber die Polknoten, nach u geordnet
    for o in k["occurrences"]:
        if not o["pole"]:
            continue
        if raster is None:
            return None
        zeile = raster[0] if any(o is s for s in k["bottom"]) else raster[reihen]
        u0, u1 = o["u"]
        if abs(u1 - u0) < 1e-12:
            return None
        paare = sorted(((uvs[i][0], i) for i in zeile),
                       reverse=(u1 < u0))
        ids, params = [], []
        for u, i in paare:
            if min(u0, u1) - 1e-7 <= u <= max(u0, u1) + 1e-7:
                ids.append(i)
                params.append(o["a2"] + (o["b2"] - o["a2"])
                              * (u - u0) / (u1 - u0))
        if len(ids) < 2:
            return None
        kanten_ids.append((o, ids, params))

    dreiecke = netz_dreiecke
    if dreiecke is None:
        dreiecke = [d for loop in loops for d in fan(loop)]
    if not dreiecke:
        return None
    # Ab 1.47.5: Faecher am Pol (Kugel, Kegelspitze) als Quads, strahlen-
    # foermig um den Pol (step2.clip.pol_quads). Die Dreiecke fuer BRepMesh
    # bleiben, wie sie sind.
    from . import clip as _clip
    pol_von: Dict[int, int] = {}
    for o, ids, _p in kanten_ids:
        if o["pole"]:
            nr = len({p for p in pol_von.values()})
            for i in ids:
                pol_von[i] = nr
    if pol_von and _clip.POL_QUADS:
        ps3 = [_xyz(p) for p in points]
        pruefe = _clip._pol_pruefer(ad, ps3, uvs, pol_von,
                                    {p: 0 for p in pol_von.values()},
                                    float(deflection))
        loops, _n = _clip.pol_quads(loops, pol_von, ps3, pruefe)
    return {"points": points, "uv": uvs, "triangles": dreiecke,
            "loops": loops,
            "edges": [(o["edge"], ids, params) for o, ids, params in kanten_ids]}


# ------------------------------------------------- Vorlauf Linien (1.48.1)
#: Linien der Ebenen (step2.ebene_fluss, Stufe "ordered") ueber gerade
#: Rundungen und andere Streifen weiterfuehren: Wo eine Linie an einer
#: Geraden endet, die eine Rundung (Zylinder/Kegel, getrimmt oder als
#: Rechteck-Raster) mit der Ebene teilt, bekommt die Gerade einen Punkt, die
#: gegenueberliegende Gerade der Rundung denselben (gleiches v), und die
#: Rundung eine Querlinie dort. GEMESSEN (Testkoerper Bogenplatte,
#: 11.10.2026): Die Rundungen R1,5 entlang der Aussenkante teilten ihre
#: Geraden nur an den Enden; jede Linie der oberen Ebene musste an einer
#: Ecke enden -- die Ebene fiel auf die freie Vernetzung, an den Rundungen
#: lange spitze Dreiecke, Grenzflaeche bis 0,78 mm daneben. So macht es
#: auch ein Modeller: Die Loops laufen ueber die Rundung in die Wand.
FLUSS_VORLAUF = True
#: Punkte naeher als VORLAUF_NAH x Kantenlaenge werden einer.
VORLAUF_NAH = 0.02
#: Enden einer Rundung duerfen hoechstens diesen Anteil ihrer Laenge schraeg
#: laufen (Eckuebergang an der Bogenplatte: wenige Prozent).
STREIFEN_ENDE = 0.2
#: Geraden eines getrimmten Streifens mindestens so lang wie dieser Anteil
#: des Wegs quer (Laenge der Endkanten). GEMESSEN (11.10.2026, Geraden /
#: Weg quer): Kundenteil Kundenmodell 2,6 / 47 mm (0,055) fiel an BRepMesh;
#: Gehaeuse 5 / 18,4 mm (0,27) gekoppelt 2 704 Polygone / 0,006 mm, ohne
#: 2 604 / 0,030 mm; Lochscheibe bis herunter zu 0,16.
STREIFEN_SEITE = 0.1


def _laenge3(o, n=8) -> float:
    """Laenge der Kante eines Vorkommens im Raum (Sehnen, n Stuecke)."""
    rec = o.get("rec") or {}
    c = rec.get("curve")
    if c is None:
        return 0.0
    try:
        a, b = rec["a"], rec["b"]
        ps = [c.Value(a + (b - a) * i / float(n)) for i in range(n + 1)]
        return sum(p.Distance(q) for p, q in zip(ps, ps[1:]))
    except Exception:
        return 0.0


def _streifen_paare(getrimmt, kandidaten, flicken=()) -> Dict[int, list]:
    """Je Geraden-Rec die gegenueberliegende Gerade derselben Rundung und
    die Abbildung Kantenparameter -> Kantenparameter (ueber v)."""
    paare: Dict[int, list] = {}

    def abbildung(oa, ob):
        va0, va1 = oa["c2"].Value(oa["a2"]).Y(), oa["c2"].Value(oa["b2"]).Y()
        vb0, vb1 = ob["c2"].Value(ob["a2"]).Y(), ob["c2"].Value(ob["b2"]).Y()
        if abs(va1 - va0) < 1e-12 or abs(vb1 - vb0) < 1e-12:
            return None

        def f(t, oa=oa, ob=ob, va0=va0, va1=va1, vb0=vb0, vb1=vb1):
            v = va0 + (t - oa["a2"]) / (oa["b2"] - oa["a2"]) * (va1 - va0)
            x = (v - vb0) / (vb1 - vb0)
            if x < -1e-9 or x > 1 + 1e-9:
                return None
            return ob["a2"] + x * (ob["b2"] - ob["a2"])
        return f

    def eintragen(oa, ob):
        if oa["rec"] is None or ob["rec"] is None or oa["rec"] is ob["rec"]:
            return
        if oa["rec"].get("kind") != "line" or ob["rec"].get("kind") != "line":
            return
        f_ab, f_ba = abbildung(oa, ob), abbildung(ob, oa)
        if f_ab is None or f_ba is None:
            return
        paare.setdefault(id(oa["rec"]), []).append((oa["rec"], ob["rec"], f_ab))
        paare.setdefault(id(ob["rec"]), []).append((ob["rec"], oa["rec"], f_ba))
    from . import trim as _trim

    def quer(o, k) -> bool:
        """Endkante einer Rundung (fast) quer zur Achse? Sie darf hoechstens
        STREIFEN_ENDE der Laenge der Rundung schraeg laufen -- sonst laufen
        Querlinien (trim._querlinien) unten aus der Flaeche."""
        try:
            vs = [o["c2"].Value(o["a2"] + (o["b2"] - o["a2"]) * i / 8.0).Y() for i in range(9)]
        except Exception:
            return False
        return max(vs) - min(vs) <= STREIFEN_ENDE * max(k["vmax"] - k["vmin"], 1e-12)
    for k in getrimmt:
        if k.get("bad") or len(k["loops"]) != 1:
            continue
        linien = [o for o in _trim._occs(k, "line") if not o["seam"]]
        if len(linien) != 2:
            continue
        if abs(linien[0]["start"][0] - linien[1]["start"][0]) < 1e-9:
            continue
        # Ab 1.48.1: nur Streifen, deren Enden quer laufen (Kreis, Schnitt
        # senkrecht zur Achse, kurzer Eckuebergang). GEMESSEN (Lochscheibe,
        # 11.10.2026): Zylinder mit lang schraeg beschnittenem Ende bekamen
        # Querlinien, die unten aus der Flaeche liefen -- 30 Dreiecke je
        # Flaeche.
        if not all(quer(o, k) for o in _trim._occs(k) if o not in linien and not o["seam"]):
            continue
        # Ab 1.48.1: nur schmale Streifen (Rundung): die Geraden mindestens
        # STREIFEN_SEITE x so lang wie der Weg quer. GEMESSEN (Kundenteil
        # Kundenmodell, 11.10.2026): Halbzylinder R15, 2,6 mm hoch, oben getrimmt --
        # Querlinien von 47 mm um den Bogen, der Zylinder fiel an BRepMesh.
        quer_l = max([_laenge3(o) for o in _trim._occs(k) if o not in linien and not o["seam"]] or [0.0])
        if min(_laenge3(o) for o in linien) < STREIFEN_SEITE * quer_l:
            continue
        eintragen(linien[0], linien[1])
    for k in kandidaten:
        links = [o for o in k.get("left", ()) if o.get("rec") is not None]
        rechts = [o for o in k.get("right", ()) if o.get("rec") is not None]
        if len(links) != 1 or len(rechts) != 1:
            continue
        eintragen(links[0], rechts[0])
    # Ab 1.48.2: Rundungen als B-Spline-Zylinder (vierseitig, step2.patch,
    # k["subd_form"] aus SUBD_TEIL_BSPLINE): Geraden auf gegenueberliegenden
    # Seiten, Abbildung ueber die Hoehe laengs der Achse. GEMESSEN
    # (Bogenplatte mit B-Spline-Rundungen, 12.10.2026): sonst blieb jede
    # Rundung ein langes Quad, die Ebenen daneben bauten in Faechern ab.
    for k in flicken:
        form = k.get("subd_form")
        if not form or k.get("bad"):
            continue
        seiten = k.get("sides") or ()
        for a_, b_ in ((0, 2), (1, 3)):
            if len(seiten) != 4 or len(seiten[a_]) != 1 or len(seiten[b_]) != 1:
                continue
            oa, ob = seiten[a_][0], seiten[b_][0]
            ra, rb = oa.get("rec"), ob.get("rec")
            if ra is None or rb is None or ra is rb:
                continue
            if ra.get("kind") != "line" or rb.get("kind") != "line":
                continue
            quer_ = [o for i_ in ((1, 3) if a_ == 0 else (0, 2)) for o in seiten[i_]]
            fa, fb = _hoehe_abbildung(ra, rb, form), _hoehe_abbildung(rb, ra, form)
            if fa is None or fb is None:
                continue
            la, lb = _laenge3(oa), _laenge3(ob)
            quer_l = max([_laenge3(o) for o in quer_] or [0.0])
            if min(la, lb) < STREIFEN_SEITE * quer_l:
                continue
            if not all(_hoehe_quer(o, form, min(la, lb)) for o in quer_):
                continue
            paare.setdefault(id(ra), []).append((ra, rb, fa))
            paare.setdefault(id(rb), []).append((rb, ra, fb))
    return paare


def _hoehe(p, form) -> float:
    return sum((p[i] - form[2][i]) * form[3][i] for i in range(3))


def _hoehe_abbildung(ra, rb, form):
    """Abbildung Kantenparameter von ra -> rb ueber die Hoehe laengs der
    Achse (beide Geraden laufen laengs; None, wenn nicht)."""
    try:
        ha0, ha1 = (_hoehe(_xyz(ra["curve"].Value(t)), form) for t in (ra["a"], ra["b"]))
        hb0, hb1 = (_hoehe(_xyz(rb["curve"].Value(t)), form) for t in (rb["a"], rb["b"]))
    except Exception:
        return None
    if abs(ha1 - ha0) < 1e-9 or abs(hb1 - hb0) < 1e-9:
        return None

    def f(t, ra=ra, rb=rb, ha0=ha0, ha1=ha1, hb0=hb0, hb1=hb1):
        h = ha0 + (t - ra["a"]) / (ra["b"] - ra["a"]) * (ha1 - ha0)
        x = (h - hb0) / (hb1 - hb0)
        if x < -1e-9 or x > 1 + 1e-9:
            return None
        return rb["a"] + x * (rb["b"] - rb["a"])
    return f


def _hoehe_quer(o, form, lang) -> bool:
    """Endkante quer zur Achse (Hoehe aendert sich hoechstens um
    STREIFEN_ENDE x Laenge der Geraden)?"""
    rec = o.get("rec") or {}
    try:
        a, b = rec["a"], rec["b"]
        hs = [_hoehe(_xyz(rec["curve"].Value(a + (b - a) * i / 8.0)), form) for i in range(9)]
    except Exception:
        return False
    return max(hs) - min(hs) <= STREIFEN_ENDE * max(lang, 1e-12)


def _fluss_vorlauf(ebenen, kandidaten, getrimmt, flicken=()) -> int:
    """Linienenden der Ebenen auf Geraden von Rundungen sammeln und ueber die
    Rundung auf die Gegenseite tragen (rec["pflicht_t"]). Rueckgabe: Zahl
    der Punkte."""
    from . import ebene as _ebene
    if _ebene.STUFE != "ordered":
        return 0
    from . import ebene_fluss as _fl
    from . import ebene_raster as _er
    if not _fl.FLUSS:
        return 0
    paare = _streifen_paare(getrimmt, kandidaten, flicken)
    if not paare:
        return 0
    # Partner merken: die Ebenen (step2.ebene_raster) teilen beide Geraden
    # einer Rundung gemeinsam (dieselben Zahlen je Stueck)
    for eintraege in paare.values():
        for ra, rb, f in eintraege:
            ra.setdefault("streifen", [])
            if not any(x[0] is rb for x in ra["streifen"]):
                ra["streifen"].append((rb, f))
    alt_fest = _er._FEST_IDS
    _er._FEST_IDS = set()
    punkte: Dict[int, tuple] = {}               # id(rec) -> (rec, set(t))
    try:
        for k in ebenen:
            if k.get("bad"):
                continue
            # nur Ebenen, die das Kreuzraster nicht nimmt (dort laufen die
            # Linien ohnehin achsparallel weiter)
            if not any(id(o["rec"]) in paare for occs in k["loops"] for o in occs):
                continue
            try:
                if _er._kreuz_layout(k, boegen=False) is not None:
                    continue
                einfach = _er._einfach_layout(k)
                if einfach is not None:
                    continue
            except Exception:
                pass
            for o, t in _fl.endpunkte(k):
                rec = o["rec"]
                if id(rec) in paare:
                    punkte.setdefault(id(rec), (rec, set()))[1].add(t)
    finally:
        _er._FEST_IDS = alt_fest
    # ueber die Rundungen tragen (auch Ketten von Rundungen)
    offen = list(punkte.keys())
    runden = 0
    while offen and runden < 8:
        runden += 1
        neu = []
        for rid in offen:
            rec, ts = punkte[rid]
            for _ra, rb, f in paare.get(rid, ()):
                for t in list(ts):
                    t2 = f(t)
                    if t2 is None:
                        continue
                    eintrag = punkte.setdefault(id(rb), (rb, set()))
                    if not any(abs(t2 - x) <= 1e-9 * (abs(rb["b"] - rb["a"]) or 1.0)
                               for x in eintrag[1]):
                        eintrag[1].add(t2)
                        neu.append(id(rb))
        offen = list(dict.fromkeys(neu))
    zahl = 0
    for rec, ts in punkte.values():
        a, b = rec["a"], rec["b"]
        span = abs(b - a) or 1.0
        nah = VORLAUF_NAH * span
        innen = sorted(t for t in ts if min(abs(t - a), abs(t - b)) > nah)
        zus = []
        for t in innen:
            if zus and abs(t - zus[-1]) <= nah:
                continue
            zus.append(t)
        if zus:
            rec["pflicht_t"] = zus
            zahl += len(zus)
    return zahl


#: Ab 1.48.1 (SubD): Eine Gerade, die tangential in einen Bogen laeuft
#: (Fensterecke, Langlochende, Rundung im Umriss), bekommt einen Knoten im
#: Abstand eines Bogensegments vom Uebergang -- wie die Stuetzkante eines
#: Modellers. Sonst biegt die B-Spline am Kruemmungssprung ueber das ganze
#: lange Geradenstueck aus. GEMESSEN (Kappe, Fenster mit R3, 11.10.2026):
#: groesste Abweichung 0,082 mm an der Fensterwand 1,3 mm neben dem Bogen.
STUETZ_TANGENTE = True
#: Knick bis hierhin (Grad) gilt als tangential.
STUETZ_WINKEL = 3.0


def _stuetzpunkte(ebenen) -> int:
    """Stuetzpunkte (rec["pflicht_t"]) auf Geraden an tangentialen
    Uebergaengen zu Boegen in den Raendern der Ebenen. Rueckgabe: Zahl."""
    from . import ebene_raster as _er
    neu: Dict[int, tuple] = {}
    # nur Geraden zwischen zwei Ebenen (Fensterkante, Kante zur Wand) --
    # Geraden an Rundungen und anderen gewoelbten Flaechen teilt deren
    # Vernetzer. GEMESSEN (Kundenteil, 11.10.2026): mit Stuetzpunkten auch
    # dort fielen sieben getrimmte Zylinder auf BRepMesh zurueck.
    in_ebenen: Dict[int, int] = {}
    for k in ebenen:
        if k.get("bad"):
            continue
        for occs in k["loops"]:
            for o in occs:
                if o.get("rec") is not None:
                    in_ebenen[id(o["rec"])] = in_ebenen.get(id(o["rec"]), 0) + 1

    def richtung(pts, ende):
        a, b = (pts[-2], pts[-1]) if ende else (pts[0], pts[1])
        d = (b[0] - a[0], b[1] - a[1])
        L = math.hypot(d[0], d[1])
        return (d[0] / L, d[1] / L) if L > 0 else None

    for k in ebenen:
        if k.get("bad"):
            continue
        for occs in k["loops"]:
            try:
                u = _er._Umlauf(occs, True)
            except Exception:
                continue
            n = len(u.teile)
            if n < 2:
                continue
            for i in range(n):
                vor, nach = u.teile[i - 1], u.teile[i]
                d1, d2 = richtung(vor[3], True), richtung(nach[3], False)
                if d1 is None or d2 is None:
                    continue
                kn = math.degrees(math.acos(max(-1.0, min(1.0, d1[0] * d2[0] + d1[1] * d2[1]))))
                if kn > STUETZ_WINKEL:
                    continue
                for gerade, bogen, am_ende in ((vor, nach, True), (nach, vor, False)):
                    rg, rb = gerade[0]["rec"], bogen[0]["rec"]
                    if rg is None or rb is None or rg.get("kind") != "line" \
                            or rb.get("kind") != "circle" or not rb.get("need"):
                        continue
                    if in_ebenen.get(id(rg), 0) < 2:
                        continue
                    seg = TWO_PI * rb["radius"] / float(rb["need"])
                    t0, t1 = gerade[1], gerade[2]
                    L = abs(t1 - t0)
                    if L < 3.0 * seg:
                        continue
                    sg = 1.0 if t1 >= t0 else -1.0
                    t = (t1 - sg * seg) if am_ende else (t0 + sg * seg)
                    neu.setdefault(id(rg), (rg, []))[1].append(t)
    zahl = 0
    for rec, ts in neu.values():
        alle = sorted(set(rec.get("pflicht_t") or []) | set(ts))
        span = abs(rec["b"] - rec["a"]) or 1.0
        zus = []
        for t in alle:
            if zus and abs(t - zus[-1]) <= 1e-6 * span:
                continue
            zus.append(t)
        zahl += len(zus) - len(rec.get("pflicht_t") or [])
        rec["pflicht_t"] = zus
    return zahl


def _mit_pflicht(rec) -> List[float]:
    """Teilung einer Geraden: Enden und Vorlauf-Punkte (aufsteigend von a
    nach b)."""
    a, b = rec["a"], rec["b"]
    innen = sorted(rec["pflicht_t"], reverse=b < a)
    return [a] + innen + [b]
