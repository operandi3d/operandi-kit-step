"""step2.symmetrie -- symmetrische Teile symmetrisch vernetzen (qk_cad 1.51).

Rueckmeldung (12.10.2026, nach 1.48.3): "koennten symmetrische Teile symmetrisch
gemesht werden (auch wenn es erst nach dem seperieren der Details
symmetrisch wird)?"

Wie ein Modeller: eine Seite bauen, spiegeln. Hier je Paar gespiegelter
CAD-Flaechen (Flaeche f auf Seite A, ihr Spiegelbild g auf Seite B):

1. **Spiegelebene** (`ebene`): Paare gleicher Flaechen (Art, Flaecheninhalt,
   Hauptmomente) stimmen fuer die Mittelebene ihrer Schwerpunkte, gewichtet
   mit der Flaeche (wie die Studie `mac_sym5.py`, 1.49). Von den besten
   Kandidaten gilt die Ebene mit der groessten gepaarten Flaeche.
2. **Flaechenpaare** (`paare`): gleiche Art, Flaeche bis 1 %, gespiegelter
   Schwerpunkt; jede Kante von f hat genau eine Kante von g, auf der die
   gespiegelten Stichproben liegen (1:1, Toleranz `TOL_FAKTOR` x
   Deflection). Ohne Naht und ohne Pol (Kanten doppelt bzw. entartet):
   Bohrungen, Wellen und Kugeln bleiben beim Planer, bekommen aber die
   gespiegelte Teilung ihrer Raender (siehe 4.).
3. **Erster Lauf** wie bisher. Danach je Paar das Netz der besseren Seite
   (`vorgaben`: weniger Dreiecke ueber alle Paare; eine Seite fuer alle, sonst
   passen die Kanten zwischen zwei Paaren nicht) gespiegelt auf die andere
   Flaeche gelegt (`spiegel_netz`): Randpunkte ueber ihre Kante (Parameter
   durch Projektion des gespiegelten Punkts), innere Punkte gespiegelt und
   auf die Flaeche projiziert, Umlauf nach der Normale der Zielflaeche.
4. **Zweiter Lauf** (`step2.grid.premesh(..., vorgabe=...)`): Beide Flaechen
   jedes Paars sind vorgegeben, ihre Kanten haben eine feste Teilung; alle
   anderen Flaechen richten sich danach wie nach anderen Rasterflaechen.
5. **Rueckfall**: Wird eine vorgegebene Flaeche wieder abgenommen (BRepMesh
   hat eine Kante neu geteilt) oder liegt eine grobe SubD-Kante an einer
   Flaeche ohne Raster, gilt der erste Lauf (`step2.obj.tessellate`).

Das Netz in sich ist erst danach symmetrisch, wenn die Rueckrechnung
(step2.subd) auf einem symmetrischen Netz laeuft -- sie ist linear und
deterministisch.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

#: Hochzaehlen, wenn sich das Ergebnis bei gleicher Einstellung aendert.
SYM_REV = 1

#: Ein- und ausschalten (nur Modus Quads/SubD mit Raster; zum Vergleich).
AN = True
#: Toleranz der Paarung (Kanten und Punkte) als Anteil der Deflection, mit
#: der der Planer vernetzt (im SubD-Modus Toleranz x Kaefig). GEMESSEN
#: (Kundenmodell, 12.10.2026, Dreiecksmitten gespiegelt gegen das Netz): Die
#: Kuppelhaelften Teil (B-Spline, f0018/f0137, f0158/f0160) weichen
#: bis 0,04 mm voneinander ab -- gespiegelt konstruiert, aber nicht genau.
TOL_FAKTOR = 0.25
TOL_MIN = 1e-3
#: Flaecheninhalt gleich bis zu diesem Anteil.
FLAECHE_REL = 0.01
#: Mindestens dieser Anteil der Gesamtflaeche muss in Paaren liegen, sonst
#: gilt das Teil nicht als symmetrisch.
MIN_ANTEIL = 0.02
#: So viele Ebenen-Kandidaten werden bewertet.
KANDIDATEN = 4
#: Hoechstens so viele Flaechen werden je Gruppe (Art, Flaeche) verglichen.
GRUPPE_MAX = 80


class SymmetrieFehler(Exception):
    pass


# ------------------------------------------------------------- Kernel-Hilfen
def _occ():
    from .occ import cls, const, static
    return cls, const, static


def _h(s) -> int:
    try:
        return hash(s)
    except TypeError:
        return s.HashCode(2147483647)


def _xyz(p) -> Tuple[float, float, float]:
    return (p.X(), p.Y(), p.Z())


def _flaechen(shape) -> list:
    cls, const, static = _occ()
    Ex = cls("TopExp", "TopExp_Explorer")
    FACE = const("TopAbs", "TopAbs_FACE", "TopAbs_ShapeEnum")
    asF = static("TopoDS", "TopoDS", "Face")
    out, idx = [], {}
    ex = Ex(shape, FACE)
    while ex.More():
        f = asF(ex.Current())
        ex.Next()
        from .grid import _ohne_lage
        k = _ohne_lage(f)
        if any(f.IsPartner(g) for g in idx.get(k, ())):
            continue
        idx.setdefault(k, []).append(f)
        out.append(f)
    return out


def _daten(face) -> dict:
    """Art, Flaeche, Schwerpunkt, Hauptmomente (um den Schwerpunkt)."""
    import numpy as np
    cls, const, static = _occ()
    GProp = cls("GProp", "GProp_GProps")
    sprop = static("BRepGProp", "BRepGProp", "SurfaceProperties")
    Surf = cls("BRepAdaptor", "BRepAdaptor_Surface")
    g = GProp()
    sprop(face, g)
    c = g.CentreOfMass()
    m = g.MatrixOfInertia()
    I = np.array([[m.Value(i, j) for j in (1, 2, 3)] for i in (1, 2, 3)])
    try:
        art = Surf(face, True).GetType()
    except Exception:
        art = None
    return {"art": art, "A": abs(g.Mass()), "C": np.array(_xyz(c)),
            "mom": np.sort(np.linalg.eigvalsh(I))}


def spiegel_punkt(p, n, d):
    """Punkt (Tupel oder numpy) an der Ebene n.x = d spiegeln."""
    s = 2.0 * (p[0] * n[0] + p[1] * n[1] + p[2] * n[2] - d)
    return (p[0] - s * n[0], p[1] - s * n[1], p[2] - s * n[2])


# ------------------------------------------------------------ Spiegelebene
def _kandidaten(D, tol_a: float = 1e-3) -> list:
    """Ebenen aus Paaren gleicher Flaechen (Art, Flaeche, Hauptmomente):
    Mittelsenkrechte der Schwerpunkte, gewichtet mit der Flaeche.
    Rueckgabe [(Gewicht, n, d)] absteigend."""
    import numpy as np
    gruppen: Dict[tuple, list] = {}
    for i, d in enumerate(D):
        if d["A"] <= 0.0:
            continue
        key = (str(d["art"]), int(round(math.log(max(d["A"], 1e-12)) / 2e-3)))
        gruppen.setdefault(key, []).append(i)
    stimmen: Dict[tuple, list] = {}
    for key, ids in gruppen.items():
        nb = (ids + gruppen.get((key[0], key[1] + 1), []))[:GRUPPE_MAX]
        for i in ids[:GRUPPE_MAX]:
            di = D[i]
            for j in nb:
                if j <= i:
                    continue
                dj = D[j]
                if abs(di["A"] - dj["A"]) > tol_a * di["A"] + 1e-9:
                    continue
                mn = np.linalg.norm(di["mom"])
                if np.linalg.norm(di["mom"] - dj["mom"]) > 1e-3 * mn + 1e-12:
                    continue
                v = di["C"] - dj["C"]
                l_ = float(np.linalg.norm(v))
                if l_ < 1e-6:
                    continue
                n = v / l_
                k = int(np.argmax(np.abs(n)))
                if n[k] < 0:
                    n = -n
                d0 = float(n @ (0.5 * (di["C"] + dj["C"])))
                key2 = tuple(np.round(n, 3)) + (round(d0, 2),)
                e = stimmen.setdefault(key2, [0.0, np.zeros(3), 0.0, 0])
                e[0] += di["A"]
                e[1] += n * di["A"]
                e[2] += d0 * di["A"]
                e[3] += di["A"]
    out = []
    for _key, (w, ns, ds_, a_) in stimmen.items():
        n = ns / max(np.linalg.norm(ns), 1e-30)
        out.append((w, n, ds_ / max(a_, 1e-30)))
    out.sort(key=lambda t: -t[0])
    return out[:KANDIDATEN]


def _partner(D, n, d, tol_c) -> Dict[int, int]:
    """Schneller Partner je Flaeche (Art, Flaeche, gespiegelter Schwerpunkt),
    auch sich selbst."""
    import numpy as np
    q = max(tol_c, 1e-9) * 2.0
    eimer: Dict[tuple, list] = {}
    for j, e in enumerate(D):
        eimer.setdefault(tuple(np.floor(e["C"] / q).astype(int)), []).append(j)
    out = {}
    for i, e in enumerate(D):
        cs = np.array(spiegel_punkt(e["C"], n, d))
        k = np.floor(cs / q).astype(int)
        best = None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for j in eimer.get((k[0] + dx, k[1] + dy, k[2] + dz), ()):
                        f = D[j]
                        if f["art"] != e["art"]:
                            continue
                        if abs(f["A"] - e["A"]) > FLAECHE_REL * max(e["A"], 1e-12):
                            continue
                        dd = float(np.linalg.norm(f["C"] - cs))
                        if dd <= tol_c and (best is None or dd < best[0]):
                            best = (dd, j)
        if best is not None:
            out[i] = best[1]
    return out


# ---------------------------------------------------------------- Kanten
def _kanten(face) -> Optional[list]:
    """Kanten einer Flaeche oder None (Naht, Pol, doppelte Kante)."""
    cls, const, static = _occ()
    Ex = cls("TopExp", "TopExp_Explorer")
    EDGE = const("TopAbs", "TopAbs_EDGE", "TopAbs_ShapeEnum")
    asE = static("TopoDS", "TopoDS", "Edge")
    degenerated = static("BRep", "BRep_Tool", "Degenerated")
    out = []
    ex = Ex(face, EDGE)
    while ex.More():
        e = asE(ex.Current())
        ex.Next()
        if degenerated(e):
            return None
        if any(e.IsSame(x) for x in out):
            return None
        out.append(e)
    return out


def _kurve(edge):
    return _kl("BRepAdaptor.BRepAdaptor_Curve")(edge)


_KL: Dict[str, object] = {}


def _kl(name):
    """Klassen einmal holen (der Import je Aufruf kostete 1 s je Teil)."""
    k = _KL.get(name)
    if k is None:
        cls, const, static = _occ()
        mod, _, nm = name.partition(".")
        k = _KL[name] = cls(mod, nm)
    return k


def projiziere_kurve(c, p, hint=None) -> Tuple[float, float]:
    """(Parameter, Abstand) des naechsten Punkts der Kurve (Adapter) zu p,
    Enden eingeschlossen."""
    gp_Pnt = _kl("gp.gp_Pnt")
    a, b = c.FirstParameter(), c.LastParameter()
    P = gp_Pnt(*p)
    best = None
    for t in (a, b):
        dd = P.Distance(c.Value(t))
        if best is None or dd < best[1]:
            best = (t, dd)
    gefunden = False
    try:
        x = _kl("Extrema.Extrema_ExtPC")(P, c, 1e-10)
        if x.IsDone():
            for i in range(1, x.NbExt() + 1):
                t = x.Point(i).Parameter()
                if t < min(a, b) - 1e-12 or t > max(a, b) + 1e-12:
                    continue
                gefunden = True
                dd = math.sqrt(max(x.SquareDistance(i), 0.0))
                if dd < best[1] - 1e-12:
                    best = (t, dd)
    except Exception:
        pass
    if not gefunden:
        # Rueckfall nur, wenn Extrema nichts findet: Stichproben und
        # Eingabelung
        n = 64
        ts = [a + (b - a) * i / float(n) for i in range(n + 1)]
        ds = [P.Distance(c.Value(t)) for t in ts]
        i = min(range(n + 1), key=lambda j: ds[j])
        lo, hi = ts[max(0, i - 1)], ts[min(n, i + 1)]
        for _ in range(60):
            m1, m2 = lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0
            if P.Distance(c.Value(m1)) <= P.Distance(c.Value(m2)):
                hi = m2
            else:
                lo = m1
        t = 0.5 * (lo + hi)
        dd = P.Distance(c.Value(t))
        if dd < best[1]:
            best = (t, dd)
    return best


class _Rand:
    """Kanten einer Flaeche mit Stichproben (fuer schnelle Abstaende)."""

    def __init__(self, kanten, n_proben: int = 24):
        self.kanten = []
        for e in kanten:
            c = _kurve(e)
            a, b = c.FirstParameter(), c.LastParameter()
            ps = [_xyz(c.Value(a + (b - a) * k / float(n_proben)))
                  for k in range(n_proben + 1)]
            luecke = max(math.sqrt(sum((p[i] - q[i]) ** 2 for i in range(3)))
                         for p, q in zip(ps, ps[1:]))
            lo = [min(p[i] for p in ps) for i in range(3)]
            hi = [max(p[i] for p in ps) for i in range(3)]
            self.kanten.append((e, c, ps, luecke, lo, hi))

    def naechste(self, p, tol):
        """[(Index, Kante, Kurve, Parameter, Abstand)] aller Kanten bis `tol`."""
        out = []
        for k, (e, c, ps, luecke, lo, hi) in enumerate(self.kanten):
            grenze = tol + luecke
            if any(p[i] < lo[i] - grenze or p[i] > hi[i] + grenze for i in range(3)):
                continue
            dmin = min(math.sqrt(sum((p[i] - q[i]) ** 2 for i in range(3))) for q in ps)
            if dmin > tol + luecke:
                continue
            t, dd = projiziere_kurve(c, p)
            if dd <= tol:
                out.append((k, e, c, t, dd))
        return out


def _rand_passt(Ei, Ej, n, d, tol) -> bool:
    """Liegt der gespiegelte Rand von Ei auf dem Rand von Ej und umgekehrt
    (Stichproben je Kante)? Kanten duerfen verschieden geteilt sein (eine
    Kante hier, zwei dort -- so schreiben viele STEP-Exporte die Haelften)."""
    if Ei is None or Ej is None:
        return False
    for A_, B_ in ((Ei, Ej), (Ej, Ei)):
        rand_b = _Rand(B_)
        for e in A_:
            c = _kurve(e)
            a, b = c.FirstParameter(), c.LastParameter()
            for k in range(9):
                q = spiegel_punkt(_xyz(c.Value(a + (b - a) * k / 8.0)), n, d)
                if not rand_b.naechste(q, tol):
                    return False
    return True


# ---------------------------------------------------------------- Paare
class Symmetrie:
    """Ergebnis von `finde`: Ebene n.x = d, Paare [(f, g, Kantenpaare)]."""

    def __init__(self, n, d, tol):
        self.n = tuple(float(x) for x in n)
        self.d = float(d)
        self.tol = float(tol)
        self.paare: List[tuple] = []
        self.stats: Dict[str, object] = {}

    def spiegel(self, p):
        return spiegel_punkt(p, self.n, self.d)

    def seite(self, p) -> float:
        return p[0] * self.n[0] + p[1] * self.n[1] + p[2] * self.n[2] - self.d


def finde(shape, deflection: float) -> Optional[Symmetrie]:
    """Spiegelebene und Flaechenpaare einer Form -- oder None."""
    import numpy as np
    faces = _flaechen(shape)
    if len(faces) < 2:
        return None
    D = [_daten(f) for f in faces]
    A = sum(x["A"] for x in D)
    if A <= 0.0:
        return None
    C = np.array([x["C"] for x in D])
    diag = float(np.linalg.norm(C.max(axis=0) - C.min(axis=0))) or 1.0
    tol = max(TOL_MIN, TOL_FAKTOR * float(deflection), 1e-5 * diag)
    tol_c = max(4.0 * tol, 1e-3 * diag)
    best = None
    for _w, n, d in _kandidaten(D):
        p = _partner(D, n, d, tol_c)
        a_paar = sum(D[i]["A"] for i, j in p.items() if j != i and p.get(j) == i)
        if best is None or a_paar > best[0]:
            best = (a_paar, n, d, p)
    if best is None or best[0] < MIN_ANTEIL * A:
        return None
    a_paar, n, d, p = best
    sym = Symmetrie(n, d, tol)
    sym.stats.update({"ebene": [round(float(x), 4) for x in n] + [round(float(d), 4)],
                      "kandidat_anteil": round(a_paar / A, 3)})
    gesehen = set()
    abgelehnt = 0
    for i in range(len(faces)):
        j = p.get(i)
        if j is None or j == i or p.get(j) != i or i in gesehen or j in gesehen:
            continue
        gesehen.update((i, j))
        if abs(sym.seite(D[i]["C"])) <= tol:
            abgelehnt += 1
            continue
        try:
            Ei, Ej = _kanten(faces[i]), _kanten(faces[j])
            ok = _rand_passt(Ei, Ej, sym.n, sym.d, tol)
        except Exception:
            ok = False
        if not ok:
            abgelehnt += 1
            continue
        # f auf der Seite mit negativem Abstand zuerst; dazu die Kanten beider
        if sym.seite(D[i]["C"]) < 0.0:
            sym.paare.append((faces[i], faces[j], (Ei, Ej)))
        else:
            sym.paare.append((faces[j], faces[i], (Ej, Ei)))
    sym.stats["paare"] = len(sym.paare)
    sym.stats["paare_abgelehnt"] = abgelehnt
    sym.stats["anteil"] = round(sum(_daten(f)["A"] for f, _g, _k in sym.paare) * 2.0 / A, 3)
    if not sym.paare:
        return None
    return sym


# ------------------------------------------------------- Netz einer Flaeche
def netz_aus_form(face, eintrag) -> Optional[dict]:
    """Das Netz, das der Planer auf `face` gelegt hat (aus der Triangulierung
    und dem Plan-Eintrag), im Format der Bauverfahren -- oder None."""
    cls, const, static = _occ()
    TopLoc = cls("TopLoc", "TopLoc_Location")
    tri_of = static("BRep", "BRep_Tool", "Triangulation")
    poly_on_tri = static("BRep", "BRep_Tool", "PolygonOnTriangulation")
    _f, n_nodes, n_tris, loops, je = eintrag
    loc = TopLoc()
    tri = tri_of(face, loc)
    if tri is None or tri.NbNodes() != n_nodes or tri.NbTriangles() != n_tris:
        return None
    if not tri.HasUVNodes():
        return None
    trsf = loc.Transformation()
    punkte = [tri.Node(i).Transformed(trsf) for i in range(1, n_nodes + 1)]
    uv = []
    for i in range(1, n_nodes + 1):
        q = tri.UVNode(i)
        uv.append((q.X(), q.Y()))
    dreiecke = []
    for i in range(1, n_tris + 1):
        a, b, c = tri.Triangle(i).Get()
        dreiecke.append((a - 1, b - 1, c - 1))
    # jedes Vorkommen einer Kante (Naht zweimal, je mit ihrem Polygon; auch
    # entartete Kanten an Polen)
    Ex = cls("TopExp", "TopExp_Explorer")
    EDGE = const("TopAbs", "TopAbs_EDGE", "TopAbs_ShapeEnum")
    asE = static("TopoDS", "TopoDS", "Edge")
    kanten = []
    ex = Ex(face, EDGE)
    while ex.More():
        e = asE(ex.Current())
        ex.Next()
        poly = poly_on_tri(e, tri, loc)
        if poly is None or not poly.HasParameters():
            return None
        ids = [poly.Node(i) - 1 for i in range(1, poly.NbNodes() + 1)]
        ts = [poly.Parameter(i) for i in range(1, poly.NbNodes() + 1)]
        kanten.append((e, ids, ts))
    netz = {"points": punkte, "uv": uv, "triangles": dreiecke,
            "loops": [tuple(l) for l in loops], "edges": kanten}
    if je.get("quads") is not None:
        netz["loops_quads"] = [tuple(l) for l in je["quads"]]
    return netz


def _flip(loops) -> list:
    out = []
    for l in loops:
        if len(l) <= 4:
            out.append(tuple(reversed(l)))
        else:
            out.append((l[0],) + tuple(reversed(l[1:])))
    return out


#: Ein Eckpunkt der Zielflaeche, an dem die Quelle keinen Punkt hat (Kante
#: dort anders geteilt, Anfang eines ganzen Kreises), bekommt den naechsten
#: Randpunkt, wenn der hoechstens so weit weg ist (Anteil seines kuerzesten
#: Randabschnitts).
FANG_ANTEIL = 0.35


def _rand_abbilden(netz, Ej, sym, tol):
    """Randpunkte des Netzes von f gespiegelt auf die Kanten `Ej` von g.
    Rueckgabe [(Kante von g, Knoten, Parameter)] und die Knoten, die auf
    einen Eckpunkt gezogen wurden. Kanten duerfen verschieden geteilt sein;
    jeder Randabschnitt von f muss genau einmal auf einer Kante von g liegen."""
    rand_q: Dict[int, tuple] = {}
    segs: Dict[tuple, int] = {}
    nachbar: Dict[int, list] = {}
    for e_f, ids, ts in netz["edges"]:
        c_f = _kurve(e_f)
        for i, t in zip(ids, ts):
            if i not in rand_q:
                rand_q[i] = sym.spiegel(_xyz(c_f.Value(t)))
        for u, v in zip(ids, ids[1:]):
            segs[(min(u, v), max(u, v))] = 0
            nachbar.setdefault(u, []).append(v)
            nachbar.setdefault(v, []).append(u)

    def dist(p, q):
        return math.sqrt(sum((p[i] - q[i]) ** 2 for i in range(3)))
    rand_g = _Rand(Ej)
    # Eckpunkte von g: je einer ein Knoten. Kurvenenden an einer Ecke liegen
    # nicht genau aufeinander (GEMESSEN Kundenmodell, 10.10.2026: bis 0,00072 mm).
    gleich = 0.25 * tol
    ecken: List[tuple] = []                 # (Punkt, Knoten)
    gezogen = []
    for e, c, ps, _l, _lo, _hi in rand_g.kanten:
        for t in (c.FirstParameter(), c.LastParameter()):
            v = _xyz(c.Value(t))
            if any(dist(v, w) <= gleich for w, _i in ecken):
                continue
            i_best = min(rand_q, key=lambda i: dist(rand_q[i], v))
            dd = dist(rand_q[i_best], v)
            if dd > tol:
                kurz = min((dist(rand_q[i_best], rand_q[j]) for j in nachbar.get(i_best, ())),
                           default=0.0)
                if dd > FANG_ANTEIL * kurz:
                    raise SymmetrieFehler("Eckpunkt ohne Randpunkt (%.3f mm)" % dd)
                gezogen.append(i_best)
            if any(i == i_best for _w, i in ecken):
                raise SymmetrieFehler("zwei Eckpunkte auf einem Randpunkt")
            ecken.append((v, i_best))
    ecke_von = {i: w for w, i in ecken}
    # innere Randpunkte je Kante von g
    auf: Dict[int, list] = {k: [] for k in range(len(rand_g.kanten))}
    for i, q in rand_q.items():
        if i in ecke_von:
            continue
        tr = rand_g.naechste(q, tol)
        if len(tr) != 1:
            raise SymmetrieFehler("Randpunkt %s Kanten" % ("auf keiner" if not tr else "auf mehreren"))
        k, _e, _c, t, _dd = tr[0]
        auf[k].append((t, i))
    out = []
    for k, (e, c, ps, _l, _lo, _hi) in enumerate(rand_g.kanten):
        a, b = c.FirstParameter(), c.LastParameter()
        va, vb = _xyz(c.Value(a)), _xyz(c.Value(b))
        ia = min(ecken, key=lambda x: dist(x[0], va))[1]
        ib = min(ecken, key=lambda x: dist(x[0], vb))[1]
        innen = sorted(auf[k])
        ids = [ia] + [i for _t, i in innen] + [ib]
        ts = [a] + [t for t, _i in innen] + [b]
        for x, y in zip(ts, ts[1:]):
            if not y > x:
                raise SymmetrieFehler("Teilung nicht steigend")
        for u, v in zip(ids, ids[1:]):
            key = (min(u, v), max(u, v))
            if key not in segs:
                raise SymmetrieFehler("Rand passt nicht")
            segs[key] += 1
        out.append((e, ids, ts))
    if any(n_ != 1 for n_ in segs.values()):
        raise SymmetrieFehler("Rand passt nicht")
    return out, gezogen


def spiegel_netz(netz, face_f, face_g, kanten_g, sym, tol,
                 kanten_cache=None) -> dict:
    """Netz von `face_f` gespiegelt auf `face_g` (Paar aus `finde`;
    `kanten_g`: die Kanten von g)."""
    cls, const, static = _occ()
    gp_Pnt = cls("gp", "gp_Pnt")
    Curve2d = cls("BRepAdaptor", "BRepAdaptor_Curve2d")
    Surf = cls("BRepAdaptor", "BRepAdaptor_Surface")
    SAS = cls("ShapeAnalysis", "ShapeAnalysis_Surface")
    surface_of = static("BRep", "BRep_Tool", "Surface")
    uvbounds = static("BRepTools", "BRepTools", "UVBounds")
    n_nodes = len(netz["points"])
    uv_g: List[Optional[Tuple[float, float]]] = [None] * n_nodes
    pt_g: List[Optional[object]] = [None] * n_nodes
    kanten_g_netz, gezogen = _rand_abbilden(netz, kanten_g, sym, tol)
    for e_g, ids_g, ts_g in kanten_g_netz:
        c2 = Curve2d(e_g, face_g)
        c3 = _kurve(e_g)
        for i, t in zip(ids_g, ts_g):
            q = c2.Value(t)
            uv_g[i] = (q.X(), q.Y())
            pt_g[i] = c3.Value(t)
    kanten_g = kanten_g_netz
    # innere Punkte: gespiegelt, auf die Flaeche projiziert
    S = surface_of(face_g)
    sas = SAS(S)
    ad = Surf(face_g, True)
    umin, umax, vmin, vmax = uvbounds(face_g)
    pu = ad.IsUPeriodic()
    pv = ad.IsVPeriodic()
    per_u = ad.UPeriod() if pu else None
    per_v = ad.VPeriod() if pv else None

    def in_bereich(x, lo, hi, per):
        if per is None:
            return x
        while x < lo - 1e-9 * per:
            x += per
        while x > hi + 1e-9 * per:
            x -= per
        return x
    for i, p in enumerate(netz["points"]):
        if uv_g[i] is not None:
            continue
        q = sym.spiegel(_xyz(p))
        P = gp_Pnt(*q)
        w = sas.ValueOfUV(P, 1e-9)
        u = in_bereich(w.X(), umin, umax, per_u)
        v = in_bereich(w.Y(), vmin, vmax, per_v)
        X = ad.Value(u, v)
        if X.Distance(P) > tol:
            raise SymmetrieFehler("Punkt %.4f mm neben der Flaeche" % X.Distance(P))
        uv_g[i] = (u, v)
        pt_g[i] = X
    # Umlauf: Normale der Dreiecke gegen die Normale der Zielflaeche (u x v)
    gp_Vec = cls("gp", "gp_Vec")
    stimmen = 0
    for a, b, c in netz["triangles"][:: max(1, len(netz["triangles"]) // 25)]:
        pa, pb, pc = (_xyz(pt_g[k]) for k in (a, b, c))
        u1 = [pb[k] - pa[k] for k in range(3)]
        u2 = [pc[k] - pa[k] for k in range(3)]
        nt = (u1[1] * u2[2] - u1[2] * u2[1], u1[2] * u2[0] - u1[0] * u2[2],
              u1[0] * u2[1] - u1[1] * u2[0])
        um = sum(uv_g[k][0] for k in (a, b, c)) / 3.0
        vm = sum(uv_g[k][1] for k in (a, b, c)) / 3.0
        X = gp_Pnt()
        du, dv = gp_Vec(), gp_Vec()
        ad.D1(um, vm, X, du, dv)
        ns = du.Crossed(dv)
        s = nt[0] * ns.X() + nt[1] * ns.Y() + nt[2] * ns.Z()
        if s > 0:
            stimmen += 1
        elif s < 0:
            stimmen -= 1
    drehen = stimmen < 0
    dreiecke = [(a, c, b) if drehen else (a, b, c) for a, b, c in netz["triangles"]]
    loops = _flip(netz["loops"]) if drehen else list(netz["loops"])
    out = {"points": pt_g, "uv": uv_g, "triangles": dreiecke, "loops": loops,
           "edges": kanten_g, "gespiegelt": True, "gezogen": len(gezogen)}
    if netz.get("loops_quads") is not None:
        out["loops_quads"] = _flip(netz["loops_quads"]) if drehen else list(netz["loops_quads"])
    return out


# --------------------------------------------------------------- Vorgaben
class Vorgabe:
    """Vorgegebene Flaechen fuer den zweiten Lauf des Planers: Netz je
    Flaeche und feste Teilung ihrer Kanten (`kante`)."""

    def __init__(self) -> None:
        self.flaechen: List[tuple] = []          # (Flaeche, Netz, Modus)
        self.paare: List[tuple] = []             # (f, Netz f, Modus, g, Netz g, Modus)
        self.einzeln: List[tuple] = []           # (Flaeche, Netz, Modus): erster Lauf
        self._ohne: Dict[int, list] = {}         # Flaechen nur fuer BRepMesh
        self._kanten: Dict[int, list] = {}       # Kante -> [(Kante, Parameter)]
        self._fl: Dict[int, list] = {}
        self.grob: list = []                     # grob geteilte Kanten (SubD)
        self._kreise: Dict[int, list] = {}       # Kante -> [(Kante, n je Vollkreis)]

    def kreis_n(self, edge) -> Optional[int]:
        """Segmente je Vollkreis eines vorgegebenen Kreises (erster Lauf)."""
        for e, n in self._kreise.get(_h(edge), ()):
            if e.IsSame(edge):
                return n
        return None

    def kreis_setzen(self, edge, n) -> None:
        if n and self.kreis_n(edge) is None:
            self._kreise.setdefault(_h(edge), []).append((edge, int(n)))

    def ohne(self, weg) -> Optional["Vorgabe"]:
        """Dieselben Vorgaben ohne die Paare, zu denen eine der Flaechen
        `weg` gehoert -- oder None, wenn keine bleibt."""
        neu = Vorgabe()
        for f, nf, jf, g, ng, jg in self.paare:
            if any(f.IsPartner(x) or g.IsPartner(x) for x in weg):
                continue
            neu.paar(f, nf, jf, g, ng, jg)
        if neu.paare:
            for f, nf, jf in self.einzeln:
                if any(f.IsPartner(x) for x in weg):
                    continue
                neu.einzel(f, nf, jf)
        neu.grob = [e for e in self.grob if neu.kante(e) is not None]
        neu._kreise = self._kreise
        return neu if neu.paare else None

    def kante(self, edge) -> Optional[list]:
        for e, ts in self._kanten.get(_h(edge), ()):
            if e.IsSame(edge):
                return ts
        return None

    def gegeben(self, face) -> bool:
        from .grid import _ohne_lage
        return any(face.IsPartner(f) for f in self._fl.get(_ohne_lage(face), ()))

    def _passt(self, netz) -> bool:
        for e, _ids, ts in netz["edges"]:
            alt = self.kante(e)
            if alt is None:
                continue
            if len(alt) != len(ts):
                return False
            w = max(1e-12, abs(ts[-1] - ts[0]))
            if not (all(abs(p - q) <= 1e-9 * w for p, q in zip(alt, ts)) or
                    all(abs(p - q) <= 1e-9 * w for p, q in zip(alt, reversed(ts)))):
                return False
        return True

    def paar(self, f, netz_f, je_f, g, netz_g, je_g) -> bool:
        """Beide Flaechen eines Paars aufnehmen -- nur wenn ihre Kanten zu
        den schon vorhandenen passen."""
        if not self._passt(netz_f) or not self._passt(netz_g):
            return False
        # untereinander (gemeinsame Kante in der Spiegelebene)
        tmp = Vorgabe()
        tmp._add(f, netz_f, je_f)
        if not tmp._passt(netz_g):
            return False
        self._add(f, netz_f, je_f)
        self._add(g, netz_g, je_g)
        self.paare.append((f, netz_f, je_f, g, netz_g, je_g))
        return True

    def auslassen(self, face) -> bool:
        """Flaeche, die der Planer nicht anfasst (BRepMesh vernetzt sie)."""
        from .grid import _ohne_lage
        return any(face.IsPartner(f) for f in self._ohne.get(_ohne_lage(face), ()))

    def einzel(self, face, netz, je) -> bool:
        """Eine Flaeche mit ihrem Netz aus dem ersten Lauf vorgeben (sie
        wird nicht neu vernetzt) -- nur wenn ihre Kanten passen."""
        if not self._passt(netz):
            return False
        self._add(face, netz, je)
        self.einzeln.append((face, netz, je))
        return True

    def _add(self, face, netz, je) -> None:
        from .grid import _ohne_lage
        self.flaechen.append((face, netz, dict(je)))
        self._fl.setdefault(_ohne_lage(face), []).append(face)
        for e, _ids, ts in netz["edges"]:
            if self.kante(e) is None:
                self._kanten.setdefault(_h(e), []).append((e, list(ts)))


def _pole(loops) -> int:
    """Innere Punkte eines Flaechennetzes mit Wertigkeit != 4 (Rand: Kanten,
    die nur ein Polygon hat)."""
    kanten: Dict[tuple, int] = {}
    nb: Dict[int, set] = {}
    for l in loops:
        for i in range(len(l)):
            a, b = l[i], l[(i + 1) % len(l)]
            k = (min(a, b), max(a, b))
            kanten[k] = kanten.get(k, 0) + 1
            nb.setdefault(a, set()).add(b)
            nb.setdefault(b, set()).add(a)
    rand = {v for k, c in kanten.items() if c == 1 for v in k}
    return sum(1 for v, s_ in nb.items() if v not in rand and len(s_) != 4)


def _guete(eintrag) -> Tuple[int, int, int]:
    """(Dreiecke + N-Gons, Polygone, innere Pole) eines Plan-Eintrags."""
    loops = eintrag[3]
    return (sum(1 for l in loops if len(l) == 3) + sum(1 for l in loops if len(l) > 4),
            len(loops), _pole(loops))


def _kosten1(q) -> float:
    """Kosten eines Flaechennetzes wie bei den freien Ebenen, dazu die Pole:
    Polygone + 4 x (Dreiecke + N-Gons) + Pole."""
    return q[1] + 4 * q[0] + q[2]


def _kreise_merken(vg, kreise1, netz_f, netz_g) -> None:
    """Segmente je Vollkreis (erster Lauf) fuer die Kreise beider Flaechen:
    Seite A direkt, Seite B ueber die gemeinsamen Randknoten."""
    def n_von(e):
        for x, n in kreise1.get(_h(e), ()):
            if x.IsSame(e):
                return n
        return None
    knoten_n = {}
    for e, ids, _ts in netz_f["edges"]:
        n = n_von(e)
        if n:
            vg.kreis_setzen(e, n)
            for i in ids[1:-1]:
                knoten_n[i] = n
    for e, ids, _ts in netz_g["edges"]:
        ns = [knoten_n[i] for i in ids[1:-1] if i in knoten_n]
        if ns:
            vg.kreis_setzen(e, max(set(ns), key=ns.count))


def _seiten_je_verbund(eintraege) -> List[int]:
    """Seite (0: f, 1: g) je Paar, gleich fuer alle Paare eines Verbunds
    (Paare, deren Flaechen eine Kante teilen)."""
    n = len(eintraege)
    eltern = list(range(n))

    def finde_(i):
        while eltern[i] != i:
            eltern[i] = eltern[eltern[i]]
            i = eltern[i]
        return i
    kante_von: Dict[int, list] = {}
    for i, (f, g, kp, _ef, _eg) in enumerate(eintraege):
        for kanten in kp:
            for e in kanten:
                eimer = kante_von.setdefault(_h(e), [])
                for x, j in eimer:
                    if x.IsSame(e):
                        ri, rj = finde_(i), finde_(j)
                        if ri != rj:
                            eltern[ri] = rj
                        break
                else:
                    eimer.append((e, i))
    wert: Dict[int, list] = {}
    for i, (f, g, kp, ef, eg) in enumerate(eintraege):
        w = wert.setdefault(finde_(i), [[0, 0], [0, 0]])
        if ef is not None and eg is not None:
            w[0][1] += _kosten1(_guete(ef))
            w[1][1] += _kosten1(_guete(eg))
        elif ef is not None:
            w[0][0] -= 1
        elif eg is not None:
            w[1][0] -= 1
    return [0 if tuple(wert[finde_(i)][0]) <= tuple(wert[finde_(i)][1]) else 1
            for i in range(n)]


def vorgaben(shape, plan, sym: Symmetrie) -> Optional[Vorgabe]:
    """Vorgaben aus dem ersten Lauf (`plan`, Netze noch auf der Form): je
    Paar das Netz der Seite A und seine Spiegelung auf Seite B."""
    eintraege = []
    for f, g, kp in sym.paare:
        i, j = plan.finde(f), plan.finde(g)
        eintraege.append((f, g, kp, plan.entries[i] if i is not None else None,
                          plan.entries[j] if j is not None else None))
    # Seite waehlen je Verbund benachbarter Paare (Paare mit gemeinsamer
    # Kante brauchen dieselbe Seite, sonst passen ihre Kanten nicht): weniger
    # Kosten wie bei den freien Ebenen: Polygone + 4 x (Dreiecke + N-Gons);
    # ein Raster nur auf einer Seite zaehlt fuer diese Seite.
    kreise1: Dict[int, list] = {}
    for e, n in getattr(plan, "kreise", None) or ():
        kreise1.setdefault(_h(e), []).append((e, n))
    seiten = _seiten_je_verbund(eintraege)
    sym.stats["seite"] = [sum(1 for x in seiten if x == 0),
                          sum(1 for x in seiten if x == 1)]
    vg = Vorgabe()
    cache: dict = {}
    fehler: Dict[str, int] = {}
    gezogen = 0
    for (f, g, kp, ef, eg), seite in zip(eintraege, seiten):
        Ef, Eg = kp
        if seite == 1:
            f, g, ef, eg, Ef, Eg = g, f, eg, ef, Eg, Ef
        if ef is None:
            fehler["ohne Raster"] = fehler.get("ohne Raster", 0) + 1
            continue
        try:
            netz_f = netz_aus_form(f, ef)
            if netz_f is None:
                raise SymmetrieFehler("Netz nicht lesbar")
            netz_g = spiegel_netz(netz_f, f, g, Eg, sym, sym.tol, cache)
        except SymmetrieFehler as exc:
            grund = str(exc).split(" ")[0]
            fehler[grund] = fehler.get(grund, 0) + 1
            continue
        except Exception as exc:
            grund = type(exc).__name__
            fehler[grund] = fehler.get(grund, 0) + 1
            continue
        je = ef[4]
        if not vg.paar(f, netz_f, je, g, netz_g, je):
            fehler["Kanten passen nicht"] = fehler.get("Kanten passen nicht", 0) + 1
        else:
            gezogen += int(netz_g.get("gezogen") or 0)
            _kreise_merken(vg, kreise1, netz_f, netz_g)
    sym.stats["vorgegeben"] = len(vg.flaechen)
    if gezogen:
        sym.stats["eckpunkte_gezogen"] = gezogen
    if fehler:
        sym.stats["fehler"] = fehler
    if vg.paare and NUR_GEAENDERTE:
        try:
            sym.stats["unveraendert"] = _rest_vorgeben(shape, plan, vg)
        except Exception as exc:
            sym.stats["rest_fehler"] = ("%s: %s" % (type(exc).__name__, exc))[:120]
    # grobe SubD-Kanten des ersten Laufs, die an vorgegebenen Flaechen liegen
    grob = getattr(plan, "grob", None) or []
    for e in grob:
        if vg.kante(e) is not None:
            vg.grob.append(e)
    return vg if vg.paare else None


#: Versuch (aus): Im zweiten Lauf nur die Flaechen neu vernetzen, an denen
#: sich eine Kante aendert (an einer gespiegelten Flaeche), dazu ihre
#: Nachbarn (`RING` Lagen); alle anderen behalten ihr Netz aus dem ersten
#: Lauf. GEMESSEN (Kundenmodell, 12.10.2026): Die festen Netze nahmen dem Planer
#: den Spielraum -- Teil, Teil und Teil fielen ganz auf
#: den ersten Lauf zurueck (Symmetrie 65 -> 58 %), schneller wurde es nicht.
NUR_GEAENDERTE = False
RING = 1


def _rest_vorgeben(shape, plan, vg) -> int:
    """Flaechen des ersten Laufs, die keine geaenderte Kante beruehren (auch
    nicht in RING Lagen), mit ihrem Netz vorgeben. Rueckgabe: Anzahl."""
    cls, const, static = _occ()
    Ex = cls("TopExp", "TopExp_Explorer")
    EDGE = const("TopAbs", "TopAbs_EDGE", "TopAbs_ShapeEnum")
    # Teilung jeder Kante im ersten Lauf (aus den Rasterflaechen)
    netze = []
    alt: Dict[int, list] = {}
    for e_ in plan.entries:
        f = e_[0]
        if vg.gegeben(f):
            continue
        n = netz_aus_form(f, e_)
        if n is None:
            continue
        netze.append((f, n, e_[4]))
        for e, _ids, ts in n["edges"]:
            eimer = alt.setdefault(_h(e), [])
            if not any(x.IsSame(e) for x, _t in eimer):
                eimer.append((e, ts))

    def alt_von(e):
        for x, ts in alt.get(_h(e), ()):
            if x.IsSame(e):
                return ts
        return None
    # geaenderte Kanten: Kanten der Vorgaben, deren Teilung anders ist
    geaendert: Dict[int, list] = {}
    for f, netz, _je in vg.flaechen:
        for e, _ids, ts in netz["edges"]:
            ts0 = alt_von(e)
            w = max(1e-12, abs(ts[-1] - ts[0]))
            gleich = ts0 is not None and len(ts0) == len(ts) and (
                all(abs(p - q) <= 1e-9 * w for p, q in zip(ts0, ts)) or
                all(abs(p - q) <= 1e-9 * w for p, q in zip(ts0, reversed(ts))))
            if not gleich:
                geaendert.setdefault(_h(e), []).append(e)
    # Kanten je Flaeche (alle Flaechen der Form)
    kanten_von = []
    for f in _flaechen(shape):
        ks = []
        ex = Ex(f, EDGE)
        while ex.More():
            ks.append(ex.Current())
            ex.Next()
        kanten_von.append((f, ks))
    frei_kanten = geaendert
    betroffen = []
    for _ring in range(RING + 1):
        neu = []
        for f, ks in kanten_von:
            if vg.gegeben(f) or any(f.IsPartner(x) for x in betroffen):
                continue
            if any(any(e.IsSame(x) for x in frei_kanten.get(_h(e), ())) for e in ks):
                neu.append(f)
        betroffen += neu
        frei_kanten = {}
        for f in neu:
            for f2, ks in kanten_von:
                if f2.IsPartner(f):
                    for e in ks:
                        frei_kanten.setdefault(_h(e), []).append(e)
    zahl = 0
    for f, netz, je in netze:
        if any(f.IsPartner(x) for x in betroffen):
            continue
        if vg.einzel(f, netz, je):
            zahl += 1
    return zahl


def wiederholung(shape, plan) -> Optional[Vorgabe]:
    """Vorgaben, die den ersten Lauf wiederholen, ohne neu zu planen: jede
    Rasterflaeche mit ihrem Netz, alle anderen nur fuer BRepMesh. Fuer den
    Rueckfall nach den Laeufen mit Vorgaben (sonst kostete er noch einmal die
    ganze Planung, Kundenmodell: 17 s)."""
    from .grid import _ohne_lage
    vg = Vorgabe()
    for e_ in plan.entries:
        n = netz_aus_form(e_[0], e_)
        if n is None or not vg.einzel(e_[0], n, e_[4]):
            return None
    for f in _flaechen(shape):
        if not vg.gegeben(f):
            vg._ohne.setdefault(_ohne_lage(f), []).append(f)
    vg.grob = list(getattr(plan, "grob", None) or [])
    for e, n in getattr(plan, "kreise", None) or ():
        vg.kreis_setzen(e, n)
    return vg


def an_kanten(vg: Vorgabe, kanten) -> list:
    """Vorgegebene Flaechen, die an einer der `kanten` liegen."""
    out = []
    for f, netz, _je in vg.flaechen:
        if any(e.IsSame(k) for e, _i, _t in netz["edges"] for k in kanten):
            out.append(f)
    return out


#: Eine nicht vorgegebene Flaeche gilt im zweiten Lauf als schlechter, wenn
#: sie mehr als so viele Dreiecke und N-Gons mehr hat (mindestens 2, sonst
#: dieser Anteil ihrer Polygone) -- oder ihr Raster verliert. Dann fallen
#: die Paare an ihr weg, und es geht noch einmal (`step2.obj._symmetrisch`).
#: GEMESSEN (Kundenmodell, 12.10.2026): Die Kammflaechen von Teil (f0088,
#: f0529; zu 99,7 % gespiegelt, aber kein Paar) mussten ihre Linien durch
#: alle vorgegebenen Punkte der gespiegelten Finger legen -- 45 / 53 -> 168 /
#: 150 Dreiecke.
SCHLECHTER_MIN = 2
SCHLECHTER_ANTEIL = 0.05
#: Hoechstens so viele Laeufe mit Vorgaben (je Lauf fallen die Paare an
#: schlechter gewordenen Nachbarn weg). GEMESSEN (Kundenmodell,
#: 12.10.2026, VM): erster Lauf 34 s (zwei Runden wegen grober Kanten),
#: Suche 3 s, Laeufe mit Vorgaben 7 / 12 / 13 s; mit zwei Laeufen fiel das
#: Teil zurueck (+5,5 %), mit drei +0,4 %.
VERSUCHE = 3
#: ... oder mehr als so viele Polygone (Faktor, mindestens 8 mehr).
#: GEMESSEN (Kundenmodell, 12.10.2026): eine freie Ebene 84 -> 236
#: Polygone (14 -> 2 Dreiecke) neben gespiegelten Nachbarn.
SCHLECHTER_POLYGONE = 1.25
#: ... oder mehr innere Pole (mindestens 4, sonst Anteil der Polygone).
SCHLECHTER_POLE = 4
SCHLECHTER_POLE_ANTEIL = 0.1


def guete_je_flaeche(plan) -> list:
    """[(Flaeche, (Dreiecke + N-Gons, Polygone))] der Rasterflaechen."""
    return [(e[0], _guete(e)) for e in plan.entries]


def schlechter(vg: "Vorgabe", vorher: list, plan2) -> list:
    """Nicht vorgegebene Flaechen, die im zweiten Lauf schlechter sind als im
    ersten (`vorher` aus `guete_je_flaeche`)."""
    out = []
    for f, (b1, n1, p1) in vorher:
        if vg.gegeben(f):
            continue
        i = plan2.finde(f)
        if i is None:
            out.append(f)
            continue
        b2, n2, p2 = _guete(plan2.entries[i])
        if b2 > b1 + max(SCHLECHTER_MIN, SCHLECHTER_ANTEIL * n1) or \
                n2 > max(SCHLECHTER_POLYGONE * n1, n1 + 8) or \
                p2 > p1 + max(SCHLECHTER_POLE, SCHLECHTER_POLE_ANTEIL * n1):
            out.append(f)
    return out


#: Der zweite Lauf darf insgesamt hoechstens so viel teurer sein als der
#: erste (Kosten wie bei den freien Ebenen: Polygone + 4 x (Dreiecke +
#: N-Gons), dazu die inneren Pole; eine Flaeche, die ihr Raster verliert,
#: kostet dreimal ihre Polygone), sonst gilt der erste Lauf. Vorher fallen
#: die Paare an schlechter gewordenen Nachbarn weg (bis zu drei Laeufe).
#: GEMESSEN (Kundenmodell, 12.10.2026): ohne diesen Schritt nahm Teil einen
#: Lauf mit 62 Dreiecken mehr (zwei Randebenen 67/72 -> 204/182 Polygone);
#: mit 1 % fiel die Kuppel Teil ganz zurueck (+2,1 %).
KOSTEN_MEHR = 0.03


def kosten(vorher: list, plan2) -> Tuple[float, float]:
    """(Kosten erster Lauf, Kosten zweiter Lauf) ueber die Rasterflaechen
    beider Laeufe (`vorher` aus `guete_je_flaeche`)."""
    k1 = k2 = 0.0
    gesehen = set()
    for f, q1 in vorher:
        k1 += _kosten1(q1)
        i = plan2.finde(f)
        if i is None:
            k2 += 3 * q1[1]
        else:
            gesehen.add(i)
            k2 += _kosten1(_guete(plan2.entries[i]))
    for i, e in enumerate(plan2.entries):
        if i in gesehen:
            continue
        q2 = _guete(e)
        k2 += _kosten1(q2)
        k1 += 3 * q2[1]
    return k1, k2


def _gleich_geteilt(a, b) -> bool:
    if a is None or b is None or len(a) != len(b):
        return False
    w = max(1e-12, abs(b[-1] - b[0]))
    return all(abs(p - q) <= 1e-9 * w for p, q in zip(a, b)) or \
        all(abs(p - q) <= 1e-9 * w for p, q in zip(a, reversed(b)))


#: Beim Festhalten einer schlechter gewordenen Flaeche auch alle Paare an ihr
#: weglassen (nicht nur die, deren Kante dort anders geteilt ist).
FESTHALTEN_NACHBARN = True


def festhalten(vg: "Vorgabe", schlecht: list, rueck: Optional["Vorgabe"]):
    """Naechster Versuch: Flaechen, die schlechter wurden, behalten ihr Netz
    aus dem ersten Lauf (vorgegeben); Paare, deren Kante dort anders geteilt
    ist, fallen weg. Hat eine Flaeche kein Netz aus dem ersten Lauf, fallen
    alle Paare an ihr weg. Rueckgabe: neue Vorgaben oder None."""
    netz_von = []
    if rueck is not None:
        netz_von = rueck.einzeln
    weg = []
    fest = []
    for w in schlecht:
        n = next(((nn, je) for f, nn, je in netz_von if f.IsPartner(w)), None)
        if n is None:
            weg += nachbarn(vg, [w])
            continue
        fest.append((w, n[0], n[1]))
        if FESTHALTEN_NACHBARN:
            # alle Paare an ihr weg: ihre Nachbarn planen frei um das alte Netz
            weg += nachbarn(vg, [w])
            continue
        for e, _ids, ts in n[0]["edges"]:
            v = vg.kante(e)
            if v is not None and not _gleich_geteilt(v, ts):
                weg += an_kanten(vg, [e])
    neu = vg.ohne(weg) if weg else vg.ohne([])
    if neu is None:
        return None
    for w, nn, je in fest:
        if neu.gegeben(w):
            continue
        if not neu.einzel(w, nn, je):
            neu = neu.ohne(nachbarn(neu, [w]))
            if neu is None:
                return None
            neu.einzel(w, nn, je)
    return neu


def nachbarn(vg: "Vorgabe", faces) -> list:
    """Vorgegebene Flaechen, die mit einer der `faces` eine Kante teilen."""
    cls, const, static = _occ()
    Ex = cls("TopExp", "TopExp_Explorer")
    EDGE = const("TopAbs", "TopAbs_EDGE", "TopAbs_ShapeEnum")
    kanten: Dict[int, list] = {}
    for f in faces:
        ex = Ex(f, EDGE)
        while ex.More():
            e = ex.Current()
            ex.Next()
            kanten.setdefault(_h(e), []).append(e)
    out = []
    for g, netz, _je in vg.flaechen:
        if any(any(e.IsSame(x) for x in kanten.get(_h(e), ()))
               for e, _i, _t in netz["edges"]):
            out.append(g)
    return out


def aktiv(mode) -> bool:
    return bool(AN) and str(mode or "").lower() == "quads"
