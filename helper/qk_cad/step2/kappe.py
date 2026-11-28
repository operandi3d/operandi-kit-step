"""step2.kappe -- Kugelkappen als Quad-Scheibe (qk_cad 1.65).

Eine kleine Kugelflaeche, die nur von EINEM Kreis begrenzt wird (Noppe,
Kuppe, Mulde auf einer Ebene), bekam bis 1.64 ein beschnittenes Raster in
(u, v) der Kugel: Die Kappe sitzt meist nicht um den Pol der Kugel, also
schneidet ihr Kreis das Raster schraeg -- Dreiecke und Pole auf der
Kuppe. Weil Kugeln als doppelt gekruemmt galten, blieb ihr Kreis fein
(Winkel der Stufe), und die Ebene darum baute die vielen Punkte in einem
Faecher ab. GEMESSEN (Kundenmodell, Auswahl aus der Rueckmeldung 23.10.2026): Kuppe
R1 an der Rahmenecke, Kreis 24 Segmente, 10 Dreiecke von 25 Polygonen auf
der Kuppe, 83 unruhige Polygone mit 64 Polen in der Ebene darum.

So wird vernetzt (wie ein Modeller eine Kuppe baut):

* Der Kreis bekommt die grobe SubD-Teilung (step2.grid.subd_segments,
  mindestens 8, ein Vielfaches von 4) -- dafuer meldet `ist_kappe` die
  Flaeche in step2.grid als einfach.
* Innen ein Quadrat mit m x m Quads (N = 4 m Punkte am Kreis), darum
  Ringe aus Quads vom Quadrat zum Kreis. Vier Pole der Valenz 3 an den
  Ecken des Quadrats, sonst nur Valenz 4.
* Die Punkte werden in der Kreisebene angelegt und mit gleichen Abstaenden
  auf die Kugel gelegt (Polwinkel proportional zum Abstand von der
  Mitte); (u, v) ueber die Projektion auf die Flaeche.

Grundsatz wie ueberall: Was nicht passt, bleibt beim bisherigen Weg
(KappeError -> step2.clip).
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

#: Ein- und ausschalten.
AN = True
#: Halbe Seitenlaenge des inneren Quadrats als Anteil des Kreisradius.
QUADRAT = 0.35
#: Mindestens so viele Ringe zwischen Quadrat und Kreis. GESEHEN (Mulde
#: R1, 12 Punkte, in der Reflexion): mit einem Ring spiegelt sie viereckig, mit zwei
#: rund.
MIN_RINGE = 2
#: Mindestens so viele Punkte am Kreis. GESEHEN (Kundenmodell, Reflexion,
#: 23.10.2026): mit 8 Punkten (2 x 2 Quads innen) spiegelt die Mulde R1
#: viereckig; 12 (3 x 3) ist rund.
MIN_PUNKTE = 12
#: Hoechstens so viele Punkte am Kreis (darueber ist es keine kleine Kuppe).
MAX_PUNKTE = 48


class KappeError(ValueError):
    """Passt nicht als Kugelkappe."""


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _mul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _norm(a):
    l = math.sqrt(_dot(a, a))
    return _mul(a, 1.0 / l) if l > 1e-300 else a


def ist_kappe(art, ad, kanten, sphere_art, circle_art, curve_adapter, as_edge) -> bool:
    """Kugel mit genau einer (geschlossenen) Kreiskante -- fuer step2.grid
    (vor dem Teilen der Kreise)."""
    if not AN or art != sphere_art:
        return False
    eigen = []
    for e in kanten:
        if not any(e.IsSame(x) for x in eigen):
            eigen.append(e)
    if len(eigen) != 1:
        return False
    try:
        c = curve_adapter(as_edge(eigen[0]))
        if c.GetType() != circle_art:
            return False
        return abs(abs(c.LastParameter() - c.FirstParameter()) - 2 * math.pi) < 1e-6
    except Exception:
        return False


def passt(k) -> bool:
    """Kandidat aus step2.clip: Kugel, ein Rand aus einer geschlossenen
    Kreiskante."""
    if not AN:
        return False
    try:
        ad = k["surface"]
        from .occ import const
        if ad.GetType() != const("GeomAbs", "GeomAbs_Sphere", "GeomAbs_SurfaceType"):
            return False
    except Exception:
        return False
    loops = k.get("loops") or []
    if len(loops) != 1 or len(loops[0]) != 1:
        return False
    rec = loops[0][0]["rec"]
    return rec is not None and rec.get("kind") == "circle" and \
        abs(abs(rec.get("span") or 0.0) - 2 * math.pi) < 1e-6


def _xyz(p):
    return (p.X(), p.Y(), p.Z())


def build(k) -> dict:
    """Netz der Kappe im Format von step2.clip.build. KappeError, wenn es
    nicht passt."""
    from .occ import cls
    if not passt(k):
        raise KappeError("keine Kappe")
    ad = k["surface"]
    o = k["loops"][0][0]
    rec = o["rec"]
    params = list(rec.get("params") or [])
    n = len(params) - 1
    if n < 8 or n % 4 or n > MAX_PUNKTE:
        raise KappeError("Kreis mit %d Punkten" % n)
    m = n // 4
    gp_Pnt = cls("gp", "gp_Pnt")
    # Randpunkte in Umlaufrichtung der Flaeche (wie step2.clip)
    order = list(range(n + 1))
    if o["rev"]:
        order.reverse()
    rand_t = [params[j] for j in order][:-1]
    rand_p = [_xyz(rec["curve"].Value(t)) for t in rand_t]
    rand_uv = []
    for t in rand_t:
        q = o["c2"].Value(t)
        rand_uv.append((q.X() + o.get("du", 0.0), q.Y() + o.get("dv", 0.0)))
    # Kreis: Mitte, Achse, Radius aus den Punkten
    c = _mul(tuple(sum(p[i] for p in rand_p) for i in range(3)), 1.0 / n)
    a = (0.0, 0.0, 0.0)
    for i in range(n):
        a = _add(a, _cross(_sub(rand_p[i], c), _sub(rand_p[(i + 1) % n], c)))
    if math.sqrt(_dot(a, a)) < 1e-300:
        raise KappeError("Kreis entartet")
    a = _norm(a)
    rc = sum(math.sqrt(_dot(_sub(p, c), _sub(p, c))) for p in rand_p) / n
    sph = ad.Sphere()
    S = _xyz(sph.Location())
    R = sph.Radius()
    d = _dot(_sub(c, S), a)                 # Kreisebene ueber der Mitte
    # Seite der Kappe: die Spitze, die auf der Flaeche liegt
    spitzen = [_add(S, _mul(a, R)), _add(S, _mul(a, -R))]
    SAS = cls("ShapeAnalysis", "ShapeAnalysis_Surface")
    from .occ import static
    try:
        geom = static("BRep", "BRep_Tool", "Surface")(k["face"])
    except Exception:
        raise KappeError("keine Flaeche")
    trsf_inv = k["face"].Location().Transformation().Inverted()
    sas = SAS(geom)
    Klass = cls("BRepClass", "BRepClass_FaceClassifier")
    gp_Pnt2d = cls("gp", "gp_Pnt2d")
    from .occ import const
    IN = const("TopAbs", "TopAbs_IN", "TopAbs_State")
    seite = None
    for s_, p in zip((1.0, -1.0), spitzen):
        uv = sas.ValueOfUV(gp_Pnt(*p).Transformed(trsf_inv), 1e-7)
        try:
            st = Klass(k["face"], gp_Pnt2d(uv.X(), uv.Y()), 1e-7).State()
        except Exception:
            st = None
        if st == IN:
            seite = s_
            break
    if seite is None:
        # Kleine Kappe: die Spitze auf der Seite, auf der weniger Kugel liegt
        seite = 1.0 if d >= 0 else -1.0
    # Ebenenachsen: e1 zum ersten Randpunkt
    e1 = _norm(_sub(rand_p[0], c))
    e2 = _norm(_cross(a, e1))
    if _dot(_cross(e1, e2), a) < 0:
        e2 = _mul(e2, -1.0)

    def winkel(p):
        v = _sub(p, c)
        return math.atan2(_dot(v, e2), _dot(v, e1))
    w = [winkel(p) for p in rand_p]
    # Umlaufsinn der Randpunkte um a
    steigt = sum(((w[(i + 1) % n] - w[i] + math.pi) % (2 * math.pi)) - math.pi
                 for i in range(n)) > 0

    spitze = _mul(a, seite)                 # Richtung zur Spitze der Kappe
    rand_rel = _sub(rand_p[0], S)
    theta_rand = math.acos(max(-1.0, min(1.0, _dot(_norm(rand_rel), spitze))))

    def auf_kugel(q):
        """Punkt q in der Kreisebene (Abstand rho von der Mitte) auf die
        Kugel: gleiche Richtung um die Achse, Polwinkel rho / rc mal der
        Polwinkel des Randes -- gleichmaessige Abstaende auf der Kugel
        (laengs der Achse projiziert draengen sich die Ringe am steilen
        Rand; GESEHEN: Mulde wie ein Kegel)."""
        v = _sub(q, c)
        v = _sub(v, _mul(a, _dot(v, a)))
        rho = math.sqrt(_dot(v, v))
        if rho < 1e-12:
            return _add(S, _mul(spitze, R))
        u = _mul(v, 1.0 / rho)
        t = rho / rc * theta_rand
        return _add(S, _add(_mul(spitze, R * math.cos(t)), _mul(u, R * math.sin(t))))
    # Quadratrand: 4 m Punkte, Ecken unter den Randpunkten j*m
    h = QUADRAT * rc
    ecken_w = []
    w0 = w[0]
    rich = 1.0 if steigt else -1.0
    for j in range(4):
        ecken_w.append(w0 + rich * (2 * math.pi) * (j * m) / n)
    ecken = [_add(c, _add(_mul(e1, math.sqrt(2) * h * math.cos(x)),
                          _mul(e2, math.sqrt(2) * h * math.sin(x)))) for x in ecken_w]
    # Punkte des Quadratrands passend zu den Randpunkten: Randpunkt i liegt
    # zwischen Ecke j und j+1 (Ecke j unter Randpunkt j*m)
    quad_rand = []
    for i in range(n):
        x = i / float(m)
        j = int(math.floor(x)) % 4
        f = x - math.floor(x)
        quad_rand.append(_add(_mul(ecken[j], 1 - f), _mul(ecken[(j + 1) % 4], f)))
    # Ringe so, dass sie etwa so breit sind wie ein Abschnitt am Rand
    seg = 2 * math.pi * rc / n
    breit = R * theta_rand * (1.0 - QUADRAT * 1.15)
    ringe = max(MIN_RINGE, int(round(breit / max(seg, 1e-12))))
    ringe = min(ringe, 1 + (m + 1) // 2)
    # Netz: Punkte
    points: List[tuple] = []
    rand_id = list(range(n))
    points += rand_p
    ring_ids: List[List[int]] = [rand_id]
    for r in range(1, ringe + 1):
        f = r / float(ringe)
        ids = []
        for i in range(n):
            q = _add(_mul(_sub(rand_p[i], _mul(a, _dot(_sub(rand_p[i], c), a))), 1 - f),
                     _mul(quad_rand[i], f))
            ids.append(len(points))
            points.append(auf_kugel(q))
        ring_ids.append(ids)
    # Inneres Quadrat (m+1)^2, Rand = letzter Ring
    innen = {}
    letzte = ring_ids[-1]
    # Rand des Quadrats im Gitter (i, j), 0..m: Seite 0 unten (Ecke 0 -> 1)
    def rand_index(gi, gj):
        if gj == 0:
            return gi                       # Ecke0 -> Ecke1
        if gi == m:
            return m + gj                   # Ecke1 -> Ecke2
        if gj == m:
            return 2 * m + (m - gi)         # Ecke2 -> Ecke3
        if gi == 0:
            return 3 * m + (m - gj)         # Ecke3 -> Ecke0
        return None
    for gi in range(m + 1):
        for gj in range(m + 1):
            ri = rand_index(gi, gj)
            if ri is not None:
                innen[(gi, gj)] = letzte[ri % n]
                continue
            fu, fv = gi / float(m), gj / float(m)
            q = _add(_add(_mul(ecken[0], (1 - fu) * (1 - fv)), _mul(ecken[1], fu * (1 - fv))),
                     _add(_mul(ecken[2], fu * fv), _mul(ecken[3], (1 - fu) * fv)))
            innen[(gi, gj)] = len(points)
            points.append(auf_kugel(q))
    quads: List[Tuple[int, int, int, int]] = []
    for r in range(ringe):
        au, inn = ring_ids[r], ring_ids[r + 1]
        for i in range(n):
            quads.append((au[i], au[(i + 1) % n], inn[(i + 1) % n], inn[i]))
    for gi in range(m):
        for gj in range(m):
            quads.append((innen[(gi, gj)], innen[(gi + 1, gj)],
                          innen[(gi + 1, gj + 1)], innen[(gi, gj + 1)]))
    # (u, v) der neuen Punkte; Perioden an den Rand angleichen
    uvs = list(rand_uv)
    um = sum(p[0] for p in rand_uv) / n
    vm = sum(p[1] for p in rand_uv) / n
    per_u = ad.IsUPeriodic() and ad.UPeriod() or 0.0
    per_v = ad.IsVPeriodic() and ad.VPeriod() or 0.0
    for p in points[n:]:
        uv = sas.ValueOfUV(gp_Pnt(*p).Transformed(trsf_inv), 1e-7)
        u, v = uv.X(), uv.Y()
        if per_u:
            u += per_u * round((um - u) / per_u)
        if per_v:
            v += per_v * round((vm - v) / per_v)
        uvs.append((u, v))

    def a2(q):
        s = 0.0
        for i in range(len(q)):
            p, r = uvs[q[i]], uvs[q[(i + 1) % len(q)]]
            s += p[0] * r[1] - p[1] * r[0]
        return s
    # Umlauf wie der Rand in (u, v) gegen den Uhrzeigersinn
    rand_a = a2(list(range(n)))
    if rand_a < 0:
        quads = [tuple(reversed(q)) for q in quads]
    if any(a2(q) <= 0 for q in quads):
        raise KappeError("Zelle kippt in (u, v)")
    tris = []
    for q in quads:
        p0, p1, p2, p3 = (points[x] for x in q)
        if _dot(_sub(p2, p0), _sub(p2, p0)) <= _dot(_sub(p3, p1), _sub(p3, p1)):
            tris += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
        else:
            tris += [(q[0], q[1], q[3]), (q[1], q[2], q[3])]
    # Kantenzuordnung wie step2.clip: Knoten je Parameter der Kante
    ids_kante: List[Optional[int]] = [None] * len(params)
    for pos_, j in enumerate(order):
        ids_kante[j] = rand_id[pos_ % n]
    edges = [(o["edge"], ids_kante, list(params))]
    pts = [gp_Pnt(*p) for p in points]
    return {"points": pts, "uv": uvs, "triangles": tris,
            "loops": [tuple(q) for q in quads],
            "loops_quads": [tuple(q) for q in quads], "edges": edges,
            "kappe": True}


# ------------------------------------------------------------ Kugelecke
#: Ab 1.65: Kugelecke (drei Rundungen gleichen Radius treffen sich; die
#: Kugel ist ein Achtel mit drei Boegen, oft mit einer Polkante) als drei
#: Quad-Felder um einen Pol der Valenz 3 in der Mitte -- wie ein Modeller
#: eine Wuerfelecke rundet. Bis 1.64 beschnittenes Raster: GEMESSEN (Kundenmodell
#: Proto 0, 23.10.2026) 10 Dreiecke von 25 Polygonen je Ecke.
ECKE = True


def passt_ecke(k) -> bool:
    """Kugel, ein Rand aus genau drei Kreisboegen (dazu hoechstens eine
    Polkante)."""
    if not (AN and ECKE):
        return False
    try:
        from .occ import const
        if k["surface"].GetType() != const("GeomAbs", "GeomAbs_Sphere",
                                           "GeomAbs_SurfaceType"):
            return False
    except Exception:
        return False
    loops = k.get("loops") or []
    if len(loops) != 1:
        return False
    boegen = [o for o in loops[0] if not (o["rec"] or {}).get("pol")]
    pole = [o for o in loops[0] if (o["rec"] or {}).get("pol")]
    return len(boegen) == 3 and len(pole) <= 1 and \
        all(o["rec"].get("kind") == "circle" for o in boegen)


def ecke_build(k) -> dict:
    """Netz der Kugelecke im Format von step2.clip.build."""
    from .occ import cls, static
    if not passt_ecke(k):
        raise KappeError("keine Ecke")
    ad = k["surface"]
    gp_Pnt = cls("gp", "gp_Pnt")
    sph = ad.Sphere()
    S = _xyz(sph.Location())
    R = sph.Radius()
    occs = list(k["loops"][0])
    # mit einem Bogen beginnen
    while (occs[0]["rec"] or {}).get("pol"):
        occs = occs[1:] + occs[:1]
    # Randknoten im Umlauf; Polkante: alle Parameter auf denselben Knoten
    pts: List[tuple] = []
    uvs: List[tuple] = []
    edges = []
    ecken: List[int] = []                   # Knoten am Anfang jedes Bogens
    pol_params = []                         # erst bei Erfolg eintragen
    for i, o in enumerate(occs):
        rec = o["rec"]
        if rec.get("pol"):
            a2, b2 = rec["a"], rec["b"]
            pol_params.append((rec, [min(a2, b2), max(a2, b2)]))
            edges.append((o["edge"], [len(pts) - 1, len(pts) - 1], list(pol_params[-1][1])))
            continue
        params = rec.get("params")
        if not params or len(params) < 3:
            raise KappeError("Bogen ohne Teilung")
        order = list(range(len(params)))
        if o["rev"]:
            order.reverse()
        ids = [None] * len(params)
        for pos_, j in enumerate(order):
            if pos_ == 0 and pts:
                ids[j] = len(pts) - 1
                if not ecken or ecken[-1] != len(pts) - 1:
                    ecken.append(len(pts) - 1)
                continue
            if pos_ == 0:
                ecken.append(0)
            q = o["c2"].Value(params[j])
            uvs.append((q.X() + o.get("du", 0.0), q.Y() + o.get("dv", 0.0)))
            pts.append(_xyz(rec["curve"].Value(params[j])))
            ids[j] = len(pts) - 1
        edges.append((o["edge"], ids, list(params)))
    n_rand = len(pts)
    # Der letzte Knoten des Umlaufs ist der erste: zusammenlegen
    d0 = _sub(pts[-1], pts[0])
    if math.sqrt(_dot(d0, d0)) > 1e-6 * max(R, 1.0):
        raise KappeError("Rand nicht geschlossen")
    letzter = n_rand - 1
    pts.pop()
    uvs.pop()
    n_rand -= 1
    for e_ in edges:
        e_[1][:] = [0 if x == letzter else x for x in e_[1]]
    if len(ecken) != 3:
        raise KappeError("nicht drei Ecken")
    # Boegen als Knotenlisten (Ecke i -> Ecke i+1)
    boegen = []
    for i in range(3):
        a_, b_ = ecken[i], ecken[(i + 1) % 3]
        if b_ == 0:
            b_ = n_rand
        boegen.append([x % n_rand for x in range(a_, b_ + 1)])
    # Teilung der Boegen: Bogen k wird bei a_k geteilt; Feld i (um Ecke V_i)
    # hat die Seiten a_i (Bogen i), n_i (M_i -> C), n_{i-1} (C -> M_{i-1})
    # und p_{i-1} - a_{i-1} (Rest von Bogen i-1). Gegenseiten gleich:
    # a_{k-1} + a_k = p_k, also a_k = (p_k + p_{k+1} - p_{k-1}) / 2 --
    # geht, wenn die Summe gerade ist und jedes a_k >= 1.
    p = [len(b) - 1 for b in boegen]
    if sum(p) % 2:
        raise KappeError("Summe der Boegen ungerade")
    a_ = [(p[k] + p[(k + 1) % 3] - p[(k - 1) % 3]) // 2 for k in range(3)]
    if min(a_) < 1 or any(a_[k] >= p[k] for k in range(3)):
        raise KappeError("Boegen passen nicht")
    n_ = [a_[(i + 1) % 3] for i in range(3)]

    def kugel(x):
        v = _sub(x, S)
        return _add(S, _mul(_norm(v), R))

    def slerp(a, b, t):
        va, vb = _norm(_sub(a, S)), _norm(_sub(b, S))
        w = math.acos(max(-1.0, min(1.0, _dot(va, vb))))
        if w < 1e-12:
            return a
        return _add(S, _mul(_add(_mul(va, math.sin((1 - t) * w)),
                                 _mul(vb, math.sin(t * w))), R / math.sin(w)))
    V = [pts[boegen[i][0]] for i in range(3)]
    C = kugel(_mul(_add(_add(V[0], V[1]), V[2]), 1.0 / 3.0))
    c_id = len(pts)
    pts.append(C)
    M = [boegen[i][a_[i]] for i in range(3)]
    # Linie M_i -> C mit n_i Abschnitten
    linie = []
    for i in range(3):
        ids = [M[i]]
        for j in range(1, n_[i]):
            ids.append(len(pts))
            pts.append(slerp(pts[M[i]], C, j / float(n_[i])))
        ids.append(c_id)
        linie.append(ids)
    quads: List[Tuple[int, int, int, int]] = []
    for i in range(3):
        im = (i - 1) % 3
        B = boegen[i][:a_[i] + 1]                   # V_i -> M_i
        L = list(reversed(boegen[im][a_[im]:]))     # V_i -> M_{i-1}
        Rr = linie[i]                               # M_i -> C
        T = linie[im]                               # M_{i-1} -> C
        ns, nt = len(B) - 1, len(L) - 1
        if len(T) - 1 != ns or len(Rr) - 1 != nt:
            raise KappeError("Feld passt nicht")
        g = [[None] * (nt + 1) for _ in range(ns + 1)]
        for s_ in range(ns + 1):
            g[s_][0] = B[s_]
            g[s_][nt] = T[s_]
        for t in range(nt + 1):
            g[0][t] = L[t]
            g[ns][t] = Rr[t]
        Pb, Pt = [pts[x] for x in B], [pts[x] for x in T]
        Pl, Pr = [pts[x] for x in L], [pts[x] for x in Rr]
        for s_ in range(1, ns):
            for t in range(1, nt):
                fs, ft = s_ / float(ns), t / float(nt)
                x = _add(_add(_mul(Pb[s_], 1 - ft), _mul(Pt[s_], ft)),
                         _add(_mul(Pl[t], 1 - fs), _mul(Pr[t], fs)))
                x = _sub(x, _add(_add(_mul(Pb[0], (1 - fs) * (1 - ft)), _mul(Pb[ns], fs * (1 - ft))),
                                 _add(_mul(Pt[0], (1 - fs) * ft), _mul(Pt[ns], fs * ft))))
                g[s_][t] = len(pts)
                pts.append(kugel(x))
        for s_ in range(ns):
            for t in range(nt):
                quads.append((g[s_][t], g[s_ + 1][t], g[s_ + 1][t + 1], g[s_][t + 1]))
    # (u, v) der neuen Punkte
    SAS = cls("ShapeAnalysis", "ShapeAnalysis_Surface")
    try:
        geom = static("BRep", "BRep_Tool", "Surface")(k["face"])
    except Exception:
        raise KappeError("keine Flaeche")
    sas = SAS(geom)
    trsf_inv = k["face"].Location().Transformation().Inverted()
    um = sum(x[0] for x in uvs) / len(uvs)
    vm = sum(x[1] for x in uvs) / len(uvs)
    per_u = ad.IsUPeriodic() and ad.UPeriod() or 0.0
    per_v = ad.IsVPeriodic() and ad.VPeriod() or 0.0
    for x in pts[n_rand:]:
        uv = sas.ValueOfUV(gp_Pnt(*x).Transformed(trsf_inv), 1e-7)
        u, v = uv.X(), uv.Y()
        if per_u:
            u += per_u * round((um - u) / per_u)
        if per_v:
            v += per_v * round((vm - v) / per_v)
        uvs.append((u, v))
    # Umlaufsinn: in 3D einheitlich, Richtung nach einem Quad ohne Pol in (u, v)
    pol_knoten = {ids_[0] for _e, ids_, _p in edges if len(set(ids_)) == 1}

    def n3(q):
        a, b, c, d = (pts[x] for x in q)
        nn = _cross(_sub(c, a), _sub(d, b))
        m_ = _mul(_add(_add(a, b), _add(c, d)), 0.25)
        return _dot(nn, _sub(m_, S))
    zeichen = [n3(q) > 0 for q in quads]
    if not (all(zeichen) or not any(zeichen)):
        raise KappeError("Umlauf uneinheitlich")

    def a2(q):
        s = 0.0
        for i in range(len(q)):
            pa, pb = uvs[q[i]], uvs[q[(i + 1) % len(q)]]
            s += pa[0] * pb[1] - pa[1] * pb[0]
        return s
    frei = [q for q in quads if not (set(q) & pol_knoten)]
    if not frei:
        raise KappeError("nur Pol")
    if sum(a2(q) for q in frei) < 0:
        quads = [tuple(reversed(q)) for q in quads]
    if any(a2(q) <= 0 for q in quads if not (set(q) & pol_knoten)):
        raise KappeError("Zelle kippt in (u, v)")
    tris = []
    for q in quads:
        p0, p1, p2, p3 = (pts[x] for x in q)
        if _dot(_sub(p2, p0), _sub(p2, p0)) <= _dot(_sub(p3, p1), _sub(p3, p1)):
            tris += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
        else:
            tris += [(q[0], q[1], q[3]), (q[1], q[2], q[3])]
    for rec_, ps_ in pol_params:
        rec_["params"] = ps_
    return {"points": [gp_Pnt(*x) for x in pts], "uv": uvs, "triangles": tris,
            "loops": [tuple(q) for q in quads],
            "loops_quads": [tuple(q) for q in quads], "edges": edges,
            "kappe": True}
