"""step2.uv -- UVs und Parts je CAD-Flaeche (qk_cad 1.48).

Jede CAD-Flaeche wird eine UV-Insel. Grundlage sind die Flaechen-
parameter (u, v), die OCC fuer jeden Knoten der Vernetzung mitliefert;
sie werden je Flaeche so gestreckt, dass eine UV-Einheit `UV_MM`
Millimetern auf dem Teil entspricht ("metrisch": eine Kachel-Textur hat
auf allen Teilen dieselbe Groesse). Wahlweise werden die Inseln danach in
das Feld 0..1 gepackt ("gepackt": ohne Ueberlappung, zum Backen und
Bemalen; dann gilt der Massstab nur innerhalb eines Teils).

Naehte liegen genau auf den CAD-Kanten; an einer geschlossenen Flaeche
(Zylinder) zusaetzlich auf ihrer Saumkante.

Parts: Jedes Polygon traegt die Nummer seiner CAD-Flaeche. Die Namen
("f0012_Zylinder") gehen als Seitendatei `<obj>.parts.json` neben die
OBJ-Datei; daraus lassen sich Part-Tags setzen.

Alles hier ist reines Python (kein OCC), damit es sich ohne Kernel
pruefen laesst.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

#: Millimeter je UV-Einheit im Modus "metrisch".
UV_MM = 100.0

#: Abstand der Inseln beim Packen, Anteil der Kantenlaenge des Felds.
RAND = 0.004

#: Modus: "metric" (Vorgabe), "packed" oder "off".
MODUS = "metric"

#: Parts schreiben (Seitendatei) -- Vorgabe an.
PARTS = True

UV_REV = 2          # 2: verzerrte Inseln konform abgewickelt (LSCM)

#: Kurznamen der Flaechenarten (GeomAbs_SurfaceType, in dieser Reihenfolge)
ARTEN = ("Ebene", "Zylinder", "Kegel", "Kugel", "Torus", "Bezier", "BSpline",
         "Rotation", "Extrusion", "Offset", "Andere")


def modus_setzen(wert) -> str:
    """Modus aus Einstellung oder Kommandozeile; Unbekanntes -> metric."""
    global MODUS
    w = str(wert or "metric").lower()
    MODUS = w if w in ("metric", "packed", "off") else "metric"
    return MODUS


def aktiv() -> bool:
    return MODUS != "off"


def massstab(punkte: Sequence, uvn: Sequence, dreiecke: Sequence,
             faktor: float) -> Tuple[float, float]:
    """Streckung (su, sv) der Flaechenparameter, so dass Abstaende in UV
    den Abstaenden auf der Flaeche entsprechen (mal `faktor`: Einheit der
    Punkte -> UV-Einheit). Kleinste Quadrate ueber alle Dreieckskanten:
    su^2 du^2 + sv^2 dv^2 = L^2. Geht das nicht (eine Richtung ohne
    Ausdehnung), gleiche Streckung in beiden Richtungen."""
    s_uu = s_uv = s_vv = s_ul = s_vl = 0.0
    s_l = s_p = 0.0
    for tri in dreiecke:
        for k in range(3):
            i, j = tri[k], tri[(k + 1) % 3]
            a, b = punkte[i], punkte[j]
            L2 = ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2
                  + (a[2] - b[2]) ** 2) * faktor * faktor
            du2 = (uvn[i][0] - uvn[j][0]) ** 2
            dv2 = (uvn[i][1] - uvn[j][1]) ** 2
            s_uu += du2 * du2
            s_uv += du2 * dv2
            s_vv += dv2 * dv2
            s_ul += du2 * L2
            s_vl += dv2 * L2
            s_l += L2
            s_p += du2 + dv2
    det = s_uu * s_vv - s_uv * s_uv
    if det > 1e-12 * max(s_uu * s_vv, 1e-300):
        a2 = (s_ul * s_vv - s_vl * s_uv) / det
        b2 = (s_vl * s_uu - s_ul * s_uv) / det
        if a2 > 0 and b2 > 0:
            return math.sqrt(a2), math.sqrt(b2)
    s = math.sqrt(s_l / s_p) if s_p > 0 else faktor
    return s, s


def planar(punkte: Sequence, dreiecke: Sequence) -> List[Tuple[float, float]]:
    """Rueckfall ohne Flaechenparameter: Projektion auf die mittlere Ebene
    der Dreiecke (Abstaende in Einheiten der Punkte)."""
    nx = ny = nz = 0.0
    for a, b, c in dreiecke:
        p, q, r = punkte[a], punkte[b], punkte[c]
        ux, uy, uz = q[0] - p[0], q[1] - p[1], q[2] - p[2]
        vx, vy, vz = r[0] - p[0], r[1] - p[1], r[2] - p[2]
        nx += uy * vz - uz * vy
        ny += uz * vx - ux * vz
        nz += ux * vy - uy * vx
    n = math.sqrt(nx * nx + ny * ny + nz * nz)
    if n <= 0:
        nx, ny, nz, n = 0.0, 0.0, 1.0, 1.0
    nx, ny, nz = nx / n, ny / n, nz / n
    # erste Achse: senkrecht zur Normale, moeglichst entlang x
    hx, hy, hz = (1.0, 0.0, 0.0) if abs(nx) < 0.9 else (0.0, 1.0, 0.0)
    d = hx * nx + hy * ny + hz * nz
    ax, ay, az = hx - d * nx, hy - d * ny, hz - d * nz
    la = math.sqrt(ax * ax + ay * ay + az * az)
    ax, ay, az = ax / la, ay / la, az / la
    bx, by, bz = ny * az - nz * ay, nz * ax - nx * az, nx * ay - ny * ax
    return [(p[0] * ax + p[1] * ay + p[2] * az,
             p[0] * bx + p[1] * by + p[2] * bz) for p in punkte]


def flaeche(uvs: Sequence, polys_uv: Sequence) -> float:
    """Summe der Flaecheninhalte (mit Vorzeichen) der Polygone in UV."""
    s = 0.0
    for poly in polys_uv:
        n = len(poly)
        for k in range(n):
            a, b = uvs[poly[k]], uvs[poly[(k + 1) % n]]
            s += a[0] * b[1] - b[0] * a[1]
    return 0.5 * s


#: Abwickeln (LSCM), wenn die Verzerrung der Flaechenparameter ueber dieser
#: Schwelle liegt (mittlerer |log| der Streckungen, 0 = verzerrungsfrei) und
#: die Abwicklung sie mindestens um diesen Anteil senkt.
ENTZERREN = True
ENTZERREN_AB = 0.08
ENTZERREN_GEWINN = 0.75
ENTZERREN_MAX = 20000          # hoechstens so viele UV-Punkte je Insel


def _dreiecke(polys_uv):
    """Faecher-Dreiecke der Polygone (UV-Nummern)."""
    out = []
    for p in polys_uv:
        for k in range(1, len(p) - 1):
            out.append((p[0], p[k], p[k + 1]))
    return out


def _jacobi(np, X, T, tri):
    """Je Dreieck: Flaeche im Raum, Jacobi-Matrix Raum (lokale Ebene) -> UV
    und die lokale Matrix Pm (Kanten in der Ebene des Dreiecks)."""
    p0, p1, p2 = X[tri[:, 0]], X[tri[:, 1]], X[tri[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    n = np.cross(e1, e2)
    A = 0.5 * np.linalg.norm(n, axis=1)
    l1 = np.linalg.norm(e1, axis=1)
    ok = (A > 1e-14 * np.maximum(l1 * l1, 1e-300)) & (l1 > 0)
    x = e1 / np.maximum(l1, 1e-300)[:, None]
    nn = n / np.maximum(2 * A, 1e-300)[:, None]
    y = np.cross(nn, x)
    Pm = np.zeros((len(tri), 2, 2))
    Pm[:, 0, 0] = l1
    Pm[:, 1, 0] = (e2 * x).sum(1)
    Pm[:, 1, 1] = (e2 * y).sum(1)
    det = Pm[:, 0, 0] * Pm[:, 1, 1]
    G = np.zeros_like(Pm)                   # inv(Pm) -- Pm ist untere Dreiecksmatrix
    sicher = np.where(ok, det, 1.0)
    G[:, 0, 0] = Pm[:, 1, 1] / sicher
    G[:, 1, 1] = Pm[:, 0, 0] / sicher
    G[:, 0, 1] = 0.0
    G[:, 1, 0] = -Pm[:, 1, 0] / sicher
    J = None
    if T is not None:
        d1 = T[tri[:, 1]] - T[tri[:, 0]]
        d2 = T[tri[:, 2]] - T[tri[:, 0]]
        D = np.stack([d1, d2], axis=1)      # Zeilen: UV-Differenzen
        J = np.einsum("tij,tjk->tik", G, D).transpose(0, 2, 1)   # 2x2: d(u,v)/d(x,y)
    return A, ok, G, J


def verzerrung(np, X, T, tri):
    """(mittlerer |log| der Streckungen bezogen auf den mittleren Massstab,
    Zahl der Dreiecke mit umgedrehtem Umlauf)."""
    A, ok, _G, J = _jacobi(np, X, T, tri)
    if not ok.any():
        return 0.0, 0
    A, J = A[ok], J[ok]
    s = np.linalg.svd(J, compute_uv=False)
    det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
    flaeche_uv = np.abs(det) * A
    m = np.sqrt(max(flaeche_uv.sum() / A.sum(), 1e-300))
    lg = 0.5 * (np.abs(np.log(np.maximum(s[:, 0], 1e-300) / m))
                + np.abs(np.log(np.maximum(s[:, 1], 1e-300) / m)))
    um = int((det < 0).sum())
    return float((lg * A).sum() / A.sum()), min(um, len(det) - um)


def lscm(np, X, T0, tri, pins, runden=4000):
    """Konforme Abwicklung (Least Squares Conformal Maps, Levy u. a. 2002)
    mit zwei festen Punkten (`pins`, Werte aus T0); konjugierte Gradienten
    auf den Normalgleichungen, ohne scipy. Start: T0."""
    A, ok, G, _J = _jacobi(np, X, None, tri)
    tri, A, G = tri[ok], A[ok], G[ok]
    n = len(X)
    w = np.sqrt(A)
    # gx = G00 (a1 - a0) + G01 (a2 - a0); gy = G10 (a1 - a0) + G11 (a2 - a0)
    cx = np.stack([-(G[:, 0, 0] + G[:, 0, 1]), G[:, 0, 0], G[:, 0, 1]], 1) * w[:, None]
    cy = np.stack([-(G[:, 1, 0] + G[:, 1, 1]), G[:, 1, 0], G[:, 1, 1]], 1) * w[:, None]
    m = len(tri)
    # Zeile 2t:   gx(u) - gy(v) = 0 ; Zeile 2t+1: gy(u) + gx(v) = 0
    rows = np.concatenate([np.repeat(2 * np.arange(m), 3)] * 2
                          + [np.repeat(2 * np.arange(m) + 1, 3)] * 2)
    cols = np.concatenate([tri.ravel(), tri.ravel() + n, tri.ravel(),
                           tri.ravel() + n])
    vals = np.concatenate([cx.ravel(), -cy.ravel(), cy.ravel(), cx.ravel()])
    frei = np.ones(2 * n, bool)
    x = np.concatenate([T0[:, 0], T0[:, 1]]).astype(float)
    for p in pins:
        frei[p] = frei[p + n] = False
    fest_x = np.where(frei, 0.0, x)
    b = -np.bincount(rows, vals * fest_x[cols], minlength=2 * m)
    mask = frei[cols]
    r_, c_, v_ = rows[mask], cols[mask], vals[mask]

    def M(z):
        return np.bincount(r_, v_ * z[c_], minlength=2 * m)

    def Mt(y):
        return np.bincount(c_, v_ * y[r_], minlength=2 * n)

    z = np.where(frei, x, 0.0)
    r = Mt(b - M(z))
    r[~frei] = 0.0
    p = r.copy()
    rr = float(r @ r)
    r0 = rr
    for _ in range(runden):
        if rr <= 1e-24 * max(r0, 1e-300):
            break
        Ap = Mt(M(p))
        Ap[~frei] = 0.0
        alpha = rr / max(float(p @ Ap), 1e-300)
        z += alpha * p
        r -= alpha * Ap
        rn = float(r @ r)
        p = r + (rn / rr) * p
        rr = rn
    z = np.where(frei, z, x)
    return np.stack([z[:n], z[n:]], 1)


def _aehnlich(np, Q, T0):
    """Q per Drehung, Streckung und Verschiebung so nah wie moeglich an T0
    legen (ohne Spiegelung)."""
    mq, mt = Q.mean(0), T0.mean(0)
    a, b = Q - mq, T0 - mt
    zq = a[:, 0] + 1j * a[:, 1]
    zt = b[:, 0] + 1j * b[:, 1]
    k = (np.conj(zq) * zt).sum() / max(float((np.abs(zq) ** 2).sum()), 1e-300)
    z = zq * k
    return np.stack([z.real, z.imag], 1) + mt


def entzerren(uvs: list, punkte: Sequence, polys_uv: Sequence,
              faktor: float):
    """Insel konform abwickeln, wenn ihre Flaechenparameter stark verzerrt
    sind (Kugelpole, Ecken von Verrundungen, ungleich parametrisierte
    Freiformflaechen) und die Abwicklung messbar besser ist. Massstab
    danach wieder metrisch (UV-Flaeche = Flaeche mal faktor^2), Lage und
    Drehung so nah wie moeglich an den Flaechenparametern. `punkte`: Lage
    je UV-Nummer (Einheit der Punkte). Rueckgabe (vorher, nachher) oder
    None, wenn nichts geaendert wurde."""
    if not ENTZERREN:
        return None
    try:
        import numpy as np
    except Exception:
        return None
    ids = sorted({t for p in polys_uv for t in p})
    if len(ids) < 4 or len(ids) > ENTZERREN_MAX:
        return None
    lok = {t: i for i, t in enumerate(ids)}
    tri = np.array([[lok[a], lok[b], lok[c]] for a, b, c in _dreiecke(polys_uv)],
                   dtype=np.int64)
    if not len(tri):
        return None
    X = np.array([punkte[t] for t in ids], float) * faktor
    T0 = np.array([uvs[t] for t in ids], float)
    d0, um0 = verzerrung(np, X, T0, tri)
    if d0 < ENTZERREN_AB:
        return None
    # feste Punkte: die beiden am weitesten auseinander (in den Parametern)
    i0 = int(np.argmin(T0[:, 0] + T0[:, 1]))
    i1 = int(np.argmax(((T0 - T0[i0]) ** 2).sum(1)))
    if i0 == i1:
        return None
    Q = lscm(np, X, T0, tri, (i0, i1))
    if not np.isfinite(Q).all():
        return None
    A, ok, _G, J = _jacobi(np, X, Q, tri)
    det = J[ok][:, 0, 0] * J[ok][:, 1, 1] - J[ok][:, 0, 1] * J[ok][:, 1, 0]
    if (det * A[ok]).sum() < 0:
        Q = Q * np.array([-1.0, 1.0])       # Umlauf wie die Parameter
    Q = _aehnlich(np, Q, T0)
    A, ok, _G, J = _jacobi(np, X, Q, tri)
    det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
    flaeche_uv = float((np.abs(det) * A)[ok].sum())
    if flaeche_uv <= 0:
        return None
    s = math.sqrt(float(A[ok].sum()) / flaeche_uv)
    Q = (Q - Q.mean(0)) * s + T0.mean(0)
    d1, um1 = verzerrung(np, X, Q, tri)
    if um1 > um0 or d1 > ENTZERREN_GEWINN * d0:
        return None
    for i, t in enumerate(ids):
        uvs[t] = (float(Q[i, 0]), float(Q[i, 1]))
    return d0, d1


def ausrichten(uvs: list, ids: Sequence, polys_uv: Sequence) -> bool:
    """Insel so legen, dass der Umlauf in UV dem der Polygone folgt
    (positive Flaeche, sonst u gespiegelt) und sie bei (0, 0) beginnt.
    Gibt zurueck, ob gespiegelt wurde."""
    ids = list(ids)
    if not ids:
        return False
    gespiegelt = flaeche(uvs, polys_uv) < 0
    if gespiegelt:
        for i in ids:
            uvs[i] = (-uvs[i][0], uvs[i][1])
    u0 = min(uvs[i][0] for i in ids)
    v0 = min(uvs[i][1] for i in ids)
    for i in ids:
        uvs[i] = (uvs[i][0] - u0, uvs[i][1] - v0)
    return gespiegelt


def packen(uvs: Sequence, poly_uv: Sequence, poly_face: Sequence,
           rand: float = RAND) -> List[Tuple[float, float]]:
    """Inseln (je CAD-Flaeche) ohne Ueberlappung in das Feld 0..1 legen:
    Regale nach Hoehe, eine gemeinsame Streckung (der Massstab bleibt
    innerhalb des Teils gleich). Liefert eine neue Liste."""
    inseln: Dict[int, set] = {}
    for poly, f in zip(poly_uv, poly_face):
        inseln.setdefault(f, set()).update(poly)
    kasten = []
    for f, ids in inseln.items():
        us = [uvs[i][0] for i in ids]
        vs = [uvs[i][1] for i in ids]
        kasten.append((max(vs) - min(vs), max(us) - min(us), min(us),
                       min(vs), f))
    if not kasten:
        return list(uvs)
    gesamt = sum(max(w, 1e-12) * max(h, 1e-12) for h, w, _u, _v, _f in kasten)
    breite = max(math.sqrt(gesamt * 1.15), max(w for _h, w, _u, _v, _f in kasten))
    luecke = rand * breite
    kasten.sort(key=lambda k: (-k[0], -k[1], k[4]))
    lage = {}
    x = y = regal = 0.0
    for h, w, u0, v0, f in kasten:
        if x > 0 and x + w > breite:
            x = 0.0
            y += regal + luecke
            regal = 0.0
        lage[f] = (x - u0, y - v0)
        x += w + luecke
        regal = max(regal, h)
    hoehe = y + regal
    s = 1.0 / max(breite, hoehe, 1e-12)
    neu = list(uvs)
    for f, ids in inseln.items():
        du, dv = lage[f]
        for i in ids:
            neu[i] = ((uvs[i][0] + du) * s, (uvs[i][1] + dv) * s)
    return neu


def _affin(xyz: Sequence, uv: Sequence):
    """Affine Abbildung Raum -> UV aus den Ecken eines Polygons (kleinste
    Quadrate, ohne numpy). Rueckgabe f(p) -> (u, v)."""
    n = len(xyz)
    cx = [sum(p[k] for p in xyz) / n for k in range(3)]
    cu = [sum(t[k] for t in uv) / n for k in range(2)]
    d = [[p[k] - cx[k] for k in range(3)] for p in xyz]
    # Ebene des Polygons: zwei Achsen (Newell-Normale)
    nx = ny = nz = 0.0
    for i in range(n):
        a, b = xyz[i], xyz[(i + 1) % n]
        nx += (a[1] - b[1]) * (a[2] + b[2])
        ny += (a[2] - b[2]) * (a[0] + b[0])
        nz += (a[0] - b[0]) * (a[1] + b[1])
    ln = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
    nrm = (nx / ln, ny / ln, nz / ln)
    h = (1.0, 0.0, 0.0) if abs(nrm[0]) < 0.9 else (0.0, 1.0, 0.0)
    dd = sum(h[k] * nrm[k] for k in range(3))
    ax = [h[k] - dd * nrm[k] for k in range(3)]
    la = math.sqrt(sum(a * a for a in ax)) or 1.0
    ax = [a / la for a in ax]
    bx = [nrm[1] * ax[2] - nrm[2] * ax[1], nrm[2] * ax[0] - nrm[0] * ax[2],
          nrm[0] * ax[1] - nrm[1] * ax[0]]
    st = [(sum(q[k] * ax[k] for k in range(3)),
           sum(q[k] * bx[k] for k in range(3))) for q in d]
    # uv - cu = M (s, t): 2x2 aus Normalgleichungen
    a11 = sum(s * s for s, _t in st)
    a12 = sum(s * t for s, t in st)
    a22 = sum(t * t for _s, t in st)
    det = a11 * a22 - a12 * a12
    M = [[0.0, 0.0], [0.0, 0.0]]
    if abs(det) > 1e-30:
        for r in range(2):
            b1 = sum(s * (uv[i][r] - cu[r]) for i, (s, _t) in enumerate(st))
            b2 = sum(t * (uv[i][r] - cu[r]) for i, (_s, t) in enumerate(st))
            M[r][0] = (b1 * a22 - b2 * a12) / det
            M[r][1] = (b2 * a11 - b1 * a12) / det

    def f(p):
        q = [p[k] - cx[k] for k in range(3)]
        s = sum(q[k] * ax[k] for k in range(3))
        t = sum(q[k] * bx[k] for k in range(3))
        return (cu[0] + M[0][0] * s + M[0][1] * t,
                cu[1] + M[1][0] * s + M[1][1] * t)
    return f


def _dreieck(p, a, b, c, ta, tb, tc):
    """UV des Punkts p ueber das Dreieck a, b, c im Raum (baryzentrisch in
    seiner Ebene) -> Dreieck ta, tb, tc in UV."""
    e1 = [b[k] - a[k] for k in range(3)]
    e2 = [c[k] - a[k] for k in range(3)]
    d = [p[k] - a[k] for k in range(3)]
    d11 = sum(x * x for x in e1)
    d12 = sum(x * y for x, y in zip(e1, e2))
    d22 = sum(x * x for x in e2)
    q1 = sum(x * y for x, y in zip(d, e1))
    q2 = sum(x * y for x, y in zip(d, e2))
    det = d11 * d22 - d12 * d12
    if abs(det) <= 1e-30 * max(d11 * d22, 1e-300):
        return None
    s = (q1 * d22 - q2 * d12) / det
    t = (q2 * d11 - q1 * d12) / det
    return (ta[0] + s * (tb[0] - ta[0]) + t * (tc[0] - ta[0]),
            ta[1] + s * (tb[1] - ta[1]) + t * (tc[1] - ta[1]))


def _uv_im(v, eltern_uv, uvs, auf):
    """UV eines Punkts im Elternpolygon: Ecke, oder Punkt auf einer Kante
    zwischen zwei Ecken (auch die Teilpunkte harter Kanten); sonst None."""
    t = eltern_uv.get(v)
    if t is not None:
        return uvs[t]
    h = auf.get(v)
    if h is not None and h[0] in eltern_uv and h[1] in eltern_uv:
        a, b = uvs[eltern_uv[h[0]]], uvs[eltern_uv[h[1]]]
        return (a[0] + h[2] * (b[0] - a[0]), a[1] + h[2] * (b[1] - a[1]))
    return None


def _sinus(a, b, c):
    """Sinus des Winkels bei b im Dreieck a, b, c (0 = auf einer Linie)."""
    u = [a[k] - b[k] for k in range(3)]
    w = [c[k] - b[k] for k in range(3)]
    x = (u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2],
         u[0] * w[1] - u[1] * w[0])
    lu = math.sqrt(sum(z * z for z in u))
    lw = math.sqrt(sum(z * z for z in w))
    if lu <= 0 or lw <= 0:
        return 0.0
    return math.sqrt(sum(z * z for z in x)) / (lu * lw)


def _innen_uv(x, d, eltern, eltern_uv, uvs, auf, punkte):
    """UV eines Innenpunkts der Stuetzkanten, gebaut an der Ecke d[1]
    zwischen d[0] und d[2]: baryzentrisch in einem Dreieck an dieser Ecke.
    Liegen die drei auf einer Linie (Punkt auf einer geraden harten Kante),
    kommt der dritte Punkt aus den Ecken des Elternpolygons -- der mit dem
    groessten Winkel."""
    c = d[1]
    kandidaten = [v for v in list(d[0::2]) + list(eltern) if v != c]
    best = None
    for i, u in enumerate(kandidaten):
        for w in kandidaten[i + 1:]:
            if u == w:
                continue
            sn = _sinus(punkte[u], punkte[c], punkte[w])
            if i < 1 and w == d[2] and sn > 0.2:
                best = (2.0, u, w)          # das eigene Dreieck, wenn es geht
                break
            if best is None or sn > best[0]:
                best = (sn, u, w)
        if best is not None and best[0] >= 2.0:
            break
    if best is None or best[0] < 0.05:
        return None
    _sn, u, w = best
    tu, tc, tw = (_uv_im(v, eltern_uv, uvs, auf) for v in (u, c, w))
    if tu is None or tc is None or tw is None:
        return None
    return _dreieck(punkte[x], punkte[u], punkte[c], punkte[w], tu, tc, tw)


def nach_stuetz(alt_polys: Sequence, alt_uv: Sequence, alt_face: Sequence,
                uvs: Sequence, neu_polys: Sequence, eltern: Sequence,
                auf: Dict[int, tuple], punkte: Sequence,
                innen: Dict[int, tuple] = None, eltern_alle: Sequence = None):
    """UVs und Flaechennummern fuer das Netz mit Stuetzkanten
    (`subd.stuetzkanten`): Jedes neue Polygon erbt die Flaeche seines
    Elternpolygons. Alte Punkte behalten ihre UV aus dem Elternpolygon;
    neue Punkte auf einer Kante (`auf`: Punkt -> (v, w, t)) liegen in UV
    auf derselben Stelle der Kante, Punkte im Inneren kommen aus der
    Ecke, an der sie gebaut wurden (`innen`: Punkt -> (vor, Ecke, nach);
    baryzentrisch im Dreieck dieser drei Punkte -- eine affine Abbildung
    des ganzen Polygons legte an Kegeln und Freiformflaechen 26 von 5502
    Polygonen des Testmodells C verkehrt herum), sonst aus der affinen
    Abbildung des Elternpolygons (`punkte`: Lage, in der die Stuetzkanten
    gebaut wurden). Ein neuer Punkt auf einer Kante bekommt
    je Paar von UV-Nummern ihrer Enden eine UV -- innerhalb einer Insel
    entsteht keine Naht, an einer Saumkante bleibt sie.

    `eltern_alle` (ab 1.53, step2.paaren): je neuem Polygon alle alten
    Polygone, aus denen es besteht (das erste ist `eltern`). Eine Ecke, die
    nicht zum ersten gehoert, nimmt die UV aus dem Polygon, zu dem sie
    gehoert -- wie dessen andere Polygone, also ohne neue Naht.

    Rueckgabe (uvs, poly_uv, poly_face)."""
    uvs = list(uvs)
    neu_uv: Dict[tuple, int] = {}
    poly_uv, poly_face = [], []
    uv_von: Dict[int, dict] = {}

    def uv_map(k_):
        m_ = uv_von.get(k_)
        if m_ is None:
            m_ = uv_von[k_] = {v: t for v, t in zip(alt_polys[k_], alt_uv[k_])}
        return m_
    for i_, (poly, k0) in enumerate(zip(neu_polys, eltern)):
        alle = list(eltern_alle[i_]) if eltern_alle is not None else [k0]
        if not alle or alle[0] != k0:
            alle = [k0] + [k_ for k_ in alle if k_ != k0]
        f = alt_face[k0]
        abb_von: Dict[int, object] = {}
        ids = []
        for x in poly:
            # Elternpolygon dieser Ecke: das erste, das sie kennt
            k = k0
            t = None
            h = auf.get(x)
            d_ = (innen or {}).get(x)
            for k_ in alle:
                m_ = uv_map(k_)
                if x in m_:
                    k, t = k_, m_[x]
                    break
                if h is not None and h[0] in m_ and h[1] in m_:
                    k = k_
                    break
                if d_ is not None and all(v_ in m_ for v_ in d_):
                    k = k_
                    break
            if t is not None:
                ids.append(t)
                continue
            eltern_uv = uv_map(k)
            if h is not None and h[0] in eltern_uv and h[1] in eltern_uv:
                # Schluessel mit den UV-Nummern der Kantenenden: an einer
                # Saumkante (Zylinder) hat derselbe Punkt zwei UVs.
                ta, tb = eltern_uv[h[0]], eltern_uv[h[1]]
                schluessel = (x, ta, tb)
                t = neu_uv.get(schluessel)
                if t is None:
                    a, b = uvs[ta], uvs[tb]
                    s = h[2]
                    t = len(uvs)
                    uvs.append((a[0] + s * (b[0] - a[0]),
                                a[1] + s * (b[1] - a[1])))
                    neu_uv[schluessel] = t
            else:
                # Punkt im Inneren: gehoert zu genau einem Elternpolygon
                schluessel = (x, -1 - k)
                t = neu_uv.get(schluessel)
                d = (innen or {}).get(x)
                if t is None and d is not None:
                    wert = _innen_uv(x, d, alt_polys[k], eltern_uv, uvs, auf,
                                     punkte)
                    if wert is not None:
                        t = len(uvs)
                        uvs.append((float(wert[0]), float(wert[1])))
                        neu_uv[schluessel] = t
                if t is None:
                    abb = abb_von.get(k)
                    if abb is None:
                        ecken = list(alt_polys[k])
                        abb = abb_von[k] = _affin([punkte[v] for v in ecken],
                                                  [uvs[eltern_uv[v]] for v in ecken])
                    t = len(uvs)
                    uvs.append(tuple(float(z) for z in abb(punkte[x])))
                    neu_uv[schluessel] = t
            ids.append(t)
        poly_uv.append(tuple(ids))
        poly_face.append(f)
    _innen_nachbessern(uvs, poly_uv, neu_polys, neu_uv)
    return uvs, poly_uv, poly_face


def _innen_nachbessern(uvs, poly_uv, neu_polys, neu_uv):
    """Innenpunkte, deren Polygone in UV verkehrt liegen (Splitter neben
    harten Ecken): UV als Parallelogramm-Punkt im Quad (Nachbar + Nachbar -
    Gegenueber), wenn danach weniger ihrer Polygone verkehrt liegen.
    GEMESSEN (Testmodell C, lod 0,1, Stuetzkanten): ohne das 36 von 5 704
    Polygonen verkehrt."""
    innen_t = {t for k, t in neu_uv.items() if len(k) == 2 and k[1] < 0}
    an: Dict[int, list] = {}
    for j, t in enumerate(poly_uv):
        for ti in t:
            if ti in innen_t:
                an.setdefault(ti, []).append(j)

    def verkehrt(js):
        return sum(1 for j in js if flaeche(uvs, [poly_uv[j]]) <= 0)
    for ti, js in an.items():
        vorher = verkehrt(js)
        if not vorher:
            continue
        alt = uvs[ti]
        best = (vorher, alt)
        for j in js:
            t = poly_uv[j]
            if len(t) != 4:
                continue
            i = t.index(ti)
            a, g, b = uvs[t[(i - 1) % 4]], uvs[t[(i + 2) % 4]], uvs[t[(i + 1) % 4]]
            uvs[ti] = (a[0] + b[0] - g[0], a[1] + b[1] - g[1])
            n = verkehrt(js)
            if n < best[0]:
                best = (n, uvs[ti])
        uvs[ti] = best[1]


def teile(poly_face: Sequence, namen: Sequence) -> List[list]:
    """Laeufe [Name, erstes Polygon, Anzahl] in Polygonreihenfolge."""
    out: List[list] = []
    for k, f in enumerate(poly_face):
        name = namen[f] if 0 <= f < len(namen) else "f%04d" % f
        if out and out[-1][0] == name and out[-1][1] + out[-1][2] == k:
            out[-1][2] += 1
        else:
            out.append([name, k, 1])
    return out


def teilnamen(arten: Sequence) -> List[str]:
    """Part-Namen je CAD-Flaeche: f<Nummer>_<Art> (ohne Leerzeichen --
    der OBJ-Weg verwandelt sie leicht in "_032")."""
    return ["f%04d_%s" % (i, a or "Andere") for i, a in enumerate(arten)]


def eintrag(poly_face, arten, polygone: int) -> Dict:
    """Eintrag fuer `.parts.json` eines Objekts."""
    return {"polygons": int(polygone),
            "parts": teile(poly_face, teilnamen(arten))}


def write_parts(path: str, objects: Dict[str, Dict]) -> str:
    """Seitendatei `<obj>.parts.json` neben die OBJ-Datei."""
    import json
    import os
    ziel = os.path.splitext(path)[0] + ".parts.json"
    with open(ziel, "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"uv_rev": UV_REV, "objects": objects}, fh)
    return ziel
