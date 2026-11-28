# -*- coding: utf-8 -*-
"""step2.abwicklung -- gewoelbte Flaechen in die Ebene abwickeln (qk_cad 1.50).

Rueckmeldung (12.10.2026, Kuppel von Teil mit Fenster, gruene Linien):
Reihen parallel zu den Raendern und um das Fenster. Die Verfahren fuer
Ebenen (step2.ebene_raster mit Kreuzraster, Fluss-Layout, Ring, Scheibe;
step2.ebene frei mit Lagen um Loecher) koennen das -- aber nur in der Ebene.
Hier bekommt eine gewoelbte Flaeche eine Abwicklung W: (u, v) -> (x, y), in
der sie fuer diese Verfahren wie eine Ebene aussieht:

* **Zylinder:** x = R u, y = v (laengentreu).
* **Kegel:** Polarkoordinaten um die Spitze; Radius = Abstand zur Spitze auf
  der Mantellinie, Winkel = u |sin(Halbwinkel)| (laengentreu).
* **sonst:** winkeltreu nach LSCM (Levy, Petitjean, Ray, Maillot 2002, "Least
  squares conformal maps for automatic texture atlas generation") ueber ein
  feines Dreiecksnetz der Flaeche (BRepMesh auf einer Kopie), dazwischen
  linear. Nur gelesen, eigene Umsetzung: numpy, CG mit Jacobi-
  Vorkonditionierung auf den Normalgleichungen, zwei Punkte fest.

`Kurve2d` und `Flaeche` huellen pcurve und Flaeche so ein, dass die
Ebenen-Verfahren in (x, y) rechnen: pcurve -> W, Punkt (x, y) -> W^-1 ->
Flaeche. Die Randpunkte bleiben die der CAD-Kanten; neue Punkte liegen auf
der Flaeche.

Dazu Kennzahlen: Verzerrung (Flaechenverhaeltnis 2D/3D der feinen Dreiecke,
98 % gegen 2 %) und Kruemmung (95 %) fuer die Hoechstgroesse der Polygone
(Sehnenfehler h^2 kappa / 8 hoechstens die Toleranz).

Ohne CAD-Kernel testbar: `Lscm.aus_netz` nimmt ein Dreiecksnetz mit UV.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

#: An (ab 1.50).
ABWICKLUNG = True
#: Verzerrung hoechstens (Flaechenverhaeltnis 2D/3D der feinen Dreiecke,
#: 98 % durch 2 %). Darueber passen Groessen in der Abwicklung nicht mehr zur
#: Flaeche.
VERZERRUNG_MAX = 2.0
#: Feines Netz fuer LSCM: so viele Knoten etwa (hoechstens FEIN_MAX).
FEIN_ZIEL = 900
FEIN_MAX = 2500
FEIN_MIN = 30
#: CG: Runden, relative Genauigkeit.
CG_RUNDEN = 4000
CG_TOL = 1e-11


class AbwicklungError(ValueError):
    pass


class _P2:
    """Punkt mit X(), Y() wie gp_Pnt2d."""
    __slots__ = ("x", "y")

    def __init__(self, x, y):
        self.x, self.y = float(x), float(y)

    def X(self):
        return self.x

    def Y(self):
        return self.y


class Abbildung:
    """W: (u, v) -> (x, y) und zurueck."""
    art = ""
    #: Flaechenverhaeltnis max/min (1 = laengentreu)
    verzerrung = 1.0
    #: groesste Kruemmung (1/Laenge), 95 %
    kruemmung = 0.0

    def zu_2d(self, u, v) -> Tuple[float, float]:
        raise NotImplementedError

    def zu_uv(self, x, y) -> Tuple[float, float]:
        raise NotImplementedError

    def h_max(self, toleranz, winkel=None) -> float:
        """Hoechste Polygongroesse, damit der Sehnenfehler die Toleranz nicht
        uebersteigt (h^2 kappa / 8 <= Toleranz) und, mit `winkel` (rad),
        jeder Abschnitt hoechstens um diesen Winkel dreht (h kappa)."""
        if self.kruemmung <= 1e-12:
            return float("inf")
        h = math.sqrt(8.0 * float(toleranz) / self.kruemmung)
        if winkel:
            h = min(h, float(winkel) / self.kruemmung)
        return h


class Kurve2d:
    """pcurve in der Abwicklung."""

    def __init__(self, c2, abb):
        self.c2, self.abb = c2, abb

    def Value(self, t):
        q = self.c2.Value(t)
        return _P2(*self.abb.zu_2d(q.X(), q.Y()))

    def FirstParameter(self):
        return self.c2.FirstParameter()

    def LastParameter(self):
        return self.c2.LastParameter()


class Flaeche:
    """Flaeche, adressiert in der Abwicklung: Value(x, y) -> Raumpunkt."""

    def __init__(self, ad, abb):
        self.ad, self.abb = ad, abb

    def Value(self, x, y):
        u, v = self.abb.zu_uv(x, y)
        return self.ad.Value(u, v)

    def GetType(self):
        return self.ad.GetType()


# ------------------------------------------------------------ genau
class Zylinder(Abbildung):
    art = "zylinder"

    def __init__(self, radius):
        if radius <= 0:
            raise AbwicklungError("Radius")
        self.R = float(radius)
        self.kruemmung = 1.0 / self.R

    def zu_2d(self, u, v):
        return (self.R * u, v)

    def zu_uv(self, x, y):
        return (x / self.R, y)


class Kegel(Abbildung):
    """OCCT: P(u, v) = O + (R + v sin a)(cos u X + sin u Y) + v cos a Z.
    Spitze bei v = -R / sin a; Abstand dort hin rho = sign(sin a)(v + R/sin a)."""
    art = "kegel"

    def __init__(self, radius, halbwinkel, u_mitte=0.0, v_mitte=0.0, v_bereich=None):
        s = math.sin(halbwinkel)
        if abs(s) < 1e-9:
            raise AbwicklungError("Kegel ohne Neigung")
        self.R = float(radius)
        self.d = self.R / s
        self.sig = 1.0 if s > 0 else -1.0
        self.a = abs(s)
        self.phi0 = u_mitte * self.a
        self.flip = 1.0
        # Kruemmung cos a / r (r Abstand zur Achse), am kleinsten r der
        # Flaeche (v_bereich), sonst in der Mitte
        vs = list(v_bereich) if v_bereich else [v_mitte]
        r_m = min(abs(self.R + v * s) for v in vs)
        c = math.cos(halbwinkel)
        if r_m <= 1e-9:
            raise AbwicklungError("Kegel bis zur Spitze")
        self.kruemmung = abs(c) / r_m
        # Orientierung wie (u, v)
        x0, y0 = self.zu_2d(u_mitte, v_mitte)
        x1, y1 = self.zu_2d(u_mitte + 1e-4, v_mitte)
        x2, y2 = self.zu_2d(u_mitte, v_mitte + 1e-4)
        if (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0) < 0:
            self.flip = -1.0

    def zu_2d(self, u, v):
        rho = self.sig * (v + self.d)
        phi = u * self.a
        return (rho * math.cos(phi), self.flip * rho * math.sin(phi))

    def zu_uv(self, x, y):
        y = self.flip * y
        rho = math.hypot(x, y)
        phi = math.atan2(y, x)
        phi = self.phi0 + ((phi - self.phi0 + math.pi) % (2.0 * math.pi) - math.pi)
        return (phi / self.a, self.sig * rho - self.d)


# ------------------------------------------------------------ LSCM
class _Gitter:
    """Punktsuche in einem Dreiecksnetz (2D), ueber ein Raster der
    Dreieckskaesten."""

    def __init__(self, P, T):
        self.P = np.asarray(P, float)
        self.T = np.asarray(T, int)
        lo = self.P.min(axis=0)
        hi = self.P.max(axis=0)
        n = max(1, int(math.sqrt(len(self.T))))
        self.lo = lo
        self.zelle = max((hi - lo).max() / n, 1e-12)
        self.n = (int((hi[0] - lo[0]) / self.zelle) + 1, int((hi[1] - lo[1]) / self.zelle) + 1)
        self.eimer = {}
        A, B, C = self.P[self.T[:, 0]], self.P[self.T[:, 1]], self.P[self.T[:, 2]]
        kl = np.minimum(np.minimum(A, B), C)
        kh = np.maximum(np.maximum(A, B), C)
        i0 = ((kl - lo) / self.zelle).astype(int)
        i1 = ((kh - lo) / self.zelle).astype(int)
        for t in range(len(self.T)):
            for i in range(i0[t, 0], i1[t, 0] + 1):
                for j in range(i0[t, 1], i1[t, 1] + 1):
                    self.eimer.setdefault((i, j), []).append(t)
        # Baryzentrik vorab
        self.A, self.B, self.C = A, B, C
        d = (B[:, 1] - C[:, 1]) * (A[:, 0] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (A[:, 1] - C[:, 1])
        d[np.abs(d) < 1e-300] = 1e-300
        self.d = d

    def _bary(self, t, x, y):
        A, B, C, d = self.A[t], self.B[t], self.C[t], self.d[t]
        l1 = ((B[1] - C[1]) * (x - C[0]) + (C[0] - B[0]) * (y - C[1])) / d
        l2 = ((C[1] - A[1]) * (x - C[0]) + (A[0] - C[0]) * (y - C[1])) / d
        return l1, l2, 1.0 - l1 - l2

    def finde(self, x, y):
        """(Dreieck, (l1, l2, l3)): enthaltendes Dreieck, sonst das naechste
        (Baryzentrik dann ausserhalb, linear fortgesetzt)."""
        i = int((x - self.lo[0]) / self.zelle)
        j = int((y - self.lo[1]) / self.zelle)
        best = None
        for r in range(0, max(self.n) + 1):
            kand = []
            for a in range(i - r, i + r + 1):
                for b in range(j - r, j + r + 1):
                    if r and max(abs(a - i), abs(b - j)) != r:
                        continue
                    kand.extend(self.eimer.get((a, b), ()))
            for t in kand:
                l = self._bary(t, x, y)
                m = min(l)
                if m >= -1e-9:
                    return t, l
                if best is None or m > best[0]:
                    best = (m, t, l)
            if best is not None and r >= 1:
                break
        if best is None:
            raise AbwicklungError("Punkt ausserhalb")
        return best[1], best[2]


def _cg(A_r, A_c, A_v, m, n, b, x0=None):
    """min |A x - b|^2 ueber CG auf A^T A x = A^T b (Jacobi)."""
    def Ax(x):
        return np.bincount(A_r, weights=A_v * x[A_c], minlength=m)

    def ATy(y):
        return np.bincount(A_c, weights=A_v * y[A_r], minlength=n)
    diag = np.bincount(A_c, weights=A_v * A_v, minlength=n)
    diag[diag <= 0] = 1.0
    x = np.zeros(n) if x0 is None else x0.copy()
    r = ATy(b - Ax(x))
    z = r / diag
    p = z.copy()
    rz = r @ z
    r0 = math.sqrt(max(r @ r, 1e-300))
    for _i in range(CG_RUNDEN):
        Ap = ATy(Ax(p))
        pAp = p @ Ap
        if pAp <= 0:
            break
        alpha = rz / pAp
        x += alpha * p
        r -= alpha * Ap
        if math.sqrt(r @ r) <= CG_TOL * r0:
            break
        z = r / diag
        rz_neu = r @ z
        p = z + (rz_neu / rz) * p
        rz = rz_neu
    return x


def _pins_mitte(P, T, a, b, c):
    """Zwei Ecken eines gut geformten Dreiecks nahe der Mitte (Schwerpunkt
    ueber die Dreiecksflaechen), im Abstand wie im Raum.

    GEMESSEN (Kundenmodell, Flaeche 529, 12.10.2026): Mit Knoten 0 und dem
    fernsten Knoten lag ein Pin an der Spitze eines langen schmalen Fingers
    (Schlitz zwischen Rippen, im feinen Netz nur Splitterdreiecke); der
    Finger wurde gestreckt, Verzerrung 11,9 -- die gespiegelte Flaeche 88
    1,16. Mit zwei Pins nebeneinander in der Mitte 1,16 wie dort (der
    Abbildung ist der Massstab egal, die Pins legen nur Lage, Drehung und
    Massstab fest, ohne an einem weichen Teil zu ziehen)."""
    nrm = np.cross(b - a, c - a)
    a3 = 0.5 * np.linalg.norm(nrm, axis=1)
    L = np.max([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1),
                np.linalg.norm(a - c, axis=1)], axis=0)
    form = 2.0 * a3 / np.maximum(L * L, 1e-300)
    sp = (a + b + c) / 3.0
    m = (sp * a3[:, None]).sum(axis=0) / max(a3.sum(), 1e-300)
    d = np.linalg.norm(sp - m, axis=1)
    ok = form >= np.quantile(form, 0.5)
    t = int(np.argmin(np.where(ok, d, np.inf)))
    i, j = int(T[t][0]), int(T[t][1])
    return {i: (0.0, 0.0), j: (float(np.linalg.norm(P[j] - P[i])), 0.0)}


def lscm(P, T, pin=None) -> np.ndarray:
    """2D-Koordinaten (n, 2) eines Dreiecksnetzes (P (n, 3), T (m, 3)),
    winkeltreu nach LSCM. `pin`: {Knoten: (x, y)} (zwei Knoten), sonst
    zwei Ecken eines Dreiecks in der Mitte (`_pins_mitte`)."""
    P = np.asarray(P, float)
    T = np.asarray(T, int)
    n = len(P)
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    e1 = b - a
    l1 = np.linalg.norm(e1, axis=1)
    nrm = np.cross(e1, c - a)
    nl = np.linalg.norm(nrm, axis=1)
    gut = (l1 > 1e-14) & (nl > 1e-14)
    T, a, b, c, e1, l1, nrm, nl = T[gut], a[gut], b[gut], c[gut], e1[gut], l1[gut], nrm[gut], nl[gut]
    x_ = e1 / l1[:, None]
    y_ = np.cross(nrm / nl[:, None], x_)
    q = np.zeros((len(T), 3, 2))
    q[:, 1, 0] = l1
    q[:, 2, 0] = np.einsum("ij,ij->i", c - a, x_)
    q[:, 2, 1] = np.einsum("ij,ij->i", c - a, y_)
    s = 1.0 / np.sqrt(nl)
    rows, cols, vals = [], [], []
    m = len(T)
    for j in range(3):
        j1, j2 = (j + 1) % 3, (j + 2) % 3
        wr = (q[:, j2, 0] - q[:, j1, 0]) * s
        wi = (q[:, j2, 1] - q[:, j1, 1]) * s
        v = T[:, j]
        r_re = 2 * np.arange(m)
        r_im = r_re + 1
        rows += [r_re, r_re, r_im, r_im]
        cols += [2 * v, 2 * v + 1, 2 * v, 2 * v + 1]
        vals += [wr, -wi, wi, wr]
    R = np.concatenate(rows)
    C = np.concatenate(cols)
    V = np.concatenate(vals)
    if pin is None:
        pin = _pins_mitte(P, T, a, b, c)
    fest = np.zeros(2 * n, bool)
    xf = np.zeros(2 * n)
    for k, (px, py) in pin.items():
        fest[2 * k], fest[2 * k + 1] = True, True
        xf[2 * k], xf[2 * k + 1] = px, py
    # rechte Seite aus den festen Punkten
    b_ = -np.bincount(R, weights=V * xf[C], minlength=2 * m)
    nr = -np.ones(2 * n, int)
    nr[~fest] = np.arange(int((~fest).sum()))
    sel = ~fest[C]
    x = _cg(R[sel], nr[C[sel]], V[sel], 2 * m, int((~fest).sum()), b_)
    U = xf.copy()
    U[~fest] = x
    return U.reshape(n, 2)


class Lscm(Abbildung):
    """Stueckweise lineare Abbildung ueber ein feines Dreiecksnetz mit UV."""
    art = "lscm"

    def __init__(self, uv, xy, T, P3=None):
        self.uv = np.asarray(uv, float)
        self.xy = np.asarray(xy, float)
        self.T = np.asarray(T, int)
        self.g_uv = _Gitter(self.uv, self.T)
        self.g_xy = _Gitter(self.xy, self.T)
        self.P3 = None if P3 is None else np.asarray(P3, float)

    @classmethod
    def aus_netz(cls_, P3, uv, T):
        """Aus einem Dreiecksnetz der Flaeche (Punkte im Raum, ihre UV,
        Dreiecke): LSCM, Massstab wie im Raum, Orientierung wie in UV."""
        P3 = np.asarray(P3, float)
        uv = np.asarray(uv, float)
        T = np.asarray(T, int)
        if len(T) < 2 or len(P3) < 4:
            raise AbwicklungError("Netz zu klein")
        xy = lscm(P3, T)
        a3 = 0.5 * np.linalg.norm(np.cross(P3[T[:, 1]] - P3[T[:, 0]], P3[T[:, 2]] - P3[T[:, 0]]), axis=1)

        def fl2(Q):
            A, B, C = Q[T[:, 0]], Q[T[:, 1]], Q[T[:, 2]]
            return 0.5 * ((B[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (B[:, 1] - A[:, 1]) * (C[:, 0] - A[:, 0]))
        a2 = fl2(xy)
        auv = fl2(uv)
        # Orientierung wie in UV (Dreiecke, die in UV und 2D gleich drehen)
        if np.sum(np.sign(a2) * np.sign(auv) * a3) < 0:
            xy[:, 0] *= -1.0
            a2 = -a2
        if np.any(np.sign(a2) * np.sign(auv) <= 0):
            raise AbwicklungError("Abwicklung klappt um (%d Dreiecke)" % int(np.sum(
                np.sign(a2) * np.sign(auv) <= 0)))
        A3, A2 = a3.sum(), np.abs(a2).sum()
        if A2 <= 0 or A3 <= 0:
            raise AbwicklungError("Flaeche 0")
        xy *= math.sqrt(A3 / A2)
        a2 = a2 * (A3 / A2)
        ok = a3 > 1e-9 * A3 / len(T)
        r = np.abs(a2[ok]) / a3[ok]
        abb = cls_(uv, xy, T, P3)
        if len(r):
            lo, hi = np.quantile(r, 0.02), np.quantile(r, 0.98)
            abb.verzerrung = float(hi / max(lo, 1e-12))
        return abb

    def _abb(self, g, Q, x, y):
        t, l = g.finde(x, y)
        a, b, c = self.T[t]
        return (float(l[0] * Q[a][0] + l[1] * Q[b][0] + l[2] * Q[c][0]),
                float(l[0] * Q[a][1] + l[1] * Q[b][1] + l[2] * Q[c][1]))

    def zu_2d(self, u, v):
        return self._abb(self.g_uv, self.xy, u, v)

    def zu_uv(self, x, y):
        return self._abb(self.g_xy, self.uv, x, y)


# ------------------------------------------------------------ mit Kernel
def _feines_netz(face, ausdehnung):
    """(Punkte (n, 3), UV (n, 2), Dreiecke) einer Kopie der Flaeche."""
    from .occ import cls, static
    Copy = cls("BRepBuilderAPI", "BRepBuilderAPI_Copy")
    Mesh = cls("BRepMesh", "BRepMesh_IncrementalMesh")
    TopLoc = cls("TopLoc", "TopLoc_Location")
    as_face = static("TopoDS", "TopoDS", "Face")
    tri_of = static("BRep", "BRep_Tool", "Triangulation")
    defl = ausdehnung / 150.0
    for _versuch in range(6):
        f2 = as_face(Copy(face).Shape())
        Mesh(f2, defl, False, 0.12, False)
        loc = TopLoc()
        tri = tri_of(f2, loc)
        if tri is None or not tri.HasUVNodes():
            raise AbwicklungError("kein feines Netz")
        n = tri.NbNodes()
        if n > FEIN_MAX:
            defl *= 2.0
            continue
        if n < FEIN_MIN and _versuch < 5:
            defl *= 0.4
            continue
        tr = loc.Transformation()
        P = np.array([[tri.Node(i).Transformed(tr).X(), tri.Node(i).Transformed(tr).Y(),
                       tri.Node(i).Transformed(tr).Z()] for i in range(1, n + 1)])
        uv = np.array([[tri.UVNode(i).X(), tri.UVNode(i).Y()] for i in range(1, n + 1)])
        T = np.array([[x - 1 for x in tri.Triangle(i).Get()] for i in range(1, tri.NbTriangles() + 1)])
        return P, uv, T
    raise AbwicklungError("feines Netz zu gross")


def _kruemmung(ad, uv, n=160) -> float:
    """Groesste Hauptkruemmung, 95 % ueber Stichproben der UV-Knoten."""
    from .occ import cls
    try:
        Props = cls("BRepLProp", "BRepLProp_SLProps")
    except Exception:
        return 0.0
    k = []
    idx = np.linspace(0, len(uv) - 1, min(n, len(uv))).astype(int)
    for i in idx:
        try:
            p = Props(ad, float(uv[i][0]), float(uv[i][1]), 2, 1e-7)
            if p.IsCurvatureDefined():
                k.append(max(abs(p.MaxCurvature()), abs(p.MinCurvature())))
        except Exception:
            continue
    if not k:
        return 0.0
    return float(np.quantile(np.array(k), 0.95))


def abbildung(face, ad, ausdehnung) -> Abbildung:
    """Abwicklung einer gewoelbten Flaeche (`ad`: BRepAdaptor_Surface)."""
    from .occ import const
    if not ABWICKLUNG:
        raise AbwicklungError("aus")
    art = ad.GetType()
    try:
        ZYL = const("GeomAbs", "GeomAbs_Cylinder", "GeomAbs_SurfaceType")
        KEG = const("GeomAbs", "GeomAbs_Cone", "GeomAbs_SurfaceType")
        EBN = const("GeomAbs", "GeomAbs_Plane", "GeomAbs_SurfaceType")
    except Exception:
        ZYL = KEG = EBN = None
    if art == EBN:
        raise AbwicklungError("eben")
    if art == ZYL:
        return Zylinder(ad.Cylinder().Radius())
    if art == KEG:
        c = ad.Cone()
        u0, u1 = ad.FirstUParameter(), ad.LastUParameter()
        v0, v1 = ad.FirstVParameter(), ad.LastVParameter()
        return Kegel(c.RefRadius(), c.SemiAngle(), 0.5 * (u0 + u1), 0.5 * (v0 + v1),
                     (v0, v1))
    P, uv, T = _feines_netz(face, ausdehnung)
    abb = Lscm.aus_netz(P, uv, T)
    if abb.verzerrung > VERZERRUNG_MAX:
        raise AbwicklungError("Verzerrung %.2f" % abb.verzerrung)
    abb.kruemmung = _kruemmung(ad, uv)
    return abb
