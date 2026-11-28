"""step2.ebene_fluss -- Ebenen mit Reihen parallel zu den Raendern (qk_cad 1.48.1).

`step2.ebene_raster` legt Ebenen wie von Hand an, aber nur, wenn alle
geraden Kanten an zwei Achsen liegen (Kreuzraster) oder die Flaeche ein
Viereck, eine Scheibe oder ein Ring ist. Alles andere -- schraege Kanten,
Boegen im Umriss, Fenster, mehrere Loecher -- ging an `step2.ebene` (frei
trianguliert und gepaart): dichte Quads ohne Richtung. GEMESSEN am
Kundenteil (11.10.2026, Kundenmodell, Modus ordered): 136 von 184
Ebenen fielen so heraus ("Umriss schraeg" 97, "Umriss nicht gerade" 61).

Rueckmeldung (11.10.2026) zum Profi-Auto: "die polys flowen in der Vorlage
parallel zu den Aussen- und Innenkanten". Das macht ein Modeller so: Reihen
folgen jedem Rand, Linien laufen von Ecken und Polen quer durch die Flaeche,
dazwischen liegen vierseitige Felder mit Raster.

Verfahren (Kreuzfeld wie Kowalski, Ledoux, Frey 2013 "A PDE based approach
to multi-domain partitioning and quadrilateral meshing"; Linien bis zur
ersten Kreuzung wie der "Motorcycle Graph" von Eppstein u. a. 2008 -- nur
gelesen, eigene Umsetzung):

1. Rand jeder Schleife abtasten, Ecken (Knick ueber ECKE_GRAD, kurze Boegen
   mit grosser Drehung) markieren. Runde Loecher und Langloecher (Schleifen
   ohne Ecke) bekommen ein Rechteck nach dem Feld ("Achteck im Kasten"),
   der Ring dazwischen wird spaeter eigens vernetzt.
2. Kreuzfeld: Dreiecksnetz des Gebiets, am Rand z = exp(4 i Winkel der
   Tangente), innen harmonisch (Kotangens-Laplace, CG mit numpy).
3. Pole (Index +-1/4) aus den Dreiecken, an denen das Feld eine Vierteldrehung
   macht; Linien (Separatrizen) von Polen (3 oder 5) und von Ecken (je
   Feldrichtung, die in die Flaeche zeigt) dem Feld entlang bis zum Rand.
4. Jede Linie endet an der ersten Linie, die den Punkt schon frueher
   erreicht hat (T-Stoss). Rand + Linien = ebener Graph, seine Flaechen sind
   die Felder (vier Ecken: Raster; sonst frei).
5. Zahlen, Teilungen und Bauen ueber step2.ebene_raster (patch.solve, TFI,
   Uebergang 3:1, frei).

Geht etwas nicht, liefert `layout` None und die Ebene bleibt beim Bisherigen.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

#: An (ab 1.48.1, Stufe "ordered" und "flow"). Aus: wie 1.48.0 h.
FLUSS = True
#: Knick an einem Stoss (Grad), ab dem er eine Ecke ist.
ECKE_GRAD = 30.0
#: Kurzer Bogen als Ecke: Drehung mindestens BOGEN_GRAD, hoechstens
#: BOGEN_MAX (ein Halbkreis ist keine Ecke), Laenge hoechstens BOGEN_KURZ x
#: Ausdehnung der Flaeche.
BOGEN_GRAD = 55.0
BOGEN_MAX = 120.0
BOGEN_KURZ = 0.25
#: Abtastung des Rands: Abstand hoechstens ABTAST x Ausdehnung.
ABTAST = 1.0 / 70.0
#: Dreiecke fuer das Feld: Groesse hoechstens FELD_H x Ausdehnung.
FELD_H = 1.0 / 20.0
#: Zuwachs der Dreiecksgroesse vom Rand nach innen (je mm).
FELD_GRADIENT = 0.5
#: Hoechstens so viele Punkte im Feldnetz.
FELD_PUNKTE = 2500
#: Grobes Feld nur fuer die Lage der Rechtecke um runde Loecher.
GROB_ABTAST = 1.0 / 30.0
GROB_H = 1.0 / 10.0
#: Schrittweite der Linien (Anteil der Ausdehnung).
SCHRITT = 1.0 / 250.0
#: Feldrichtungen an Ecken: Abstand zu den Randrichtungen (Grad).
ECK_RAND = 25.0
#: Ecke eines Felds: Drehung des Rands an einem Knoten (Grad).
FELD_ECKE = 35.0
#: Fenster fuer die Drehung an Feldecken (x Abtastung)
FENSTER = 4.0
#: Ring um runde Loecher: Breite RING x halbes Lochmass (kleiner bis
#: RING_MIN, wenn kein Platz ist).
RING = 0.8
RING_MIN = 0.25
#: Pole naeher als POL_RAND x Ausdehnung am Rand zaehlen nicht (Rundung an
#: Ecken mit schiefem Winkel).
POL_RAND = 0.01
#: Hoechstens so viele Linien je Ebene.
MAX_LINIEN = 200
#: Linien enden an einem Pol, wenn sie ihm naeher kommen als POL_FANG x
#: Schrittweite.
POL_FANG = 2.5
#: Endpunkte von Linien naeher als ZUSAMMEN x Ausdehnung werden einer.
ZUSAMMEN = 0.012

GRUENDE: Dict[str, int] = {}
_DEBUG_POLY: list = []


class FlussError(ValueError):
    pass


def _nein(grund):
    GRUENDE[grund] = GRUENDE.get(grund, 0) + 1
    return None


# ------------------------------------------------------------------ 2D
def _wrap(a):
    """Winkel nach (-pi, pi]."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _flaeche(pts) -> float:
    return 0.5 * sum(pts[i - 1][0] * pts[i][1] - pts[i][0] * pts[i - 1][1]
                     for i in range(len(pts)))


def _schnitt(p, q, a, b):
    """Schnitt der Strecken p-q und a-b: (s, t) mit p + s (q - p) = a + t (b - a)
    oder None."""
    rx, ry = q[0] - p[0], q[1] - p[1]
    sx, sy = b[0] - a[0], b[1] - a[1]
    den = rx * sy - ry * sx
    if abs(den) < 1e-300:
        return None
    qx, qy = a[0] - p[0], a[1] - p[1]
    s = (qx * sy - qy * sx) / den
    t = (qx * ry - qy * rx) / den
    if -1e-12 <= s <= 1 + 1e-12 and -1e-12 <= t <= 1 + 1e-12:
        return s, t
    return None


class _Gitter:
    """Strecken in Eimern (fuer Schnitte)."""

    def __init__(self, zelle):
        self.z = max(zelle, 1e-12)
        self.e: Dict[Tuple[int, int], list] = {}

    def add(self, a, b, info):
        z = self.z
        x0, x1 = sorted((a[0], b[0]))
        y0, y1 = sorted((a[1], b[1]))
        for i in range(int(math.floor(x0 / z)), int(math.floor(x1 / z)) + 1):
            for j in range(int(math.floor(y0 / z)), int(math.floor(y1 / z)) + 1):
                self.e.setdefault((i, j), []).append((a, b, info))

    def kandidaten(self, a, b):
        z = self.z
        x0, x1 = sorted((a[0], b[0]))
        y0, y1 = sorted((a[1], b[1]))
        gesehen = set()
        for i in range(int(math.floor(x0 / z)), int(math.floor(x1 / z)) + 1):
            for j in range(int(math.floor(y0 / z)), int(math.floor(y1 / z)) + 1):
                for x in self.e.get((i, j), ()):
                    k = id(x)
                    if k not in gesehen:
                        gesehen.add(k)
                        yield x


# ------------------------------------------------------------- Raender
class _Rand:
    """Eine Schleife (Gebiet links): Abtastpunkte, je Punkt (Teil, Parameter)
    oder None (virtuell, Rechteck um ein Loch), Bogenlaenge, Ecken."""

    def __init__(self, pts, refs, virtuell=False):
        self.pts = list(pts)
        self.refs = list(refs)
        self.virtuell = virtuell
        n = len(self.pts)
        s = [0.0]
        for j in range(n):
            a, b = self.pts[j], self.pts[(j + 1) % n]
            s.append(s[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
        self.s = s
        self.ecken: Dict[int, float] = {}        # Punkt -> Drehung (Grad, + konvex)
        self.frei: set = set()                   # Punkte ohne Randwert (kurze Boegen)
        self.bogen_ecken: set = set()            # Ecken aus kurzen Boegen

    @property
    def umfang(self):
        return self.s[-1]

    def punkt(self, s):
        """Punkt bei Bogenlaenge s (zyklisch) und (Strecke j, Anteil f)."""
        L = self.s[-1]
        s = s % L if L > 0 else 0.0
        import bisect
        j = max(0, min(len(self.pts) - 1, bisect.bisect_right(self.s, s) - 1))
        seg = self.s[j + 1] - self.s[j]
        f = 0.0 if seg <= 0 else (s - self.s[j]) / seg
        a, b = self.pts[j], self.pts[(j + 1) % len(self.pts)]
        return (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])), j, f

    def richtung(self, s, vor=True, d=None):
        """Einheitsrichtung des Rands bei s (in Laufrichtung), gemittelt ueber
        eine kurze Strecke d vor bzw. hinter s."""
        if d is None:
            d = 0.5 * min(self.s[1:][k] - self.s[k] for k in range(len(self.pts))) or 1e-9
        p, _j, _f = self.punkt(s)
        q, _j, _f = self.punkt(s + d if vor else s - d)
        dx, dy = (q[0] - p[0], q[1] - p[1]) if vor else (p[0] - q[0], p[1] - q[1])
        L = math.hypot(dx, dy)
        return (dx / L, dy / L) if L > 0 else (1.0, 0.0)


def _abtasten(umlauf, hs):
    """Punkte einer ER._Umlauf-Schleife in Abstaenden <= hs, mit (Teil,
    Parameter) je Punkt; Ecken an Stoessen und kurzen Boegen."""
    from . import ebene_raster as ER
    pts, refs = [], []
    stoss_index = []
    drehung_teil = []
    for i, (o, t0, t1, p16) in enumerate(umlauf.teile):
        L = umlauf.laengen[i]
        n = max(2, min(400, int(math.ceil(L / hs))))
        stoss_index.append(len(pts))
        for k in range(n):
            t = t0 + (t1 - t0) * k / float(n)
            q = o["c2"].Value(t)
            pts.append((q.X(), q.Y()))
            refs.append((i, t))
        # Drehung entlang des Teils
        w = 0.0
        for k in range(1, len(p16) - 1):
            d1 = (p16[k][0] - p16[k - 1][0], p16[k][1] - p16[k - 1][1])
            d2 = (p16[k + 1][0] - p16[k][0], p16[k + 1][1] - p16[k][1])
            if math.hypot(*d1) > 0 and math.hypot(*d2) > 0:
                w += ER._knick(d1, d2)
        drehung_teil.append(w)
    r = _Rand(pts, refs)
    n_t = len(umlauf.teile)
    for i in range(n_t):
        p = umlauf.teile[i - 1][3]
        q = umlauf.teile[i][3]
        d1 = (p[-1][0] - p[-2][0], p[-1][1] - p[-2][1])
        d2 = (q[1][0] - q[0][0], q[1][1] - q[0][1])
        if math.hypot(*d1) <= 0 or math.hypot(*d2) <= 0:
            continue
        w = ER._knick(d1, d2)
        if abs(w) > ECKE_GRAD:
            r.ecken[stoss_index[i]] = w
    return r, drehung_teil, stoss_index


# ----------------------------------------------------------- Feldnetz
class _Feld:
    """Dreiecksnetz des Gebiets mit Kreuzfeld z = exp(4 i theta) je Punkt."""

    def __init__(self, raender, h_max, h_rand):
        import numpy as np
        from . import ebene as E
        punkte, loops = [], []
        for r in raender:
            l = []
            for p in r.pts:
                l.append(len(punkte))
                punkte.append(p)
            loops.append(l)
        self.nb = len(punkte)
        netz = E._cdt(punkte, loops)
        xs = [p[0] for p in punkte]
        ys = [p[1] for p in punkte]
        ausd = max(max(xs) - min(xs), max(ys) - min(ys))
        laengen = []
        for r in raender:
            n = len(r.pts)
            for j in range(n):
                a = r.s[j + 1] - r.s[j]
                b = r.s[j] - r.s[j - 1] if j > 0 else r.s[-1] - r.s[-2]
                laengen.append(0.5 * (a + b))
        h = E.groessenfeld(punkte, laengen, FELD_GRADIENT, h_max)
        try:
            E._verfeinern(netz, h, max_punkte=FELD_PUNKTE)
        except Exception:
            pass
        s0 = len(punkte)
        nutz = sorted({n for t in netz.tri.values() for n in t})
        if any(s0 <= n < s0 + 3 for n in nutz):
            raise FlussError("Superdreieck")
        alt_neu = {}
        xy = []
        for n in range(s0):
            alt_neu[n] = len(xy)
            xy.append(netz.xy[n])
        for n in nutz:
            if n >= s0 + 3:
                alt_neu[n] = len(xy)
                xy.append(netz.xy[n])
        tri = [tuple(alt_neu[n] for n in t) for t in netz.tri.values()]
        self.xy = np.array(xy, float)
        self.tri = np.array(tri, int)
        self.ausd = ausd
        # Nachbarn je Dreieckskante (Kante k gegenueber Ecke k)
        kante = {}
        for ti, (a, b, c) in enumerate(tri):
            kante[(a, b)] = (ti, 2)
            kante[(b, c)] = (ti, 0)
            kante[(c, a)] = (ti, 1)
        nb = np.full((len(tri), 3), -1, int)
        for (a, b), (ti, k) in kante.items():
            o = kante.get((b, a))
            if o is not None:
                nb[ti, k] = o[0]
        self.nachbar = nb
        # Eimer: Dreieck je Zelle (Start einer Suche)
        sp = self.xy[self.tri].mean(1)
        x0, y0 = self.xy.min(0)
        self.e0 = (float(x0), float(y0))
        self.ez = max(ausd / 40.0, 1e-12)
        self.eimer = {}
        for ti in range(len(tri)):
            key = (int((sp[ti, 0] - x0) // self.ez), int((sp[ti, 1] - y0) // self.ez))
            self.eimer.setdefault(key, ti)
        self.z = None

    # -------------------------------------------------------- Feld rechnen
    def rechnen(self, randwerte):
        """randwerte: {Punkt: komplexes z (|z| = 1)}; uebrige harmonisch."""
        import numpy as np
        xy, tri = self.xy, self.tri
        n = len(xy)
        P0, P1, P2 = xy[tri[:, 0]], xy[tri[:, 1]], xy[tri[:, 2]]

        def cot(a, b, c):
            u, v = b - a, c - a
            cr = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
            dt = (u * v).sum(1)
            return dt / np.maximum(cr, 1e-300)
        c0, c1, c2 = cot(P0, P1, P2), cot(P1, P2, P0), cot(P2, P0, P1)
        I = np.concatenate([tri[:, 1], tri[:, 2], tri[:, 0]])
        J = np.concatenate([tri[:, 2], tri[:, 0], tri[:, 1]])
        W = 0.5 * np.concatenate([c0, c1, c2])
        # gleiche Kante aus zwei Dreiecken zusammenfassen, negative abschneiden
        a_, b_ = np.minimum(I, J), np.maximum(I, J)
        key = a_ * n + b_
        order = np.argsort(key)
        key, a_, b_, W = key[order], a_[order], b_[order], W[order]
        neu = np.concatenate([[True], key[1:] != key[:-1]])
        grp = np.cumsum(neu) - 1
        Wg = np.bincount(grp, weights=W)
        a_, b_ = a_[neu], b_[neu]
        mittel = float(np.mean(np.abs(Wg))) or 1.0
        Wg = np.maximum(Wg, 1e-3 * mittel)
        fest = np.zeros(n, bool)
        z = np.zeros(n, complex)
        for i, w in randwerte.items():
            fest[i] = True
            z[i] = w
        frei = ~fest
        if not frei.any():
            self.z = z
            return
        diag = np.bincount(a_, weights=Wg, minlength=n) + np.bincount(b_, weights=Wg, minlength=n)

        def lap(x):
            d = x[a_] - x[b_]
            y = np.zeros(n, complex)
            np.add.at(y, a_, Wg * d)
            np.add.at(y, b_, -Wg * d)
            return y
        # L_FF x_F = - L_FB z_B
        rhs = -lap(np.where(fest, z, 0))
        rhs[fest] = 0
        x = np.zeros(n, complex)
        # Startwert: Mittel der Randwerte (vermeidet Null im Innern am Anfang)
        x[frei] = 0.0

        def A(v):
            v = np.where(frei, v, 0)
            y = lap(v)
            y[fest] = 0
            return y
        M = np.where(frei, 1.0 / np.maximum(diag, 1e-300), 0.0)
        r = rhs - A(x)
        zz = M * r
        p = zz.copy()
        rz = np.vdot(r, zz)
        n0 = math.sqrt(abs(np.vdot(rhs, rhs))) or 1.0
        for _it in range(4 * n + 50):
            Ap = A(p)
            den = np.vdot(p, Ap)
            if abs(den) < 1e-300:
                break
            al = rz / den
            x = x + al * p
            r = r - al * Ap
            if math.sqrt(abs(np.vdot(r, r))) < 1e-10 * n0:
                break
            zz = M * r
            rz2 = np.vdot(r, zz)
            p = zz + (rz2 / rz) * p
            rz = rz2
        z[frei] = x[frei]
        self.z = z

    # ------------------------------------------------------ Feld abfragen
    def finde(self, p, start=None):
        """Dreieck mit p oder None (ausserhalb): Laufen ueber Nachbarn ab
        `start` bzw. einem Dreieck aus dem Eimer von p; scheitert das Laufen
        (Loch dazwischen), alle Dreiecke pruefen."""
        t = self._laufen(p, start) if start is not None and start >= 0 else None
        if t is not None:
            return t
        key = (int((p[0] - self.e0[0]) // self.ez), int((p[1] - self.e0[1]) // self.ez))
        st = None
        for r in range(3):
            for i in range(key[0] - r, key[0] + r + 1):
                for j in range(key[1] - r, key[1] + r + 1):
                    if (i, j) in self.eimer:
                        st = self.eimer[(i, j)]
                        break
                if st is not None:
                    break
            if st is not None:
                break
        if st is not None:
            t = self._laufen(p, st)
            if t is not None:
                return t
        return self._alle(p)

    def _alle(self, p):
        import numpy as np
        A, B, C = self.xy[self.tri[:, 0]], self.xy[self.tri[:, 1]], self.xy[self.tri[:, 2]]
        tol = -1e-12 * self.ausd ** 2
        w0 = (B[:, 0] - A[:, 0]) * (p[1] - A[:, 1]) - (B[:, 1] - A[:, 1]) * (p[0] - A[:, 0])
        w1 = (C[:, 0] - B[:, 0]) * (p[1] - B[:, 1]) - (C[:, 1] - B[:, 1]) * (p[0] - B[:, 0])
        w2 = (A[:, 0] - C[:, 0]) * (p[1] - C[:, 1]) - (A[:, 1] - C[:, 1]) * (p[0] - C[:, 0])
        ok = np.nonzero((w0 >= tol) & (w1 >= tol) & (w2 >= tol))[0]
        return int(ok[0]) if len(ok) else None

    def _laufen(self, p, t):
        xy, tri, nb = self.xy, self.tri, self.nachbar
        for _k in range(len(tri) + 10):
            a, b, c = tri[t]
            pa, pb, pc = xy[a], xy[b], xy[c]
            # Kante k gegenueber Ecke k
            raus = None
            for k, (u, v) in enumerate(((pb, pc), (pc, pa), (pa, pb))):
                if (v[0] - u[0]) * (p[1] - u[1]) - (v[1] - u[1]) * (p[0] - u[0]) < -1e-14 * self.ausd ** 2:
                    raus = k
                    break
            if raus is None:
                return t
            n_ = nb[t, raus]
            if n_ < 0:
                return None
            t = n_
        return None

    def bary(self, t, p):
        xy, tri = self.xy, self.tri
        a, b, c = tri[t]
        pa, pb, pc = xy[a], xy[b], xy[c]
        d = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
        if abs(d) < 1e-300:
            return (1 / 3.0, 1 / 3.0, 1 / 3.0)
        l1 = ((p[0] - pa[0]) * (pc[1] - pa[1]) - (p[1] - pa[1]) * (pc[0] - pa[0])) / d
        l2 = ((pb[0] - pa[0]) * (p[1] - pa[1]) - (pb[1] - pa[1]) * (p[0] - pa[0])) / d
        return (1 - l1 - l2, l1, l2)

    def winkel(self, t, p):
        """theta (eine der vier Richtungen) bei p in Dreieck t."""
        l = self.bary(t, p)
        a, b, c = self.tri[t]
        z = l[0] * self.z[a] + l[1] * self.z[b] + l[2] * self.z[c]
        return math.atan2(z.imag, z.real) / 4.0, abs(z)


def _naechste(theta, d):
    """Richtung des Kreuzes theta, die d am naechsten liegt."""
    w = math.atan2(d[1], d[0])
    k = round((w - theta) / (math.pi / 2.0))
    a = theta + k * math.pi / 2.0
    return (math.cos(a), math.sin(a))


# ------------------------------------------------------------ Randwerte
def _randwerte(raender, basis=0):
    """z je Randpunkt: exp(4 i Tangentenwinkel); an Ecken das Mittel beider
    Seiten, wenn sie bis auf ~30 Grad zusammenpassen, sonst frei."""
    out = {}
    k = basis
    for r in raender:
        n = len(r.pts)
        for j in range(n):
            if j in r.frei:
                continue
            a, b, c = r.pts[j - 1], r.pts[j], r.pts[(j + 1) % n]
            w1 = math.atan2(b[1] - a[1], b[0] - a[0])
            w2 = math.atan2(c[1] - b[1], c[0] - b[0])
            z1 = complex(math.cos(4 * w1), math.sin(4 * w1))
            z2 = complex(math.cos(4 * w2), math.sin(4 * w2))
            s = z1 + z2
            if abs(s) > 1.0:
                out[k + j] = s / abs(s)
        k += n
    return out


# ------------------------------------------------------------------ Pole
def _pole(feld):
    """[(x, y, k)] mit k = +1 (Valenz 3) oder -1 (Valenz 5)."""
    import numpy as np
    z = feld.z
    phi = np.angle(z)
    t = feld.tri
    d = lambda a, b: (phi[b] - phi[a] + np.pi) % (2 * np.pi) - np.pi
    s = d(t[:, 0], t[:, 1]) + d(t[:, 1], t[:, 2]) + d(t[:, 2], t[:, 0])
    k = np.rint(s / (2 * np.pi)).astype(int)
    out = []
    for ti in np.nonzero(k)[0]:
        a, b, c = t[ti]
        za, zb, zc = z[a], z[b], z[c]
        # Nullstelle der linearen Interpolation
        m = np.array([[(zb - za).real, (zc - za).real], [(zb - za).imag, (zc - za).imag]])
        try:
            l1, l2 = np.linalg.solve(m, [-za.real, -za.imag])
        except np.linalg.LinAlgError:
            l1 = l2 = 1 / 3.0
        if not (-0.05 <= l1 <= 1.05 and -0.05 <= l2 <= 1.05 and l1 + l2 <= 1.05):
            l1 = l2 = 1 / 3.0
        p = (1 - l1 - l2) * feld.xy[a] + l1 * feld.xy[b] + l2 * feld.xy[c]
        out.append((float(p[0]), float(p[1]), int(k[ti])))
    return out


def _randabstand(p, gitter, r_max):
    """Kleinster Abstand von p zu einer Randstrecke (bis r_max)."""
    best = r_max
    for a, b, _i in gitter.kandidaten((p[0] - r_max, p[1] - r_max), (p[0] + r_max, p[1] + r_max)):
        dx, dy = b[0] - a[0], b[1] - a[1]
        L2 = dx * dx + dy * dy
        f = 0.0 if L2 <= 0 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / L2))
        d = math.hypot(p[0] - a[0] - f * dx, p[1] - a[1] - f * dy)
        best = min(best, d)
    return best


def _pol_richtungen(feld, p, k, rho):
    """Richtungen (Winkel) der Linien eines Pols: wo das Feld radial zeigt."""
    m = 72
    werte = []
    t = None
    for s in range(m):
        psi = 2 * math.pi * s / m
        q = (p[0] + rho * math.cos(psi), p[1] + rho * math.sin(psi))
        t = feld.finde(q, t)
        if t is None:
            werte.append(None)
            continue
        th, _mag = feld.winkel(t, q)
        g = (th - psi + math.pi / 4) % (math.pi / 2) - math.pi / 4
        werte.append(g)
    out = []
    for s in range(m):
        g0, g1 = werte[s], werte[(s + 1) % m]
        if g0 is None or g1 is None:
            continue
        if g0 > 0 >= g1 and g0 - g1 < math.pi / 4:
            f = g0 / (g0 - g1)
            out.append(2 * math.pi * (s + f) / m)
    soll = 3 if k > 0 else 5
    if len(out) == soll:
        return out
    # Ersatz: Modell theta = theta0 + k/4 psi (kleinste Quadrate in z)
    acc = complex(0.0, 0.0)
    for s in range(m):
        if werte[s] is None:
            continue
        psi = 2 * math.pi * s / m
        th = werte[s] + psi            # theta bis auf Vielfache von pi/2
        a = 4.0 * (th - 0.25 * k * psi)
        acc += complex(math.cos(a), math.sin(a))
    if abs(acc) <= 1e-9:
        return None
    th0 = math.atan2(acc.imag, acc.real) / 4.0
    f = 1.0 - 0.25 * k
    return [((th0 + j * math.pi / 2.0) / f) % (2 * math.pi) for j in range(soll)]


# ---------------------------------------------------------------- Linien
def _angleichen(pts, ziel, anfang=False):
    """Polylinie so verbiegen, dass sie in `ziel` endet (bzw. beginnt):
    Verschiebung weich ueber das letzte Stueck verteilt (kein Knick)."""
    if len(pts) < 2:
        return
    if anfang:
        pts.reverse()
    e = pts[-1]
    dx, dy = ziel[0] - e[0], ziel[1] - e[1]
    d = math.hypot(dx, dy)
    if d > 0:
        L = _laenge(pts)
        D = min(0.45 * L, max(5.0 * d, 1e-12))
        acc = 0.0
        for i in range(len(pts) - 1, -1, -1):
            if i < len(pts) - 1:
                a, b = pts[i], pts[i + 1]
                acc += math.hypot(b[0] - a[0], b[1] - a[1])
            if acc > D:
                break
            w = 0.5 * (1.0 + math.cos(math.pi * acc / D)) if D > 0 else 1.0
            pts[i] = (pts[i][0] + w * dx, pts[i][1] + w * dy)
        pts[-1] = (float(ziel[0]), float(ziel[1]))
    if anfang:
        pts.reverse()


def _spur(feld, p0, d0, schritt, gitter, quellen, eigen=None, max_len=None, fang=None):
    """Feldlinie ab p0 in Richtung d0 bis zum Rand oder bis sie auf eine
    andere Quelle (Pol, Ecke) trifft, die eine Linie in Gegenrichtung hat
    (dieselbe Feldlinie von der anderen Seite). Rueckgabe (Punkte, Ende) mit
    Ende ("rand", Rand, Strecke, Anteil), ("quelle", Schluessel) oder
    ("offen",)."""
    pts = [p0]
    p, d = p0, d0
    t = feld.finde((p0[0] + 0.25 * schritt * d0[0], p0[1] + 0.25 * schritt * d0[1]))
    if t is None:
        t = feld.finde(p0)
    if t is None:
        return pts, ("offen",)
    laenge = 0.0
    max_len = max_len or 1e30
    fang = fang or POL_FANG * schritt
    cos_gegen = math.cos(math.radians(35.0))
    while laenge < max_len:
        t1 = feld.finde(p, t)
        if t1 is None:
            t1 = t
        th, _m = feld.winkel(t1, p)
        d1 = _naechste(th, d)
        pm = (p[0] + 0.5 * schritt * d1[0], p[1] + 0.5 * schritt * d1[1])
        tm = feld.finde(pm, t1)
        if tm is not None:
            thm, _m = feld.winkel(tm, pm)
            dm = _naechste(thm, d1)
        else:
            dm = d1
        q = (p[0] + schritt * dm[0], p[1] + schritt * dm[1])
        # andere Quelle mit einer Linie in Gegenrichtung (dieselbe Feldlinie
        # von der anderen Seite)? Vor dem Randtest: Ecken liegen am Rand.
        if laenge > 2.0 * fang:
            for key, (pq, richtungen) in quellen.items():
                if key == eigen:
                    continue
                if abs(q[0] - pq[0]) > 2 * fang + schritt or abs(q[1] - pq[1]) > 2 * fang + schritt:
                    continue
                dx, dy = q[0] - p[0], q[1] - p[1]
                L2 = dx * dx + dy * dy
                f = 0.0 if L2 <= 0 else max(0.0, min(1.0, ((pq[0] - p[0]) * dx + (pq[1] - p[1]) * dy) / L2))
                c = (p[0] + f * dx, p[1] + f * dy)
                if math.hypot(c[0] - pq[0], c[1] - pq[1]) >= 2 * fang:
                    continue
                if any(-(r[0] * dm[0] + r[1] * dm[1]) > cos_gegen for r in richtungen):
                    pts.append(c)
                    _angleichen(pts, pq)
                    return pts, ("quelle", key)
        # Rand getroffen?
        best = None
        for a, b, info in gitter.kandidaten(p, q):
            st = _schnitt(p, q, a, b)
            if st is None:
                continue
            if laenge == 0.0 and st[0] < 1e-6:
                continue
            if best is None or st[0] < best[0]:
                best = (st[0], st[1], info)
        if best is not None:
            s, f, (ri, j) = best
            x = (p[0] + s * (q[0] - p[0]), p[1] + s * (q[1] - p[1]))
            pts.append(x)
            return pts, ("rand", ri, j, f)
        tq = feld.finde(q, tm if tm is not None else t1)
        if tq is None:
            # ausserhalb ohne Schnitt (Rundung am Rand): beenden
            return pts, ("offen",)
        pts.append(q)
        laenge += schritt
        p, d, t = q, dm, tq
    return pts, ("offen",)


# ---------------------------------------------------------- Rechtecke
#: Ab 1.48.1: Fenster mit gerundeten Ecken (vier kurze Boegen, je etwa 90
#: Grad, keine scharfe Ecke) liegen wie runde Loecher in einem Rechteck --
#: ein Ring Quads parallel zum Fenster, die Linien gehen von den Ecken des
#: Rechtecks aus. GEMESSEN (Testkoerper Bogenplatte, Fenster 30 x 14 mit
#: R2, 11.10.2026): Die Linien von den Bogenmitten liefen schraeg in die
#: Flaeche, die acht Abschnitte je Bogen mussten in den Feldern daneben
#: abgebaut werden -- Faecher aus spitzen Quads an allen vier Ecken.
FENSTER_KASTEN = True
FENSTER_WINKEL = (60.0, 120.0)


#: Rundes Loch ohne Platz fuer ein Rechteck: vier Ansatzpunkte am Loch
#: statt das Fluss-Layout der ganzen Ebene aufzugeben.
LOCH_OHNE_KASTEN = True
#: ... aber hoechstens so viele Loecher je Ebene (Lochbleche mit dicht
#: liegenden Bohrungen nimmt das Kreuzraster mit gemeinsamen Stegen; gesehen
#: an Lochscheibe: 179 Loecher ohne Platz in 8 Ebenen, keine wurde besser)
LOCH_OHNE_MAX = 4


def _vier_ecken(r, feld1) -> None:
    """Vier Punkte am Loch (in Feldrichtung vom Mittelpunkt aus) als Ecken
    ohne Knick: dort setzen Linien senkrecht zum Rand an."""
    n = len(r.pts)
    cx = sum(p[0] for p in r.pts) / float(n)
    cy = sum(p[1] for p in r.pts) / float(n)
    th = 0.0
    if feld1 is not None:
        t = feld1.finde((cx, cy))
        if t is not None:
            th = feld1.winkel(t, (cx, cy))[0]
    r.eck_dir = getattr(r, "eck_dir", None) or {}
    for q in range(4):
        dx, dy = math.cos(th + q * math.pi / 2.0), math.sin(th + q * math.pi / 2.0)
        j = max(range(n), key=lambda jj: (r.pts[jj][0] - cx) * dx + (r.pts[jj][1] - cy) * dy)
        a, b, c = r.pts[j - 1], r.pts[j], r.pts[(j + 1) % n]
        r.ecken[j] = 0.0
        r.eck_dir[j] = (_einheit((b[0] - a[0], b[1] - a[1])), _einheit((c[0] - b[0], c[1] - b[1])))


def _im_kasten(r) -> bool:
    """Loch, das ein Rechteck bekommt: rund (keine Ecke) oder ein Fenster
    mit vier gerundeten Ecken."""
    if not r.ecken:
        return True
    if not FENSTER_KASTEN or len(r.ecken) != 4:
        return False
    return all(j in r.bogen_ecken and FENSTER_WINKEL[0] <= abs(w) <= FENSTER_WINKEL[1]
               for j, w in r.ecken.items())


def _kasten(r, feld1, rand_gitter, aussen_pts, loch_polys, kaesten, hs):
    """Rechteck um ein rundes Loch / Langloch (Schleife ohne Ecke), nach dem
    Feld ausgerichtet (Langloch: nach seiner Achse; Fenster mit gerundeten
    Ecken: nach seinen Seiten). Rueckgabe (Ecken gegen den Uhrzeigersinn,
    Mitte, Breite) oder None."""
    import numpy as np
    from . import ebene_raster as ER
    P = np.array(r.pts, float)
    c = P.mean(0)
    Q = P - c
    C = Q.T @ Q / len(Q)
    ev, evec = np.linalg.eigh(C)
    if r.ecken:
        # Fenster: Richtung der Seiten -- Mittel der Randrichtungen modulo
        # 90 Grad, nach Laenge gewichtet (die geraden Seiten ueberwiegen;
        # die Sehnen an den Bogenenden sind um die halbe Abtastung gedreht,
        # GESEHEN an der Kappe: Rechteck 11 Grad schief)
        z = 0j
        n_ = len(r.pts)
        for j in range(n_):
            a_, b_ = r.pts[j], r.pts[(j + 1) % n_]
            dx, dy = b_[0] - a_[0], b_[1] - a_[1]
            L_ = math.hypot(dx, dy)
            if L_ > 0:
                z += L_ * complex(math.cos(4 * math.atan2(dy, dx)), math.sin(4 * math.atan2(dy, dx)))
        th = math.atan2(z.imag, z.real) / 4.0
    elif ev[1] > 2.25 * max(ev[0], 1e-300):
        th = math.atan2(evec[1, 1], evec[0, 1])
    else:
        t = feld1.finde((float(c[0]), float(c[1]))) if feld1 is not None else None
        th = feld1.winkel(t, (float(c[0]), float(c[1])))[0] if t is not None else 0.0
    u = np.array([math.cos(th), math.sin(th)])
    v = np.array([-u[1], u[0]])
    a = float(np.abs(Q @ u).max())
    b = float(np.abs(Q @ v).max())
    for anteil in (RING, 0.6 * RING, RING_MIN):
        m = anteil * min(a, b)
        A, B = a + m, b + m
        ecken = [c - A * u - B * v, c + A * u - B * v, c + A * u + B * v, c - A * u + B * v]
        ecken = [(float(e[0]), float(e[1])) for e in ecken]
        ok = all(ER._innen(e, aussen_pts) for e in ecken)
        ok = ok and not any(ER._innen(e, lp) for lp in loch_polys for e in ecken)
        if ok:
            for i in range(4):
                p, q = ecken[i], ecken[(i + 1) % 4]
                for x, y, _info in rand_gitter.kandidaten(p, q):
                    if _schnitt(p, q, x, y) is not None:
                        ok = False
                        break
                if not ok:
                    break
        if ok:
            # andere Rechtecke: nicht ueberlappen (Abstand >= hs)
            for e2 in kaesten:
                if any(ER._innen(e, e2) for e in ecken) or any(ER._innen(e, ecken) for e in e2):
                    ok = False
                    break
                for i in range(4):
                    for j in range(4):
                        if _schnitt(ecken[i], ecken[(i + 1) % 4], e2[j], e2[(j + 1) % 4]) is not None:
                            ok = False
                if not ok:
                    break
        if ok:
            # Abstand zum Rand mindestens die halbe Ringbreite
            for e in ecken:
                if _randabstand(e, rand_gitter, 0.5 * m) < 0.5 * m:
                    ok = False
                    break
        if ok:
            return ecken, (float(c[0]), float(c[1])), m
    return None


def _kasten_rand(ecken, hs):
    """Rechteck als Lochschleife (Uhrzeigersinn, Gebiet links), Ecken markiert."""
    cw = [ecken[0], ecken[3], ecken[2], ecken[1]]
    pts, eck_idx = [], []
    for i in range(4):
        p, q = cw[i], cw[(i + 1) % 4]
        L = math.hypot(q[0] - p[0], q[1] - p[1])
        n = max(2, int(math.ceil(L / hs)))
        eck_idx.append(len(pts))
        for k in range(n):
            f = k / float(n)
            pts.append((p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1])))
    r = _Rand(pts, [None] * len(pts), virtuell=True)
    for j in eck_idx:
        r.ecken[j] = -90.0
    r.eck_dir = {}
    n = len(pts)
    for j in eck_idx:
        a, b, c = pts[j - 1], pts[j], pts[(j + 1) % n]
        r.eck_dir[j] = (_einheit((b[0] - a[0], b[1] - a[1])), _einheit((c[0] - b[0], c[1] - b[1])))
    return r


def _einheit(d):
    L = math.hypot(d[0], d[1])
    return (d[0] / L, d[1] / L) if L > 0 else (1.0, 0.0)


# ------------------------------------------------------------ Graph
class _Kante:
    """Halbkante: Punkte (von Anfang zu Ende), Art ("rand", r, va, vb) oder
    ("sehne", cid, vorwaerts), Anfangs-/End-Knoten."""
    __slots__ = ("pts", "art", "a", "b", "zwilling", "nr")

    def __init__(self, pts, art, a, b):
        self.pts, self.art, self.a, self.b = pts, art, a, b
        self.zwilling = None
        self.nr = -1


def _richtung_ab(pts, d):
    """Winkel der Richtung vom ersten Punkt zu dem Punkt in Abstand d."""
    p0 = pts[0]
    acc = 0.0
    for a, b in zip(pts, pts[1:]):
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        if acc + L >= d and L > 0:
            f = (d - acc) / L
            q = (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]))
            return math.atan2(q[1] - p0[1], q[0] - p0[0])
        acc += L
    q = pts[-1]
    return math.atan2(q[1] - p0[1], q[0] - p0[0])


def _laenge(pts):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))


def _bis(pts, s):
    """Polylinie bis Bogenlaenge s (letzter Punkt genau bei s)."""
    out = [pts[0]]
    acc = 0.0
    for a, b in zip(pts, pts[1:]):
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        if acc + L >= s:
            f = 0.0 if L <= 0 else (s - acc) / L
            out.append((a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])))
            return out
        out.append(b)
        acc += L
    return out


def _stueck(pts, s0, s1):
    """Teil der Polylinie von Bogenlaenge s0 bis s1 (s0 < s1)."""
    out = []
    acc = 0.0
    for a, b in zip(pts, pts[1:]):
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        if L <= 0:
            continue
        if not out and acc + L >= s0:
            f = (s0 - acc) / L
            out.append((a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])))
        if out and acc + L >= s1:
            f = (s1 - acc) / L
            out.append((a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])))
            return out
        if out:
            out.append(b)
        acc += L
    if not out:
        out = [pts[-1]]
    if len(out) == 1:
        out.append(pts[-1])
    return out


#: Zwei Linien gelten als dieselbe Feldlinie, wenn jede an der Quelle der
#: anderen naeher vorbeilaeuft als PAAR_ANTEIL x Abstand der Quellen
#: (hoechstens PAAR_MAX x Ausdehnung).
PAAR_ANTEIL = 0.15
PAAR_MAX = 0.08


def _naechster(pts, q):
    """(Abstand, Bogenlaenge, Punkt) des Punkts der Polylinie, der q am
    naechsten liegt."""
    best = None
    acc = 0.0
    for a, b in zip(pts, pts[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        L2 = dx * dx + dy * dy
        L = math.sqrt(L2)
        f = 0.0 if L2 <= 0 else max(0.0, min(1.0, ((q[0] - a[0]) * dx + (q[1] - a[1]) * dy) / L2))
        c = (a[0] + f * dx, a[1] + f * dy)
        d = math.hypot(c[0] - q[0], c[1] - q[1])
        if best is None or d < best[0]:
            best = (d, acc + f * L, c)
        acc += L
    return best


def _paare_verbinden(spuren, quellen, fang, groesse):
    n = len(spuren)
    weg = set()
    for a_ in range(n):
        A = spuren[a_]
        if a_ in weg or A["ende"][0] == "quelle":
            continue
        S1 = A["quelle"]
        p1 = quellen[S1][0]
        for b_ in range(n):
            if b_ == a_ or b_ in weg:
                continue
            B = spuren[b_]
            S2 = B["quelle"]
            if S2 == S1 or B["ende"][0] == "quelle":
                continue
            p2 = quellen[S2][0]
            abstand = math.hypot(p1[0] - p2[0], p1[1] - p2[1])
            grenze = max(2.0 * fang, min(PAAR_ANTEIL * abstand, PAAR_MAX * groesse))
            dA = _naechster(A["pts"], p2)
            if dA is None or dA[0] > grenze or dA[1] < 0.3 * abstand:
                continue
            dB = _naechster(B["pts"], p1)
            if dB is None or dB[0] > grenze:
                continue
            # gegenlaeufig: Richtung von A bei S2 gegen Anfangsrichtung von B
            pa = _bis(A["pts"], max(0.0, dA[1] - fang))
            ra = _einheit((dA[2][0] - pa[-1][0], dA[2][1] - pa[-1][1]))
            q0, q1 = B["pts"][0], B["pts"][min(3, len(B["pts"]) - 1)]
            rb = _einheit((q1[0] - q0[0], q1[1] - q0[1]))
            if -(ra[0] * rb[0] + ra[1] * rb[1]) < math.cos(math.radians(35)):
                continue
            neu = _bis(A["pts"], dA[1])
            _angleichen(neu, p2)
            A["pts"] = neu
            A["ende"] = ("quelle", S2)
            A["laenge"] = _laenge(neu)
            weg.add(b_)
            break
    if weg:
        spuren[:] = [s_ for i, s_ in enumerate(spuren) if i not in weg]


# --------------------------------------------------------------- Layout
def layout(k) -> Optional[dict]:
    """Aufteilung einer Ebene (aus step2.ebene.candidate) mit Linien nach dem
    Kreuzfeld, oder None. Format fuer step2.ebene_raster (art "fluss")."""
    if not FLUSS:
        return None
    try:
        return _layout(k)
    except FlussError as exc:
        return _nein(str(exc)[:60])
    except Exception as exc:                          # nie den Lauf anhalten
        import os as _os
        if _os.environ.get("QK_FLUSS_DEBUG"):
            import traceback
            traceback.print_exc()
        return _nein("Fehler %s" % type(exc).__name__)


def _layout(k) -> dict:
    r = roh(k)
    return _aufraeumen(k, r["umlaeufe"], r["raender"], r["dom"], r["dom_ri"],
                       r["kaesten"], list(r["spuren"]), r["pole"], r["groesse"], r["hs"])


def roh(k) -> dict:
    """Teil des Layouts, der nicht von der Teilung der Kanten abhaengt
    (Rand, Ecken, Rechtecke, Feld, Pole, Linien); einmal je Ebene gerechnet
    und in k["_fluss_roh"] gemerkt -- der Vorlauf in step2.grid braucht die
    Enden der Linien, bevor die Kanten geteilt werden."""
    r = k.get("_fluss_roh")
    if r is None:
        try:
            r = _roh(k)
        except Exception as exc:
            r = exc
        k["_fluss_roh"] = r
    if isinstance(r, Exception):
        raise r
    return r


def endpunkte(k):
    """(Vorkommen, Kantenparameter) der Linienenden auf echten Raendern
    (fuer den Vorlauf in step2.grid). Leer, wenn das Layout nicht geht."""
    try:
        r = roh(k)
    except Exception:
        return []
    out = []
    for sp in r["spuren"]:
        if sp["ende"][0] != "rand":
            continue
        _w, d, j, f = sp["ende"]
        ri = r["dom_ri"][d]
        if ri is None:
            continue
        rr = r["dom"][d]
        u = r["umlaeufe"][ri]
        ref_a, ref_b = rr.refs[j], rr.refs[(j + 1) % len(rr.pts)]
        if ref_a[0] == ref_b[0]:
            i_, t_ = ref_a[0], ref_a[1] + f * (ref_b[1] - ref_a[1])
        else:
            i_ = ref_a[0]
            t_ = ref_a[1] + f * (u.teile[i_][2] - ref_a[1])
        out.append((u.teile[i_][0], t_))
    return out


def _roh(k) -> dict:
    import numpy as np
    from . import ebene_raster as ER
    loops = k["loops"]
    roh = []
    for occs in loops:
        pts = [p for o in occs for p in ER._stueck_pts(o)[:-1]]
        roh.append(abs(ER._flaeche(pts)))
    ia = max(range(len(loops)), key=lambda i: roh[i])
    umlaeufe = [ER._Umlauf(loops[ia], True)] + \
        [ER._Umlauf(l, False) for i, l in enumerate(loops) if i != ia]
    groesse = ER._ausdehnung(k, umlaeufe)
    if groesse <= 0:
        raise FlussError("leer")
    hs = groesse * ABTAST
    # 1. Raender abtasten, Ecken
    raender = []
    for u in umlaeufe:
        r, dreh, stoss = _abtasten(u, hs)
        n = len(r.pts)
        r.eck_dir = {}
        for j in list(r.ecken):
            a, b, c = r.pts[j - 1], r.pts[j], r.pts[(j + 1) % n]
            r.eck_dir[j] = (_einheit((b[0] - a[0], b[1] - a[1])), _einheit((c[0] - b[0], c[1] - b[1])))
        grenzen = stoss + [n]
        for i, w in enumerate(dreh):
            L = u.laengen[i]
            if BOGEN_GRAD <= abs(w) <= BOGEN_MAX and L <= BOGEN_KURZ * groesse:
                j0, j1 = grenzen[i], grenzen[i + 1]
                if j1 - j0 < 2:
                    continue
                sm = 0.5 * (r.s[j0] + r.s[j1])
                jm = min(range(j0, j1), key=lambda j: abs(r.s[j] - sm))
                a0, a1 = r.pts[j0], r.pts[(j0 + 1) % n]
                b0, b1 = r.pts[(j1 - 1) % n], r.pts[j1 % n]
                r.ecken[jm] = w
                r.bogen_ecken.add(jm)
                r.eck_dir[jm] = (_einheit((a1[0] - a0[0], a1[1] - a0[1])),
                                 _einheit((b1[0] - b0[0], b1[1] - b0[1])))
                # Bogen wie eine scharfe Ecke: ohne Randwert (sonst muss das
                # Feld die Drehung des Bogens dicht daneben mit einem Pol
                # abbauen -- gesehen am Fenster mit R2: Pol 0,5 mm neben der
                # Ecke, seine Linie lief am ganzen Fenster entlang)
                r.frei.update(range(j0 + 1, j1))
        raender.append(r)
    # Gitter aller echten Randstrecken (fuer Rechtecke)
    gitter_r = _Gitter(4 * hs)
    for ri, r in enumerate(raender):
        n = len(r.pts)
        for j in range(n):
            gitter_r.add(r.pts[j], r.pts[(j + 1) % n], (ri, j))
    # 2. runde Loecher: Rechteck nach dem Feld ohne sie
    rund = [ri for ri in range(1, len(raender)) if _im_kasten(raender[ri])]
    eckig = [ri for ri in range(len(raender)) if ri not in rund]
    kaesten = []                                      # (ri, Ecken, Mitte, Ringbreite)
    if rund:
        dom1 = []
        for ri in eckig:
            r1, _d1, _s1 = _abtasten(umlaeufe[ri], GROB_ABTAST * groesse)
            r1.frei = set()
            dom1.append(r1)
        feld1 = _Feld(dom1, GROB_H * groesse, GROB_ABTAST * groesse)
        feld1.rechnen(_randwerte(dom1))
        loch_polys = {ri: raender[ri].pts for ri in range(1, len(raender))}
        ohne = []
        for ri in rund:
            kk = _kasten(raender[ri], feld1, gitter_r, raender[0].pts,
                         [lp for j, lp in loch_polys.items() if j != ri],
                         [e for _r, e, _c, _m in kaesten], hs)
            if kk is None:
                if not LOCH_OHNE_KASTEN or len(ohne) >= LOCH_OHNE_MAX:
                    raise FlussError("kein Platz um rundes Loch")
                # Ab 1.48.1: kein Platz fuer das Rechteck (Loch nah am Rand
                # oder am Nachbarloch) -- das Loch selbst bekommt vier
                # Ansatzpunkte, von dort laufen die Linien radial weg.
                # GEMESSEN (Lochscheibe, 11.10.2026): 8 von 22 Ebenen fielen
                # sonst ganz auf 1.48.0 h zurueck.
                if not raender[ri].ecken:
                    _vier_ecken(raender[ri], feld1)
                # Rand des Lochs ohne Randwert: das Feld folgt dem nahen
                # Aussenrand (sonst zwei Pole im schmalen Steg, GESEHEN an
                # einer Bohrung 0,8 mm vom Rand, 11.10.2026)
                raender[ri].frei = set(range(len(raender[ri].pts)))
                ohne.append(ri)
                GRUENDE["Loch ohne Rechteck"] = GRUENDE.get("Loch ohne Rechteck", 0) + 1
                continue
            kaesten.append((ri, kk[0], kk[1], kk[2]))
        if ohne:
            eckig = sorted(eckig + ohne)
    # 3. Gebiet der Linien: eckige Raender und Rechtecke
    dom = [raender[ri] for ri in eckig] + [_kasten_rand(e, hs) for _r, e, _c, _m in kaesten]
    dom_ri = list(eckig) + [None] * len(kaesten)     # echter Rand oder None
    feld = _Feld(dom, FELD_H * groesse, hs)
    feld.rechnen(_randwerte(dom))
    gitter = _Gitter(4 * hs)
    for d, r in enumerate(dom):
        n = len(r.pts)
        for j in range(n):
            gitter.add(r.pts[j], r.pts[(j + 1) % n], (d, j))
    # 4. Pole und Linien
    schritt = SCHRITT * groesse
    pole = [p for p in _pole(feld)
            if _randabstand((p[0], p[1]), gitter, POL_RAND * groesse) >= POL_RAND * groesse]
    starts = []                                       # (p, Richtung, Quelle)
    for pi, (x, y, kk) in enumerate(pole):
        dirs = None
        for rho in (3 * hs, 1.5 * hs, 6 * hs):
            dirs = _pol_richtungen(feld, (x, y), kk, rho)
            if dirs is not None:
                break
        if dirs is None:
            raise FlussError("Pol ohne Richtungen")
        for psi in dirs:
            starts.append(((x, y), (math.cos(psi), math.sin(psi)), ("pol", pi)))
    for d, r in enumerate(dom):
        for j, w in sorted(r.ecken.items()):
            d_in, d_out = r.eck_dir[j]
            alpha = 180.0 - w
            p = r.pts[j]
            a_out = math.atan2(d_out[1], d_out[0])
            bis = a_out + math.radians(alpha / 2.0)
            th = None
            for rho in (3 * hs, 1.5 * hs, 0.75 * hs):
                q = (p[0] + rho * math.cos(bis), p[1] + rho * math.sin(bis))
                t = feld.finde(q)
                if t is not None:
                    th = feld.winkel(t, q)[0]
                    break
            if th is None:
                continue
            for jj in range(4):
                psi = th + jj * math.pi / 2.0
                beta = math.degrees((psi - a_out) % (2 * math.pi))
                if ECK_RAND < beta < alpha - ECK_RAND:
                    starts.append((p, (math.cos(psi), math.sin(psi)), ("ecke", d, j)))
    if len(starts) > MAX_LINIEN:
        raise FlussError("zu viele Linien")
    umfang = sum(r.umfang for r in dom)
    quellen: Dict[tuple, tuple] = {}
    for p, dr, quelle in starts:
        quellen.setdefault(quelle, (p, []))[1].append(dr)
    fang = max(POL_FANG * schritt, ZUSAMMEN * groesse)
    spuren = []
    for p, dr, quelle in starts:
        pts, ende = _spur(feld, p, dr, schritt, gitter, quellen, quelle, 3.0 * umfang, fang)
        if ende[0] == "offen":
            # am Rand ausgelaufen: auf die naechste Randstrecke legen
            q = pts[-1]
            best = None
            for a, b, info in gitter.kandidaten((q[0] - 3 * schritt, q[1] - 3 * schritt),
                                                (q[0] + 3 * schritt, q[1] + 3 * schritt)):
                dx, dy = b[0] - a[0], b[1] - a[1]
                L2 = dx * dx + dy * dy
                f = 0.0 if L2 <= 0 else max(0.0, min(1.0, ((q[0] - a[0]) * dx + (q[1] - a[1]) * dy) / L2))
                dd = math.hypot(q[0] - a[0] - f * dx, q[1] - a[1] - f * dy)
                if best is None or dd < best[0]:
                    best = (dd, info, f, (a[0] + f * dx, a[1] + f * dy))
            if best is None or best[0] > 3 * schritt:
                raise FlussError("Linie endet offen")
            pts.append(best[3])
            ende = ("rand", best[1][0], best[1][1], best[2])
        spuren.append({"pts": pts, "ende": ende, "quelle": quelle,
                       "laenge": _laenge(pts)})
    # Fast dieselbe Feldlinie von zwei Quellen aus (A von S1 laeuft an S2
    # vorbei, B von S2 an S1, gegenlaeufig): eine Linie S1 -> S2 statt zweier
    # dicht nebeneinander (sonst ein schmales linsenfoermiges Feld)
    _paare_verbinden(spuren, quellen, fang, groesse)
    # Linien zwischen zwei Quellen (Pol/Ecke) gibt es von beiden Seiten:
    # nur eine behalten
    weg = set()
    for a_, sa in enumerate(spuren):
        if a_ in weg or sa["ende"][0] != "quelle":
            continue
        ziel = sa["ende"][1]
        # Ankunftsrichtung ueber ein laengeres Stueck (das Ende ist zur
        # Quelle hin verbogen)
        q1 = sa["pts"][-1]
        rueck = _bis(list(reversed(sa["pts"])), min(4.0 * fang, 0.5 * sa["laenge"]))
        q0 = rueck[-1]
        ank = math.atan2(q0[1] - q1[1], q0[0] - q1[0])       # von der Quelle zurueck
        best = None
        for b_, sb in enumerate(spuren):
            if b_ == a_ or b_ in weg or sb["quelle"] != ziel:
                continue
            p0 = sb["pts"][0]
            p1 = _bis(sb["pts"], min(4.0 * fang, 0.5 * sb["laenge"]))[-1]
            ab = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
            dw = abs(_wrap(ab - ank))
            if dw < math.radians(40) and (best is None or dw < best[0]):
                best = (dw, b_)
        if best is not None:
            weg.add(best[1])
    spuren = [s_ for i, s_ in enumerate(spuren) if i not in weg]
    return {"umlaeufe": umlaeufe, "raender": raender, "dom": dom, "dom_ri": dom_ri,
            "kaesten": kaesten, "spuren": spuren, "pole": pole, "groesse": groesse,
            "hs": hs}


#: Felder ohne vier Ecken: bis zu so oft eine angrenzende Linie weglassen
#: und den Graph neu bauen (die beste von hoechstens AUFRAEUMEN_KAND
#: Linien je Runde)
AUFRAEUMEN = 8
AUFRAEUMEN_KAND = 5


def _kosten(lay):
    if lay is None:
        return (10 ** 9, 0.0)
    return (len(lay["schlecht"]), sum(a for a, _n, _l in lay["schlecht"]))


def _aufraeumen(k, umlaeufe, raender, dom, dom_ri, kaesten, spuren, pole, groesse, hs):
    """Graph bauen; gibt es Felder ohne vier Ecken (Linsen zwischen zwei
    fast gleichen Linien, Splitter), die Linie weglassen, ohne die es am
    wenigsten solche Felder gibt."""
    def bauen(sp):
        try:
            return _graph(k, umlaeufe, raender, dom, dom_ri, kaesten, sp, pole, groesse, hs)
        except FlussError:
            return None
    lay = bauen(spuren)
    kosten = _kosten(lay)
    for _runde in range(AUFRAEUMEN):
        if lay is None or not lay["schlecht"]:
            break
        kand = []
        for _a, _n, linien in sorted(lay["schlecht"], key=lambda x: x[0]):
            for li in linien:
                if li not in kand:
                    kand.append(li)
        kand = sorted(kand, key=lambda i: spuren[i]["laenge"])[:AUFRAEUMEN_KAND]
        best = None
        for li in kand:
            sp2 = [s_ for i, s_ in enumerate(spuren) if i != li]
            lay2 = bauen(sp2)
            c2 = _kosten(lay2)
            if c2 < kosten and (best is None or c2 < best[0]):
                best = (c2, sp2, lay2)
        if best is None:
            break
        kosten, spuren, lay = best
    if lay is None:
        raise FlussError("Graph geht nicht")
    return lay


def _graph(k, umlaeufe, raender, dom, dom_ri, kaesten, spuren, pole, groesse, hs):
    """Linien bis zur ersten Kreuzung kuerzen, ebenen Graph bauen, Felder
    finden. Rueckgabe: Layout fuer step2.ebene_raster."""
    from . import ebene_raster as ER
    eps = ZUSAMMEN * groesse
    dist = lambda p, q: math.hypot(p[0] - q[0], p[1] - q[1])
    # ---------------------------------------------------------- A. Motorrad
    cum = []
    sg = _Gitter(4 * hs)
    for a_, sp in enumerate(spuren):
        pts = sp["pts"]
        c = [0.0]
        for j in range(len(pts) - 1):
            c.append(c[-1] + dist(pts[j], pts[j + 1]))
            sg.add(pts[j], pts[j + 1], (a_, j))
        cum.append(c)
        sp["S"], sp["E"] = pts[0], pts[-1]
    events = []
    for a_, sp in enumerate(spuren):
        pts = sp["pts"]
        for j in range(len(pts) - 1):
            for x, y, (b_, jb) in sg.kandidaten(pts[j], pts[j + 1]):
                if b_ <= a_:
                    continue
                st = _schnitt(pts[j], pts[j + 1], x, y)
                if st is None:
                    continue
                sA = cum[a_][j] + st[0] * (cum[a_][j + 1] - cum[a_][j])
                sB = cum[b_][jb] + st[1] * (cum[b_][jb + 1] - cum[b_][jb])
                X = (pts[j][0] + st[0] * (pts[j + 1][0] - pts[j][0]),
                     pts[j][1] + st[0] * (pts[j + 1][1] - pts[j][1]))
                sb_ = spuren[b_]
                gemeinsam = False
                for P_ in (sp["S"], sp["E"]):
                    for Q_ in (sb_["S"], sb_["E"]):
                        if dist(P_, Q_) < eps and dist(X, P_) < 2 * eps:
                            gemeinsam = True
                if gemeinsam:
                    continue
                events.append((max(sA, sB), a_, sA, b_, sB, X))
    events.sort(key=lambda e: e[0])
    stop = [sp["laenge"] for sp in spuren]
    auf = [None] * len(spuren)                        # (andere Linie, s dort, Punkt)
    for _t, a_, sA, b_, sB, X in events:
        if sA >= sB:
            sp_l, s_l, sp_e, s_e = a_, sA, b_, sB
        else:
            sp_l, s_l, sp_e, s_e = b_, sB, a_, sA
        if stop[sp_l] <= s_l + 1e-12 * groesse:
            continue
        if stop[sp_e] < s_e - 1e-12 * groesse:
            continue
        stop[sp_l] = s_l
        auf[sp_l] = (sp_e, s_e, X)
    # ---------------------------------------------------------- B. Knoten
    vpos: Dict[int, Tuple[float, float]] = {}
    vtp: Dict[int, tuple] = {}                        # Knoten -> (ri, Teilpunkt)
    nv = [0]

    def neu_knoten(p):
        v = nv[0]
        nv[0] += 1
        vpos[v] = (float(p[0]), float(p[1]))
        return v
    # Randknoten je Schleife: (s, ist_ecke, Herkunft)
    am_rand: Dict[int, list] = {d: [] for d in range(len(dom))}
    for d, r in enumerate(dom):
        for j in r.ecken:
            am_rand[d].append([r.s[j], True, ("ecke", j)])
    for a_, sp in enumerate(spuren):
        if sp["quelle"][0] == "ecke":
            d, j = sp["quelle"][1], sp["quelle"][2]
            sp["v_anfang"] = ("rand", d, ("ecke", j))
        if auf[a_] is None and sp["ende"][0] == "rand":
            _w, d, j, f = sp["ende"]
            r = dom[d]
            s = r.s[j] + f * (r.s[j + 1] - r.s[j])
            am_rand[d].append([s, False, ("linie", a_)])
    # zusammenlegen (entlang der Schleife, zyklisch)
    rand_v: Dict[Tuple[int, tuple], int] = {}         # (d, Herkunft) -> Knoten
    rand_liste: Dict[int, list] = {}                  # d -> [(s, Knoten)]
    for d, eintraege in am_rand.items():
        r = dom[d]
        if not eintraege:
            # Schleife ohne Knoten: ein Knoten am Anfang (sonst haengt sie frei)
            eintraege = [[0.0, False, ("frei",)]]
            am_rand[d] = eintraege
        eintraege.sort(key=lambda e: e[0])
        gruppen = []
        for e in eintraege:
            if gruppen and e[0] - gruppen[-1][-1][0] < eps:
                gruppen[-1].append(e)
            else:
                gruppen.append([e])
        if len(gruppen) > 1 and gruppen[0][0][0] + r.umfang - gruppen[-1][-1][0] < eps:
            gruppen[0] = gruppen.pop() + gruppen[0]
        liste = []
        for g in gruppen:
            ecken_ = [e for e in g if e[1]]
            haupt = ecken_[0] if ecken_ else g[0]
            s = haupt[0]
            p, j, f = r.punkt(s)
            ri = dom_ri[d]
            if ri is not None:
                # auf einen Teilpunkt der echten Kante legen (feste Kanten: Knoten)
                ref_a, ref_b = r.refs[j], r.refs[(j + 1) % len(r.pts)]
                u = umlaeufe[ri]
                if ref_a[0] == ref_b[0]:
                    i_, t_ = ref_a[0], ref_a[1] + f * (ref_b[1] - ref_a[1])
                else:
                    # Strecke ueber einen Stoss: Punkt liegt auf dem Ende von Teil a
                    i_ = ref_a[0]
                    t_ = ref_a[1] + f * (u.teile[i_][2] - ref_a[1])
                tp = ER._schnapp(u, i_, t_, 0.25 * eps)
                p = u.uv(tp[0], tp[1])
                # Lage auf der Schleife neu bestimmen (nahe s)
                s = _s_nahe(r, p, s)
            v = neu_knoten(p)
            if ri is not None:
                vtp[v] = (ri, tp)
            for e in g:
                rand_v[(d, e[2])] = v
            liste.append([s, v])
        # gleiche Teilpunkte (nach dem Einrasten) sind ein Knoten
        if dom_ri[d] is not None:
            ersetzt = {}
            gesehen = {}
            for e in liste:
                key = (vtp[e[1]][1][0], round(vtp[e[1]][1][1], 12))
                if key in gesehen:
                    ersetzt[e[1]] = gesehen[key]
                else:
                    gesehen[key] = e[1]
            if ersetzt:
                liste = [e for e in liste if e[1] not in ersetzt]
                for kk, v in list(rand_v.items()):
                    if v in ersetzt:
                        rand_v[kk] = ersetzt[v]
        liste.sort(key=lambda e: e[0])
        rand_liste[d] = liste
    # Drehung an den Ecken des Gebiets (fuer Felder, siehe F.): ein langer
    # Bogen dreht im Fenster um den Knoten nur zum Teil
    ecke_dreh: Dict[int, float] = {}
    for d, r in enumerate(dom):
        for j, w in r.ecken.items():
            v_ = rand_v.get((d, ("ecke", j)))
            if v_ is not None and w > 0:
                ecke_dreh[v_] = w
    pol_v = {pi: neu_knoten((x, y)) for pi, (x, y, _k) in enumerate(pole)}
    # ---------------------------------------------- C. Knoten je Linie
    an_linie: Dict[int, list] = {a_: [] for a_ in range(len(spuren))}   # (s, Knoten)
    for a_, sp in enumerate(spuren):
        q = sp["quelle"]
        if q[0] == "pol":
            v0 = pol_v[q[1]]
        else:
            v0 = rand_v[(q[1], ("ecke", q[2]))]
        an_linie[a_].append([0.0, v0])
    t_v = {}
    for a_, sp in enumerate(spuren):
        if auf[a_] is not None:
            b_, s_e, X = auf[a_]
            # nahe an einem Knoten der anderen Linie? dann dieser
            v = None
            for s2, v2 in an_linie.get(b_, ()):
                if abs(s2 - s_e) < eps:
                    v = v2
                    s_e = s2
                    break
            if v is None:
                for s2, v2 in [(0.0, None), (stop[b_], None)]:
                    pass
                v = neu_knoten(X)
                an_linie[b_].append([s_e, v])
            t_v[a_] = v
            an_linie[a_].append([stop[a_], v])
        elif sp["ende"][0] == "rand":
            an_linie[a_].append([stop[a_], rand_v[(sp["ende"][1], ("linie", a_))]])
        elif sp["ende"][0] == "quelle":
            q_ = sp["ende"][1]
            v_ = pol_v[q_[1]] if q_[0] == "pol" else rand_v[(q_[1], ("ecke", q_[2]))]
            an_linie[a_].append([stop[a_], v_])
        else:
            raise FlussError("Linie ohne Ende")
    # Linien, an deren Ende ein T-Stoss nah am Anfang oder Ende der anderen
    # Linie liegt, enden dort (kein winziges Stueck)
    for b_, lst in an_linie.items():
        lst.sort(key=lambda e: e[0])
        if not lst:
            continue
        s_end = stop[b_]
        v_anf, v_end = lst[0][1], lst[-1][1]
        for e in lst[1:-1]:
            ziel = None
            if e[0] < eps:
                ziel = v_anf
            elif s_end - e[0] < eps:
                ziel = v_end
            if ziel is not None and ziel != e[1]:
                alt = e[1]
                for lst2 in an_linie.values():
                    for e2 in lst2:
                        if e2[1] == alt:
                            e2[1] = ziel
    # ---------------------------------------------- D. Halbkanten
    sehnen: List[list] = []
    sehnen_v: List[tuple] = []
    sehnen_spur: Dict[int, int] = {}
    kanten: List[_Kante] = []

    def paar(pts, art_v, art_r, a, b, beide=True):
        h1 = _Kante(pts, art_v, a, b)
        h1.nr = len(kanten)
        kanten.append(h1)
        if beide:
            h2 = _Kante(list(reversed(pts)), art_r, b, a)
            h2.nr = len(kanten)
            kanten.append(h2)
            h1.zwilling, h2.zwilling = h2, h1
        return h1
    linie_stuecke = {}
    for a_, sp in enumerate(spuren):
        lst = sorted(an_linie[a_], key=lambda e: e[0])
        dedup = []
        for e in lst:
            if dedup and (e[1] == dedup[-1][1]):
                continue
            dedup.append(e)
        stuecke = []
        for (s0, v0), (s1, v1) in zip(dedup, dedup[1:]):
            if s1 - s0 <= 1e-9 * groesse or v0 == v1:
                continue
            pts = _stueck(sp["pts"], s0, s1)
            _angleichen(pts, vpos[v0], anfang=True)
            _angleichen(pts, vpos[v1])
            cid = len(sehnen)
            sehnen.append(pts)
            sehnen_v.append((v0, v1))
            sehnen_spur[cid] = a_
            paar(pts, ("sehne", cid, True), ("sehne", cid, False), v0, v1)
            stuecke.append(cid)
        linie_stuecke[a_] = stuecke
    rand_kanten: Dict[int, list] = {}
    for d, liste in rand_liste.items():
        r = dom[d]
        n = len(liste)
        out = []
        for m in range(n):
            s0, v0 = liste[m]
            s1, v1 = liste[(m + 1) % n]
            if n == 1:
                s1 = s0 + r.umfang
            elif s1 <= s0:
                s1 += r.umfang
            pts = [vpos[v0]]
            for jj in range(len(r.pts) * 2):
                sj = r.s[jj % len(r.pts)] + (jj // len(r.pts)) * r.umfang
                if s0 + 1e-12 < sj < s1 - 1e-12:
                    pts.append(r.pts[jj % len(r.pts)])
            pts.append(vpos[v1])
            if dom_ri[d] is not None:
                h = paar(pts, ("rand", dom_ri[d], v0, v1), None, v0, v1, beide=False)
            else:
                cid = len(sehnen)
                sehnen.append(pts)
                sehnen_v.append((v0, v1))
                # nur in Umlaufrichtung (innen liegt der Ring um das Loch,
                # er wird eigens gebaut)
                h = paar(pts, ("sehne", cid, True), None, v0, v1, beide=False)
            out.append(h)
        rand_kanten[d] = out
    # ---------------------------------------------- E. Flaechen
    d_dir = 0.75 * hs
    aus: Dict[int, list] = {}
    for h in kanten:
        aus.setdefault(h.a, []).append((_richtung_ab(h.pts, min(d_dir, 0.3 * _laenge(h.pts))), h))
    benutzt = set()
    zyklen = []
    for h0 in kanten:
        if h0.nr in benutzt:
            continue
        zyk = []
        h = h0
        for _schritt in range(len(kanten) + 2):
            if h.nr in benutzt:
                break
            benutzt.add(h.nr)
            zyk.append(h)
            rueck = _richtung_ab(list(reversed(h.pts)), min(d_dir, 0.3 * _laenge(h.pts)))
            best = None
            for w, h2 in aus.get(h.b, ()):
                if h.zwilling is not None and h2 is h.zwilling and len(aus[h.b]) > 1:
                    continue
                rot = (rueck - w) % (2 * math.pi)
                if rot < 1e-9:
                    rot = 2 * math.pi
                if best is None or rot < best[0]:
                    best = (rot, h2)
            if best is None:
                raise FlussError("Graph offen")
            h = best[1]
        if h is not h0:
            raise FlussError("Zyklus nicht geschlossen")
        zyklen.append(zyk)
    # ---------------------------------------------- F. Felder
    felder = []
    schlecht = []
    for zyk in zyklen:
        pts = [p for h in zyk for p in h.pts[:-1]]
        if _flaeche(pts) <= 0:
            raise FlussError("Loch ohne Verbindung")
        # Drehung an jedem Knoten: Richtungen in einem Fenster um den Knoten
        # (bis 45 % der Nachbarstuecke, hoechstens FENSTER x Abtastung) --
        # an einer Bogen-Ecke liegt die halbe Drehung vor dem Knoten
        dreh = []
        for m, h in enumerate(zyk):
            vor = zyk[m - 1]
            w_ = min(0.45 * _laenge(vor.pts), 0.45 * _laenge(h.pts), FENSTER * hs)
            rein = _richtung_ab(list(reversed(vor.pts)), w_) + math.pi
            raus = _richtung_ab(h.pts, w_)
            w_dreh = math.degrees(_wrap(raus - rein))
            # konvexe Ecke des Gebiets zwischen zwei Randstuecken: ihre ganze
            # Drehung (Bogen-Ecke mit grossem Radius)
            if h.a in ecke_dreh and vor.art[0] == "rand" and h.art[0] == "rand":
                w_dreh = max(w_dreh, ecke_dreh[h.a])
            dreh.append(w_dreh)
        ecken = [m for m, w in enumerate(dreh) if w > FELD_ECKE]
        elemente = [h.art for h in zyk]
        import os as _os
        if _os.environ.get("QK_FLUSS_DEBUG") and len(ecken) != 4:
            print("FREI", len(zyk), "Kanten, Drehungen", [round(w) for w in dreh],
                  "bei", [tuple(round(c, 1) for c in vpos[h.a]) for h in zyk])
        _DEBUG_POLY.append((pts, len(ecken)))
        if len(ecken) == 4:
            seiten = []
            for q in range(4):
                a0, a1 = ecken[q], ecken[(q + 1) % 4]
                idx = list(range(a0, a1)) if a1 > a0 else list(range(a0, len(zyk))) + list(range(0, a1))
                seiten.append([zyk[m].art for m in idx])
            felder.append(("quad", seiten))
        else:
            felder.append(("frei", elemente))
            linien = sorted({sehnen_spur[e[1]] for e in elemente
                             if e[0] == "sehne" and e[1] in sehnen_spur})
            schlecht.append((abs(_flaeche(pts)), len(ecken), linien))
    # ---------------------------------------------- G. Ringe um runde Loecher
    ringe = []
    for kn, (ri, ecken_k, mitte, m_) in enumerate(kaesten):
        d = len(dom) - len(kaesten) + kn
        r_box = dom[d]
        # Ecken des Rechtecks als Knoten (Uhrzeigersinn im Graph)
        eck_v = [rand_v[(d, ("ecke", j))] for j in sorted(r_box.ecken)]
        r_loch = raender[ri]
        u = umlaeufe[ri]
        loch_v = []
        for v in eck_v:
            q = vpos[v]
            j = min(range(len(r_loch.pts)), key=lambda jj: dist(r_loch.pts[jj], q))
            i_, t_ = r_loch.refs[j]
            tp = ER._schnapp(u, i_, t_, 0.25 * eps)
            p = u.uv(tp[0], tp[1])
            w = neu_knoten(p)
            vtp[w] = (ri, tp)
            loch_v.append(w)
        # Rand des Rechtecks zwischen den Ecken (Graph: Uhrzeigersinn)
        hk = rand_kanten[d]
        n4 = len(eck_v)
        if n4 != 4 or len(set(loch_v)) != 4 or len({vtp[w][1] for w in loch_v}) != 4:
            raise FlussError("Ring um Loch")
        rad = []
        for i in range(4):
            cid = len(sehnen)
            sehnen.append([vpos[eck_v[i]], vpos[loch_v[i]]])
            sehnen_v.append((eck_v[i], loch_v[i]))
            rad.append(cid)
        for i in range(4):
            a_v, b_v = eck_v[i], eck_v[(i + 1) % 4]           # im Uhrzeigersinn
            # Halbkanten des Rechtecks von a_v bis b_v
            seite = []
            start = next(m for m, h in enumerate(hk) if h.a == a_v)
            m = start
            for _x in range(len(hk)):
                seite.append(hk[m].art)
                if hk[m].b == b_v:
                    break
                m = (m + 1) % len(hk)
            # Ring-Feld gegen den Uhrzeigersinn: Rechteckseite b->a (rueckwaerts),
            # Radiale a->Loch, Loch (Umlaufrichtung des Lochs, Uhrzeigersinn)
            # von loch(a) nach loch(b), Radiale Loch(b)->b
            B = [("sehne", art[1], not art[2]) for art in reversed(seite)]
            R = [("sehne", rad[i], True)]
            T = [("rand", ri, loch_v[i], loch_v[(i + 1) % 4])]
            L = [("sehne", rad[(i + 1) % 4], False)]
            # Ecken: b, a, loch(a), loch(b) -> Seiten B (b->a), R (a->loch a),
            # T (loch a -> loch b), L (loch b -> b)
            # Ring: Uebergang vom Loch (T, fest) auf die Rechteckseite (B,
            # frei) in so vielen Reihen wie noetig (step2.ebene_raster)
            ringe.append(("loch", [B, R, T, L]))
    felder += ringe
    # Teilpunkte je echter Schleife
    teil: Dict[int, list] = {}
    for v, (ri, tp) in vtp.items():
        teil.setdefault(ri, []).append(tp)
    for ri in teil:
        u = umlaeufe[ri]
        teil[ri] = sorted(set(teil[ri]), key=lambda tp: (tp[0], tp[1] if u.teile[tp[0]][2] >= u.teile[tp[0]][1] else -tp[1]))
    return {"art": "fluss", "umlaeufe": umlaeufe, "groesse": groesse,
            "teil": teil, "vpos": vpos, "vtp": vtp, "sehnen_fl": sehnen,
            "sehnen_v": sehnen_v,
            "felder_fl": felder, "pole": len(pole), "linien": len(spuren),
            "kaesten": len(kaesten), "schlecht": schlecht}


def _s_nahe(r, p, s_alt):
    """Bogenlaenge des Punkts p auf der Schleife r (nahe s_alt)."""
    n = len(r.pts)
    best = None
    for j in range(n):
        a, b = r.pts[j], r.pts[(j + 1) % n]
        dx, dy = b[0] - a[0], b[1] - a[1]
        L2 = dx * dx + dy * dy
        f = 0.0 if L2 <= 0 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / L2))
        dd = math.hypot(p[0] - a[0] - f * dx, p[1] - a[1] - f * dy)
        s = r.s[j] + f * (r.s[j + 1] - r.s[j])
        ds = abs(_wrap((s - s_alt) / max(r.umfang, 1e-300) * 2 * math.pi))
        key = (round(dd / max(r.umfang, 1e-300), 9), ds)
        if best is None or key < best[0]:
            best = (key, s)
    return best[1]


# ----------------------------------------------------------------- Bauen
def _abtasten_polylinie(pts, m):
    """m + 1 Punkte gleichmaessig nach Bogenlaenge auf der Polylinie."""
    L = _laenge(pts)
    out = [pts[0]]
    if m <= 0 or L <= 0:
        return [pts[0], pts[-1]]
    ziele = [L * k / float(m) for k in range(1, m)]
    acc = 0.0
    zi = 0
    for a, b in zip(pts, pts[1:]):
        seg = math.hypot(b[0] - a[0], b[1] - a[1])
        while zi < len(ziele) and acc + seg >= ziele[zi]:
            f = 0.0 if seg <= 0 else (ziele[zi] - acc) / seg
            out.append((a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])))
            zi += 1
        acc += seg
    while len(out) < m:
        out.append(pts[-1])
    out.append(pts[-1])
    return out


def felder_bauen(lay, kn, kette, neuer, zahl_von):
    """Knotenlisten (B, R, T, L) bzw. ("ring", Rand) je Feld des Layouts."""
    umlaeufe, vtp, vpos = lay["umlaeufe"], lay["vtp"], lay["vpos"]
    vknoten: Dict[int, int] = {}

    def knoten(v):
        if v not in vknoten:
            if v in vtp:
                ri, tp = vtp[v]
                vknoten[v] = kn(umlaeufe[ri].teile[tp[0]][0], tp[1])
            else:
                vknoten[v] = neuer(vpos[v])
        return vknoten[v]
    sk: Dict[int, List[int]] = {}

    def sehne_kn(cid):
        if cid not in sk:
            va, vb = lay["sehnen_v"][cid]
            m = zahl_von(("fl", cid))
            pts = _abtasten_polylinie(lay["sehnen_fl"][cid], m)
            ids = [knoten(va)] + [neuer(p) for p in pts[1:-1]] + [knoten(vb)]
            sk[cid] = ids
        return sk[cid]

    def elem(e):
        if e[0] == "rand":
            _w, ri, va, vb = e
            out = kette(umlaeufe[ri], vtp[va][1], vtp[vb][1])
            if not out:
                raise FlussError("leere Randkette")
            return out
        _w, cid, vorwaerts = e
        ids = sehne_kn(cid)
        return list(ids) if vorwaerts else list(reversed(ids))

    def kette_aus(elemente):
        out = []
        for e in elemente:
            ids = elem(e)
            if out and ids[0] != out[-1]:
                raise FlussError("Kette nicht verbunden")
            out += ids if not out else ids[1:]
        return out
    felder = []
    for art, daten in lay["felder_fl"]:
        if art in ("quad", "loch"):
            S = [kette_aus(side) for side in daten]
            f4 = (S[0], S[1], list(reversed(S[2])), list(reversed(S[3])))
            felder.append(f4 if art == "quad" else ("loch",) + f4)
        else:
            rand = kette_aus(daten)
            if rand and rand[0] == rand[-1]:
                rand = rand[:-1]
            felder.append(("ring", rand))
    return felder
