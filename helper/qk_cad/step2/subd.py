"""step2.subd -- Netz fuer Unterteilungsflaechen (qk_cad 1.48).

Rueckmeldung, 11.10.2026: "Jetzt duerfte zu einem vollen subd Modus ja nicht mehr
so viel fehlen ... Du kannst auch mit Edge creases arbeiten. Ziel waere, dass
runde Teile auch rund bleiben."

Catmull-Clark zieht jede gewoelbte Flaeche nach innen: Die Grenzflaeche
liegt innerhalb des Kontrollnetzes. Ein Kontrollnetz, dessen Punkte auf der
CAD-Flaeche liegen, wird beim Unterteilen also kleiner -- ein Zylinder
duenner, eine Kugel kleiner. Hier werden die Kontrollpunkte so verschoben,
dass die GRENZPUNKTE (die Lage der Punkte nach unendlich vielen Schritten)
wieder auf den CAD-Punkten liegen:

* **Kanten:** harte Kanten der CAD-Form (Knick zwischen zwei Flaechen,
  offener Rand) sind scharfe Kanten (Crease, unendlich scharf); tangentiale
  Uebergaenge bleiben weich.
* **Grenzpunkte** (Halstead u. a. 1993, Biermann u. a. 2000): auf einem Netz
  aus Quads glatt (n^2 v + 4 Summe Kantennachbarn + Summe Diagonalen) /
  (n (n + 5)); auf einer scharfen Kurve (a + 4 v + b) / 6; an einer Ecke
  (drei und mehr scharfe Kanten) v. Fuer Dreiecke und N-Gons nach einem
  Unterteilungsschritt (dann ist alles Quad).
* **Rueckrechnung** (`anpassen`): P <- P + (Ziel - Grenze(P)), einige
  Runden; Grenze ist linear in P (eine duenne Matrix, einmal aufgebaut).
  Nur der Teil des Rests QUER zur Flaeche zaehlt (auf glatten Punkten
  entlang der Normalen, auf scharfen Kurven quer zur Kurve, Ecken bleiben):
  Ein Grenzpunkt, der in der Flaeche verrutscht, liegt trotzdem auf ihr.
  Gemessen am verrundeten Quader (grosse ebene Quads neben schmalen
  Rundungs-Streifen): der volle Rest wird nur langsam kleiner und schiebt
  die Punkte bis 15 mm weit, quer zur Flaeche bleibt es ruhig.

Reines Python mit numpy, ohne CAD-Kernel testbar.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Set, Tuple

#: Stand dieses Moduls; steht in der Kennung der Vernetzung (pipeline).
SUBD_REV = 9   # 2: Kanten auch als [Polygon, Ecke], Knickecken fest statt Ecke;
#               3: Stuetzkanten mit drei Quads statt Dreieck an Punkt-Beruehrungen
#               4 (1.48.0 h): Kreise nach der Grenzkurve (grid.subd_segments),
#                 Loecher ohne Halteschleife (ebene_raster.SUBD_EINFACH)
#               5 (1.48.1): Teilkreise nach der Grenzflaeche (grid.SUBD_TEIL),
#                 Stuetzpunkte an Geraden neben Boegen (grid.STUETZ_TANGENTE)
#               6 (1.48.2): Stuetzkanten -- Ecken nur an CAD-Knicken, ein
#                 Stuetzpunkt je Seite (STUETZ_SEKTOR), grobe Kreise auch
#                 mit Stuetzkanten (GROB_STUETZ)
#               7 (1.64): Stuetzreihen neben kleinen Rundungen (RUND_STUETZ)
#               8 (1.65.1): Stuetzreihen an harten Kanten von Kegel-/
#                 Zylinderstreifen (HART_STUETZ), Stuetzpunkte fest (STUETZ_FEST)
#               (1.53: Paaren mit Stuetzkanten eigene Kennung "subd_paaren",
#                 step2.paaren.PAAREN_REV -- das Netz mit Kantengewicht bleibt;
#                 ab 1.55 auch mit Kantengewicht, KANTEN_PAAREN, gleiche
#                 Kennung)
#               9 (1.66.3): Punkte der Stuetzreihen auf der CAD-Flaeche
#                 (obj.STUETZ_AUF_FLAECHE)

#: Kantengewicht fuer scharfe Kanten (100 % = ganz scharf).
GEWICHT = 1.0

#: Knickecken (zwei harte Kanten mit Knick) als Ecke unterteilen? Nicht
#: jedes Programm kennt Eckpunkt-Schaerfe; der
#: Knick bleibt also eine scharfe Kurve; hier deshalb ebenso, nur wird der Punkt
#: nicht verschoben (sonst zog die Rueckrechnung die Spitze eines Langlochs
#: von Lochscheibe 4,4 mm heraus).
KNICK_ALS_ECKE = False

#: Harte Kanten im SubD-Modus: "crease" (unendlich scharf, Kantengewicht
#: 100 %) oder "stuetz" (Stuetzkanten: neben jeder harten Kante ein
#: Edge Loop im Abstand STUETZ_MM; ergibt eine kleine Rundung fester Breite,
#: reine Geometrie, uebersteht jeden Export).
KANTEN = "crease"
#: Das Kontrollnetz wird um diesen Faktor groeber vernetzt als die Toleranz
#: (Sehne und Winkel). GEMESSEN (11.10.2026, lod0 0,05 mm, Abstand der
#: Grenzflaeche weit weg von Kanten, max): Faktor 1 / 2 / 4 -- as1-oc-214
#: 15 552 / 7 480 / 3 573 Polygone, 0,001 / 0,003 / 0,008 mm;
#: Testmodell G 2 005 / 1 283 / 923, 0,003 / 0,013 / 0,040 mm;
#: Testmodell C 15 061 / 6 334 / 3 525, 0,038 / 0,061 / 0,105 mm. Mit 2 liegt
#: die Flaeche etwa so genau wie die Toleranz, mit halb so vielen Polygonen.
NETZ_FAKTOR = 2.0
STUETZ_MM = 0.2
#: Grobe Kreise und Boegen (step2.grid.SUBD_DEFL) auch mit Stuetzkanten
#: (ab 1.48.2; vorher nur mit scharfen Kanten, siehe step2.obj).
GROB_STUETZ = True
#: Hoechstens dieser Anteil einer Kante fuer den Abstand (zwei Stuetzpunkte
#: auf derselben Kante bleiben getrennt).
STUETZ_ANTEIL = 0.45
#: Zwei harte Kanten an einem Punkt mit mehr als diesem Knick (Grad) bilden
#: eine Ecke, an der die Stuetzkanten ueber die Kante weiterlaufen.
STUETZ_KNICK = 25.0
#: Ein Quad, das eine harte Kante nur in einem Punkt beruehrt, wird in drei
#: Quads geteilt statt in Dreieck + Fuenfeck (ab 1.48.0 d).
ECKQUADS = True
#: Ab 1.53: Hat ein Polygon an einer Ecke (drei harte Kanten oder Knick)
#: nur EINE harte Kante, wird diese Kante dort trotzdem geteilt (die
#: Stuetzkante der Nachbarflaeche kreuzt sie). Statt eines eigenen
#: Innenpunkts unter dem Teilpunkt -- der den Rest des Polygons zum
#: Fuenfeck machte -- liegt an der Ecke ein kleines Dreieck im Streifen.
#: GEMESSEN (Kasten mit Tasche, 12.10.2026): 8 Fuenfecke (14 x 5 mm) ->
#: 8 Dreiecke von 0,2 x 0,2 mm im Streifen.
STUETZ_ECKDREIECK = True

#: Runden der Rueckrechnung (`anpassen`) und Abbruch, wenn sich der groesste
#: Rest um weniger als diesen Anteil der Netzgroesse aendert.
RUNDEN = 30
RUHE = 1e-7


def _kante(a, b):
    return (a, b) if a < b else (b, a)


def _topologie(polys):
    """Kante -> Polygone, Punkt -> Polygone, Punkt -> Nachbarpunkte."""
    kante: Dict[Tuple[int, int], list] = {}
    an: Dict[int, list] = {}
    nb: Dict[int, set] = {}
    for f, l in enumerate(polys):
        n = len(l)
        for i in range(n):
            a, b = l[i], l[(i + 1) % n]
            kante.setdefault(_kante(a, b), []).append(f)
            nb.setdefault(a, set()).add(b)
            nb.setdefault(b, set()).add(a)
            an.setdefault(a, []).append(f)
    return kante, an, nb


#: Randecken: ein Randpunkt, der nur in EINEM Polygon liegt (Ecke eines
#: offenen Flaechenstuecks), bleibt fest -- wie OpenSubdiv "edge and corner".
#: Sonst zieht die Rueckrechnung die Kurve um die Ecke herum: am Spline-
#: Kaefig (4 Flaechen, Streifen eine Quad breit) bis 1,96 mm weit.
RAND_ECKEN = True


def _ist_ecke(v, s_, an, ecken=()) -> bool:
    """Ecke: drei und mehr scharfe Kanten, eine Randecke oder ein Knick
    zweier harter CAD-Kanten (`ecken`, aus step2.weld)."""
    return (len(s_) >= 3 or (RAND_ECKEN and len(s_) == 2 and len(an[v]) == 1)
            or (len(s_) == 2 and v in ecken))


def scharf_an(kante, scharf) -> Dict[int, list]:
    """Punkt -> andere Enden seiner scharfen Kanten (offene Raender zaehlen
    als scharf)."""
    out: Dict[int, list] = {}
    for e, fs in kante.items():
        if e in scharf or len(fs) != 2:
            a, b = e
            out.setdefault(a, []).append(b)
            out.setdefault(b, []).append(a)
    return out


# ------------------------------------------------- lineare Stencils (duenn)
class _Lin:
    """Linearkombination von Punkten: {Punkt: Gewicht}."""
    __slots__ = ("w",)

    def __init__(self, w=None):
        self.w = w or {}

    @staticmethod
    def punkt(i):
        return _Lin({i: 1.0})

    def __add__(self, o):
        w = dict(self.w)
        for k, v in o.w.items():
            w[k] = w.get(k, 0.0) + v
        return _Lin(w)

    def mal(self, s):
        return _Lin({k: v * s for k, v in self.w.items()})


def _schritt_stencils(n_punkte, polys, scharf, ecken=()):
    """Ein Schritt Catmull-Clark als Stencils ueber die alten Punkte.
    Rueckgabe: (Stencil je Eckpunkt, je Kante, je Flaeche, neue Polygone als
    Schluessel, neue scharfe Kanten als Schluessel). Schluessel: ("v", i),
    ("e", (a, b)), ("f", k)."""
    kante, an, nb = _topologie(polys)
    sch = scharf_an(kante, scharf)
    P = _Lin.punkt
    fp = {}
    for k, l in enumerate(polys):
        s = _Lin()
        for i in l:
            s = s + P(i)
        fp[k] = s.mal(1.0 / len(l))
    ep = {}
    for e, fs in kante.items():
        a, b = e
        if e in scharf or len(fs) != 2:
            ep[e] = (P(a) + P(b)).mal(0.5)
        else:
            ep[e] = (P(a) + P(b) + fp[fs[0]] + fp[fs[1]]).mal(0.25)
    vp = {}
    for v in an:
        s_ = sch.get(v, [])
        if _ist_ecke(v, s_, an, ecken):
            vp[v] = P(v)
        elif len(s_) == 2:
            vp[v] = (P(s_[0]) + P(v).mal(6.0) + P(s_[1])).mal(1.0 / 8.0)
        else:
            n = len(nb[v])
            F = _Lin()
            for f in an[v]:
                F = F + fp[f]
            F = F.mal(1.0 / len(an[v]))
            R = _Lin()
            for w in nb[v]:
                R = R + (P(v) + P(w)).mal(0.5)
            R = R.mal(1.0 / n)
            vp[v] = (F + R.mal(2.0) + P(v).mal(n - 3.0)).mal(1.0 / n)
    neu = []
    for k, l in enumerate(polys):
        n = len(l)
        for i in range(n):
            neu.append([("v", l[i]), ("e", _kante(l[i], l[(i + 1) % n])),
                        ("f", k), ("e", _kante(l[i - 1], l[i]))])
    scharf_neu = set()
    for e in kante:
        if e in scharf:
            a, b = e
            scharf_neu.add((("v", a), ("e", e)))
            scharf_neu.add((("v", b), ("e", e)))
    return vp, ep, fp, neu, scharf_neu


def unterteile(punkte, polys, scharf, stufen=1, ecken=()):
    """Catmull-Clark mit scharfen Kanten (numpy). `punkte` (n, 3), `polys`
    Listen von Punktnummern, `scharf` Menge sortierter Paare. Rueckgabe
    (Punkte, Quads, scharfe Kanten) nach `stufen` Schritten. Sind alle
    Punkte benutzt, behalten sie ihre Nummer (die neuen kommen dahinter)."""
    import numpy as np
    P = np.asarray(punkte, float)
    for _s in range(stufen):
        vp, ep, fp, neu, sch_neu = _schritt_stencils(len(P), polys, scharf,
                                                     ecken)
        schluessel = {}
        zeilen = []
        for art, d in (("v", vp), ("e", ep), ("f", fp)):
            for k in (sorted(d) if art == "v" else d):
                schluessel[(art, k)] = len(zeilen)
                zeilen.append(d[k])
        Q = np.zeros((len(zeilen), 3))
        for r, lin in enumerate(zeilen):
            idx = np.fromiter(lin.w.keys(), int)
            w = np.fromiter(lin.w.values(), float)
            Q[r] = (P[idx] * w[:, None]).sum(axis=0)
        polys = [[schluessel[x] for x in l] for l in neu]
        scharf = {_kante(schluessel[a], schluessel[b]) for a, b in sch_neu}
        ecken = {schluessel[("v", v)] for v in ecken if ("v", v) in schluessel}
        P = Q
    return P, polys, scharf


def grenz_stencils(n_punkte, polys, scharf, ecken=()) -> Dict[int, _Lin]:
    """Grenzpunkt jedes Punkts als Linearkombination der Punkte (ueber einen
    Unterteilungsschritt, danach Formeln fuer Quads)."""
    vp, ep, fp, neu, sch_neu = _schritt_stencils(n_punkte, polys, scharf,
                                                 ecken)
    ecken1 = {("v", v) for v in ecken}
    lin = {}
    for art, d in (("v", vp), ("e", ep), ("f", fp)):
        for k, l in d.items():
            lin[(art, k)] = l
    kante, an, nb = _topologie(neu)
    sch = scharf_an(kante, {_kante(a, b) for a, b in sch_neu})
    # Diagonalen je neuem Punkt: in jedem Quad der gegenueberliegende Punkt
    diag: Dict[object, list] = {}
    for l in neu:
        for i in range(4):
            diag.setdefault(l[i], []).append(l[(i + 2) % 4])
    out = {}
    for v in vp:
        key = ("v", v)
        s_ = sch.get(key, [])
        if _ist_ecke(key, s_, an, ecken1):
            out[v] = lin[key]
        elif len(s_) == 2:
            out[v] = (lin[s_[0]] + lin[key].mal(4.0) + lin[s_[1]]).mal(1.0 / 6.0)
        elif len(s_) == 1:
            # Spitze (eine scharfe Kante endet hier): die Formel fuer glatte
            # Punkte gilt nicht, weil der Kantenpunkt der scharfen Kante die
            # Mitte ist. Gemessen: 0,007 daneben an einem Einheitswuerfel.
            out[v] = _spitze(key, neu, sch, nb, diag, lin)
        else:
            n = len(nb[key])
            s = lin[key].mal(float(n * n))
            for w in nb[key]:
                s = s + lin[w].mal(4.0)
            for w in diag[key]:
                s = s + lin[w]
            out[v] = s.mal(1.0 / (n * (n + 5)))
    return out


def _spitze(c, quads, sch, nb, diag, lin):
    """Grenzpunkt einer Spitze, exakt: Eigenvektor zum Eigenwert 1 der
    lokalen Unterteilungsmatrix auf dem Ring (Mitte, Kantennachbarn,
    Diagonalen) -- nach dem ersten Schritt ist alles Quad, der Ring hat
    in jedem Schritt dieselbe Gestalt."""
    import numpy as np
    um = [l for l in quads if c in l]
    ring = [c] + sorted(nb[c], key=repr) + sorted(set(diag[c]), key=repr)
    nr = {k: i for i, k in enumerate(ring)}
    lok = [[nr[k] for k in l] for l in um]
    sch_lok = set()
    for w in sch.get(c, []):
        sch_lok.add(_kante(0, nr[w]))
    vp, ep, fp, _neu, _s = _schritt_stencils(len(ring), lok, sch_lok)
    # neuer Ring: Mitte <- vp[0], Kantennachbar w <- Kantenpunkt (0, w),
    # Diagonale d <- Flaechenpunkt des Quads, in dem d gegenueber liegt
    S = np.zeros((len(ring), len(ring)))
    zeilen = {0: vp[0]}
    for w in nb[c]:
        zeilen[nr[w]] = ep[_kante(0, nr[w])]
    for k, l in enumerate(lok):
        i = l.index(0)
        zeilen[l[(i + 2) % 4]] = fp[k]
    for i, z in zeilen.items():
        for j, g in z.w.items():
            S[i, j] = g
    werte, vek = np.linalg.eig(S.T)
    k = int(np.argmin(np.abs(werte - 1.0)))
    l = np.real(vek[:, k])
    l = l / l.sum()
    out = _Lin()
    for i, key in enumerate(ring):
        if abs(l[i]) > 1e-15:
            out = out + lin[key].mal(float(l[i]))
    return out


def _matrix(stencils, n):
    """Duenne Matrix als (Zeilen, Spalten, Gewichte) fuer np.bincount."""
    import numpy as np
    z, s, w = [], [], []
    for r in range(n):
        lin = stencils.get(r)
        if lin is None:
            z.append(r)
            s.append(r)
            w.append(1.0)
            continue
        for k, v in lin.w.items():
            z.append(r)
            s.append(k)
            w.append(v)
    return np.array(z), np.array(s), np.array(w, float)


class _Netz:
    """Das Netz als flache numpy-Felder (Ecken, Kanten, Klassen der Punkte)
    -- fuer grosse Teile (Lochscheibe: 50 000 Polygone) statt Woerterbuechern
    je Punkt: 26 s -> unter 1 s."""

    def __init__(self, n, polys, scharf, ecken=()):
        import numpy as np
        self.n = n
        fs = np.fromiter((len(l) for l in polys), int, len(polys))
        cv = np.fromiter((v for l in polys for v in l), int, int(fs.sum()))
        start = np.concatenate(([0], np.cumsum(fs)[:-1])).astype(int)
        fid = np.repeat(np.arange(len(polys)), fs)
        pos = np.arange(len(cv)) - start[fid]
        cn = cv[start[fid] + (pos + 1) % fs[fid]]
        lo, hi = np.minimum(cv, cn), np.maximum(cv, cn)
        schl, ce = np.unique(lo * n + hi, return_inverse=True)
        ce = ce.ravel()
        ea, eb = schl // n, schl % n
        E = len(schl)
        ezahl = np.bincount(ce, minlength=E)
        sch = np.zeros(E, bool)
        if scharf:
            sk = np.array([min(a, b) * n + max(a, b) for a, b in scharf], int)
            sch = np.isin(schl, sk)
        sch |= ezahl != 2
        self.fs, self.cv, self.start, self.fid, self.ce = fs, cv, start, fid, ce
        self.ea, self.eb, self.ezahl, self.sch, self.E = ea, eb, ezahl, sch, E
        self.val = np.bincount(np.concatenate((ea, eb)), minlength=n)
        self.fzahl = np.bincount(cv, minlength=n)
        self.szahl = np.bincount(np.concatenate((ea[sch], eb[sch])), minlength=n)
        ecke = self.szahl >= 3
        if RAND_ECKEN:
            ecke |= (self.szahl == 2) & (self.fzahl == 1)
        if len(ecken):
            knick = np.zeros(n, bool)
            knick[np.fromiter(ecken, int)] = True
            ecke |= knick & (self.szahl == 2)
        self.ecke = ecke
        self.kurve = (self.szahl == 2) & ~ecke
        self.spitze = self.szahl == 1


def _csr(z, s, w, nz):
    import numpy as np
    o = np.argsort(z, kind="stable")
    z, s, w = z[o], s[o], w[o]
    ptr = np.zeros(nz + 1, int)
    np.cumsum(np.bincount(z, minlength=nz), out=ptr[1:])
    return ptr, s, w


def _mal(az, ak, aw, ptr, bs, bw):
    """(A @ B) als COO, A als (Zeile, Spalte, Gewicht), B als CSR."""
    import numpy as np
    zahl = ptr[ak + 1] - ptr[ak]
    z = np.repeat(az, zahl)
    g = np.repeat(aw, zahl)
    erste = np.repeat(ptr[ak], zahl)
    lauf = np.arange(len(z)) - np.repeat(np.cumsum(zahl) - zahl, zahl)
    j = erste + lauf
    return z, bs[j], g * bw[j]


def _zusammen(z, s, w, nspalten):
    import numpy as np
    k, inv = np.unique(z * nspalten + s, return_inverse=True)
    return k // nspalten, k % nspalten, np.bincount(inv.ravel(), weights=w)


def grenz_matrix(n_punkte, polys, scharf, ecken=()):
    """Wie `grenz_stencils`, aber als duenne Matrix (Zeilen, Spalten,
    Gewichte) und mit numpy gerechnet. Spitzen ueber `grenz_stencils` auf
    ihrem Ring von Polygonen (der Grenzpunkt haengt nur davon ab)."""
    import numpy as np
    N = _Netz(n_punkte, polys, scharf, ecken)
    n, E = N.n, N.E
    fs, cv, fid, ce = N.fs, N.cv, N.fid, N.ce
    # ---- ein Schritt Catmull-Clark: Zeilen 0..n-1 Eckpunkte, n.. Kanten-,
    # n+E.. Flaechenpunkte
    Z, S, W = [], [], []
    # Flaechenpunkte
    Z.append(n + E + fid); S.append(cv); W.append(1.0 / fs[fid])
    # Kantenpunkte: scharf Mitte, sonst (a + b + F1 + F2) / 4
    e = np.arange(E)
    g = np.where(N.sch, 0.5, 0.25)
    Z += [n + e, n + e]; S += [N.ea, N.eb]; W += [g, g]
    weich = ~N.sch[ce]                     # Ecken an weichen Kanten
    c = np.nonzero(weich)[0]
    f = fid[c]
    zahl = fs[f]
    z = np.repeat(n + ce[c], zahl)
    ff = np.repeat(f, zahl)
    lauf = np.arange(len(z)) - np.repeat(np.cumsum(zahl) - zahl, zahl)
    Z.append(z); S.append(cv[N.start[ff] + lauf]); W.append(0.25 / fs[ff])
    # Eckpunkte
    v = np.arange(n)
    Z.append(v[N.ecke]); S.append(v[N.ecke]); W.append(np.ones(N.ecke.sum()))
    k = N.kurve
    Z.append(v[k]); S.append(v[k]); W.append(np.full(k.sum(), 0.75))
    for a, b in ((N.ea, N.eb), (N.eb, N.ea)):
        m = N.sch & k[a]
        Z.append(a[m]); S.append(b[m]); W.append(np.full(m.sum(), 0.125))
    gl = ~(N.ecke | N.kurve)
    val = np.maximum(N.val, 1).astype(float)
    Z.append(v[gl]); S.append(v[gl]); W.append((val[gl] - 2.0) / val[gl])
    for a, b in ((N.ea, N.eb), (N.eb, N.ea)):
        m = gl[a]
        Z.append(a[m]); S.append(b[m]); W.append(1.0 / val[a[m]] ** 2)
    c = np.nonzero(gl[cv])[0]               # Flaechen um glatte Punkte
    f = fid[c]
    zahl = fs[f]
    z = np.repeat(cv[c], zahl)
    ff = np.repeat(f, zahl)
    lauf = np.arange(len(z)) - np.repeat(np.cumsum(zahl) - zahl, zahl)
    vz = val[z]
    Z.append(z); S.append(cv[N.start[ff] + lauf])
    W.append(1.0 / (vz * N.fzahl[z] * fs[ff]))
    n1 = n + E + len(fs)
    ptr, bs, bw = _csr(np.concatenate(Z), np.concatenate(S),
                       np.concatenate(W), n1)
    # ---- Grenzpunkte der alten Punkte auf Stufe 1 (alles Quads)
    Z, K, G = [], [], []
    Z.append(v[N.ecke]); K.append(v[N.ecke]); G.append(np.ones(N.ecke.sum()))
    Z.append(v[k]); K.append(v[k]); G.append(np.full(k.sum(), 4.0 / 6.0))
    for a in (N.ea, N.eb):
        m = N.sch & k[a]
        Z.append(a[m]); K.append(n + e[m]); G.append(np.full(m.sum(), 1.0 / 6.0))
    gl2 = gl & ~N.spitze
    nn = val * (val + 5.0)
    Z.append(v[gl2]); K.append(v[gl2]); G.append(val[gl2] ** 2 / nn[gl2])
    for a in (N.ea, N.eb):
        m = gl2[a]
        Z.append(a[m]); K.append(n + e[m]); G.append(4.0 / nn[a[m]])
    c = np.nonzero(gl2[cv])[0]
    Z.append(cv[c]); K.append(n + E + fid[c]); G.append(1.0 / nn[cv[c]])
    z, s_, w = _mal(np.concatenate(Z), np.concatenate(K), np.concatenate(G),
                    ptr, bs, bw)
    # ---- Spitzen: lokal ueber die Woerterbuch-Fassung
    sp = np.nonzero(N.spitze)[0]
    if len(sp):
        um: Dict[int, list] = {}
        for c in np.nonzero(N.spitze[cv])[0]:
            um.setdefault(int(cv[c]), []).append(int(fid[c]))
        scharf_k = {(int(a), int(b)) for a, b in zip(N.ea[N.sch], N.eb[N.sch])}
        zz, ss, ww = [z], [s_], [w]
        for p in sp:
            lok = [list(polys[f]) for f in um.get(int(p), [])]
            punkte = sorted({q for l in lok for q in l})
            nr = {q: i for i, q in enumerate(punkte)}
            lok = [[nr[q] for q in l] for l in lok]
            sk = {_kante(nr[a], nr[b]) for a, b in scharf_k
                  if a in nr and b in nr}
            # nur die scharfen Kanten AM Punkt zaehlen; aeussere Raender des
            # Ausschnitts sind ohnehin Rand
            lin = grenz_stencils(len(punkte), lok, sk,
                                 {nr[q] for q in ecken if q in nr})[nr[int(p)]]
            for q, g_ in lin.w.items():
                zz.append(np.array([p])); ss.append(np.array([punkte[q]]))
                ww.append(np.array([g_]))
        z, s_, w = np.concatenate(zz), np.concatenate(ss), np.concatenate(ww)
    # unbenutzte Punkte bleiben, wie sie sind
    frei = np.nonzero(N.fzahl == 0)[0]
    z = np.concatenate((z, frei)); s_ = np.concatenate((s_, frei))
    w = np.concatenate((w, np.ones(len(frei))))
    return _zusammen(z, s_, w, n)


def _quer(P, polys, scharf, netz=None, ecken=()):
    """Je Punkt (Art, Richtung): Art 0 = bleibt (Ecke), 1 = nur entlang der
    Richtung (Normale, glatte Punkte und Spitzen), 2 = nur quer zur Richtung
    (Tangente einer scharfen Kurve)."""
    import numpy as np
    N = netz or _Netz(len(P), polys, scharf, ecken)
    n = len(P)
    q = P[N.cv]
    nach = N.start[N.fid] + (np.arange(len(N.cv)) - N.start[N.fid] + 1) % N.fs[N.fid]
    kreuz = np.cross(q, P[N.cv[nach]])
    fn = np.zeros((len(N.fs), 3))
    np.add.at(fn, N.fid, kreuz)
    R = np.zeros((n, 3))
    np.add.at(R, N.cv, fn[N.fid])
    R = R / np.maximum(np.linalg.norm(R, axis=1), 1e-30)[:, None]
    art = np.ones(n, int)
    art[N.ecke] = 0
    art[N.fzahl == 0] = 0
    k = np.nonzero(N.kurve)[0]
    if len(k):
        # Tangente als Mittel der beiden Einheitsrichtungen: bei sehr
        # ungleichen Kanten (0,3 und 8,8 mm) zeigt die Sehne b - a schief,
        # und der Rest liefe zum Teil entlang der Kurve.
        va, vd = [], []
        for a, b in ((N.ea, N.eb), (N.eb, N.ea)):
            m = N.sch & N.kurve[a]
            d = P[b[m]] - P[a[m]]
            va.append(a[m])
            vd.append(d / np.maximum(np.linalg.norm(d, axis=1), 1e-30)[:, None])
        va, vd = np.concatenate(va), np.concatenate(vd)
        o = np.argsort(va, kind="stable")
        va, vd = va[o], vd[o]                 # je Kurvenpunkt genau zwei
        t = vd[1::2] - vd[0::2]
        T = np.zeros((n, 3))
        T[va[0::2]] = t / np.maximum(np.linalg.norm(t, axis=1), 1e-30)[:, None]
        R[k] = T[k]
        art[k] = 2
    return art, R


def anpassen(punkte, polys, scharf, runden=RUNDEN, ziel=None, quer=True,
             ecken=(), fest=()):
    """Kontrollpunkte so verschieben, dass die Grenzpunkte auf `ziel` (sonst
    den Punkten selbst) liegen; mit `quer` nur quer zur Flaeche. `ecken`:
    Punkte mit Eckregel; `fest`: Punkte, die nicht verschoben werden (ihre
    Regel bleibt). Rueckgabe: (neue Punkte, groesster Rest je Runde)."""
    import numpy as np
    P = np.array(punkte, float)
    T = np.array(ziel if ziel is not None else punkte, float)
    n = len(P)
    z, s, w = grenz_matrix(n, polys, scharf, ecken)
    if quer:
        art, D = _quer(T, polys, scharf, ecken=ecken)
        if len(fest):
            art = art.copy()
            art[np.fromiter(fest, int)] = 0

    def nur_quer(R):
        if not quer:
            return R
        d = (R * D).sum(axis=1)[:, None]
        out = np.where((art == 1)[:, None], d * D, R - d * D)
        out[art == 0] = 0.0
        return out

    def grenze(X):
        out = np.zeros_like(X)
        for k in range(3):
            out[:, k] = np.bincount(z, weights=w * X[s, k], minlength=n)
        return out
    groesse = float(np.ptp(T, axis=0).max()) or 1.0
    reste = []
    for _r in range(runden):
        R = nur_quer(T - grenze(P))
        r = float(np.sqrt((R * R).sum(axis=1)).max())
        reste.append(r)
        if len(reste) > 1 and abs(reste[-2] - r) < RUHE * groesse:
            break
        P = P + R
    return P, reste


# ------------------------------------------------ Stuetzreihen an Rundungen
#: Ab 1.64 (nur mit Kantengewicht): neben kleinen Rundungen (Zylinder,
#: Torus, Kugel mit Radius hoechstens RUND_STUETZ_R mm) eine Stuetzreihe im
#: Abstand RUND_STUETZ_MM in den Nachbarflaechen (Wand, Boden), die Rundung
#: selbst bleibt. Recherche 2026-10 (claude/qk_cad_subd_recherche_2026-10.md,
#: 1.4): Catmull-Clark ist ein uniformer B-Spline, sehr ungleiche Kanten
#: nebeneinander (Reihen der Rundung 0,8 mm, Quads der Wand 5-10 mm) geben
#: Wellen und Knicke in der Reflexion; Profis setzen dort eine Stuetzschleife.
#: GEMESSEN (Kundenmodell, Kaefig 4x, Normalenfehler > 3 Grad auf der
#: Grenzflaeche, 23.10.2026): 3 196 -> 1 510 mm2 bei 8 894 -> 10 766
#: Polygonen; Proto 10 5 -> 0 mm2; Proto 8 und 13 gleich (641/669, 79/76).
#: Verworfen (gemessen): Stuetzreihe auf beiden Seiten (auch in der Rundung)
#: 2 592 mm2 -- die Rundung bekommt dann ungleiche Reihen; Rundungen mit nur
#: einer Reihe je Viertel 8 790 mm2.
RUND_STUETZ = True
RUND_STUETZ_R = 2.05
RUND_STUETZ_MM = 0.5


def _falten(Pa, Fn, el, P0, F, poly_face, grenze=60.0):
    """Ab 1.65.1: Eltern-Polygone, deren neue Teile gegeneinander falten
    (Nachbarn mit Knick ueber `grenze` Grad, wo die Eltern hoechstens halb so
    stark knicken). GEMESSEN (Kundenmodell, Stoss Kegel/Torus/Ebene):
    ein Punkt der Stuetzreihe neben der Rundung lag hinter der Reihe an der
    harten Kante, Knick 94 Grad, Normalenfehler bis 89 Grad."""
    import numpy as np

    def n_(Pp, f):
        q = Pp[f]
        c = q.mean(axis=0)
        v = np.cross(q - c, np.roll(q, -1, axis=0) - c).sum(axis=0)
        l = float(np.linalg.norm(v))
        return v / l if l > 1e-30 else None
    kn: Dict[Tuple[int, int], list] = {}
    for i, f in enumerate(Fn):
        for j in range(len(f)):
            kn.setdefault(_kante(f[j], f[(j + 1) % len(f)]), []).append(i)
    cg = math.cos(math.radians(grenze))
    ce = math.cos(math.radians(0.5 * grenze))
    schlecht = set()
    nn: Dict[int, object] = {}
    for e, ks in kn.items():
        if len(ks) != 2:
            continue
        a, b = ks
        pa, pb = el[a], el[b]
        if poly_face[pa] != poly_face[pb]:
            continue
        for i in (a, b):
            if i not in nn:
                nn[i] = n_(Pa, Fn[i])
        na, nb = nn[a], nn[b]
        if na is None or nb is None or float(na @ nb) >= cg:
            continue
        if pa == pb:
            schlecht.add(pa)
            continue
        ea, eb = n_(P0, F[pa]), n_(P0, F[pb])
        if ea is None or eb is None or float(ea @ eb) >= ce:
            schlecht.add(pa)
            schlecht.add(pb)
    return schlecht


def rund_stuetz(punkte, polys, hart, poly_face, radien, breite, rmax=None):
    """Stuetzreihe neben kleinen Rundungen (RUND_STUETZ).

    `punkte` (n, 3), `polys` Listen ab 0, `hart` Menge sortierter Paare ab
    0, `poly_face` je Polygon die CAD-Flaeche, `radien` je CAD-Flaeche der
    Radius (oder None), `breite` in Einheiten der Punkte.

    Zielkanten: weiche Kanten zwischen einer kleinen Rundung und einer
    anderen Flaeche. Geteilt werden nur die Polygone ausserhalb der Rundungen
    (`stuetzkanten` auf dieser Teilmenge, ohne Ecken auf den Zielkanten -- so
    bleibt die Rundung unberuehrt und es gibt keine Risse). Kippt ein neues
    Polygon gegen sein altes (Normale), fallen die Zielkanten dort weg und
    es wird neu gebaut (hoechstens vier Runden).

    Rueckgabe None (nichts zu tun) oder (Punkte, Polygone, Eltern,
    Herkunft fuer step2.uv, harte Kanten neu, Kennzahlen)."""
    import numpy as np
    rmax = RUND_STUETZ_R if rmax is None else rmax
    F = [list(f) for f in polys]
    klein = [r is not None and 0.0 < r <= rmax for r in radien]

    def ist_rund(k):
        f = poly_face[k]
        return f is not None and 0 <= f < len(klein) and klein[f]
    kn: Dict[Tuple[int, int], list] = {}
    for k, f in enumerate(F):
        for j in range(len(f)):
            kn.setdefault(_kante(f[j], f[(j + 1) % len(f)]), []).append(k)
    ziel = set()
    for e, ks in kn.items():
        if len(ks) != 2 or e in hart:
            continue
        if poly_face[ks[0]] == poly_face[ks[1]]:
            continue
        if ist_rund(ks[0]) != ist_rund(ks[1]):
            ziel.add(e)
    if not ziel:
        return None
    rund_k = [k for k in range(len(F)) if ist_rund(k)]
    rest_k = [k for k in range(len(F)) if not ist_rund(k)]
    P0 = np.asarray(punkte, float)

    def normale(Pp, f):
        q = Pp[f]
        c = q.mean(axis=0)
        return np.cross(q - c, np.roll(q, -1, axis=0) - c).sum(axis=0)
    zurueck = 0
    for _runde in range(8):
        el_r: List[int] = []
        Pn, Fr, _neu, _hv, zahl = stuetzkanten(P0, [F[k] for k in rest_k], ziel,
                                                breite, eltern=el_r, ecke=set())
        Pa = np.asarray(Pn, float)
        schlecht = set()
        for i, f in enumerate(Fr):
            k = rest_k[el_r[i]]
            na, nb = normale(Pa, f), normale(P0, F[k])
            la, lb = float(np.linalg.norm(na)), float(np.linalg.norm(nb))
            if la < 1e-30 or lb < 1e-30 or float(na @ nb) / (la * lb) < 0.5:
                schlecht.add(k)
        if not schlecht:
            schlecht = _falten(Pa, Fr, [rest_k[e] for e in el_r], P0, F, poly_face)
        if not schlecht:
            # Risse zur Rundung: x auf c zurueck (siehe unten)
            zurueck_auf = {}
            for i, lw in (zahl.get("_auf") or {}).items():
                e = _kante(lw[0], lw[1])
                if any(ist_rund(k) for k in kn.get(e, ())):
                    zurueck_auf[i] = lw[0]
            Fr2, el2 = [], []
            doppelt = set()
            for f, e in zip(Fr, el_r):
                g = [zurueck_auf.get(v, v) for v in f]
                h = [v for j, v in enumerate(g) if v != g[j - 1]]
                if len(set(h)) != len(h):
                    doppelt |= {v for v in h if h.count(v) > 1}
                    continue
                if len(h) >= 3:
                    Fr2.append(h)
                    el2.append(e)
            if not doppelt:
                Fr, el_r = Fr2, el2
                break
            weg = {e for e in ziel if e[0] in doppelt or e[1] in doppelt}
            if not weg:
                return None
            ziel -= weg
            zurueck += len(weg)
            if not ziel:
                return None
            continue
        weg = set()
        for k in schlecht:
            f = F[k]
            for v in f:
                weg |= {e for e in ziel if v in e}
        ziel -= weg
        zurueck += len(schlecht)
        if not ziel:
            return None
    else:
        return None
    # Geteilte Kanten, an denen auch ein Polygon der Rundung liegt: Am Ende
    # einer Zielkette beruehrt ein Polygon die Kette nur in ihrem Endpunkt c
    # und wird dort beschnitten (Punkt x auf jeder Kante an c) -- liegt x auf
    # einer Kante der Rundung (Bogen am Ende, Fortsetzung der Schiene), waere
    # das ein Riss. Solche x fallen auf c zurueck (Kante c-x zieht sich
    # zusammen): die Rundung bleibt unberuehrt, in der Ebene bleibt ein
    # Dreieck oder Fuenfeck. GEMESSEN (Kundenmodell, 23.10.2026, Fehler-
    # flaeche > 3 Grad): mit Rissen 1 510 mm2, x stattdessen als fuenfte
    # Ecke in der Rundung 1 891, mit einem Schnitt quer durch die Rundung
    # 2 401 (die Schnittlinien setzen Pole auf die Rundung).
    auf = {i: lw for i, lw in (zahl.get("_auf") or {}).items() if i not in zurueck_auf}
    rund_neu = [F[k] for k in rund_k]
    eingefuegt = len(zurueck_auf)
    F_neu = rund_neu + Fr
    eltern = list(rund_k) + [rest_k[e] for e in el_r]
    # harte Kanten, die als Sprosse geteilt wurden: Teilpunkte einfuegen
    teil: Dict[Tuple[int, int], list] = {}
    for i, lw in auf.items():
        teil.setdefault(_kante(lw[0], lw[1]), []).append(i)
    hart_neu = set()
    for a, b in hart:
        pts = teil.get((a, b))
        if not pts:
            hart_neu.add((a, b))
            continue
        pts = sorted(pts, key=lambda i: float(np.linalg.norm(Pa[i] - Pa[a])))
        kette = [a] + pts + [b]
        for x, y in zip(kette, kette[1:]):
            hart_neu.add(_kante(x, y))
    herkunft = {"eltern": eltern, "auf": auf, "innen": zahl["_innen"],
                "punkte": Pn, "polys": F}
    kz = {"kanten": len(ziel), "polygone": [len(F), len(F_neu)],
          "zurueck": zurueck, "rundung_punkte": eingefuegt,
          "ngons": sum(1 for f in F_neu if len(f) > 4)}
    return Pn, F_neu, eltern, herkunft, hart_neu, kz


#: Ab 1.65.1: Stuetzreihen an harten Kanten gewoelbter Flaechen (nur mit
#: Kantengewicht). Zwischen einer harten Kante und der naechsten Linie
#: bleibt die Grenzflaeche quer zur Kante fast gerade -- ist die Flaeche dort
#: quer gekruemmt (die Kante laeuft laengs einer Mantellinie), weicht die
#: Normale um die halbe Kruemmung der ersten Zelle ab. GEMESSEN (Kundenmodell Proto
#: 0, 23.10.2026): Kegelstreifen R61 zwischen einer Ebene (hart) und einer
#: B-Spline (weich), zwei Spalten zu 4,6 Grad -- die Spalte an der harten
#: Kante 5 bis 6 Grad daneben, die andere unter 1 Grad; Kegel zusammen 66 %
#: der Flaeche > 3 Grad. Zielkanten: harte Kanten, an denen ein Polygon
#: einer gewoelbten Flaeche gegen seinen Nachbarn quer zur Kante um mehr
#: als HART_STUETZ_GRAD knickt.
HART_STUETZ = True
HART_STUETZ_GRAD = 2.0
#: Nur an Flaechen dieser Arten (Regelflaechen: die harte Kante laeuft
#: laengs einer Mantellinie). GEMESSEN (Kundenmodell, Kuppel): an Tori,
#: B-Spline-Flaechen und gewoelbten Ebenen machten die Reihen es schlechter
#: (> 3 Grad 130 -> 484 mm2).
HART_STUETZ_ARTEN = ("Kegel", "Zylinder")
HART_STUETZ_MM = 0.5
#: Hoechstens dieser Anteil Nicht-Quads in einer gewoelbten Flaeche, sonst
#: keine Stuetzreihe an ihren Kanten.
HART_STUETZ_NICHT_QUAD = 0.1
#: Nur mit einer Ebene gegenueber. AUS (Versuch): auch harte Kanten
#: zwischen zwei Kegel-/Zylinderflaechen -- Kundenmodell 678 -> 694 mm2
#: > 3 Grad.
HART_STUETZ_REGEL_PAAR = False
#: AUS (Versuch): Streifen ein Quad breit zwischen zwei harten Kanten erst in
#: der Mitte teilen (eigener Lauf). Kundenmodell: 46 -> 39 mm2 > 3 Grad, Proto
#: 0 zusammen 848 -> 946 mm2.
HART_STUETZ_MITTE = False
#: Streifen ein Quad breit (beide Gegenkanten hart, kein Nachbar-Quad zum
#: Vergleich): Zielkante ist die Kante zur Ebene, wenn gegenueber ein Kegel/
#: Zylinder liegt und die Flaechennormalen quer ueber das Quad um mehr als
#: HART_STUETZ_GRAD auseinander liegen -- nur an langen Quads (Kante zur
#: Ebene mindestens HART_STUETZ_STREIFEN_FAKTOR x HART_STUETZ_MM).
#: GEMESSEN (Kundenmodell): Kegelwand am Dom f0125/f0133 (Quad 24 x 3 mm
#: zwischen Ebene und beschnittenem Zylinder) 46 -> 9 mm2 > 3 Grad. Ohne
#: Laenge: an kurzen Quads (1 mm laengs, 3-7 mm quer) schlechter (f0161 18
#: -> 30 mm2; ohne Mindestlaenge Proto 0 678 -> 690 mm2), an Schrauben
#: (Proto 8) viele Reihen ohne Gewinn.
HART_STUETZ_STREIFEN = True
HART_STUETZ_STREIFEN_FAKTOR = 20.0
#: AUS (Versuch): vereinzelte Zielkanten bis zur naechsten Knickecke
#: fortsetzen (gleiches Flaechenpaar). Kundenmodell: 36 -> 47 mm2 > 3 Grad.
HART_STUETZ_KETTE = False
#: Ebenenpolygone mit Punkten der Reihe als weiterer Ecke in Quads (und ein
#: Dreieck) teilen (`_ebene_teilen`).
HART_STUETZ_EBENE_TEILEN = True
#: Ab 1.65.1: die neuen Punkte der Stuetzreihen (hart_stuetz, rund_stuetz)
#: bleiben bei der Rueckrechnung, wo sie sind (auf der CAD-Form). GEMESSEN
#: (Kundenmodell): verschoben falteten Reihe und Nachbarn um 94 Grad
#: (Polygone 0,3 bis 0,5 mm neben 24 mm langen Quads). Fest bleiben auch die
#: Punkte der harten Kante neben einer Reihe (step2.obj): zurueckgerechnet
#: wanderten sie, und die 0,5 mm schmale Reihe kippte um bis zu 88 Grad
#: (Kundenmodell: 106 -> 4 mm2 ueber 20 Grad).
STUETZ_FEST = True
#: Ab 1.65.1: neue Punkte der Stuetzreihen naeher als SPLITTER_MM an einem
#: Nachbarn werden zusammengelegt (step2.obj._splitter_weg). GEMESSEN
#: (Kundenmodell): wo die Reihe an der harten Kante und die neben der
#: Rundung zusammenlaufen, Kanten 0,03 mm, Normalenfehler bis 89 Grad.
SPLITTER_MM = 0.0


def _ebene_teilen(g, ins, Pa):
    """Ab 1.65.1: ein Ebenenpolygon, das Punkte einer Stuetzreihe als weitere
    Ecken bekommen hat (Fuenf- oder Sechseck), in Quads teilen: Sechseck mit
    zwei gegenueberliegenden neuen Punkten in zwei Quads, Fuenfeck in Quad
    und Dreieck (die Diagonale vom neuen Punkt mit dem groesseren kleinsten
    Winkel). In der Ebene mit harten Raendern bleibt die Grenzflaeche eben,
    das Dreieck stoert die Spiegelung nicht. Sonst bleibt das Polygon.
    GEMESSEN (Kundenmodell): 133 N-Gons in Ebenen ohne Teilung."""
    import numpy as np
    n = len(g)
    if n not in (5, 6):
        return [g]
    Q = np.asarray([Pa[v] for v in g], float)
    c = Q.mean(axis=0)
    nrm = np.cross(Q - c, np.roll(Q, -1, axis=0) - c).sum(axis=0)
    ln = float(np.linalg.norm(nrm))
    if ln < 1e-30:
        return [g]
    nrm = nrm / ln

    def guete(teil):
        """kleinster Innenwinkel (Grad), -1 wenn nicht konvex"""
        w_min = 180.0
        m = len(teil)
        for i in range(m):
            a, b, d = (np.asarray(Pa[teil[i - 1]], float), np.asarray(Pa[teil[i]], float),
                       np.asarray(Pa[teil[(i + 1) % m]], float))
            u, v = a - b, d - b
            lu, lv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
            if lu < 1e-30 or lv < 1e-30:
                return -1.0
            if float(np.cross(b - a, d - b) @ nrm) <= 1e-12 * lu * lv:
                return -1.0
            w_min = min(w_min, math.degrees(math.acos(max(-1.0, min(1.0, float(u @ v) / (lu * lv))))))
        return w_min
    pos = [i for i, v in enumerate(g) if v in ins]
    best, best_w = None, 0.0
    if n == 6 and len(pos) == 2 and (pos[1] - pos[0]) % 6 == 3:
        i = pos[0]
        teile = [[g[(i + j) % 6] for j in range(4)], [g[(i + 3 + j) % 6] for j in range(4)]]
        w = min(guete(t) for t in teile)
        if w > 0:
            best, best_w = teile, w
    elif n == 5 and len(pos) == 1:
        i = pos[0]
        r = [g[(i + j) % 5] for j in range(5)]
        for teile in ([[r[0], r[1], r[2]], [r[0], r[2], r[3], r[4]]],
                      [[r[0], r[1], r[2], r[3]], [r[0], r[3], r[4]]]):
            w = min(guete(t) for t in teile)
            if w > best_w:
                best, best_w = teile, w
    return best if best else [g]


def hart_stuetz(punkte, polys, hart, poly_face, eben, breite, knick=None,
                grad=None, geordnet=None, regel=None, rund=None,
                eck_normalen=None, mitte=False):
    """Stuetzreihe an harten Kanten gewoelbter Flaechen (HART_STUETZ).

    `punkte` (n, 3), `polys` Listen ab 0, `hart` Menge sortierter Paare ab
    0, `poly_face` je Polygon die CAD-Flaeche, `eben` je CAD-Flaeche True
    fuer Ebenen, `breite` in Einheiten der Punkte, `knick` Knickecken ab 0.
    Beide Seiten der Zielkante werden geteilt (Stuetzschleife wie von Hand;
    in einer Ebene stoert die zweite Reihe nicht). Kippt ein neues Polygon,
    fallen die Zielkanten dort weg (hoechstens acht Runden).

    `eck_normalen` je Polygon je Ecke die Flaechennormale (oder None): Ein
    Streifen, der nur ein Quad breit zwischen zwei harten Kanten liegt, hat
    kein Nachbar-Quad; dort zaehlt der Winkel der Normalen quer ueber das
    Quad. Solche Streifen werden mit `mitte` in der Mitte geteilt (eigener
    Lauf vor den Stuetzreihen, je Quad nur eine Seite als Ziel); ohne
    `mitte` bleiben sie aus.

    Rueckgabe None oder (Punkte, Polygone, Eltern, Herkunft fuer step2.uv,
    harte Kanten neu, Kennzahlen) wie `rund_stuetz`."""
    import numpy as np
    grad = HART_STUETZ_GRAD if grad is None else grad
    F = [list(f) for f in polys]
    P0 = np.asarray(punkte, float)
    kn: Dict[Tuple[int, int], list] = {}
    for k, f in enumerate(F):
        for j in range(len(f)):
            kn.setdefault(_kante(f[j], f[(j + 1) % len(f)]), []).append(k)

    def ist_eben(k):
        f = poly_face[k]
        return f is None or not (0 <= f < len(eben)) or bool(eben[f])

    def normale(Pp, f):
        q = Pp[f]
        c = q.mean(axis=0)
        return np.cross(q - c, np.roll(q, -1, axis=0) - c).sum(axis=0)
    cosg = math.cos(math.radians(grad))
    # nur geordnete Flaechen (fast nur Quads): in einem von BRepMesh
    # vernetzten und gepaarten Netz zerschneidet die Reihe Dreiecke und
    # schiefe Quads (GEMESSEN Kundenmodell: 15 -> 118 mm2 > 3 Grad)
    # `geordnet`: Nummern der Flaechen aus dem Raster (step2.obj); fehlt
    # die Angabe, zaehlt der Anteil der Nicht-Quads.
    je_f: Dict[object, list] = {}
    for k, f in enumerate(F):
        z = je_f.setdefault(poly_face[k], [0, 0])
        z[0] += 1
        z[1] += len(f) != 4
    raster = set(geordnet) if geordnet is not None else None

    def geordnet(k):
        if raster is not None:
            return poly_face[k] in raster
        z = je_f.get(poly_face[k], [1, 1])
        return z[1] <= HART_STUETZ_NICHT_QUAD * z[0]
    def ist_regel(k):
        fk = poly_face[k]
        return (regel is not None and fk is not None and 0 <= fk < len(regel)
                and bool(regel[fk]))
    ziel = set()
    for e in hart:
        ks = kn.get(e, ())
        if len(ks) != 2 or any(not ist_eben(x) and not geordnet(x) for x in ks):
            continue
        # gegenueber eine Ebene (der Fall, um den es geht: Kegel-/
        # Zylinderstreifen an einer Seitenflaeche); zwischen zwei gewoelbten
        # Flaechen machten die Reihen es schlechter (Kundenmodell: Tori,
        # B-Spline, Extrusion; > 3 Grad 130 -> 905 mm2)
        # Ausnahme: Kegel/Zylinder auf beiden Seiten (Kegelwand am Dom gegen
        # den beschnittenen Zylinder, Kundenmodell: 46 -> 0,6 mm2 > 3 Grad)
        if not any(ist_eben(x) for x in ks) and not (
                HART_STUETZ_REGEL_PAAR and all(ist_regel(x) for x in ks)):
            continue
        for k in ks:
            f = F[k]
            if len(f) != 4 or ist_eben(k):
                continue
            if regel is not None:
                fk = poly_face[k]
                if fk is None or not (0 <= fk < len(regel)) or not regel[fk]:
                    continue
            j = next((j for j in range(4) if _kante(f[j], f[(j + 1) % 4]) == e), None)
            if j is None:
                continue
            gegen = _kante(f[(j + 2) % 4], f[(j + 3) % 4])
            if gegen in hart:
                # Streifen ein Quad breit (Kegelwand am Dom zwischen Ebene
                # und beschnittenem Zylinder, Kundenmodell/f0133: 46 mm2
                # > 3 Grad mit 6 Quads): Normalen quer ueber das Quad
                if mitte:
                    # je Quad eine Seite, laengs des Streifens dieselbe:
                    # die zur Ebene, sonst die mit der kleineren Nachbarflaeche
                    oe = [poly_face[x] for x in ks if x != k]
                    og = [poly_face[x] for x in kn.get(gegen, ()) if x != k]
                    se = (not any(ist_eben(x) for x in ks),
                          oe[0] if oe and oe[0] is not None else -1, e)
                    sg = (not any(ist_eben(x) for x in kn.get(gegen, ())),
                          og[0] if og and og[0] is not None else -1, gegen)
                    if sg < se:
                        continue
                elif not (HART_STUETZ_STREIFEN
                          and any(ist_eben(x) for x in ks)
                          and any(ist_regel(x) for x in kn.get(gegen, ()) if x != k)
                          and float(np.linalg.norm(P0[f[j]] - P0[f[(j + 1) % 4]]))
                          >= HART_STUETZ_STREIFEN_FAKTOR * breite):
                    # nur Streifen mit einem Kegel/Zylinder als Nachbarn; ein
                    # Streifen zwischen zwei Ebenen wurde schlechter (Kundenmodell
                    # f0161: 18 -> 30 mm2 > 3 Grad)
                    continue
                nk = eck_normalen[k] if eck_normalen is not None and \
                    k < len(eck_normalen) else None
                if not nk or len(nk) != 4 or any(n is None for n in nk):
                    continue
                n1 = np.asarray(nk[j], float) + np.asarray(nk[(j + 1) % 4], float)
                n2 = np.asarray(nk[(j + 2) % 4], float) + np.asarray(nk[(j + 3) % 4], float)
                l1, l2 = float(np.linalg.norm(n1)), float(np.linalg.norm(n2))
                if l1 > 1e-30 and l2 > 1e-30 and float(n1 @ n2) / (l1 * l2) < cosg:
                    ziel.add(e)
                    break
                continue
            if mitte:
                continue
            q = [x for x in kn.get(gegen, ()) if x != k and poly_face[x] == poly_face[k]]
            if not q:
                continue
            na, nb = normale(P0, f), normale(P0, F[q[0]])
            la, lb = float(np.linalg.norm(na)), float(np.linalg.norm(nb))
            if la < 1e-30 or lb < 1e-30:
                continue
            if float(na @ nb) / (la * lb) < cosg:
                ziel.add(e)
                break
    # Vereinzelte Zielkanten (eine Kante mit Knick ueber 2 Grad in einer
    # langen harten Kante) gaben kurze Reihen mit Fuenfecken an den Enden
    # (Kundenmodell: 0,3 -> 5,2 mm2 > 3 Grad): die Kette laeuft
    # zwischen denselben zwei Flaechen bis zur naechsten Knickecke weiter
    if ziel and HART_STUETZ_KETTE and not mitte:
        an_k: Dict[int, list] = {}
        for e in hart:
            an_k.setdefault(e[0], []).append(e)
            an_k.setdefault(e[1], []).append(e)

        def paar(e):
            return frozenset(poly_face[x] for x in kn.get(e, ()))

        def geeignet(e):
            ks = kn.get(e, ())
            if len(ks) != 2 or any(not ist_eben(x) and not geordnet(x) for x in ks):
                return False
            if not any(ist_eben(x) for x in ks):
                return False
            return any(len(F[x]) == 4 and not ist_eben(x) and ist_regel(x) for x in ks)
        offen = [(v, paar(e)) for e in ziel for v in e]
        while offen:
            v, pr = offen.pop()
            if knick is not None and v in knick:
                continue
            hs = an_k.get(v, ())
            if len(hs) != 2:
                continue
            for e2 in hs:
                if e2 in ziel or paar(e2) != pr or not geeignet(e2):
                    continue
                ziel.add(e2)
                offen.extend((w, pr) for w in e2 if w != v)
    # Die Kette laeuft ueber kleine Rundungen weiter (Fussrundung unter dem
    # Kegelstreifen bis zum Boden), sonst endete die Reihe dort mit einem
    # Fuenfeck auf der Rundung
    if ziel and rund is not None and not mitte:
        an_h: Dict[int, list] = {}
        for e in hart:
            an_h.setdefault(e[0], []).append(e)
            an_h.setdefault(e[1], []).append(e)

        def ist_rund(k):
            f_ = poly_face[k]
            return f_ is not None and 0 <= f_ < len(rund) and bool(rund[f_])
        offen = [v for e in ziel for v in e]
        while offen:
            v = offen.pop()
            if knick is not None and v in knick:
                continue
            weiter = [e for e in an_h.get(v, ()) if e not in ziel]
            if len(weiter) != 1 or len(an_h.get(v, ())) != 2:
                continue
            e2 = weiter[0]
            ks = kn.get(e2, ())
            if len(ks) == 2 and any(ist_eben(x) for x in ks) and \
                    any(ist_rund(x) for x in ks):
                ziel.add(e2)
                offen.extend(e2)
    if not ziel:
        return None
    # nur die gewoelbten Polygone teilen; in den Ebenen bekommen die
    # Polygone an geteilten Kanten den Punkt als weitere Ecke (eben, harte
    # Kante: stoert nicht). Beidseitig zerschnitt die Reihe nicht konvexe
    # Ebenenpolygone (GEMESSEN Kundenmodell: gekippte Teilflaechen, 89 Grad).
    if mitte:
        # nur die Streifen selbst; Nachbarn bekommen die Mittelpunkte als Ecke
        zf = {poly_face[k] for e in ziel for k in kn.get(e, ()) if ist_regel(k)}
        teil_k = [k for k in range(len(F)) if poly_face[k] in zf]
        eben_k = [k for k in range(len(F)) if poly_face[k] not in zf]
    else:
        teil_k = [k for k in range(len(F)) if not ist_eben(k)]
        eben_k = [k for k in range(len(F)) if ist_eben(k)]
    zurueck = 0
    for _runde in range(8):
        el_t: List[int] = []
        Pn, Ft, _neu, _hv, zahl = stuetzkanten(
            P0, [F[k] for k in teil_k], ziel, 1e30 if mitte else breite,
            anteil=0.5 if mitte else None, eltern=el_t, knick=knick)
        el = [teil_k[e] for e in el_t]
        Pa = np.asarray(Pn, float)
        # Punkte auf Kanten der Ebenenpolygone einfuegen
        auf_k: Dict[Tuple[int, int], list] = {}
        for x, lw in (zahl.get("_auf") or {}).items():
            auf_k.setdefault(_kante(lw[0], lw[1]), []).append(x)
        Fe, el_e = [], []
        for k in eben_k:
            f = F[k]
            g = []
            ins = set()
            for jj in range(len(f)):
                v, w = f[jj], f[(jj + 1) % len(f)]
                g.append(v)
                xs = auf_k.get(_kante(v, w))
                if xs:
                    xs = sorted(xs, key=lambda x: float(np.linalg.norm(Pa[x] - Pa[v])))
                    g.extend(xs)
                    ins.update(xs)
            teile = _ebene_teilen(g, ins, Pa) if ins and HART_STUETZ_EBENE_TEILEN \
                and ist_eben(k) else [g]
            Fe.extend(teile)
            el_e.extend([k] * len(teile))
        Fn = Fe + Ft
        el = el_e + el
        schlecht = set()
        for i, f in enumerate(Fn):
            k = el[i]
            na, nb = normale(Pa, f), normale(P0, F[k])
            la, lb = float(np.linalg.norm(na)), float(np.linalg.norm(nb))
            if la < 1e-30 or lb < 1e-30 or float(na @ nb) / (la * lb) < 0.5:
                schlecht.add(k)
        if not schlecht:
            schlecht = _falten(Pa, Fn, el, P0, F, poly_face)
        if not schlecht:
            break
        weg = set()
        for k in schlecht:
            for v in F[k]:
                weg |= {e for e in ziel if v in e}
        ziel -= weg
        zurueck += len(schlecht)
        if not ziel:
            return None
    else:
        return None
    # harte Kanten: von stuetzkanten geteilt (Ecken) und als Sprosse geteilt
    # nicht gezielte harte Kanten bleiben; die Zielkanten kommen geteilt
    # (Ecken) aus stuetzkanten
    hart_s = (set(hart) - set(ziel)) | set(zahl.get("_hart") or ziel)
    teil: Dict[Tuple[int, int], list] = {}
    for i, lw in (zahl.get("_auf") or {}).items():
        teil.setdefault(_kante(lw[0], lw[1]), []).append(i)
    hart_neu = set()
    for a, b in hart_s:
        pts = teil.get((a, b))
        if not pts:
            hart_neu.add((a, b))
            continue
        pts = sorted(pts, key=lambda i: float(np.linalg.norm(Pa[i] - Pa[a])))
        kette = [a] + pts + [b]
        for x, y in zip(kette, kette[1:]):
            hart_neu.add(_kante(x, y))
    herkunft = {"eltern": el, "auf": zahl["_auf"], "innen": zahl["_innen"],
                "punkte": Pn, "polys": F}
    kz = {"kanten": len(ziel), "polygone": [len(F), len(Fn)],
          "zurueck": zurueck, "ngons": sum(1 for f in Fn if len(f) > 4)}
    return Pn, Fn, el, herkunft, hart_neu, kz


#: Ab 1.55: Dreiecke (allgemein: ungerade Polygone) des Netzes mit
#: Kantengewicht vor der Rueckrechnung paaren (`step2.paaren`, wie mit
#: Stuetzkanten seit 1.53): nur innerhalb einer CAD-Flaeche, nicht ueber
#: harte Kanten und UV-Naehte, ueber hoechstens KANTEN_PAAREN_TIEFE Quads.
#: Keine neuen Punkte. GEMESSEN (Kundenmodell, 14 Prototypen, Netze 1.52.0,
#: 13.10.2026, Dreiecke 2 650): Tiefe 0 / 1 / 2 / 3 -- 2 584 / 2 490 /
#: 2 416 / 2 402; nach Flaechenart (Tiefe 1) Details 332 -> 266, Ebenen
#: 1 000 -> 958, Zylinder 188 -> 162, B-Spline 618 -> 606 (clip paart dort
#: schon selbst, `clip.dreiecke_paaren`). Tiefe 1 wie mit Stuetzkanten:
#: Laengere Wege machen Reihen gerader Quads schief (siehe step2.paaren).
KANTEN_PAAREN = True
KANTEN_PAAREN_TIEFE = 1


def paaren_kanten(punkte, polys, harte_kanten, gruppen, ecken_daten=(),
                  tiefe=None):
    """Ab 1.55 (KANTEN_PAAREN): ungerade Polygone eines Netzes mit
    Kantengewicht paaren, gerade N-Gons in Quads teilen (`step2.paaren`).

    `polys` Listen von Punktnummern ab 0; `harte_kanten` Paare ab 0 (ueber
    sie wird nicht gepaart); `gruppen` je Polygon die CAD-Flaeche (nur
    innerhalb einer Gruppe); `ecken_daten` Folgen mit je Polygon je Ecke
    einer Nummer (Normale, UV), die mitgefuehrt werden -- wo eine davon an
    einer Kante wechselt (UV-Naht), wird auch nicht gepaart.

    Rueckgabe (Polygone, Quellen je Polygon, Ecken-Daten je Folge,
    Kennzahlen). Die Polygone stehen in der Reihenfolge ihrer ersten
    Quelle: die Polygone einer CAD-Flaeche bleiben beieinander (Parts)."""
    import numpy as np
    from . import paaren as _pa
    sperre = {_kante(int(a), int(b)) for a, b in harte_kanten}
    for T in ecken_daten:
        sperre |= _pa.naehte(polys, T)
    F3, quellen, kz = _pa.aufraeumen(
        np.asarray(punkte, float), polys, gruppen, (),
        tiefe=KANTEN_PAAREN_TIEFE if tiefe is None else tiefe, sperre=sperre)
    reihe = sorted(range(len(F3)), key=lambda i: (min(quellen[i]), i))
    F_out = [list(F3[i]) for i in reihe]
    q_out = [list(quellen[i]) for i in reihe]
    daten = []
    for T in ecken_daten:
        d_out = []
        for f, q in zip(F_out, q_out):
            m: Dict[int, object] = {}
            for j in q:
                for v, t in zip(polys[j], T[j]):
                    m.setdefault(v, t)
            d_out.append([m[v] for v in f])
        daten.append(d_out)
    return F_out, q_out, daten, kz


def kontrollnetz(punkte, polys, harte_kanten, ecken=(), runden=RUNDEN,
                 fest=()):
    """Kontrollnetz fuer den SubD-Modus aus einem verschweissten Netz.

    `punkte` Folge (x, y, z); `polys` wie aus step2.weld (Ecken als
    (Punkt, Normale), ab 1) oder Listen von Punktnummern ab 1;
    `harte_kanten` Paare ab 1 (weld: stats["hard_edges"]), `ecken` Punkte
    ab 1, an denen zwei harte Kanten mit Knick zusammenstossen (weld:
    stats["hard_corners"]).

    Rueckgabe (Punkte, scharfe Kanten ab 0 sortiert, Knickecken ab 0,
    Kennzahlen). Geht die
    Rueckrechnung schief (Rest waechst, nicht endlich), bleiben die Punkte
    wie sie sind -- nie schlechter als ohne -- und der Grund steht in den
    Kennzahlen.
    """
    import numpy as np
    F = [[(e[0] if isinstance(e, (tuple, list)) else e) - 1 for e in p]
         for p in polys]
    scharf = {_kante(a - 1, b - 1) for a, b in harte_kanten}
    ecken = {int(v) - 1 for v in ecken}
    kante, _an, _nb = _topologie(F)
    offen = sum(1 for e, fs in kante.items() if len(fs) != 2)
    info = {"creases": len(scharf), "corners": len(ecken), "open_edges": offen,
            "fitted": False}
    P0 = np.array(punkte, float)
    try:
        fest = {int(v) for v in fest}
        if KNICK_ALS_ECKE:
            P, reste = anpassen(P0, F, scharf, runden=runden, ecken=ecken,
                                fest=fest)
        else:
            P, reste = anpassen(P0, F, scharf, runden=runden, fest=ecken | fest)
        info["rounds"] = len(reste)
        info["rest_start"] = round(reste[0], 6) if reste else 0.0
        info["rest_end"] = round(reste[-1], 6) if reste else 0.0
        if not np.isfinite(P).all():
            raise ValueError("Punkte nicht endlich")
        if len(reste) > 1 and reste[-1] > reste[0]:
            raise ValueError("Rest waechst (%.4g -> %.4g)"
                             % (reste[0], reste[-1]))
        d = np.linalg.norm(P - P0, axis=1)
        info["shift_max"] = round(float(d.max()), 6) if len(d) else 0.0
        info["fitted"] = True
    except Exception as exc:                       # Rueckfall: unveraendert
        P = P0
        info["fit_error"] = ("%s: %s" % (type(exc).__name__, exc))[:200]
    sch = sorted(e for e in scharf if e in kante)
    return [tuple(map(float, q)) for q in P], sch, sorted(ecken), info


# ------------------------------------------------------------ Stuetzkanten
#: Ein gemeinsamer Stuetzpunkt je Seite einer harten Kante (ab 1.48.2):
#: Hat ein Kantenpunkt (genau zwei harte Kanten, keine Ecke) auf einer Seite
#: mehr als eine weiche Kante, laufen sie alle zu einem Punkt q im Abstand
#: der Breite (wie an Ecken) statt je eine Sprosse -- die Stuetzkante bleibt
#: ein Ring parallel zur Kante, der Punkt mit vielen Kanten rueckt nach innen
#: (so setzt man Pole von Hand). Polygone, die die Kante nur in diesem Punkt
#: beruehren, bleiben ganz (q statt des Punkts). GEMESSEN (12.10.2026,
#: Zylinder R10, grobe Kreise, Ebenen "balanced"): mit zwei Sprossen an
#: einem Deckelpunkt stand die Kante 0,58 mm ueber, mit q 0,022 mm
#: (Platte mit Bohrungen 0,069 -> 0,041 mm, 530 -> 442 Polygone; fein
#: 813 -> 779, Dreiecke 98 -> 82). Verworfen: die Kantenpunkte mit
#: zurueckrechnen (Ziel: Lage im regelmaessigen Netz) -- konvergierte
#: langsam (17 bis 30 Runden), Zylinder fein 0,001 -> 0,008 mm.
STUETZ_SEKTOR = True


def _sektoren(polys, hart, ecke):
    """(Punkt, Polygon) -> (Sektor, Punkt, vor, nach, Polygone, Grenze) fuer
    Punkte mit genau zwei harten Kanten (keine Ecke), deren Seite mehr als
    eine weiche Kante hat. `vor`/`nach` im Umlauf der Polygone (Innenseite
    links), `Grenze(P)`: kuerzeste weiche Kante der Seite."""
    import numpy as np
    an_h: Dict[int, list] = {}
    for a, b in hart:
        an_h.setdefault(a, []).append(b)
        an_h.setdefault(b, []).append(a)
    um: Dict[int, list] = {}
    for f, l in enumerate(polys):
        for v in l:
            if v in an_h and len(an_h[v]) == 2 and v not in ecke:
                um.setdefault(v, []).append(f)
    out = {}
    nr = 0
    for c, fs in um.items():
        wurzel = {f: f for f in fs}

        def w_(f):
            while wurzel[f] != f:
                wurzel[f] = wurzel[wurzel[f]]
                f = wurzel[f]
            return f
        weich: Dict[int, list] = {}
        for f in fs:
            l = polys[f]
            i = l.index(c)
            for u in (l[i - 1], l[(i + 1) % len(l)]):
                if _kante(u, c) not in hart:
                    weich.setdefault(u, []).append(f)
        for u, gs in weich.items():
            for g in gs[1:]:
                wurzel[w_(g)] = w_(gs[0])
        seiten: Dict[int, list] = {}
        for f in fs:
            seiten.setdefault(w_(f), []).append(f)
        for gs in seiten.values():
            us = sorted({u for u, hs in weich.items() if w_(hs[0]) == w_(gs[0])})
            if len(us) < 2:
                continue
            # vor/nach: im Polygon mit harter Kante, im Umlauf
            vor = nach = None
            for f in gs:
                l = polys[f]
                i = l.index(c)
                a, b = l[i - 1], l[(i + 1) % len(l)]
                if _kante(a, c) in hart:
                    vor = a
                if _kante(b, c) in hart:
                    nach = b
            if vor is None or nach is None or vor == nach:
                continue

            def grenze(P, c=c, us=tuple(us)):
                return min(float(np.linalg.norm(P[u] - P[c])) for u in us)
            for f in gs:
                out[(c, f)] = (nr, c, vor, nach, tuple(gs), grenze)
            nr += 1
    return out


def stuetzkanten(punkte, polys, hart, breite, anteil=None, eltern=None,
                 ecke=None, knick=None):
    """Edge Loops neben harten Kanten (Holding/Support Loops).

    `punkte` (n, 3), `polys` Listen von Punktnummern ab 0 (gleicher Umlauf),
    `hart` Menge sortierter Paare, `breite` Abstand in Einheiten der Punkte.
    Jedes Polygon an einer harten Kante wird geteilt: ein Streifen je harter
    Kante [a, b, b', a'] und der Rest. Die Stuetzpunkte liegen auf den
    Kanten, die von der harten Kante weg fuehren ("Sprossen"), im Abstand
    `breite` (hoechstens `anteil` der Sprosse); stossen zwei harte Kanten
    eines Polygons in einer Ecke zusammen, kommt ein Punkt innen dazu (im
    Abstand `breite` von beiden Kanten). Polygone, die nur einen Punkt der
    harten Kante beruehren, bekommen die Stuetzpunkte ihrer Kanten als Ecke
    dazu (kein Riss, dafuer ein N-Gon).

    `knick` (ab 1.48.2): Punkte, an denen zwei harte CAD-Kanten mit Knick
    zusammenstossen (step2.weld "hard_corners", ab 0). Ist es gegeben, ist
    ein Punkt mit zwei harten Kanten nur dort eine Ecke -- nicht an jedem
    Punkt eines groben Kreises (ein Achteck knickt um 45 Grad).

    Rueckgabe (Punkte, Polygone, neue Punkte, Punkte auf harten Kanten,
    Kennzahlen)."""
    import numpy as np
    anteil = STUETZ_ANTEIL if anteil is None else anteil
    P = [np.asarray(q, float) for q in punkte]
    hart = {_kante(a, b) for a, b in hart}
    auf = {}
    lage = {}                       # neuer Punkt -> (v, w, t) (fuer step2.uv)
    lage_innen = {}                 # Innenpunkt -> (vor, Ecke, nach)

    def sp(v, w):
        """Stuetzpunkt auf der Kante v-w nahe v."""
        k = (v, w)
        i = auf.get(k)
        if i is None:
            d = P[w] - P[v]
            L = float(np.linalg.norm(d))
            t = min(breite, anteil * L) / L if L > 0 else 0.0
            i = len(P)
            P.append(P[v] + t * d)
            auf[k] = i
            lage[i] = (v, w, t)
        return i
    # Ecken der harten Kanten (drei und mehr, oder zwei mit Knick): Dort
    # laeuft die Stuetzkante der einen Kante ueber die andere hinweg in die
    # Nachbarflaeche -- sie bekommt im Abstand `breite` einen Punkt (am
    # Wuerfel ergibt das je Seite 3 x 3 Quads, wie von Hand).
    an_h: Dict[int, list] = {}
    for a, b in hart:
        an_h.setdefault(a, []).append(b)
        an_h.setdefault(b, []).append(a)
    vorgabe = ecke
    ecke = set()
    for c, ws in an_h.items():
        if vorgabe is not None:
            if c in vorgabe:
                ecke.add(c)
            continue
        if len(ws) >= 3:
            ecke.add(c)
        elif len(ws) == 2 and (knick is None or c in knick):
            # GEMESSEN (12.10.2026, Zylinder R10, grobe Kreise 8 Segmente):
            # nur nach dem Winkel war jeder Punkt des Achtecks eine Ecke --
            # Stuetzkanten quer ueber den Mantel, 24 N-Gons, Mantel R 9,10
            # bis 10,18.
            u = P[ws[0]] - P[c]
            w = P[ws[1]] - P[c]
            cos = float(u @ w) / max(float(np.linalg.norm(u) * np.linalg.norm(w)),
                                      1e-30)
            if cos > -math.cos(math.radians(STUETZ_KNICK)):
                ecke.add(c)
    teil: Dict[Tuple[int, int], list] = {}       # harte Kante -> Punkte a..b
    for a, b in sorted(hart):
        folge = [a]
        if a in ecke:
            folge.append(sp(a, b))
        if b in ecke:
            folge.append(sp(b, a))
        folge.append(b)
        teil[(a, b)] = folge
    if any(len(f) > 2 for f in teil.values()):
        polys2 = []
        for poly in polys:
            n = len(poly)
            out = []
            for i in range(n):
                a, b = poly[i], poly[(i + 1) % n]
                out.append(a)
                f = teil.get((a, b))
                if f is not None:
                    out.extend(f[1:-1])
                else:
                    f = teil.get((b, a))
                    if f is not None:
                        out.extend(reversed(f[1:-1]))
            polys2.append(out)
        polys = polys2
        hart = {_kante(f[k], f[k + 1]) for f in teil.values()
                for k in range(len(f) - 1)}
    hv = {v for e in hart for v in e}
    # Teilpunkt -> Ecke, neben der er liegt
    ecke_von = {}
    for (a, b), f in teil.items():
        if a in ecke and len(f) > 2:
            ecke_von[f[1]] = a
        if b in ecke and len(f) > 2:
            ecke_von[f[-2]] = b
    innen = []
    neu = []
    zahl = {"streifen": 0, "ecken": 0, "innen": 0, "ngons_dazu": 0,
            "hartecken": len(ecke), "_ecke": set(ecke), "_auf": lage,
            "_innen": lage_innen, "_hart": set(hart)}
    sektor = _sektoren(polys, hart, ecke) if STUETZ_SEKTOR else {}
    sektor_q: Dict[int, int] = {}            # Sektor -> Stuetzpunkt q

    def ebene(poly):
        N = np.zeros(3)
        for i in range(len(poly)):
            N += np.cross(P[poly[i]], P[poly[(i + 1) % len(poly)]])
        return N / max(np.linalg.norm(N), 1e-30)

    def versatz(N, c, vor, nach, grenze=None):
        """Punkt im Abstand `breite` von den Kanten vor-c und c-nach."""
        t1 = P[c] - P[vor]
        t2 = P[nach] - P[c]
        L1, L2 = float(np.linalg.norm(t1)), float(np.linalg.norm(t2))
        n1 = np.cross(N, t1 / max(L1, 1e-30))
        n2 = np.cross(N, t2 / max(L2, 1e-30))
        lmin = min(L1, L2) if grenze is None else min(L1, L2, grenze)
        d = min(breite, anteil * lmin)
        k = 1.0 + float(n1 @ n2)
        r = (n1 + n2) / k if k > 0.2 else (n1 + n2) / max(
            float(np.linalg.norm(n1 + n2)), 1e-30)
        q = P[c] + d * r
        lq = float(np.linalg.norm(q - P[c]))
        if lq > 1.5 * anteil * lmin:
            q = P[c] + (q - P[c]) * (1.5 * anteil * lmin / lq)
        P.append(q)
        innen.append(len(P) - 1)
        lage_innen[len(P) - 1] = (vor, c, nach)
        return len(P) - 1

    for k_poly, poly in enumerate(polys):
        vorher = len(neu)
        n = len(poly)
        h = [_kante(poly[i], poly[(i + 1) % n]) in hart for i in range(n)]
        N = ebene(poly) if any(h) else None
        inn = [None] * n
        # 0. Punkte mit gemeinsamem Stuetzpunkt ihres Sektors (ab 1.48.2)
        mit_q = set()
        for i in range(n):
            sk = sektor.get((poly[i], k_poly))
            if sk is None:
                continue
            q = sektor_q.get(sk[0])
            if q is None:
                c_, vor_, nach_, fs_, grenze_ = sk[1:]
                Ns = np.zeros(3)
                for f_ in fs_:
                    Ns += ebene(polys[f_])
                Ns = Ns / max(float(np.linalg.norm(Ns)), 1e-30)
                q = versatz(Ns, c_, vor_, nach_, grenze=grenze_(P))
                sektor_q[sk[0]] = q
                zahl["sektoren"] = zahl.get("sektoren", 0) + 1
            inn[i] = q
            mit_q.add(poly[i])
        # 1. Ecken (beide Kanten hart, Punkt ist eine Hartecke)
        for i in range(n):
            c = poly[i]
            if h[i - 1] and h[i] and c in ecke:
                inn[i] = versatz(N, c, poly[i - 1], poly[(i + 1) % n])
                zahl["ecken"] += 1
        # 2. uebrige Punkte; Punkte auf einer harten Kante, deren beide
        # Polygonkanten hier weich sind, werden abgeschnitten (Dreieck an der
        # Ecke) -- sonst saehe der Punkt beim Unterteilen den ganzen Rest des
        # Polygons, und die Flaeche wuerde dort eingezogen (gemessen an
        # as1_pe_203: 1,9 mm an einer Wand neben einer grossen Ebene).
        schnitt = []
        kandidaten = []
        # erst die Punkte mit hoechstens einer harten Kante, dann die mit
        # zweien (ab 1.53: deren Regel braucht die Nachbarn, STUETZ_ECKDREIECK)
        for durchgang in (0, 1):
            for i in range(n):
                if inn[i] is not None:
                    continue
                c, vor, nach = poly[i], poly[i - 1], poly[(i + 1) % n]
                if (h[i - 1] and h[i]) != (durchgang == 1):
                    continue
                if h[i - 1] and h[i]:
                    e = ecke_von.get(c)
                    if e == vor and inn[i - 1] is not None and vor in ecke \
                            and h[i - 2]:
                        inn[i] = inn[i - 1]
                    elif e == nach and inn[(i + 1) % n] is not None \
                            and nach in ecke and h[(i + 1) % n]:
                        inn[i] = inn[(i + 1) % n]
                    elif STUETZ_ECKDREIECK and e == vor and vor in ecke \
                            and not h[i - 2] and inn[i - 1] is not None:
                        # Ab 1.53: Teilpunkt neben einer Ecke, an der dieses
                        # Polygon nur EINE harte Kante hat -- vielleicht ein
                        # Dreieck an der Ecke statt eines eigenen Innenpunkts
                        # (entschieden unten, wenn der Rest feststeht)
                        inn[i] = ("?", i)
                        kandidaten.append((i, (i - 1) % n))
                    elif STUETZ_ECKDREIECK and e == nach and nach in ecke \
                            and not h[(i + 1) % n] and inn[(i + 1) % n] is not None:
                        inn[i] = ("?", i)
                        kandidaten.append((i, (i + 1) % n))
                    else:
                        inn[i] = versatz(N, c, vor, nach)
                        zahl["innen"] += 1
                elif h[i]:
                    inn[i] = sp(c, vor)
                elif h[i - 1]:
                    inn[i] = sp(c, nach)
                elif c in hv:
                    schnitt.append([sp(c, vor), c, sp(c, nach)])
                    schnitt_von = (vor, c, nach)
                else:
                    inn[i] = c
        if kandidaten:
            # Ab 1.53 (STUETZ_ECKDREIECK): Wird der Rest des Polygons
            # ungerade (Fuenfeck, Siebeneck), nimmt EIN Teilpunkt neben einer
            # Ecke den Stuetzpunkt der Ecke -- dort liegt dann ein kleines
            # Dreieck im Streifen, der Rest wird gerade. Sonst bekommen alle
            # ihren eigenen Innenpunkt (wie bis 1.52). GEMESSEN (Kundenmodell, 14
            # Prototypen, 12.10.2026): das Dreieck immer statt nur bei
            # ungeradem Rest -- N-Gons 2 749 -> 158, aber Dreiecke 2 569 ->
            # 7 659 (an Polygonen mit zwei Teilpunkten wurde aus einem
            # Sechseck, das sich in Quads teilen laesst, zwei Dreiecke).
            rest_ = []
            for i in range(n):
                if inn[i] is not None:
                    rest_.append(inn[i])
                if h[i]:
                    continue
                a_, b_ = poly[i], poly[(i + 1) % n]
                j = (i + 1) % n
                if a_ in hv and a_ not in mit_q:
                    x = sp(a_, b_)
                    if x != inn[i] and x != inn[j]:
                        rest_.append(x)
                if b_ in hv and b_ not in mit_q:
                    x = sp(b_, a_)
                    if x != inn[i] and x != inn[j]:
                        rest_.append(x)
            sauber_ = [x for k_, x in enumerate(rest_) if x != rest_[k_ - 1]]
            drei_ = ECKQUADS and len(schnitt) == 1
            nimm = (not drei_ and len(sauber_) >= 5 and len(sauber_) % 2 == 1)
            for i, j in kandidaten:
                c, vor, nach = poly[i], poly[i - 1], poly[(i + 1) % n]
                if nimm:
                    inn[i] = inn[j]
                    zahl["eckdreieck"] = zahl.get("eckdreieck", 0) + 1
                    nimm = False
                else:
                    inn[i] = versatz(N, c, vor, nach)
                    zahl["innen"] += 1
        # 3. Streifen je harter Kante; Dreiecke mit gleichem Innenpunkt
        # (rund um eine Ecke) werden ein Polygon [y, c, x, Q]
        stuecke = []
        for i in range(n):
            if not h[i]:
                continue
            j = (i + 1) % n
            if inn[i] == inn[j]:
                stuecke.append([poly[i], poly[j], inn[i]])
            else:
                stuecke.append([poly[i], poly[j], inn[j], inn[i]])
        if stuecke:
            fertig = []
            k = 0
            while k < len(stuecke):
                st = stuecke[k]
                if len(st) == 3:
                    kette = list(st[:2])
                    q = st[2]
                    while k + 1 < len(stuecke) and len(stuecke[k + 1]) == 3 \
                            and stuecke[k + 1][2] == q \
                            and stuecke[k + 1][0] == kette[-1]:
                        k += 1
                        kette.append(stuecke[k][1])
                    fertig.append(kette + [q])
                else:
                    fertig.append(st)
                k += 1
            if len(fertig) > 1 and fertig[0][-1] == fertig[-1][-1] \
                    and len(stuecke[0]) == 3 and len(stuecke[-1]) == 3 \
                    and fertig[-1][-2] == fertig[0][0]:
                erst = fertig.pop(0)
                letzt = fertig.pop()
                fertig.append(letzt[:-1] + erst[1:])
            for st in fertig:
                neu.append(st)
                zahl["streifen"] += 1
        # Ein Schnitt, Rest ein Fuenfeck (Quad ohne oder mit einer harten
        # Kante): statt Dreieck + Fuenfeck drei Quads um einen Innenpunkt q
        # nahe der Ecke -- die Stuetzkante laeuft durch q (ab 1.48.0 d).
        drei_quads = False
        if ECKQUADS and len(schnitt) == 1:
            drei_quads = True
        else:
            for tri in schnitt:
                neu.append(tri)
                zahl["ecken_dreieck"] = zahl.get("ecken_dreieck", 0) + 1
        # 4. der Rest: Innenpunkte und die Stuetzpunkte auf weichen Kanten
        rest = []
        for i in range(n):
            if inn[i] is not None:
                rest.append(inn[i])
            if h[i]:
                continue
            a_, b_ = poly[i], poly[(i + 1) % n]
            j = (i + 1) % n
            if a_ in hv and a_ not in mit_q:
                x = sp(a_, b_)
                if x != inn[i] and x != inn[j]:
                    rest.append(x)
            if b_ in hv and b_ not in mit_q:
                x = sp(b_, a_)
                if x != inn[i] and x != inn[j]:
                    rest.append(x)
        sauber = [x for k_, x in enumerate(rest) if x != rest[k_ - 1]]
        if drei_quads:
            y_, c_, x_ = schnitt[0]
            j = sauber.index(y_) if y_ in sauber else -1
            if len(sauber) == 5 and j >= 0 and sauber[(j + 1) % 5] == x_:
                vor_, _c, nach_ = schnitt_von
                q = versatz(ebene(poly), c_, vor_, nach_)
                # W = [q, x, w2, w3, w4, y]: Quads [y, c, x, q], [q, x, w2,
                # w3], [q, w3, w4, y] -- Umlauf wie das Polygon
                w = [sauber[(j + 1 + k_) % 5] for k_ in range(5)]   # x .. y
                neu.extend([[y_, c_, x_, q], [q, w[0], w[1], w[2]],
                            [q, w[2], w[3], w[4]]])
                zahl["ecken_quads"] = zahl.get("ecken_quads", 0) + 1
                sauber = []
            else:
                neu.append(schnitt[0])
                zahl["ecken_dreieck"] = zahl.get("ecken_dreieck", 0) + 1
        if len(sauber) > n and not any(h) and not schnitt:
            zahl["ngons_dazu"] += 1
        if len(sauber) >= 3:
            neu.append(sauber)
        if eltern is not None:
            eltern.extend([k_poly] * (len(neu) - vorher))
    zahl["punkte_neu"] = len(P) - len(punkte)
    return (np.array(P), neu, set(auf.values()) | set(innen), hv, zahl)


#: Ab 1.55: gestufte Stuetzschleifen -- zwei Edge Loops neben jeder harten
#: Kante statt einer, die innere im Abstand der Breite, die aeussere
#: STUETZ_FAKTOR mal so weit weg (wie im Profi-Automodell: 0,34 und 0,57 mm,
#: siehe claude/qk_cad_analyse_profi_auto.md). Gebaut in zwei Durchgaengen:
#: erst die aeussere Schleife (`stuetzkanten` mit Faktor x Breite), dann die
#: innere in den Streifen im Abstand der Breite (`_stuetz_innen`).
#: Ein zweiter Lauf von `stuetzkanten` in den Streifen ging nicht: an
#: Ecken lag der neue Eckpunkt ausserhalb des alten (Wuerfel: Schleifen
#: gekreuzt). 1 = eine Schleife wie bis 1.54 (Menue "Support Loops"),
#: 2 = gestuft ("Support Loops, Stepped (2)").
STUETZ_STUFEN = 1
STUETZ_FAKTOR = 1.7


def _stuetz_innen(punkte, polys, hart, breite, t_max=0.75, eltern=None):
    """Zweite (innere) Stuetzschleife in die Streifen der ersten legen
    (STUETZ_STUFEN 2): Jede Sprosse -- Kante von einem Punkt auf einer
    harten Kante (h) zu einem Punkt, der nicht darauf liegt (l) -- bekommt
    einen Punkt bei h + t (l - h), im Abstand `breite` von h (hoechstens
    `t_max` der Sprosse: wurde die aeussere Schleife gekuerzt, bleibt die
    innere trotzdem bei der Breite, solange Platz ist). Polygone mit
    solchen Kanten werden geteilt:

    * Streifen [h0, h1, l0, l1] -> zwei Quads (wie von Hand eine Schleife
      einziehen);
    * Faecher [h0 .. hk, q] (Ecken, gemeinsamer Stuetzpunkt) -> je harter
      Kante ein Quad [hi, hi+1, mi+1, mi] und der Rest [m0 .. mk, q], mit
      mi = hi + t (q - hi);
    * Polygone, die die harte Kante nur in einem Punkt c beruehren
      [c, l0, l1, l2] -> drei Quads um c + t (l1 - c);
    * sonst bekommt das Polygon die neuen Punkte als Ecken (kein Riss).

    Keine Ecke wird verschoben, harte Kanten werden nicht geteilt: die
    innere Schleife biegt in jeder Flaeche fuer sich um die Ecke. Rueckgabe
    wie `stuetzkanten`; alle neuen Punkte stehen in "_auf" (Punkt -> (v, w,
    t) auf der Strecke v-w, fuer step2.uv)."""
    import numpy as np
    P = [np.asarray(q, float) for q in punkte]
    hv = {v for e in hart for v in e}
    auf: Dict[Tuple[int, int], int] = {}
    lage: Dict[int, tuple] = {}

    def anteil(h, l):
        L = float(np.linalg.norm(P[l] - P[h]))
        return min(breite / L, t_max) if L > 0 else 0.0

    def punkt(h, l, t=None):
        k = (h, l)
        i = auf.get(k)
        if i is None:
            t = anteil(h, l) if t is None else t
            i = len(P)
            P.append(P[h] + t * (P[l] - P[h]))
            auf[k] = i
            lage[i] = (h, l, t)
        return i
    neu: List[list] = []
    zahl = {"streifen": 0, "faecher": 0, "eckquads": 0, "ngons_dazu": 0}
    for k_poly, poly in enumerate(polys):
        vorher = len(neu)
        n = len(poly)
        H = [v in hv for v in poly]
        if not any(H) or all(H):
            neu.append(list(poly))
            if eltern is not None:
                eltern.append(k_poly)
            continue
        # zusammenhaengende Laeufe von Punkten auf harten Kanten
        starts = [i for i in range(n) if H[i] and not H[i - 1]]
        fertig = False
        if len(starts) == 1:
            i0 = starts[0]
            rot = [poly[(i0 + j) % n] for j in range(n)]
            hk = sum(1 for v in rot if v in hv)
            Hs, Ls = rot[:hk], rot[hk:]
            # die harten Punkte muessen durch harte Kanten verbunden sein
            kette = all(_kante(Hs[j], Hs[j + 1]) in hart for j in range(hk - 1))
            if kette and hk >= 2 and len(Ls) == 2:
                r1, r0 = punkt(Hs[-1], Ls[0]), punkt(Hs[0], Ls[-1])
                if hk == 2:
                    neu.append([Hs[0], Hs[1], r1, r0])
                    neu.append([r0, r1, Ls[0], Ls[1]])
                    zahl["streifen"] += 1
                    fertig = True
            elif kette and hk >= 2 and len(Ls) == 1:
                q = Ls[0]
                # innere Faecherpunkte mit dem Anteil der Randsprossen (die
                # Diagonale zur Ecke ist laenger -- gleicher Anteil haelt
                # die Schleife parallel)
                t_ = 0.5 * (anteil(Hs[0], q) + anteil(Hs[-1], q))
                m = [punkt(h, q, None if j in (0, hk - 1) else t_)
                     for j, h in enumerate(Hs)]
                for j in range(hk - 1):
                    neu.append([Hs[j], Hs[j + 1], m[j + 1], m[j]])
                neu.append(m + [q])
                zahl["faecher"] += 1
                fertig = True
            elif hk == 1 and len(Ls) == 3:
                c = Hs[0]
                l0, l1, l2 = Ls
                rx, ry = punkt(c, l0), punkt(c, l2)
                z = punkt(c, l1, 0.5 * (anteil(c, l0) + anteil(c, l2)))
                neu.extend([[c, rx, z, ry], [rx, l0, l1, z], [ry, z, l1, l2]])
                zahl["eckquads"] += 1
                fertig = True
            elif hk == 1 and len(Ls) == 2:
                c = Hs[0]
                r0, r1 = punkt(c, Ls[0]), punkt(c, Ls[1])
                neu.extend([[c, r0, r1], [r0, Ls[0], Ls[1], r1]])
                fertig = True
        if not fertig:
            # Rueckfall: Sprossenpunkte als Ecken einfuegen
            out = []
            for j in range(n):
                a_, b_ = poly[j], poly[(j + 1) % n]
                out.append(a_)
                if (a_ in hv) != (b_ in hv):
                    out.append(punkt(a_, b_) if a_ in hv else punkt(b_, a_))
            neu.append(out)
            zahl["ngons_dazu"] += 1
        if eltern is not None:
            eltern.extend([k_poly] * (len(neu) - vorher))
    zahl.update({"_ecke": set(), "_auf": lage, "_innen": {}, "_hart": set(hart),
                 "punkte_neu": len(P) - len(punkte)})
    return np.array(P), neu, set(lage), hv, zahl


def _stuetz_bauen(P, F, hart, breite, knick=None, ecken=None):
    """`stuetzkanten` in STUETZ_STUFEN Durchgaengen (aussen zuerst).

    `ecken`: None (Ecken nach `knick` bestimmen) oder je Durchgang die
    Ecken aus dem Bau auf der CAD-Lage (damit Start und Ziel gleich gebaut
    werden). Rueckgabe (Punkte, Polygone, Eltern ins Ausgangsnetz, Stufen,
    letzte Kennzahlen, Punkte auf harten Kanten, Ecken je Durchgang, Eltern
    je Durchgang, feste Polygone). Eine Stufe: {"polys", "eltern", "auf",
    "innen", "punkte"} wie `herkunft`."""
    import numpy as np
    breiten = ([breite * STUETZ_FAKTOR, breite] if STUETZ_STUFEN >= 2
               else [breite])
    stufen, ecken_out, eltern_je = [], [], []
    Pc, Fc, hc = np.array(P, float), [list(f) for f in F], set(hart)
    eltern_ges = list(range(len(Fc)))
    fest_alt = set()
    zahl = hv = None
    zahl_ges: Dict[str, object] = {}
    for k, b in enumerate(breiten):
        el: List[int] = []
        if ecken is not None:
            eck = ecken[k]
        else:
            eck = None if k == 0 else zahl["_ecke"]
        if k == 0:
            Pn, Fn, _neu, hv, zahl = stuetzkanten(
                Pc, Fc, hc, b, eltern=el, ecke=eck, knick=knick)
        else:
            # innere Schleife in die Streifen der aeusseren (1 / Faktor)
            Pn, Fn, _neu, hv, zahl = _stuetz_innen(Pc, Fc, hc, b, eltern=el)
            zahl["_ecke"] = set(ecken_out[0])
        stufen.append({"polys": Fc, "eltern": el, "auf": zahl["_auf"],
                       "innen": zahl["_innen"], "punkte": Pn})
        ecken_out.append(set(zahl["_ecke"]))
        eltern_je.append(el)
        # feste Polygone: an einer harten Kante oder Kind eines festen
        # Polygons der Stufe davor (der aeussere Streifen bleibt Streifen)
        h2 = zahl["_hart"]
        fest_neu = {i for i, f in enumerate(Fn)
                    if el[i] in fest_alt or any(
                        _kante(f[j], f[(j + 1) % len(f)]) in h2
                        for j in range(len(f)))}
        fest_alt = fest_neu
        eltern_ges = [eltern_ges[e] for e in el]
        for key, v in zahl.items():
            if key.startswith("_"):
                continue
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                zahl_ges[key] = zahl_ges.get(key, 0) + v
        Pc, Fc, hc = Pn, Fn, set(h2)
    zahl = dict(zahl)
    zahl.update(zahl_ges)
    zahl["stufen"] = len(breiten)
    return Pc, Fc, eltern_ges, stufen, zahl, hv, ecken_out, eltern_je, fest_alt


#: Ab 1.53: N-Gons und Dreiecke des Netzes mit Stuetzkanten paaren und
#: teilen (`step2.paaren`), nur innerhalb einer CAD-Flaeche, die Streifen an
#: den harten Kanten bleiben. GEMESSEN (Kundenteil Kundenmodell, 14 Prototypen,
#: 12.10.2026): N-Gons 2 749 -> 1 201, Dreiecke 2 569 -> 2 186, Polygone
#: 73 167 -> 74 503; zusammen mit STUETZ_ECKDREIECK N-Gons 170 (Flaeche
#: 10 984 -> 605 mm2), freie Dreiecke 804 -> 763, die uebrigen Dreiecke
#: liegen 0,2 mm klein im Streifen (1 765 -> 2 676).
STUETZ_PAAREN = True


def _paaren_stuetz(Pz, F2, eltern, zahl, gruppen, fest=None):
    """N-Gons und Dreiecke nach den Stuetzkanten paaren (STUETZ_PAAREN).
    Rueckgabe (Polygone, Eltern je Polygon, alle Eltern je Polygon,
    Kennzahlen) -- Eltern sind die Polygone vor den Stuetzkanten. `fest`
    (ab 1.55): Polygone, die bleiben; sonst die an harten Kanten."""
    from . import paaren as _pa
    hart2 = zahl["_hart"]
    if fest is None:
        fest = {i for i, f in enumerate(F2)
                if any(_kante(f[k], f[(k + 1) % len(f)]) in hart2
                       for k in range(len(f)))}
    gruppe = None
    if gruppen is not None and len(gruppen) > max(eltern or [0]):
        gruppe = [gruppen[e] for e in eltern]
    F3, quellen, kz = _pa.aufraeumen(Pz, F2, gruppe, fest)
    el_alle = []
    for q in quellen:
        seen = []
        for j in q:
            if eltern[j] not in seen:
                seen.append(eltern[j])
        el_alle.append(seen)
    return F3, [e[0] for e in el_alle], el_alle, kz


def kontrollnetz_stuetz(punkte, polys, harte_kanten, breite,
                        runden=RUNDEN, herkunft=None, ecken=None,
                        gruppen=None):
    """Wie `kontrollnetz`, aber mit Stuetzkanten statt scharfer Kanten.

    1. Das Netz mit scharfen Kanten zurueckrechnen (`kontrollnetz`): Die
       Punkte auf den harten Kanten ruecken so, dass die Kantenkurven auf
       der CAD-Form liegen (am Zylinder nach aussen).
    2. Die Stuetzkanten setzen -- einmal auf dieses Netz (Start), einmal auf
       das Netz mit den Punkten auf der CAD-Form (Ziel; gleiche Topologie).
    3. Noch einmal zurueckrechnen, vom Start zum Ziel, quer zur Flaeche; die
       Punkte auf den harten Kanten bleiben dabei fest (sie tragen die
       Rundung -- zurueckgerechnet wuerden sie die Kante wieder scharf
       ziehen).

    GEMESSEN (11.10.2026, lod1, weit weg von den Kanten, max): nur Schritt
    1+2 -- Ebenen neben Knicken aus der Ebene geruckt (Lochscheibe: 0,57 mm); nur
    2+3 ohne 1 -- Zylinder zwischen den Stuetzringen eingezogen (0,024 mm,
    as1_pe_203 0,105 mm). Rueckgabe (Punkte, Polygone als Listen ab 0,
    Kennzahlen).

    `herkunft` (dict, ab 1.48 fuer UVs und Parts): bekommt "eltern" (je
    neuem Polygon das alte), "auf" (neuer Punkt -> (v, w, t) auf der Kante
    v-w), "innen" (Innenpunkt -> (vor, Ecke, nach)) und "punkte" (Lage auf
    der CAD-Form, in der gebaut wurde); ab 1.53 auch "eltern_alle" (je
    neuem Polygon alle alten, aus denen es nach dem Paaren besteht).

    `gruppen` (ab 1.53): je altem Polygon eine Gruppe (die CAD-Flaeche,
    weld: stats["poly_face"]); gepaart wird nur innerhalb einer Gruppe
    (STUETZ_PAAREN). Ohne Gruppen gilt das ganze Netz als eine."""
    import numpy as np
    F = [[(e[0] if isinstance(e, (tuple, list)) else e) - 1 for e in p]
         for p in polys]
    hart = {_kante(a - 1, b - 1) for a, b in harte_kanten}
    # `ecken` (ab 1.48.2): Knickecken aus step2.weld (ab 1) -- wie im Modus
    # mit scharfen Kanten; ohne sie bleibt es bei der Ecke nach dem Winkel.
    knick = None if ecken is None else {int(v) - 1 for v in ecken}
    Pc, _sch, _eck, info0 = kontrollnetz(punkte, polys, harte_kanten,
                                         ecken=ecken or (), runden=runden)
    # Topologie aus der CAD-Lage (Ziel), dieselbe dann fuer den Start; ab
    # 1.55 in STUETZ_STUFEN Durchgaengen (`_stuetz_bauen`)
    Pz, F2, _el_ges, stufen, zahl, _h2, eck_je, eltern_je, fest = _stuetz_bauen(
        punkte, F, hart, breite, knick=knick)
    Ps, F1, _e1, _st1, _z1, hv, _ek1, _ej1, _f1 = _stuetz_bauen(
        Pc, F, hart, breite, ecken=eck_je)
    eltern = eltern_je[-1]                 # in die Stufe davor
    el_alle = [[e] for e in eltern]
    kz_paaren = None
    if STUETZ_PAAREN and F2 == F1:
        # Ab 1.53: auf der CAD-Lage (Ziel) paaren, dieselben Polygone dann
        # fuer den Start (gleiche Punkte, nur andere Polygone). Gruppen der
        # Stufe davor; mit zwei Stufen bleiben beide Streifen fest.
        try:
            gr = gruppen
            if gruppen is not None and len(stufen) > 1:
                g1 = [gruppen[e] for e in eltern_je[0]]
                gr = g1
            F3, el3, el_alle3, kz_paaren = _paaren_stuetz(
                Pz, F2, eltern, zahl, gr,
                fest=fest if len(stufen) > 1 else None)
            F2 = F1 = F3
            eltern, el_alle = el3, el_alle3
        except Exception as exc:                   # Rueckfall: ungepaart
            kz_paaren = {"fehler": ("%s: %s" % (type(exc).__name__, exc))[:200]}
    stufen[-1]["eltern"] = eltern
    stufen[-1]["eltern_alle"] = el_alle
    if herkunft is not None:
        if len(stufen) == 1:
            herkunft.update(stufen[0])
        else:
            herkunft["stufen"] = stufen
    kante, _an, _nb = _topologie(F1)
    info = {"edge_mode": "support", "support_width": breite,
            "support_loops": len(stufen),
            "hard_edges": len(hart), "creases": 0, "open_edges":
            sum(1 for e, fs in kante.items() if len(fs) != 2),
            "polygons_before": len(F), "polygons": len(F1), "fitted": False,
            "crease_fit": bool(info0.get("fitted"))}
    info.update({k: v for k, v in zahl.items() if not k.startswith("_")})
    if kz_paaren is not None:
        info["paaren"] = kz_paaren
    try:
        if F2 != F1:
            raise ValueError("Stuetzkanten nicht gleich gebaut")
        P, reste = anpassen(Ps, F1, set(), runden=runden, ziel=Pz,
                            fest=set(hv))
        info["rounds"] = len(reste)
        info["rest_start"] = round(reste[0], 6) if reste else 0.0
        info["rest_end"] = round(reste[-1], 6) if reste else 0.0
        if not np.isfinite(P).all():
            raise ValueError("Punkte nicht endlich")
        if len(reste) > 1 and reste[-1] > reste[0]:
            raise ValueError("Rest waechst (%.4g -> %.4g)"
                             % (reste[0], reste[-1]))
        d = np.linalg.norm(P - Pz, axis=1)
        info["shift_max"] = round(float(d.max()), 6) if len(d) else 0.0
        info["fitted"] = True
    except Exception as exc:
        P = Ps
        info["fit_error"] = ("%s: %s" % (type(exc).__name__, exc))[:200]
    return [tuple(map(float, q)) for q in P], F1, info
