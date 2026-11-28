"""
step0.dedup -- Duplikaterkennung und Transformationsschaetzung.

Findet Teile, die geometrisch identisch sind, aber im STEP NICHT als Instanzen
angelegt wurden ("explodierter" Export, Transformation in die Koordinaten
eingebacken). Arbeitet rein auf den Merkmalen aus step0.geometry, also ohne
CAD-Kernel und ohne Rueckgriff auf Bauteilnamen.

Ablauf
------
1. Vorgruppierung ueber billige Schluessel (Flaechenzahl, Vertexzahl,
   Kantenzahl, mittlerer Radius) -- reduziert den Vergleich von O(n^2) auf
   wenige Kandidaten je Gruppe.
2. Feinpruefung ueber das sortierte Abstandsspektrum mit Toleranz.
3. Transformationsschaetzung Prototyp -> Instanz:
     a) Grobausrichtung ueber die Hauptachsen. Bei symmetrischen Teilen ist
        das Achsenvorzeichen mehrdeutig, deshalb werden alle zulaessigen
        Vorzeichenkombinationen getestet (4 rechtshaendige, optional 4
        gespiegelte) und die mit dem kleinsten Restfehler gewaehlt.
     b) Feinausrichtung per Kabsch-Algorithmus auf einer ueber die
        Grobausrichtung gefundenen Punktkorrespondenz.
4. Restfehler in mm dient als Konfidenzmass: 0 = sichere Instanz,
   > tol_confirm = nur aehnlich (dem Anwender zur Pruefung vorlegen).

Spiegelbilder (linke/rechte Ausfuehrung) haben identische Invarianten. Sie
werden erkannt (Determinante -1) und als `mirrored` markiert, statt sie
faelschlich als Instanz desselben Prototyps auszugeben.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product as iproduct
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .geometry import PartGeometry

try:                                       # optional, beschleunigt Korrespondenz
    from scipy.spatial import cKDTree      # type: ignore
    _HAVE_KD = True
except Exception:                          # pragma: no cover
    _HAVE_KD = False


@dataclass
class Fit:
    """Ergebnis einer Transformationsschaetzung Prototyp -> Instanz."""
    R: np.ndarray                 # 3x3 Rotation (lokal -> Welt)
    t: np.ndarray                 # 3 Translation
    rms: float                    # mittlerer Restfehler [mm]
    max_err: float                # groesster Restfehler [mm]
    mirrored: bool = False
    angle_deg: float = 0.0

    @property
    def matrix(self) -> np.ndarray:
        return np.hstack([self.R, self.t.reshape(3, 1)])


@dataclass
class ProtoGroup:
    """Eine Gruppe geometrisch identischer Teile."""
    index: int
    prototype: PartGeometry
    members: List[PartGeometry]
    fits: List[Fit]
    #: Index der Gruppe, zu der dieser Prototyp spiegelbildlich ist.
    #: Gesetzt bei linker/rechter Ausfuehrung desselben Teils. Die nachgelagerte
    #: Stufe kann daraus entweder das vorhandene Mesh spiegeln (Normalen
    #: invertieren!) oder das Teil separat vermeshen -- ohne diesen Verweis
    #: waere die Verwandtschaft nach dem Gruppieren verloren.
    mirror_of: Optional[int] = None

    @property
    def count(self) -> int:
        return len(self.members)

    @property
    def worst_error(self) -> float:
        return max((f.max_err for f in self.fits), default=0.0)


# ------------------------------------------------------------------ Matching

def _kabsch(P: np.ndarray, Q: np.ndarray, allow_mirror: bool = False
            ) -> Tuple[np.ndarray, bool]:
    """Optimale Rotation, die P auf Q abbildet (beide bereits zentriert)."""
    H = P.T @ Q
    U, _S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    mirrored = False
    if d < 0 and not allow_mirror:
        D = np.diag([1.0, 1.0, -1.0])
        R = Vt.T @ D @ U.T
    else:
        R = Vt.T @ U.T
        mirrored = d < 0
    return R, mirrored


def _blocked_nearest(P: np.ndarray, Q: np.ndarray,
                     qq: Optional[np.ndarray] = None) -> np.ndarray:
    """Exakte Zuordnung ueber ||p||^2 + ||q||^2 - 2 p.q, blockweise.

    Immer richtig, aber O(len(P) * len(Q)). Dient als Rueckfallebene und
    als Referenz fuer die Tests.
    """
    if qq is None:
        qq = (Q * Q).sum(axis=1)
    idx = np.empty(len(P), dtype=np.int64)
    BLOCK = max(1, (8 << 20) // max(len(Q), 1))
    for s in range(0, len(P), BLOCK):
        Pb = P[s:s + BLOCK]
        D = (Pb * Pb).sum(axis=1)[:, None] + qq[None, :] - 2.0 * (Pb @ Q.T)
        idx[s:s + BLOCK] = D.argmin(axis=1)
    return idx


#: Ab dieser Belegung je Zelle lohnt das Gitter nicht mehr.
_MAX_OCCUPANCY = 64


def _grid_nearest(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Exakte Naechste-Nachbar-Zuordnung ohne scipy.

    Ersetzt `scipy.spatial.cKDTree` -- die EINZIGE Stelle, an der step0
    scipy brauchte. Eine scipy-Binaerkopie neben numpy zu legen waere
    moeglich, kostet aber rund 130 MB im Kit fuer genau eine Klasse und
    muss zu Python-Version, Architektur UND numpy-ABI passen. Diese
    Fassung ist ein paar Dutzend Zeilen und laeuft ueberall, wo numpy
    laeuft.

    Verfahren: Q in ein gleichmaessiges Gitter der Kantenlaenge h
    einsortieren, je P-Punkt die 27 Nachbarzellen absuchen.

    Exaktheit: Liegt der beste gefundene Abstand unter h, ist er
    beweisbar der kleinste ueberhaupt -- jeder Punkt ausserhalb des
    3x3x3-Blocks ist in mindestens einer Achse eine volle Zellbreite
    entfernt, also mindestens h weit weg. Fuer alle uebrigen Punkte
    (und bei stark verklumpten Wolken) wird exakt nachgerechnet. Das
    Ergebnis ist damit identisch zu einer vollstaendigen Suche, nicht
    nur naeherungsweise.
    """
    n_q = len(Q)
    if n_q == 0:
        return np.zeros(len(P), dtype=np.int64)
    if n_q <= 64:                                  # zu klein fuers Gitter
        return _blocked_nearest(P, Q)

    lo = Q.min(axis=0)
    ext = Q.max(axis=0) - lo
    span = float(ext.max())
    if span <= 0.0:                                # alle Q-Punkte identisch
        return np.zeros(len(P), dtype=np.int64)

    # Zellbreite aus der WIRKSAMEN Dimension: flache Bleche (planar) und
    # Kanten (kollinear) sind hier der Normalfall, nicht die Ausnahme.
    # Wuerde man stur die dritte Wurzel des Volumens nehmen, entstuenden
    # dort wenige, hoffnungslos ueberfuellte Zellen.
    active = ext > span * 1e-12
    d_eff = max(int(active.sum()), 1)
    volume = float(np.prod(ext[active])) if active.any() else span
    h = (volume / n_q) ** (1.0 / d_eff)
    h = max(h, span / 2 ** 20, 1e-30)              # gegen Index-Ueberlauf

    dims = np.maximum((ext / h).astype(np.int64) + 1, 1)
    strides = np.array([1, dims[0], dims[0] * dims[1]], dtype=np.int64)

    def cell_of(points: np.ndarray) -> np.ndarray:
        c = ((points - lo) / h).astype(np.int64)
        return np.clip(c, 0, dims - 1)

    cq = cell_of(Q)
    qid = cq @ strides
    order = np.argsort(qid, kind="stable")
    qid_sorted = qid[order]
    cells, starts, counts = np.unique(qid_sorted, return_index=True,
                                      return_counts=True)
    if int(counts.max()) > _MAX_OCCUPANCY:         # stark verklumpt
        return _blocked_nearest(P, Q)

    cp = cell_of(P)
    best_d = np.full(len(P), np.inf)
    best_i = np.zeros(len(P), dtype=np.int64)

    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                nb = cp + np.array([dx, dy, dz], dtype=np.int64)
                inside = np.all((nb >= 0) & (nb < dims), axis=1)
                if not inside.any():
                    continue
                nb_id = nb[inside] @ strides
                slot = np.searchsorted(cells, nb_id)
                slot_safe = np.minimum(slot, len(cells) - 1)
                hit = cells[slot_safe] == nb_id
                if not hit.any():
                    continue
                rows = np.flatnonzero(inside)[hit]
                s = starts[slot_safe[hit]]
                c = counts[slot_safe[hit]]
                # Nach Rang durchgehen: alle Zellen mit mehr als r
                # Eintraegen liefern gleichzeitig ihren r-ten Punkt.
                for r in range(int(c.max())):
                    take = c > r
                    rr = rows[take]
                    qi = order[s[take] + r]
                    diff = P[rr] - Q[qi]
                    d = np.einsum("ij,ij->i", diff, diff)
                    better = d < best_d[rr]
                    if better.any():
                        upd = rr[better]
                        best_d[upd] = d[better]
                        best_i[upd] = qi[better]

    # Nur wo der Fund nicht beweisbar optimal ist, exakt nachrechnen.
    unsure = np.flatnonzero(best_d > h * h)
    if unsure.size:
        best_i[unsure] = _blocked_nearest(P[unsure], Q)
    return best_i


def _correspondence(Pc: np.ndarray, Qc: np.ndarray,
                    tree=None) -> Optional[np.ndarray]:
    """Naechste-Nachbar-Zuordnung zweier gleich grosser, grob ausgerichteter Wolken.

    `tree` erlaubt es, den cKDTree ueber Qc wiederzuverwenden -- fit_instance
    fragt dieselbe Wolke bis zu dreimal an (Grob-Refine, Spiegel-Refine,
    Residuen); der Baumaufbau ist der teuerste Einzelposten der Zuordnung.
    """
    if _HAVE_KD:
        if tree is None:
            tree = cKDTree(Qc)
        _d, idx = tree.query(Pc, k=1)
    else:
        idx = _grid_nearest(Pc, Qc)
    if len(np.unique(idx)) != len(idx):     # keine Bijektion -> unbrauchbar
        return None
    return idx


def _make_sign_variants(allow_mirror: bool) -> List[np.ndarray]:
    out = []
    for s in iproduct((1, -1), repeat=3):
        det = s[0] * s[1] * s[2]
        if det > 0 or allow_mirror:
            out.append(np.array(s, dtype=float))
    return out


#: Je Fit-Aufruf identisch -- einmal bauen statt acht Arrays je Aufruf.
_SIGN_VARIANTS = {False: _make_sign_variants(False),
                  True: _make_sign_variants(True)}


def _sign_variants(allow_mirror: bool) -> List[np.ndarray]:
    return _SIGN_VARIANTS[allow_mirror]


def _signed_permutations() -> List[np.ndarray]:
    """Alle 48 vorzeichenbehafteten Achsvertauschungen als 3x3-Matrizen.

    Die Vorzeichenvarianten allein decken nur Halbdrehungen um die
    Achsen ab. Eine VERTAUSCHUNG zweier Achsen -- also die
    Vierteldrehung -- ist darin nicht enthalten. Genau die fehlt aber,
    wenn zwei Hauptmomente dicht beieinander liegen: `eigh` liefert dann
    in dieser Ebene eine beliebige Basis, und die Basis des Prototyps
    und die der Instanz stehen zueinander verdreht.
    """
    out = []
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2),
                 (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        for signs in iproduct((1.0, -1.0), repeat=3):
            matrix = np.zeros((3, 3))
            for col, row in enumerate(perm):
                matrix[row, col] = signs[col]
            out.append(matrix)
    return out


def _plane_rotations(step_deg: float = 15.0) -> List[np.ndarray]:
    """Drehungen um jede Achse, in Schritten -- fuer entartete Frames.

    Bei zwei gleichen Hauptmomenten ist die Basis in der betroffenen
    Ebene voellig frei. Der Versatz zwischen Prototyp und Instanz kann
    dann JEDEN Winkel annehmen, nicht nur ein Vielfaches von 90 Grad --
    gemessen an einem Vierkantprofil waren es 45. Die Nachbesserung per
    Kabsch koennte das ausbuegeln, sie braucht dafuer aber eine
    eindeutige Punktzuordnung, und die scheitert bei so grossem Versatz.
    Also wird der Winkel grob abgesucht und die Nachbesserung uebernimmt
    den Feinschliff.
    """
    out = []
    angles = np.arange(step_deg, 360.0, step_deg)
    for axis in range(3):
        for deg in angles:
            rad = np.radians(deg)
            cos, sin = np.cos(rad), np.sin(rad)
            matrix = np.eye(3)
            i, j = [k for k in range(3) if k != axis]
            matrix[i, i] = cos
            matrix[i, j] = -sin
            matrix[j, i] = sin
            matrix[j, j] = cos
            out.append(matrix)
    return out


_PERMUTATIONS = _signed_permutations()
_PLANE = _plane_rotations()


def _orientation_variants(wide: bool) -> List[np.ndarray]:
    """Kandidatenmatrizen fuer die Grobsuche.

    Der schmale Satz sind die acht Vorzeichen -- schnell und fuer
    eindeutige Achsen seit je ausreichend. Der breite kommt NUR zum
    Zuge, wenn der schmale die Toleranz reisst (siehe fit_instance):
    Erst dann lohnt es, Achsvertauschungen und Winkelschritte
    durchzugehen.

    Diese Reihenfolge ist nicht kosmetisch. Die breite Suche fuer jedes
    Teil laufen zu lassen fuehrt ohne scipy zum Stillstand -- dann gibt
    es keinen cKDTree, jede Nachbarsuche baut ein Gitter ueber die ganze
    Wolke, und das mal 1956 Instanzen.
    """
    if not wide:
        return [np.diag(s) for s in _sign_variants(allow_mirror=True)]
    return _PERMUTATIONS + _PLANE


def _true_error(P: np.ndarray, Q: np.ndarray, tree=None) -> float:
    """Groesster Abstand zum naechsten Nachbarn -- das ehrliche Mass.

    `_spread_error` vergleicht spaltenweise SORTIERTE Koordinaten. Das
    ist billig und fuer eine Vorauswahl brauchbar, kann aber eine
    verdrehte Lage gut aussehen lassen: Die Zahlenmengen je Achse
    stimmen dann noch, die Zuordnung nicht. Ueber die endgueltige Wahl
    entscheidet deshalb dieses Mass.

    Ohne scipy laeuft das ueber `_grid_nearest` -- dasselbe exakte
    Gitterverfahren, das hier ohnehin cKDTree ersetzt. Hier stand
    zuerst eine Schleife ueber alle Punkte mit je einem
    numpy-Aufruf. Das war ohne scipy der sichere Weg in den
    Stillstand: bei einem Teil mit 2000 Vertices 367 ms je Instanz
    statt weniger Millisekunden, und das mal 1956.
    """
    if not len(P) or not len(Q):
        return float("inf")
    if _HAVE_KD:
        if tree is None:
            tree = cKDTree(Q)
        dist, _idx = tree.query(P, k=1)
        return float(np.asarray(dist).max())
    idx = _grid_nearest(P, Q)
    return float(np.linalg.norm(P - Q[idx], axis=1).max())


def _best_alignment(Pc: np.ndarray, Qc: np.ndarray, A: np.ndarray, B: np.ndarray,
                    mirror: bool, refine: bool, tree=None,
                    wide: bool = False) -> Tuple[np.ndarray, float]:
    """Beste Ausrichtung innerhalb einer Haendigkeit (echt gedreht ODER gespiegelt).

    Zweistufig: erst alle Kandidaten billig bewerten, dann die besten
    wenigen nachbessern und unter ihnen ehrlich messen. Vorher wurde nur
    der beste Kandidat des billigen Masses nachgebessert -- lag der 45
    Grad daneben, fand die Zuordnung keine Bijektion, die Nachbesserung
    fiel aus und die verdrehte Lage blieb stehen.
    """
    n_common = min(len(Pc), len(Qc))
    Q_sorted = np.sort(Qc[:n_common], axis=0)

    grob: List[Tuple[float, np.ndarray]] = []
    for variant in _orientation_variants(wide):
        R = (B @ variant) @ A.T
        if (np.linalg.det(R) < 0) != mirror:
            continue
        grob.append((_spread_error(Pc @ R.T, Qc, Q_sorted), R))
    if not grob:                           # sollte nicht vorkommen
        return np.eye(3), float("inf")
    grob.sort(key=lambda entry: entry[0])

    kandidaten = grob[:3] if wide else grob[:1]
    best: Optional[Tuple[float, np.ndarray]] = None
    kann_zuordnen = refine and len(Pc) == len(Qc) and len(Pc) >= 3
    for _grob_err, R in kandidaten:
        cand_R = R
        idx = _correspondence(Pc @ R.T, Qc, tree) if kann_zuordnen else None
        if idx is not None:
            R2, mir2 = _kabsch(Pc, Qc[idx], allow_mirror=mirror)
            if mir2 == mirror:
                cand_R = R2
            # Das Residuum steckt in der Zuordnung, die gerade berechnet
            # wurde -- eine zweite Nachbarsuche waere dieselbe Arbeit
            # noch einmal. Genau daran blieb der Lauf stehen: ohne
            # scipy kostet jede Suche ein Gitter ueber die ganze Wolke.
            cand_err = float(np.linalg.norm(Pc @ cand_R.T - Qc[idx],
                                            axis=1).max())
        else:
            # Keine eindeutige Zuordnung -- dann bleibt nur die echte
            # Nachbarsuche. Das trifft die schlechten Kandidaten, nicht
            # den Normalfall.
            cand_err = _true_error(Pc @ cand_R.T, Qc, tree)
        if best is None or cand_err < best[0]:
            best = (cand_err, cand_R)
        if best[0] <= 1e-9:                # perfekt -- weitersuchen lohnt nicht
            break
    return best[1], best[0]


def fit_instance(proto: PartGeometry, inst: PartGeometry,
                 allow_mirror: bool = True, refine: bool = True,
                 tol: float = 0.05) -> Fit:
    """Schaetzt die Transformation, die `proto` auf `inst` abbildet.

    Echte Drehungen haben Vorrang: eine Spiegelung wird nur dann angenommen,
    wenn sich das Teil mit KEINER Drehung zur Deckung bringen laesst. Ohne
    diesen Vorrang wuerden symmetrische Teile (bei denen eine gespiegelte
    Loesung denselben Nullfehler liefert) faelschlich als Spiegelbilder
    gelten und den Prototyp unnoetig aufspalten.
    """
    Pc = proto.points - proto.centroid
    Qc = inst.points - inst.centroid
    A, B = proto.axes, inst.axes
    tree = cKDTree(Qc) if (_HAVE_KD and len(Pc) == len(Qc) and len(Qc)) else None

    # Entartet heisst: die Hauptachsen sind nicht eindeutig, und zwar auf
    # beiden Seiten unabhaengig voneinander. Dann KANN die breite Suche
    # noetig sein -- noetig ist sie aber erst, wenn die schmale die
    # Toleranz reisst. Diese Staffelung haelt den Normalfall so schnell
    # wie zuvor und bezahlt den Aufwand nur dort, wo er etwas bringt.

    def suche(mirror: bool) -> Tuple[np.ndarray, float]:
        R_s, err_s = _best_alignment(Pc, Qc, A, B, mirror=mirror,
                                     refine=refine, tree=tree, wide=False)
        # Breite Suche, sobald die schmale die Toleranz reisst -- nicht
        # nur bei entartetem Frame. Sie kostet nur bei Teilen, die ohnehin
        # durchgefallen sind, und faengt Frames, die knapp NICHT als
        # entartet gelten.
        if err_s > tol:
            R_w, err_w = _best_alignment(Pc, Qc, A, B, mirror=mirror,
                                         refine=refine, tree=tree, wide=True)
            if err_w < err_s:
                return R_w, err_w
        return R_s, err_s

    R, err = suche(mirror=False)
    mirrored = False
    if allow_mirror and err > tol:
        Rm, errm = suche(mirror=True)
        if errm < err - 1e-9:
            R, err, mirrored = Rm, errm, True

    if len(Pc) == len(Qc) and len(Pc) >= 1:
        idx = _correspondence(Pc @ R.T, Qc, tree)
        if idx is not None:
            resid = np.linalg.norm(Pc @ R.T - Qc[idx], axis=1)
        else:
            resid = np.array([_spread_error(Pc @ R.T, Qc)])
    else:
        resid = np.array([_spread_error(Pc @ R.T, Qc)])

    t = inst.centroid - R @ proto.centroid
    cos = (np.trace(R if np.linalg.det(R) > 0 else -R) - 1.0) / 2.0
    ang = float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
    return Fit(R=R, t=t, rms=float(np.sqrt((resid ** 2).mean())),
               max_err=float(resid.max()), mirrored=bool(mirrored), angle_deg=ang)


def _spread_error(P: np.ndarray, Q: np.ndarray,
                  Q_sorted: Optional[np.ndarray] = None) -> float:
    """Guenstiges, korrespondenzfreies Fehlermass (spaltenweise sortiert)."""
    n = min(len(P), len(Q))
    qs = Q_sorted if Q_sorted is not None and len(Q_sorted) == n \
        else np.sort(Q[:n], axis=0)
    return float(np.abs(np.sort(P[:n], axis=0) - qs).max())


# ----------------------------------------------------------------- Gruppieren

def group_parts(parts: Sequence[PartGeometry],
                tol_spectrum: float = 0.05,
                tol_confirm: float = 0.05,
                allow_mirror: bool = True,
                separate_mirrors: bool = True,
                merge_variants: bool = True) -> List[ProtoGroup]:
    """Gruppiert Teile zu Prototypen und berechnet alle Instanz-Transformationen.

    Parameter
    ---------
    tol_spectrum : Toleranz [mm] beim Vergleich der Abstandsspektren.
    tol_confirm  : Restfehler [mm], bis zu dem eine Instanz als sicher gilt.
    allow_mirror : Spiegelbilder ueberhaupt als verwandt betrachten.
    separate_mirrors : Spiegelbilder als EIGENE Gruppe fuehren (empfohlen --
                       ein Replicator kann nicht spiegeln, ohne die Normalen
                       zu invertieren).
    """
    buckets: Dict[Tuple, List[PartGeometry]] = {}
    for p in parts:
        buckets.setdefault(p.coarse_key(), []).append(p)

    # Feinvergleich NUR innerhalb des eigenen Buckets. Die fruehere Fassung
    # verglich jedes Teil gegen ALLE bisherigen Gruppen (und rechnete dabei
    # coarse_key -- inkl. spectrum.mean() -- fuer jeden Vergleich neu):
    # quadratisch in der Gruppenzahl. Bei tausenden identischer Schrauben
    # neben hunderten anderen Prototypen wird das zum dominanten Posten.
    groups: List[List[PartGeometry]] = []
    for bucket in buckets.values():
        local: List[List[PartGeometry]] = []
        for p in bucket:
            spec = p.spectrum
            nspec = len(spec)
            for g in local:
                q = g[0]
                if len(q.spectrum) != nspec:
                    continue
                if np.allclose(q.spectrum, spec, atol=tol_spectrum, rtol=0):
                    g.append(p)
                    break
            else:
                local.append([p])
        groups.extend(local)

    out: List[ProtoGroup] = []
    for g in groups:
        proto = max(g, key=lambda x: (not x.degenerate, len(x.points)))
        members, fits = [], []
        mirrors, mirror_fits = [], []
        for m in g:
            f = fit_instance(proto, m, allow_mirror=allow_mirror, tol=tol_confirm)
            if f.mirrored and separate_mirrors:
                mirrors.append(m)
                mirror_fits.append(f)
            else:
                members.append(m)
                fits.append(f)
        source_index = len(out)
        out.append(ProtoGroup(index=source_index, prototype=proto,
                              members=members, fits=fits))
        if mirrors:
            mproto = mirrors[0]
            mfits = [fit_instance(mproto, m, allow_mirror=False, tol=tol_confirm)
                     for m in mirrors]
            out.append(ProtoGroup(index=len(out), prototype=mproto,
                                  members=mirrors, fits=mfits,
                                  mirror_of=source_index if members else None))
    out = split_unconfident(out, tol_confirm, allow_mirror, separate_mirrors)
    if merge_variants:
        out = merge_topology_variants(out, tol_confirm)
    for i, g in enumerate(out):
        g.index = i
    return out


# ------------------------------------------------- Topologie-Varianten

def _extents(part: PartGeometry) -> np.ndarray:
    """Ausdehnung im eigenen Hauptachsen-Frame, sortiert (lageunabhaengig)."""
    Pc = part.points - part.centroid
    local = Pc @ part.axes
    return np.sort(local.max(axis=0) - local.min(axis=0))


def _nearest_idx(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    if _HAVE_KD:
        return np.asarray(cKDTree(Q).query(P, k=1)[1])
    return _grid_nearest(P, Q)


def _symmetric_error(P: PartGeometry, Q: PartGeometry, tol: float
                     ) -> Tuple[float, Optional[np.ndarray], np.ndarray]:
    """(Hausdorff-Abstand der Eckpunkte, R, dt) nach bester ECHTER Drehung.

    In beide Richtungen gemessen: Hat ein Teil zusaetzliche Eckpunkte,
    muessen auch diese nah an der Gegenseite liegen. Spiegelungen werden
    hier nicht zusammengelegt -- dafuer gibt es `mirror_of`.

    Nach der Grobausrichtung folgen einige ICP-Schritte (Drehung UND
    Verschiebung): Ein zusaetzlicher Eckpunkt verschiebt den Schwerpunkt,
    und die Schwerpunkte allein wuerden die Teile gegeneinander versetzen.
    Rueckgabe dt: Korrektur der Verschiebung gegenueber den Schwerpunkten
    (x_Q = R (x_P - c_P) + c_Q + dt).
    """
    Pc, Qc = P.points - P.centroid, Q.points - Q.centroid
    best = (float("inf"), None, np.zeros(3))
    for wide in (False, True):
        R, e = _best_alignment(Pc, Qc, P.axes, Q.axes, mirror=False,
                               refine=True, wide=wide)
        if not np.isfinite(e):
            continue
        dt = np.zeros(3)
        for _ in range(8):
            moved = Pc @ R.T + dt
            idx = _nearest_idx(moved, Qc)
            A, B = Pc, Qc[idx]
            ca, cb = A.mean(axis=0), B.mean(axis=0)
            R2, mir = _kabsch(A - ca, B - cb, allow_mirror=False)
            if mir:
                break
            R, dt = R2, cb - R2 @ ca
        moved = Pc @ R.T + dt
        h = max(_true_error(moved, Qc), _true_error(Qc, moved))
        if h < best[0]:
            best = (h, R, dt)
        if best[0] <= tol:
            break
    return best


#: Ab dieser Gruppenzahl wird nicht zusammengelegt. Ohne scipy
#: kosten 30 Gruppen rund 13 s. Bei Maschinen mit tausenden
#: Prototypen waere das der groesste Posten der Analyse.
MERGE_MAX_GROUPS = 400


def merge_topology_variants(groups: List[ProtoGroup], tol_confirm: float,
                            max_groups: int = MERGE_MAX_GROUPS
                            ) -> List[ProtoGroup]:
    """Legt Gruppen zusammen, die dieselbe Form mit anderer Topologie tragen.

    Die Vorgruppierung verlangt gleiche Flaechen-, Punkt- und Kantenzahl
    (`coarse_key`). Exporter teilen aber Flaechen unterschiedlich auf:
    GEMESSEN an Testmodell F (24.09.2026) trugen 59 gleiche LEDs 23
    Prototypen mit 68/69 Flaechen und 114-118 Eckpunkten. Paarweise
    gemessen lagen sie in 7 echten Formen; innerhalb einer Form wichen
    die Eckpunkte hoechstens 0.005 mm ab, zwischen den Formen mindestens
    0.5 mm.

    Zusammengelegt wird nur, was
      * nicht an einer Spiegelbeziehung haengt,
      * aehnliche Ausdehnung hat (Vorfilter, 10 %),
      * hoechstens zwei Flaechen Unterschied hat,
      * und nach bester Drehung in BEIDE Richtungen innerhalb der
        Toleranz liegt -- fuer den Prototyp UND fuer jedes Mitglied.
    Die groessere Gruppe behaelt ihren Prototyp.
    """
    if len(groups) > max_groups:
        print("Topologie-Varianten: %d Gruppen > %d -- nicht zusammengelegt."
              % (len(groups), max_groups))
        return groups
    gespiegelt = set()
    for i, g in enumerate(groups):
        if g.mirror_of is not None:
            gespiegelt.add(i)
            gespiegelt.add(g.mirror_of)
    ext = [_extents(g.prototype) for g in groups]
    absorbed: Dict[int, int] = {}
    order = sorted(range(len(groups)), key=lambda i: -groups[i].count)
    for ai, a in enumerate(order):
        if a in absorbed or a in gespiegelt:
            continue
        ga = groups[a]
        for b in order[ai + 1:]:
            if b in absorbed or b in gespiegelt:
                continue
            gb = groups[b]
            if abs(ga.prototype.n_faces - gb.prototype.n_faces) > 2:
                continue
            # Nur ein Vorfilter gegen unnoetige Fits, deshalb grosszuegig:
            # Bei fast quadratischen Teilen (LED 3.35 x 3.05 mm) kippen die
            # Hauptachsen schon durch einen zusaetzlichen Eckpunkt, und die
            # Ausdehnung im Hauptachsen-Frame aendert sich um Zehntel.
            # Entschieden wird ueber den Hausdorff-Abstand darunter.
            spiel = np.maximum(0.1 * np.maximum(ext[a], ext[b]),
                               2.0 * tol_confirm)
            if np.any(np.abs(ext[a] - ext[b]) > spiel):
                continue
            err, _R, _dt = _symmetric_error(ga.prototype, gb.prototype,
                                            tol_confirm)
            if err > tol_confirm:
                continue
            neue = []
            for m in gb.members:
                e, R, dt = _symmetric_error(ga.prototype, m, tol_confirm)
                if e > tol_confirm or R is None:
                    break
                t = m.centroid - R @ ga.prototype.centroid + dt
                cos = (np.trace(R) - 1.0) / 2.0
                neue.append((m, Fit(R=R, t=t, rms=e, max_err=e,
                                    angle_deg=float(np.degrees(np.arccos(
                                        np.clip(cos, -1.0, 1.0)))))))
            if len(neue) != len(gb.members):
                continue
            for m, f in neue:
                ga.members.append(m)
                ga.fits.append(f)
            absorbed[b] = a
    if not absorbed:
        return groups
    print("Topologie-Varianten: %d Gruppe(n) in andere uebernommen "
          "(gleiche Form, andere Flaechenaufteilung)." % len(absorbed))
    # Neu nummerieren; mirror_of-Verweise mitfuehren (betroffen sind sie
    # nicht, aber ihre Indizes verschieben sich).
    keep = [i for i in range(len(groups)) if i not in absorbed]
    neu_index = {old: new for new, old in enumerate(keep)}
    out = []
    for old in keep:
        g = groups[old]
        if g.mirror_of is not None:
            g.mirror_of = neu_index.get(g.mirror_of)
        out.append(g)
    return out


def split_unconfident(groups: List[ProtoGroup], tol_confirm: float,
                      allow_mirror: bool = True, separate_mirrors: bool = True,
                      max_rounds: int = 8) -> List[ProtoGroup]:
    """Mitglieder, die die Toleranz reissen, bekommen eigene Prototypen.

    Das Abstandsspektrum ist lage- und spiegelinvariant und blind fuer
    die WINKELLAGE von Merkmalen: Zwei Teile, deren Bohrungen gleich weit
    vom Schwerpunkt sitzen, aber anders verteilt sind, haben dasselbe
    Spektrum. Sie landen in einer Gruppe, und der Fit kann das zweite nur
    'unsicher' auf das erste legen -- am Replicator steht dann die
    FALSCHE Geometrie, was wie eine verdrehte Instanz aussieht.

    Ein Restfehler ueber der Toleranz heisst deshalb nicht 'ungenau',
    sondern 'nicht dasselbe Teil'. Die Antwort ist dieselbe wie bei
    Spiegelbildern: ein eigener Prototyp. Die Abgetrennten werden
    untereinander neu gruppiert (rein per Fit, keine Spektrumsheuristik),
    rundenweise, bis nichts mehr ueber der Toleranz liegt.

    Die Reihenfolge der urspruenglichen Gruppen bleibt erhalten -- nur so
    bleiben die `mirror_of`-Verweise gueltig; neue Gruppen kommen ans Ende.
    """
    result: List[ProtoGroup] = []
    pending = list(groups)
    for _ in range(max_rounds):
        leftovers: List[PartGeometry] = []
        for g in pending:
            good = [(m, f) for m, f in zip(g.members, g.fits)
                    if f.max_err <= tol_confirm]
            bad = [m for m, f in zip(g.members, g.fits) if f.max_err > tol_confirm]
            if not bad:
                result.append(g)
                continue
            leftovers.extend(bad)
            if good:
                result.append(ProtoGroup(index=g.index, prototype=g.prototype,
                                         members=[m for m, _ in good],
                                         fits=[f for _, f in good],
                                         mirror_of=g.mirror_of))
        if not leftovers:
            return result
        # Erst gegen die bestehenden Gruppen probieren (z.B. die Spiegel-
        # gruppe desselben Teils), dann untereinander.
        rest = []
        for p in leftovers:
            for g in result:
                if len(g.prototype.points) != len(p.points):
                    continue
                f = fit_instance(g.prototype, p, allow_mirror=allow_mirror,
                                 tol=tol_confirm)
                if f.max_err <= tol_confirm and not (f.mirrored and separate_mirrors):
                    g.members.append(p)
                    g.fits.append(f)
                    break
            else:
                rest.append(p)
        pending = _regroup_by_fit(rest, tol_confirm, allow_mirror,
                                  separate_mirrors)
    result.extend(pending)                # Rest bleibt unsicher markiert
    return result


def _regroup_by_fit(parts: Sequence[PartGeometry], tol_confirm: float,
                    allow_mirror: bool, separate_mirrors: bool) -> List[ProtoGroup]:
    """Kleine Restmenge rein ueber den Fit gruppieren."""
    out: List[ProtoGroup] = []
    for p in parts:
        for g in out:
            if len(g.prototype.points) != len(p.points):
                continue
            f = fit_instance(g.prototype, p, allow_mirror=allow_mirror,
                             tol=tol_confirm)
            if f.max_err <= tol_confirm and not (f.mirrored and separate_mirrors):
                g.members.append(p)
                g.fits.append(f)
                break
        else:
            f = fit_instance(p, p, allow_mirror=False, tol=tol_confirm)
            out.append(ProtoGroup(index=len(out), prototype=p,
                                  members=[p], fits=[f]))
    return out


def report(groups: Sequence[ProtoGroup], tol_confirm: float = 0.05,
           total_occurrences: Optional[int] = None) -> List[str]:
    """Menschenlesbare Zusammenfassung der Gruppierung."""
    lines = []
    total = total_occurrences or sum(g.count for g in groups)
    lines.append(f"{total} Solids -> {len(groups)} Prototypen "
                 f"(Reduktion {100 * (1 - len(groups) / max(total, 1)):.0f} %)")
    for g in sorted(groups, key=lambda x: -x.count):
        names = {m.name for m in g.members if m.name}
        flag = "" if g.worst_error <= tol_confirm else "  <-- PRUEFEN"
        if g.mirror_of is not None:
            flag += f"  [Spiegel von G{g.mirror_of}]"
        lines.append(
            f"  G{g.index:<3d} {g.count:4d}x  faces={g.prototype.n_faces:<4d} "
            f"verts={len(g.prototype.points):<5d} "
            f"max_err={g.worst_error:.4f} mm  {sorted(names)[:3]}{flag}")
    return lines
