"""
step0.particles -- Partikelwolke fuer den Replicator-Aufbau.

Erzeugt aus dem Manifest die Daten, die eine DCC-Anwendung braucht, um die
Baugruppe als Instanzwolke aufzubauen:

    position (3)      Weltposition des Prototyp-Ursprungs
    quaternion (4)    Orientierung, Konvention (x, y, z, w)
    prototype (int)   Index des Prototyps  ->  ITEM MAP fuer den Replicator
    scale (3)         i.d.R. 1, vorgesehen fuer spaetere Skalierungsfaelle

Ausgabe wahlweise als .npz (kompakt, fuer zehntausende Instanzen) und/oder
als .json (lesbar, fuer Debugging und kleine Szenen).

Achsenkonvention
----------------
CAD-Daten sind ueblicherweise Z-up. Viele DCC-Anwendungen sind
Y-up. Mit `up="Y"` wird die gesamte Wolke konsistent umgerechnet -- Positionen
UND Orientierungen, damit Prototyp und Instanz zueinander passen. Der
Prototyp-Export der Kernel-Stufe muss dieselbe Einstellung verwenden.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .manifest import Manifest

# Z-up (CAD) -> Y-up (DCC):  x->x, y->z, z->-y
ZUP_TO_YUP = np.array([[1.0, 0.0, 0.0],
                       [0.0, 0.0, 1.0],
                       [0.0, -1.0, 0.0]])


def matrix_to_quaternion(R: np.ndarray) -> np.ndarray:
    """Rotationsmatrix -> Quaternion (x, y, z, w), numerisch stabil."""
    R = np.asarray(R, dtype=float)
    if np.linalg.det(R) < 0:                 # Spiegelung: Rotationsanteil
        R = -R
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=float)
    n = np.linalg.norm(q)
    return q / n if n > 0 else np.array([0.0, 0.0, 0.0, 1.0])


def euler_xyz(R: np.ndarray) -> np.ndarray:
    """Rotationsmatrix -> Eulerwinkel (rad, Reihenfolge X,Y,Z) als Bequemlichkeit."""
    R = np.asarray(R, float)
    sy = np.hypot(R[0, 0], R[1, 0])
    if sy > 1e-9:
        return np.array([np.arctan2(R[2, 1], R[2, 2]),
                         np.arctan2(-R[2, 0], sy),
                         np.arctan2(R[1, 0], R[0, 0])])
    return np.array([np.arctan2(-R[1, 2], R[1, 1]), np.arctan2(-R[2, 0], sy), 0.0])


class ParticleSet:
    """Instanzwolke mit Prototyp-Zuordnung."""

    def __init__(self, positions: np.ndarray, quats: np.ndarray,
                 proto_index: np.ndarray, matrices: np.ndarray,
                 prototypes: Sequence[Dict], mirrored: np.ndarray,
                 confident: np.ndarray, unit: str = "mm", up: str = "Z"):
        self.positions = positions
        self.quaternions = quats
        self.prototype = proto_index
        self.matrices = matrices
        self.prototypes = list(prototypes)
        self.mirrored = mirrored
        self.confident = confident
        self.unit = unit
        self.up = up

    def __len__(self) -> int:
        return len(self.positions)

    # ------------------------------------------------------------- Ausgabe

    def save_npz(self, path: str) -> str:
        np.savez_compressed(
            path,
            position=self.positions.astype(np.float32),
            quaternion=self.quaternions.astype(np.float32),
            matrix=self.matrices.astype(np.float32),
            prototype=self.prototype.astype(np.int32),
            mirrored=self.mirrored.astype(np.int8),
            confident=self.confident.astype(np.int8),
            prototype_names=np.array([p.get("name", "") for p in self.prototypes],
                                     dtype=object),
            unit=np.array(self.unit), up=np.array(self.up))
        return path

    def save_json(self, path: str, precision: int = 5) -> str:
        data = {
            "unit": self.unit,
            "up": self.up,
            "quaternion_order": "xyzw",
            "prototypes": [
                {"index": i, "name": p.get("name", ""),
                 "fingerprint": p.get("fingerprint"), "count": p.get("count")}
                for i, p in enumerate(self.prototypes)],
            "particle_count": len(self),
            "particles": [
                {"proto": int(self.prototype[k]),
                 "pos": [round(float(v), precision) for v in self.positions[k]],
                 "quat": [round(float(v), 6) for v in self.quaternions[k]],
                 "mirrored": bool(self.mirrored[k]),
                 "confident": bool(self.confident[k])}
                for k in range(len(self))],
        }
        Path(path).write_text(json.dumps(data, indent=1), encoding="utf-8")
        return path

    def save_bin(self, path: str) -> str:
        """Kompaktes Binaerformat, ohne numpy lesbar.

        Ein eingebettetes Python ohne numpy kann .npz nicht lesen. JSON waere
        dagegen bei zehntausenden Instanzen unnoetig gross
        und langsam. Dieses Format laesst sich mit `array.array` aus der
        Standardbibliothek in einem Rutsch einlesen.

        Aufbau: reine little-endian-Bloecke hintereinander
            position    N*3 float32
            quaternion  N*4 float32   (x, y, z, w)
            prototype   N   int32
            flags       N   int32     (Bit 0 = gespiegelt, Bit 1 = unsicher)
        Der zugehoerige Kopf steht als JSON in <path>.json.
        """
        n = len(self)
        # '<f4'/'<i4' erzwingt little-endian bereits beim astype -- der
        # fruehere Umweg ueber tolist() -> array.array boxte jede Zahl einzeln
        # nach Python (nur ein LESER ohne numpy braucht array.array, nicht der
        # Schreiber hier, wo numpy ohnehin vorhanden ist).
        flags = (self.mirrored.astype(np.int32) |
                 (~self.confident.astype(bool)).astype(np.int32) * 2)
        with open(path, "wb") as fh:
            fh.write(self.positions.astype("<f4").tobytes())
            fh.write(self.quaternions.astype("<f4").tobytes())
            fh.write(self.prototype.astype("<i4").tobytes())
            fh.write(flags.astype("<i4").tobytes())

        header = {
            "format": "step0/particles-bin/1",
            "count": n,
            "byte_order": "little",
            "unit": self.unit,
            "up": self.up,
            "quaternion_order": "xyzw",
            "blocks": [
                {"name": "position", "dtype": "float32", "components": 3},
                {"name": "quaternion", "dtype": "float32", "components": 4},
                {"name": "prototype", "dtype": "int32", "components": 1},
                {"name": "flags", "dtype": "int32", "components": 1},
            ],
            "flag_bits": {"0": "mirrored", "1": "not_confident"},
            "prototypes": [
                # "degenerate" wandert mit in den Kopf: Bei symmetrischen
                # oder flachen Teilen sind die Hauptachsen nicht eindeutig,
                # und die uebernommene Rotation steht dort auf wackligem
                # Grund. Ohne diese Angabe kann die DCC-Seite nicht sagen,
                # welche Instanzen verdaechtig sind -- der Fit-Fehler allein
                # verraet es nicht, weil ein symmetrisches Teil auch
                # verdreht gut passt.
                {"index": i, "name": p.get("name", ""),
                 "fingerprint": p.get("fingerprint"),
                 "count": p.get("count"), "mirror_of": p.get("mirror_of"),
                 "degenerate": bool(p.get("degenerate_frame",
                                          p.get("degenerate", False)))}
                for i, p in enumerate(self.prototypes)],
        }
        Path(path + ".json").write_text(json.dumps(header, indent=1,
                                                   ensure_ascii=False),
                                        encoding="utf-8")
        return path

    def save_csv(self, path: str) -> str:
        """Flache Tabelle -- fuer DCCs, die CSV in Punktwolken importieren."""
        rows = ["proto,px,py,pz,qx,qy,qz,qw,mirrored"]
        for k in range(len(self)):
            p, q = self.positions[k], self.quaternions[k]
            rows.append(f"{int(self.prototype[k])},{p[0]:.5f},{p[1]:.5f},{p[2]:.5f},"
                        f"{q[0]:.6f},{q[1]:.6f},{q[2]:.6f},{q[3]:.6f},"
                        f"{int(self.mirrored[k])}")
        Path(path).write_text("\n".join(rows), encoding="utf-8")
        return path


def from_manifest(man: Manifest, up: str = "Z",
                  only_included: bool = True) -> ParticleSet:
    """Baut die Partikelwolke aus einem Manifest."""
    entries = man.included_instances() if only_included else man.instances
    C = ZUP_TO_YUP if up.upper() == "Y" else np.eye(3)

    pos, quats, idx, mats, mirr, conf = [], [], [], [], [], []
    for e in entries:
        M = np.asarray(e["matrix"], dtype=float)
        R, t = M[:, :3], M[:, 3]
        R = C @ R @ C.T
        t = C @ t
        pos.append(t)
        quats.append(matrix_to_quaternion(R))
        mats.append(np.hstack([R, t.reshape(3, 1)]))
        idx.append(e["prototype"])
        mirr.append(e.get("mirrored", False))
        conf.append(e.get("confident", True))

    # Prototyp-Indizes verdichten, damit die Item Map lueckenlos 0..n-1 ist
    used = sorted(set(idx))
    remap = {old: new for new, old in enumerate(used)}
    protos = [man.prototypes[o] for o in used]

    return ParticleSet(
        positions=np.asarray(pos, float).reshape(-1, 3),
        quats=np.asarray(quats, float).reshape(-1, 4),
        proto_index=np.asarray([remap[i] for i in idx], dtype=np.int32),
        matrices=np.asarray(mats, float).reshape(-1, 3, 4),
        prototypes=protos,
        mirrored=np.asarray(mirr, dtype=bool),
        confident=np.asarray(conf, dtype=bool),
        unit="mm", up=up.upper())
