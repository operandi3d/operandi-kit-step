"""step1.frame -- Prototypen auf das kanonische Frame aus step0 nullen.

Das ist die Stelle, an der Stufe 1 und Stufe 0 zusammenpassen muessen.
Steht hier eine Transponierung falsch, liegt jedes Teil an der richtigen
Stelle und ist trotzdem falsch herum gedreht -- in einer Uebersicht
praktisch unsichtbar.

Konvention aus dem Manifest (Spaltenvektoren, Millimeter):

    x_canonical = axes^T @ (x_part - centroid)
    world_mm    = R @ x_canonical + t

`axes` sind die Hauptachsen als SPALTEN. Stufe 1 bringt die Geometrie
nach `x_canonical`; die Instanzmatrix (R, t) aus dem Manifest setzt sie
danach an ihren Platz. Genau deshalb entfaellt das haendische
Center-Schieben, und genau deshalb bleibt die Rotation erhalten.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from .occ import cls


def canonical_matrix(frame: Dict) -> np.ndarray:
    """Baut die 3x4-Matrix, die Teil-Koordinaten kanonisch macht.

    Rueckgabe: [A | b] mit  x_canonical = A @ x_part + b,
    also A = axes^T und b = -axes^T @ centroid.
    """
    axes = np.asarray(frame["axes"], dtype=float)
    centroid = np.asarray(frame["centroid"], dtype=float)
    if axes.shape != (3, 3):
        raise ValueError("axes muss 3x3 sein, ist %r" % (axes.shape,))
    if centroid.shape != (3,):
        raise ValueError("centroid muss 3 Werte haben, hat %r" % (centroid.shape,))

    # Achsen sind Spalten -> die Umkehrung ist die Transponierte.
    # Orthonormalitaet wird geprueft und nicht angenommen: Ein Frame aus
    # einer entarteten Punktwolke (flaches Blech, Rotationskoerper) kann
    # aus step0 mit leicht verrutschten Achsen kommen, und ein nicht
    # orthonormales A wuerde das Teil unbemerkt scheren.
    gram = axes.T @ axes
    if not np.allclose(gram, np.eye(3), atol=1e-6):
        raise ValueError("axes ist nicht orthonormal (max. Abweichung %.2e)"
                         % float(np.abs(gram - np.eye(3)).max()))
    if np.linalg.det(axes) < 0:
        raise ValueError("axes ist linkshaendig -- das wuerde das Teil "
                         "spiegeln statt drehen")

    A = axes.T
    b = -A @ centroid
    return np.hstack([A, b.reshape(3, 1)])


def to_trsf(matrix: np.ndarray):
    """Wandelt eine 3x4-Matrix in ein gp_Trsf.

    `SetValues` erwartet die Zeilen einer 3x4-Matrix in genau dieser
    Reihenfolge -- dieselbe Konvention wie hier, also keine Transponierung.
    """
    gp_Trsf = cls("gp", "gp_Trsf")
    m = np.asarray(matrix, dtype=float)
    if m.shape != (3, 4):
        raise ValueError("3x4-Matrix erwartet, bekam %r" % (m.shape,))
    t = gp_Trsf()
    t.SetValues(float(m[0, 0]), float(m[0, 1]), float(m[0, 2]), float(m[0, 3]),
                float(m[1, 0]), float(m[1, 1]), float(m[1, 2]), float(m[1, 3]),
                float(m[2, 0]), float(m[2, 1]), float(m[2, 2]), float(m[2, 3]))
    return t


def apply(shape, matrix: np.ndarray, copy: bool = True):
    """Wendet eine 3x4-Transformation auf eine Form an."""
    BRepBuilderAPI_Transform = cls("BRepBuilderAPI", "BRepBuilderAPI_Transform")
    builder = BRepBuilderAPI_Transform(shape, to_trsf(matrix), copy)
    builder.Build()
    if not builder.IsDone():
        raise RuntimeError("Transformation fehlgeschlagen")
    return builder.Shape()


def world_matrix(instance_matrix: Sequence[Sequence[float]]) -> np.ndarray:
    """Instanzmatrix aus dem Manifest als 3x4-numpy-Matrix."""
    m = np.asarray(instance_matrix, dtype=float)
    if m.shape == (3, 4):
        return m
    if m.shape == (4, 4):
        return m[:3, :]
    raise ValueError("Instanzmatrix muss 3x4 oder 4x4 sein, ist %r" % (m.shape,))


def compose(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Verkettung zweier 3x4-Transformationen: erst b, dann a."""
    out = np.empty((3, 4))
    out[:, :3] = a[:, :3] @ b[:, :3]
    out[:, 3] = a[:, :3] @ b[:, 3] + a[:, 3]
    return out
