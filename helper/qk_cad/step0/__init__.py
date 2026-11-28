"""
step0 -- Textbasierte Analyse von STEP-Dateien ohne CAD-Kernel.

Stufe 0 einer CAD-nach-DCC-Pipeline: liest Struktur, Instanzen, Transformationen
und Duplikate direkt aus dem STEP-Text und erzeugt daraus Manifest,
Partikelwolke (mit Item Map) und Prototyp-Chunks fuer das spaetere Meshing.
"""

from .parser import StepFile, decode_step_string
from .assembly import Assembly, compose, invert, orthonormal_frame
from .geometry import PartGeometry, analyse_part, canonical_frame, vertex_cloud
from .dedup import Fit, ProtoGroup, fit_instance, group_parts, report
from .manifest import AliasMap, Manifest, build_manifest, fingerprint
from .particles import ParticleSet, from_manifest, matrix_to_quaternion
from .split import split_node, split_prototypes, write_subset
from .pipeline import analyse, run, verify
from . import diag
from . import guard

__version__ = "1.5.0"
__all__ = [
    "StepFile", "Assembly", "PartGeometry", "ProtoGroup", "Fit", "Manifest",
    "AliasMap", "ParticleSet", "analyse", "run", "verify", "diag", "guard", "group_parts", "fit_instance",
    "analyse_part", "canonical_frame", "vertex_cloud", "fingerprint",
    "build_manifest", "from_manifest", "matrix_to_quaternion", "report",
    "split_node", "split_prototypes", "write_subset", "compose", "invert",
    "orthonormal_frame", "decode_step_string",
]
