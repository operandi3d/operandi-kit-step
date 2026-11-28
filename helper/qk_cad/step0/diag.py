"""
step0.diag -- Anonymisierter Diagnosebericht.

Zweck: Eine Datei laesst sich analysieren und das ERGEBNIS teilen, ohne die
Datei selbst herauszugeben. Der Bericht enthaelt ausschliesslich Struktur- und
Statistikangaben:

    KEINE Bauteilnamen, KEINE Pfade, KEINE Koordinaten, KEINE Geometrie.

Damit laesst sich eine Pipeline gegen vertrauliche Kundendaten pruefen und der
Befund weitergeben (etwa zur Fehlersuche), ohne NDA-Fragen aufzuwerfen.

    python -m step0 diag maschine.stp -o diagnose.json
"""

from __future__ import annotations

import json
import math
import os
import platform
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .assembly import Assembly
from .parser import StepFile
from .pipeline import analyse





def _step0_version() -> str:
    """Version des tatsaechlich geladenen step0-Pakets."""
    try:
        import step0
        return str(getattr(step0, "__version__", "unbekannt"))
    except Exception:
        return "unbekannt"

def _step0_file() -> str:
    """Pfad des tatsaechlich geladenen step0-Pakets."""
    try:
        import step0
        return str(getattr(step0, "__file__", "?"))
    except Exception:
        return "?"

def _scipy_version() -> Optional[str]:
    """scipy-Version oder None. Reine Auskunft, kein Import-Zwang."""
    try:
        import scipy                      # noqa: F401
        return scipy.__version__
    except Exception:
        return None


def _peak_rss_mb() -> Optional[float]:
    """Groesster Speicherbedarf des Prozesses in MB, falls ermittelbar.

    Damit laesst sich ein Bericht gegen die Schaetzung aus `step0 info`
    halten -- und bei einem Absturz sieht man, wie nah der Lauf an der
    Grenze war.
    """
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux liefert KB, macOS Bytes.
        return round(peak / (1024.0 ** 2 if sys.platform == "darwin" else 1024.0), 1)
    except Exception:
        return None


def _environment_warnings(man) -> List[str]:
    """Hinweise, die sich erst aus Umgebung UND Modellinhalt ergeben."""
    out: List[str] = []
    n_proto = max(len(man.prototypes), 1)
    # Der Schluessel heisst "degenerate_frame" -- so schreibt ihn
    # manifest.py. Hier stand "degenerate", also war n_degen immer 0 und
    # diese Warnung konnte nie erscheinen. Aufgefallen ist es erst, als
    # einzelne Teile nach dem Import verdreht standen und ich nach der Ursache
    # suchte: Der maschinenlesbare Bericht nannte 40 entartete Frames,
    # der Klartext daneben schwieg.
    n_degen = sum(1 for p in man.prototypes
                  if p.get("degenerate_frame", p.get("degenerate")))
    if n_degen > n_proto // 2:
        out.append(
            "%d von %d Prototypen haben ein entartetes Frame (symmetrisch, "
            "flach oder zu wenige Punkte). Die Achsen werden dort durch "
            "Ausprobieren bestimmt statt aus den Momenten -- das kostet "
            "Laufzeit und macht die uebernommene Rotation angreifbar."
            % (n_degen, n_proto))
    if _scipy_version() is None:
        out.append(
            "scipy nicht vorhanden -- die Zuordnung lief ueber das "
            "eingebaute Gitterverfahren. Ergebnis identisch; bei sehr "
            "schweren Teilen ist scipy noch etwa fuenfmal schneller.")
    return out

def _decade_histogram(values: List[float]) -> Dict[str, int]:
    """Groessenverteilung in Zehnerpotenzen -- grob genug, um nichts zu verraten."""
    out: Counter = Counter()
    for v in values:
        if v <= 0:
            out["0"] += 1
            continue
        d = int(math.floor(math.log10(v)))
        out[f"1e{d}..1e{d + 1} mm"] += 1
    return dict(sorted(out.items()))


def _error_histogram(values: List[float]) -> Dict[str, int]:
    buckets = [(0.0, "exakt (0)"), (1e-6, "<1e-6"), (1e-3, "<1e-3"),
               (0.05, "<0.05"), (1.0, "<1"), (float("inf"), ">=1")]
    out: Counter = Counter()
    for v in values:
        for lim, name in buckets:
            if v <= lim:
                out[name] += 1
                break
    return dict(out)


def build(path: str, include_sizes: bool = True, top_entities: int = 25) -> Dict:
    """Erzeugt den anonymisierten Diagnosebericht als Dictionary."""
    size_bytes = os.path.getsize(path)
    t0 = time.time()
    res = analyse(path, verbose=False)
    man = res.manifest
    sf, asm = res.sf, res.assembly

    hist = Counter(sf.type_of(i) for i in range(sf.n))

    # Baumform (Tiefe/Verzweigung) ohne jeden Namen
    depths: List[int] = []
    branching: List[int] = []

    def walk(pd: int, d: int, seen: set) -> None:
        if pd in seen:
            return
        seen.add(pd)
        node = asm.nodes[pd]
        branching.append(len(node.children))
        if not node.children:
            depths.append(d)
            return
        for c, _T, _l in node.children:
            walk(c, d + 1, seen)

    for r in asm.roots:
        walk(r, 0, set())

    group_sizes = [p["count"] for p in man.prototypes]
    errors = [i["error_mm"] for i in man.instances]

    report: Dict = {
        # Aus dem Paket lesen, NICHT als Literal fuehren: ein
        # hartkodierter String bleibt beim Versionswechsel stehen und
        # laesst einen Bericht wie den eines alten Standes aussehen --
        # eine Fehlerquelle, die genau einmal sehr teuer war.
        "step0_version": _step0_version(),
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            # Entscheidend fuer die Einordnung eines Laufs: ohne scipy nimmt
            # die Zuordnung in dedup den KD-Baum-freien Weg. Der ist
            # korrekt, aber deutlich langsamer -- ohne diese Angabe laesst
            # sich ein Bericht nicht mit einem anderen vergleichen.
            "scipy": _scipy_version(),
            # Welche step0-Kopie tatsaechlich gelaufen ist. Teilen sich
            # mehrere Kits einen sys.path, eine aeltere Kopie in einem
            # Nachbar-Kit verdeckt die mitgelieferte lautlos.
            "step0_file": _step0_file(),
            "peak_rss_mb": _peak_rss_mb(),
            "in_modo": bool(sys.modules.get("lx")),
        },
        "file": {
            "size_bytes": size_bytes,
            "size_mb": round(size_bytes / 1e6, 2),
            "step_schema": man.step_schema,
            "exporter": man.exporter,
            "originating_system": getattr(sf, "originating_system", ""),
            "preprocessor": getattr(sf, "preprocessor", ""),
            "declared_unit_mm": man.unit_mm,
        },
        "entities": {
            "total": int(sf.n),
            "references": int(len(sf.indices)),
            "distinct_types": len(sf.type_names),
            "top_types": dict(hist.most_common(top_entities)),
            "has_mapped_item": bool(len(sf.by_type("MAPPED_ITEM"))),
            "has_validation_properties": any(
                "GEOMETRIC_ITEM_SPECIFIC_USAGE" in t or "PROPERTY_DEFINITION" in t
                for t in sf.type_names),
            "shape_representation_relationships":
                int(len(sf.by_type("SHAPE_REPRESENTATION_RELATIONSHIP"))),
        },
        "structure": {
            "products": len(asm.nodes),
            "roots": len(asm.roots),
            "nauo": int(len(sf.by_type("NEXT_ASSEMBLY_USAGE_OCCURRENCE"))),
            # Was der Baumaufbau liegen gelassen hat -- in einer gesunden
            # Datei beides null. Gehoert in den anonymisierten Bericht,
            # weil sich damit ohne die Datei selbst sagen laesst, ob
            # fehlende oder verstreute Teile eine Strukturfrage sind.
            "nauo_unresolved": man.stats.get("nauo_unresolved", 0),
            "nauo_without_transform": man.stats.get(
                "nauo_without_transform", 0),
            # Welche Reihenfolge der REPRESENTATION_RELATIONSHIP der
            # Exporter schreibt. Gehoert in den Bericht, weil sich daran
            # ohne die Datei sagen laesst, ob die Platzierungen invers
            # herauskaemen.
            "relations_child_first": man.stats.get("relations_child_first", 0),
            "relations_child_second": man.stats.get("relations_child_second", 0),
            "relations_ambiguous": man.stats.get("relations_ambiguous", 0),
            "leaf_occurrences": man.stats.get("occurrences"),
            "max_depth": max(depths) if depths else 0,
            "mean_depth": round(float(np.mean(depths)), 2) if depths else 0,
            "max_branching": max(branching) if branching else 0,
        },
        "geometry": {
            "solids_analysed": man.stats.get("solids"),
            "parts_without_geometry": man.stats.get("parts_without_geometry"),
            "model_extent_mm": man.stats.get("model_extent_mm"),
        },
        "dedup": {
            "prototypes": len(man.prototypes),
            "instances": len(man.instances),
            "reduction_percent": round(
                100 * (1 - len(man.prototypes) / max(len(man.instances), 1)), 1),
            "group_size_histogram": dict(sorted(Counter(group_sizes).items())),
            "largest_group": max(group_sizes) if group_sizes else 0,
            "degenerate_frames": sum(1 for p in man.prototypes
                                     if p.get("degenerate_frame")),
            "mirrored_instances": sum(1 for i in man.instances
                                      if i.get("mirrored")),
            "rotated_instances": sum(1 for i in man.instances
                                     if i.get("angle_deg", 0) > 0.5),
            "error_histogram": _error_histogram(errors),
            "max_error_mm": round(max(errors), 6) if errors else 0.0,
            "not_confident": sum(1 for i in man.instances
                                 if not i.get("confident", True)),
        },
        "timings_s": man.stats.get("timings_s"),
        "total_seconds": round(time.time() - t0, 2),
        "warnings": man.warnings + _environment_warnings(man),
    }

    if include_sizes:
        report["geometry"]["prototype_size_histogram"] = _decade_histogram(
            [p["diagonal"] for p in man.prototypes])
        report["geometry"]["faces_histogram"] = dict(sorted(
            Counter(min(p["faces"], 1000) // 10 * 10 for p in man.prototypes).items()))

    return report


def to_text(report: Dict) -> str:
    """Kurzfassung fuers Terminal."""
    f, e, s = report["file"], report["entities"], report["structure"]
    g, d = report["geometry"], report["dedup"]
    lines = [
        "STEP0 DIAGNOSE (anonymisiert - keine Namen, Pfade oder Koordinaten)",
        f"  Datei      : {f['size_mb']} MB, Schema {f['step_schema'][:40]}",
        f"  Exporter   : {f['exporter']}",
        f"  Einheit    : {f['declared_unit_mm']} mm",
        f"  Entities   : {e['total']:,} ({e['distinct_types']} Typen), "
        f"{e['references']:,} Referenzen",
        f"  Struktur   : {s['products']} Produkte, {s['nauo']} NAUO, "
        f"Tiefe max {s['max_depth']}, Verzweigung max {s['max_branching']}",
        f"  Platzierung: {s.get('nauo_unresolved', 0)} NAUO ohne Produkt "
        f"(Teile fehlen), {s.get('nauo_without_transform', 0)} ohne "
        f"Transformation (Teile stehen an ihrer Modellierlage)",
        f"  Relationen : rep_1=Kind {s.get('relations_child_first', 0)}, "
        f"rep_2=Kind {s.get('relations_child_second', 0)}, "
        f"unklar {s.get('relations_ambiguous', 0)}",
        f"  Geometrie  : {g['solids_analysed']} Solids, "
        f"{g['parts_without_geometry']} ohne Geometrie, "
        f"Ausdehnung {g['model_extent_mm']} mm",
        f"  Dedup      : {d['instances']} Instanzen -> {d['prototypes']} Prototypen "
        f"({d['reduction_percent']} % Reduktion), groesste Gruppe {d['largest_group']}x",
        f"  Rotationen : {d['rotated_instances']}, gespiegelt {d['mirrored_instances']}, "
        f"entartete Frames {d['degenerate_frames']}",
        f"  Fehler     : max {d['max_error_mm']} mm, unsicher {d['not_confident']}",
        f"  Laufzeit   : {report['total_seconds']} s",
    ]
    for w in report["warnings"]:
        lines.append(f"  ! {w}")
    return "\n".join(lines)


def run(path: str, out: Optional[str] = None, include_sizes: bool = True) -> Dict:
    rep = build(path, include_sizes=include_sizes)
    print(to_text(rep))
    if out:
        Path(out).write_text(json.dumps(rep, indent=1, ensure_ascii=False),
                             encoding="utf-8")
        print(f"\nBericht geschrieben: {out}")
    return rep
