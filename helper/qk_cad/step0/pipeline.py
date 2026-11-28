"""
step0.pipeline -- Orchestrierung der Stufe 0.

Fasst die Einzelschritte zu einem Durchlauf zusammen:

    STEP-Text  ->  Struktur  ->  Merkmale  ->  Duplikate  ->  Manifest
                                                          ->  Partikelwolke
                                                          ->  Prototyp-Chunks

Alles ohne CAD-Kernel. Die Ergebnisse landen in einem Ausgabeordner, der als
alleinige Schnittstelle zu den nachgelagerten Stufen dient.

Ausgabestruktur
---------------
    <out>/manifest.json         Baum, Prototypen, Instanzen, Regeln, Warnungen
    <out>/particles.npz|json    Instanzwolke inkl. Item Map
    <out>/aliases.json          menschliche Namen je Fingerprint (persistent)
    <out>/prototypes/proto_0000/part.stp
    <out>/report.txt            Kurzbericht des Laufs
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import guard as guard_mod
from . import particles as particles_mod
from .assembly import Assembly
from .dedup import ProtoGroup, group_parts, report
from .geometry import PartGeometry, analyse_part
from .manifest import AliasMap, Manifest, build_manifest
from .parser import StepFile
from .split import split_prototypes


class Stage0Result:
    def __init__(self, sf: StepFile, asm: Assembly, parts: List[PartGeometry],
                 groups: List[ProtoGroup], manifest: Manifest,
                 timings: Dict[str, float]):
        self.sf = sf
        self.assembly = asm
        self.parts = parts
        self.groups = groups
        self.manifest = manifest
        self.timings = timings


def analyse(path: str,
            tol_spectrum: float = 0.05,
            tol_confirm: float = 0.05,
            separate_mirrors: bool = True,
            proto_frame: str = "cad",
            split_solids: bool = False,
            alias_path: Optional[str] = None,
            rules: Optional[Sequence[Dict]] = None,
            memory_guard: bool = True,
            reserve_gb: float = 2.0,
            verbose: bool = True) -> Stage0Result:
    """Fuehrt die komplette Textanalyse einer STEP-Datei durch.

    Mit `memory_guard` wird vorab geprueft, ob der Arbeitsspeicher reicht.
    Das schuetzt das Wirtsprogramm -- laeuft die Analyse in dessen
    Prozess, ein Ueberlauf wuerde die geoeffnete Szene mitreissen.
    """
    t: Dict[str, float] = {}
    t0 = time.time()

    if memory_guard:
        info = guard_mod.check(path, reserve_gb=reserve_gb)
        if verbose and info.get("message"):
            print(info["message"])

    sf = StepFile(path)
    t["parse"] = time.time() - t0

    t1 = time.time()
    asm = Assembly(sf)
    t["assembly"] = time.time() - t1

    t2 = time.time()
    leaves = asm.leaves_with_occ()
    occurrences: Dict[int, List] = {}
    parts: List[PartGeometry] = []
    empty: List[str] = []
    seen: set = set()
    geteilt = 0                       # Produkte, die aufgeteilt wurden
    for pd, W, path_names, occ_key in leaves:
        node = asm.nodes[pd]
        if node.shape is None:
            continue
        occurrences.setdefault(pd, []).append((W, path_names, occ_key))
        if pd in seen:
            continue
        seen.add(pd)

        # Mehrkoerperteile aufteilen. `pd` bleibt bei jedem Stueck
        # dasselbe -- die Vorkommen des Produkts gelten fuer alle seine
        # Koerper, und damit bleibt die Vorkommensliste unangetastet.
        stuecke = asm.solids_of(pd) if split_solids else []
        if len(stuecke) > 1:
            geteilt += 1
            breite = len(str(len(stuecke)))
            gefunden = 0
            for k, solid in enumerate(stuecke, 1):
                teil = analyse_part(
                    sf, pd, [solid],
                    "%s_%0*d" % (node.name or f"pd{pd}", breite, k),
                    solid=solid)
                if teil is not None:
                    parts.append(teil)
                    gefunden += 1
            if not gefunden:
                empty.append(node.name or f"pd{pd}")
            continue

        g = analyse_part(sf, pd, node.shapes or [node.shape], node.name)
        if g is not None:
            parts.append(g)
        else:
            empty.append(node.name or f"pd{pd}")
    t["features"] = time.time() - t2

    # Farben -- ein Durchgang ueber alle STYLED_ITEMs, dann je Teil die
    # Frage, welche gestylten Ziele in seiner Huelle liegen.
    t2b = time.time()
    farben = None
    coloured = 0
    try:
        from .colours import ColourTable
        farben = ColourTable(sf)
        if farben.by_target:
            for teil in parts:
                roots = [teil.solid] if teil.solid is not None else None
                if roots is None:
                    node = asm.nodes.get(teil.pd) if hasattr(asm.nodes, "get") else asm.nodes[teil.pd]
                    roots = (node.shapes or [node.shape]) if node else []
                teil.colour = farben.colour_of(roots)
                if teil.colour is not None:
                    coloured += 1
    except Exception as exc:
        if verbose:
            print("Farben nicht lesbar: %s" % exc)
    t["colours"] = time.time() - t2b

    t3 = time.time()
    groups = group_parts(parts, tol_spectrum=tol_spectrum,
                         tol_confirm=tol_confirm,
                         separate_mirrors=separate_mirrors)
    t["dedup"] = time.time() - t3

    stats = dict(sf.summary())
    stats["solids"] = len(parts)
    stats["split_solids"] = bool(split_solids)
    stats["products_split"] = geteilt
    stats["parts_without_geometry"] = len(empty)
    stats["colours"] = dict(farben.stats() if farben else {},
                            parts_coloured=coloured, parts=len(parts))
    stats["occurrences"] = len(leaves)
    stats["leaf_occurrences"] = len(leaves)
    stats["timings_s"] = {k: round(v, 3) for k, v in t.items()}

    # Groessenplausibilitaet: eine Maschine, die 6 km oder 0,2 mm gross ist,
    # deutet fast immer auf eine falsch deklarierte Einheit hin (Faktor 25,4
    # zwischen Zoll und Millimeter ist der Klassiker). Der Parser liest, was
    # dasteht -- diese Pruefung macht den Verdacht sichtbar, bevor die Daten
    # in der DCC landen.
    extent_mm = 0.0
    if parts:
        lo = np.full(3, np.inf); hi = np.full(3, -np.inf)
        for pd_, occ_list in occurrences.items():
            for W, *_rest in occ_list:
                lo = np.minimum(lo, W[:, 3]); hi = np.maximum(hi, W[:, 3])
        span = float(np.linalg.norm(hi - lo)) * asm.unit_mm
        biggest = max(p.diagonal for p in parts) * asm.unit_mm
        extent_mm = max(span, biggest)

    man = build_manifest(
        source=path, step_schema=sf.schema, exporter=sf.exporter,
        unit_mm=asm.unit_mm, tree_lines=asm.tree_lines(), groups=groups,
        occurrences=occurrences, stats=stats,
        assemblies=asm.assembly_occurrences(),
        aliases=AliasMap(alias_path) if alias_path else None,
        rules=rules, tol_confirm=tol_confirm,
        proto_frame=proto_frame)

    if asm.unit_warning:
        man.warnings.append(asm.unit_warning)
    if abs(asm.unit_mm - 1.0) > 1e-9:
        # Nicht-Millimeter ist selten und lohnt immer einen Blick: identische
        # Rohkoordinaten mit abweichender Einheitendeklaration sind der
        # haeufigste Weg, wie ein Faktor 25.4 unbemerkt in die Szene kommt.
        man.warnings.append(
            f"Datei deklariert {asm.unit_mm} mm je Einheit (nicht Millimeter). "
            f"Ausgaben sind umgerechnet; Ausdehnung {extent_mm:.1f} mm, bei "
            f"Millimeter-Annahme waere sie {extent_mm / asm.unit_mm:.1f} mm.")
    if extent_mm and not (0.5 <= extent_mm <= 500_000):
        man.warnings.append(
            f"Modellausdehnung {extent_mm:.1f} mm wirkt unplausibel bei "
            f"Einheit {asm.unit_mm} mm -- Einheitendeklaration der Datei pruefen "
            f"(Faktor 25.4 waere {extent_mm / 25.4:.1f} mm).")
    if geteilt:
        man.warnings.append(
            f"{geteilt} Produkte enthielten mehrere Koerper und wurden in "
            f"Einzelteile zerlegt (step0_split_solids). Ohne die Aufteilung "
            f"waeren sie je EIN Mesh geworden.")
    if empty:
        man.warnings.append(
            f"{len(empty)} Teile ohne auffindbare Geometrie "
            f"(z.B. {', '.join(empty[:3])}) -- Exporter-Struktur pruefen.")

    # Was der Baumaufbau liegen gelassen hat. Beides ist in einer
    # gesunden Datei null, und beides erklaert je ein Bild in der Szene.
    man.stats["nauo_total"] = getattr(asm, "nauo_total", 0)
    man.stats["nauo_unresolved"] = getattr(asm, "nauo_unresolved", 0)
    man.stats["nauo_without_transform"] = getattr(
        asm, "nauo_without_transform", 0)
    man.stats["relations_child_first"] = getattr(asm, "relations_child_first", 0)
    man.stats["relations_child_second"] = getattr(asm, "relations_child_second", 0)
    man.stats["relations_ambiguous"] = getattr(asm, "relations_ambiguous", 0)
    if getattr(asm, "relations_ambiguous", 0):
        man.warnings.append(
            f"{asm.relations_ambiguous} Platzierungen: Richtung der "
            f"REPRESENTATION_RELATIONSHIP nicht bestimmbar -- es wurde "
            f"'rep_1 = Kind' angenommen. Stehen Teile gespiegelt um den "
            f"Ursprung, ist das die Stelle.")
    if getattr(asm, "nauo_unresolved", 0):
        beispiele = ", ".join(getattr(asm, "unresolved_examples", [])[:3])
        man.warnings.append(
            f"{asm.nauo_unresolved} von {asm.nauo_total} Platzierungen "
            f"(NAUO) liessen sich keinem Produkt zuordnen"
            + (f" (z.B. {beispiele})" if beispiele else "")
            + " -- diese Teile FEHLEN in der Szene. Meist ein Untertyp "
              "der PRODUCT_DEFINITION, den der Exporter schreibt.")
    if getattr(asm, "nauo_without_transform", 0):
        man.warnings.append(
            f"{asm.nauo_without_transform} von {asm.nauo_total} "
            f"Platzierungen haben keine eigene Transformation "
            f"(CONTEXT_DEPENDENT_SHAPE_REPRESENTATION fehlt). Diese Teile "
            f"stehen an ihrer MODELLIERLAGE statt an ihrem Einbauort -- in "
            f"der Szene sieht das aus wie verstreute Teile.")
    man.stats["model_extent_mm"] = round(extent_mm, 2)

    t["total"] = time.time() - t0
    if verbose:
        for line in man.summary_lines():
            print(line)
        print()
        for line in report(groups, tol_confirm, total_occurrences=len(leaves)):
            print(line)
        for w in man.warnings:
            print(f"  ! {w}")
        print(f"\nLaufzeit: {t['total']:.2f} s  "
              f"(parse {t['parse']:.2f} | struktur {t['assembly']:.2f} | "
              f"merkmale {t['features']:.2f} | dedup {t['dedup']:.2f})")

    return Stage0Result(sf, asm, parts, groups, man, t)


def run(path: str, out_dir: str,
        up: str = "Z",
        write_prototypes: bool = True,
        formats: Sequence[str] = ("npz", "json"),
        **kwargs) -> Stage0Result:
    """Kompletter Stufe-0-Lauf inklusive aller Ausgabedateien."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    alias_path = kwargs.pop("alias_path", str(out / "aliases.json"))

    res = analyse(path, alias_path=alias_path, **kwargs)
    res.manifest.save(str(out / "manifest.json"))

    ps = particles_mod.from_manifest(res.manifest, up=up)
    if "npz" in formats:
        ps.save_npz(str(out / "particles.npz"))
    if "json" in formats:
        ps.save_json(str(out / "particles.json"))
    if "csv" in formats:
        ps.save_csv(str(out / "particles.csv"))
    if "bin" in formats:
        ps.save_bin(str(out / "particles.bin"))

    # Alias-Map anlegen/fortschreiben, damit sie beim naechsten Lauf greift
    am = AliasMap(alias_path)
    for p in res.manifest.prototypes:
        if p["fingerprint"] not in am.data:
            am.set(p["fingerprint"], p.get("alias") or p["cad_name"],
                   note="automatisch aus CAD-Namen uebernommen",
                   cad_name=p["cad_name"])
    am.save(alias_path)

    if write_prototypes:
        split_prototypes(res.sf, res.assembly, res.groups,
                         str(out / "prototypes"))

    lines = res.manifest.summary_lines() + [""] + report(res.groups)
    lines += ["", f"Partikel: {len(ps)}  |  Achse oben: {ps.up}"]
    (out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return res


def verify(path: str, tol: float = 0.01, verbose: bool = True,
           **kwargs) -> Dict[str, float]:
    """Integritaetspruefung ohne Referenzdaten.

    Baut die Szene aus Prototypen + geschaetzten Transformationen wieder auf
    und vergleicht sie punktweise mit der Originalgeometrie an ihrer echten
    Einbaulage. Das prueft in einem Rutsch:

      * Duplikaterkennung (wurde wirklich dasselbe Teil gruppiert?)
      * kanonisches Frame (Nullen und Zurueckdrehen konsistent?)
      * Instanz-Transformationen (Position UND Rotation korrekt?)
      * Baum-Akkumulation und Einheitenumrechnung

    Rueckgabe: Kennzahlen; `max_error_mm` ist das Guetemass. Werte nahe 0
    bedeuten, dass die Partikelwolke die Baugruppe exakt reproduziert.
    """
    res = analyse(path, verbose=False, **kwargs)
    asm, sf = res.assembly, res.sf
    u = res.manifest.unit_mm

    geom = {g.prototype.pd: g.prototype for g in res.groups}
    proto_of: Dict[int, int] = {}
    for g in res.groups:
        for m in g.members:
            proto_of[m.pd] = g.index
    by_index = {g.index: g for g in res.groups}

    part_points: Dict[int, np.ndarray] = {p.pd: p.points for p in res.parts}

    # Vorkommen in derselben Reihenfolge wie beim Manifestbau aufbauen,
    # damit jede Instanz mit IHRER Einbaulage verglichen wird (ein Teil kann
    # im Baum vielfach vorkommen).
    occ: Dict[int, List] = {}
    for pd2, Wc, _p in asm.leaves_with_world():
        if asm.nodes[pd2].shape is not None:
            occ.setdefault(pd2, []).append(Wc)

    errors: List[float] = []
    checked = 0
    for inst in res.manifest.instances:
        pd = inst["pd"]
        g = by_index.get(inst["prototype"])
        if g is None or pd not in part_points:
            continue
        proto = g.prototype
        # Rekonstruktion: genullter Prototyp -> Instanzmatrix
        canonical = ((proto.points - proto.centroid) @ proto.axes) * u
        M = np.asarray(inst["matrix"], float)
        rebuilt = canonical @ M[:, :3].T + M[:, 3]

        # Original: eigene Punkte des Teils an seiner Einbaulage
        occs = occ.get(pd, [])
        oi = inst.get("occurrence", 0)
        if oi >= len(occs):
            continue
        W = occs[oi]
        original = (part_points[pd] @ W[:, :3].T + W[:, 3]) * u

        a = np.sort(rebuilt, axis=0)
        b = np.sort(original, axis=0)
        errors.append(float(np.abs(a - b).max()))
        checked += 1

    ok = checked > 0
    out = {
        "ok": ok,
        "instances_checked": checked,
        "max_error_mm": max(errors) if errors else 0.0,
        "mean_error_mm": float(np.mean(errors)) if errors else 0.0,
        "prototypes": len(res.groups),
        "instances": len(res.manifest.instances),
    }
    if verbose:
        print(f"Geprueft   : {checked} Instanzen aus {len(res.groups)} Prototypen")
        if not ok:
            # Ohne geprueffte Instanz ist ein Fehler von 0 mm bedeutungslos --
            # das waere ein stilles Bestehen bei faktisch leerem Ergebnis.
            print("Ergebnis   : FEHLGESCHLAGEN -- keine Geometrie gefunden.")
            for w in res.manifest.warnings:
                print(f"  ! {w}")
            return out
        print(f"Max. Fehler: {out['max_error_mm']:.6f} mm")
        print(f"Mittel     : {out['mean_error_mm']:.6f} mm")
        print("Ergebnis   : " + ("BESTANDEN" if out["max_error_mm"] <= tol
                                 else "ABWEICHUNG -- Manifest pruefen"))
        for w in res.manifest.warnings:
            print(f"  ! {w}")
    return out
