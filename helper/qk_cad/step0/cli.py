"""
step0.cli -- Kommandozeile.

    python -m step0 info      datei.stp
    python -m step0 tree      datei.stp [--depth 3]
    python -m step0 run       datei.stp -o ausgabe/ [--up Y] [--rules regeln.json]
    python -m step0 split     datei.stp -o chunks/ [--depth 1]
    python -m step0 alias     ausgabe/manifest.json --set <fingerprint>=<Name>

`run` ist der Normalfall: erzeugt Manifest, Partikelwolke, Prototyp-Chunks
und Bericht in einem Durchgang.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .assembly import Assembly
from .manifest import AliasMap, Manifest
from .parser import StepFile
from . import diag as diag_mod
from . import guard as guard_mod
from .pipeline import analyse, run, verify
from .split import split_node


def _cmd_info(args) -> int:
    with StepFile(args.file) as sf:
        s = sf.summary()
        print(f"Datei        : {s['path']}")
        print(f"Schema       : {s['schema']}")
        print(f"Exporter     : {s['exporter']}")
        print(f"Zeitstempel  : {sf.timestamp}")
        print(f"Entities     : {s['entities']:,}")
        print(f"Referenzen   : {s['references']:,}")
        asm = Assembly(sf)
        print(f"Einheit      : {asm.unit_mm} mm")
        print(f"Produkte     : {len(asm.nodes)}")
        print(f"Wurzeln      : {len(asm.roots)}")
        nauo = len(sf.by_type('NEXT_ASSEMBLY_USAGE_OCCURRENCE'))
        mapped = len(sf.by_type('MAPPED_ITEM'))
        print(f"Instanzen    : {nauo} NAUO, {mapped} MAPPED_ITEM")
        top = sorted(sf.type_histogram(range(sf.n)).items(),
                     key=lambda x: -x[1])[:8]
        print("Haeufigste Entities: " + ", ".join(f"{k}={v}" for k, v in top))
    return 0


def _cmd_tree(args) -> int:
    with StepFile(args.file) as sf:
        for line in Assembly(sf).tree_lines(max_depth=args.depth):
            print(line)
    return 0


def _cmd_run(args) -> int:
    rules = None
    if args.rules:
        rules = json.loads(Path(args.rules).read_text(encoding="utf-8"))
    fmts = tuple(args.formats.split(","))
    try:
        run(args.file, args.out, up=args.up, formats=fmts, rules=rules,
            tol_spectrum=args.tol, tol_confirm=args.tol,
            proto_frame=args.proto_frame,
            split_solids=args.split_solids,
            memory_guard=not args.no_guard, reserve_gb=args.reserve_gb,
            write_prototypes=not args.no_prototypes)
    except guard_mod.MemoryGuardError as exc:
        print(str(exc))
        return 2
    print(f"\nGeschrieben nach: {args.out}")
    return 0


def _cmd_split(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with StepFile(args.file) as sf:
        asm = Assembly(sf)
        targets = []

        def collect(pd, depth):
            node = asm.nodes[pd]
            if depth == args.depth or not node.children:
                targets.append(pd)
                return
            for c, _T, _l in node.children:
                collect(c, depth + 1)

        for r in asm.roots:
            collect(r, 0)

        seen = set()
        for i, pd in enumerate(targets):
            if pd in seen:
                continue
            seen.add(pd)
            name = (asm.nodes[pd].name or f"node{pd}")
            safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in name)
            path = str(out / f"{i:03d}_{safe}.stp")
            split_node(sf, asm, pd, path)
            print(f"  {path}")
    print(f"\n{len(seen)} Chunks geschrieben.")
    return 0


def _cmd_verify(args) -> int:
    r = verify(args.file, tol=args.tol)
    return 0 if r["max_error_mm"] <= args.tol else 1


def _cmd_diag(args) -> int:
    diag_mod.run(args.file, out=args.out, include_sizes=not args.no_sizes)
    return 0


def _cmd_alias(args) -> int:
    man = Manifest.load(args.manifest)
    alias_path = str(Path(args.manifest).with_name("aliases.json"))
    am = AliasMap(alias_path)
    if args.set:
        for pair in args.set:
            fp, _, name = pair.partition("=")
            am.set(fp.strip(), name.strip())
        am.save()
        print(f"Alias-Map aktualisiert: {alias_path}")
    for p in man.prototypes:
        cur = am.get(p["fingerprint"]) or p["cad_name"]
        print(f"  {p['fingerprint']}  {p['count']:5d}x  {cur}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="step0", description="Textbasierte STEP-Analyse ohne CAD-Kernel")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("info", help="Kopfdaten und Statistik")
    p.add_argument("file")
    p.set_defaults(fn=_cmd_info)

    p = sub.add_parser("tree", help="Baugruppenbaum anzeigen")
    p.add_argument("file")
    p.add_argument("--depth", type=int, default=99)
    p.set_defaults(fn=_cmd_tree)

    p = sub.add_parser("run", help="Vollstaendige Stufe-0-Analyse")
    p.add_argument("file")
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--up", default="Z", choices=["Z", "Y"],
                   help="Achsenkonvention der Ausgabe (Y fuer Y-up-Programme)")
    p.add_argument("--proto-frame", default="cad",
                   choices=["cad", "assembly", "principal"],
                   help="Frame, auf das die Prototypen genullt werden. "
                        "'cad' behaelt die Ausrichtung aus der STEP-Datei "
                        "und zentriert nur (bearbeitbar); 'principal' nullt "
                        "auf die Hauptachsen wie frueher; 'assembly' dreht "
                        "jeden Prototyp in seine haeufigste achsparallele "
                        "Einbaulage (ab 1.63.1). Die Weltlage ist in allen "
                        "Faellen dieselbe.")
    p.add_argument("--split-solids", action="store_true",
                   help="Produkte, die mehrere getrennte Koerper enthalten "
                        "(Mehrkoerperteile, zusammengefasste Baugruppen), in "
                        "Einzelteile zerlegen. Jeder Koerper wird ein eigener "
                        "Prototyp mit eigener Lage.")
    p.add_argument("--tol", type=float, default=0.05,
                   help="Toleranz [mm] fuer Duplikatvergleich")
    p.add_argument("--rules", help="JSON-Datei mit Filterregeln")
    p.add_argument("--formats", default="npz,json",
                   help="Partikelformate: npz,json,csv,bin")
    p.add_argument("--no-prototypes", action="store_true",
                   help="keine Prototyp-STEPs schreiben")
    p.add_argument("--no-guard", action="store_true",
                   help="Speicherpruefung ueberspringen (auf eigenes Risiko)")
    p.add_argument("--reserve-gb", type=float, default=2.0,
                   help="Arbeitsspeicher, der frei bleiben soll")
    p.set_defaults(fn=_cmd_run)

    p = sub.add_parser("split", help="Datei in Baugruppen-Chunks zerlegen")
    p.add_argument("file")
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--depth", type=int, default=1,
                   help="Baumtiefe, auf der geschnitten wird")
    p.set_defaults(fn=_cmd_split)

    p = sub.add_parser("verify", help="Integritaetspruefung der Rekonstruktion")
    p.add_argument("file")
    p.add_argument("--tol", type=float, default=0.01)
    p.set_defaults(fn=_cmd_verify)

    p = sub.add_parser("diag", help="Anonymisierter Diagnosebericht (teilbar)")
    p.add_argument("file")
    p.add_argument("-o", "--out", help="JSON-Datei fuer den Bericht")
    p.add_argument("--no-sizes", action="store_true",
                   help="auch Groessenhistogramme weglassen")
    p.set_defaults(fn=_cmd_diag)

    p = sub.add_parser("alias", help="Alias-Map anzeigen/pflegen")
    p.add_argument("manifest")
    p.add_argument("--set", action="append", metavar="FP=NAME")
    p.set_defaults(fn=_cmd_alias)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
