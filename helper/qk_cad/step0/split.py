"""
step0.split -- STEP-Dateien zerschneiden, ohne CAD-Kernel.

Schreibt einen Teilbaum (Baugruppe oder einzelnes Teil) als eigenstaendige
STEP-Datei. Die Geometrie-Entities werden UNVERAENDERT uebernommen -- es wird
nichts neu berechnet und nichts toleranzbehaftet konvertiert. Das Ergebnis ist
verlustfrei.

Nutzen:
  * Riesenbaugruppen in handliche Chunks zerlegen, die parallel (auf allen
    Kernen oder mehreren Rechnern) durch die Kernel-Stufe laufen koennen.
  * Je Prototyp genau eine kleine Datei erzeugen, die anschliessend vermesht
    wird -- statt die gesamte Maschine zu laden.
  * Nicht benoetigte Baugruppen von vornherein aussparen.

Wichtig fuer die Auswahl der Entities: Die Produktstruktur verweist von OBEN
nach UNTEN (SHAPE_DEFINITION_REPRESENTATION -> PRODUCT_DEFINITION_SHAPE ->
PRODUCT_DEFINITION). Eine reine Huelle ab der PRODUCT_DEFINITION erfasst diese
verbindenden Entities daher NICHT -- sie muessen ueber Rueckwaertsindizes
gezielt ergaenzt werden. Sonst enthaelt der Chunk zwar alle Flaechen, aber kein
Produkt, dem sie zugeordnet sind (und CAD-Programme zeigen eine leere Datei).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .assembly import Assembly
from .parser import StepFile

_HEADER = """ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('{desc}'),'2;1');
FILE_NAME('{name}','{ts}',('step0'),('{org}'),
  'qk_cad splitter','{src}','');
FILE_SCHEMA(('{schema}'));
ENDSEC;
DATA;
"""

_FOOTER = "ENDSEC;\nEND-ISO-10303-21;\n"


class BackIndex:
    """Rueckwaertsindizes der Produktstruktur (einmal je Datei aufbauen)."""

    def __init__(self, sf: StepFile):
        self.sf = sf
        self.pd_to_sdr: Dict[int, List[int]] = {}
        self.pd_to_pds: Dict[int, List[int]] = {}
        self.nauo_to_cdsr: Dict[int, List[int]] = {}
        self.product_to_prpc: Dict[int, List[int]] = {}

        for s in sf.by_type("PRODUCT_DEFINITION_SHAPE"):
            s = int(s)
            for pd in sf.refs_of_type(s, "PRODUCT_DEFINITION"):
                self.pd_to_pds.setdefault(pd, []).append(s)

        for s in sf.by_type("SHAPE_DEFINITION_REPRESENTATION"):
            s = int(s)
            for pds in sf.refs_of_type(s, "PRODUCT_DEFINITION_SHAPE"):
                for pd in sf.refs_of_type(pds, "PRODUCT_DEFINITION"):
                    self.pd_to_sdr.setdefault(pd, []).append(s)

        for c in sf.by_type("CONTEXT_DEPENDENT_SHAPE_REPRESENTATION"):
            c = int(c)
            for r in sf.refs(c):
                r = int(r)
                t = sf.type_of(r)
                if t == "NEXT_ASSEMBLY_USAGE_OCCURRENCE":
                    self.nauo_to_cdsr.setdefault(r, []).append(c)
                elif t == "PRODUCT_DEFINITION_SHAPE":
                    for n in sf.refs_of_type(r, "NEXT_ASSEMBLY_USAGE_OCCURRENCE"):
                        self.nauo_to_cdsr.setdefault(n, []).append(c)

        for p in sf.by_type("PRODUCT_RELATED_PRODUCT_CATEGORY"):
            p = int(p)
            for prod in sf.refs_of_type(p, "PRODUCT"):
                self.product_to_prpc.setdefault(prod, []).append(p)


def _context_entities(sf: StepFile) -> Set[int]:
    keep: Set[int] = set()
    for t in ("APPLICATION_PROTOCOL_DEFINITION", "APPLICATION_CONTEXT"):
        keep.update(int(i) for i in sf.by_type(t))
    return keep


def write_subset(sf: StepFile, nodes: Iterable[int], out_path: str,
                 description: str = "qk_cad subset",
                 name: str = "subset",
                 overrides: Optional[Dict[int, str]] = None) -> str:
    """Schreibt die angegebenen Entity-Indizes als gueltige STEP-Datei.

    `overrides` ersetzt den Text einzelner Entities. Gebraucht wird das
    beim Aufteilen eines Mehrkoerperteils: Die Repraesentation zaehlt
    ALLE Koerper des Produkts auf, in der Teildatei steht aber nur einer.
    Ohne Ersatztext blieben zehn Verweise ins Leere stehen, und der
    Kernel laedt eine solche Datei nicht.
    """
    overrides = overrides or {}
    idx = sorted(set(int(i) for i in nodes) | _context_entities(sf))
    header = _HEADER.format(
        desc=description.replace("'", ""), name=name.replace("'", ""),
        ts=time.strftime("%Y-%m-%dT%H:%M:%S"),
        org="internal", src=Path(sf.path).name, schema=sf.schema)

    with open(out_path, "w", encoding="latin-1", newline="\r\n",
              errors="replace") as fh:
        fh.write(header)
        for i in idx:
            text = overrides.get(i)
            if text is None:
                text = sf.text(i).strip()
            fh.write(f"#{int(sf.ids[i])} = {text};\n")
        fh.write(_FOOTER)
    return out_path


def _linking_relationships(sf: StepFile, reps: Iterable[int]) -> Set[int]:
    """SRR-Entities, die die Repraesentationen eines Teils verbinden.

    Sie werden mitgeschrieben, damit die Teiledatei dieselbe Struktur hat
    wie das Original -- ohne sie stuenden zwei unverbundene
    Repraesentationen in der Datei.
    """
    wanted = {int(r) for r in reps}
    if not wanted:
        return set()
    out: Set[int] = set()
    for r in sf.by_type("SHAPE_REPRESENTATION_RELATIONSHIP"):
        r = int(r)
        if sf.contains(r, b"REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION"):
            continue                      # Baugruppen-Einbau, nicht Geometrie
        refs = {int(x) for x in sf.refs(r)}
        if len(refs & wanted) >= 2:
            out.add(r)
    return out


def _part_nodes(sf: StepFile, bi: BackIndex, pd: int,
                asm: Optional[Assembly] = None) -> Set[int]:
    """Alle Entities, die ein einzelnes Teil vollstaendig beschreiben."""
    roots: List[int] = [pd]
    roots += bi.pd_to_pds.get(pd, [])
    roots += bi.pd_to_sdr.get(pd, [])
    for f in sf.refs_of_type(pd, "PRODUCT_DEFINITION_FORMATION",
                             "PRODUCT_DEFINITION_FORMATION_WITH_SPECIFIED_SOURCE"):
        for prod in sf.refs_of_type(f, "PRODUCT"):
            roots += bi.product_to_prpc.get(prod, [])

    # Die eigentliche Geometrie ausdruecklich dazunehmen.
    #
    # Eine transitive Huelle folgt Verweisen nur VORWAERTS. Exporter wie
    # ST-Developer/Autodesk haengen an die PRODUCT_DEFINITION aber nur
    # eine leere SHAPE_REPRESENTATION und verbinden die Geometrie ueber
    # eine SHAPE_REPRESENTATION_RELATIONSHIP -- die auf beide Seiten
    # zeigt, selbst aber von niemandem referenziert wird. Vom Produkt aus
    # ist die Geometrie damit unerreichbar, und die geschriebene
    # Teiledatei enthaelt kein einziges ADVANCED_FACE, obwohl die Analyse
    # die Flaechen korrekt gezaehlt hat. Genau dieselbe Asymmetrie steckt
    # hinter der Verweiskaskade in assembly.py; `Assembly` hat die
    # Aufloesung bereits gemacht, hier wird sie nur benutzt.
    if asm is not None:
        node = asm.nodes.get(pd)
        if node is not None:
            shapes = [int(s) for s in (node.shapes or []) if s is not None]
            if node.shape is not None:
                shapes.append(int(node.shape))
            roots += shapes
            roots += sorted(_linking_relationships(sf, shapes))

    return sf.closure(roots)


def _rep_with_one_solid(sf: StepFile, rep: int, solid: int) -> Optional[str]:
    """Text der Repraesentation, die NUR diesen einen Koerper auffuehrt.

    Aufbau in STEP:  TYP( name, ( posten... ), kontext ). Der Kontext ist
    die LETZTE Referenz -- an einer echten SolidWorks-Datei nachgesehen,
    nicht angenommen. Die Platzierung wird mitgenommen, damit die
    Repraesentation vollstaendig bleibt.
    """
    refs = [int(r) for r in sf.refs(rep)]
    if not refs:
        return None
    kontext = refs[-1]
    posten: List[int] = []
    achsen = sf.refs_of_type(rep, "AXIS2_PLACEMENT_3D")
    if achsen:
        posten.append(int(achsen[0]))
    posten.append(int(solid))
    if kontext in posten:                     # keine Posten erkennbar
        return None
    return "%s ( '%s', ( %s ), #%d )" % (
        sf.type_of(rep),
        (sf.first_string(rep) or "").replace("'", ""),
        ", ".join("#%d" % int(sf.ids[i]) for i in posten),
        int(sf.ids[kontext]))


def _solid_nodes(sf: StepFile, bi: BackIndex, pd: int, solid: int,
                 asm: Assembly) -> Tuple[Set[int], Dict[int, str]]:
    """Entities und Ersatztexte fuer EINEN Koerper eines Produkts.

    Der Produktrahmen (PRODUCT, PRODUCT_DEFINITION, Repraesentationen)
    kommt vollstaendig mit -- ohne ihn haette die Datei keine Wurzel, an
    der ein Kernel sie aufhaengen koennte. Die Huelle STOPPT aber an den
    Koerpern: Sonst zoege die Repraesentation die Geometrie aller elf
    Koerper nach sich, und die Teiledatei waere wieder das ganze Produkt.
    """
    roots: List[int] = [pd]
    roots += bi.pd_to_pds.get(pd, [])
    roots += bi.pd_to_sdr.get(pd, [])
    for f in sf.refs_of_type(pd, "PRODUCT_DEFINITION_FORMATION",
                             "PRODUCT_DEFINITION_FORMATION_WITH_SPECIFIED_SOURCE"):
        for prod in sf.refs_of_type(f, "PRODUCT"):
            roots += bi.product_to_prpc.get(prod, [])

    shapes: List[int] = []
    node = asm.nodes.get(pd)
    if node is not None:
        shapes = [int(s) for s in (node.shapes or []) if s is not None]
        if node.shape is not None and int(node.shape) not in shapes:
            shapes.append(int(node.shape))
    roots += shapes
    roots += sorted(_linking_relationships(sf, shapes))

    nodes = sf.closure(roots, stop_types=Assembly.SOLID_TYPES)
    # Die uebrigen Koerper stehen nach dem Stopp als nackte Entities in
    # der Menge -- ihre Schalen fehlen. Sie muessen raus, und die
    # Repraesentation darf sie nicht mehr nennen.
    andere = {int(s) for s in asm.solids_of(pd)} - {int(solid)}
    nodes -= andere
    nodes |= sf.closure([int(solid)])

    overrides: Dict[int, str] = {}
    for rep in shapes:
        if not any(int(s) in sf.refs(rep) for s in asm.solids_of(pd)):
            continue
        text = _rep_with_one_solid(sf, rep, solid)
        if text is not None:
            overrides[int(rep)] = text
    return nodes, overrides


def split_node(sf: StepFile, asm: Assembly, pd: int, out_path: str,
               include_children: bool = True,
               back: Optional[BackIndex] = None) -> Optional[str]:
    """Schreibt einen Baugruppen- oder Teileknoten als eigene STEP-Datei."""
    node = asm.nodes.get(pd)
    if node is None:
        return None
    bi = back or BackIndex(sf)

    subtree: List[int] = []
    stack = [pd]
    seen: Set[int] = set()
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        subtree.append(cur)
        n = asm.nodes.get(cur)
        if n and include_children:
            stack.extend(c for c, _T, _l in n.children)

    nodes: Set[int] = set()
    for p in subtree:
        nodes |= _part_nodes(sf, bi, p, asm)

    if include_children:
        inset = set(subtree)
        for n in sf.by_type("NEXT_ASSEMBLY_USAGE_OCCURRENCE"):
            n = int(n)
            pds = sf.refs_of_type(n, "PRODUCT_DEFINITION")
            if len(pds) >= 2 and pds[0] in inset and pds[1] in inset:
                nodes |= sf.closure([n])
                for c in bi.nauo_to_cdsr.get(n, []):
                    nodes |= sf.closure([c])

    label = node.name or f"pd{pd}"
    return write_subset(sf, nodes, out_path,
                        description=f"subassembly {label}", name=label)


def split_prototypes(sf: StepFile, asm: Assembly, groups: Sequence,
                     out_dir: str, prefix: str = "proto") -> List[str]:
    """Schreibt je Prototyp eine eigene STEP-Datei (Basis fuers Meshing).

    Die Dateien enthalten das Teil in ORIGINALER Lage. Das Nullen auf das
    kanonische Frame uebernimmt die Kernel-Stufe, die ohnehin fuers
    Defeaturing laeuft -- dort ist es robuster als eine Textmanipulation.
    Das Ziel-Frame (Schwerpunkt + Hauptachsen) steht im Manifest.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    bi = BackIndex(sf)
    written: List[str] = []
    for g in groups:
        pd = g.prototype.pd
        if pd not in asm.nodes:
            continue
        sub = out / f"{prefix}_{g.index:04d}"
        sub.mkdir(exist_ok=True)
        path = str(sub / "part.stp")
        solid = getattr(g.prototype, "solid", None)
        if solid is None:
            nodes, overrides = _part_nodes(sf, bi, pd, asm), None
        else:
            nodes, overrides = _solid_nodes(sf, bi, pd, int(solid), asm)
        write_subset(sf, nodes, path,
                     description=f"prototype {g.index}",
                     name=g.prototype.name or f"proto_{g.index}",
                     overrides=overrides)
        written.append(path)
    return written
