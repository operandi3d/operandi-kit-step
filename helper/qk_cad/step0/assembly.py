"""
step0.assembly -- Produktstruktur und Transformationen aus dem STEP-Text.

Baut aus den Entities den Baugruppenbaum:
    PRODUCT / PRODUCT_DEFINITION / NEXT_ASSEMBLY_USAGE_OCCURRENCE (NAUO)

und ermittelt fuer jede Instanz die relative Transformation. Unterstuetzt
beide gebraeuchlichen Mechanismen:

  1. CONTEXT_DEPENDENT_SHAPE_REPRESENTATION -> (REPRESENTATION_RELATIONSHIP_
     WITH_TRANSFORMATION) -> ITEM_DEFINED_TRANSFORMATION(#von, #nach)
  2. MAPPED_ITEM(#representation_map, #target)  mit
     REPRESENTATION_MAP(#mapping_origin, #mapped_representation)

Die Transformation ist jeweils  T = M(nach) @ inv(M(von)).

Alle Matrizen sind 3x4 (Rotation|Translation), Zeilen-Konvention:
    x_welt = R @ x_lokal + t
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .parser import StepFile

IDENTITY = np.hstack([np.eye(3), np.zeros((3, 1))])

#: PRODUCT_DEFINITION und ihre Untertypen.
#:
#: AP214 kennt `PRODUCT_DEFINITION_WITH_ASSOCIATED_DOCUMENTS` als echten
#: Untertyp, und mehrere Exporter (u.a. SolidWorks-Konfigurationen)
#: schreiben ihn. Wer nur auf den Grundtyp prueft, findet fuer solche
#: Teile weder einen Knoten noch die zweite PRODUCT_DEFINITION einer
#: NAUO -- die Platzierung wird uebersprungen, und das Teil taucht in der
#: Szene NIE auf. Ohne Meldung, denn aus Sicht des Baums hat es nie
#: existiert.
PD_TYPES = ("PRODUCT_DEFINITION",
            "PRODUCT_DEFINITION_WITH_ASSOCIATED_DOCUMENTS")

# Laengeneinheiten -> Faktor in Millimeter
_SI_PREFIX = {
    "": 1e3, "MILLI": 1.0, "CENTI": 10.0, "DECI": 100.0,
    "KILO": 1e6, "MICRO": 1e-3, "NANO": 1e-6,
}


# --------------------------------------------------------------------- Basics

def _cross3(a, b):
    """Kreuzprodukt zweier 3er-Tupel als Tupel.

    np.cross traegt fuer den 3-Vektor-Fall erheblichen Overhead
    (moveaxis/normalize_axis, ~75 us je Aufruf); bei zehntausenden
    Platzierungen dominiert das die gesamte Strukturphase. Die
    ausgeschriebene Form ist ~50x schneller.
    """
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def orthonormal_frame(axis: Optional[np.ndarray],
                      ref: Optional[np.ndarray]) -> np.ndarray:
    """Baut aus AXIS2_PLACEMENT_3D-Angaben eine orthonormale Rotationsmatrix.

    STEP erlaubt eine ref_direction, die nicht exakt senkrecht auf axis steht;
    sie wird hier per Gram-Schmidt orthogonalisiert (wie es CAD-Kernel tun).

    Bewusst ohne np.cross/np.linalg.norm: die Funktion laeuft einmal je
    AXIS2_PLACEMENT_3D, also zweimal je Instanz -- reine Skalararithmetik
    auf Tupeln ist hier um Groessenordnungen schneller als die numpy-
    Kleinstvektor-Maschinerie (gleiches Ergebnis, siehe test_convention).
    """
    from math import sqrt

    if axis is None:
        z0, z1, z2 = 0.0, 0.0, 1.0
    else:
        z0, z1, z2 = float(axis[0]), float(axis[1]), float(axis[2])
        nz = sqrt(z0 * z0 + z1 * z1 + z2 * z2)
        if nz > 1e-12:
            z0, z1, z2 = z0 / nz, z1 / nz, z2 / nz
        else:
            z0, z1, z2 = 0.0, 0.0, 1.0

    if ref is None:
        if abs(z0) > 0.9:
            x0, x1, x2 = 0.0, 1.0, 0.0
        else:
            x0, x1, x2 = 1.0, 0.0, 0.0
    else:
        x0, x1, x2 = float(ref[0]), float(ref[1]), float(ref[2])

    d = z0 * x0 + z1 * x1 + z2 * x2
    x0, x1, x2 = x0 - z0 * d, x1 - z1 * d, x2 - z2 * d
    nx = sqrt(x0 * x0 + x1 * x1 + x2 * x2)
    if nx < 1e-12:                       # entartet -> beliebige Senkrechte
        x0, x1, x2 = _cross3((z0, z1, z2), (0.0, 0.0, 1.0))
        nx = sqrt(x0 * x0 + x1 * x1 + x2 * x2)
        if nx < 1e-12:
            x0, x1, x2 = _cross3((z0, z1, z2), (0.0, 1.0, 0.0))
            nx = sqrt(x0 * x0 + x1 * x1 + x2 * x2)
    x0, x1, x2 = x0 / nx, x1 / nx, x2 / nx
    y0, y1, y2 = _cross3((z0, z1, z2), (x0, x1, x2))
    return np.array([[x0, y0, z0],
                     [x1, y1, z1],
                     [x2, y2, z2]])


def compose(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Verkettung zweier 3x4-Transformationen:  a nach b  ->  a @ b."""
    out = np.empty((3, 4))
    np.matmul(a[:, :3], b[:, :3], out=out[:, :3])
    out[:, 3] = a[:, :3] @ b[:, 3] + a[:, 3]
    return out


def invert(m: np.ndarray) -> np.ndarray:
    out = np.empty((3, 4))
    Rt = m[:, :3].T
    out[:, :3] = Rt
    out[:, 3] = -(Rt @ m[:, 3])
    return out


# ------------------------------------------------------------------- Assembly

@dataclass
class Node:
    """Ein Knoten der Produktstruktur (entspricht einer PRODUCT_DEFINITION)."""
    pd: int                                  # Entity-Index PRODUCT_DEFINITION
    product: int                             # Entity-Index PRODUCT
    name: str
    children: List[Tuple[int, np.ndarray, str]] = field(default_factory=list)
    shape: Optional[int] = None              # primaere *_REPRESENTATION
    shapes: List[int] = field(default_factory=list)   # alle Geometriequellen
    is_leaf: bool = True


class Assembly:
    """Produktstruktur einer STEP-Datei."""

    def __init__(self, sf: StepFile):
        self.sf = sf
        self.unit_warning: str = ""
        self.unit_mm = self._read_length_unit()
        self.nodes: Dict[int, Node] = {}
        self._build_products()
        self._build_shape_links()
        self._build_shapes()
        self._build_tree()

    # ------------------------------------------------------------- Einheiten

    def _si_length(self, i: int) -> Optional[float]:
        """SI_UNIT(...,.METRE.) -> Faktor in Millimeter."""
        m = re.search(r"SI_UNIT\s*\(\s*(?:\.([A-Z]+)\.|\$)\s*,\s*\.METRE\.",
                      self.sf.text(i))
        return _SI_PREFIX.get(m.group(1) or "", 1.0) if m else None

    def _resolve_length_unit(self, i: int) -> Optional[float]:
        """Loest ein Laengeneinheit-Entity auf (SI oder umrechnungsbasiert)."""
        sf = self.sf
        txt = sf.text(i)
        if "LENGTH_UNIT" not in txt:
            return None
        if "CONVERSION_BASED_UNIT" in txt:
            # -> LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(f), #basis)
            for r in sf.refs(i):
                r = int(r)
                if "LENGTH_MEASURE_WITH_UNIT" not in sf.type_of(r) and \
                        "MEASURE_WITH_UNIT" not in sf.text(r):
                    continue
                vals = sf.floats(r)
                factor = vals[0] if vals else 1.0
                base = 1.0
                for b in sf.refs(r):
                    v = self._si_length(int(b))
                    if v is not None:
                        base = v
                return factor * base
            return None
        return self._si_length(i)

    def _read_length_unit(self) -> float:
        """Laengeneinheit aus dem GLOBAL_UNIT_ASSIGNED_CONTEXT der Datei.

        Es wird bewusst der vom Geometriekontext REFERENZIERTE Einheiten-
        eintrag ausgewertet. Dateien enthalten oft zusaetzlich SI-Einheiten
        als Basis einer Umrechnung (z.B. Millimeter als Basis fuer Zoll) --
        wer die erstbeste SI_UNIT nimmt, liest die Datei um Faktor 25.4 falsch.
        """
        sf = self.sf
        found: List[float] = []
        # Byte-Suche im mmap statt sf.text(i) fuer JEDE Entity: Letzteres
        # dekodierte die komplette Datei einmal nach str -- bei einer 2-GB-
        # Datei zweistellige Sekunden nur fuer die Einheitensuche.
        for i in sf.containing(b"GLOBAL_UNIT_ASSIGNED_CONTEXT"):
            i = int(i)
            for r in sf.refs(i):
                v = self._resolve_length_unit(int(r))
                if v is not None:
                    found.append(v)
        if found:
            if len({round(f, 9) for f in found}) > 1:
                self.unit_warning = f"Uneinheitliche Laengeneinheiten: {sorted(set(found))}"
            return found[0]
        for i in list(sf.by_type("COMPLEX")) + list(sf.by_type("SI_UNIT")):
            v = self._resolve_length_unit(i)
            if v is not None:
                return v
        return 1.0

    # ----------------------------------------------------------- Grundgeruest

    def _build_products(self) -> None:
        sf = self.sf
        self._pd2product: Dict[int, int] = {}
        alle_pd = []
        for name in PD_TYPES:
            alle_pd.extend(int(i) for i in sf.by_type(name))
        for pd in sorted(set(alle_pd)):
            for f in sf.refs_of_type(pd, "PRODUCT_DEFINITION_FORMATION",
                                     "PRODUCT_DEFINITION_FORMATION_WITH_SPECIFIED_SOURCE"):
                for p in sf.refs_of_type(f, "PRODUCT"):
                    self._pd2product[pd] = p
                    break
        for pd, prod in self._pd2product.items():
            self.nodes[pd] = Node(pd=pd, product=prod, name=self.sf.first_string(prod))

    #: Mehr Verweise als dies gelten als Verteilerknoten und werden ignoriert
    MAX_LINKS = 8

    #: Entitytypen, von denen jeder EIN eigenstaendiges Volumen ist.
    #:
    #: Ein Produkt kann mehrere davon tragen -- ein Mehrkoerperteil oder
    #: eine Baugruppe, die der Exporter zu einer PRODUCT_DEFINITION
    #: zusammengefasst hat. Ohne Aufteilung wird daraus EIN Prototyp mit
    #: EINEM Mesh, und in der Szene laesst sich kein Einzelteil mehr
    #: anfassen.
    SOLID_TYPES = (
        "MANIFOLD_SOLID_BREP",
        "BREP_WITH_VOIDS",
        "FACETED_BREP",
        "SHELL_BASED_SURFACE_MODEL",
    )

    #: Repraesentationstypen, die tatsaechlich Geometrie tragen
    GEOMETRY_REPS = (
        "ADVANCED_BREP_SHAPE_REPRESENTATION",
        "MANIFOLD_SURFACE_SHAPE_REPRESENTATION",
        "FACETED_BREP_SHAPE_REPRESENTATION",
        "GEOMETRICALLY_BOUNDED_SURFACE_SHAPE_REPRESENTATION",
        "GEOMETRICALLY_BOUNDED_WIREFRAME_SHAPE_REPRESENTATION",
        "SHAPE_REPRESENTATION",
    )

    def _owned_reps(self) -> set:
        """Repraesentationen, die DIREKT an einer PRODUCT_DEFINITION haengen.

        Solche Reps gehoeren einem anderen Produkt (Teil oder Baugruppe) und
        duerfen beim Verfolgen von Geometrie-Verweisen niemals betreten
        werden -- sonst zieht ein Teil die Geometrie fremder Teile oder gleich
        der ganzen Baugruppe an sich.
        """
        sf = self.sf
        owned = set()
        for s in sf.by_type("SHAPE_DEFINITION_REPRESENTATION"):
            for r in sf.refs(int(s)):
                if sf.type_of(int(r)).endswith("REPRESENTATION"):
                    owned.add(int(r))
        return owned

    def _build_shape_links(self) -> None:
        """Verknuepfungen zwischen Repraesentationen DESSELBEN Teils.

        Viele Exporter (ST-Developer/Autodesk, SolidWorks u.a.) haengen an die
        PRODUCT_DEFINITION nur eine SHAPE_REPRESENTATION mit der Platzierung
        und verweisen von dort per SHAPE_REPRESENTATION_RELATIONSHIP auf eine
        ADVANCED_BREP_SHAPE_REPRESENTATION mit der eigentlichen Geometrie.
        Wer diesem Verweis nicht folgt, findet in solchen Dateien gar keine
        Solids -- die Datei wirkt leer.

        Abzugrenzen davon sind die komplexen Entities
        (REPRESENTATION_RELATIONSHIP ... _WITH_TRANSFORMATION ...), die den
        Einbau einer Komponente in die Baugruppe beschreiben. Sie werden hier
        bewusst uebersprungen, sonst wandert die halbe Baugruppe in jedes Teil.
        """
        sf = self.sf
        self._owned = self._owned_reps()
        self._rep_links: Dict[int, List[int]] = {}
        for r in sf.by_type("SHAPE_REPRESENTATION_RELATIONSHIP"):
            r = int(r)
            if sf.contains(r, b"REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION"):
                continue
            reps = [int(x) for x in sf.refs(r)
                    if sf.type_of(int(x)).endswith("REPRESENTATION")]
            for i in reps:
                for j in reps:
                    # Nur Verweise auf FREIE Repraesentationen merken. Ein
                    # Verweis auf die Rep eines anderen Produkts ist eine
                    # Baugruppenbeziehung, kein Geometrie-Verweis.
                    if i != j and j not in self._owned:
                        self._rep_links.setdefault(i, []).append(j)

        # Verteilerknoten entschaerfen: haengt eine freie Rep an sehr vielen
        # anderen, ist sie keine Geometriequelle eines einzelnen Teils.
        hubs = [k for k, v in self._rep_links.items() if len(v) > self.MAX_LINKS]
        for k in hubs:
            self._rep_links.pop(k, None)
        self._link_hubs = len(hubs)

    def _geometry_roots(self, shape: int) -> List[int]:
        """Alle Repraesentationen, die zur Geometrie eines Teils gehoeren."""
        sf = self.sf
        out = [shape]
        seen = {shape}
        frontier = [shape]
        for _hop in range(2):                    # zwei Spruenge genuegen praktisch
            nxt = []
            for cur in frontier:
                for other in self._rep_links.get(cur, []):
                    if other in seen or other in self._owned:
                        continue
                    seen.add(other)
                    if sf.type_of(other) in self.GEOMETRY_REPS:
                        out.append(other)
                        nxt.append(other)
            frontier = nxt
            if len(out) > self.MAX_LINKS:
                break
        return out

    def solids_of(self, pd: int) -> List[int]:
        """Die einzelnen Volumen eines Produkts, in Dateireihenfolge.

        Ein Ergebnis mit mehr als einem Eintrag heisst: Dieses eine
        Produkt enthaelt mehrere getrennte Koerper. Die Reihenfolge ist
        die der Datei und damit zwischen zwei Laeufen stabil -- daran
        haengen die Namen der Teilstuecke.
        """
        node = self.nodes.get(pd)
        if node is None or node.shape is None:
            return []
        out: List[int] = []
        for rep in (node.shapes or [node.shape]):
            if rep is None:
                continue
            for typ in self.SOLID_TYPES:
                out.extend(int(x) for x in self.sf.refs_of_type(int(rep), typ))
        return sorted(set(out))

    def _build_shapes(self) -> None:
        """PRODUCT_DEFINITION -> zugehoerige Shape-Representation(en)."""
        sf = self.sf
        for s in sf.by_type("SHAPE_DEFINITION_REPRESENTATION"):
            s = int(s)
            pd = shape = None
            for r in sf.refs(s):
                r = int(r)
                t = sf.type_of(r)
                if t == "PRODUCT_DEFINITION_SHAPE":
                    for r2 in sf.refs_of_type(r, *PD_TYPES):
                        pd = r2
                elif t.endswith("REPRESENTATION"):
                    shape = r
            if pd is not None and shape is not None and pd in self.nodes:
                node = self.nodes[pd]
                node.shape = shape
                node.shapes = self._geometry_roots(shape)

    # ---------------------------------------------------------- Platzierungen

    def _placement(self, i: int) -> np.ndarray:
        """AXIS2_PLACEMENT_3D -> 3x4-Transformation."""
        sf = self.sf
        origin = None
        dirs: List[np.ndarray] = []
        for r in sf.refs(i):
            r = int(r)
            t = sf.type_of(r)
            if t == "CARTESIAN_POINT" and origin is None:
                v = sf.point3(r)
                origin = np.asarray(v, float) if v else np.zeros(3)
            elif t == "DIRECTION":
                v = sf.point3(r)
                if v:
                    dirs.append(np.asarray(v, float))
        R = orthonormal_frame(dirs[0] if dirs else None,
                              dirs[1] if len(dirs) > 1 else None)
        t = origin if origin is not None else np.zeros(3)
        return np.hstack([R, t.reshape(3, 1)])

    def _transform_from_idt(self, idt: int,
                            child_first: bool = True) -> np.ndarray:
        """ITEM_DEFINED_TRANSFORMATION(#item_1, #item_2) -> Kind nach Eltern.

        `child_first` sagt, ob rep_1 (und damit item_1) zum KIND gehoert.
        Trifft das zu, bildet die Transformation Kind auf Eltern ab und
        wird uebernommen; sonst ist sie andersherum gemeint und wird
        umgekehrt. Siehe `_nauo_transforms`.
        """
        ax = self.sf.refs_of_type(idt, "AXIS2_PLACEMENT_3D")
        if len(ax) >= 2:
            erst, dann = (ax[0], ax[1]) if child_first else (ax[1], ax[0])
            return compose(self._placement(dann), invert(self._placement(erst)))
        if len(ax) == 1:
            return self._placement(ax[0])
        return IDENTITY.copy()

    def _child_representation(self, nauo: int) -> Optional[int]:
        """Die eigene Shape-Representation des KINDES einer NAUO."""
        pds = self.sf.refs_of_type(nauo, *PD_TYPES)
        if len(pds) < 2:
            return None
        node = self.nodes.get(pds[1])
        return node.shape if node is not None else None

    def _relationship_reps(self, rel: int) -> List[int]:
        """rep_1 und rep_2 einer REPRESENTATION_RELATIONSHIP, in dieser Reihenfolge."""
        sf = self.sf
        return [int(r) for r in sf.refs(rel)
                if sf.type_of(int(r)).endswith("REPRESENTATION")]

    def _nauo_transforms(self) -> Dict[int, np.ndarray]:
        """Transformation je NAUO ueber CONTEXT_DEPENDENT_SHAPE_REPRESENTATION.

        Die RICHTUNG wird gelesen, nicht angenommen. Eine
        ITEM_DEFINED_TRANSFORMATION(item_1, item_2) bildet rep_1 auf rep_2
        ab, wobei item_1 in rep_1 und item_2 in rep_2 liegt. Gebraucht
        wird Kind -> Eltern. Welche der beiden Repraesentationen das Kind
        ist, steht in der REPRESENTATION_RELATIONSHIP -- und die
        Exporter sind sich darueber NICHT einig:

        * rep_1 = Kind  ->  T = M(item_2) . inv(M(item_1))
        * rep_2 = Kind  ->  T = M(item_1) . inv(M(item_2))

        SolidWorks (SwSTEP 2.0) schreibt die zweite Form: In einer
        gemessenen Datei war rep_2 in 127 von 127 Faellen das Kind, und
        item_2 war 127-mal die Identitaet. Wer die erste Form annimmt,
        rechnet dort JEDE Platzierung invers -- die Teile stehen dann
        gespiegelt um den Ursprung verstreut, und die Baugruppe wird
        dreimal so gross wie das Original. Genau dieses Bild.

        Laesst sich die Richtung nicht bestimmen, bleibt es bei der
        ersten Form; gezaehlt wird es trotzdem (`relations_ambiguous`).
        """
        sf = self.sf
        out: Dict[int, np.ndarray] = {}
        self.relations_child_first = 0
        self.relations_child_second = 0
        self.relations_ambiguous = 0
        for c in sf.by_type("CONTEXT_DEPENDENT_SHAPE_REPRESENTATION"):
            c = int(c)
            nauo = idt = rel = None
            for r in sf.refs(c):
                r = int(r)
                t = sf.type_of(r)
                if t in ("PRODUCT_DEFINITION_SHAPE",
                         "ASSEMBLY_COMPONENT_USAGE",
                         "NEXT_ASSEMBLY_USAGE_OCCURRENCE"):
                    if t == "NEXT_ASSEMBLY_USAGE_OCCURRENCE":
                        nauo = r
                    for r2 in sf.refs_of_type(r, "NEXT_ASSEMBLY_USAGE_OCCURRENCE"):
                        nauo = r2
                elif t == "ITEM_DEFINED_TRANSFORMATION":
                    idt = r
                else:                                   # ..._WITH_TRANSFORMATION
                    for r2 in sf.refs_of_type(r, "ITEM_DEFINED_TRANSFORMATION"):
                        idt = r2
                    if not sf.type_of(r).startswith("PRODUCT"):
                        rel = r
            if nauo is None:
                continue
            if idt is None:
                out[nauo] = IDENTITY.copy()
                continue

            kind_zuerst = True
            kind_rep = self._child_representation(nauo)
            reps = self._relationship_reps(rel) if rel is not None else []
            if kind_rep is not None and len(reps) >= 2:
                if reps[0] == kind_rep:
                    self.relations_child_first += 1
                elif reps[1] == kind_rep:
                    kind_zuerst = False
                    self.relations_child_second += 1
                else:
                    self.relations_ambiguous += 1
            else:
                self.relations_ambiguous += 1
            out[nauo] = self._transform_from_idt(idt, child_first=kind_zuerst)
        return out

    def mapped_items(self) -> List[Tuple[int, int, np.ndarray]]:
        """MAPPED_ITEM-Instanzen: (ziel_representation, quell_representation, T)."""
        sf = self.sf
        out = []
        for mi in sf.by_type("MAPPED_ITEM"):
            mi = int(mi)
            rmaps = sf.refs_of_type(mi, "REPRESENTATION_MAP")
            targets = sf.refs_of_type(mi, "AXIS2_PLACEMENT_3D")
            if not rmaps:
                continue
            rm = rmaps[0]
            origins = sf.refs_of_type(rm, "AXIS2_PLACEMENT_3D")
            src = None
            for r in sf.refs(rm):
                if sf.type_of(int(r)).endswith("REPRESENTATION"):
                    src = int(r)
            T = IDENTITY.copy()
            if targets and origins:
                T = compose(self._placement(targets[0]),
                            invert(self._placement(origins[0])))
            elif targets:
                T = self._placement(targets[0])
            out.append((mi, src, T))
        return out

    # ---------------------------------------------------------------- Baum

    def _build_tree(self) -> None:
        """Baut den Baum -- und zaehlt mit, was dabei liegen bleibt.

        Jede der drei Abbruchstellen hier hat frueher stillschweigend
        Teile verschluckt, und beide Bilder in der Szene sind daraus
        erklaerbar:

        * eine NAUO ohne zwei aufloesbare PRODUCT_DEFINITIONs -> das Teil
          taucht NIE auf (fehlende Teile),
        * eine NAUO ohne CONTEXT_DEPENDENT_SHAPE_REPRESENTATION -> das
          Teil wird mit der EINHEITSMATRIX eingehaengt und steht damit an
          seiner Modellierlage statt an seinem Einbauort (verstreute
          Teile).

        Beides kann in einer gesunden Datei nicht vorkommen. Gezaehlt
        wird deshalb, und die Zahlen landen als Warnung im Manifest.
        """
        sf = self.sf
        tfs = self._nauo_transforms()
        self.nauo_total = 0
        self.nauo_unresolved = 0            # Produkt nicht aufloesbar
        self.nauo_without_transform = 0     # keine Platzierung gefunden
        self.unresolved_examples: List[str] = []
        for n in sf.by_type("NEXT_ASSEMBLY_USAGE_OCCURRENCE"):
            n = int(n)
            self.nauo_total += 1
            pds = sf.refs_of_type(n, *PD_TYPES)
            if len(pds) < 2 or pds[0] not in self.nodes \
                    or pds[1] not in self.nodes:
                self.nauo_unresolved += 1
                if len(self.unresolved_examples) < 5:
                    self.unresolved_examples.append(
                        sf.first_string(n) or "#%d" % n)
                continue
            parent, child = pds[0], pds[1]
            label = sf.first_string(n)
            if n not in tfs:
                self.nauo_without_transform += 1
            self.nodes[parent].children.append(
                (child, tfs.get(n, IDENTITY.copy()), label))
            self.nodes[parent].is_leaf = False

        childset = {c for nd in self.nodes.values() for c, _, _ in nd.children}
        self.roots = [pd for pd in self.nodes if pd not in childset]
        # Wurzeln ohne Kinder und ohne Geometrie sind reine Kontext-Produkte
        self.roots = [r for r in self.roots
                      if self.nodes[r].children or self.nodes[r].shape is not None]

    # ------------------------------------------------------------- Auswertung

    def leaves_with_world(self, scale_to_mm: bool = False):
        """Iteriert alle Blatt-Vorkommen mit akkumulierter Welt-Transformation.

        Liefert Tupel (pd, world_3x4, pfad_als_liste_von_namen).

        Die Transformation bleibt in QUELLEINHEITEN. Die Umrechnung nach
        Millimeter erfolgt bewusst erst beim Schreiben des Manifests, damit
        lokale Punktkoordinaten und Transformationen nie gemischt skaliert
        vorliegen.
        """
        leaves, _asm = self._walk(scale_to_mm)
        return [(pd, W, p) for pd, W, p, _key in leaves]

    def leaves_with_occ(self, scale_to_mm: bool = False):
        """Wie leaves_with_world, dazu der Vorkommensschluessel je Blatt.

        Liefert Tupel (pd, world_3x4, pfad, occ). `occ` ist die Kette der
        Kindpositionen von der Wurzel bis zum Blatt, z. B. "0/3/1"
        (Wurzel 0, deren viertes Kind, dessen zweites Kind).

        WARUM NICHT DER NAMENSPFAD: Kommt eine Unterbaugruppe zweimal vor
        (vier gleiche Leuchtenkoepfe), tragen alle ihre Teile denselben
        Namenspfad. Wer danach gruppiert, legt die vier Koepfe in EINEN
        Knoten -- nicht mehr einzeln abspaltbar oder animierbar. Der
        Vorkommensschluessel ist je Vorkommen eindeutig. Reihenfolge der
        Blaetter wie leaves_with_world (derselbe Lauf).
        """
        leaves, _asm = self._walk(scale_to_mm)
        return leaves

    def assembly_occurrences(self, scale_to_mm: bool = False):
        """Alle Baugruppen-Vorkommen (Knoten MIT Kindern) mit Weltlage.

        Liste von dicts: key (wie occ), parent (key oder None), name,
        matrix (3x4, Spaltenkonvention x_welt = R @ x + t). Die Lage ist
        das Koordinatensystem der Baugruppe im CAD -- der natuerliche
        Drehpunkt, wenn man sie spaeter einzeln bewegt.
        """
        _leaves, asm = self._walk(scale_to_mm)
        return asm

    def _walk(self, scale_to_mm: bool = False):
        s = self.unit_mm if scale_to_mm else 1.0
        leaves = []
        asm = []

        def walk(pd: int, M: np.ndarray, path: List[str], key: str,
                 parent: Optional[str]):
            node = self.nodes[pd]
            p = path + [node.name]
            if not node.children:
                if node.shape is not None:
                    W = M.copy()
                    W[:, 3] *= s
                    leaves.append((pd, W, p, key))
                return
            W = M.copy()
            W[:, 3] *= s
            asm.append({"key": key, "parent": parent, "name": node.name,
                        "matrix": W})
            for n, (child, T, _label) in enumerate(node.children):
                Tm = T.copy()
                walk(child, compose(M, Tm), p, "%s/%d" % (key, n), key)

        for n, r in enumerate(self.roots):
            walk(r, IDENTITY.copy(), [], str(n), None)
        return leaves, asm

    def tree_lines(self, max_depth: int = 99) -> List[str]:
        """Baugruppenbaum als eingerueckte Textzeilen (fuer CLI/Manifest)."""
        lines: List[str] = []

        def walk(pd: int, depth: int):
            if depth > max_depth:
                return
            node = self.nodes[pd]
            kind = "Assembly" if node.children else "Part"
            lines.append("  " * depth + f"{node.name or '<unnamed>'} [{kind}]")
            counts: Dict[str, int] = {}
            for child, _T, _l in node.children:
                counts[self.nodes[child].name] = counts.get(self.nodes[child].name, 0) + 1
            done = set()
            for child, _T, _l in node.children:
                nm = self.nodes[child].name
                if nm in done:
                    continue
                done.add(nm)
                if counts[nm] > 1 and not self.nodes[child].children:
                    lines.append("  " * (depth + 1) + f"{counts[nm]}x {nm or '<unnamed>'} [Part]")
                else:
                    walk(child, depth + 1)

        for r in self.roots:
            walk(r, 0)
        return lines
