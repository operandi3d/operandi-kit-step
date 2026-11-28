"""
step0.manifest -- Das Rueckgrat der Pipeline.

Das Manifest beschreibt eine Kundenlieferung vollstaendig, ohne dass dafuer je
ein CAD-Kernel gestartet werden muss. Alle weiteren Stufen (Kernel-Verarbeitung,
Meshing, Szenenaufbau) lesen ausschliesslich hier.

Enthalten sind:
  * Quelle, Schema, Exporter, Einheit, Zeitstempel, Hash der Quelldatei
  * Baugruppenbaum mit Namen und Pfaden
  * Prototypen (eindeutige Teile) mit kanonischem Frame und Fingerprint
  * Instanzen mit Welt-Transformation, Prototyp-Index und Konfidenz
  * Include/Exclude-Status je Knoten samt ausloesender Regel
  * Alias-Map: menschliche Namen, dauerhaft an den Geometrie-Fingerprint
    gebunden (nicht an den kryptischen CAD-Namen) -- ueberlebt damit
    Umbenennungen durch den Kunden und gilt fuer Folgelieferungen.

Der Fingerprint ist bewusst NICHT der Bauteilname, sondern ein stabiler
Digest aus Topologie und geometrischen Invarianten.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .dedup import ProtoGroup
from .geometry import PartGeometry

SCHEMA_VERSION = "step0/1.0"


# --------------------------------------------------------------- Fingerprint

def fingerprint(part: PartGeometry, digits: int = 2) -> str:
    """Stabiler, lagenunabhaengiger Digest eines Teils.

    Geht ein: Flaechen-/Kantenzahl, Vertexzahl, Typ-Histogramm und das
    quantisierte Abstandsspektrum. Alle Bestandteile sind invariant gegenueber
    Verschiebung und Drehung, damit dasselbe Teil an jeder Einbaulage und in
    jeder Folgelieferung denselben Fingerprint erhaelt.
    """
    h = hashlib.sha1()
    h.update(f"{part.n_faces}|{part.n_edges}|{len(part.points)}|".encode())
    for k in sorted(part.hist):
        h.update(f"{k}={part.hist[k]};".encode())
    q = np.round(part.spectrum, digits)
    h.update(np.asarray(q, dtype=np.float64).tobytes())
    return h.hexdigest()[:16]


def file_hash(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()[:16]


# ------------------------------------------------------------------- Aliases

class AliasMap:
    """Menschliche Namen, gebunden an den Geometrie-Fingerprint.

    Wird einmal je Maschine gepflegt und bleibt gueltig, auch wenn der Kunde
    seine Teile umbenennt oder neu exportiert.
    """

    def __init__(self, path: Optional[str] = None):
        self.path = path
        self.data: Dict[str, Dict[str, str]] = {}
        if path and Path(path).exists():
            self.data = json.loads(Path(path).read_text(encoding="utf-8"))

    def get(self, fp: str) -> Optional[str]:
        e = self.data.get(fp)
        return e.get("alias") if e else None

    def set(self, fp: str, alias: str, note: str = "", cad_name: str = "") -> None:
        self.data[fp] = {"alias": alias, "note": note, "cad_name": cad_name,
                         "updated": time.strftime("%Y-%m-%dT%H:%M:%S")}

    def save(self, path: Optional[str] = None) -> str:
        p = path or self.path
        if not p:
            raise ValueError("Kein Pfad fuer die Alias-Map angegeben")
        Path(p).write_text(json.dumps(self.data, indent=1, ensure_ascii=False),
                           encoding="utf-8")
        return p


# --------------------------------------------------------------------- Rules

DEFAULT_RULES: List[Dict] = [
    # Beispielregeln -- in der Praxis projektspezifisch als JSON gepflegt.
    # {"action": "exclude", "name_regex": "(?i)schraube|bolt|screw"},
    # {"action": "exclude", "max_diagonal": 5.0},
    # {"action": "exclude", "path_regex": "(?i)elektrik"},
]


def apply_rules(entry: Dict, rules: Sequence[Dict]) -> Dict:
    """Setzt include/exclude eines Instanz- oder Prototypeintrags nach Regeln."""
    for rule in rules:
        hit = True
        if "name_regex" in rule:
            hit &= bool(re.search(rule["name_regex"], entry.get("name", "")))
        if "path_regex" in rule:
            hit &= bool(re.search(rule["path_regex"], "/".join(entry.get("path", []))))
        if "max_diagonal" in rule:
            hit &= entry.get("diagonal", 1e9) <= rule["max_diagonal"]
        if "min_diagonal" in rule:
            hit &= entry.get("diagonal", 0.0) >= rule["min_diagonal"]
        if "min_count" in rule:
            hit &= entry.get("count", 0) >= rule["min_count"]
        if hit:
            entry["include"] = rule.get("action", "exclude") == "include"
            entry["rule"] = rule.get("id", rule.get("name_regex")
                                     or rule.get("path_regex") or "size")
    return entry


# ------------------------------------------------------------------ Manifest

@dataclass
class Manifest:
    source: str
    schema_version: str = SCHEMA_VERSION
    created: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))
    step_schema: str = ""
    exporter: str = ""
    unit_mm: float = 1.0
    source_hash: str = ""
    stats: Dict = field(default_factory=dict)
    tree: List[str] = field(default_factory=list)
    # Baugruppen-Vorkommen (ab 1.59): key, parent, name, matrix (3x4 mm).
    # Die Instanzen verweisen ueber "occ" darauf. Fehlt bei aelteren
    # Analysen -- dann gruppiert qk_cad nach dem Namenspfad.
    assemblies: List[Dict] = field(default_factory=list)
    prototypes: List[Dict] = field(default_factory=list)
    instances: List[Dict] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    # ----------------------------------------------------------------- io

    def save(self, path: str) -> str:
        """Schreibt das Manifest stroemend.

        Bewusst nicht `json.dumps(asdict(self))`: `asdict` kopiert die
        gesamte Struktur tief, und `dumps` baut zusaetzlich den kompletten
        Text als einen String im Speicher auf. Bei einer Maschine mit
        Hunderttausenden Instanzen sind das schnell mehrere Gigabyte, die
        nur zum Schreiben einer Datei anfallen.

        Stattdessen werden die beiden grossen Listen (Prototypen, Instanzen)
        Eintrag fuer Eintrag direkt in die Datei geschrieben.
        """
        head = {k: v for k, v in self.__dict__.items()
                if k not in ("prototypes", "instances")}
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("{\n")
            for key, value in head.items():
                fh.write(" %s: %s,\n" % (json.dumps(key),
                                         json.dumps(value, ensure_ascii=False)))
            for name, rows in (("prototypes", self.prototypes),
                               ("instances", self.instances)):
                fh.write(' %s: [' % json.dumps(name))
                for i, row in enumerate(rows):
                    fh.write(("\n  " if i == 0 else ",\n  ")
                             + json.dumps(row, ensure_ascii=False))
                fh.write("\n ]%s\n" % ("," if name == "prototypes" else ""))
            fh.write("}\n")
        return path

    @staticmethod
    def load(path: str) -> "Manifest":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return Manifest(**d)

    # ------------------------------------------------------------- helpers

    def included_instances(self) -> List[Dict]:
        skip = {p["index"] for p in self.prototypes if not p.get("include", True)}
        return [i for i in self.instances
                if i.get("include", True) and i["prototype"] not in skip]

    def summary_lines(self) -> List[str]:
        inc = self.included_instances()
        out = [
            f"Quelle      : {Path(self.source).name}",
            f"Schema      : {self.step_schema}",
            f"Exporter    : {self.exporter}",
            f"Einheit     : {self.unit_mm} mm pro Einheit",
            f"Entities    : {self.stats.get('entities', '?')}",
            f"Prototypen  : {len(self.prototypes)}",
            f"Instanzen   : {len(self.instances)}  (aktiv: {len(inc)})",
        ]
        farben = (self.stats or {}).get("colours") or {}
        if farben:
            out.append("Farben      : %d von %d Teilen mit Farbe "
                       "(%d STYLED_ITEM, %d ohne lesbare Farbe)"
                       % (farben.get("parts_coloured", 0), farben.get("parts", 0),
                          farben.get("styled_items", 0),
                          farben.get("styled_without_colour", 0)))
        if self.warnings:
            out.append(f"Warnungen   : {len(self.warnings)}")
        return out


#: Erlaubte Prototyp-Frames -- siehe `canonical_rotation` und
#: `assembly_rotation`.
PROTO_FRAMES = ("cad", "assembly", "principal")


def _canonical_box(proto, convention, unit_mm, A=None):
    """[lo, hi] der Eckpunkte im kanonischen Rahmen (mm) -- oder None.

    x_canonical = axes^T @ (x_part - centroid), wie in den Instanzmatrizen.
    `A` ist das Frame dieses Prototyps; ohne Angabe aus der Konvention.
    """
    try:
        pts = np.asarray(proto.points, dtype=float)
        if pts.ndim != 2 or len(pts) == 0:
            return None
        if A is None:
            A = canonical_rotation(proto.axes, convention)
        A = np.asarray(A, dtype=float)
        x = (pts - np.asarray(proto.centroid, dtype=float)) @ A
        lo = x.min(axis=0) * unit_mm
        hi = x.max(axis=0) * unit_mm
        # Runde Teile: Die Eckpunkte eines Kreises liegen nur auf EINER
        # Achse (gemessen an as1-oc-214: Stab 10 x 0 x 200 mm). Eine
        # Ausdehnung von genau 0 neben echten Ausdehnungen bekommt die
        # kleinste echte -- beim Stab dessen Durchmesser.
        ext = hi - lo
        real = [float(e) for e in ext if e > 1e-6 * max(float(ext.max()), 1e-12)]
        if real and len(real) < 3:
            fill = min(real)
            for a in range(3):
                if ext[a] <= 1e-6 * max(float(ext.max()), 1e-12):
                    mid = 0.5 * (lo[a] + hi[a])
                    lo[a], hi[a] = mid - 0.5 * fill, mid + 0.5 * fill
        return [[round(float(v), 4) for v in lo], [round(float(v), 4) for v in hi]]
    except Exception:
        return None


def canonical_rotation(axes: np.ndarray, convention: str = "cad") -> np.ndarray:
    """Die Drehung, auf die der Prototyp genullt wird.

    Das kanonische Frame ist mathematisch FREI waehlbar: Wird der
    Prototyp mit `B` statt mit den Hauptachsen genullt, muss nur die
    Instanzmatrix von rechts mit `B` multipliziert werden, und die
    Weltlage bleibt dieselbe (`R = W * fit.R * B`). Die Wahl ist damit
    keine Frage der Richtigkeit, sondern der Bedienbarkeit.

    * `"cad"` (Vorgabe) -- Identitaet. Der Prototyp behaelt die
      Ausrichtung, die er in der STEP-Datei hat, und wird nur auf seinen
      Schwerpunkt zentriert. Bei einer sauber aufgebauten Baugruppe
      (Platzierung in den NAUO, Blatt in Konstruktionslage) steht er
      damit achsparallel im Ursprung -- so, wie er sich bearbeiten
      laesst.
    * `"principal"` -- die Hauptachsen der Punktwolke, wie bisher. Sie
      sind intrinsisch, aber fuer einen Menschen willkuerlich: Jeder
      Prototyp steht in seiner eigenen, schiefen Drehung.

    `"cad"` ist nie schlechter. Bei einer explodierten Datei steckt die
    Einbaulage in der Blattgeometrie, dann ist auch die CAD-Lage nicht
    achsparallel -- die Hauptachsen sind es dort aber ebenso wenig.
    Dafuer entfaellt mit der Identitaet eine Fehlerquelle: Ein entartetes
    oder leicht verrutschtes Achsenkreuz kann das Teil nicht mehr
    scheren, und faellt Stufe 2 auf die rohe `part.stp` zurueck, ist das
    Teil nur versetzt statt verdreht.
    """
    if str(convention).lower() == "principal":
        return np.asarray(axes, dtype=float)
    return np.eye(3)


def _snap_rotation(M, tol=1e-3):
    """Die achsparallele Drehung (vorzeichenbehaftete Permutation, det +1),
    die M bis auf `tol` entspricht -- oder None."""
    M = np.asarray(M, dtype=float)
    Q = np.zeros((3, 3))
    used = set()
    for j in range(3):
        i = int(np.argmax(np.abs(M[:, j])))
        if i in used:
            return None
        used.add(i)
        Q[i, j] = 1.0 if M[i, j] >= 0 else -1.0
    if np.linalg.det(Q) < 0.5 or float(np.abs(M - Q).max()) > tol:
        return None
    return Q


def assembly_rotation(group, occurrences, tol=1e-3):
    """Frame fuer 'assembly' (Einbaulage, ab 1.63.1): die haeufigste
    ACHSPARALLELE Einbaudrehung des Prototyps, transponiert.

    Die Instanzmatrix ist `R = W * fit.R * A`. Mit `A = Q^T`, wobei `Q`
    die auf 90-Grad-Schritte gerundete Drehung `W * fit.R` des haeufigsten
    Vorkommens ist, wird `R` fuer diese Vorkommen zur Identitaet: Der
    Prototyp steht im Ursprung so, wie er eingebaut ist. Die Weltlage ist
    davon unberuehrt (siehe `canonical_rotation`).

    Gemessen an der Ceiling (20.10.2026): 106 von 140 Prototypen sind
    gegenueber ihrer Teiledatei um 90 Grad gedreht eingebaut, 26 gleich,
    8 schraeg. Unter 'cad' lagen die 106 im Ursprung quer.

    * Gespiegelte Vorkommen zaehlen nicht (ihr `fit.R` hat det -1).
    * Kein achsparalleles Vorkommen (schraeg eingebaut): Identitaet wie
      'cad'. Ein schraeg gedrehter Prototyp waere schwerer zu bearbeiten
      als einer in Konstruktionslage.
    * Gleichstand (Schraube je zur Haelfte stehend und liegend): die
      Identitaet, falls sie dabei ist, sonst die erste in fester Ordnung.
      So haengt das Ergebnis nicht von der Reihenfolge in der Datei ab.
    """
    counts = {}
    for member, fit in zip(group.members, group.fits):
        if getattr(fit, "mirrored", False):
            continue
        R = np.asarray(fit.R, dtype=float)
        for occ_entry in occurrences.get(member.pd, [(None, [])]):
            W = occ_entry[0]
            M = (np.asarray(W, dtype=float)[:, :3] @ R) if W is not None else R
            Q = _snap_rotation(M, tol)
            if Q is None:
                continue
            key = tuple(int(v) for v in Q.flatten())
            counts[key] = counts.get(key, 0) + 1
    if not counts:
        return np.eye(3)
    ident = tuple(int(v) for v in np.eye(3).flatten())
    best = max(counts.values())
    kandidaten = sorted(k for k, n in counts.items() if n == best)
    key = ident if ident in kandidaten else kandidaten[0]
    return np.asarray(key, dtype=float).reshape(3, 3).T


def build_manifest(source: str,
                   step_schema: str,
                   exporter: str,
                   unit_mm: float,
                   tree_lines: Sequence[str],
                   groups: Sequence[ProtoGroup],
                   occurrences: Dict[int, List],
                   stats: Dict,
                   aliases: Optional[AliasMap] = None,
                   rules: Optional[Sequence[Dict]] = None,
                   tol_confirm: float = 0.05,
                   proto_frame: str = "cad",
                   assemblies: Optional[Sequence[Dict]] = None) -> Manifest:
    """Setzt das Manifest aus den Ergebnissen der Stufe 0 zusammen."""
    proto_frame = str(proto_frame).lower()
    if proto_frame not in PROTO_FRAMES:
        raise ValueError("Unbekanntes Prototyp-Frame %r -- erlaubt: %s"
                         % (proto_frame, ", ".join(PROTO_FRAMES)))
    rules = list(rules or DEFAULT_RULES)
    man = Manifest(source=source, step_schema=step_schema, exporter=exporter,
                   unit_mm=unit_mm, source_hash=file_hash(source),
                   stats=dict(stats), tree=list(tree_lines))
    for a in assemblies or ():
        M = np.asarray(a["matrix"], dtype=float)
        man.assemblies.append({
            "key": str(a["key"]),
            "parent": a.get("parent"),
            "name": a.get("name") or "",
            "matrix": [[round(float(v), 8) for v in row[:3]]
                       + [round(float(row[3]) * unit_mm, 5)]
                       for row in M],
        })
    man.stats["matrix_convention"] = (
        "world_mm = R @ x_canonical_mm + t ; x_canonical = axes^T @ (x_part - centroid)")
    # `axes` ist das Frame, auf das Stufe 1 nullt -- bei "cad" die
    # Identitaet. Die gemessenen Hauptachsen bleiben als
    # `principal_axes` erhalten: Sie sind die Begruendung fuer
    # `degenerate_frame` und der Weg zurueck, falls jemand die
    # Konvention nachtraeglich umrechnen will.
    man.stats["proto_frame"] = proto_frame

    # Frame je Prototyp. Bei 'assembly' haengt es an den Vorkommen und
    # muss fuer Prototyp-Eintrag und ALLE seine Instanzen dasselbe sein.
    frames = {}
    for g in groups:
        if proto_frame == "assembly":
            frames[g.index] = assembly_rotation(g, occurrences)
        else:
            frames[g.index] = canonical_rotation(g.prototype.axes, proto_frame)
    if proto_frame == "assembly":
        man.stats["assembly_rotated"] = sum(
            1 for A in frames.values() if not np.allclose(A, np.eye(3)))

    for g in groups:
        proto = g.prototype
        fp = fingerprint(proto)
        alias = aliases.get(fp) if aliases else None
        entry = {
            "index": g.index,
            "fingerprint": fp,
            "cad_name": proto.name,
            "alias": alias,
            "name": alias or proto.name,
            "count": g.count,
            "faces": proto.n_faces,
            "edges": proto.n_edges,
            "vertices": int(len(proto.points)),
            "size_mm": [round(float(v) * unit_mm, 4) for v in proto.size],
            "diagonal": round(float(proto.diagonal) * unit_mm, 4),
            # Huellquader im KANONISCHEN Rahmen (mm), [lo, hi] -- ab Kit
            # 1.61 fuer die Explosion je Teil. Der Schwerpunkt ist nicht
            # die Quadermitte; ohne dieses Feld rechnet der Planer mit
            # +-size/2 um den Schwerpunkt.
            "box_mm": _canonical_box(proto, proto_frame, unit_mm,
                                     frames[g.index]),
            "degenerate_frame": bool(proto.degenerate),
            "mirror_of": g.mirror_of,
            # Farbe aus der Datei (0..1) oder None -- Stufe 2 schreibt sie
            # als OBJ-Material (usemtl + .mtl), aus dem das Zielprogramm
            # beim Import ein Material macht.
            "colour": ([round(float(v), 4) for v in proto.colour]
                       if getattr(proto, "colour", None) is not None else None),
            # Entity-Index des Koerpers, falls ein Mehrkoerperteil
            # zerlegt wurde. None heisst: ganzes Produkt. Damit laesst
            # sich ein Prototyp bis in die Quelldatei zurueckverfolgen.
            "solid_entity": (int(proto.solid)
                             if getattr(proto, "solid", None) is not None
                             else None),
            "frame": {
                "centroid": [round(float(v) * unit_mm, 6) for v in proto.centroid],
                "axes": [[round(float(v), 8) for v in row]
                         for row in frames[g.index]],
                "principal_axes": [[round(float(v), 8) for v in row]
                                   for row in proto.axes],
                "convention": proto_frame,
            },
            "worst_error_mm": round(float(g.worst_error) * unit_mm, 5),
            "include": True,
            "rule": None,
        }
        man.prototypes.append(apply_rules(entry, rules))
        if g.worst_error * unit_mm > tol_confirm:
            man.warnings.append(
                f"Prototyp {g.index} ('{entry['name']}'): Restfehler "
                f"{entry['worst_error_mm']} mm ueber Toleranz -- Gruppe pruefen.")

    for g in groups:
        for member, fit in zip(g.members, g.fits):
            # Ein Blatt-Part kann im Baum mehrfach vorkommen (echte STEP-
            # Instanzen). Jedes Vorkommen wird zu einem eigenen Partikel.
            for occ_index, occ_entry in enumerate(
                    occurrences.get(member.pd, [(None, [])])):
                W, path_names = occ_entry[0], occ_entry[1]
                occ_key = occ_entry[2] if len(occ_entry) > 2 else None
                # Konvention: die Matrix bildet das KANONISCHE Prototyp-
                # Koordinatensystem (Ursprung = Schwerpunkt, Achsen =
                # Hauptachsen) in die Welt ab. Genau so wird der Prototyp
                # spaeter genullt exportiert -- Prototyp und Instanz passen
                # dadurch zwingend zusammen.
                A = frames[g.index]
                c = g.prototype.centroid
                if W is not None:
                    R = W[:, :3] @ fit.R @ A
                    t = (W[:, :3] @ (fit.R @ c + fit.t) + W[:, 3]) * unit_mm
                else:
                    R = fit.R @ A
                    t = (fit.R @ c + fit.t) * unit_mm
                entry = {
                    "prototype": g.index,
                    "pd": int(member.pd),
                    "solid": (int(member.solid)
                              if getattr(member, "solid", None) is not None
                              else None),
                    "occurrence": occ_index,
                    "name": member.name,
                    "path": path_names,
                    "occ": occ_key,
                    "position": [round(float(v), 5) for v in t],
                    "matrix": [[round(float(v), 8) for v in row]
                               for row in np.hstack([R, np.asarray(t).reshape(3, 1)])],
                    "angle_deg": round(fit.angle_deg, 4),
                    "mirrored": bool(fit.mirrored),
                    "error_mm": round(float(fit.max_err) * unit_mm, 5),
                    "confident": bool(fit.max_err * unit_mm <= tol_confirm),
                    "diagonal": round(float(member.diagonal) * unit_mm, 4),
                    "include": True,
                    "rule": None,
                }
                man.instances.append(apply_rules(entry, rules))

    man.stats.setdefault("prototypes", len(man.prototypes))
    man.stats.setdefault("instances", len(man.instances))
    return man
