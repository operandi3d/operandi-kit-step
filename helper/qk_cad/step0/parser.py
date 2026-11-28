"""
step0.parser -- Robuster STEP-Textparser (ISO 10303-21).

Liest eine STEP-Datei OHNE CAD-Kernel ein und baut daraus:
  * einen Entity-Index (ID -> Typ, Textbereich)
  * eine CSR-Adjazenzstruktur aller #-Referenzen (speichereffizient, numpy)
  * Hilfsfunktionen fuer Subgraph-Huellen (transitive Closure)

Designentscheidungen fuer sehr grosse Dateien (mehrere GB):
  * Die Datei wird per mmap eingebunden, nicht in den RAM kopiert.
  * Entity-Texte werden als (start, end)-Offsets gespeichert, nicht als Strings.
  * Referenzen liegen als flaches int32-Array + Indexzeiger (CSR) vor.

Robustheit gegenueber fremden Exportern (SolidWorks, CATIA, NX, Inventor...):
  * Semikolons und '#' INNERHALB von Strings terminieren keine Entity.
  * /* ... */ Kommentare werden uebersprungen.
  * Entities duerfen ueber beliebig viele Zeilen gehen (CR/LF egal).
  * Komplexe Entities  #19 = ( A(..) B(..) )  werden als COMPLEX gefuehrt,
    ihre Untertypen sind ueber `subtypes()` abfragbar.
  * STEP-Stringescapes (\\X\\, \\X2\\, \\S\\, '') werden dekodiert -> Umlaute.
"""

from __future__ import annotations

import array
import mmap
import re
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

# Ein einziger Scanner-Pass: String | Kommentar | Semikolon.
# Da die Alternation Strings/Kommentare zuerst konsumiert, koennen darin
# enthaltene Semikolons die Entity nicht faelschlich beenden.
_SCAN = re.compile(rb"'(?:[^']|'')*'|/\*.*?\*/|;", re.S)

_COMMENT = re.compile(rb"/\*.*?\*/", re.S)
# Vor der Entity-ID und vor dem Typnamen duerfen Kommentare stehen.
_HEAD = re.compile(rb"(?:\s|/\*.*?\*/)*#(\d+)\s*=\s*", re.S)
_TYPE = re.compile(rb"(?:\s|/\*.*?\*/)*([A-Za-z_][A-Za-z_0-9]*)\s*\(", re.S)
_STRING = re.compile(rb"'(?:[^']|'')*'")
_REF = re.compile(rb"#(\d+)")
# Referenzen finden, ohne den Text zu kopieren: die Alternation verschluckt
# Strings und Kommentare zuerst, sodass darin enthaltene '#' nie als
# Referenz durchgehen. Anwendbar direkt auf den mmap mit pos/endpos --
# das spart eine Bytes-Kopie JE ENTITY, was bei Millionen Entities den
# groessten Einzelposten des Spitzenverbrauchs ausmacht.
_REF_SAFE = re.compile(rb"'(?:[^']|'')*'|/\*.*?\*/|#(\d+)", re.S)
_SUBTYPE = re.compile(rb"([A-Za-z_][A-Za-z_0-9]*)\s*\(")
# Drei Koordinaten am Stueck greifen: CARTESIAN_POINT und DIRECTION haben
# stets die Form  TYP('name',(x,y,z)). Ein einziger Treffer mit drei Gruppen
# ersetzt die bisherige Kette aus String-Maskierung, Referenz-Entfernung und
# findall -- bei Hunderttausenden Punkten der groesste Posten der
# Merkmalsberechnung.
_TRIPLE = re.compile(
    rb"\(\s*(-?\d+\.?\d*(?:[eE][-+]?\d+)?)\s*,"
    rb"\s*(-?\d+\.?\d*(?:[eE][-+]?\d+)?)\s*,"
    rb"\s*(-?\d+\.?\d*(?:[eE][-+]?\d+)?)\s*\)")

# STEP-Stringescapes
_X2 = re.compile(r"\\X2\\((?:[0-9A-Fa-f]{4})+)\\X0\\")
_X1 = re.compile(r"\\X\\([0-9A-Fa-f]{2})")
_S1 = re.compile(r"\\S\\(.)")


def decode_step_string(s: str) -> str:
    """Dekodiert STEP-Stringescapes (Umlaute, Sonderzeichen).

    Die Rohbytes kommen als Latin-1 herein. Nach Norm stehen Nicht-
    ASCII-Zeichen als Escapes (\\X2\\..., \\S\\.) -- Open CASCADE schreibt
    sie aber roh als UTF-8 ('BL54L15µ' kam als 'BL54L15Âµ' an, ZB18-40_Hub,
    27.08.2026). Ergeben die Bytes gueltiges UTF-8, ist das die Absicht;
    ein echter Latin-1-Text ist so gut wie nie zufaellig gueltiges UTF-8.
    """
    if any(ord(ch) > 127 for ch in s):
        try:
            s = s.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    s = s.replace("''", "'")
    s = _X2.sub(lambda m: "".join(
        chr(int(m.group(1)[i:i + 4], 16)) for i in range(0, len(m.group(1)), 4)), s)
    s = _X1.sub(lambda m: chr(int(m.group(1), 16)), s)
    s = _S1.sub(lambda m: chr(ord(m.group(1)) + 128), s)
    return s


class StepFile:
    """Geparste STEP-Datei. Bietet Zugriff auf Entities und deren Referenzen."""

    def __init__(self, path: str):
        self.path = path
        self._fh = open(path, "rb")
        self._buf = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)

        self.header: str = ""
        self.schema: str = ""
        self.exporter: str = ""

        self._read_header()
        self._scan_entities()
        self._build_adjacency()

    # ------------------------------------------------------------------ setup

    def _read_header(self) -> None:
        end = self._buf.find(b"ENDSEC;")
        head = bytes(self._buf[:end if end > 0 else 4096]).decode("latin-1")
        self.header = head
        m = re.search(r"FILE_SCHEMA\s*\(\s*\(\s*'([^']*)'", head, re.S)
        self.schema = m.group(1) if m else "?"
        m = re.search(r"FILE_NAME\s*\((.*?)\)\s*;", head, re.S)
        self.originating_system = ""
        self.preprocessor = ""
        self.timestamp = ""
        if m:
            fields = [decode_step_string(x[1:-1])
                      for x in re.findall(r"'(?:[^']|'')*'", m.group(1))]
            self.timestamp = fields[1] if len(fields) > 1 else ""
            self.preprocessor = fields[-3] if len(fields) >= 3 else ""
            self.originating_system = fields[-2] if len(fields) >= 2 else ""
        self.exporter = " / ".join(
            x for x in (self.originating_system, self.preprocessor) if x) or "?"

    def _scan_entities(self) -> None:
        """Entity-Index aufbauen.

        Speicherkritisch: Bei Millionen Entities kostet jede Python-Liste von
        Ints oder Tupeln ein Vielfaches der reinen Nutzdaten -- ein int in
        einer Liste braucht rund 36 Byte, ein Tupel aus zwei Ints ueber 100.
        Deshalb sammeln wir direkt in array.array (kompakte C-Puffer) und
        wandeln am Ende ohne Kopie nach numpy.

        Ebenfalls bewusst: Startoffset als int64 (Dateien koennen 2 GB
        ueberschreiten), Laenge als int32 (eine einzelne Entity nicht).
        """
        buf = self._buf
        start = buf.find(b"DATA;")
        start = start + 5 if start >= 0 else 0

        ids = array.array("q")
        span_start = array.array("q")
        span_len = array.array("i")
        type_codes = array.array("i")
        self.type_names: List[str] = []
        type_index: Dict[bytes, int] = {}

        self._data_start = start
        prev = start
        ids_append = ids.append
        ss_append = span_start.append
        sl_append = span_len.append
        tc_append = type_codes.append
        type_names = self.type_names
        get_code = type_index.get
        head_match = _HEAD.match
        type_match = _TYPE.match
        for m in _SCAN.finditer(buf, start):
            # buf[pos] liefert beim mmap direkt ein int -- anders als
            # m.group(), das den kompletten Treffertext (bei Strings beliebig
            # lang) als bytes kopiert. Eine Capture-Gruppe im Muster waere
            # noch teurer: das Gruppen-Bookkeeping im C-Regex kostet ~50 %
            # Scanzeit obendrauf (gemessen).
            if buf[m.start()] != 0x3B:               # ';'
                continue
            chunk_start, chunk_end = prev, m.start()
            prev = m.end()

            h = head_match(buf, chunk_start, chunk_end)
            if not h:
                # ENDSEC / leere Zeilen / Fremdinhalt
                if buf.find(b"ENDSEC", chunk_start, chunk_end) >= 0:
                    break
                continue

            body_start = h.end()
            t = type_match(buf, body_start, chunk_end)
            if t:
                tname = t.group(1).upper()
            else:
                tname = b"COMPLEX"

            code = get_code(tname)
            if code is None:
                code = len(type_names)
                type_index[tname] = code
                type_names.append(tname.decode("ascii"))

            ids_append(int(h.group(1)))
            ss_append(body_start)
            sl_append(chunk_end - body_start)
            tc_append(code)

        self.n = len(ids)
        self.ids = np.frombuffer(ids, dtype=np.int64)
        self._span_start = np.frombuffer(span_start, dtype=np.int64)
        self._span_len = np.frombuffer(span_len, dtype=np.int32)
        self.type_code = np.frombuffer(type_codes, dtype=np.int32)
        self._span_bufs = (ids, span_start, span_len, type_codes)   # am Leben halten

        # ID -> laufender Index. Die dichte Tabelle ist so gross wie die
        # GROESSTE vorkommende ID -- nicht wie die Entity-Zahl. Exporter mit
        # verstreuten IDs (JT-Konverter, manche CATIA-Wege nummerieren nicht
        # sequenziell) koennen damit aus einer 100-MB-Datei zweistellige
        # Gigabytes machen und den Rechner einfrieren. Deshalb: dicht nur,
        # wenn die IDs kompakt sind; sonst sortiertes Mapping per
        # searchsorted, immer O(n) Speicher (Lookup O(log n), fuer die
        # Adjazenz ohnehin blockweise vektorisiert).
        max_id = int(self.ids.max()) if self.n else 0
        idx_dtype = np.int32 if self.n < 2_000_000_000 else np.int64
        if max_id + 1 <= max(4 * self.n, 1 << 20):
            self._id2idx = np.full(max_id + 1, -1, dtype=idx_dtype)
            self._id2idx[self.ids] = np.arange(self.n, dtype=idx_dtype)
            self._ids_sorted = None
            self._ids_order = None
        else:
            self._id2idx = None
            order = np.argsort(self.ids, kind="stable")
            self._ids_sorted = self.ids[order]
            self._ids_order = order.astype(idx_dtype)

        # by_type wird LAZY befuellt: von hunderten Typen fragt die Pipeline
        # nur gut ein Dutzend je ab. Eager kostete je Typ einen kompletten
        # Vektordurchlauf ueber type_code -- bei 34 Mio. Entities und ~150
        # Typen entsprechend viel Speicherverkehr fuer nichts.
        self._by_type: Dict[str, np.ndarray] = {}
        self._type_index = {name: code for code, name in enumerate(self.type_names)}

    def _span_iter(self, block: int = 65536):
        """Liefert (start, ende) je Entity, blockweise als Python-Ints.

        Listenzugriff ist deutlich schneller als numpy-Skalarindizierung; die
        gesamten Spans auf einmal als Python-Liste zu halten kostete aber mehr
        Speicher als alles andere zusammen. Der Block ist der Kompromiss.
        """
        n = self.n
        starts_np, lens_np = self._span_start, self._span_len
        for base in range(0, n, block):
            stop = min(base + block, n)
            starts = starts_np[base:stop].tolist()
            ends = (starts_np[base:stop] + lens_np[base:stop]).tolist()
            for k in range(stop - base):
                yield starts[k], ends[k]

    def _build_adjacency(self) -> None:
        """CSR-Adjazenz aller #-Referenzen (Strings und Kommentare maskiert).

        Ein einziger Durchlauf ueber die Datei statt einer Regex-Iteration je
        Entity: die Treffer kommen in Dateireihenfolge, deshalb genuegt ein
        mitlaufender Zeiger auf die aktuelle Entity. Bei zig Millionen
        Entities spart das ebenso viele Iterator-Objekte.

        Referenzen werden in array.array gesammelt (kompakter C-Puffer) und
        ohne Kopie als numpy-Sicht weitergereicht.
        """
        buf = self._buf
        n = self.n
        if n == 0:
            self.indptr = np.zeros(1, dtype=np.int64)
            self.indices = np.empty(0, dtype=np.int32)
            return

        # Phase 1 (Python, unvermeidbar): Treffer einsammeln. Je Treffer nur
        # noch int() und zwei array-Appends -- die Zuordnung Treffer->Entity
        # und der ID->Index-Lookup passieren nicht mehr einzeln (numpy-
        # Skalarindizierung kostet ~100 ns je Zugriff), sondern in Phase 2
        # vektorisiert ueber alle Treffer auf einmal.
        # Blockweise, damit die Zwischenpuffer den Speicher-Spitzenwert nicht
        # anheben: je Block ~2 Mio. Treffer (32 MB), danach sofort auf die
        # kompakten int32-Ergebnisse eingedampft.
        starts = self._span_start
        ends = starts + self._span_len
        BLOCK = 1 << 21

        owner_parts: List[np.ndarray] = []
        idx_parts: List[np.ndarray] = []
        pos_a = array.array("q")
        rid_a = array.array("q")
        pos_append = pos_a.append
        rid_append = rid_a.append

        def flush() -> None:
            if not len(pos_a):
                return
            # Phase 2 (numpy): Position -> Entity via searchsorted auf die
            # Rumpf-Starts. Treffer VOR dem Rumpf (die eigene `#id =`-Nummer)
            # und hinter dem Rumpfende (ENDSEC-Rest) fallen durchs Raster.
            pos = np.frombuffer(pos_a, dtype=np.int64)
            rid = np.frombuffer(rid_a, dtype=np.int64)
            owner = np.searchsorted(starts, pos, side="right") - 1
            valid = owner >= 0
            np.logical_and(valid, pos < ends[np.clip(owner, 0, n - 1)], out=valid)
            owner = owner[valid]
            j = self._ids_to_idx(rid[valid])
            keep = j >= 0
            owner_parts.append(owner[keep].astype(np.int32, copy=False))
            idx_parts.append(j[keep].astype(np.int32, copy=False))
            del pos, rid           # Sichten freigeben, sonst BufferError
            del pos_a[:], rid_a[:]

        for m in _REF_SAFE.finditer(buf, self._data_start):
            g = m.group(1)
            if g is None:                        # String oder Kommentar
                continue
            pos_append(m.start())
            rid_append(int(g))
            if len(pos_a) >= BLOCK:
                flush()
        flush()

        # Treffer kommen in Dateireihenfolge -> owner ist aufsteigend sortiert,
        # bincount + cumsum ergibt direkt den CSR-Zeiger.
        if owner_parts:
            owner = np.concatenate(owner_parts)
            self.indices = np.concatenate(idx_parts)
        else:
            owner = np.empty(0, dtype=np.int32)
            self.indices = np.empty(0, dtype=np.int32)
        counts = np.bincount(owner, minlength=n)
        indptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(counts, out=indptr[1:])
        self.indptr = indptr

    # ------------------------------------------------------------------- API

    def close(self) -> None:
        self._buf.close()
        self._fh.close()

    def __enter__(self) -> "StepFile":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def spans(self) -> np.ndarray:
        """(n,2)-Sicht auf die Textbereiche. Wird nur selten am Stueck
        gebraucht; die Pipeline nutzt _span_start/_span_len direkt."""
        return np.column_stack([self._span_start,
                                self._span_start + self._span_len])

    def span(self, i: int) -> Tuple[int, int]:
        s = int(self._span_start[i])
        return s, s + int(self._span_len[i])

    def idx(self, entity_id: int) -> int:
        """Laufender Index zu einer STEP-ID (-1 falls unbekannt)."""
        if self._id2idx is not None:
            if 0 <= entity_id < len(self._id2idx):
                return int(self._id2idx[entity_id])
            return -1
        srt = self._ids_sorted
        p = int(np.searchsorted(srt, entity_id))
        if p < len(srt) and int(srt[p]) == entity_id:
            return int(self._ids_order[p])
        return -1

    def _ids_to_idx(self, rids: np.ndarray) -> np.ndarray:
        """Vektorisierter Lookup Entity-ID -> Index; -1 fuer unbekannte IDs."""
        if self._id2idx is not None:
            limit = len(self._id2idx)
            clipped = np.clip(rids, 0, limit - 1)
            out = self._id2idx[clipped].astype(np.int64, copy=False)
            out[(rids < 0) | (rids >= limit)] = -1
            return out
        srt = self._ids_sorted
        p = np.searchsorted(srt, rids)
        p_safe = np.minimum(p, len(srt) - 1)
        ok = (p < len(srt)) & (srt[p_safe] == rids)
        return np.where(ok, self._ids_order[p_safe].astype(np.int64), -1)

    def type_of(self, i: int) -> str:
        return self.type_names[self.type_code[i]]

    def text(self, i: int) -> str:
        s, e = self.span(i)
        return bytes(self._buf[s:e]).decode("latin-1")

    def containing(self, needle: bytes) -> np.ndarray:
        """Indizes aller Entities, deren Rumpf `needle` enthaelt.

        Ein einziger C-Scan ueber den mmap statt `needle in text(i)` je
        Entity: Letzteres dekodiert die gesamte Datei einmal komplett nach
        str (bei 2 GB entsprechend teuer und allokationsintensiv). Treffer
        werden per searchsorted auf die Entity-Spans abgebildet.
        """
        starts = self._span_start
        ends = starts + self._span_len
        hits = []
        pos = self._buf.find(needle, self._data_start)
        while pos >= 0:
            i = int(np.searchsorted(starts, pos, side="right")) - 1
            if 0 <= i < self.n and pos < ends[i]:
                hits.append(i)
            pos = self._buf.find(needle, pos + 1)
        return np.array(sorted(set(hits)), dtype=np.int64)

    def contains(self, i: int, needle: bytes) -> bool:
        """Wie `needle in text(i)`, aber ohne bytes->str-Dekodierung."""
        s, e = self.span(i)
        return self._buf.find(needle, s, e) >= 0

    def by_type(self, name: str) -> np.ndarray:
        """Alle Indizes eines Entity-Typs (leeres Array falls nicht vorhanden)."""
        name = name.upper()
        cached = self._by_type.get(name)
        if cached is not None:
            return cached
        code = self._type_index.get(name)
        out = (np.flatnonzero(self.type_code == code) if code is not None
               else np.empty(0, dtype=np.int64))
        self._by_type[name] = out
        return out

    def refs(self, i: int) -> np.ndarray:
        return self.indices[self.indptr[i]:self.indptr[i + 1]]

    def refs_of_type(self, i: int, *names: str) -> List[int]:
        ti = self._type_index
        want = {ti[u] for u in (n.upper() for n in names) if u in ti}
        if not want:
            return []
        tcode = self.type_code
        return [int(j) for j in self.refs(i) if int(tcode[j]) in want]

    def subtypes(self, i: int) -> List[str]:
        """Untertypen eines komplexen Entities  ( A(..) B(..) )."""
        s, e = self.span(i)
        raw = bytes(self._buf[s:e])
        return [m.group(1).upper().decode("ascii") for m in _SUBTYPE.finditer(raw)]

    def first_string(self, i: int) -> str:
        s0, e0 = self.span(i)
        m = _STRING.search(self._buf, s0, e0)
        if not m:
            return ""
        return decode_step_string(m.group()[1:-1].decode("latin-1"))

    def strings(self, i: int) -> List[str]:
        s, e = self.span(i)
        out = []
        for m in _STRING.finditer(self._buf, int(s), int(e)):
            out.append(decode_step_string(m.group()[1:-1].decode("latin-1")))
        return out

    def point3(self, i: int) -> Optional[Tuple[float, float, float]]:
        """Die drei Koordinaten eines CARTESIAN_POINT/DIRECTION -- schnell.

        Sucht direkt im mmap nach dem Zahlentripel. Faellt auf `floats()`
        zurueck, wenn das Muster nicht passt (etwa bei zweidimensionalen
        Punkten oder ungewoehnlicher Formatierung).
        """
        s0, e0 = self.span(i)
        m = _TRIPLE.search(self._buf, s0, e0)
        if m is not None:
            try:
                return (float(m.group(1)), float(m.group(2)), float(m.group(3)))
            except ValueError:
                pass
        vals = self.floats(i)
        return tuple(vals[:3]) if len(vals) >= 3 else None

    def floats(self, i: int) -> List[float]:
        """Alle Zahlenwerte einer Entity (Strings maskiert)."""
        s, e = self.span(i)
        raw = _STRING.sub(b"''", self._buf[s:e])
        raw = _REF.sub(b"", raw)
        return [float(x) for x in re.findall(rb"[-+]?\d*\.\d*(?:[eE][-+]?\d+)?|[-+]?\d+\.", raw)]

    # ------------------------------------------------------------- Traversal

    def closure_array(self, roots: Iterable[int],
                      stop_types: Sequence[str] = ()) -> np.ndarray:
        """Transitive Huelle als sortiertes Index-Array (vektorisierte BFS).

        Die fruehere Fassung lief als Python-Schleife mit Set und Stack --
        je Kante ein Hash-Lookup plus int()-Boxing. Diese Fassung expandiert
        die Front je Ebene EN BLOC ueber den CSR-Zeiger (repeat/arange-
        Gather); das ist bei grossen Subgraphen um ein Vielfaches schneller
        und erzeugt keine Millionen Python-Ints.
        """
        indptr, indices, tcode = self.indptr, self.indices, self.type_code
        frontier = np.unique(np.asarray(list(roots), dtype=np.int64))
        seen = np.zeros(self.n, dtype=bool)
        if frontier.size:
            frontier = frontier[(frontier >= 0) & (frontier < self.n)]
            seen[frontier] = True

        stop_mask = None
        if stop_types:
            stop_codes = [self._type_index[s.upper()] for s in stop_types
                          if s.upper() in self._type_index]
            if stop_codes:
                stop_mask = np.isin(tcode, np.asarray(stop_codes, dtype=tcode.dtype))

        while frontier.size:
            if stop_mask is not None:
                frontier = frontier[~stop_mask[frontier]]
                if not frontier.size:
                    break
            s = indptr[frontier]
            c = (indptr[frontier + 1] - s).astype(np.int64)
            total = int(c.sum())
            if total == 0:
                break
            # Gather aller Nachbarlisten in einem Rutsch:
            # offsets[k] laeuft blockweise s[i]..s[i]+c[i]-1 durch.
            offs = np.repeat(s - np.concatenate(([0], np.cumsum(c[:-1]))), c) \
                + np.arange(total, dtype=np.int64)
            neigh = indices[offs].astype(np.int64, copy=False)
            neigh = np.unique(neigh)
            new = neigh[~seen[neigh]]
            seen[new] = True
            frontier = new
        return np.flatnonzero(seen)

    def closure(self, roots: Iterable[int], stop_types: Sequence[str] = ()) -> Set[int]:
        """Transitive Huelle: alle von `roots` erreichbaren Entities."""
        return set(self.closure_array(roots, stop_types).tolist())

    def type_histogram(self, nodes) -> Dict[str, int]:
        arr = nodes if isinstance(nodes, np.ndarray) \
            else np.fromiter(nodes, dtype=np.int64)
        if not arr.size:
            return {}
        counts = np.bincount(self.type_code[arr],
                             minlength=len(self.type_names))
        return {self.type_names[c]: int(counts[c])
                for c in np.flatnonzero(counts)}

    # ------------------------------------------------------------------ Info

    def summary(self) -> Dict[str, object]:
        return {
            "path": self.path,
            "schema": self.schema,
            "exporter": self.exporter,
            "entities": int(self.n),
            "references": int(len(self.indices)),
            "distinct_types": len(self.type_names),
        }
