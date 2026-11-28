"""
step0.guard -- Vorabschaetzung und Schutz vor Speicherueberlauf.

Anlass: Eine grosse Datei liess das Wirtsprogramm ueber den Arbeitsspeicher
hinaus wachsen und den Rechner einfrieren. Ursache war eine Kaskade in der Verweisverfolgung (siehe
tests/test_cascade.py), aber die Lehre bleibt: Ein Werkzeug darf den
Arbeitsplatz nicht mitreissen. Deshalb wird vor dem Lauf abgeschaetzt, ob der
Speicher reicht -- und im Zweifel abgebrochen, bevor irgendetwas passiert.

Die Schaetzung stuetzt sich auf gemessene Werte: rund 140 Byte je Entity im
Spitzenverbrauch, bei etwa 25 Entities je Kilobyte Datei. Beides wurde an
synthetischen Dateien von 8 bis 140 MB bestimmt und ist dort linear.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, Optional

# Gemessen an synthetischen Dateien von 16 bis 280 MB. Entscheidend ist der
# ANONYME Speicher: gemappte Dateiseiten zaehlen zwar in die RSS-Statistik,
# kann das Betriebssystem aber jederzeit verwerfen und loesen keinen
# Speichermangel aus. Wer sie mitrechnet, blockiert Laeufe grundlos.
#
# Messreihe (anonym): 0,35 Mio. -> 61 MB | 2,79 Mio. -> 223 MB
#                     5,58 Mio. -> 406 MB
# Ausgleichsgerade:   40 MB Grundlast + 66 Byte je Entity
BASE_BYTES = 40e6
BYTES_PER_ENTITY = 66
ENTITIES_PER_MB = 17_000         # Mittel realer Exporte (14.500 bis 21.000)
SAFETY = 1.5                     # Reserve fuer Manifest, Fragmentierung, Spitzen


class MemoryGuardError(RuntimeError):
    """Wird geworfen, wenn der Lauf den Arbeitsspeicher sprengen wuerde."""


def _linux_available() -> Optional[int]:
    avail = None
    try:
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
                    break
    except Exception:
        return None
    # In Containern zeigt /proc/meminfo den Wirt; die cgroup-Grenze gilt.
    for path, used_path in (
            ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
            ("/sys/fs/cgroup/memory/memory.limit_in_bytes",
             "/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        try:
            with open(path, encoding="ascii") as handle:
                raw = handle.read().strip()
            if raw in ("max", ""):
                continue
            limit = int(raw)
            if limit > (1 << 62):
                continue
            with open(used_path, encoding="ascii") as handle:
                used = int(handle.read().strip())
            free_in_group = max(limit - used, 0)
            avail = min(avail, free_in_group) if avail else free_in_group
        except Exception:
            continue
    return avail


def _macos_available() -> Optional[int]:
    """Verfuegbarer Speicher unter macOS.

    Wichtig: SC_AVPHYS_PAGES zaehlt dort nur wirklich freie Seiten. macOS
    haelt aber grosse Mengen als Cache (inactive, speculative, purgeable),
    die bei Bedarf sofort freigegeben werden. Wer nur die freien Seiten
    zaehlt, meldet auf einem 64-GB-Mac schnell "kein Speicher" und blockiert
    Laeufe, die problemlos durchliefen. Deshalb wird vm_stat ausgewertet.
    """
    import re
    import subprocess
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True,
                             timeout=10).stdout
    except Exception:
        return None
    m = re.search(r"page size of (\d+) bytes", out)
    page = int(m.group(1)) if m else 4096
    counts = {}
    for line in out.splitlines():
        m = re.match(r'"?Pages ([^":]+)"?:\s+(\d+)', line)
        if m:
            counts[m.group(1).strip().lower()] = int(m.group(2))
    usable_pages = (counts.get("free", 0)
                    + counts.get("inactive", 0)
                    + counts.get("speculative", 0)
                    + counts.get("purgeable", 0))
    return usable_pages * page if usable_pages else None


def _windows_available() -> Optional[int]:
    try:
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        status = Status()
        status.dwLength = ctypes.sizeof(Status)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return int(status.ullAvailPhys)
    except Exception:
        return None


def available_bytes() -> Optional[int]:
    """Verfuegbarer Arbeitsspeicher, plattformabhaengig ermittelt.

    Gibt None zurueck, wenn keine verlaessliche Angabe moeglich ist. Der
    Aufrufer warnt dann nur, statt zu blockieren -- ein falscher Alarm waere
    schlimmer als eine fehlende Vorwarnung.
    """
    if sys.platform.startswith("linux"):
        return _linux_available()
    if sys.platform == "darwin":
        return _macos_available()
    if sys.platform.startswith("win"):
        return _windows_available()
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        return None


def estimate(path: str) -> Dict[str, float]:
    """Schaetzt Entity-Zahl und Spitzenverbrauch aus der Dateigroesse."""
    size = os.path.getsize(path)
    entities = size / 1e6 * ENTITIES_PER_MB
    peak = (BASE_BYTES + entities * BYTES_PER_ENTITY) * SAFETY
    avail = available_bytes()
    return {
        "file_bytes": size,
        "file_mb": size / 1e6,
        "estimated_entities": entities,
        "estimated_peak_bytes": peak,
        "estimated_peak_gb": peak / 1e9,
        "estimated_mapped_gb": size / 1e9,
        "estimated_seconds": entities * 10.4e-6,
        "available_bytes": avail,
        "available_gb": (avail / 1e9) if avail else None,
    }


def check(path: str, reserve_gb: float = 2.0, raise_on_fail: bool = True
          ) -> Dict[str, float]:
    """Prueft vor dem Lauf, ob der Speicher reicht.

    `reserve_gb` bleibt fuer das Wirtsprogramm frei -- dort liegt die
    geoeffnete Szene, die nicht durch die Analyse verdraengt werden soll.
    """
    info = estimate(path)
    avail = info["available_bytes"]
    info["ok"] = True
    info["message"] = ""

    if avail is None:
        info["message"] = ("Verfuegbarer Speicher nicht ermittelbar -- "
                           "geschaetzter Bedarf %.1f GB." % info["estimated_peak_gb"])
        return info

    usable = avail - reserve_gb * 1e9
    if info["estimated_peak_bytes"] > usable:
        info["ok"] = False
        info["message"] = (
            "Diese Datei ist fuer den verfuegbaren Speicher zu gross.\n"
            "  Datei            : %.0f MB (geschaetzt %.1f Mio. Entities)\n"
            "  geschaetzter Bedarf: %.1f GB anonymer Speicher\n"
            "  verfuegbar       : %.1f GB (abzueglich %.1f GB Reserve)\n"
            "Empfehlung: die Datei zuerst zerlegen und die Teile einzeln "
            "verarbeiten:\n"
            "  python -m step0 split \"%s\" -o chunks/ --depth 2"
            % (info["file_mb"], info["estimated_entities"] / 1e6,
               info["estimated_peak_gb"], avail / 1e9, reserve_gb, path))
        if raise_on_fail:
            raise MemoryGuardError(info["message"])
    elif info["estimated_peak_bytes"] > usable * 0.6:
        info["message"] = (
            "Knapp: geschaetzter Bedarf %.1f GB bei %.1f GB verfuegbar. "
            "Andere Programme moeglichst schliessen."
            % (info["estimated_peak_gb"], avail / 1e9))
    return info


def summary(path: str) -> str:
    info = estimate(path)
    lines = ["Datei               : %.1f MB" % info["file_mb"],
             "geschaetzte Entities: %.1f Mio." % (info["estimated_entities"] / 1e6),
             "geschaetzter Speicher: %.1f GB (anonym, entscheidend)" % info["estimated_peak_gb"],
             "  zzgl. Dateimapping: %.1f GB (verwerfbar, kein Engpass)" % info["estimated_mapped_gb"],
             "geschaetzte Laufzeit : %.0f s" % info["estimated_seconds"]]
    if info["available_gb"]:
        lines.append("verfuegbar          : %.1f GB" % info["available_gb"])
    return "\n".join(lines)
