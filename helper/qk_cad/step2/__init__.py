"""step2 -- Vernetzungsstufe der CAD-Pipeline, Auszug fuer Operandi.

Aus qk_cad 1.66.6 uebernommen ist die Vernetzung mit dem CAD-Kernel
(`obj._netz`: lod0, verschweisst, Raster, SubD-Kontrollnetz aus `subd`)
und alles, was sie importiert. Weggelassen: die Stapel-Pipeline und
Kommandozeile (pipeline, cli), LOD1-3 mit dem Loecherfilter (holes),
Stab-Erkennung (rods) und Prototyp-Einstellungen (overrides).
"""

from .occ import BINDING, HAVE_OCC, describe

__version__ = "0.7.0+operandi"
