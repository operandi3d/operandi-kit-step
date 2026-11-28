"""step1 -- Kernel-Stufe der CAD-Pipeline (Open Cascade), Auszug fuer Operandi.

Aus qk_cad 1.66.6 uebernommen sind nur die Bindungsschicht (`occ`) und das
Nullen auf das kanonische Frame (`frame`). Defeaturing, Fasen und die
Stapel-Pipeline (clean, chamfer, pipeline, cli) gehoeren nicht zum
STEP-Import-Kit.
"""

from .occ import BINDING, HAVE_OCC, OCCMissing, describe
from .frame import canonical_matrix, apply, compose, world_matrix

__version__ = "0.3.0+operandi"
