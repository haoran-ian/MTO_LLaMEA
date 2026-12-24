"""MToP two-task ports, with hard per-task budgets."""
from functools import partial
from .multifactorial import multifactorial
from .multipopulation import mfmp, mtea_ad, mtes_kg

METHODS = {name: partial(multifactorial, method=name)
           for name in ("AT-MFEA", "MFEA-AKT", "MFEA-DGD")}
METHODS.update({"MFMP": mfmp, "MTEA-AD": mtea_ad, "MTES-KG": mtes_kg})


