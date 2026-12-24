"""Backward-compat shim: the V3 scaled-NACR head now lives in ``direct_nacr_head.py``.

Re-exports the pickled names so Model B checkpoints that reference
``direct_nacr_head_v3.<Class>`` still load at FSSH time. Do not add logic here.
"""
from direct_nacr_head import (  # noqa: F401
    DirectScaledNACRV3Layer,
    DirectScaledNACRV3Node,
    V3_MODES,
)
