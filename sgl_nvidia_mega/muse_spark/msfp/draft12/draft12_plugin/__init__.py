"""DRAFT-12 SGLang plugin: pfk PDL early-weight L2 prefetch for the drafter ccx / gate_up_silu GEMMs (see hooks.py)."""


def register():
    from . import hooks

    hooks.register()
