"""DRAFT-3 SGLang plugin: DFlash drafter GEMM-chain levers on the TP8 decode (see hooks.py)."""


def register():
    from . import hooks

    hooks.register()
