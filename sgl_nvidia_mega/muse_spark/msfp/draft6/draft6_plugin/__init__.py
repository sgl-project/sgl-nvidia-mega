"""DRAFT-6 SGLang plugin: DFlash drafter step-time levers on the TP8 mk D (see hooks.py)."""


def register():
    from . import hooks

    hooks.register()
