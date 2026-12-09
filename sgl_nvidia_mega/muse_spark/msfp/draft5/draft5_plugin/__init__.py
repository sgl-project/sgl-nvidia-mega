"""DRAFT-5 SGLang plugin: DFlash draft attention on the TP8 decode (see hooks.py)."""


def register():
    from . import hooks

    hooks.register()
