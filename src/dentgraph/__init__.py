"""V1 state and compiler. Pure protocol parsing does not require PyTorch."""
__all__ = ["default_dentgraph", "apply_dentpatch", "DentGraphCompiler"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    from . import compiler
    return getattr(compiler, name)
