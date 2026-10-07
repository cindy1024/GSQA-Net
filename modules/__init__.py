"""Public package API with lazy imports for optional heavy dependencies."""

from importlib import import_module

__all__ = [
    'Trainer2D',
    'Trainer3D',
    'TrainerHybrid',
    'Tester'
]

_EXPORTS = {
    'Trainer2D': ('.trainer_2d', 'Trainer2D'),
    'Trainer3D': ('.trainer_3d', 'Trainer3D'),
    'TrainerHybrid': ('.trainer_hybrid', 'TrainerHybrid'),
    'Tester': ('.tester', 'Tester'),
}


def __getattr__(name: str):
    """Load trainers only when they are requested from the package API."""
    try:
        module_name, attribute_name = _EXPORTS[name]
    except KeyError as error:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}') from error
    value = getattr(import_module(module_name, __name__), attribute_name)
    globals()[name] = value
    return value
