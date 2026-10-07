"""Command-line helpers shared by training and evaluation entry points."""

from __future__ import annotations


def parse_overrides(arguments: list[str]) -> dict[str, str]:
    """Parse ``--path.to.key=value`` configuration overrides.

    Values are kept as strings here and converted using the destination YAML
    value's type by :func:`modules.common.utils.override_value_in_dict`.
    """
    overrides = {}
    for argument in arguments:
        item = argument.lstrip('-')
        if '=' not in item:
            raise ValueError(
                f'Invalid override {argument!r}; expected --path.to.key=value'
            )
        key, value = item.split('=', 1)
        if not key:
            raise ValueError(f'Invalid override {argument!r}; key cannot be empty')
        overrides[key] = value
    return overrides
