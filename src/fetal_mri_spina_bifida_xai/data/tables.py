"""Small helpers shared by the modules that read tables."""

from collections.abc import Iterable


def require_columns(columns: Iterable[str], required: Iterable[str], what: str) -> None:
    """Check that a table has every required column.

    Args:
        columns: The columns the table has.
        required: The columns it must have.
        what: How to name the table in the error message, for example ``"labels table"`` or a path.

    Raises:
        ValueError: If a required column is missing; the message lists the missing columns in the
            order of ``required``.
    """
    present = set(columns)
    missing = [name for name in required if name not in present]
    if missing:
        raise ValueError(f"{what} is missing columns: {missing}")
