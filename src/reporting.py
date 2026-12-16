"""Persist computed results in the repository's text deliverables."""

from pathlib import Path

import pandas as pd


def split():
    """Read the raw train and test CSVs in that order, preserving missing values."""
    return tuple(pd.read_csv(Path("data") / f"{name}.csv") for name in ("train", "test"))


def table(frame):
    """Render a DataFrame as Markdown with five decimal places and no index.

    Args:
        frame (pd.DataFrame): Results to display as rows and columns.
    """
    return frame.to_markdown(index=False, floatfmt=".5f")


def write(path, *sections):
    """Create the parent directory and overwrite a UTF-8 report with separated sections.

    Args:
        path (str | Path): Destination of the UTF-8 report.
        *sections (str): Report fragments in display order.
    """
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
