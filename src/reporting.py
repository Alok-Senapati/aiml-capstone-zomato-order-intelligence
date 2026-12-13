"""Persist computed results in the repository's text deliverables."""

from pathlib import Path

import pandas as pd


def split():
    return tuple(pd.read_csv(Path("data") / f"{name}.csv") for name in ("train", "test"))


def table(frame):
    return frame.to_markdown(index=False, floatfmt=".5f")


def write(path, *sections):
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
