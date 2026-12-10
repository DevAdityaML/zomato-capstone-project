"""Small helpers to write Markdown tables without extra dependencies (no tabulate needed)."""
import os
import re

import pandas as pd


def _cell(text):
    """A '|' inside a cell would split the Markdown column, so escape it."""
    return str(text).replace("|", "\\|")


def _fmt(v, decimals):
    if isinstance(v, float) and v != v:   # NaN -> empty cell
        return ""
    if isinstance(v, float):
        return f"{v:,.{decimals}f}"
    if isinstance(v, int) and not isinstance(v, bool):
        return f"{v:,}"
    return str(v)


def md_table(df, decimals=4, index=False):
    """Return a DataFrame as a Markdown table string."""
    if index:
        df = df.reset_index()
    cols = [_cell(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for row in df.itertuples(index=False):
        vals = []
        for v in row:
            if hasattr(v, "item"):  # numpy scalar -> python scalar
                v = v.item()
            vals.append(_cell(_fmt(v, decimals)))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


class Report:
    """Collects Markdown sections and writes them to one file."""

    def __init__(self, title):
        self.parts = [f"# {title}\n"]

    def h(self, text, level=2):
        self.parts.append(f"\n{'#' * level} {text}\n")

    def p(self, text):
        self.parts.append(text + "\n")

    def table(self, df, decimals=4, index=False):
        self.parts.append(md_table(df, decimals, index) + "\n")

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.parts))

    def body(self):
        """Everything except the title line, for use as one section of a larger report."""
        return "\n".join(self.parts[1:])


def write_section(path, key, markdown, title, order):
    """Insert or replace one named section of a Markdown report built by several scripts.

    Sections are kept between <!-- section:key --> and <!-- end:key --> markers and written in `order`,
    so each script can update its own part of the report without touching the others.
    """
    sections = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            old = f.read()
        for k, body in re.findall(r"<!-- section:(\w+) -->\n(.*?)<!-- end:\1 -->", old, flags=re.S):
            sections[k] = body
    sections[key] = markdown.rstrip() + "\n"
    parts = [f"# {title}\n"]
    for k in order:
        if k in sections:
            parts.append(f"<!-- section:{k} -->\n{sections[k]}<!-- end:{k} -->\n")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))