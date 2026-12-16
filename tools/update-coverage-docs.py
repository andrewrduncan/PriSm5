#!/usr/bin/env python3
"""Writes the shader instruction coverage into docs/gpu-coverage.md (the table) and docs/rdna-coverage.svg (the map).

Usage: RDNACOV_TSV=cov.tsv cargo test --release -p rdna coverage_report -- --ignored
       tools/update-coverage-docs.py cov.tsv
"""
import csv
import re
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"
CHECKED, TRANSLATED, DECODED = "#0e3d7e", "#257de0", "#84b9f3"


def level(row):
    """The map's colour and words for an instruction."""
    if row["translated"] != "1":
        return DECODED, "decoded, not translated"
    if row["conformance"] == "1":
        return CHECKED, "translated and checked by a conformance case"
    return TRANSLATED, "translated"


def table_cells(rows):
    emulated = [r["emulated"] for r in rows]
    runs = "n/a" if set(emulated) == {"-"} else str(emulated.count("1"))
    counts = [len(rows)] + [sum(r[c] == "1" for r in rows) for c in ("decoded", "translated")]
    return [*map(str, counts), runs, str(sum(r["conformance"] == "1" for r in rows))]


def update_table(text, rows):
    for enc in dict.fromkeys(r["encoding"] for r in rows):
        cells = " | ".join(table_cells([r for r in rows if r["encoding"] == enc]))
        text, n = re.subn(rf"^(\| {enc} \| [^|]+ \| ).*$", rf"\g<1>{cells} |", text, flags=re.M)
        assert n == 1, enc
    total = table_cells(rows)
    total[3] += f" of {sum(r['emulated'] != '-' for r in rows)}"
    line = "| **Total** | | " + " | ".join(f"**{c}**" for c in total) + " |"
    text, n = re.subn(r"^\| \*\*Total\*\* .*$", line, text, flags=re.M)
    assert n == 1
    return text


def update_map(svg, rows):
    by_name = {(r["name"], r["encoding"]): level(r) for r in rows}
    seen = set()

    def square(m):
        key = (m[3], m[4])
        seen.add(key)
        colour, words = by_name[key]
        return f'{m[1]}fill="{colour}"{m[2]}<title>{m[3]} ({m[4]}): {words}</title>'

    svg = re.sub(r'(<rect [^>]*)fill="#\w+"([^>]*>)<title>(\S+) \((\w+)\): [^<]*</title>', square, svg)
    assert seen == set(by_name), "the map's squares are not the reference's rows"
    levels = [level(r)[0] for r in rows]
    for colour, words in ((CHECKED, "translated and checked by a conformance case"), (TRANSLATED, "translated"), (DECODED, "decoded, not translated")):
        svg, n = re.subn(rf">{words} \(\d+\)</text>", f">{words} ({levels.count(colour)})</text>", svg)
        assert n == 1, words
    return svg


def main():
    with open(sys.argv[1], newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    for name, update in (("gpu-coverage.md", update_table), ("rdna-coverage.svg", update_map)):
        path = DOCS / name
        path.write_text(update(path.read_text(), rows))


if __name__ == "__main__":
    main()
