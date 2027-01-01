#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""The guides of a package, as plain text that Notepad shows well, from docs/guide and docs/Changelog.txt.
Usage: make_guides.py <repository> <OptiScaler | Standalone> <folder>"""
import pathlib
import re
import sys
import textwrap

WIDTH = 100


def inline(s):
    s = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", lambda m: m[2] if m[1] in m[2] else f"{m[1]} ({m[2]})", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    s = re.sub(r"\*\*([^*]+)\*\*", lambda m: m[1] if m[1][-1] in ".:" or m[1].count(" ") > 9 else f'"{m[1]}"', s)
    s = re.sub(r"(?<![\w*])\*([^*\s][^*]*)\*(?![\w*])", r'"\1"', s)
    return s.replace("`", "")


def wrap(s, first, rest):
    # an address is never broken
    return textwrap.fill(inline(s), WIDTH, initial_indent=first, subsequent_indent=rest, break_long_words=False, break_on_hyphens=False)


def plain(md):
    out, block, table = [], None, []  # block: [first indent, next indent, text] of the paragraph or the point that is being read

    def close():
        nonlocal block
        if block:
            out.append(wrap(block[2], block[0], block[1]))
            block = None

    def close_table():
        if table:
            head, rows = table[0], table[2:]
            for row in rows:
                out.append(wrap(row[0], "- ", "  "))
                out.extend(wrap(f"{h}: {c}", "    ", "      ") for h, c in zip(head[1:], row[1:]) if c)
            table.clear()

    code = False
    for line in md.splitlines():
        if line.startswith("```"):
            close()
            code = not code
            continue
        if code:
            out.append("    " + line)
            continue
        if line.startswith("|"):
            close()
            table.append([c.strip() for c in re.split(r"(?<!\\)\|", line)[1:-1]])
            continue
        close_table()
        if not line.strip():
            close()
            if out and out[-1]:
                out.append("")
            continue
        heading = re.match(r"(#+) (.*)", line)
        if heading:
            close()
            text = inline(heading[2])
            out += [text.upper(), "=" * len(text)] if len(heading[1]) == 1 else [text, "-" * len(text)] if len(heading[1]) == 2 else [text]
            continue
        point = re.match(r"( *)([-*]|\d+\.) (.*)", line)
        if point:
            close()
            lead = " " * len(point[1]) + point[2] + " "
            block = [lead, " " * len(lead), point[3]]
        elif block:
            block[2] += " " + line.strip()
        else:
            block = ["", "", line.strip()]
    close()
    close_table()
    return "\n".join(out).strip() + "\n"


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.replace("\r\n", "\n").replace("\n", "\r\n").encode("ascii" if text.isascii() else "utf-8-sig"))


def main():
    repo, edition, to = pathlib.Path(sys.argv[1]), sys.argv[2], pathlib.Path(sys.argv[3])
    docs = repo / "docs"

    def text(path):
        return plain(path.read_text(encoding="utf-8"))

    write(to / "Changelog.txt", (docs / "Changelog.txt").read_text(encoding="utf-8"))
    pages = sorted((docs / "guide" / edition.lower()).glob("*.md"))
    if len(pages) < 9:
        sys.exit(f"{edition}: only {len(pages)} guides")
    for page in pages:
        write(to / f"{page.stem}.txt", text(page))
    if edition == "Standalone":
        write(to / "Reference.txt", text(docs / "STANDALONE.md"))


main()
