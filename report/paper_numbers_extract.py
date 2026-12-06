"""Extract every number of reports/paper_snapshot.md with its anchor and a short quote (helper of paper_number_diff.py)."""
import re
from pathlib import Path

STRUCT = re.compile(r"(Sections?|Tables?|Figures?|Contributions?|contribution|Steps?)\s+\d+(\.\d+)?([–-]\d+(\.\d+)?)?"
                    r"(\s*(,|and|or)\s*\d+(\.\d+)?)*")
IDS = re.compile(r"\b(R[1-6]|S[1-5]|D[1-4]|v[1-5]a?|e_\d+_\d+\w*|v_\d+_\d+\w*|f[2-5])\b")
CITE = re.compile(r"\[@[^\]]*\]|\^[a-z]+\d+[a-z]?|!\[\[[^\]]*\]\]|\[\[[^\]]*\]\]")
NUM = re.compile(r"(?<![\w.])[-−+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s?%)?(?![\w])")


def paragraphs(text):
    """(anchor, line_no, text) units: paragraphs ending in ^id, table rows, headings, captions."""
    lines = text.split("\n")
    out, buf, start, table, in_math, section = [], [], 0, None, False, ""
    for i, line in enumerate(lines, 1):
        s = line.strip()
        if s == "$$":
            in_math = not in_math
            continue
        if s.startswith("$$") and s.endswith("$$"):
            continue
        if in_math or s.startswith("%%") or not s:
            if buf:
                out.append((f"{section} (para)", start, " ".join(buf)))
                buf = []
            continue
        item = re.match(r"^(\d+)\. \*\*", s)
        if item:
            if buf:
                out.append((f"{section} (para)", start, " ".join(buf)))
                buf = []
            out.append((f"Contribution {item.group(1)}", i, s))
            continue
        if s.startswith("#"):
            section = s.lstrip("#").strip()
            continue
        if s.startswith("**Table"):
            table = re.match(r"\*\*Table (\d+)", s).group(1)
            out.append((f"Table {table} caption", i, s))
            continue
        if s.startswith("**Figure"):
            figure = re.match(r"[*]+Figure (\d+)", s).group(1)
            out.append((f"Figure {figure} caption", i, s))
            continue
        if s.startswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if set("".join(cells)) <= set("-: "):
                continue
            if cells and table and not any(c in ("Model", "Part", "Source", "Dataset", "Step", "Change", "ID", "Group",
                                                 "Set", "Metric", "Setting", "Version", "White addresses",
                                                 "Node statistics at test time") for c in cells[:1]):
                out.append((f"Table {table} | {cells[0][:40].strip()}", i, s))
            elif cells and table:
                out.append((f"Table {table} header", i, s))
            continue
        table = table if s.startswith("|") else None
        buf.append(s)
        if buf and not start:
            start = i
        m = re.search(r"\^([a-z]+\d+[a-z]?)\s*$", s)
        if m:
            out.append((f"^{m.group(1)}", start, " ".join(buf)))
            buf, start = [], 0
        elif len(buf) == 1:
            start = i
    if buf:
        out.append((f"{section} (para)", start, " ".join(buf)))
    return out


def numbers(anchor, text):
    clean = CITE.sub(" ", text)
    clean = STRUCT.sub(" ", clean)
    clean = IDS.sub(" ", clean)
    clean = clean.replace("{,}", ",")
    found = []
    for m in NUM.finditer(clean):
        token = m.group(0).strip()
        words = clean[:m.start()].split()[-7:] + [token] + clean[m.end():].split()[:4]
        quote = " ".join(words)
        words = quote.split()
        found.append((token, " ".join(words[:12]), m.start()))
    return found


def extract(path="reports/paper_snapshot.md"):
    text = Path(path).read_text()
    marker = "All entries of reports/paper_number_diff.csv refer to this exact text."
    offset = text[:text.index(marker)].count("\n") if marker in text else 0
    body = text.split(marker, 1)[-1]
    body = body.split("\n## References", 1)[0]
    rows = []
    for anchor, line, para in paragraphs(body):
        if anchor is None:
            continue
        for k, (token, quote, pos) in enumerate(numbers(anchor, para)):
            rows.append({"anchor": anchor, "line": line + offset, "k": k, "token": token, "quote": quote})
    return rows


if __name__ == "__main__":
    import sys
    rows = extract(sys.argv[1] if len(sys.argv) > 1 else "reports/paper_snapshot.md")
    from collections import Counter
    print(len(rows))
    for r in rows:
        print(f"{r['anchor']:38s} {r['token']:>12s} | {r['quote']}")
