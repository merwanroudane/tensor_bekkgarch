"""Fill tools/README_template.md with real outputs -> README.md (keeps README and examples in sync).

Markers:
  {{FILE:path}}                       whole file
  {{LINES:path:a:b}}                  lines a..b (1-based, inclusive)
  {{BETWEEN:path:start:end[:back]}}   from the first line containing `start` (minus `back` lines)
                                      up to the line before the first later line containing `end`
                                      (`END` = end of file)
"""
import re
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]


def read(p):
    return (root / p).read_text(encoding="utf-8").rstrip("\n")


def between(p, start, end, back=0):
    lines = read(p).splitlines()
    i = next(k for k, l in enumerate(lines) if start in l)
    i = max(0, i - back)
    if end == "END":
        j = len(lines)
    else:
        j = next(k for k in range(i + 1, len(lines)) if end in lines[k])
    return "\n".join(l.rstrip() for l in lines[i:j]).rstrip("\n")


def repl(m):
    parts = m.group(1).split(":")
    kind = parts[0]
    if kind == "FILE":
        return read(parts[1])
    if kind == "LINES":
        lines = read(parts[1]).splitlines()
        return "\n".join(l.rstrip() for l in lines[int(parts[2]) - 1:int(parts[3])])
    if kind == "BETWEEN":
        back = int(parts[4]) if len(parts) > 4 else 0
        return between(parts[1], parts[2], parts[3], back)
    raise ValueError(m.group(0))


tpl = read("tools/README_template.md")
out = re.sub(r"\{\{([^{}]+)\}\}", repl, tpl)
(root / "README.md").write_text(out + "\n", encoding="utf-8")
print("README.md written,", len(out.splitlines()), "lines")
