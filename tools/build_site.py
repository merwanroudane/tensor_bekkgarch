"""Fill tools/site_template.html with real outputs -> docs/index.html.

Markers: {{HTML:path}} raw HTML;  {{ESC:path[:a:b]}} HTML-escaped text (optional 1-based line range,
b may be END).
"""
import html
import re
from pathlib import Path

root = Path(__file__).resolve().parents[1]


def repl(m):
    parts = m.group(1).split(":")
    txt = (root / parts[1]).read_text(encoding="utf-8").rstrip("\n")
    if parts[0] == "HTML":
        return txt
    if parts[0] == "ESC":
        if len(parts) > 2:
            lines = txt.splitlines()
            a = int(parts[2]) - 1
            b = len(lines) if parts[3] == "END" else int(parts[3])
            txt = "\n".join(lines[a:b]).strip("\n")
        return html.escape(txt, quote=False)
    raise ValueError(m.group(0))


tpl = (root / "tools/site_template.html").read_text(encoding="utf-8")
out = re.sub(r"\{\{((?:HTML|ESC):[^{}]+)\}\}", repl, tpl)
(root / "docs/index.html").write_text(out, encoding="utf-8")
(root / "docs/.nojekyll").write_text("", encoding="utf-8")
print("docs/index.html written,", len(out), "chars")
