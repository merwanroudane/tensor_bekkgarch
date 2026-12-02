"""Journal-style tables: one underlying DataFrame, three renderings
(aligned text, LaTeX booktabs, Markdown) so they can never disagree.

Author: Dr Merwan Roudane <merwanroudane920@gmail.com>
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

__all__ = ["stars", "JournalTable", "fmt_num"]


def stars(p: float) -> str:
    """Significance stars: *** p<0.01, ** p<0.05, * p<0.10.

    Examples
    --------
    >>> stars(0.003), stars(0.04), stars(0.07), stars(0.5)
    ('***', '**', '*', '')
    """
    if p is None or not np.isfinite(p):
        return ""
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def fmt_num(x, digits: int = 4) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    try:
        if not np.isfinite(x):
            return ""
    except TypeError:
        return str(x)
    if isinstance(x, (int, np.integer)):
        return f"{x:d}"
    return f"{x:.{digits}f}"


class JournalTable:
    """A titled table with a header block, an aligned body and footnotes.

    Parameters
    ----------
    frame : DataFrame
        The body. Strings are printed verbatim; numbers with ``digits`` decimals.
    title : str
    header : list of (label, value) pairs printed above the body (model / sample block).
    notes : list of str, printed below the closing rule.
    digits : int
    index_name : str, label of the first (index) column.

    Examples
    --------
    >>> import pandas as pd
    >>> t = JournalTable(pd.DataFrame({"a": [1.23456]}, index=["x"]), title="Demo")
    >>> "Demo" in str(t)
    True
    """

    def __init__(self, frame: pd.DataFrame, title: str = "", header: Optional[List] = None,
                 notes: Optional[Sequence[str]] = None, digits: int = 4, index_name: str = "",
                 sections: Optional[dict] = None):
        self.frame = frame
        self.title = title
        self.header = list(header or [])
        self.notes = list(notes or [])
        self.digits = digits
        self.index_name = index_name
        self.sections = dict(sections or {})  # {row label: section title printed above it}

    # ------------------------------------------------------------------ text
    def _cells(self):
        body = [[str(i)] + [fmt_num(v, self.digits) for v in row] for i, row in zip(self.frame.index, self.frame.values)]
        cols = [self.index_name] + [str(c) for c in self.frame.columns]
        return cols, body

    def as_text(self) -> str:
        cols, body = self._cells()
        widths = [max(len(c), *(len(r[j]) for r in body)) if body else len(c) for j, c in enumerate(cols)]
        widths = [w + 2 for w in widths]
        total = sum(widths)
        if self.header:
            half_n = (len(self.header) + 1) // 2
            hw_l = max(len(str(a)) for a, _ in self.header[:half_n])
            hw_r = max([len(str(a)) for a, _ in self.header[half_n:]] or [0])
            left = [f"{str(a):<{hw_l}} : {b}" for a, b in self.header[:half_n]]
            right = [f"{str(a):<{hw_r}} : {b}" for a, b in self.header[half_n:]]
            lw = max(len(s) for s in left) + 4
            total = max(total, lw + max([len(s) for s in right] or [0]))
        rule = "=" * total
        thin = "-" * total
        out = [rule]
        if self.title:
            out.append(self.title.center(total).rstrip())
            out.append(rule)
        if self.header:
            for i in range(half_n):
                ln = left[i]
                if i < len(right):
                    ln = f"{ln:<{lw}}{right[i]}"
                out.append(ln.rstrip())
            out.append(thin)
        out.append(cols[0].ljust(widths[0]) + "".join(c.rjust(w) for c, w in zip(cols[1:], widths[1:])))
        out.append(thin)
        for lab, r in zip(self.frame.index, body):
            if lab in self.sections:
                out.append(self.sections[lab])
            out.append(r[0].ljust(widths[0]) + "".join(c.rjust(w) for c, w in zip(r[1:], widths[1:])))
        out.append(rule)
        for n in self.notes:
            out.append(n)
        return "\n".join(out)

    def __str__(self) -> str:
        return self.as_text()

    def __repr__(self) -> str:
        return self.as_text()

    def _repr_html_(self) -> str:
        return self.to_html()

    # ----------------------------------------------------------------- latex
    def to_latex(self, caption: Optional[str] = None, label: Optional[str] = None) -> str:
        """LaTeX ``table`` with ``booktabs`` rules and a notes row."""
        cols, body = self._cells()

        def esc(s: str) -> str:
            return (s.replace("\\", "\\textbackslash{}").replace("&", "\\&").replace("%", "\\%")
                    .replace("_", "\\_").replace("#", "\\#"))

        def star_tex(s: str) -> str:
            core = s.rstrip("*")
            n = len(s) - len(core)
            return esc(core) + (f"$^{{{'*' * n}}}$" if n else "")

        align = "l" + "r" * (len(cols) - 1)
        lines = ["\\begin{table}[htbp]", "\\centering"]
        cap = caption if caption is not None else self.title
        if cap:
            lines.append(f"\\caption{{{esc(cap)}}}")
        if label:
            lines.append(f"\\label{{{label}}}")
        lines.append(f"\\begin{{tabular}}{{{align}}}")
        lines.append("\\toprule")
        lines.append(" & ".join(esc(c) for c in cols) + " \\\\")
        lines.append("\\midrule")
        for lab, r in zip(self.frame.index, body):
            if lab in self.sections:
                lines.append(f"\\multicolumn{{{len(cols)}}}{{l}}{{\\textit{{{esc(self.sections[lab].strip())}}}}} \\\\")
            lines.append(" & ".join([esc(r[0])] + [star_tex(c) for c in r[1:]]) + " \\\\")
        lines.append("\\bottomrule")
        if self.notes:
            note = " ".join(self.notes)
            lines.append(f"\\multicolumn{{{len(cols)}}}{{p{{0.9\\linewidth}}}}{{\\footnotesize {esc(note)}}} \\\\")
        lines.append("\\end{tabular}")
        lines.append("\\end{table}")
        return "\n".join(lines)

    # -------------------------------------------------------------- markdown
    def to_markdown(self) -> str:
        cols, body = self._cells()
        out = []
        if self.title:
            out.append(f"**{self.title}**\n")
        if self.header:
            out.append("  \n".join(f"{a}: {b}" for a, b in self.header) + "\n")
        out.append("| " + " | ".join(cols) + " |")
        out.append("|" + "|".join([":---"] + ["---:"] * (len(cols) - 1)) + "|")
        for lab, r in zip(self.frame.index, body):
            if lab in self.sections:
                out.append("| *" + self.sections[lab].strip() + "* |" + " |" * (len(cols) - 1))
            out.append("| " + " | ".join(c.replace("*", "\\*") for c in r) + " |")
        if self.notes:
            out.append("")
            out.extend(f"*{n}*  " for n in self.notes)
        return "\n".join(out)

    def to_html(self) -> str:
        cols, body = self._cells()
        h = ['<table class="journal-table">']
        if self.title:
            h.append(f"<caption>{self.title}</caption>")
        h.append("<thead><tr>" + "".join(f"<th>{c}</th>" for c in cols) + "</tr></thead><tbody>")
        for lab, r in zip(self.frame.index, body):
            if lab in self.sections:
                h.append(f'<tr class="section"><td colspan="{len(cols)}">{self.sections[lab].strip()}</td></tr>')
            h.append("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>")
        h.append("</tbody>")
        if self.notes:
            h.append(f'<tfoot><tr><td colspan="{len(cols)}">' + "<br>".join(self.notes) + "</td></tr></tfoot>")
        h.append("</table>")
        return "\n".join(h)

    def to_frame(self) -> pd.DataFrame:
        return self.frame.copy()

    def save(self, path: str) -> None:
        """Save by extension: ``.tex``, ``.md``, ``.html``, ``.csv``, ``.xlsx`` or ``.txt``."""
        low = path.lower()
        if low.endswith(".tex"):
            txt = self.to_latex()
        elif low.endswith(".md"):
            txt = self.to_markdown()
        elif low.endswith(".html"):
            txt = self.to_html()
        elif low.endswith(".csv"):
            self.frame.to_csv(path)
            return
        elif low.endswith(".xlsx"):
            self.frame.to_excel(path)
            return
        else:
            txt = self.as_text()
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(txt)
