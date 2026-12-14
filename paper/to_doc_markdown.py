"""
Convert the LaTeX paper to markdown for a Claude Doc: number macros expanded, figure / table /
equation / section / citation numbers taken from LaTeX's own main.aux, display equations as
```latex blocks, inline maths as plain Unicode text, figures as placeholders [[FIG:<file>|caption]].
Run after pdflatex. Output: doc_sections.json (list of {heading, markdown, figures}).
"""
from __future__ import annotations

import json
import re
import subprocess
import unicodedata
from pathlib import Path

from pylatexenc.latex2text import LatexNodes2Text

HERE = Path(__file__).parent
L2T = LatexNodes2Text(math_mode="text")


def numbers():
    vals = {}
    lines = (HERE / "numbers.tex").read_text().splitlines()
    if (HERE / "numbers_v1.tex").exists():
        lines += (HERE / "numbers_v1.tex").read_text().splitlines()
    if (HERE / "numbers_rev.tex").exists():
        lines += (HERE / "numbers_rev.tex").read_text().splitlines()
    for line in lines:
        m = re.match(r"\\expandafter\\def\\csname (vc?)@(.+?)\\endcsname\{(.*)\}$", line)
        if m:
            vals[(m.group(1), m.group(2))] = m.group(3).replace("\\,$\\pm$\\,", " ± ").replace("\\ensuremath{-}", "−").replace("\\checkmark", "✓")
    return vals


def aux():
    labels, cites = {}, {}
    for line in (HERE / "main.aux").read_text().splitlines():
        m = re.match(r"\\newlabel\{(.+?)\}\{\{(.*?)\}", line)
        if m:
            labels[m.group(1)] = m.group(2)
        m = re.match(r"\\bibcite\{(.+?)\}\{\{?(\d+)", line)
        if m:
            cites[m.group(1)] = m.group(2)
    return labels, cites


SUP = str.maketrans("0123456789+-n", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿ")
SUB = str.maketrans("0123456789+-aeijkmnoprstx", "₀₁₂₃₄₅₆₇₈₉₊₋ₐₑᵢⱼₖₘₙₒₚᵣₛₜₓ")


def plain_math(tex: str) -> str:
    tex = tex.replace("^\\dagger", "†").replace("^{\\dagger}", "†")
    tex = tex.replace("\\E", "𝔼").replace("\\R", "ℝ").replace("\\tr", "tr ").replace("\\top", "T")
    tex = tex.replace("\\mathcal C", "𝒞").replace("\\mathcal{C}", "𝒞").replace("\\|", "‖")

    def sub(m):
        g = m.group(1) or m.group(2)
        return "{}" + g.translate(SUB) if all(c in "0123456789+-aeijkmnoprstx" for c in g) else "_" + g

    def sup(m):
        g = m.group(1) or m.group(2)
        if g == "\\circ":
            return "{}°"
        if g == "T":
            return "{}ᵀ"
        return "{}" + g.translate(SUP) if all(c in "0123456789+-n" for c in g) else "^" + g

    tex = re.sub(r"_\{([0-9a-z+\-]+)\}|_([0-9a-z])", sub, tex)
    tex = re.sub(r"\^\{(\\circ|T|[0-9+\-n]+)\}|\^(\\circ|T|[0-9n+])", sup, tex)
    t = L2T.latex_to_text(tex)
    t = "".join(unicodedata.normalize("NFKC", ch) if "MATHEMATICAL" in unicodedata.name(ch, "") and ch not in "𝒞𝔼" else ch for ch in t)
    t = t.replace("^∘", "°").replace("^⊤", "ᵀ")
    return re.sub(r"\s+", " ", t).strip()


ALGORITHM = """```text
Input: patterns Ψ, variances Λ, design noise σ_d², run matrices U₁…U_K with regime
       variances v₁…v_K, candidate cells 𝒞, budget p
S ← ∅
for t = 1, …, p:
    for each i in 𝒞 \\ S:
        ρ_i ← max_k R_k(S ∪ {i}) / v_k        // rank-one update of (6)
    S ← S ∪ {argmin_i ρ_i}
return S
```"""


def expand(src: str, vals, labels, cites) -> str:
    src = re.sub(r"\\VC\{(.+?)\}", lambda m: vals.get(("vc", m.group(1)), "??"), src)
    src = re.sub(r"\\V\{(.+?)\}", lambda m: vals.get(("v", m.group(1)), "??"), src)
    src = re.sub(r"\\eqref\{(.+?)\}", lambda m: f"({labels.get(m.group(1), '?')})", src)
    src = re.sub(r"(Figure|Section|Algorithm|Proposition)~?\\ref\{(.+?)\}", lambda m: f"{m.group(1)} {labels.get(m.group(2), '?')}", src)
    src = re.sub(r"\\ref\{(.+?)\}", lambda m: labels.get(m.group(1), "?"), src)
    src = re.sub(r"~?\\citep?\{(.+?)\}", lambda m: " [" + ", ".join(cites.get(k.strip(), "?") for k in m.group(1).split(",")) + "]", src)
    return src


def table_md(m, labels):
    """A booktabs table environment -> bold caption line + GFM table."""
    body = m.group(1)
    cap = re.search(r"\\caption\{(.*?)\}\s*\\label\{(.+?)\}", body, re.S)
    num = labels.get(cap.group(2), "?")
    tab = re.search(r"\\begin\{tabular\}\{.*?\}\n(.*?)\\end\{tabular\}", body, re.S).group(1)
    rows = []
    for ln in tab.split("\\\\"):
        ln = re.sub(r"\\(toprule|midrule|bottomrule)", "", ln).strip()
        if not ln:
            continue
        mc = re.match(r"\\multicolumn\{\d+\}\{.*?\}\{(.*)\}$", ln, re.S)
        cells = [mc.group(1)] if mc else [c.strip() for c in ln.split("&")]
        rows.append(cells)
    ncol = max(len(r) for r in rows)
    def cell(t):
        t = t.replace("\\quad", "\u2003").replace("\\,", " ")
        md = subprocess.run(["pandoc", "-f", "latex", "-t", "gfm", "--wrap=none"], input=t, capture_output=True,
                            text=True, check=True).stdout.strip()
        md = re.sub(r"(?<![\\$])\$([^$\n]+?)\$", lambda q: plain_math(q.group(1)), md)
        return md.replace("|", "\\|").replace("\n", " ")
    out = ["| " + " | ".join(cell(c) for c in rows[0]) + " |", "|" + "---|" * ncol]
    for r in rows[1:]:
        r = [cell(c) for c in r] + [""] * (ncol - len(r))
        out.append("| " + " | ".join(r) + " |")
    capmd = subprocess.run(["pandoc", "-f", "latex", "-t", "gfm", "--wrap=none"], input=cap.group(1),
                           capture_output=True, text=True, check=True).stdout.strip()
    capmd = re.sub(r"(?<![\\$])\$([^$\n]+?)\$", lambda q: plain_math(q.group(1)), capmd)
    return f"\n\nTABLEPLACEHOLDER**Table {num}.** {capmd}\n\n" + "\n".join(out) + "\nTABLEEND\n\n"


def convert_block(tex: str, labels=None) -> tuple[str, list]:
    figs = []
    algs = []
    tables = []

    def tab(m):
        tables.append(table_md(m, labels or {}))
        return f"\n\nTABPLACEHOLDER{len(tables) - 1}\n\n"

    tex = re.sub(r"\\begin\{table\}\[.*?\](.*?)\\end\{table\}", tab, tex, flags=re.S)

    def fig(m):
        body = m.group(1)
        f = re.search(r"\\includegraphics\[.*?\]\{(.+?)\}", body).group(1)
        cap = re.search(r"\\caption\{(.*)\}\s*\\label", body, re.S).group(1)
        figs.append(f)
        return f"\n\nFIGPLACEHOLDER{len(figs) - 1}\n\nCAPSTART {cap} CAPEND\n\n"

    tex = re.sub(r"\\begin\{figure\}\[.*?\](.*?)\\end\{figure\}", fig, tex, flags=re.S)

    def alg(m):
        lines = []
        for ln in m.group(1).splitlines():
            ln = ln.strip()
            if not ln or ln.startswith("\\caption") or ln.startswith("\\begin{algorithmic}") or ln.startswith("\\end{algorithmic}"):
                continue
            ln = re.sub(r"\\Comment\{(.*?)\}", r"   // \1", ln)
            for a, b in (("\\Require", "Input:"), ("\\State", ""), ("\\For", "for"), ("\\EndFor", "end for"),
                         ("\\Return", "return")):
                ln = ln.replace(a, b)
            ln = re.sub(r"\\label\{.*?\}", "", ln)
            ln = re.sub(r"\$(.+?)\$", lambda q: plain_math(q.group(1)), ln)
            ln = ln.replace("\\do", "do").strip()
            lines.append(ln)
        algs.append("**Algorithm 1. Greedy minimax robust placement.**\n\n" + ALGORITHM)
        return f"\n\nALGPLACEHOLDER{len(algs) - 1}\n\n"

    tex = re.sub(r"\\begin\{algorithm\}\[.*?\](.*?)\\end\{algorithm\}", alg, tex, flags=re.S)
    tex = re.sub(r"\\begin\{proposition\}\[(.+?)\]\\label\{(.+?)\}", r"\\textbf{Proposition (\1).} ", tex)
    tex = tex.replace("\\end{proposition}", "")
    md = subprocess.run(["pandoc", "-f", "latex", "-t", "gfm", "--wrap=none"], input=tex, capture_output=True,
                        text=True, check=True).stdout
    md = re.sub(r"\$\$(.+?)\$\$", lambda m: "\n```latex\n" + re.sub(r"\\label\{.*?\}", "", m.group(1)).strip() + "\n```\n", md, flags=re.S)
    md = re.sub(r"(?<![\\$])\$([^$\n]+?)\$", lambda m: plain_math(m.group(1)), md)
    for k, a in enumerate(algs):
        md = md.replace(f"ALGPLACEHOLDER{k}", a)
    for k, t in enumerate(tables):
        md = md.replace(f"TABPLACEHOLDER{k}", t.replace("TABLEPLACEHOLDER", "").replace("TABLEEND", "").strip())
    md = re.sub(r"CAPSTART (.*?) CAPEND", lambda m: "*" + m.group(1).strip() + "*", md, flags=re.S)
    return md.strip(), figs


def main():
    vals = numbers()
    labels, cites = aux()
    parts = []
    abstract = (HERE / "abstract.tex").read_text()
    abstract = abstract.replace("\\begin{abstract}", "").replace("\\end{abstract}", "").replace("\\noindent", "")
    md, _ = convert_block(expand(abstract, vals, labels, cites))
    parts.append({"heading": "Abstract", "markdown": md, "figures": []})
    for name in ("intro", "methods", "results", "discussion"):
        raw = (HERE / f"{name}.tex").read_text().replace("\\input{tables}", (HERE / "tables.tex").read_text())
        src = expand(raw, vals, labels, cites)
        chunks = re.split(r"(?=\\section\{)", src)
        for ch in chunks:
            if not ch.strip():
                continue
            h = re.match(r"\\section\{(.+?)\}", ch)
            md, figs = convert_block(ch, labels)
            parts.append({"heading": h.group(1) if h else name, "markdown": md, "figures": figs})
    main_tex = (HERE / "main.tex").read_text()
    tail = main_tex[main_tex.index("\\section*{Author contributions"):main_tex.index("\\input{references}")]
    md, _ = convert_block(expand(tail, vals, labels, cites))
    parts.append({"heading": "Author contributions, AI use, code and data", "markdown": md, "figures": []})
    if (HERE / "appendix.tex").exists():
        app = expand((HERE / "appendix.tex").read_text(), vals, labels, cites)
        app = re.sub(r"\\section\{(.+?)\}\\label\{.*?\}", r"\\section*{Appendix A. \1}", app)
        md, _ = convert_block(app, labels)
        parts.append({"heading": "Appendix", "markdown": md, "figures": []})
    if (HERE / "appendix_extra.tex").exists():
        app = expand((HERE / "appendix_extra.tex").read_text(), vals, labels, cites)
        for letter, ch in zip("BCDEFG", [c for c in re.split(r"(?=\\section\{)", app) if c.strip()]):
            ch = re.sub(r"\\section\{(.+?)\}\\label\{.*?\}", lambda m: "\\section*{Appendix " + letter + ". " + m.group(1) + "}", ch)
            md, figs = convert_block(ch, labels)
            parts.append({"heading": "Appendix " + letter, "markdown": md, "figures": figs})
    refs = (HERE / "references.tex").read_text()
    items = re.findall(r"\\bibitem\{(.+?)\}(.*?)(?=\\bibitem|\\end\{thebibliography\})", refs, re.S)
    lines = []
    for key, body in items:
        body = body.strip().replace("\n", " ")
        one, _ = convert_block(body)
        lines.append(f"{cites.get(key, '?')}. {one}")
    parts.append({"heading": "References", "markdown": "\n".join(lines), "figures": []})
    (HERE / "doc_sections.json").write_text(json.dumps(parts, indent=1, ensure_ascii=False))
    return parts


if __name__ == "__main__":
    ps = main()
    print(len(ps), "sections;", sum(len(p["markdown"]) for p in ps), "characters;", "?? left:",
          sum(p["markdown"].count("??") for p in ps))


def polish(parts):
    """Doc-ready sections: numbered headings matching the PDF, bold run-in paragraph heads,
    macros expanded inside equations, PM2.5 without HTML."""
    out, sec = [], 0
    for p in parts:
        md = p["markdown"]
        if not md.strip():
            continue
        md = md.replace("\\[", "[").replace("\\]", "]")
        md = md.replace("PM<sub>2.5</sub>", "PM2.5").replace("<sub>", "").replace("</sub>", "")
        md = re.sub(r"```latex\n(.*?)\n```", lambda m: "```latex\n" + m.group(1).replace("\\R^", "\\mathbb{R}^")
                    .replace("\\R,", "\\mathbb{R},").replace("\\R$", "\\mathbb{R}").replace("\\E_", "\\mathbb{E}_")
                    .replace("\\E[", "\\mathbb{E}[").replace("\\tr", "\\operatorname{tr}") + "\n```", md, flags=re.S)
        md = re.sub(r"\\R(?=[^a-zA-Z])", r"\\mathbb{R}", md)
        md = re.sub(r"^#### (.+?)\n\n", lambda m: "**" + m.group(1).strip() + "** ", md, flags=re.M)
        heading = p["heading"]
        sub = 0
        if heading not in ("Abstract", "References", "Author contributions, AI use, code and data", "Appendix") and not heading.startswith("Appendix "):
            sec += 1

            def h2(m):
                nonlocal sub
                if m.group(1).strip().lower().startswith("error decomposition"):
                    return "### " + m.group(1)
                sub += 1
                return f"### {sec}.{sub} {m.group(1)}"
            md = re.sub(r"^## (.+)$", h2, md, flags=re.M)
            md = re.sub(r"^# (.+)$", lambda m: f"## {sec} {m.group(1)}", md, flags=re.M)
            heading = f"{sec} {heading}"
        else:
            md = re.sub(r"^# (.+)$", r"## \1", md, flags=re.M)
            if not md.startswith("## "):
                md = f"## {heading}\n\n" + md
        out.append({"heading": heading, "markdown": md.strip(), "figures": p["figures"]})
    (HERE / "doc_sections.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out
