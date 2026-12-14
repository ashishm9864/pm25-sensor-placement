"""
Assemble the paper's Doc body (everything below the title, subtitle and byline) as one markdown text,
from doc_sections.json written by to_doc_markdown.main() + polish(). Figures are numbered as in the PDF
and inserted as ![Figure n: ...](blob/<id>) once blob ids are known (blobs.json: {png name: blob id});
without blob ids they stay as FIGPLACEHOLDER<k> lines. Output: doc_v1.md
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import to_doc_markdown as T  # noqa: E402

ALT = {
    "fig1_setup.png": "ERA5 wind roses and example sites",
    "fig2_benchmark.png": "placements under real winds and realistic sensor errors",
    "fig5_reconstructors.png": "reconstructors and tail recovery",
    "fig7_wind_physics.png": "network ablation, relocated city and kriging kernels",
    "fig8_robustness.png": "robustness to transport parameters, siting and wind history",
    "fig3_stress_test.png": "pre-deployment risk under model error",
    "fig4_pareto.png": "training-season error against worst-case error",
    "fig6_cams.png": "real-data test on CAMS PM2.5",
    "fig9_stations.png": "real Delhi NCR monitors",
}


def build(blobs: dict | None = None) -> str:
    parts = T.polish(T.main())
    labels, _ = T.aux()
    fignum = {}
    for k, v in labels.items():
        if k.startswith("fig:"):
            fignum[k] = v
    out, nfig = [], 0
    for p in parts:
        md = p["markdown"]
        for k, f in enumerate(p["figures"]):
            nfig += 1
            alt = f"Figure {nfig}: {ALT.get(f, f)}"
            img = f"![{alt}](blob/{blobs[f]})" if blobs and f in blobs else f"FIGPLACEHOLDER {f}"
            md = md.replace(f"FIGPLACEHOLDER{k}\n", img + "\n", 1)
        # figure captions come out as *...*; prefix the figure number to match the PDF
        out.append(md)
    text = "\n\n".join(out)
    # pandoc escapes parentheses as \( \), which markdown readers take for inline maths: unescape outside code
    pieces = re.split(r"(```.*?```)", text, flags=re.S)
    text = "".join(p if p.startswith("```") else p.replace("\\(", "(").replace("\\)", ")") for p in pieces)
    n = iter(range(1, 100))
    text = re.sub(r"(\n!\[Figure \d+:[^\n]*\n\n|\nFIGPLACEHOLDER [^\n]*\n\n)\*", lambda m: m.group(1) + f"*Figure {next(n)}. ", text)
    return text


if __name__ == "__main__":
    bl = json.loads((HERE / "blobs.json").read_text()) if (HERE / "blobs.json").exists() else None
    t = build(bl)
    (HERE / "doc_v1.md").write_text(t)
    print(len(t), "characters;", t.count("FIGPLACEHOLDER"), "figure placeholders;", t.count("??"), "??")
