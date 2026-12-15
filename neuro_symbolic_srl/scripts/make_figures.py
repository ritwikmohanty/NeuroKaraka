"""Renders the README's charts as standalone SVG from measured JSON data.

Every chart is drawn from a JSON file that one of the measurement scripts
wrote, so each figure can be regenerated (and audited) from its numbers:

    docs/figures/data/hypernym_coverage.json  <- scripts/ontology_coverage.py
    docs/figures/data/mask_effect.json        <- scripts/mask_effect.py
    docs/figures/data/latency_sweep.json      <- scripts/benchmark_latency.py

No plotting library is needed: the SVG is written directly. Each chart sits
on its own white card so it reads the same in GitHub's light and dark themes.

Usage:
    python scripts/make_figures.py            # writes docs/figures/*.svg
"""
from __future__ import annotations

import json
import math

import yaml
from html import escape
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
_FIGURES = _REPO_ROOT.parent / "docs" / "figures"
_DATA = _FIGURES / "data"

# Reference palette (validated: categorical slots 1-2; ordinal blue ramp 250/500/700).
SURFACE = "#ffffff"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
BORDER = "rgba(11,11,11,0.10)"
SERIES_1 = "#257de0"
SERIES_2 = "#f47230"
ORDINAL = ["#84b9f3", "#2370cd", "#0e3d7e"]
FONT = "system-ui, -apple-system, 'Segoe UI', 'Noto Sans Devanagari', 'Nirmala UI', sans-serif"


# --------------------------------------------------------------------------- svg helpers


class Svg:
    def __init__(self, width: int, height: int, title: str, desc: str) -> None:
        self.width, self.height = width, height
        self.parts: List[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" font-family="{FONT}">',
            f"<title>{escape(title)}</title><desc>{escape(desc)}</desc>",
            f'<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="12" '
            f'fill="{SURFACE}" stroke="{BORDER}"/>',
        ]

    def add(self, fragment: str) -> None:
        self.parts.append(fragment)

    def text(self, x: float, y: float, content: str, size: int = 12, fill: str = INK,
             anchor: str = "start", weight: int = 400) -> None:
        self.add(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{escape(content)}</text>'
        )

    def line(self, x1: float, y1: float, x2: float, y2: float, stroke: str = GRID,
             width: float = 1, dash: str = "") -> None:
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{width}"{dash_attr}/>'
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.parts + ["</svg>"]) + "\n", encoding="utf-8")
        print(f"wrote {path.relative_to(_REPO_ROOT.parent)}")


def hbar(x: float, y: float, length: float, thickness: float, fill: str, tip: str) -> str:
    """Horizontal bar anchored at x, with a 4px rounded data end on the right."""
    if length <= 0:
        return ""
    r = min(4.0, thickness / 2, length)
    return (
        f'<path d="M{x:.1f},{y:.1f} h{length - r:.1f} a{r},{r} 0 0 1 {r},{r} '
        f'v{thickness - 2 * r:.1f} a{r},{r} 0 0 1 {-r},{r} h{-(length - r):.1f} z" '
        f'fill="{fill}"><title>{escape(tip)}</title></path>'
    )


def vbar(x: float, baseline: float, height: float, thickness: float, fill: str, tip: str) -> str:
    """Vertical bar anchored at the baseline, with a 4px rounded data end on top."""
    if height <= 0:
        return ""
    r = min(4.0, thickness / 2, height)
    top = baseline - height
    return (
        f'<path d="M{x:.1f},{baseline:.1f} v{-(height - r):.1f} a{r},{r} 0 0 1 {r},{-r} '
        f'h{thickness - 2 * r:.1f} a{r},{r} 0 0 1 {r},{r} v{height - r:.1f} z" '
        f'fill="{fill}"><title>{escape(tip)}</title></path>'
        if top < baseline
        else ""
    )


def legend(svg: Svg, x: float, y: float, entries: Sequence[Tuple[str, str]]) -> None:
    for label, color in entries:
        svg.add(f'<rect x="{x:.1f}" y="{y - 9:.1f}" width="10" height="10" rx="2" fill="{color}"/>')
        svg.text(x + 15, y, label, size=12, fill=INK_2)
        x += 15 + 7.2 * len(label) + 18


def header(svg: Svg, title: str, subtitle: str) -> None:
    svg.text(24, 34, title, size=16, weight=600)
    svg.text(24, 54, subtitle, size=12, fill=INK_2)


# --------------------------------------------------------------------------- figure 1


def hypernym_coverage() -> None:
    data = json.loads((_DATA / "hypernym_coverage.json").read_text(encoding="utf-8"))
    rows = sorted(data["by_pos"].items(), key=lambda kv: -kv[1]["fraction"])

    width, left, plot_w, row_h = 660, 100, 370, 40
    top = 92
    height = top + row_h * len(rows) + 86
    svg = Svg(width, height, "IndoWordNet hypernym coverage by part of speech",
              "Share of Hindi synsets with a recorded HYPERNYMY relation, per part of speech.")
    header(
        svg,
        "Hypernym links exist almost only for verbs",
        f"Share of Hindi IndoWordNet synsets with a HYPERNYMY relation — "
        f"{data['synsets_with_hypernym']:,} of {data['total_synsets']:,} overall "
        f"({data['fraction']:.1%})",
    )

    bottom = top + row_h * len(rows)
    for tick in (0, 25, 50, 75, 100):
        x = left + plot_w * tick / 100
        svg.line(x, top - 6, x, bottom, GRID)
        svg.text(x, bottom + 18, f"{tick}%", size=11, fill=INK_2, anchor="middle")
    svg.line(left, top - 6, left, bottom, AXIS)

    for i, (pos, stats) in enumerate(rows):
        y = top + i * row_h + 10
        length = plot_w * stats["fraction"]
        label = f"{stats['with_hypernym']:,} of {stats['total']:,}  ({_pct(stats['fraction'])})"
        svg.text(left - 12, y + 14, pos, size=13, anchor="end")
        svg.add(hbar(left, y, length, 20, SERIES_1, f"{pos}: {label}"))
        svg.text(left + max(length, 0) + 8, y + 14, label, size=12, fill=INK)

    svg.text(24, height - 38,
             "Nouns are what the animacy / location / time gates classify, so the mask",
             size=11, fill=INK_2)
    svg.text(24, height - 22, "relies on gloss and lemma keywords, not hypernym chains.",
             size=11, fill=INK_2)
    svg.save(_FIGURES / "hypernym_coverage.svg")


def _pct(fraction: float) -> str:
    if fraction == 0:
        return "0%"
    if fraction < 0.001:
        return f"{fraction:.2%}"
    return f"{fraction:.1%}"


# --------------------------------------------------------------------------- figure 2


def mask_effect() -> None:
    data = json.loads((_DATA / "mask_effect.json").read_text(encoding="utf-8"))
    words = data["words"]
    rules = yaml.safe_load(
        (_REPO_ROOT / "config" / "ontology_rules.yaml").read_text(encoding="utf-8")
    )
    postpositions = {p for p in rules["case_markers"] if p != "null_case"}

    shown = ["ARG0", "ARG1", "ARGM-INS", "O"]
    gloss = {"चाबी": "key", "ने": "ergative marker", "ताला": "lock", "खोला": "opened"}

    def bucket(dist: Dict[str, float]) -> List[float]:
        values = [dist.get(role, 0.0) for role in shown]
        return values + [max(0.0, 1.0 - sum(values))]

    roles = shown + ["other"]
    cols, panel_w, panel_gap = 2, 340, 32
    row_h, bar_t = 30, 10
    panel_h = 46 + row_h * len(roles) + 24
    top = 96
    width = 24 * 2 + cols * panel_w + panel_gap
    height = top + 2 * panel_h + 70
    svg = Svg(width, height, "Effect of the ontology mask on role probabilities",
              "Posterior probability of each role per word of 'चाबी ने ताला खोला', "
              "from the trained CRF with and without the IndoWordNet mask.")
    header(svg, "The mask moves चाबी (key) out of ARG0 and into ARGM-INS",
           f"P(role | sentence) at each word of “{data['sentence']}”, "
           "trained CRF, with vs. without the IndoWordNet mask")
    legend(svg, 24, 80, [("Neural only", SERIES_1), ("Neural + ontology mask", SERIES_2)])

    label_w, plot_w = 74, panel_w - 74 - 46
    for index, word in enumerate(words):
        px = 24 + (index % cols) * (panel_w + panel_gap)
        py = top + (index // cols) * panel_h + 8
        svg.text(px, py + 14, f"{word['token']}  ({gloss.get(word['token'], word['lemma'])})",
                 size=14, weight=600)
        if word["lemma"] in postpositions:
            note = "postposition: exempt from the gates"
        elif word["masked_roles"]:
            note = "mask forbids: " + ", ".join(word["masked_roles"])
        else:
            note = "mask forbids: nothing"
        svg.text(px, py + 31, note, size=11, fill=INK_2)

        plot_x, plot_top = px + label_w, py + 44
        plot_bottom = plot_top + row_h * len(roles)
        for tick in (0, 0.5, 1.0):
            x = plot_x + plot_w * tick
            svg.line(x, plot_top - 4, x, plot_bottom, GRID)
            svg.text(x, plot_bottom + 14, f"{tick:.0%}", size=10, fill=INK_2, anchor="middle")
        svg.line(plot_x, plot_top - 4, plot_x, plot_bottom, AXIS)

        before, after = bucket(word["without_mask"]), bucket(word["with_mask"])
        for r, role in enumerate(roles):
            y = plot_top + r * row_h + 4
            svg.text(plot_x - 8, y + 15, role, size=11, fill=INK, anchor="end")
            for series, (values, color, name) in enumerate(
                ((before, SERIES_1, "neural only"), (after, SERIES_2, "with mask"))
            ):
                value = values[r]
                by = y + series * (bar_t + 2)
                svg.add(hbar(plot_x, by, plot_w * value, bar_t, color,
                             f"{word['token']} · {role} · {name}: {value:.1%}"))
                if value >= 0.05:
                    svg.text(plot_x + plot_w * value + 4, by + 9, f"{value:.0%}",
                             size=10, fill=INK)

    svg.text(24, height - 38,
             "ने has no mask of its own: it moves because the CRF's transitions carry the "
             "ARGM-INS span from चाबी across its postposition.", size=11, fill=INK_2)
    svg.text(24, height - 20,
             "Checkpoint: the toy-corpus model (5 training sentences). Shows the mechanism, "
             "not accuracy on unseen Hindi.", size=11, fill=INK_2)
    svg.save(_FIGURES / "mask_effect.svg")


# --------------------------------------------------------------------------- figure 3


def latency_sweep() -> None:
    data = json.loads((_DATA / "latency_sweep.json").read_text(encoding="utf-8"))
    rows = data["results"]
    lengths = [l for l in ("short", "medium", "long") if any(r["length"] == l for r in rows)]
    threads = sorted({r["intra_op_threads"] for r in rows})
    metrics = [("p50_ms", "p50"), ("p95_ms", "p95"), ("p99_ms", "p99")]
    target = 20.0

    y_max = max(r["p99_ms"] for r in rows)
    y_top = max(10, math.ceil(max(y_max, target) / 10) * 10)

    panel_w, panel_gap, left, right = 216, 24, 64, 96
    plot_top, plot_h = 134, 220
    width = left + len(lengths) * panel_w + (len(lengths) - 1) * panel_gap + right
    height = plot_top + plot_h + 118
    svg = Svg(width, height, "ONNX INT8 latency by thread count and sentence length",
              "p50, p95 and p99 latency in milliseconds of the quantized encoder graph on CPU.")
    conditions = data.get("conditions", {})
    condition_text = ""
    if conditions:
        condition_text = (
            f" · {conditions.get('power_source', 'power unknown')}, "
            f"load avg {conditions.get('load_avg_1m_start', float('nan')):.1f}"
            f"→{conditions.get('load_avg_1m_end', float('nan')):.1f}"
        )
    header(svg, "Latency of the INT8 ONNX graph by intra-op thread count",
           f"{data['num_requests_per_config']:,} requests per bar group, interleaved over "
           f"{data['rounds']} rounds · {data.get('cpu') or _machine(data['machine'])} · "
           f"onnxruntime {data['onnxruntime']}{condition_text}")
    legend(svg, 24, 84, [(label, color) for (_, label), color in zip(metrics, ORDINAL)])

    baseline = plot_top + plot_h
    scale = plot_h / y_top
    step = 10 if y_top <= 60 else 20
    for tick in range(0, y_top + 1, step):
        y = baseline - tick * scale
        svg.line(left, y, width - right, y, GRID)
        svg.text(left - 8, y + 4, f"{tick}", size=11, fill=INK_2, anchor="end")
    svg.add(
        f'<text x="18" y="{plot_top + plot_h / 2:.1f}" font-size="11" fill="{INK_2}" '
        f'text-anchor="middle" transform="rotate(-90 18 {plot_top + plot_h / 2:.1f})">ms</text>'
    )

    bar_t, gap = 14, 2
    group_w = len(metrics) * bar_t + (len(metrics) - 1) * gap
    for p, length in enumerate(lengths):
        px = left + p * (panel_w + panel_gap)
        sample = next(r for r in rows if r["length"] == length)
        svg.text(px + panel_w / 2, plot_top - 14,
                 f"{length}: {sample['num_words']} words / {sample['num_subwords']} subwords",
                 size=12, anchor="middle", weight=600)
        slot = panel_w / len(threads)
        for t, thread_count in enumerate(threads):
            row = next(r for r in rows if r["length"] == length and r["intra_op_threads"] == thread_count)
            gx = px + slot * t + (slot - group_w) / 2
            for m, ((key, label), color) in enumerate(zip(metrics, ORDINAL)):
                value = row[key]
                svg.add(vbar(gx + m * (bar_t + gap), baseline, value * scale, bar_t, color,
                             f"{length}, {thread_count} thread(s), {label}: {value:.1f} ms"))
            centre = px + slot * t + slot / 2
            svg.text(centre, baseline + 18,
                     f"{thread_count} thread{'s' if thread_count > 1 else ''}",
                     size=11, fill=INK_2, anchor="middle")
            svg.text(centre, baseline + 34, f"p95 {row['p95_ms']:.1f}",
                     size=11, fill=INK, anchor="middle", weight=600)
    svg.line(left, baseline, width - right, baseline, AXIS)

    ty = baseline - target * scale
    svg.line(left, ty, width - right, ty, INK_2, width=1.5, dash="6 4")
    svg.text(width - right + 6, ty + 4, f"target {target:.0f} ms", size=11, fill=INK_2)

    svg.text(24, height - 40, "Measures the exported encoder + role-scorer graph only "
             "(no ontology mask, Viterbi or WSD).",
             size=11, fill=INK_2)
    svg.text(24, height - 22, "Thread effects are hardware-dependent: re-run "
             "scripts/benchmark_latency.py on the deployment machine.", size=11, fill=INK_2)
    svg.save(_FIGURES / "latency_sweep.svg")


def _machine(platform_string: str) -> str:
    return "macOS arm64" if "macOS" in platform_string and "arm64" in platform_string else platform_string


def main() -> None:
    hypernym_coverage()
    mask_effect()
    if (_DATA / "latency_sweep.json").exists():
        latency_sweep()
    else:
        print(
            "skipped latency_sweep.svg: no docs/figures/data/latency_sweep.json. Produce it on a "
            "quiet, plugged-in machine with\n  python scripts/benchmark_latency.py "
            "--intra-op-threads 1 2 4 --lengths short medium long --num-requests 2000 "
            "--rounds 10 --json-out ../docs/figures/data/latency_sweep.json"
        )


if __name__ == "__main__":
    main()
