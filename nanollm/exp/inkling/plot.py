"""Generate a standalone SVG and a ranked CSV from completed runs."""

import csv
import json
import sys
from pathlib import Path

from . import ALL_METHODS, METHODS, ROUNDS


def report(directory):
    settings = json.loads((directory / "settings.json").read_text())
    budget = settings["steps"] * settings["tokens_per_update"]
    quick = settings.get("quick", False)
    curves = {}
    table = []
    methods = ROUNDS[settings.get("round", 1)]
    base = None
    if (directory / "Base.done").exists():
        with (directory / "Base.csv").open() as stream:
            baseline = next(csv.DictReader(stream))
        base = float(baseline["bits_per_token"])
    elif methods is not METHODS:
        raise ValueError("This round requires a completed Base evaluation")
    for method in methods:
        if not (directory / f"{method}.done").exists():
            continue
        with (directory / f"{method}.csv").open() as stream:
            records = list(csv.DictReader(stream))
        points = [(int(row["tokens"]), float(row["bits_per_token"])) for row in records]
        if points[0][0] != 0 or points[-1][0] != budget:
            raise ValueError(f"Incomplete validation curve for {method}")
        curves[method] = points
        if base is not None and any(r["eval_tokens"] != baseline["eval_tokens"] for r in records):
            raise ValueError("Base and student validation budgets differ")
        table.append((method, ALL_METHODS[method], points[0][1], points[-1][1], 2 ** points[-1][1],
                      records[-1]["tokens_per_second_after_warmup"], records[-1]["peak_gib"], 2 ** points[0][1]))
    if not table:
        raise ValueError("No completed experiments")
    table.sort(key=lambda row: row[3])
    with (directory / "ranking.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        header = ("method", "initialization", "initial_bpt", "final_bpt", "final_perplexity",
                  "tokens_per_second_after_warmup", "peak_gib", "initial_perplexity")
        if base is not None:
            header += ("base_perplexity", "initial_gap_bpt", "final_gap_bpt", "final_ppl_ratio_to_base")
        if methods is not METHODS:
            header += ("hidden_size", "kv_groups", "experts", "top_k", "expert_width")
        writer.writerow(header)
        for row in table:
            if base is not None:
                row += (2 ** base, row[2] - base, row[3] - base, 2 ** (row[3] - base))
            if methods is not METHODS:
                row += methods[row[0]]
            writer.writerow(row)
    colors = dict(zip(methods, ("#2563eb", "#b45309", "#00836e", "#9333ea", "#ba2254", "#475569", "#0891b2")))
    metric = 'validation perplexity (log scale)' if quick else 'held-out bits per token'
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="660" viewBox="0 0 1100 660">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="sans-serif" font-size="14" fill="#162337">',
           f'<text x="60" y="35" font-size="22">Inkling · {metric} ↓</text>']
    for top, start, title in ((85, 0, "All updates"), (370, budget // 2, "Second half")):
        svg.append(f'<text x="75" y="{top-15}" font-weight="bold">{title}</text>')
        values = [y for curve in curves.values() for x, y in curve if x >= start]
        if base is not None:
            values.append(base)
        bottom = min(values)
        span = max(max(values) - bottom, 0.001)
        for i in range(5):
            y = top + i * 50
            x = 75 + i * 165
            tick = (start + (budget - start) * i / 4) / 1e6
            bpt = bottom + span * (1 - i / 4)
            label = f"{2 ** bpt:.4g}" if quick else f"{bpt:.3f}"
            svg.extend([f'<path d="M75 {y}h660" stroke="#dee5ed"/>',
                        f'<text x="67" y="{y+5}" text-anchor="end">{label}</text>',
                        f'<text x="{x}" y="{top+223}" text-anchor="middle">{tick:.1f}M</text>'])
        if base is not None:
            y = top + 200 * (1 - (base - bottom) / span)
            svg.append(f'<path d="M75 {y}h660" stroke="#111827" stroke-width="2" stroke-dasharray="7 5"/>')
        for method, curve in curves.items():
            points = [(75+660*(x-start)/(budget-start), top+200*(1-(y-bottom)/span))
                      for x, y in curve if x >= start]
            coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
            svg.append(f'<polyline points="{coords}" stroke="{colors[method]}" stroke-width="2.5" fill="none"/>')
            for x, y in points:
                svg.append(f'<circle cx="{x}" cy="{y}" r="3" fill="{colors[method]}"/>')
    unit = "PPL" if quick else "BPT"
    svg.append(f'<text x="790" y="85" font-weight="bold">Final validation · {unit}</text>')
    for i, row in enumerate(table):
        method, name = row[:2]
        if settings.get("round") in (2, 3, 6):
            width, groups, experts, k, intermediate = methods[method]
            name = f"{width} · {groups * 3}Q · {experts}/{k} · {intermediate}"
        final = row[4] if quick else row[3]
        svg.append(f'<text x="790" y="{118+i*32}" fill="{colors[method]}">{method}  {name}</text>')
        svg.append(f'<text x="1065" y="{118+i*32}" text-anchor="end">{final:.5g}</text>')
    if base is not None:
        value = 2 ** base if quick else base
        y = 118 + len(table) * 32
        svg.append(f'<text x="790" y="{y}" font-weight="bold">– – Base (unpruned)</text>')
        svg.append(f'<text x="1065" y="{y}" text-anchor="end">{value:.5g}</text>')
        print(f"Unpruned Base validation perplexity {2 ** base:.5g}")
    svg.extend(['<text x="405" y="635" text-anchor="middle">Training tokens</text>', '</g></svg>'])
    (directory / "validation.svg").write_text("\n".join(svg))
    print(f"{len(table)}/{len(methods)} completed, ordered by final validation perplexity")
    for row in table:
        print(f"{row[0]} {row[1]:20s}  initial {row[7]:12.5g}  final {row[4]:12.5g}", flush=True)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
