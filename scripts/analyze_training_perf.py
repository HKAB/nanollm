"""Turn a base-training telemetry directory into a local HTML report."""

import argparse
import json
from collections import defaultdict
from html import escape
from math import ceil
from pathlib import Path
from urllib.parse import quote


def read_run(directory):
    metadata = {}
    steps = defaultdict(dict)
    failures = []
    for path in sorted(directory.glob("rank-*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            run = json.loads(stream.readline())
            rank = run["rank"]
            if run["kind"] != "run" or rank in metadata:
                raise ValueError(f"Invalid or duplicate rank header in {path}")
            metadata[rank] = run
            for line in stream:
                # A process can be terminated during its final write.
                if not line.endswith("\n"):
                    break
                row = json.loads(line)
                step = row["step"]
                if row["kind"] == "oom":
                    failures.append((rank, row))
                    continue
                if row["kind"] != "step" or rank in steps[step]:
                    raise ValueError(f"Invalid or duplicate step {step} in {path}")
                steps[step][rank] = row

    if not metadata:
        raise ValueError(f"No rank telemetry found in {directory}")
    run = metadata[min(metadata)]
    shared_keys = ("world_size", "start_step", "end_step", "total_batch_size", "profile_stop_step")
    for rank, header in metadata.items():
        if not 0 <= rank < run["world_size"] or any(header[key] != run[key] for key in shared_keys):
            raise ValueError(f"Inconsistent telemetry header for rank {rank} in {directory}")
    return run, metadata, dict(sorted(steps.items())), failures


def complete_steps(run, steps):
    return {step: rows for step, rows in steps.items() if len(rows) == run["world_size"]}


def update_stats(steps, start, stop):
    latencies = []
    tokens = 0
    for step, ranks in steps.items():
        first = ranks[min(ranks)]
        if start <= step < stop and first["tokens"] and not any(row["captured"] for row in ranks.values()):
            latencies.append(max(row["update_ms"] for row in ranks.values()))
            tokens += first["tokens"]
    latencies.sort()
    if not latencies:
        return 0, None, None, None
    return (
        len(latencies),
        latencies[ceil(len(latencies) * 0.50) - 1],
        latencies[ceil(len(latencies) * 0.95) - 1],
        tokens / (sum(latencies) / 1000),
    )


def format_number(value, decimals=1):
    return "—" if value is None else f"{value:,.{decimals}f}"


def table(columns, rows):
    heading = "".join(f"<th scope='col'>{escape(str(cell))}</th>" for cell in columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return f"<div class='table'><table><thead><tr>{heading}</tr></thead><tbody>{body}</tbody></table></div>"


def format_gib(value):
    return format_number(value / 1024**3 if value is not None else None, 2)


def memory_table(rows):
    names = {"step_start": "Step start", "before_update": "Before update", "step_end": "Step end", "oom": "At OOM"}
    metrics = (
        ("free_bytes", "Device free"), ("total_bytes", "Device total"),
        ("allocated_bytes", "Allocated"), ("reserved_bytes", "Reserved"),
        ("peak_allocated_bytes", "Peak allocated"), ("peak_reserved_bytes", "Peak reserved"),
    )
    data = [
        (rank, names[point], *(format_gib(sample[key]) for key, _ in metrics))
        for rank, row in sorted(rows.items())
        for point, sample in row.get("memory", {}).items()
    ]
    return table(("Rank", "Sample", *(f"{label} GiB" for _, label in metrics)), data) if data else ""


def memory_summary(steps, failures):
    summary = defaultdict(dict)

    def update(rank, row):
        stats = summary[rank]
        samples = list(row.get("memory", {}).values())
        if not samples and row.get("peak_allocated_bytes"):
            # Older reports recorded only the allocator's lifetime allocated peak.
            samples = [{"peak_allocated_bytes": row["peak_allocated_bytes"]}]
        for sample in samples:
            for key in ("peak_allocated_bytes", "peak_reserved_bytes"):
                if key in sample and sample[key] > stats.get(key, -1):
                    stats[key] = sample[key]
            free = sample.get("free_bytes")
            if free is not None and free < stats.get("free_bytes", float("inf")):
                stats["free_bytes"] = free
                stats["low_step"] = row["step"]

    for ranks in steps.values():
        for rank, row in ranks.items():
            update(rank, row)
    for rank, row in failures:
        update(rank, row)
    data = [
        (rank, format_gib(stats.get("free_bytes")), stats.get("low_step", "—"),
         format_gib(stats.get("peak_allocated_bytes")), format_gib(stats.get("peak_reserved_bytes")))
        for rank, stats in sorted(summary.items()) if stats
    ]
    columns = ("Rank", "Lowest sampled device free GiB", "Step", "Peak allocated GiB", "Peak reserved GiB")
    return table(columns, data) if data else "<p>No GPU memory samples were recorded.</p>"


def failure_details(directory, failures):
    details = []
    for rank, row in sorted(failures, key=lambda failure: (failure[1]["step"], failure[0])):
        step = row["step"]
        phase = escape(row["phase"])
        microbatch = row.get("microbatch")
        where = f"Step {step} · rank {rank} · {phase}"
        if microbatch is not None:
            where += f" · microbatch {microbatch} (zero-based)"
        snapshot = row.get("snapshot")
        link = ""
        if snapshot and Path(snapshot).name == snapshot and (directory / snapshot).is_file():
            link = f"<p><a href='{quote(snapshot)}'>Allocator snapshot</a></p>"
        diagnostics = "".join(f"<p>{escape(row[key])}</p>" for key in ("memory_error", "snapshot_error") if key in row)
        trace = ""
        if row.get("captured"):
            trace = f"<p><a href='#traces'>Trace</a> · NVTX <code>train/step {step} rank {rank}</code></p>"
        details.append(
            f"<details open><summary>{where}</summary><pre>{escape(row['message'])}</pre>"
            f"{memory_table({rank: row})}{diagnostics}{link}{trace}</details>"
        )
    return "".join(details) or "<p>No out-of-memory failures were recorded.</p>"


def render_report(directory, baseline, warmup_steps):
    run, metadata, all_steps, failures = read_run(directory)
    steps = complete_steps(run, all_steps)
    baseline_run, baseline_steps = (None, {})
    if baseline:
        baseline_run, _, baseline_rows, _ = read_run(baseline)
        baseline_steps = complete_steps(baseline_run, baseline_rows)
    start, stop = run["start_step"] + warmup_steps, run["end_step"]
    if baseline_run:
        start = max(start, baseline_run["start_step"] + warmup_steps)
        stop = min(stop, baseline_run["end_step"])
        # Both sides use the same completed, untraced optimizer steps.
        matched = {
            step for step in steps.keys() & baseline_steps.keys()
            if not any(row["captured"] for row in (*steps[step].values(), *baseline_steps[step].values()))
        }
        current_comparison = {step: rows for step, rows in steps.items() if step in matched}
        baseline_comparison = {step: rows for step, rows in baseline_steps.items() if step in matched}
    else:
        current_comparison = steps
    count, p50, p95, rate = update_stats(current_comparison, start, stop)
    overview = [("Current", count, format_number(p50), format_number(p95), format_number(rate, 0))]
    if baseline_run:
        old_count, old_p50, old_p95, old_rate = update_stats(baseline_comparison, start, stop)
        overview.append(("Baseline", old_count, format_number(old_p50), format_number(old_p95), format_number(old_rate, 0)))
        if old_rate and rate is not None:
            overview.append((
                "Change", "—", f"{p50 - old_p50:+,.1f}", f"{p95 - old_p95:+,.1f}", f"{100 * (rate / old_rate - 1):+.1f}%",
            ))

    phase_totals = defaultdict(lambda: defaultdict(float))
    latencies = {}
    for step, ranks in steps.items():
        latencies[step] = max(row["loop_ms"] for row in ranks.values())
        for rank, row in ranks.items():
            for phase, duration in row["phase_wall_ms"].items():
                phase_totals[phase][rank] += duration
    phases = sorted(
        ((phase, max(totals, key=totals.get), max(totals.values())) for phase, totals in phase_totals.items()),
        key=lambda row: row[2],
        reverse=True,
    )
    captures = [step for step, rows in steps.items() if any(row["captured"] for row in rows.values())]
    slow_steps = sorted(latencies, key=latencies.get, reverse=True)[:12]
    # Draw one maximum per bucket so multi-hour runs still show spikes.
    ordered = list(latencies)
    bucket_size = max(1, ceil(len(ordered) / 100))
    buckets = [
        max(ordered[index:index + bucket_size], key=latencies.get)
        for index in range(0, len(ordered), bucket_size)
    ]
    scale = max(latencies.values(), default=1) or 1
    bars = "".join(
        f"<a href='#step-{step}' title='Step {step}: {latencies[step]:,.1f} ms' "
        f"aria-label='Step {step}, {latencies[step]:,.1f} milliseconds' "
        f"style='--height:{max(2, 100 * latencies[step] / scale):.3f}%'></a>"
        for step in buckets
    )
    details = []
    detail_steps = dict.fromkeys(slow_steps + captures + buckets)
    for step in detail_steps:
        ranks = steps[step]
        slowest = max(ranks, key=lambda rank: ranks[rank]["loop_ms"])
        phase_names = sorted({phase for row in ranks.values() for phase in row["phase_wall_ms"]})
        rank_rows = [
            (rank, format_number(row["loop_ms"]), format_number(row["update_ms"]),
             *(format_number(row["phase_wall_ms"].get(phase)) for phase in phase_names))
            for rank, row in sorted(ranks.items())
        ]
        trace = (
            f" <a href='#traces'>Trace</a> · NVTX <code>train/step {step} rank {slowest}</code>"
            if step in captures else ""
        )
        rank_table = table(
            ("Rank", "Loop ms", "Update ms", *(f"{phase} ms" for phase in phase_names)),
            rank_rows,
        )
        details.append(
            f"<details id='step-{step}'><summary>Step {step} · {latencies[step]:,.1f} ms · "
            f"slowest rank {slowest}</summary>{trace}{rank_table}{memory_table(ranks)}</details>"
        )

    expected = run["end_step"] - run["start_step"] + 1
    coverage = f"{len(steps):,} of {expected:,} loop steps have all {run['world_size']} ranks."
    if len(steps) != expected:
        coverage += " Run coverage is incomplete."
    loop_rate = None
    if len(steps) == expected:
        last = steps[run["end_step"]]
        elapsed = max(row["elapsed_ms"] for row in last.values())
        if elapsed:
            loop_rate = run["total_batch_size"] * (expected - 1) / (elapsed / 1000)
    traces = sorted(directory.glob("*.nsys-rep"))
    trace_links = "".join(f"<li><a href='{quote(path.name)}'>{escape(path.name)}</a></li>" for path in traces)
    if trace_links:
        trace_content = f"<p>Open the capture in Nsight Systems and search for the NVTX label shown on a captured step.</p><ul>{trace_links}</ul>"
    elif captures or any(row.get("captured") for _, row in failures):
        trace_content = "<p>Captured steps were marked. Place the .nsys-rep in this directory and regenerate the report.</p>"
    else:
        trace_content = "<p>No capture was recorded.</p>"
    if captures:
        trace_content += "<p>Captured steps: " + " · ".join(f"<a href='#step-{step}'>{step}</a>" for step in captures) + "</p>"
    rank_info = table(
        ("Rank", "Host", "Device", "Hardware"),
        [(rank, row.get("host", "—"), row["device"], row["device_name"]) for rank, row in sorted(metadata.items())],
    )
    config = {"current": run}
    if baseline_run:
        config["baseline"] = baseline_run
    config_text = escape(json.dumps(config, indent=2))
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Base training performance</title>
<style>
:root {{ color-scheme: light dark; }}
body {{ font: 1rem/1.5 system-ui, sans-serif; max-width: 70rem; margin: auto; padding: 2rem 1rem; }}
h1, h2 {{ line-height: 1.2; }}
section {{ margin-block: 2rem; }}
.table, pre {{ overflow: auto; }}
table {{ border-collapse: collapse; width: 100%; text-align: left; font-variant-numeric: tabular-nums; }}
th, td {{ padding: .45rem .65rem; border-bottom: 1px solid GrayText; white-space: nowrap; }}
.chart {{ height: 9rem; display: flex; gap: 2px; align-items: end; border-bottom: 1px solid GrayText; }}
.chart a {{ flex: 1; align-content: end; height: 100%; }}
.chart a::after {{ content: ""; background: LinkText; height: var(--height); display: block; }}
.chart a:hover::after, .chart a:focus::after {{ background: Highlight; }}
summary {{ cursor: pointer; padding-block: .35rem; }}
:target {{ outline: 2px solid Highlight; outline-offset: 2px; }}
</style>
<h1>Base training performance</h1>
<p>{escape(coverage)} Training loop throughput was <strong>{format_number(loop_rate, 0)} tokens/s</strong>,
including periodic work and any capture overhead.</p>
<section>
<h2>GPU memory by rank</h2>
<p>Device free memory is sampled at step start, before the training update, at step end, and on a recorded OOM.
Allocated and reserved memory are PyTorch allocator counters. New telemetry resets allocator peaks at step start.
The lowest sampled free value can miss a dip between samples.</p>
{memory_summary(all_steps, failures)}
</section>
<section><h2>CUDA out-of-memory failures</h2>{failure_details(directory, failures)}</section>
<section>
<h2>Steady-state optimizer updates</h2>
<p>Uses the longest update per step across ranks and excludes the first {warmup_steps} updates and any captured steps.
A baseline comparison uses the same completed step numbers on both runs.</p>
{table(("Run", "Updates", "p50 ms", "p95 ms", "Tokens/s"), overview)}
</section>
<section>
<h2>Loop latency by step</h2>
<p>Select a bar for rank details. Each bar shows the slowest step in its group of up to {bucket_size} loop steps.</p>
<div class="chart">{bars}</div>
<h3>Slowest, captured, and chart steps</h3>
<p>Loop time includes periodic work and logging. Update time covers the existing synchronized optimizer update interval.</p>
{"".join(details)}
</section>
<section>
<h2>Periodic work</h2>
<p>Wall time includes waits. Each row shows the rank with the most cumulative time in that phase.</p>
{table(("Phase", "Rank", "Wall seconds"), [(phase, rank, format_number(ms / 1000, 2)) for phase, rank, ms in phases])}
</section>
<section id="traces"><h2>Nsight Systems capture</h2>{trace_content}</section>
<section><h2>Run configuration</h2>{rank_info}<details><summary>Metadata</summary><pre>{config_text}</pre></details></section>
<script>
function openStep() {{
  const selected = document.getElementById(location.hash.slice(1));
  if (selected?.tagName === "DETAILS") selected.open = true;
}}
window.addEventListener("hashchange", openStep);
openStep();
</script>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="performance directory printed by base_train")
    parser.add_argument("--baseline", type=Path, help="optional metrics directory from a comparison run")
    parser.add_argument("--warmup-steps", type=int, default=10, help="initial updates to exclude from steady-state statistics")
    args = parser.parse_args()
    if args.warmup_steps < 0:
        parser.error("--warmup-steps must be non-negative")
    try:
        report = render_report(args.run_dir, args.baseline, args.warmup_steps)
        output = args.run_dir / "report.html"
        output.write_text(report, encoding="utf-8")
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(output.resolve())


if __name__ == "__main__":
    main()
