"""Turn a base-training telemetry directory into a local HTML report."""

import argparse
import json
import sqlite3
import subprocess
from collections import defaultdict
from html import escape
from math import ceil
from pathlib import Path
from urllib.parse import quote

from nanollm.nsight_report import analyze_capture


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


def render_kernel_breakdown(result):
    if not result.kernels:
        return "<p>The capture contains no completed CUDA kernels.</p>"
    total = sum(group.total_ns for group in result.phases.values())
    ordered_phases = sorted(result.phases.items(), key=lambda entry: entry[1].total_ns, reverse=True)
    phases = [
        (phase, f"{times.count:,}", format_number(times.total_ns / 1e6, 2),
         f"{100 * times.total_ns / total:.1f}%")
        for phase, times in ordered_phases
    ]
    top_by_component = {}
    top_kernels = []
    ordered_kernels = sorted(result.kernels.items(), key=lambda entry: entry[1].total_ns, reverse=True)
    for (phase, component, source, name), times in ordered_kernels:
        top_by_component.setdefault((phase, component, source), name)
        if len(top_kernels) < 15:
            top_kernels.append((
                phase, component, name, f"{times.count:,}", format_number(times.total_ns / 1e6, 2),
                format_number(times.total_ns / times.count / 1e3, 1), format_number(times.max_ns / 1e3, 1),
            ))
    components = [
        (phase, component, source, f"{times.count:,}", format_number(times.total_ns / 1e6, 2),
         f"{100 * times.total_ns / result.phases[phase].total_ns:.1f}%", top_by_component[phase, component, source])
        for (phase, component, source), times in sorted(
            result.components.items(), key=lambda entry: (entry[0][0], -entry[1].total_ns),
        )
    ]
    devices = []
    for device, times in sorted(result.devices.items()):
        span = times.end_ns - times.first_ns
        devices.append((
            device, format_number(span / 1e6, 2), format_number(times.active_ns / 1e6, 2),
            f"{100 * times.active_ns / span:.1f}%",
        ))
    covered_steps = {step for step, _ in result.steps}
    covered_ranks = {rank for _, rank in result.steps}
    step_label = "step" if len(covered_steps) == 1 else "steps"
    rank_label = "rank" if len(covered_ranks) == 1 else "ranks"
    coverage = (
        f"Correlated launches from {len(covered_steps):,} training {step_label} "
        f"across {len(covered_ranks):,} {rank_label}."
        if covered_steps else "No kernel launches correlated to training step markers."
    )
    waits = [
        (phase, component, name, f"{times.count:,}", format_number(times.total_ns / 1e6, 2),
         format_number(times.max_ns / 1e3, 1))
        for (phase, component, name), times in sorted(
            result.host_waits.items(), key=lambda entry: entry[1].total_ns, reverse=True,
        )[:10]
    ]
    return (
        f"<p>{coverage} Kernel time is summed across launches and devices. Concurrent launches can overlap.</p>"
        "<h4>Kernel time by phase</h4>"
        + table(("Phase", "Launches", "GPU ms", "Share of traced kernel time"), phases)
        + "<h4>Model breakdown</h4>"
        "<p>Names give hints for distinctive kernels. NVTX ranges provide stronger evidence. "
        "Inductor fusions and generic GEMMs can remain unattributed.</p>"
        + (table(("Phase", "Component", "Attribution", "Launches", "GPU ms", "Share of phase", "Top kernel"), components)
           if components else "<p>No kernels correlated to forward or backward ranges.</p>")
        + "<h4>Top kernels by total GPU time</h4>"
        + table(("Phase", "Component", "Kernel", "Launches", "GPU ms", "Mean µs", "Max µs"), top_kernels)
        + ("<h4>Host synchronization and blocking copies</h4>"
           "<p>CUDA API durations measure host time. Check the GPU timeline for idle gaps.</p>"
           + table(("Phase", "Component", "CUDA API", "Calls", "Host ms", "Max µs"), waits) if waits else "")
        + "<h4>Kernel activity by device</h4>"
        "<p>Active time merges overlapping kernels per device over the span from the first kernel to the last. "
        "Copy activity is outside this kernel statistic.</p>"
        + table(("Device ID", "Kernel span ms", "Active kernel ms", "Active share"), devices)
    )


def render_traces(directory):
    reports = {path.stem: path for path in sorted(directory.glob("*.nsys-rep"))}
    exports = {path.stem: path for path in sorted(directory.glob("*.sqlite"))}
    sections = []
    for name in sorted(reports.keys() | exports.keys()):
        source = exports.get(name) or reports[name]
        try:
            analysis = render_kernel_breakdown(analyze_capture(source))
        except (OSError, ValueError, sqlite3.Error, subprocess.SubprocessError) as error:
            message = getattr(error, "stderr", None) or str(error)
            if isinstance(message, bytes):
                message = message.decode(errors="replace")
            analysis = f"<p>Kernel analysis unavailable. {escape(message.strip()[:600])}</p>"
        report = reports.get(name)
        link = f"<p><a href='{quote(report.name)}'>{escape(report.name)}</a></p>" if report else ""
        sections.append(f"<h3>{escape(source.name)}</h3>{link}{analysis}")
    return "".join(sections)


def representative_steps(steps, start):
    updates = []
    traced = []
    for step, ranks in steps.items():
        if not any(row["tokens"] for row in ranks.values()):
            continue
        latency = max(row["update_ms"] for row in ranks.values())
        if any(row["captured"] for row in ranks.values()):
            traced.append((latency, step))
        elif step >= start:
            updates.append((latency, step))
    selected = defaultdict(list)
    for entries, reason in ((updates, "Median update"), (traced, "Median captured update")):
        if entries:
            entries.sort()
            selected[entries[ceil(len(entries) / 2) - 1][1]].append(reason)
    if updates:
        selected[updates[-1][1]].append("Slowest steady-state update")
    if steps:
        slow_loop = max(steps, key=lambda step: max(row["loop_ms"] for row in steps[step].values()))
        selected[slow_loop].append("Slowest overall loop step")
    return selected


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
    phase_observations = defaultdict(list)
    for ranks in steps.values():
        per_step = {}
        for rank, row in ranks.items():
            for phase, duration in row["phase_wall_ms"].items():
                phase_totals[phase][rank] += duration
                per_step[phase] = max(duration, per_step.get(phase, 0))
        for phase, duration in per_step.items():
            phase_observations[phase].append(duration)
    phases = sorted(
        ((phase, max(totals, key=totals.get), max(totals.values())) for phase, totals in phase_totals.items()),
        key=lambda row: row[2],
        reverse=True,
    )
    phase_rows = []
    for phase, rank, cumulative_ms in phases:
        durations = sorted(phase_observations[phase])
        count = len(durations)
        phase_rows.append((
            phase, count, format_number(durations[ceil(count * 0.50) - 1]),
            format_number(durations[ceil(count * 0.95) - 1]), rank, format_number(cumulative_ms / 1000, 2),
        ))
    captures = {step for step, rows in all_steps.items() if any(row["captured"] for row in rows.values())}
    details = []
    detail_steps = representative_steps(steps, run["start_step"] + warmup_steps)
    for step, reasons in detail_steps.items():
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
            f"<details id='step-{step}'><summary>{' / '.join(reasons)} · step {step} · "
            f"{ranks[slowest]['loop_ms']:,.1f} ms loop · rank {slowest}</summary>"
            f"{trace}{rank_table}{memory_table(ranks)}</details>"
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
    trace_content = render_traces(directory)
    if not trace_content:
        trace_content = (
            "<p>Place the .nsys-rep or its SQLite export here and regenerate the report.</p>"
            if captures or any(row.get("captured") for _, row in failures)
            else "<p>No Nsight capture is available in this directory.</p>"
        )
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
summary {{ cursor: pointer; padding-block: .35rem; }}
:target {{ outline: 2px solid Highlight; outline-offset: 2px; }}
td {{ white-space: normal; overflow-wrap: anywhere; min-width: 5ch; }}
</style>
<h1>Base training performance</h1>
<p>{escape(coverage)} Training loop throughput was <strong>{format_number(loop_rate, 0)} tokens/s</strong>,
including periodic work and any capture overhead.</p>
<section>
<h2>Steady-state optimizer updates</h2>
<p>Uses the longest update per step across ranks and excludes the first {warmup_steps} updates and any captured steps.
A baseline comparison uses the same completed step numbers on both runs.</p>
{table(("Run", "Updates", "p50 ms", "p95 ms", "Tokens/s"), overview)}
</section>
<section id="traces"><h2>Nsight Systems kernel analysis</h2>{trace_content}</section>
<section>
<h2>GPU memory by rank</h2>
<p>Device free memory is sampled at step start, before the training update, at step end, and on a recorded OOM.
Allocated and reserved memory are PyTorch allocator counters. New telemetry resets allocator peaks at step start.
The lowest sampled free value can miss a dip between samples.</p>
{memory_summary(all_steps, failures)}
</section>
<section><h2>CUDA out-of-memory failures</h2>{failure_details(directory, failures)}</section>
<section>
<h2>Periodic work</h2>
<p>Percentiles use the slowest rank per occurrence. Wall time includes waits.</p>
{table(("Phase", "Occurrences", "p50 ms", "p95 ms", "Rank with most time", "Cumulative seconds on that rank"), phase_rows)}
</section>
<section>
<h2>Representative steps</h2>
<p>Loop time includes periodic work and logging. Update time covers the synchronized training update.</p>
{"".join(details)}
</section>
<section><h2>Run configuration</h2>{rank_info}<details><summary>Metadata</summary><pre>{config_text}</pre></details></section>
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
