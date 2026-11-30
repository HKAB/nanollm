"""Scan training JSONL for normalized CORE test questions."""

import argparse
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import glob
import hashlib
from itertools import islice
import os
from pathlib import Path
import re
import tempfile
from time import monotonic, process_time
import unicodedata

import orjson
from tqdm import tqdm

from scripts.leakage_index import INDEX_VERSION, file_identity, jsonl_rows, load_index

WORDS = re.compile(r"\w+")
RANGE_BYTES = 16 * 1024**2
DEFAULT_DATASET = "hkab/nanollm-core"


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def build_matcher(grouped):
    try:
        import ahocorasick
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install pyahocorasick in the scanner environment "
                           "(python -m pip install pyahocorasick)") from exc
    if not ahocorasick.unicode:
        raise RuntimeError("pyahocorasick must be built with Unicode support")

    by_query = defaultdict(list)
    for task, rows in grouped.items():
        for index, row in enumerate(rows):
            query = normalize(row["query"])
            words = WORDS.findall(query)
            if not words:
                raise ValueError(f"CORE query has no searchable words: {task}/{index}")
            choices = []
            if len(words) < 8:
                choices = [
                    re.compile(r"(?<!\w)" + re.escape(choice) + r"(?!\w)")
                    for choice in sorted({normalize(choice) for choice in row["choices"]} - {""})
                ]
            by_query[query].append((task, index, choices))

    matcher = ahocorasick.Automaton()
    for query, items in by_query.items():
        matcher.add_word(query, (len(query), items))
    matcher.make_automaton()
    return matcher


def find_hits(fields, matcher):
    hits = set()
    for field in fields:
        for end, (length, items) in matcher.iter(field):
            before = end - length
            after = end + 1
            if (before >= 0 and WORDS.fullmatch(field[before])
                    or after < len(field) and WORDS.fullmatch(field[after])):
                continue
            for task, index, choices in items:
                if not choices or sum(any(choice.search(text) for text in fields)
                                      for choice in choices) >= 2:
                    hits.add((task, index))
    return hits


def init_worker(matcher, mode):
    global MATCHER, sharegpt_to_messages
    MATCHER = matcher
    if mode == "sft":
        from scripts.pretokenize import sharegpt_to_messages


def scan_range(filename, start, end, mode):
    started = process_time()
    matches = []
    invalid = 0
    for offset, line in jsonl_rows(filename, start, end):
        try:
            doc = orjson.loads(line)
            if mode == "sft":
                messages = sharegpt_to_messages(doc) or []
                fields = [message["content"] for message in messages]
            else:
                fields = [doc.get("text")]
        except (ValueError, AttributeError, TypeError):
            invalid += 1
            continue

        fields = [normalize(field) for field in fields if isinstance(field, str)]
        hits = find_hits(fields, MATCHER)
        if hits:
            matches.append({
                "offset": offset,
                "items": [{"task": task, "index": index} for task, index in sorted(hits)],
                "reason": "normalized_query",
            })
    return matches, invalid, process_time() - started


def scan_files(entries, mode, cpu_count, matcher):
    matched = invalid = 0
    total = sum(entry["source"]["size"] for entry in entries.values())
    ranges = (
        (path, start, min(start + RANGE_BYTES, size))
        for path, entry in entries.items()
        for size in [entry["source"]["size"]]
        for start in range(0, size, RANGE_BYTES)
    )
    started = monotonic()
    cpu_seconds = 0.0
    with (
        ProcessPoolExecutor(max_workers=cpu_count, initializer=init_worker,
                            initargs=(matcher, mode)) as pool,
        tqdm(total=total, unit="B", unit_scale=True, unit_divisor=1024, desc="Scanning JSONL") as progress,
    ):
        pending = {}
        while True:
            for path, start, end in islice(ranges, 2 * cpu_count - len(pending)):
                future = pool.submit(scan_range, path, start, end, mode)
                pending[future] = (path, end - start)
            if not pending:
                break
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                path, size = pending.pop(future)
                hits, errors, elapsed_cpu = future.result()
                entries[path]["matches"].extend(hits)
                matched += len(hits)
                invalid += errors
                cpu_seconds += elapsed_cpu
                progress.set_postfix(matched=matched, invalid=invalid,
                                     cpu_cores=f"{cpu_seconds / (monotonic() - started):.1f}",
                                     refresh=False)
                progress.update(size)

    for entry in entries.values():
        entry["matches"].sort(key=lambda match: match["offset"])
    return matched, invalid


def refresh_index(output, mode, files, cpu_count, *, cached, dataset, revision,
                  allow_benchmark_change=True):
    """Reuse matching file entries and atomically publish the refreshed index."""
    output = Path(output)
    if str(output.resolve()) in files:
        raise ValueError(f"Leakage index overlaps an input file: {output}")
    config = {"version": INDEX_VERSION, "mode": mode, "dataset": dataset, "revision": revision}
    compatible = cached is not None and all(cached[key] == value for key, value in config.items())
    old_entries = cached["files"] if cached is not None else {}
    sources = {path: file_identity(path) for path in files}
    reused = {
        path: old_entries[path] for path, source in sources.items()
        if compatible and path in old_entries and old_entries[path]["source"] == source
    }
    entries = {path: {"source": source, "matches": []}
               for path, source in sources.items() if path not in reused}
    removed = old_entries.keys() - sources.keys()
    if compatible and not entries and not removed:
        print(f"Reusing leakage index for {len(reused):,} unchanged files: {output}", flush=True)
        return cached

    matched = invalid = 0
    if entries or not compatible:
        print(f"Loading CORE test data from {dataset}", flush=True)
        from tasks.pretrain.core import load_core_data

        os.environ["NANOLLM_CORE_DATASET"] = dataset
        if revision:
            os.environ["NANOLLM_CORE_DATASET_REVISION"] = revision
        else:
            os.environ.pop("NANOLLM_CORE_DATASET_REVISION", None)
        grouped = load_core_data()
        benchmark = hashlib.sha256(orjson.dumps(grouped, option=orjson.OPT_SORT_KEYS)).hexdigest()
        if compatible and benchmark != cached["benchmark_sha256"]:
            if not allow_benchmark_change:
                raise ValueError("CORE test data changed. Use a fresh output directory and leakage index, "
                                 "or restore the original CORE benchmark revision.")
            entries.update((path, {"source": sources[path], "matches": []}) for path in reused)
            reused.clear()
        if entries:
            matched, invalid = scan_files(entries, mode, cpu_count, build_matcher(grouped))
    else:
        benchmark = cached["benchmark_sha256"]

    manifest = {**config, "benchmark_sha256": benchmark, "files": {**reused, **entries}}
    for path, entry in manifest["files"].items():
        if file_identity(path) != entry["source"]:
            raise RuntimeError(f"Input changed during scan: {path}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            temp.write(orjson.dumps(manifest))
            temp.close()
            temp_path.replace(output)
        finally:
            temp_path.unlink(missing_ok=True)
    print(f"Updated {output}: reused {len(reused):,} files, removed {len(removed):,}, "
          f"scanned {len(entries):,} ({matched:,} flagged rows, {invalid:,} invalid rows)")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, help="Recursive JSONL glob")
    parser.add_argument("--output", required=True, type=Path,
                        help="Leakage index to create or refresh in place")
    parser.add_argument("--mode", choices=["pretrain", "sft"], default="pretrain")
    parser.add_argument("--cpu-count", type=int, default=16)
    parser.add_argument("--dataset", default=os.getenv("NANOLLM_CORE_DATASET"))
    parser.add_argument("--revision", default=os.getenv("NANOLLM_CORE_DATASET_REVISION"))
    parser.add_argument("--hf-home")
    parser.add_argument("--ignore", nargs="*", default=[])
    args = parser.parse_args()
    if args.cpu_count < 1:
        parser.error("--cpu-count must be positive")
    files = sorted({
        os.path.realpath(path) for path in glob.glob(args.input_dir, recursive=True)
        if os.path.isfile(path) and not any(ignore in path for ignore in args.ignore)
    })
    cached, _ = load_index(args.output)
    if not files and cached is None:
        parser.error("No input files matched")
    if args.hf_home:
        os.environ["HF_HOME"] = args.hf_home
    dataset = args.dataset or (cached["dataset"] if cached else DEFAULT_DATASET)
    revision = args.revision
    if revision is None and cached and cached["dataset"] == dataset:
        revision = cached["revision"]
    refresh_index(args.output, args.mode, files, args.cpu_count, cached=cached,
                  dataset=dataset, revision=revision)


if __name__ == "__main__":
    main()
