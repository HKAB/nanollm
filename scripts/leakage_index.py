"""Shared JSONL byte ranges and leakage index validation."""

import hashlib
import os
from pathlib import Path

import orjson


INDEX_VERSION = 1
BENCHMARK_FIELDS = ("version", "mode", "dataset", "revision", "benchmark_sha256")


def jsonl_rows(filename, start, end):
    """Yield records whose starting byte belongs to [start, end)."""
    if start >= end:
        return
    with open(filename, "rb") as source:
        if start:
            source.seek(start - 1)
            if source.read(1) != b"\n":
                source.readline()
        while (offset := source.tell()) < end:
            line = source.readline()
            if not line:
                break
            yield offset, line


def file_identity(filename):
    stat = os.stat(filename)
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def load_index(path):
    try:
        payload = Path(path).read_bytes()
    except FileNotFoundError:
        return None, ""
    index = orjson.loads(payload)
    if index["version"] != INDEX_VERSION:
        raise ValueError(f"Unsupported leakage index format: {path}")
    return index, hashlib.sha256(payload).hexdigest()


def benchmark_digest(index):
    return hashlib.sha256(orjson.dumps([index[key] for key in BENCHMARK_FIELDS])).hexdigest()


def entry_digest(entry):
    # Only the source identity and excluded offsets affect pretokenization.
    data = [entry["source"], [match["offset"] for match in entry["matches"]]]
    return hashlib.sha256(orjson.dumps(data, option=orjson.OPT_SORT_KEYS)).hexdigest()


def index_offsets(index, filenames):
    offsets = {}
    for filename in filenames:
        entry = index["files"].get(filename)
        if entry is None or entry["source"] != file_identity(filename):
            raise ValueError(f"Missing or stale leakage index entry for {filename}")
        values = [match["offset"] for match in entry["matches"]]
        previous = -1
        for offset in values:
            if type(offset) is not int or not previous < offset < entry["source"]["size"]:
                raise ValueError(f"Invalid or unsorted leakage offset for {filename}: {offset!r}")
            previous = offset
        offsets[filename] = values
    return offsets
