"""Build Option B 32K Parquet from complete documents. Run with python -m scripts.long_context."""

import argparse
import hashlib
import io
import json
import os
import random
import re
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from tokenizers import Tokenizer

from scripts.download_midtrain import Remote, fetch

LENGTH = 32768
WIDTH = LENGTH + 1
BASE = Path("/mnt/data/users/truongnp5/final_clean_data")
TOKENIZER = Path(
    "/mnt/data/huggingface/hub/models--google--gemma-4-26B-A4B-it/snapshots/4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
)
REPOS = {
    "longmino": "allenai/dolma3_longmino_pool",
    "finepdf": "HuggingFaceFW/finepdfs_edu_100BT",
    "gutenberg": "common-pile/project_gutenberg_filtered",
}


def partition(paths):
    files = sorted(paths)
    random.Random(42).shuffle(files)
    cutoff = (len(files) // 8 - 1) * 8
    if cutoff < 8:
        raise ValueError("Need at least 16 shards")
    return files[:cutoff], files[cutoff:]


def flat(path):
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=256, columns=["input_ids"]
    ):
        yield batch.column(0).flatten().to_numpy()


def documents(chunks, eos):
    # Source shards may start or end inside a document. Discard both partials.
    pending = None
    for chunk in chunks:
        start = 0
        for end in np.flatnonzero(chunk == eos):
            if pending is not None:
                yield (
                    np.concatenate([pending, chunk[start:end]])
                    if len(pending)
                    else chunk[start:end]
                )
            pending = chunk[:0]
            start = end + 1
        if pending is not None:
            pending = np.concatenate([pending, chunk[start:]])
            if len(pending) > 2_000_000:
                pending = None


def local_docs(path):
    if path:
        with path.open(encoding="utf8") as f:
            for line in f:
                yield json.loads(line)["text"]


def remote_docs(name, versions):
    repo = REPOS[name]
    info = fetch("https://huggingface.co/api/datasets/" + repo)
    versions[repo] = info["sha"]
    files = sorted(x["rfilename"] for x in info["siblings"])
    if name == "longmino":
        files = [
            p
            for p in files
            if re.fullmatch(
                r"data/olmocr_science_pdfs-(science_math_and_technology|education_and_jobs)-2e1[56]/.+\.jsonl\.zst",
                p,
            )
        ]
    else:
        files = [
            p
            for p in files
            if p.endswith(".parquet" if name == "finepdf" else ".json.gz")
        ]
    if not files:
        raise ValueError(f"Source layout changed for {repo}")
    random.Random(42).shuffle(files)
    for p in files:
        url = f"https://huggingface.co/datasets/{repo}/resolve/{info['sha']}/{p}"
        try:
            if name == "finepdf":
                with pq.ParquetFile(Remote(url), pre_buffer=True) as pf:
                    for batch in pf.iter_batches(
                        batch_size=128, columns=["text", "token_count"]
                    ):
                        for row in batch.to_pylist():
                            if row["token_count"] >= 26000:
                                yield row["text"]
            else:
                with requests.get(url, stream=True, timeout=(15, 90)) as r:
                    r.raise_for_status()
                    codec = "gzip" if name == "gutenberg" else "zstd"
                    with io.BufferedReader(
                        pa.CompressedInputStream(r.raw, codec)
                    ) as lines:
                        for line in lines:
                            row = json.loads(line)
                            if (
                                name == "gutenberg"
                                and row["metadata"].get("language") != "en"
                            ):
                                continue
                            yield row["text"]
        except (requests.RequestException, OSError) as exc:
            print("Skipped shard", p, type(exc).__name__, flush=True)
            if getattr(getattr(exc, "response", None), "status_code", None) in (
                401,
                403,
                429,
            ):
                raise


def prose(text):
    # Reject extraction noise, numeric dumps, repeated templates and non-English PDFs.
    if not 80000 <= len(text) <= 1_500_000 or text.count("\ufffd") > 20:
        return False
    sample = text[:20000] + text[-20000:]
    return (
        sum(c.isalpha() for c in sample) > len(sample) * 0.55
        and len(re.findall(r"\b(the|of|and|in|that|with|this|from)\b", sample.lower()))
        > 250
    )


def good_window(ids):
    # Reject degenerate windows, including repeated OCR lines.
    return (
        len(ids) == WIDTH
        and ids.min() >= 0
        and ids.max() < 262144
        and len(np.unique(ids)) >= 700
        and np.bincount(ids).max() < WIDTH * 0.14
        and len(set(map(bytes, ids[:LENGTH].reshape(-1, 16)))) >= 1600
    )


def build(args):
    from scripts.check_test_leakage import build_matcher, find_hits, normalize
    from tasks.pretrain.core import load_core_data

    output = args.output
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(args.tokenizer / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    eos = tokenizer.token_to_id("<eos>")
    if eos != 1:
        raise ValueError("Expected the Option B Gemma tokenizer with EOS 1")
    os.environ.setdefault("NANOLLM_CORE_DATASET", "hkab/nanollm-core")
    matcher = build_matcher(load_core_data())
    rng = random.Random(42)
    versions, counts, seen = {}, Counter(), set()
    n = args.steps * 32
    reserve = 32
    with tempfile.TemporaryDirectory(
        dir=output.parent, prefix="long-build-"
    ) as scratch:
        work = Path(scratch)
        rows = np.memmap(
            work / "ids", mode="w+", shape=(n + reserve, WIDTH), dtype=np.int32
        )
        labels = []

        def collect(name, docs, target, english=False, pretokenized=False, holdout=0):
            before = len(labels)
            if before >= target:
                return
            for doc in docs:
                if pretokenized:
                    if len(doc) < WIDTH:
                        continue
                    ids = doc
                else:
                    if not doc or len(doc) < 30000 or (english and not prose(doc)):
                        continue
                    if find_hits([normalize(doc)], matcher):
                        continue
                    ids = np.asarray(
                        tokenizer.encode(doc, add_special_tokens=False).ids,
                        dtype=np.int32,
                    )
                if len(ids) < WIDTH or np.any(ids == eos):
                    continue
                key = hashlib.sha256(
                    ids.astype("<i4", copy=False).tobytes()
                ).hexdigest()
                if key in seen:
                    continue
                seen.add(key)
                offsets = list(range(0, len(ids) - WIDTH + 1, WIDTH))
                rng.shuffle(offsets)
                for off in offsets[:3]:
                    window = ids[off : off + WIDTH]
                    if not good_window(window):
                        continue
                    if holdout:
                        rows[n + reserve - holdout] = window
                        holdout -= 1
                        break  # exclude all other windows of this document
                    rows[len(labels)] = window
                    labels.append((name, key, off))
                    counts[name] += 1
                    if len(labels) == target:
                        break
                if len(labels) == target:
                    break
            if holdout:
                raise ValueError("Insufficient independent validation documents")
            print(name, len(labels) - before, "windows, total", len(labels), flush=True)

        def vietnamese():
            paths, _ = partition(args.vi.rglob("*.parquet"))
            for p in paths:
                if p.name.startswith("finepdfs-edu-vie.jsonl"):
                    yield from documents(flat(p), eos)

        # Reserve validation from the new English sources, never from replay.
        collect("vi_books", local_docs(args.books), n * 15 // 100)
        collect("vi_pdf", vietnamese(), n * 45 // 100, pretokenized=True)
        if len(labels) < n * 45 // 100:
            raise ValueError(
                f"Only {len(labels)} Vietnamese windows. Supply --books or lower --steps."
            )
        collect("reasoning", local_docs(args.reasoning), n * 50 // 100)
        collect(
            "gutenberg", remote_docs("gutenberg", versions), len(labels) + n // 10, True
        )
        collect(
            "finepdf", remote_docs("finepdf", versions), len(labels) + n // 10, True
        )
        collect(
            "longmino",
            remote_docs("longmino", versions),
            n * 95 // 100,
            True,
            holdout=reserve,
        )
        if len(labels) != n * 95 // 100:
            raise ValueError("Not enough full English documents. No dataset published.")
        train, _ = partition(args.replay.rglob("*.parquet"))
        for path in train:
            # Sample a small, equal amount from many shuffled Option B shards.
            batch = next(flat(path))
            for i in range(min(8, len(batch) // WIDTH)):
                row = batch[i * WIDTH : (i + 1) * WIDTH]
                rows[len(labels)] = row
                labels.append(("replay", path.name, i * WIDTH))
                counts["replay"] += 1
                if len(labels) == n:
                    break
            if len(labels) == n:
                break
        if len(labels) != n:
            raise ValueError("Insufficient replay")
        publish(work / "ready", rows, labels, versions, args.steps)
        (work / "ready").rename(output)
        print("READY", output, dict(counts), flush=True)


def publish(folder, rows, labels, versions, steps):
    folder.mkdir()
    paths = [folder / f"long-{i:04}.parquet" for i in range(8 * (steps // 20 + 1))]
    train, val = partition(paths)
    order = list(range(len(labels)))
    random.Random(2026).shuffle(order)
    with (folder / "windows.jsonl").open("w") as audit:
        for i, path in enumerate(train + val):
            if i < len(train):
                indices = order[i * 80 : (i + 1) * 80]
                for j in indices:
                    print(json.dumps([path.name, *labels[j]]), file=audit)
            else:
                start = len(labels) + (i - len(train)) * 4
                indices = range(start, start + 4)
            values = rows[list(indices)].reshape(-1)
            offsets = np.arange(len(indices) + 1, dtype=np.int32) * WIDTH
            table = pa.table(
                {"input_ids": pa.ListArray.from_arrays(offsets, pa.array(values))}
            )
            pq.write_table(
                table, path, row_group_size=4, compression="zstd", compression_level=1
            )
            if pq.read_metadata(path).num_rows != len(indices):
                raise RuntimeError(path)
    manifest = {
        "seed": 42,
        "world_size": 8,
        "seq_len": LENGTH,
        "row_length": WIDTH,
        "steps": steps,
        "train_tokens": steps * 1048576,
        "validation_rows": 32,
        "versions": versions,
        "windows": Counter(x[0] for x in labels),
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--vi", type=Path, default=BASE / "vi_en_parquet_rm_leak_gemma4_pretokenized"
    )
    p.add_argument("--replay", type=Path, default=BASE / "midtrain_b/train")
    p.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    p.add_argument(
        "--books", type=Path, help="Vietnamese JSONL, one complete book per text field"
    )
    p.add_argument(
        "--reasoning", type=Path, help="Optional full long solutions in text JSONL"
    )
    p.add_argument("--steps", type=int, default=960)
    p.add_argument("--output", type=Path, default=BASE / "long_ctx_32k/train")
    args = p.parse_args()
    if not 20 <= args.steps <= 960 or args.steps % 20:
        p.error("steps must be a multiple of 20 from 20 to 960")
    build(args)
