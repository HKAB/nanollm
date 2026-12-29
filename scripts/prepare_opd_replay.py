"""Mix fresh OPD instructions with training-only Vietnamese RAG and persona prefixes."""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer

from scripts.index_opd_sft import fingerprint, user_turns
from scripts.prepare_opd_prompts import eval_index, key, overlap
from scripts.prepare_sft import ROOT, VI, convert, render

INVALID = re.compile(r"<(?:/?tool|\||/?think>|turn\||bos>|eos>)|/(?:no_)?think\b", re.I)


def replay_prefix(row, source):
    messages = convert(row, source)
    if messages[0]["role"] != "system" or messages[-1]["role"] != "assistant":
        raise ValueError("Unexpected conversation")
    messages = messages[:-1]
    if any(
        m["role"] not in {"system", "user", "assistant"} or INVALID.search(m["content"]) for m in messages
    ):
        raise ValueError("Invalid message")
    return messages


def validation_ids(root, tok):
    from nanollm.dataloader import _partition_files

    _, files, _ = _partition_files(str(root / "sft_bilingual_v1"), 4, 42)
    prefix = tok.encode("<|turn>user\n", add_special_tokens=False).ids
    end = tok.token_to_id("<turn|>")
    return {
        h
        for f in files
        for b in pq.ParquetFile(f).iter_batches(64, columns=["input_ids"])
        for h in user_turns(b.column(0).flatten().to_numpy(), prefix, end)
    }


def write(out, name, rows, rng):
    rng.shuffle(rows)
    counts = Counter(r["language"] + "/" + r["domain"] for r in rows)
    report = dict(rows=len(rows), counts=counts, multiturn=sum(len(r["messages"]) > 2 for r in rows))
    print(name, report, flush=True)
    with (out / (name + ".jsonl")).open("x") as f:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False), file=f)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    root = args.root
    out = args.output
    if out.exists():
        raise FileExistsError(out)
    rng = random.Random(42)
    tok = Tokenizer.from_file(args.tokenizer)
    pool = root / "opd_prompts_v1"
    data = (pool / "sft.bin").read_bytes()
    train = {data[i : i + 16] for i in range(0, len(data), 16)}
    valid = validation_ids(root, tok)
    train.difference_update(valid)
    blocked = eval_index(Path("/mnt/data/huggingface/hub"))
    print("Eligible SFT user turns", len(train), "validation excluded", len(valid), flush=True)
    fresh = defaultdict(list)
    with (pool / "direct/train.jsonl").open() as f:
        for r in map(json.loads, f):
            text = r["prompt"]
            if not INVALID.search(text):
                fresh[r["language"], r["domain"]].append(
                    dict(
                        messages=[dict(role="user", content=text)],
                        language=r["language"],
                        domain=r["domain"],
                    )
                )
    mixed = []
    thinking = []
    for (lang, domain), rows in fresh.items():
        rng.shuffle(rows)
        k = {"Math": 1200, "Code": 1200, "IF": 480, "Knowledge": 320}.get(domain, 0) if lang == "en" else 0
        thinking.extend(rows[:k])
        fresh[lang, domain] = rows[k:]
    for lang in ["en", "vi"]:
        rows = [r for (l, _), items in fresh.items() if l == lang for r in items]
        mixed.extend(rng.sample(rows, 12720 if lang == "en" else 6320))
    assert len(thinking) == 3200
    seen = {key(r["messages"][-1]["content"]) for r in mixed + thinking}
    targets = {
        "grounded": 1216,
        "mixed": 800,
        "wrong": 640,
        "missing": 480,
        "closed": 64,
        "long": 400,
        "natural": 640,
        "options": 640,
        "clarify": 640,
        "brief": 640,
        "ask": 640,
    }
    chosen = defaultdict(list)
    docs = Counter()
    for source in ["persona", "books"]:
        for file in sorted(root.glob(VI[source])):
            with file.open("rb") as f:
                # Random windows across each file. Stop after obtaining all requested strata.
                width = 1024 * 1024
                size = file.stat().st_size
                blocks = list(range((size + width - 1) // width))
                rng.shuffle(blocks)
                for block in blocks:
                    if block:
                        f.seek(block * width - 1)
                        f.readline()
                    else:
                        f.seek(0)
                    while f.tell() < min(size, (block + 1) * width):
                        row = json.loads(f.readline())
                        meta = row["meta"]
                        mode = meta["format" if source == "persona" else "mode"]
                        if mode not in targets or len(chosen[mode]) >= targets[mode]:
                            continue
                        doc = meta.get("doc_id")
                        if doc and docs[doc, mode] >= 6:
                            continue
                        limit = 16000 if mode == "long" else 5800
                        if meta.get("input_tokens", 0) > limit + 100:
                            continue
                        try:
                            messages = replay_prefix(row, source)
                        except ValueError:
                            continue
                        users = [m["content"] for m in messages if m["role"] == "user"]
                        if key(users[-1]) in seen:
                            continue
                        ids, _ = render(messages, tok)
                        if len(ids) > limit or (mode == "long" and len(ids) < 4096):
                            continue
                        if any(
                            fingerprint(tok.encode(u + "<turn|>", add_special_tokens=False).ids[:-1])
                            not in train
                            for u in users
                        ):
                            continue
                        if any(overlap(key(u), blocked) for u in users):
                            continue
                        seen.add(key(users[-1]))
                        docs[doc, mode] += 1
                        chosen[mode].append(
                            dict(messages=messages, language="vi", domain=source + "/" + mode)
                        )
                    if all(
                        len(chosen[m]) >= n
                        for m, n in targets.items()
                        if (m in ["natural", "options", "clarify", "brief", "ask"]) == (source == "persona")
                    ):
                        break
            print(file.name, {k: len(v) for k, v in chosen.items()}, flush=True)
    for mode, n in targets.items():
        if len(chosen[mode]) != n:
            raise ValueError((mode, len(chosen[mode]), n))
        if mode != "long":
            mixed.extend(chosen[mode])
    out.mkdir()
    reports = {
        name: write(out, name, rows, rng)
        for name, rows in [("mixed", mixed), ("long", chosen["long"]), ("thinking", thinking)]
    }
    (out / "stats.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
