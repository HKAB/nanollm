"""Extend the bilingual OPD pool with Vietnamese safety prompts and fresh English instructions."""

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

from scripts.index_opd_sft import fingerprint
from scripts.prepare_opd_prompts import clean, eligible, eval_index, key, overlap, sample_rows
from scripts.prepare_opd_replay import INVALID
from scripts.prepare_sft import ROOT

SOURCES = {
    "safety/general": "vietnamese_safety_general_QA.jsonl",
    "safety/filtered": "sft_safety_180k_filtered.jsonl",
}


def safety_text(row):
    msgs = row.get("conversations") or []
    if [m.get("role") for m in msgs] != ["user", "assistant"]:
        return ""
    if row.get("tools") or any(m.get("tool_calls") for m in msgs):
        return ""
    return clean(msgs[0].get("content"))


def collect(rows, domain, count, seen, blocked, sft, tokenizer):
    lang = "vi" if domain in SOURCES else "en"
    prefixes = Counter()
    output = []
    for row in rows:
        text = row if lang == "vi" else clean(row.get("instruction"))
        if not eligible(text, lang) or INVALID.search(text):
            continue
        normalized = key(text)
        prefix = " ".join(normalized.split()[:10])
        if not normalized or normalized in seen or prefixes[prefix] >= 3 or overlap(normalized, blocked):
            continue
        ids = tokenizer.encode(text + "<turn|>", add_special_tokens=False).ids[:-1]
        if not 10 <= len(ids) <= 1536 or fingerprint(ids) in sft:
            continue
        if lang == "en":
            vi = clean(row.get("instruction_vi"))
            if not vi or key(vi) in seen or overlap(key(vi), blocked):
                continue
            if fingerprint(tokenizer.encode(vi + "<turn|>", add_special_tokens=False).ids[:-1]) in sft:
                continue
        seen.add(normalized)
        prefixes[prefix] += 1
        output.append({"domain": domain, "language": lang, "messages": [{"role": "user", "content": text}]})
        if len(output) == count:
            return output
    raise ValueError(f"{domain} has only {len(output)} eligible prompts for quota {count}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    base = root / "opd_prompts_v2"
    if args.output.exists():
        raise FileExistsError(args.output)
    rng = random.Random(42)
    tok = Tokenizer.from_file(args.tokenizer)
    data = (root / "opd_prompts_v1/sft.bin").read_bytes()
    if not data or len(data) % 16:
        raise ValueError("Incomplete SFT index")
    sft = {data[i : i + 16] for i in range(0, len(data), 16)}
    blocked = eval_index(Path("/mnt/data/huggingface/hub"))
    seen = set()
    with (base / "mixed.jsonl").open() as f:
        mixed = list(map(json.loads, f))
    for name in ("mixed", "long", "thinking"):
        with (base / (name + ".jsonl")).open() as f:
            for row in map(json.loads, f):
                seen.update(key(m["content"]) for m in row["messages"] if m["role"] == "user")
    with (root / "opd_prompts_v1/direct/train.jsonl").open() as f:
        seen.update(key(row["prompt"]) for row in map(json.loads, f))
    for domain, filename in SOURCES.items():
        path = root / "final_clean_data/final_sft_data" / filename
        # Sample all regions of each file, even if its rows have been ordered by topic.
        with path.open("rb") as f:
            requests = [safety_text(json.loads(line)) for line in f]
        rng.shuffle(requests)
        rows = (text for text in requests if text)
        mixed.extend(collect(rows, domain, 800, seen, blocked, sft, tok))
        print(domain, "added 800", flush=True)
    for domain in ("IF", "Knowledge", "Code", "Math"):
        path = root / "uv_env/big-instructions/ultradata_instructions/translated_vi" / (domain + ".jsonl")
        mixed.extend(collect(sample_rows(path, rng), domain, 400, seen, blocked, sft, tok))
        print(domain, "added 400", flush=True)
    rng.shuffle(mixed)
    assert len(mixed) == len({key(r["messages"][-1]["content"]) for r in mixed}) == 28640
    stats = json.loads((base / "stats.json").read_text())
    stats["mixed"] = {
        "rows": len(mixed),
        "counts": Counter(r["language"] + "/" + r["domain"] for r in mixed),
        "multiturn": sum(len(r["messages"]) > 2 for r in mixed),
    }
    args.output.mkdir()
    for name in ("long.jsonl", "thinking.jsonl"):
        shutil.copyfile(base / name, args.output / name)
    with (args.output / "mixed.jsonl").open("x") as f:
        for row in mixed:
            print(json.dumps(row, ensure_ascii=False), file=f)
    (args.output / "stats.json").write_text(json.dumps(stats, indent=2))
    print(stats["mixed"])


if __name__ == "__main__":
    main()
