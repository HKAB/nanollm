"""Build a bilingual prompt-only OPD pool from local instruction files."""

import argparse
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from scripts.index_opd_sft import fingerprint

WEIGHTS = {"WildChat": 30, "IF": 25, "Knowledge": 20, "Code": 15, "Math": 10}
BAD = re.compile(
    r"<(?:\||turn\||bos>|eos>|tool_|think>)|\ufffd|https?://|\b[\w.+-]+@[\w.-]+\.|(?:\d[ .-]?){10,}|\b(?:as an ai language model|previous response|above image|attached file|ảnh đính kèm|câu trả lời trước)\b|[\u3400-\u9fff]|(.)\1{12,}",
    re.I,
)
VI = re.compile("[ăâđêôơưạ-ỹàáãèéìíòóõùúýĩũỳ]", re.I)
EN = re.compile(
    r"\b(the|is|of|to|you|and|in|that|what|write|for|how|are|this|which|an|your|can|why|find|please|give|make|explain|create|list|describe|calculate|my|with|should|using|from)\b",
    re.I,
)


def clean(s):
    return unicodedata.normalize("NFC", s).strip() if isinstance(s, str) else ""


def key(s):
    return " ".join(re.findall(r"\w+", clean(s).casefold()))


def eligible(s, lang):
    if re.search(r"/(?:no_)?think\b", s, re.I):
        return False
    if not 24 <= len(s) <= 7000 or BAD.search(s) or len(set(s.split())) < 5:
        return False
    if lang == "vi":
        return len(VI.findall(s)) >= 3
    return not VI.search(s) and EN.search(s) is not None and sum(c.isascii() for c in s) >= 0.9 * len(s)


def sample_rows(path, rng):
    # Random contiguous windows spread across the file, bounding shared filesystem reads.
    size = path.stat().st_size
    width = 128 * 1024
    blocks = list(range((size + width - 1) // width))
    rng.shuffle(blocks)
    with path.open("rb") as f:
        for i in blocks:
            if i:
                f.seek(i * width - 1)
                f.readline()
            while f.tell() < min(size, (i + 1) * width):
                row = json.loads(f.readline())
                yield row


def eval_index(hub):
    blocked = defaultdict(set)
    for repo, column in [("HKAB--nanollm-core", "query"), ("hkab--vi-ifeval", "prompt")]:
        files = sorted((hub / ("datasets--" + repo)).glob("snapshots/*/data/test*.parquet"))
        if not files:
            raise FileNotFoundError(repo)
        for file in files:
            for q in pq.read_table(file, columns=[column])[column].to_pylist():
                text = key(q)
                if text:
                    blocked[text[:16]].add(text)
    return blocked


def overlap(text, blocked):
    # Catch questions with appended choices and instructions, including short exact matches.
    if text in blocked.get(text[:16], ()):
        return True
    for match in re.finditer(r"(?<!\S)\S", text):
        i = match.start()
        for q in blocked.get(text[i : i + 16], ()):
            if len(q) >= 16 and text.startswith(q, i):
                return True
    return False


def choose(groups, n, rng):
    chosen = []
    rest = []
    for bucket, percent in zip(groups, [35, 45, 20], strict=True):
        rng.shuffle(bucket)
        k = n * percent // 100
        chosen.extend(bucket[:k])
        rest.extend(bucket[k:])
    if len(rest) < n - len(chosen):
        raise ValueError(f"Only {len(rest) + len(chosen)} eligible prompts for quota {n}")
    return chosen + rng.sample(rest, n - len(chosen))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("/mnt/data/users/truongnp5/uv_env/big-instructions")
    )
    parser.add_argument("--hub", type=Path, default=Path("/mnt/data/huggingface/hub"))
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=32000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.size <= 0 or args.size % 40 or args.output.exists():
        parser.error("Use a positive multiple of 40 and a new output directory")
    rng = random.Random(args.seed)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    data = args.index.read_bytes()
    if not data or len(data) % 16:
        raise ValueError("Incomplete SFT index")
    sft = {data[i : i + 16] for i in range(0, len(data), 16)}
    blocked = eval_index(args.hub)
    print(
        f"Loaded {len(sft):,} unique SFT turns and {sum(map(len, blocked.values())):,} normalized eval queries",
        flush=True,
    )
    seen = set()
    result = []
    stats = Counter()
    for domain, pct in WEIGHTS.items():
        n = args.size * pct // 200
        for lang in ["vi", "en"]:
            if domain == "WildChat":
                file = (
                    args.root
                    / "wildchat_instructions/prepared_fast"
                    / ("Vietnamese.jsonl" if lang == "vi" else "English.jsonl")
                )
            else:
                file = args.root / "ultradata_instructions/translated_vi" / (domain + ".jsonl")
            groups = [[], [], []]
            candidates = set()
            prefixes = Counter()
            for row in sample_rows(file, rng):
                source = clean(row.get("instruction"))
                translated = clean(row.get("instruction_vi"))
                text = source if lang == "en" or domain == "WildChat" else translated
                if not eligible(text, lang):
                    continue
                identity = key(source)
                normalized = key(text)
                prefix = " ".join(normalized.split()[:12])
                if not identity or not normalized or prefixes[prefix] >= 4:
                    continue
                if (
                    identity in seen
                    or normalized in seen
                    or identity in candidates
                    or normalized in candidates
                ):
                    continue
                if overlap(normalized, blocked) or (identity != normalized and overlap(identity, blocked)):
                    stats["eval_exclusions"] += 1
                    continue
                ids = tokenizer.encode(text + "<turn|>", add_special_tokens=False).ids[:-1]
                if not 10 <= len(ids) <= 1536:
                    continue
                if fingerprint(ids) in sft:
                    stats["sft_exclusions"] += 1
                    continue
                if lang == "en" and translated:
                    other = tokenizer.encode(translated + "<turn|>", add_special_tokens=False).ids[:-1]
                    if (
                        fingerprint(other) in sft
                        or key(translated) in seen
                        or overlap(key(translated), blocked)
                    ):
                        stats["paired_exclusions"] += 1
                        continue
                prefixes[prefix] += 1
                candidates.update([identity, normalized])
                groups[int(len(ids) >= 64) + int(len(ids) >= 256)].append(
                    (identity, dict(prompt=text, language=lang, domain=domain, tokens=len(ids)))
                )
                if sum(map(len, groups)) >= n * 1.75:
                    break
            print(domain, lang, "eligible buckets", list(map(len, groups)), "quota", n, flush=True)
            for identity, row in choose(groups, n, rng):
                seen.update([identity, key(row["prompt"])])
                result.append(row)
    rng.shuffle(result)
    assert len(result) == args.size == len({key(r["prompt"]) for r in result})
    lengths = [r["tokens"] for r in result]
    report = dict(
        size=len(result),
        seed=args.seed,
        by_domain=Counter(r["language"] + "/" + r["domain"] for r in result),
        prompt_tokens_p10_p50_p90_p99_max=np.percentile(lengths, [10, 50, 90, 99, 100]).tolist(),
        length_bins=Counter("10-63" if n < 64 else "64-255" if n < 256 else "256-1536" for n in lengths),
        exclusions=stats,
    )
    args.output.mkdir()
    with (args.output / "train.jsonl").open("x") as out:
        for row in result:
            print(json.dumps(row, ensure_ascii=False), file=out)
    (args.output / "stats.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
