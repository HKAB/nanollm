"""Build Qwen-Ma bilingual SFT parquet. Run with --help or see docs/sft-preparation.md."""

import argparse
import ast
import hashlib
import json
import multiprocessing as mp
import os
import random
import re
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT = Path("/mnt/data/users/truongnp5")
SMOL = Path(
    "/mnt/data/huggingface/hub/datasets--HuggingFaceTB--smoltalk2/snapshots/"
    "fc6cc2103c066455aade5d7fbb346039ae36ca5e/SFT"
)
VI = {
    "ultra": "final_sft/ultradata_sft.jsonl",
    "wild": "final_sft/wildchat_sft.jsonl",
    "books": "final_clean_data/filtered_books_only_v1/accepted*.jsonl",
    "persona": "persona_vi/dialogues_v1/accepted*.jsonl",
    "fc": "final_clean_data/final_sft_data/fc/train_tools_*_sharegpt.jsonl",
}
# Relative assistant-token budgets. Cap scarce sources at one pass.
DIRECT = {
    "smoltalk_smollm3_smol_magpie_ultra_no_think": 35,
    "OpenHermes_2.5_no_think": 20,
    "OpenThoughts3_1.2M_no_think_no_think": 10,
    "Mixture_of_Thoughts_science_no_think": 5,
    "smoltalk_smollm3_systemchats_30k_no_think": 6,
    "tulu_3_sft_personas_instruction_following_no_think": 4,
    "smoltalk_smollm3_smol_summarize_no_think": 5,
    "smoltalk_smollm3_smol_rewrite_no_think": 4,
    "smoltalk_smollm3_explore_instruct_rewriting_no_think": 1,
    "table_gpt_no_think": 5,
    "xlam_traces_no_think": 1.5,
    "hermes_function_calling_v1_no_think": 0.5,
    "smoltalk_smollm3_everyday_conversations_no_think": 3,
}
OT = "OpenThoughts3_1.2M_think"
THINK = {
    OT: 50,
    "multi_turn_reasoning_if_think": 25,
    "smoltalk_systemchats_Qwen3_32B_think": 12,
    "table_gpt_Qwen3_32B_think": 7,
    "smoltalk_everyday_convs_reasoning_Qwen3_32B_think": 2,
    "s1k_1.1_think": 4,
}
CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
PARAM = re.compile(r"<parameter=([^>]+)>(.*?)</parameter>", re.DOTALL)
CONTROL = re.compile(r"<(?:bos|eos|pad|\|turn|turn\||\|think\|)>")
ENGLISH = re.compile(
    r"\b(?:a|an|the|you|is|it|do|can|to|of|in|how|why|what|who|"
    r"write|for|with|on|at|give|find|explain|and|this|please|are|my|i)\b",
    re.IGNORECASE,
)


def compact(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def literal(text):
    try:
        return json.loads(text)
    except ValueError:
        return ast.literal_eval(text)


def xlam_schema(fields):
    """xLAM stores a bare mapping of parameter names to Python annotations."""
    aliases = {
        "str": "string",
        "int": "integer",
        "float": "number",
        "bool": "boolean",
        "list": "array",
        "tuple": "array",
        "set": "array",
        "dict": "object",
    }
    props, required = {}, []
    for name, field in fields.items():
        annotation = field.get("type", "").lower()
        kind = aliases.get(re.split(r"[\[,]", annotation)[0])
        if not kind:
            raise ValueError("unsupported_annotation")
        props[name] = {**field, "type": kind}
        if "optional" not in annotation and "default" not in field:
            required.append(name)
    return {"type": "object", "properties": props, "required": required}


def schemas(row, kw, src):
    tools = row.get("tools") or []
    if kw.get("xml_tools"):
        raw = "\n".join(kw["xml_tools"])
        # Hermes sometimes includes prose and an example call outside the schema.
        tools = literal(raw.rsplit("<tools>", 1)[-1].split("</tools>")[0].strip())
    if not isinstance(tools, list):
        raise TypeError("schema")
    index = {}
    for t in tools:
        f = t["function"]
        name = f["name"]
        if not isinstance(name, str) or not name.strip() or name in index:
            raise ValueError("duplicate_or_empty_name")
        if src.startswith("xlam"):
            f["parameters"] = xlam_schema(f.get("parameters") or {})
        index[name] = f.get("parameters") or {}
    return tools, index


def normalize_call(match, index):
    raw = match[1].strip()
    xml = re.fullmatch(r"<function=([^>]+)>(.*?)</function>", raw, re.DOTALL)
    if xml:
        name, body = xml.groups()
        pairs = PARAM.findall(body)
        args = {k: v.strip("\n") for k, v in pairs}
        if PARAM.sub("", body).strip() or len(args) != len(pairs):
            raise ValueError("bad_parameters")
    else:
        obj = literal(raw.removeprefix(r"\n").removesuffix(r"\n").strip())
        name, args = obj["name"], obj["arguments"]
    if name not in index:
        raise ValueError("unknown_tool")
    spec = index[name]
    props = spec.get("properties") or {}
    if (
        not isinstance(args, dict)
        or set(args) - props.keys()
        or set(spec.get("required") or []) - args.keys()
    ):
        raise ValueError("argument_keys")
    for key, val in args.items():
        kind = props[key].get("type")
        if isinstance(val, str) and kind in ("integer", "number", "array", "object", "boolean"):
            args[key] = json.loads(val)
        actual = {
            int: "integer",
            float: "number",
            str: "string",
            bool: "boolean",
            dict: "object",
            list: "array",
            type(None): "null",
        }.get(type(args[key]))
        if isinstance(kind, str) and actual != kind and (kind, actual) != ("number", "integer"):
            raise ValueError("argument_type")
    return "<tool_call>\n" + compact({"name": name, "arguments": args}) + "\n</tool_call>"


def convert(row, src):
    kw = row.get("chat_template_kwargs") or {}
    think = src in THINK
    if bool(kw.get("enable_thinking")) != think or kw.get("python_tools"):
        raise ValueError("unexpected_template")
    tools, index = schemas(row, kw, src)
    if src.startswith(("fc", "xlam", "hermes")) and not tools:
        raise ValueError("missing_tools")
    system = [kw.get("custom_instructions") or ""]
    turns = []
    prev = None
    for msg in row["messages"]:
        role, text = msg["role"], msg["content"]
        if not text.strip() or CONTROL.search(text):
            raise ValueError("empty_or_control")
        if role == "system" and not turns:
            system.append(text)
            continue
        if (
            role
            not in {
                None: ("user",),
                "user": ("assistant",),
                "assistant": ("user", "tool"),
                "tool": ("assistant", "tool"),
            }[prev]
        ):
            raise ValueError("role_order")
        if role == "tool" and prev == "assistant" and "<tool_call>" not in turns[-1]["content"]:
            raise ValueError("orphan_tool")
        if role == "assistant":
            if text.strip() == "assistant_followup":
                raise ValueError("placeholder")
            if think:
                reasoning, sep, answer = text.strip().partition("</think>")
                if (
                    not sep
                    or not reasoning.startswith("<think>")
                    or not reasoning[7:].strip()
                    or not answer.strip()
                    or text.count("<think>") != 1
                    or text.count("</think>") != 1
                ):
                    raise ValueError("incomplete_reasoning")
            elif "<think>" in text or "</think>" in text:
                raise ValueError("unexpected_reasoning")
            if "<tool_call>" in text or "</tool_call>" in text:
                if not tools or text.count("<tool_call>") != text.count("</tool_call>"):
                    raise ValueError("bad_call")
                text = CALL.sub(lambda m: normalize_call(m, index), text)
        turns.append({"role": role, "content": text})
        prev = role
    if prev != "assistant":
        raise ValueError("unfinished")
    if src not in VI:
        # English-oriented subsets only. Check prompt + final answer, never reasoning or schemas.
        sample = turns[0]["content"][:2000] + " " + turns[-1]["content"].split("</think>")[-1][:1000]
        letters = [c for c in sample if c.isalpha()]
        if not ENGLISH.search(sample) or sum(c.isascii() for c in letters) < 0.8 * len(letters):
            raise ValueError("language_hint")
    if tools:
        system.append(
            "Use only the supplied functions. For each call emit <tool_call> followed by "
            'a JSON object with "name" and "arguments", then </tool_call>.\n'
            "<tools>\n" + compact(tools) + "\n</tools>"
        )
    if think:
        system.insert(0, "<|think|>")
    if any(system):
        turns.insert(0, {"role": "system", "content": "\n\n".join(filter(None, system))})
    return turns


def render(turns, tok):
    """Project template. Only assistant content and its terminating turn token incur loss."""
    ids = [tok.token_to_id("<bos>")]
    mask = bytearray([0])
    for msg in turns:
        role = msg["role"]
        prefix = "<|turn>" + ("model" if role == "assistant" else role) + "\n"
        for part, train in (
            (prefix, False),
            (msg["content"] + "<turn|>", role == "assistant"),
            ("\n", False),
        ):
            tokens = tok.encode(part, add_special_tokens=False).ids
            ids.extend(tokens)
            mask.extend(bytes([train]) * len(tokens))
    return ids, mask


def duration(seconds):
    if seconds is None:
        return "estimating"
    minutes, seconds = divmod(max(0, round(seconds)), 60)
    return f"{minutes // 60:02}:{minutes % 60:02}:{seconds:02}"


def init_progress(counters):
    global progress
    progress = counters


def records(path, src, preview, rng):
    if src in VI:
        size = path.stat().st_size
        with path.open("rb") as f:
            for i, line in enumerate(f):
                if preview and i >= 100:
                    break
                row = json.loads(line)
                yield row, (i + 1) / 100 if preview else f.tell() / size
    else:
        parquet = pq.ParquetFile(path)
        total = parquet.metadata.num_rows
        offset = 0
        for batch in parquet.iter_batches(128, use_threads=False):
            size = len(batch)
            if src == OT:
                # Sample across all shards before tokenization. Most of this pool is redundant.
                take = rng.sample(range(len(batch)), min(len(batch), 4 if preview else 10))
                batch = batch.take(pa.array(take))
            for i, row in enumerate(batch.to_pylist(), 1):
                fraction = i / len(batch)
                yield row, fraction if preview else (offset + size * fraction) / total
            offset += size
            if preview:
                break


# High bit stores the mask in the temporary spool. All offsets are in tokens.
INDEX = np.dtype(
    [("file", "i4"), ("start", "i8"), ("length", "i4"), ("loss", "i4"), ("group", "u8"), ("digest", "S16")]
)
FLAG = 1 << 31


def stage(job):
    file_id, src, path, args, tmp = job
    slot = 4 * file_id
    progress[slot] = time.monotonic()
    tok = Tokenizer.from_file(str(args.tokenizer))
    tok.no_padding()
    tok.no_truncation()
    rng = random.Random(args.seed + file_id)
    stats = Counter()
    examples = {}
    index = []
    with (tmp / f"{file_id}.bin").open("wb") as f:
        for row, fraction in records(path, src, args.preview, rng):
            if stats["read"] % 32 == 0:
                progress[slot + 1 : slot + 4] = [fraction, stats["read"], stats["valid"]]
            stats["read"] += 1
            try:
                turns = convert(row, src)
            except (ValueError, TypeError, KeyError, AttributeError, SyntaxError, RecursionError) as e:
                reason = str(e) if type(e) is ValueError and re.fullmatch("[a-z_]+", str(e)) else "parse"
                stats["drop_" + reason] += 1
                continue
            ids, mask = render(turns, tok)
            if len(ids) > args.length + 1:
                stats["drop_long"] += 1
                continue
            group = row.get("meta", {}).get("doc_id") if src == "books" else None
            key = (
                int.from_bytes(hashlib.blake2b(str(group).encode(), digest_size=8).digest(), "big")
                if group is not None
                else rng.getrandbits(64)
            )
            data = np.asarray(ids, dtype=np.uint32)
            data[np.frombuffer(mask, dtype=np.uint8).astype(bool)] |= FLAG
            digest = hashlib.blake2b(data, digest_size=16).digest()
            index.append((file_id, f.tell() // 4, len(ids), sum(mask), key, digest))
            f.write(data.tobytes())
            stats["valid"] += 1
            if args.preview:
                calls = sum(m["content"].count("<tool_call>") for m in turns if m["role"] == "assistant")
                kind = "result" if any(m["role"] == "tool" for m in turns) else str(min(calls, 2))
                examples.setdefault(kind, {"source": src, "messages": turns, "assistant_tokens": sum(mask)})
    np.save(tmp / f"{file_id}.npy", np.array(index, dtype=INDEX))
    if examples:
        (tmp / f"{file_id}.jsonl").write_text("".join(compact(x) + "\n" for x in examples.values()))
    progress[slot + 1 : slot + 4] = [1, stats["read"], stats["valid"]]
    return stats


def stage_status(jobs, counters, pending, start, weights):
    now = time.monotonic()
    elapsed = max(now - start, 1e-6)
    snapshot = np.frombuffer(counters, dtype=np.float64).reshape(-1, 4).copy()
    started, fraction, reads, valid = snapshot.T
    done = float(weights @ fraction / weights.sum())
    # Byte-weighted input work plus a lower bound from the slowest active file.
    # A single large JSONL file can outlive all other workers.
    eta = elapsed * (1 - done) / done if done else None
    active = np.flatnonzero((started > 0) & (fraction < 1))
    names = Counter(jobs[i][1] for i in active)
    for i in active:
        if reads[i] >= 128 and fraction[i] > 0:
            eta = max(eta or 0, (now - started[i]) * (1 - fraction[i]) / fraction[i])
    sources = ", ".join(f"{name} x{n}" for name, n in names.items())
    print(
        f"[1/3 tokenize] ~{done:.1%} | {len(jobs) - len(pending)}/{len(jobs)} files | "
        f"{int(reads.sum()):,} rows | {int(valid.sum()):,} valid | {reads.sum() / elapsed:,.0f} rows/s | "
        f"elapsed {duration(elapsed)} | stage ETA {duration(eta)} | active {sources or '-'}",
        flush=True,
    )


def allocate(weights, capacities, target):
    """Redistribute shortages proportionally without repeating conversations."""
    if sum(capacities.values()) < target:
        raise ValueError(f"Insufficient eligible tokens ({sum(capacities.values())} < {target})")
    left = dict(weights)
    budgets = {}
    while left:
        scale = target / sum(left.values())
        capped = [s for s in left if capacities[s] <= scale * left[s]]
        if not capped:
            budgets.update({s: round(scale * w) for s, w in left.items()})
            break
        for s in capped:
            budgets[s] = capacities[s]
            target -= capacities[s]
            del left[s]
    return budgets


def choose(pool, weights, target, rng):
    caps = {s: int(pool[s]["loss"].sum()) for s in weights}
    budgets = allocate(weights, caps, target)
    # Fit whole conversations. Reserve unselected rows for filling residual budget.
    selected, leftovers = [], []
    remaining = target
    for src, budget in budgets.items():
        rows = pool[src]
        rng.shuffle(rows)
        n = int(np.searchsorted(np.cumsum(rows["loss"]), min(budget, remaining), side="right"))
        selected.append(rows[:n])
        leftovers.append(rows[n:])
        remaining -= int(rows[:n]["loss"].sum())
    extra = np.concatenate(leftovers)
    rng.shuffle(extra)
    for i, loss in enumerate(extra["loss"]):
        if remaining <= 0:
            break
        if loss <= remaining:
            selected.append(extra[i : i + 1])
            remaining -= int(loss)
    return np.concatenate(selected)


def pack(rows, files, length, pad, rng=None):
    """Random best fit. Shuffle conversations before placement and blocks before writing."""
    import bisect

    bins, free = [], []
    if rng is None:
        rng = np.random.default_rng(42)
    for i in rng.permutation(len(rows)):
        r = rows[i]
        size, pos = int(r["length"]), int(r["start"])
        idx = bisect.bisect_left(free, (size, -1))
        if idx == len(free):
            slot, space = len(bins), length
            bins.append((np.full(length, pad, dtype=np.uint32), []))
        else:
            space, slot = free.pop(idx)
        data, segs = bins[slot]
        data[length - space : length - space + size] = files[r["file"]][pos : pos + size]
        segs.append(size)
        if space > size:
            bisect.insort(free, (space - size, slot))
    for space, slot in free:
        bins[slot][1].append(space)
    return bins


def write_shard(path, blocks):
    words = np.stack([b[0] for b in blocks])
    offsets = pa.array(np.arange(len(blocks) + 1, dtype=np.int32) * words.shape[1])
    table = pa.table(
        {
            "input_ids": pa.ListArray.from_arrays(
                offsets, pa.array((words.ravel() & (FLAG - 1)).astype(np.int32))
            ),
            "loss_mask": pa.ListArray.from_arrays(
                offsets, pa.array((words.ravel() >> 31).astype(np.uint8))
            ),
            "seq_lens": pa.array([b[1] for b in blocks], type=pa.list_(pa.int32())),
        }
    )
    pq.write_table(table, path, compression="zstd", row_group_size=16)
    return int((words >> 31).sum())


def run(args, tmp):
    start = time.monotonic()
    print(
        f"[prepare] job={os.getenv('SLURM_JOB_ID', '-')} host={os.uname().nodename} "
        f"workers={args.workers} scratch={tmp} | loading tokenizer and indexing sources",
        flush=True,
    )
    rng = np.random.default_rng(args.seed)
    tok = Tokenizer.from_file(str(args.tokenizer))
    for token in ("<bos>", "<pad>", "<|turn>", "<turn|>", "<|think|>"):
        if tok.token_to_id(token) is None:
            raise ValueError(f"Missing checkpoint token {token}")
    paths = {}
    for src in [*VI, *DIRECT, *THINK]:
        matches = sorted(args.root.glob(VI[src]) if src in VI else args.smol.glob(src + "-*.parquet"))
        if not matches:
            raise FileNotFoundError(src)
        for path in matches:
            paths[path] = src
    jobs = [(i, s, p, args, tmp) for i, (p, s) in enumerate(paths.items())]
    stats = defaultdict(Counter)
    weights = np.array([1 if args.preview else p.stat().st_size for p in paths], dtype=float)
    counters = mp.RawArray("d", len(jobs) * 4)
    print(
        f"[1/3 tokenize] Starting {len(jobs)} files | updates every {args.progress_seconds:g}s", flush=True
    )
    with ProcessPoolExecutor(args.workers, initializer=init_progress, initargs=(counters,)) as executor:
        pending = {
            executor.submit(stage, job): job for job in sorted(jobs, key=lambda j: -j[2].stat().st_size)
        }
        next_log = start + args.progress_seconds
        while pending:
            finished, _ = wait(
                pending, timeout=max(0, next_log - time.monotonic()), return_when=FIRST_COMPLETED
            )
            for future in finished:
                _, src, path, *_ = pending.pop(future)
                try:
                    stats[src].update(future.result())
                except Exception:
                    print(f"[1/3 tokenize] Failed on {path}", flush=True)
                    for other in pending:
                        other.cancel()
                    raise
            if time.monotonic() >= next_log or not pending:
                stage_status(jobs, counters, pending, start, weights)
                next_log = time.monotonic() + args.progress_seconds
    print("[2/3 balance] Deduplicating and selecting by supervised tokens", flush=True)
    pool = defaultdict(list)
    files = {}
    for i, s, *_ in jobs:
        rows = np.load(tmp / f"{i}.npy")
        pool[s].append(rows)
        if len(rows):
            files[i] = np.memmap(tmp / f"{i}.bin", mode="r", dtype=np.uint32)
    seen = set()
    for s, parts in pool.items():
        rows = np.concatenate(parts)
        keep = []
        for d in rows["digest"]:
            keep.append(d not in seen)
            seen.add(d)
        pool[s] = rows[np.asarray(keep, dtype=bool)]
        stats[s]["duplicate"] = len(rows) - len(pool[s])
        if not len(pool[s]):
            raise ValueError(f"No usable examples for {s}: {stats[s]}")
    del seen
    vi = np.concatenate([pool[s] for s in VI])
    target = int(vi["loss"].sum())
    reasoning = round(target * 0.32)
    direct = choose(pool, DIRECT, target - reasoning, rng)
    think = choose(pool, THINK, reasoning, rng)
    all_rows = np.concatenate([vi, direct, think])
    total = int(all_rows["loss"].sum())
    if abs(target / total - 0.5) > 0.001 or abs(int(think["loss"].sum()) / total - 0.16) > 0.001:
        raise ValueError("Cannot reach token mix within 0.1 percentage points")
    counts = np.bincount(all_rows["file"], minlength=len(jobs))
    losses = np.bincount(all_rows["file"], weights=all_rows["loss"], minlength=len(jobs))
    for i, s, *_ in jobs:
        stats[s].update(selected=int(counts[i]), supervised=int(losses[i]))
    num_shards = max(2, int(all_rows["length"].sum()) // ((args.length + 1) * args.blocks))
    shard_ids = all_rows["group"] % num_shards
    order = np.argsort(shard_ids)
    parts = np.split(order, np.cumsum(np.bincount(shard_ids.astype(np.int64)))[:-1])
    print(
        f"[2/3 balance] {len(all_rows):,} rows | VI {target:,} | EN direct {int(direct['loss'].sum()):,} "
        f"| EN thinking {int(think['loss'].sum()):,} supervised tokens",
        flush=True,
    )
    print(f"[3/3 pack] Starting {num_shards} shards", flush=True)
    packing_start = next_log = time.monotonic()
    written = blocks = 0
    for i, part in enumerate(parts):
        if not len(part):
            continue
        bins = pack(all_rows[part], files, args.length + 1, tok.token_to_id("<pad>"), rng)
        rng.shuffle(bins)
        written += write_shard(args.output / f"mix-{i:05}.parquet", bins)
        blocks += len(bins)
        now = time.monotonic()
        if now >= next_log or i + 1 == num_shards:
            elapsed = max(now - packing_start, 1e-6)
            print(
                f"[3/3 pack] {(i + 1) / num_shards:.1%} | {i + 1}/{num_shards} shards | {blocks:,} blocks | "
                f"{written / elapsed:,.0f} supervised tokens/s | elapsed {duration(now - start)} | "
                f"ETA {duration(elapsed * (num_shards - i - 1) / (i + 1))}",
                flush=True,
            )
            next_log = now + args.progress_seconds
    if written != total:
        raise RuntimeError("Packed loss masks do not match selection")
    if args.preview:
        with (args.output / "examples.jsonl").open("w") as out:
            for path in sorted(tmp.glob("*.jsonl")):
                out.write(path.read_text())
    report = {
        "packing": "random_best_fit",
        "rows": len(all_rows),
        "blocks": blocks,
        "supervised": total,
        "vi": target,
        "en_direct": int(direct["loss"].sum()),
        "en_thinking": int(think["loss"].sum()),
        "content_tokens": int(all_rows["length"].sum()),
        "packed_tokens": blocks * (args.length + 1),
    }
    print(report)
    report.update(
        sources=stats,
        inputs=list(map(str, paths)),
        config=vars(args),
        tokenizer_sha256=hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
    )
    (args.output / "mix.json").write_text(json.dumps(report, indent=2, default=str))
    (args.output / "pretokenize_metadata.json").write_text(
        compact({"mode": "sft", "seq_len": args.length + 1, "pad_id": tok.token_to_id("<pad>")})
    )
    print(f"[done] {args.output} | elapsed {duration(time.monotonic() - start)}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--smol", type=Path, default=SMOL)
    ap.add_argument("--tokenizer", type=Path)
    ap.add_argument("--output", type=Path, required=True, help="New directory, never overwritten")
    ap.add_argument("--scratch", type=Path, help="Local temporary disk for tokenized candidates")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--length", type=int, default=32768, help="Trainer max-seq-len")
    ap.add_argument("--blocks", type=int, default=128, help="Approximate blocks per shard")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--preview", action="store_true", help="Small input slices plus converted examples")
    ap.add_argument("--progress-seconds", type=float, default=10, help="Progress log interval in seconds")
    args = ap.parse_args()
    if not 0 < args.progress_seconds < float("inf"):
        ap.error("--progress-seconds must be positive")
    if not args.tokenizer:
        args.tokenizer = (
            args.root
            / "uv_env/nanoqwen35/.cache/nanollm/base_checkpoints/qwen-ma-2b-long-32k-gc2/tokenizer/tokenizer.json"
        )
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    args.output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=args.scratch) as tmp:
        run(args, Path(tmp))


if __name__ == "__main__":
    main()
