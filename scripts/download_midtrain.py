"""Sample public Hugging Face files via HTTP ranges. No raw dataset cache."""
import argparse
import hashlib
import io
import json
import os
import random
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import requests

MIB = 1 << 20
# repo, file prefix, relative byte budget, number of independent samples
SOURCES = {
    "math": ("nvidia/OpenMathReasoning", "data/cot-", 24, 24),
    "synthetic": ("PrimeIntellect/SYNTHETIC-1", "data/train-", 36, 48),
    "mcq": ("nvidia/Nemotron-Science-v1", "data/MCQ.jsonl", 8, 12),
    "rqa": ("nvidia/Nemotron-Science-v1", "data/RQA.jsonl", 5, 10),
    "interactive": ("nvidia/Nemotron-Agentic-v1", "data/interactive_agent.jsonl", 4, 8),
    "tools": ("nvidia/Nemotron-Agentic-v1", "data/tool_calling.jsonl", 11, 16),
    "hotpot": ("hotpotqa/hotpot_qa", "distractor/train-", 12, 2),
}
COLUMNS = {
    "math": ["problem", "generated_solution", "expected_answer"],
    "synthetic": ["hf_dataset_name", "source", "prompt", "llm_response", "score"],
    "hotpot": ["question", "context", "supporting_facts", "answer"],
}
local = threading.local()


def fetch(url, span=None):
    if not hasattr(local, "session"):
        local.session = requests.Session()
        if os.getenv("HF_TOKEN"):
            local.session.headers["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    headers = {"Range": "bytes=" + span, "Accept-Encoding": "identity"} if span else {}
    for attempt in range(5):
        try:
            with local.session.get(url, headers=headers, timeout=(15, 90), stream=True) as r:
                r.raise_for_status()
                if not span:
                    return r.json()
                if r.status_code != 206:
                    raise RuntimeError(f"Refusing non-range download of {url}")
                bounds, size = r.headers["Content-Range"].split("/")
                start, end = map(int, bounds.split()[1].split("-"))
                data = r.content
                if len(data) != end-start+1 or (not span.startswith("-") and
                                               start != int(span.split("-")[0])):
                    raise requests.RequestException("Invalid byte range")
                return data, int(size)
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


class Remote(io.RawIOBase):
    """Seekable Parquet input with a cached footer."""
    def __init__(self, url):
        self.url = url
        self.tail, self.size = fetch(url, "-65536")
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        return self.pos

    def read(self, n=-1):
        start = self.pos
        end = self.size if n < 0 else min(self.size, start+n)
        if end <= start:
            return b""
        if start >= self.size-len(self.tail):
            data = self.tail[start-self.size:][:end-start]
        else:
            data, _ = fetch(self.url, f"{start}-{end-1}")
        self.pos += len(data)
        return data


def rows(name, url, index, count, rng, limit):
    if name in COLUMNS:
        with pq.ParquetFile(Remote(url), pre_buffer=True) as pf:
            groups = list(range(pf.num_row_groups))
            rng.shuffle(groups)
            # Limit transfer even if very few examples qualify.
            for group in groups[:max(1, len(groups)//2)]:
                table = pf.read_row_group(group, columns=COLUMNS[name], use_threads=False)
                batch = table.to_pylist()
                rng.shuffle(batch)
                yield from batch
    else:
        _, size = fetch(url, "0-0")
        lo, hi = size*index//count, size*(index+1)//count
        length = min((hi-lo)//2, limit*2 + 131072)
        start = rng.randint(lo, hi-length)
        for offset in range(start, start+length, 8*MIB):
            end = min(start+length, offset+8*MIB)
            data, _ = fetch(url, f"{offset}-{end-1}")
            # Discard incomplete boundary lines, including ones spanning ranges.
            for line in data.split(b"\n")[1:-1]:
                if line.strip():
                    yield json.loads(line)


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def render(name, d):
    if name == "math":
        if not d["expected_answer"]:
            return
        question, answer = d["problem"], d["generated_solution"]
    elif name == "synthetic":
        if d["score"] != 1 or d["source"] == "gsm8k":
            return
        question, answer = d["prompt"], d["llm_response"]
    elif name == "hotpot":
        ctx, facts = d["context"], d["supporting_facts"]
        docs = dict(zip(ctx["title"], ctx["sentences"]))
        evidence = [docs[t][i] for t, i in zip(facts["title"], facts["sent_id"])
                    if t in docs and 0 <= i < len(docs[t])]
        if not evidence or len(evidence) != len(facts["title"]):
            return
        context = "\n\n".join(t+"\n"+" ".join(s) for t, s in docs.items())
        return d["question"], f"{context}\n\nQuestion: {d['question']}\nEvidence: {' '.join(evidence)}\nAnswer: {d['answer']}"
    else:
        parts = []
        if d.get("tools"):
            parts.append("Tools: " + compact(d["tools"]))
        messages = d["messages"]
        if not messages or messages[-1]["role"] != "assistant":
            return
        for m in messages:
            body = m.get("content") or ""
            if not isinstance(body, str):
                body = compact(body)
            if m.get("reasoning_content"):
                body = "<think>\n" + m["reasoning_content"] + "\n</think>\n" + body
            if m.get("tool_calls"):
                body += "\nTool calls: " + compact(m["tool_calls"])
            if m.get("tool_call_id"):
                body = str(m["tool_call_id"]) + ": " + body
            if body.strip():
                parts.append(m["role"].capitalize()+": "+body.strip())
        text = "\n\n".join(parts)
        return text, text
    if question and answer:
        return question, f"Problem: {question}\n\nSolution: {answer}"


def sample(job):
    name, index, count, url, limit, out, seed, max_chars = job
    path = out / f"{name}-{index:03}.jsonl"
    meta = path.with_suffix(".stats")
    if path.exists() and meta.exists():
        return json.loads(meta.read_text())
    rng = random.Random(f"{seed}-{name}-{index}")
    seen, sizes = set(), Counter()
    families = Counter()
    written = 0
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        for row in rows(name, url, index, count, rng, limit):
            result = render(name, row)
            if not result:
                continue
            key, text = result
            if not text.strip() or len(text) > max_chars:
                continue
            digest = hashlib.blake2b(key.encode(), digest_size=16).digest()
            if digest in seen:
                continue
            line = (compact({"text": text}) + "\n").encode()
            if name == "synthetic":
                family = row["hf_dataset_name"] or "unknown"
                # Leave space for code and science even when math dominates.
                cap = 0.20 if "math" in family.lower() else 0.55
                if families[family] + len(line) > limit * cap:
                    continue
                families[family] += len(line)
            if written + len(line) > limit:
                break
            seen.add(digest)
            f.write(line)
            written += len(line)
            sizes[row.get("source") or name] += len(line)
    stats = dict(name=name, rows=len(seen), bytes=written, sources=dict(sizes), families=dict(families))
    meta.write_text(json.dumps(stats))
    if written:
        tmp.replace(path)
    else:
        tmp.unlink()
    print(path.name, len(seen), "records", written//1024, "KiB", flush=True)
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mib", type=int, default=4096, help="maximum combined JSONL size in MiB")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-chars", type=int, default=24000)
    p.add_argument("--smoke", action="store_true", help="one small sample per source")
    args = p.parse_args()
    if min(args.workers, args.mib, args.max_chars) <= 0:
        p.error("numeric limits must be positive")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    config = dict(mib=args.mib, seed=args.seed, max_chars=args.max_chars, smoke=args.smoke)
    manifest = out / "manifest.json"
    if manifest.exists():
        plan = json.loads(manifest.read_text())
        if config != plan["config"]:
            p.error("settings changed, choose a new --out")
        repos = plan["repos"]
    else:
        if any(out.iterdir()):
            p.error("choose an empty --out")
        repos = {}
        for repo, *_ in SOURCES.values():
            if repo not in repos:
                info = fetch("https://huggingface.co/api/datasets/"+repo)
                repos[repo] = dict(sha=info["sha"], files=[x["rfilename"] for x in info["siblings"]])
        manifest.write_text(json.dumps(dict(config=config, repos=repos), indent=2))
    jobs = []
    for name, (repo, prefix, weight, maximum) in SOURCES.items():
        files = sorted(x for x in repos[repo]["files"] if x.startswith(prefix))
        if not files:
            raise ValueError(f"No files for {name}")
        random.Random(args.seed).shuffle(files)
        budget = args.mib*MIB*weight//100
        count = 1 if args.smoke else min(maximum, max(1, budget//(2*MIB)))
        limit = min(budget, MIB) if args.smoke else budget//count
        for i in range(count):
            url = f"https://huggingface.co/datasets/{repo}/resolve/{repos[repo]['sha']}/{files[i%len(files)]}"
            jobs.append((name, i, count, url, limit, out, args.seed, args.max_chars))
    random.Random(args.seed).shuffle(jobs)
    totals, sources, families = Counter(), Counter(), Counter()
    with ThreadPoolExecutor(args.workers) as pool:
        for stats in pool.map(sample, jobs):
            totals[stats["name"]] += stats["bytes"]
            sources.update(stats["sources"])
            families.update(stats["families"])
    print("SYNTHETIC-1 bytes by dataset:", dict(families))
    print("Bytes by subset:", dict(totals), "\nBytes by source:", dict(sources))
    if min(totals.values()) == 0:
        raise SystemExit("Empty subset detected. Inspect stats before tokenizing.")
    (out/"complete.json").write_text(json.dumps(dict(totals=totals, sources=sources), indent=2))


if __name__ == "__main__":
    main()
