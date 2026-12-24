"""Supplement the v1 public sample in a fresh directory."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import random
import sys

import orjson
import pyarrow.parquet as pq
from scripts.download_midtrain import Remote, fetch, render, MIB

root = Path(sys.argv[1])
old = root.parent / "midtrain_public_v1/jsonl"
out = root / "jsonl"
out.mkdir(parents=True)
manifest = orjson.loads((old / "manifest.json").read_bytes())
repos = manifest["repos"]
code = "nvidia/OpenCodeReasoning"
info = fetch("https://huggingface.co/api/datasets/" + code)
repos[code] = {"sha": info["sha"], "files": [x["rfilename"] for x in info["siblings"]]}
(root / "sources.json").write_bytes(orjson.dumps(manifest))


def url(repo, path):
    return f"https://huggingface.co/datasets/{repo}/resolve/{repos[repo]['sha']}/{path}"


def read(job):
    name, link, offset = job
    if name in ("mcq", "rqa"):
        end = offset + 32*MIB
        data, _ = fetch(link, f"{max(0,offset-1)}-{end+MIB-1}")
        lines = data.split(b"\n")
        start = 0 if offset == 0 else offset + len(lines.pop(0))
        for line in lines:
            if start >= end:
                break
            start += len(line)+1
            if line.strip():
                result = render(name, orjson.loads(line))
                if result:
                    yield result[1]
        return
    with pq.ParquetFile(Remote(link), pre_buffer=True) as pf:
        cols = ["input","output","split"] if name == "code" else ["problem","expected_answer","generated_solution"]
        for batch in pf.iter_batches(batch_size=512, columns=cols, use_threads=False):
            for d in batch.to_pylist():
                if name == "code":
                    if d["split"] == "train" and d["input"] and d["output"]:
                        yield "Problem: "+d["input"]+"\n\nSolution: "+d["output"]
                elif d["expected_answer"] and d["generated_solution"]:
                    yield render(name,d)[1]


def digest(text):
    return hashlib.blake2b(text.encode(),digest_size=16).digest()


def worker(job):
    path = root / (hashlib.sha256(str(job).encode()).hexdigest()+".tmp")
    try:
        with path.open("wb") as f:
            for text in read(job):
                if 100 <= len(text) <= 27000:
                    f.write(orjson.dumps({"text":text})+b"\n")
        return path
    except Exception as e:
        print("Skipped",job,str(e)[:180],flush=True)


def collect(name, jobs, limit, threads):
    seen = set()
    for p in old.glob(name+"-*.jsonl"):
        for line in p.open("rb"):
            seen.add(digest(orjson.loads(line)["text"]))
    size = 0
    with (out / (name+".jsonl")).open("wb") as f, ThreadPoolExecutor(threads) as pool:
        for i in range(0,len(jobs),threads):
            for path in pool.map(worker,jobs[i:i+threads]):
                if path is None:
                    continue
                with path.open("rb") as src:
                    for line in src:
                        if size >= limit:
                            break
                        key = digest(orjson.loads(line)["text"])
                        if key not in seen:
                            seen.add(key)
                            f.write(line)
                            size += len(line)
                path.unlink()
            print(name,i,size,flush=True)
            if size >= limit:
                break
    if not size:
        raise ValueError(name+" produced no data")


def run(name):
    if name in ("mcq","rqa"):
        link = url("nvidia/Nemotron-Science-v1", "data/"+name.upper()+".jsonl")
        _, size = fetch(link,"0-0")
        collect(name,[(name,link,i) for i in range(0,size,32*MIB)],size,4)
    else:
        repo = code if name == "code" else "nvidia/OpenMathReasoning"
        prefix = "split_0/" if name == "code" else "data/cot-"
        files = sorted(p for p in repos[repo]["files"] if p.startswith(prefix))
        random.Random(manifest["config"]["seed"]).shuffle(files)
        if name == "math":
            files = files[24:44]
        collect(name,[(name,url(repo,p),0) for p in files],
                3400*MIB if name=="code" else 1800*MIB, 6)


with ThreadPoolExecutor(4) as pool:
    list(pool.map(run,["code","math","mcq","rqa"]))
