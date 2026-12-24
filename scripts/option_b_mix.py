"""Build a seed-42, eight-rank Qwen-Ma training directory from packed Gemma blocks."""
import json
import random
import sqlite3
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(sys.argv[1]).resolve()
BASE = ROOT.parent / "vi_en_parquet_rm_leak_gemma4_pretokenized"
PUBLIC = ROOT.parent / "midtrain_public_v1/parquet"
N, WIDTH, SHARDS, BLOCKS = 8, 8192, 50, 2300
ROWS = SHARDS * BLOCKS
rng = random.Random(815)
sources = defaultdict(list)


def split(folder):
    paths = sorted(folder.rglob("*.parquet"))
    random.Random(42).shuffle(paths)
    cutoff = (len(paths)//N-1)*N
    assert cutoff > 0
    return paths[:cutoff], paths[cutoff:]


def db(folder):
    return sqlite3.connect((folder/"chunk_state.db").as_uri()+"?mode=ro", uri=True)


def inspect_file(path):
    meta = pq.read_metadata(path)
    assert meta.schema.column(0).path.startswith("input_ids")
    assert sum(meta.row_group(i).column(0).num_values for i in range(meta.num_row_groups)) == WIDTH*meta.num_rows
    return meta.num_rows


def blocks(path):
    for b in pq.ParquetFile(path).iter_batches(batch_size=512, columns=["input_ids"], use_threads=False):
        col = b.column(0)
        assert col.null_count == 0 and np.all(col.value_lengths().to_numpy() == WIDTH)
        v = col.flatten().to_numpy()
        assert v.min() >= 0 and v.max() < 262144
        yield v.reshape(-1,WIDTH)


def write(path, a):
    vals = pa.array(a.reshape(-1))
    offsets = pa.array(np.arange(len(a)+1,dtype=np.int32)*WIDTH)
    table = pa.table({"input_ids":pa.ListArray.from_arrays(offsets,vals)})
    tmp = path.with_suffix(".tmp")
    pq.write_table(table,tmp,compression="zstd",compression_level=1,row_group_size=256)
    assert inspect_file(tmp)==len(a)
    tmp.replace(path)


def inventory():
    train, val = split(PUBLIC)
    for p in train:
        if p.name.startswith("aggregated"):
            continue
        sources["v1_"+p.name.split("-")[0]].append(p)
    with db(BASE) as conn:
        prefixes = {chunk.rsplit("_part_",1)[0]: Path(filename)
                    for chunk,filename in conn.execute("select chunk_id, filename from chunks")}
    for p in split(BASE)[0]:
        src = prefixes.get(p.name.rsplit("_part_",1)[0])
        if not src:
            continue
        if src.parent.name=="book" and src.stem!="history":
            sources["books"].append(p)
        elif src.stem in {"vi-finewiki-082025","fineweb2_edu_score_5","vietjack","swallow_code","swallow_math"}:
            sources[src.stem].append(p)
    sources["stem_edu"] = sorted((ROOT/"stem").glob("*.parquet"))
    for extra in (ROOT/"extra", ROOT/"code_extra"):
        with db(extra) as conn:
            states = dict(conn.execute("select status,count(*) from chunks group by status"))
            assert set(states)=={"DONE"}, states
        for p in sorted(extra.glob("*.parquet")):
            if not p.name.startswith("aggregated"):
                sources["extra_"+p.name.split(".")[0]].append(p)
    return val


def main():
    val = inventory()
    with ThreadPoolExecutor(12) as pool:
        files = [f for paths in sources.values() for f in paths]
        sizes = dict(zip(files,pool.map(inspect_file,files)))
    available = {k:sum(sizes[p] for p in v)//N for k,v in sources.items()}
    print("Available tokens", {k:v*N*WIDTH for k,v in available.items()},flush=True)
    if "--inventory" in sys.argv:
        return
    counts = {}
    def take(k,n):
        counts[k] = min(n,available.get(k,0))
        return counts[k]
    vi = ROWS*2//5
    take("books",vi//4)
    take("vi-finewiki-082025",vi*15//100)
    take("vietjack",vi//20)
    take("fineweb2_edu_score_5",vi-sum(counts.values()))
    assert sum(counts.values())==vi
    for name in ["v1_synthetic","v1_tools","v1_interactive","v1_mcq","v1_rqa","v1_hotpot","v1_math",
                 "extra_mcq","extra_rqa","extra_code","extra_math"]:
        take(name,ROWS-sum(counts.values()))
    if not all(counts["extra_"+k] for k in ("mcq","rqa","code","math")):
        raise ValueError("Missing supplemental data")
    remaining = ROWS-sum(counts.values())
    take("swallow_code",max(0,min(remaining,15500-counts["extra_code"])))
    take("stem_edu",ROWS-sum(counts.values()))
    take("swallow_math",ROWS-sum(counts.values()))
    assert sum(counts.values())==ROWS
    print("Selected tokens", {k:v*N*WIDTH for k,v in counts.items()},flush=True)
    output = ROOT/"building"
    output.mkdir(exist_ok=True)
    paths = [output/f"mix-{i:04}.parquet" for i in range((SHARDS+1)*N)]
    random.Random(42).shuffle(paths)
    # Keep original v1 validation files out of the training pool.
    for p,v in zip(paths[-N:],val):
        write(p,next(blocks(v)).astype(np.int32))
    # Shuffle whole blocks within domains and give each rank exactly its quota.
    data = np.empty((N,ROWS,WIDTH),dtype=np.int32)
    ledger = {}
    def fill(item):
        name,start,n = item
        local = np.random.default_rng(123+start)
        order = local.permutation(n*N)
        cursor = 0
        selected = []
        for p in sources[name]:
            before = cursor
            for batch in blocks(p):
                idx = order[cursor:cursor+len(batch)]
                data[idx//n,start+idx%n] = batch[:len(idx)]
                cursor += len(idx)
                if cursor==n*N:
                    break
            selected.append([str(p),cursor-before])
            if cursor==n*N:
                break
        assert cursor==n*N
        ledger[name] = selected
        print("Loaded",name,flush=True)
    jobs = []
    start = 0
    for name,n in counts.items():
        if n:
            rng.shuffle(sources[name])
            jobs.append((name,start,n))
            start += n
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fill,jobs))
    orders = [np.random.default_rng(rank).permutation(ROWS) for rank in range(N)]
    def save(i):
        rank,j = divmod(i,SHARDS)
        write(paths[i],data[rank,orders[rank][j*BLOCKS:(j+1)*BLOCKS]])
    with ThreadPoolExecutor(12) as pool:
        list(pool.map(save,range(N*SHARDS)))
    train,held = split(output)
    assert train==paths[:-N] and held==paths[-N:]
    with ThreadPoolExecutor(12) as pool:
        sizes = list(pool.map(inspect_file,train))
    assert sizes == [BLOCKS]*(SHARDS*N)
    manifest = dict(world_size=N,seed=42,train_tokens=N*ROWS*WIDTH,
                    tokens={k:v*N*WIDTH for k,v in counts.items()},source_rows=ledger,
                    validation=[str(p) for p in val[:N]])
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2))
    output.rename(ROOT/"train")
    print("READY",manifest["train_tokens"],flush=True)


if __name__=="__main__":
    main()
