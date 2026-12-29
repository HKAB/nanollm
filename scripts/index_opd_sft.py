"""Index every user turn in packed SFT, including the validation shards."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer


def fingerprint(ids):
    return hashlib.blake2b(np.asarray(ids, dtype="<i4").tobytes(), digest_size=16).digest()


def user_turns(ids, prefix, end):
    starts = np.flatnonzero(ids == prefix[0])
    starts = starts[starts + len(prefix) < len(ids)]
    for offset, token in enumerate(prefix[1:], 1):
        starts = starts[ids[starts + offset] == token]
    starts += len(prefix)
    ends = np.flatnonzero(ids == end)
    for start, stop in zip(starts, ends[np.searchsorted(ends, starts)], strict=True):
        yield fingerprint(ids[start:stop])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sft", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    prefix = tokenizer.encode("<|turn>user\n", add_special_tokens=False).ids
    end = tokenizer.token_to_id("<turn|>")
    files = sorted(args.sft.glob("mix-*.parquet"))
    if not files or end is None or args.output.exists():
        raise ValueError("Check SFT shards, tokenizer and unused output path")
    partial = args.output.with_suffix(".partial")
    with partial.open("xb") as out:
        for i, path in enumerate(files, 1):
            for batch in pq.ParquetFile(path).iter_batches(64,columns=["input_ids"]):
                values = batch.column(0).flatten().to_numpy()
                out.write(b"".join(user_turns(values, prefix, end)))
            if i % 50 == 0 or i == len(files):
                print(f"SFT {i}/{len(files)} | {out.tell()//16:,} user turns",flush=True)
    partial.rename(args.output)


if __name__ == "__main__":
    main()
