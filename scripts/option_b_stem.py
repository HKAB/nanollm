"""Retain English FineWeb-Edu blocks with multiple distinct STEM terms."""
import sys
from concurrent.futures import ThreadPoolExecutor

from tokenizers import Tokenizer
from option_b_mix import BASE, ROOT, WIDTH, blocks, split, write
import numpy as np

tokenizer = Tokenizer.from_file(sys.argv[2])
terms = """physics energy mass force velocity acceleration momentum gravity magnetic electric electron
atom molecule chemical chemistry reaction atomic oxygen carbon nitrogen ion hydrogen acid molecular
protein enzyme organism bacteria cell cells biology genetic DNA RNA chromosome species ecosystem
evolution neuron brain tissue muscle blood plants animal solar radiation temperature heat pressure
density water gas liquid wave frequency spectrum light optical voltage current circuit resistance
quantum particle nuclear proton equation function theorem proof algebra geometry calculus derivative
integral vector matrix probability distribution statistics statistical variance regression entropy
algorithm complexity array database memory compiler programming variable computer binary
engineering mechanical thermal fluid friction orbit planet astronomy galaxy climate atmosphere
experiment measurement hypothesis scientific laboratory simulation researchers""".split()
lookup = np.zeros(262144, dtype=np.uint8)
for i, term in enumerate(terms, 1):
    for word in (term, " "+term, " "+term.capitalize()):
        ids = tokenizer.encode(word,add_special_tokens=False).ids
        if len(ids)==1:
            lookup[ids[0]] = i
folder = ROOT / "stem"
folder.mkdir()
files = [p for p in split(BASE)[0] if p.name.startswith("sample-10BT.jsonl_")]


def select(p):
    keep = []
    for batch in blocks(p):
        matches = lookup[batch]
        for row,hits in enumerate(matches):
            if np.count_nonzero(hits)>=32 and np.unique(hits[hits>0]).size>=9:
                keep.append(batch[row].astype(np.int32))
        if len(keep)>=2500:
            break
    if keep:
        write(folder/p.name,np.stack(keep[:2500]))
    return min(2500,len(keep))


with ThreadPoolExecutor(5) as pool:
    print(len(files),sum(pool.map(select,files))*WIDTH,flush=True)
