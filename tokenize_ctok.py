#!/usr/bin/env python3
"""Tokenise a text file with the REAL ctok v4.7 encoder, into a .npy of uint32 ids.

The first attempt here was a greedy longest-match rebuild of Claude's piece list (tok_ctok.py).
It ran 3x faster but produced 1.89x more tokens than the real encoder on the same text: ctok does
a minimum-cost tiling with boundary markers, and greedy longest-match cannot reproduce that. So
this uses ctok.tokenize() itself and eats the cost - ~0.13 MB/s per core, two workers, which for
a 150 MB corpus is about ten minutes. That is cheap enough to do properly.
"""
import argparse, os, sys
from multiprocessing import Pool

import numpy as np

import ctok


def build_vocab():
    import json
    d = json.load(open(os.path.join(os.path.dirname(ctok.__file__), "data", "pieces_v4_7.json")))
    ps = []
    for g in d["tokens"].values():
        ps.extend(g.keys())
    ps = list(dict.fromkeys(ps))
    extra = ["<|endoftext|>", "<|pad|>"]
    vocab = {p: i for i, p in enumerate(list(extra) + ps)}
    return vocab


VOCAB = build_vocab()


def encode(chunk):
    out = []
    for doc in chunk.split("\n\n"):
        if not doc:
            continue
        out.extend(VOCAB.get(p, 0) for p in ctok.tokenize(doc, version="4.7") if p != "⟨pad⟩")
        out.append(VOCAB["<|endoftext|>"])
    return out


def chunkify(path, size_chars, workers):
    """Split by whole documents into roughly `size_chars` blocks."""
    blocks, cur, n = [], [], 0
    with open(path) as f:
        for doc in f.read().split("\n\n"):
            if not doc:
                continue
            cur.append(doc); n += len(doc) + 2
            if n >= size_chars:
                blocks.append("\n\n".join(cur)); cur, n = [], 0
    if cur:
        blocks.append("\n\n".join(cur))
    return blocks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/vol/home/tok/train.txt")
    ap.add_argument("--out", default="/vol/home/tok/train_ctok.npy")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--block", type=int, default=4_000_000)
    a = ap.parse_args()
    blocks = chunkify(a.src, a.block, a.workers)
    print(f"{len(blocks)} blocks", flush=True)
    with Pool(a.workers) as p:
        parts = []
        for i, ids in enumerate(p.imap_unordered(encode, blocks, chunksize=1)):
            parts.append(np.asarray(ids, dtype=np.uint16))
            if i % 10 == 0:
                print(f"  {i+1}/{len(blocks)} blocks, {sum(len(x) for x in parts)} tokens", flush=True)
    allids = np.concatenate(parts).astype(np.uint16)
    np.save(a.out, allids)
    print("wrote", a.out, allids.shape, allids.dtype)


if __name__ == "__main__":
    main()
