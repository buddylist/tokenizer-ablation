#!/usr/bin/env python3
"""Encode train.txt / val.txt with a saved tokenizer into .npy uint16 ids.

The ctok arm does not come from here (see tokenize_ctok.py); this is for the two BPE baselines.
"""
import argparse, os
import numpy as np
from tokenizers import Tokenizer


def encode_file(path, tok_path, out):
    tok = Tokenizer.from_file(tok_path)
    docs = [d for d in open(path).read().split("\n\n") if d]
    ids, nbytes = [], 0
    for d in docs:
        enc = tok.encode(d, add_special_tokens=False)
        ids.extend(enc.ids)
        ids.append(tok.token_to_id("<|endoftext|>"))
        nbytes += len(d.encode()) + 2
    arr = np.asarray(ids, dtype=np.uint16)
    np.save(out, arr)
    tpb = nbytes / len(ids)
    print(f"{path} -> {out}: {len(ids)} tokens, {nbytes/1e6:.1f} MB, {tpb:.3f} bytes/token")
    return tpb


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", required=True)
    ap.add_argument("--src", default="/vol/home/tok/train.txt")
    ap.add_argument("--val", default="/vol/home/tok/val.txt")
    ap.add_argument("--outdir", default="/vol/home/tok")
    a = ap.parse_args()
    name = os.path.basename(a.tok).replace(".json", "")
    encode_file(a.src, a.tok, os.path.join(a.outdir, f"train_{name}.npy"))
    encode_file(a.val, a.tok, os.path.join(a.outdir, f"val_{name}.npy"))
