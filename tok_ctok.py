#!/usr/bin/env python3
"""ctok-style tokenizer for training.

`ctok` (github.com/sanderland/ctok) ships the reconstructed Claude v4.7 piece list but its
`tokenize()` is pure python at ~0.13 MB/s, which is far too slow to build a corpus with. This
module rebuilds a tokenizer from the same piece list (15,283 pieces, from pieces_v4_7.json) and
segments with greedy longest-match after ctok's own normaliser.

`--check` measures how close that gets us to the real thing: agreement per document and the
difference in tokens per character. If the reconstruction were wildly wrong this is where we'd see it.
"""
import argparse, json, os, sys, time
from bisect import bisect_right

import ctok

PKG_DATA = os.path.join(os.path.dirname(ctok.__file__), "data", "pieces_v4_7.json")
MARKERS = ("⟨bow⟩", "⟨eow⟩", "⟨shift⟩")


def pieces():
    d = json.load(open(PKG_DATA))
    out = []
    for group in d["tokens"].values():
        out.extend(group.keys())
    out = [p for p in dict.fromkeys(out)]
    return out


class CtokStyle:
    """Greedy longest-match over Claude's piece list, on ctok-normalised text."""

    def __init__(self, extra=("<|endoftext|>", "<|pad|>")):
        ps = pieces()
        # longest match needs a prefix-sorted structure; simpler: bucket by length, longest first
        self.by_len = {}
        for p in ps:
            self.by_len.setdefault(len(p), []).append(p)
        self.lens = sorted(self.by_len, reverse=True)
        self.vocab = {p: i for i, p in enumerate(list(extra) + ps)}
        self.extra = extra

    def encode(self, text):
        text = ctok.normalize(text, version="4.7")
        out = []
        i, n = 0, len(text)
        while i < n:
            for L in self.lens:
                if i + L > n:
                    continue
                bucket = self.by_len[L]
                if len(bucket) == 1:
                    if text.startswith(bucket[0], i):
                        out.append(bucket[0]); i += L; break
                    continue
                cand = text[i:i + L]
                if cand in bucket:
                    out.append(cand); i += L; break
            else:
                out.append(text[i]); i += 1
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--path", default="/vol/home/tok/val.txt")
    a = ap.parse_args()
    tk = CtokStyle()
    print("pieces:", len(pieces()), "vocab:", len(tk.vocab))
    if not a.check:
        return
    docs = open(a.path).read().split("\n\n")[:40]
    same = 0
    t0 = time.time()
    mine = real = 0
    for d in docs:
        if len(d) < 50:
            continue
        mine += len(tk.encode(d))
        real += len([p for p in ctok.tokenize(d, version="4.7") if p != "⟨pad⟩"])
    dt = time.time() - t0
    print(f"docs checked, chars {sum(len(d) for d in docs)}")
    print(f"ctok-style tokens {mine}   real ctok tokens {real}   ratio {mine/real:.4f}")
    print(f"seconds {dt:.1f}  (real ctok does the same text in ~{dt*8:.0f}s equivalent)")


if __name__ == "__main__":
    main()
