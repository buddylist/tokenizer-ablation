#!/usr/bin/env python3
"""Train the two baseline BPE tokenizers (16k and 50k) on the same fineweb-edu text.

Same corpus, same trainer, same settings for both, so the only difference between them is vocab
size. The ctok arm uses Claude's own reconstructed piece list (see tokenize_ctok.py).
"""
import argparse, json, os

from tokenizers import Tokenizer, normalizers, pre_tokenizers, decoders
from tokenizers.models import BPE


def train(text, vocab_size):
    tok = Tokenizer(BPE())
    tok.normalizer = normalizers.Replace(" ", "")   # ctok's pieces carry no leading spaces either
    from tokenizers.pre_tokenizers import Whitespace
    tok.pre_tokenizer = Whitespace()
    from tokenizers.trainers import BpeTrainer
    tok.decoder = decoders.Sequence(offsets=None) if False else decoders.Replace("##", "")
    tok.train_from_iterator(iter(text.split("\n\n")), BpeTrainer(vocab_size=vocab_size, min_frequency=2,
                                 special_tokens=["<|endoftext|>"], show_progress=False))
    return tok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/vol/home/tok/train.txt")
    ap.add_argument("--out", default="/vol/home/tok")
    ap.add_argument("--sample", type=int, default=8_000_000, help="chars used to train the merges")
    a = ap.parse_args()
    text = open(a.src).read()[:a.sample]
    print(f"training on {len(text)/1e6:.1f}M chars")
    for v in (16_000, 50_000):
        tok = train(text, v)
        path = os.path.join(a.out, f"bpe{v//1000}k.json")
        tok.save(path)
        enc = tok.encode("the friend is not him. Tim made this box out of old modal credits.")
        print(f"  wrote {path} vocab={tok.get_vocab_size()} sample_tokens={len(enc)}")
