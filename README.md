# tokenizer ablation (pilot)

Question: **does a Claude-style small tokenizer help or hurt, holding the model fixed?**
Approved by Tim 2026-12-05, on Tim's Modal account, ~$3 target / $5 hard stop.

## design

Three identical ~30M-param GPTs. Same data, same steps, same seed, same compute. The only variable
is the tokenizer.

| arm | tokenizer | vocab |
|---|---|---|
| `bpe16k` | BPE, whitespace pretokenizer | 16,000 |
| `bpe50k` | BPE, same settings | 50,000 |
| `ctok` | Claude v4.7 piece list from [`ctok`](https://github.com/sanderland/ctok) | 15,283 + specials |

Data: 150 MB of FineWeb-Edu (`sample/100BT/000_00000.parquet`), 4 MB held out.

**Metric: validation bits per byte**, not per-token loss. The tokenizers chunk text differently, so
per-token loss is not comparable between arms. Also reported: bytes per token, and the same numbers
normalised by bytes seen rather than by steps.

## gotchas found so far

1. **ctok's `tokenize()` is pure python at ~0.13 MB/s.** A greedy longest-match rebuild of the piece
   list ran 3x faster but produced **1.89x more tokens** than the real encoder: ctok does a
   minimum-cost tiling with boundary markers, which greedy matching cannot reproduce. So the pipeline
   eats the real encoder's cost instead (two workers, ~35 min for 150 MB).
2. **Marker tokens inflate the count.** `⟨bow⟩` and `⟨eow⟩` are sometimes emitted as standalone
   tokens, and words get cut mid-word by the markers: `"the friend is not him. Tim made this box out
   of old modal credits and a bad idea."` is 27 ctok pieces - `fri|end`, `mod|al`, `cred|its`.
3. **Which means arms are not token-for-token equal.** Measured bytes/token on the same corpus:

   | arm | bytes per token |
   |---|---|
   | `bpe16k` | 4.60 |
   | `bpe50k` | 5.36 |
   | `ctok` | 3.02 (49.8M tokens over the same 150 MB) |

   So at a fixed step count the ctok arm reads ~1.5x less *text*. Two comparisons are therefore
   needed, not one: **equal steps** (equal compute, the fair "what does the tokenizer buy you" test)
   and **equal bytes** (equal data, the fair "is the tokenizer itself worse" test). A single number
   here would be misleading.
4. pip installs do not survive a container restart on this box; everything is installed with
   `--target /vol/home/pylibs` and on `PYTHONPATH`.
