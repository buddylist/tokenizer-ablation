# working notes

- corpus: /vol/home/tok/{train,val}.txt (150 MB / 4 MB) from fineweb-edu sample/100BT shard 0.
  deleting shard.parquet (2.1 GB) once nothing needs another shard.
- tokenizers: bpe16k.json, bpe50k.json (trained on 8 MB of the same corpus).
- encoded: train_bpe16k.npy 32.7M tokens, train_bpe50k.npy 28.1M tokens.
- ctok arm done: train_ctok.npy 49.8M tokens (3.02 bytes/token), val_ctok.npy next.
- next: train.py on Modal (L4), three runs, log val bpb every N steps.
