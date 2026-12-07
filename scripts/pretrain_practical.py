"""Rebuild the notebook baseline when its in-memory trained weights are unavailable."""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import torch
from app.practical_gpt import GPT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    raw = args.corpus.read_text(encoding="utf-8-sig")
    start, end = raw.find("Chapter 1"), raw.rfind("Chapter 5")
    if start < 0 or end <= start:
        raise ValueError("Expected the chapter headings used by the course notebook")
    words = re.sub(r"[^a-zA-Z0-9\s]", "", raw[start:end]).lower().split()
    vocab = {w: i + 2 for i, (w, _) in enumerate(Counter(words).most_common(9998))}
    vocab.update({"<PAD>": 0, "<UNK>": 1})
    ids = torch.tensor([vocab.get(w, 1) for w in words])
    cut = int(len(ids) * .95)
    train, valid = ids[:cut], ids[cut:]
    offsets = torch.arange(31)
    model = GPT(30, len(vocab), 256, 8, 512)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=0)
    for step in range(1, args.steps + 1):
        batch = train[torch.randint(len(train)-30, (64, 1)) + offsets]
        logits, _ = model(batch[:, :-1])
        loss = criterion(logits.flatten(0, 1), batch[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            print(step, round(loss.item(), 4), flush=True)
    model.eval()
    with torch.no_grad():
        windows = valid[torch.linspace(0, len(valid)-31, 128).long()[:, None] + offsets]
        val_loss = criterion(model(windows[:, :-1])[0].flatten(0, 1), windows[:, 1:].reshape(-1)).item()
    meta = {"steps": args.steps, "seed": 42, "tokens": len(ids), "vocabulary": len(vocab),
            "validation_loss_128_windows": val_loss, "corpus_sha256": hashlib.sha256(args.corpus.read_bytes()).hexdigest()}
    torch.save({"model": model.state_dict(), "vocab": vocab, "pretraining": meta}, args.out)
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
