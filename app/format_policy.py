"""Sample ten-word completions from the course GPT with learned boundary biases."""
import re
from pathlib import Path
from secrets import randbits

import torch
from torch import nn

from app.practical_gpt import GPT

WORDS = 10
CHECKPOINT = Path(__file__).resolve().parents[1] / "models" / "practical_gpt_rl.pt"


class FormatPolicy(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        self.vocab = checkpoint["vocab"]
        self.words = sorted(self.vocab, key=self.vocab.get)
        self.base = GPT(30, len(self.words), 256, 8, 512)
        self.base.load_state_dict(checkpoint["model"])
        self.base.requires_grad_(False)
        self.base.eval()
        self.boundary_bias = nn.Parameter(torch.zeros(2, len(self.words)))
        if "boundary_bias" in checkpoint:
            with torch.no_grad():
                self.boundary_bias.copy_(checkpoint["boundary_bias"])

    def encode(self, prompt):
        tokens = re.sub(r"[^a-zA-Z0-9\s]", "", prompt).lower().split()
        if not tokens:
            raise ValueError("Prompt must contain an English letter or digit.")
        return torch.tensor([self.vocab.get(word, 1) for word in tokens[-30:]])

    def sample(self, contexts, rng):
        # Each row is a prompt of the same length. The body uses the frozen GPT.
        actions, log_probs = [], []
        for step in range(WORDS):
            with torch.no_grad():
                logits = self.base.next_logits(contexts[:, -30:])
            if step in (0, WORDS - 1):
                row = 0 if step == 0 else 1
                logits = logits + self.boundary_bias[row]
            logits[:, :2] = -torch.inf  # Exclude the two reserved vocabulary entries.
            logp = logits.log_softmax(dim=-1)
            word = torch.multinomial(logp.detach().exp(), 1, generator=rng)
            if step in (0, WORDS - 1):
                log_probs.append(logp.gather(1, word).squeeze(1))
            actions.append(word)
            contexts = torch.cat((contexts, word), dim=1)
        return torch.cat(actions, dim=1), sum(log_probs)

    def checks(self, words):
        return words[:, 0].eq(self.vocab["he"]), words[:, -1].eq(self.vocab["said"])

    @torch.inference_mode()
    def generate(self, prompt, seed=None):
        seed = randbits(32) if seed is None else seed
        tokens, _ = self.sample(self.encode(prompt)[None], torch.Generator().manual_seed(seed))
        start_ok, end_ok = self.checks(tokens)
        return {"generated_text": " ".join(self.words[i] for i in tokens[0].tolist()),
                "format_match": bool(start_ok.item() and end_ok.item()), "seed": seed}
