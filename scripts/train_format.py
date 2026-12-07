"""Post-train the GPT's boundary adapter with on-policy REINFORCE."""
import argparse
import json
from pathlib import Path

import torch

from app.format_policy import CHECKPOINT, FormatPolicy

TRAIN = [
    "the count of monte cristo", "as soon as he could", "the captain looked at him",
    "the young man was silent", "i do not know why", "the door was opened by",
    "the ship was in port", "she turned to the count", "when they reached the house",
    "it was a long time", "they returned to the island", "he spoke in a whisper",
    "they had seen the letter", "the king gave his word", "a friend from the village",
    "the old man looked up", "i have come to ask", "on arriving at the castle",
    "you are a good friend", "the captain raised his hand", "he came into the room",
    "where did the stranger go", "in the middle of town", "before the sun came up",
]
DEVELOPMENT = [
    "tell me about the prisoner", "what did the sailor see", "the judge",
    "at the harbor after sunset", "who carried the letter", "the visitor knocked twice",
    "describe the scene", "what happened to the young captain",
    "the woman opened the window", "why did the count return", "during the evening meal",
    "on the island",
]
# Reserved for the final comparison after selecting the training budget.
HOLDOUT = [
    "tell us what happened in paris", "the traveler", "at the prison gate",
    "the messenger arrived at dawn", "how did the voyage begin", "inside the dark cell",
    "the captain read the note", "far away from the city",
    "what did the stranger want", "a storm approached", "under the stone bridge",
    "when the trial was over",
]
TRAIN_STEPS = 600
METRICS = Path(__file__).resolve().parents[1] / "docs" / "format_evaluation.json"


@torch.inference_mode()
def evaluate(policy, prompts):
    totals = [0, 0, 0]
    examples = []
    for idx, prompt in enumerate(prompts):
        rng = torch.Generator().manual_seed(9100 + idx)
        actions, _ = policy.sample(policy.encode(prompt).repeat(32, 1), rng)
        begin, end = policy.checks(actions)
        for i, ok in enumerate((begin, end, begin & end)):
            totals[i] += ok.sum().item()
        examples.append({"prompt": prompt, "first_draw": " ".join(policy.words[i] for i in actions[0].tolist())})
    return dict(zip(("start_correct", "end_correct", "both_correct"), totals),
                completions=32 * len(prompts), examples=examples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    checkpoint = torch.load(args.baseline, map_location="cpu", weights_only=True)
    policy = FormatPolicy(checkpoint)
    before = evaluate(policy, HOLDOUT)
    rng = torch.Generator().manual_seed(5560)
    opt = torch.optim.Adam([policy.boundary_bias], lr=0.16)
    prompts = torch.stack([policy.encode(p) for p in TRAIN])
    group = 16
    for step in range(TRAIN_STEPS):
        batch = prompts[torch.randint(len(prompts), (4,), generator=rng)].repeat_interleave(group, dim=0)
        words, logp = policy.sample(batch, rng)
        begin, end = policy.checks(words)
        reward = (begin.float() + end.float()).reshape(-1, group)
        # Other independent draws for the same prompt estimate its expected reward.
        baseline = (reward.sum(1, keepdim=True) - reward) / (group - 1)
        loss = -((reward - baseline).flatten() * logp).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % 20 == 0:
            print(step + 1, reward.mean().item(), flush=True)
    after = evaluate(policy, HOLDOUT)
    checkpoint["boundary_bias"] = policy.boundary_bias.detach()
    torch.save(checkpoint, CHECKPOINT)
    metrics = {"pretraining": checkpoint["pretraining"], "rl_steps": TRAIN_STEPS, "rollouts_per_step": 64,
               "reward": "one point per correct boundary", "train_prompts": TRAIN,
               "development_prompts": DEVELOPMENT, "held_out_prompts": HOLDOUT, "before": before, "after": after}
    METRICS.write_text(json.dumps(metrics, indent=2) + "\n")
    print("Both boundaries:", before["both_correct"], "->", after["both_correct"], "/", after["completions"])


if __name__ == "__main__":
    main()
