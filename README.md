# Assignment 5 Reinforcement learning for text generation

Xiaohan Zhao

The Module 9 Practical GPT generates a ten-word continuation. Its first word should be `he` and its final word should be `said`. The response contains the model’s sampled words. The API reports whether both boundaries matched on that draw.

The [worked answers](docs/Assignment5_XiaohanZhao.pdf) cover all states, expected returns and the Q-learning update in the assignment. An [editable copy](docs/Assignment5_XiaohanZhao.docx) is also included.

## Run the course API

From the directory containing the Dockerfile, run

```sh
docker build -t assignment5-rl .
docker run --rm -p 8000:8000 assignment5-rl
```

The initial build needs internet access to install the locked dependencies, including the earlier course endpoint’s spaCy model. The GPT checkpoint and vocabulary ship in the image. In another terminal, query the new endpoint

```sh
curl -fsS -X POST http://localhost:8000/generate/rl \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"the young sailor","seed":42}'
```

The following response was recorded using the bundled model.

```json
{
  "generated_text": "he was not to distinguish such a slight lad said",
  "format_match": true,
  "seed": 42
}
```

Supply a seed to repeat a draw on the same runtime. Omit it for a new sample. The request accepts 1–2,000 characters, and the model attends to the last 30 tokens. Earlier course endpoints remain available through [Swagger UI](http://localhost:8000/docs).

## Training

**Class baseline.** The supplied notebook is titled *Module 8 — Practical: Building a GPT from Scratch* and corresponds to the instructor’s Practical GPT clarification. It contains training outputs but no serialized weights. I rebuilt the word-level GPT using the notebook’s embedding, causal attention, Transformer block and output projection. The model has a 30-token context, a 10,000-entry vocabulary, 256-dimensional embeddings, eight heads and a 512-unit feed-forward layer. The training script uses the same chapter-slicing and normalization rules, a 95/5 chronological split and next-token cross-entropy. It samples windows with replacement and trains for 2,000 steps with Adam, batch size 64 and learning rate 0.0003. The mirrored Gutenberg edition yields 254,512 tokens.

**RL objective.** Each rollout samples ten words. At the end it receives one point for the correct first word and one for the correct last word. For each of four sampled training prompts, the policy generates 16 independent rollouts. The advantage is each rollout’s reward minus the mean of its 15 peers. REINFORCE minimizes the negative advantage times the sum of the selected log probabilities. The only trainable parameters are two vocabulary-sized vectors that adjust the original GPT’s first- and last-step logits. During the eight middle steps the GPT samples directly from its pretrained distribution. Every ordinary vocabulary word is eligible at each position. No endpoint inserts, replaces or retries words.

The 24 training prompts and all random seeds are in the [training script](scripts/train_format.py). An initial 160-update run achieved both boundaries on 296/384 development draws. The final run used 600 updates. The final comparison uses 12 separate prompts and paired sampling seeds.

## Evaluation

| Policy | First word correct | Last word correct | Both correct |
| --- | ---: | ---: | ---: |
| Before RL | 9/384 (2.3%) | 3/384 (0.8%) | 0/384 (0.0%) |
| After RL | 384/384 (100.0%) | 384/384 (100.0%) | 384/384 (100.0%) |

The percentages measure the specified format. The base model learned word continuations from a novel and can produce awkward sentences. Full counts and the first sampled completion per prompt are in [format_evaluation.json](docs/format_evaluation.json).

## Reproduce

From the project root, use Python 3.12 and uv. The corpus mirror contains the same public-domain novel used in class.

```sh
uv sync --frozen
curl -fL https://raw.githubusercontent.com/GITenberg/The-Count-of-Monte-Cristo_1184/master/1184-0.txt -o /tmp/monte_cristo.txt
uv run python -m scripts.pretrain_practical /tmp/monte_cristo.txt --out /tmp/practical_base.pt
uv run python -m scripts.train_format /tmp/practical_base.pt
uv run pytest -q
```

The recorded corpus SHA-256 is `4b62dd229cff980172792873a5066a411f820f0a43dc6671e784db01a8edacfb`. To use a live, already-trained class notebook, run the following in its final cell, then run the RL script with that checkpoint.

```python
torch.save({"model": model.cpu().state_dict(), "vocab": vocab,
            "pretraining": {"source": "course notebook"}}, "/tmp/practical_base.pt")
```

With a running deployment, `python3 scripts/smoke_test.py` queries the RL endpoint and earlier course routes over HTTP. The GitHub Actions workflow runs the image build, container tests and HTTP checks on push.
