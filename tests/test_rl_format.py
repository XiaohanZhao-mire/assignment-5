import torch
from fastapi.testclient import TestClient

from app.main import app
from app.format_policy import CHECKPOINT, FormatPolicy


def test_optimized_next_logits_match_class_forward():
    policy = FormatPolicy(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
    context = policy.encode("the count of monte cristo")[None]
    with torch.inference_mode():
        torch.testing.assert_close(policy.base.next_logits(context), policy.base(context)[0][:, -1],
                                   rtol=1e-4, atol=1e-5)


def test_real_rl_endpoint_and_input_validation():
    with TestClient(app) as client:
        payload = {"prompt": "the young sailor", "seed": 42}
        reply = client.post("/generate/rl", json=payload)
        assert reply.status_code == 200
        result = reply.json()
        assert result == client.post("/generate/rl", json=payload).json()
        words = result["generated_text"].split()
        assert len(words) == 10
        assert result["format_match"] == (words[0] == "he" and words[-1] == "said")
        for prompt in (" ", "?!"):
            assert client.post("/generate/rl", json={"prompt": prompt}).status_code == 422
        assert client.post("/generate/rl", json={"prompt":"hello", "seed":-1}).status_code == 422
