"""Gemma text OPD. The remote server scores student completions as prompt tokens."""

import math
import os
import time
from urllib.parse import urlparse

import requests
import torch


class TurnStops:
    """Only nanoVLLM sees the extra end-of-turn stop, not the saved tokenizer."""

    def __init__(self, tokenizer):
        self.ids = tokenizer.get_eos_token_ids() | {tokenizer.token_to_id("<turn|>")}
        if None in self.ids:
            raise ValueError("Gemma SFT requires <turn|> and <eos>")

    def get_eos_token_ids(self):
        return self.ids


def conversation(value):
    if isinstance(value, str):
        value = [{"role": "user", "content": value}]
    if not isinstance(value, list) or not value:
        raise ValueError("Expected a nonempty messages list")
    expected = "system" if value[0]["role"] == "system" else "user"
    for msg in value:
        content = msg["content"]
        if (
            msg["role"] != expected
            or not isinstance(content, str)
            or not content.strip()
            or msg.get("tool_calls")
            or any(
                t in content.lower()
                for t in ("<|", "<turn|>", "<tool", "</tool", "<bos>", "<eos>", "<think>", "</think>")
            )
        ):
            raise ValueError("Expected plain chat without tool calls or control tokens")
        expected = "assistant" if expected == "user" else "user"
    if expected != "assistant":
        raise ValueError("OPD prefixes must end at a user turn")
    return value


def student_prompt(tokenizer, text):
    messages = conversation(text)
    ids = [tokenizer.token_to_id("<bos>")]
    for msg in messages:
        role = "model" if msg["role"] == "assistant" else msg["role"]
        for part in (f"<|turn>{role}\n", msg["content"] + "<turn|>", "\n"):
            ids.extend(tokenizer.encode(part))
    ids.extend(tokenizer.encode("<|turn>model\n"))
    return ids


def teacher_prompt(tokenizer, text):
    rendered = tokenizer.apply_chat_template(
        conversation(text),
        tokenize=False,
        enable_thinking=False,
        add_generation_prompt=True,
    )
    return tokenizer.encode(rendered, add_special_tokens=False)


def parse_scores(choices, pairs, vocab):
    """Return (teacher argmax, log p(argmax), log p(sample)) in completion order."""
    if len(choices) != len(pairs):
        raise ValueError("vLLM returned the wrong number of choices")
    results = []
    for index, choice in enumerate(sorted(choices, key=lambda c: c["index"])):
        prompt, answer = pairs[index]
        scores = choice.get("prompt_logprobs")
        if choice["index"] != index or not scores or len(scores) != len(prompt) + len(answer):
            raise ValueError(
                "vLLM prompt_logprobs missing or misaligned. Check token IDs and BOS settings."
            )
        response = []
        for token, row in zip(answer, scores[len(prompt) :], strict=True):
            if not row or str(token) not in row:
                raise ValueError("vLLM omitted the student token from prompt_logprobs")
            logp = {int(k): float(v["logprob"]) for k, v in row.items()}
            if any(k < 0 or k >= vocab or not math.isfinite(v) or v > 1e-5 for k, v in logp.items()):
                raise ValueError("Invalid teacher token ID or log probability")
            if math.fsum(math.exp(v) for v in logp.values()) > 1.001:
                raise ValueError("Reported teacher probabilities exceed one")
            best = max(logp, key=logp.get)
            response.append((best, logp[best], logp[token]))
        results.append(response)
    return results


class VLLMTeacher:
    def __init__(self, url, model, vocab, timeout=120, retries=2):
        self.base = url.rstrip("/").removesuffix("/v1")
        parsed = urlparse(self.base)
        if parsed.scheme not in ("http", "https") or not parsed.netloc or parsed.username or parsed.query:
            raise ValueError("Provide an HTTP(S) endpoint without credentials. Use VLLM_API_KEY for auth.")
        self.model, self.vocab = model, vocab
        self.timeout, self.retries = timeout, retries
        self.session = requests.Session()
        self.session.trust_env = False
        if os.getenv("VLLM_API_KEY"):
            self.session.headers["Authorization"] = "Bearer " + os.environ["VLLM_API_KEY"]

    def post(self, route, body):
        for attempt in range(self.retries + 1):
            try:
                res = self.session.post(
                    self.base + route, json=body, timeout=self.timeout, allow_redirects=False
                )
                if res.status_code == 429 or res.status_code >= 500:
                    res.raise_for_status()
                if res.status_code != 200:
                    raise RuntimeError(f"vLLM {route} returned HTTP {res.status_code}: {res.text[:300]}")
                return res.json()
            except (requests.Timeout, requests.ConnectionError, requests.HTTPError):
                if attempt == self.retries:
                    raise
                time.sleep(2**attempt)

    def verify(self, tokenizer):
        probe = "Xin chào! Gemma 4: 123\n<turn|>"
        expected = tokenizer.encode(probe, add_special_tokens=False)
        result = self.post("/tokenize", {"model": self.model, "prompt": probe, "add_special_tokens": False})
        if result["tokens"] != expected:
            raise ValueError("Served tokenizer differs from the local Gemma tokenizer probe")
        # Check the score contract before spending time on rollouts.
        self.score([(teacher_prompt(tokenizer, "Xin chào!"), expected[:2])], 1)

    def score(self, pairs, batch_size):
        results = []
        for start in range(0, len(pairs), batch_size):
            group = pairs[start : start + batch_size]
            if any(not prompt or not answer for prompt, answer in group):
                raise ValueError("Expected nonempty prompts and student completions")
            body = {
                "model": self.model,
                "prompt": [p + a for p, a in group],
                "add_special_tokens": False,
                "max_tokens": 1,
                "prompt_logprobs": 4,
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": -1,
                "min_p": 0.0,
                "repetition_penalty": 1.0,
            }
            response = self.post("/v1/completions", body)
            results.extend(parse_scores(response["choices"], group, self.vocab))
        return results


def sparse_jsd(logits, ids, scores):
    """V6 partition: winner, sampled token when distinct, and all remaining mass."""
    best, winner_lp, sample_lp = scores.detach().unbind(-1)
    support = torch.stack((best.long(), ids), dim=1)
    student = logits.float().log_softmax(-1).gather(1, support).exp()
    teacher = torch.stack((winner_lp, sample_lp), dim=1).exp()
    same = support[:, 0] == ids

    def buckets(pair):
        unique = torch.stack((pair[:, 0], pair[:, 1].masked_fill(same, 0)), dim=1)
        probs = torch.cat((unique, 1 - unique.sum(1, keepdim=True)), dim=1).clamp_min(1e-8)
        return probs / probs.sum(1, keepdim=True)

    p, q = buckets(student), buckets(teacher)
    log_mix = ((p + q) * 0.5).log()
    return 0.5 * ((p * (p.log() - log_mix)).sum(1) + (q * (q.log() - log_mix)).sum(1))
