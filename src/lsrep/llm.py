"""Any model behind an OpenAI-compatible /chat/completions: Ollama, vLLM, OpenRouter, a provider's own."""
import os
import random
import time
from dataclasses import dataclass, field

from .tokens import count

LOCAL = "http://localhost:11434/v1"                  # Ollama's
RETRY = {408, 409, 425, 429, 500, 502, 503, 504}


CUT = 0.6                                            # tokenizers differ by a fifth or so, never by this much


class ModelError(Exception):
    pass


class Cut(SystemExit):
    """A prompt read only in part gives a plausible, wrong answer: the run stops rather than score it."""


@dataclass
class Model:
    name: str
    url: str = LOCAL
    key_env: str = "OPENAI_API_KEY"                   # the variable's NAME; the key itself is never stored
    extra: dict = field(default_factory=dict)          # more request fields, e.g. {"reasoning": {"effort": "low"}}
    max_tokens: int = 16_000
    tries: int = 6
    timeout: float = 900.0

    def describe(self):
        return dict(name=self.name, url=self.url, extra=self.extra, max_tokens=self.max_tokens, temperature=0)

    def __call__(self, messages):
        """(text, usage). Retries what may pass; anything else, or a reply cut short, is an error with its reason."""
        import httpx
        key = os.environ.get(self.key_env, "")
        body = dict(model=self.name, messages=messages, temperature=0, max_tokens=self.max_tokens, **self.extra)
        why = "no try made"
        for n in range(self.tries):
            if n:
                time.sleep(min(60, 2 ** n) + random.random())
            try:
                r = httpx.post(self.url.rstrip("/") + "/chat/completions", json=body, timeout=self.timeout,
                               headers={"Authorization": f"Bearer {key}"} if key else {})
            except httpx.HTTPError as exc:
                why = f"{type(exc).__name__}: {exc}"
                continue
            if r.status_code != 200:
                why = f"HTTP {r.status_code}: {r.text[:300]}"
                if r.status_code in RETRY:
                    continue
                break
            reply = r.json()
            if not reply.get("choices"):
                why = f"no choices: {str(reply)[:300]}"
                continue
            choice = reply["choices"][0]
            if choice.get("finish_reason") == "length":
                why = f"cut at {self.max_tokens} tokens"
                break
            sent, read = sum(count(m["content"]) for m in messages), (reply.get("usage") or {}).get("prompt_tokens")
            if read and sent > 2_000 and read < CUT * sent:
                raise Cut(f"{self.name} read {read:,} of about {sent:,} prompt tokens: the server cut the prompt without saying so. Give the "
                          "model a longer context window (Ollama: a Modelfile with PARAMETER num_ctx), then run the same command again")
            text = (choice.get("message") or {}).get("content") or ""
            if text.strip():
                return text, reply.get("usage") or {}
            why = "empty reply"
        raise ModelError(f"{self.name}: {why}")
