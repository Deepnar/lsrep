"""One ruler for every budget: the Qwen3 tokenizer the paper counted with."""
from functools import lru_cache

TOKENIZER, REVISION = "Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"


@lru_cache(maxsize=1)
def tokenizer():
    from tokenizers import Tokenizer
    made = Tokenizer.from_pretrained(TOKENIZER, revision=REVISION)
    return made.compile() if hasattr(made, "compile") else made          # tokenizers 1.x encodes only once compiled


@lru_cache(maxsize=200_000)
def count(text):
    return len(tokenizer().encode(text, add_special_tokens=False).ids) if text else 0
