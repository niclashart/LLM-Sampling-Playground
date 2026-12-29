"""Stand-in model and tokenizer, so that no test ever downloads anything.

Whatever model name the app or the core asks for, `from_pretrained` hands out
the same tiny GPT-2 built locally. Everything around it (`load_model`, its
cache, `generate`) stays the real code.
"""

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GPT2Config,
    GPT2LMHeadModel,
    PreTrainedTokenizerFast,
)

from generator import load_model, load_tokenizer


def build_stand_in_tokenizer() -> PreTrainedTokenizerFast:
    """GPT-2's byte-level scheme: one token per byte, except for "ü" and "é".

    Those two are merged into one token each, stored like in GPT-2's vocabulary
    as the byte-level spellings "Ã¼" and "Ã©".
    """
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    merges = [("Ã", "¼"), ("Ã", "©")]
    entries = [*alphabet, *("".join(pair) for pair in merges)]
    vocab = {entry: i for i, entry in enumerate(entries)}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<|endoftext|>")


def build_stand_in_model(vocab_size: int) -> GPT2LMHeadModel:
    """An untrained GPT-2 of a few kilobytes with reproducible weights.

    It has no end-of-sequence id, so it always generates `max_new_tokens`.
    """
    config = GPT2Config(
        vocab_size=vocab_size,
        n_positions=1024,
        n_embd=8,
        n_layer=1,
        n_head=1,
        bos_token_id=None,
        eos_token_id=None,
    )
    with torch.random.fork_rng():
        torch.manual_seed(0)
        return GPT2LMHeadModel(config).eval()


@pytest.fixture(scope="session")
def stand_in():
    tokenizer = build_stand_in_tokenizer()
    return build_stand_in_model(len(tokenizer)), tokenizer


@pytest.fixture(autouse=True)
def use_stand_in(monkeypatch, stand_in):
    model, tokenizer = stand_in
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", lambda *args, **kwargs: model)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer)
    load_model.cache_clear()
    load_tokenizer.cache_clear()
    yield
    load_model.cache_clear()
    load_tokenizer.cache_clear()


@pytest.fixture
def model_says(stand_in):
    """Make the stand-in model produce exactly the given continuation."""
    model, tokenizer = stand_in
    hooks = []

    def script(continuation: str) -> int:
        token_ids = tokenizer.encode(continuation, add_special_tokens=False)
        remaining = []

        def force_next_token(module, args, output):
            # One forward pass per generated token; start over for the next generation.
            if not remaining:
                remaining.extend(token_ids)
            logits = torch.zeros_like(output.logits)
            logits[..., remaining.pop(0)] = 100.0
            output.logits = logits
            return output

        hooks.append(model.register_forward_hook(force_next_token))
        return len(token_ids)

    yield script
    for hook in hooks:
        hook.remove()
