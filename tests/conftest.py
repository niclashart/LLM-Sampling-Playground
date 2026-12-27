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
    """GPT-2's byte-level scheme without merges: one token per byte."""
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE(vocab={char: i for i, char in enumerate(alphabet)}, merges=[]))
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
