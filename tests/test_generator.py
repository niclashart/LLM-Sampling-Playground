import pytest
import torch

from generator import (
    GenerationResult,
    SamplingParams,
    TokenUsage,
    avg_tokens_by_model,
    build_generation_kwargs,
    compare_token_counts,
    comparison_summary_row,
    count_usage,
    extract_token_probabilities,
    generate,
    history_to_csv,
)


class TestGenerate:
    def test_generates_a_continuation_with_the_stand_in_model(self):
        params = SamplingParams(max_new_tokens=5, seed=42)

        result = generate("Hello", params, "gpt2")

        # The stand-in tokenizer is one token per byte, and its model never stops early.
        assert result.usage == TokenUsage(prompt_tokens=5, generated_tokens=5)
        assert len(result.tokens) == len(result.probabilities) == 5
        assert all(0 < p <= 1 for p in result.probabilities)
        assert result.text

    def test_keeps_leading_spaces_and_line_breaks_of_the_continuation(self, model_says):
        length = model_says(" not\n\n  to be.\n")

        result = generate("Life is", SamplingParams(max_new_tokens=length, seed=1), "gpt2")

        assert result.text == " not\n\n  to be.\n"

    def test_keeps_spaces_before_punctuation(self, model_says, stand_in, monkeypatch):
        _, tokenizer = stand_in
        # Some tokenizer configs ask decode() to "tidy up" the text.
        monkeypatch.setattr(tokenizer, "clean_up_tokenization_spaces", True)
        monkeypatch.setattr(
            tokenizer,
            "clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output",
            True,
            raising=False,
        )
        length = model_says(" yes , no .")

        result = generate("Life is", SamplingParams(max_new_tokens=length, seed=1), "gpt2")

        assert result.text == " yes , no ."


    def test_tokens_are_readable_text(self, model_says):
        length = model_says(" über café\n")

        result = generate("Life is", SamplingParams(max_new_tokens=length, seed=1), "gpt2")

        assert result.tokens == [" ", "ü", "b", "e", "r", " ", "c", "a", "f", "é", "\n"]


class TestBuildGenerationKwargs:
    def test_sampling_mode_includes_sampling_parameters(self):
        params = SamplingParams(
            do_sample=True,
            temperature=1.3,
            top_k=40,
            top_p=0.7,
            repetition_penalty=1.2,
            max_new_tokens=80,
        )
        kwargs = build_generation_kwargs(params)
        assert kwargs == {
            "do_sample": True,
            "temperature": 1.3,
            "top_k": 40,
            "top_p": 0.7,
            "repetition_penalty": 1.2,
            "max_new_tokens": 80,
            "num_return_sequences": 1,
        }

    def test_greedy_mode_ignores_sampling_parameters(self):
        params = SamplingParams(
            do_sample=False,
            temperature=1.3,
            top_k=40,
            top_p=0.7,
            repetition_penalty=1.2,
            max_new_tokens=80,
        )
        kwargs = build_generation_kwargs(params)
        assert kwargs == {
            "do_sample": False,
            "repetition_penalty": 1.2,
            "max_new_tokens": 80,
            "num_return_sequences": 1,
        }


class TestExtractTokenProbabilities:
    def test_returns_decoded_tokens_and_probabilities(self, stand_in):
        _, tokenizer = stand_in
        token_ids = torch.tensor([tokenizer.encode("Hi")])
        steps = []
        for picked, probability in zip(token_ids[0], [0.7, 0.6]):
            distribution = torch.full((1, len(tokenizer)), (1 - probability) / (len(tokenizer) - 1))
            distribution[0, picked] = probability
            steps.append(torch.log(distribution))

        tokens, probabilities = extract_token_probabilities(tuple(steps), token_ids, tokenizer)

        assert tokens == ["H", "i"]
        assert probabilities == pytest.approx([0.7, 0.6])


class StubTokenizer:
    """Char-level stand-in: one token per character."""

    def encode(self, text, add_special_tokens=True):
        tokens = list(text)
        if add_special_tokens:
            return [0, *tokens]
        return tokens


class TestCountUsage:
    def test_counts_prompt_and_generated_tokens(self):
        usage = count_usage(
            StubTokenizer(), prompt="abc", new_token_ids=torch.tensor([[0, 1]])
        )
        assert usage == TokenUsage(prompt_tokens=4, generated_tokens=2)

    def test_adds_special_tokens_to_prompt_count(self):
        usage = count_usage(
            StubTokenizer(), prompt="ab", new_token_ids=torch.tensor([[0]])
        )
        assert usage == TokenUsage(prompt_tokens=3, generated_tokens=1)


class TestHistoryToCsv:
    def test_renders_history_rows_as_csv(self):
        history = [
            {
                "timestamp": "2026-09-04 12:00:00",
                "model": "gpt2",
                "prompt": 'Say "hi"',
                "output": "hi there",
                "temperature": 1.0,
                "top_k": 50,
                "top_p": 0.9,
                "do_sample": True,
                "prompt_tokens": 3,
                "generated_tokens": 2,
            }
        ]
        csv_text = history_to_csv(history)
        lines = csv_text.strip().splitlines()
        assert lines[0] == (
            "timestamp,model,prompt,output,temperature,top_k,top_p,"
            "do_sample,prompt_tokens,generated_tokens"
        )
        assert lines[1] == (
            '2026-09-04 12:00:00,gpt2,"Say ""hi""",hi there,1.0,50,0.9,'
            "True,3,2"
        )

    def test_empty_history_is_header_only(self):
        assert history_to_csv([]).strip() == (
            "timestamp,model,prompt,output,temperature,top_k,top_p,"
            "do_sample,prompt_tokens,generated_tokens"
        )


class TestCompareTokenCounts:
    def test_encodes_same_prompt_with_every_tokenizer(self):
        class PlainTokenizer(StubTokenizer):
            def encode(self, text, add_special_tokens=True):
                return list(text)

        tokenizers = {
            "special-token-model": StubTokenizer(),
            "plain-char-model": PlainTokenizer(),
        }

        rows = compare_token_counts("abc", tokenizers)
        assert rows == [
            {"model": "special-token-model", "prompt_tokens": 4},
            {"model": "plain-char-model", "prompt_tokens": 3},
        ]


class TestAvgTokensByModel:
    def test_averages_usage_per_model(self):
        history = [
            {"model": "gpt2", "prompt_tokens": 4, "generated_tokens": 10},
            {"model": "gpt2", "prompt_tokens": 4, "generated_tokens": 20},
            {"model": "lfm", "prompt_tokens": 6, "generated_tokens": 30},
        ]
        assert avg_tokens_by_model(history) == {
            "gpt2": {"prompt_tokens": 4.0, "generated_tokens": 15.0, "runs": 2},
            "lfm": {"prompt_tokens": 6.0, "generated_tokens": 30.0, "runs": 1},
        }

    def test_empty_history_is_empty(self):
        assert avg_tokens_by_model([]) == {}


class TestComparisonSummaryRow:
    def _result(self) -> GenerationResult:
        return GenerationResult(
            text="hello",
            tokens=["hello"],
            probabilities=[0.9],
            usage=TokenUsage(prompt_tokens=5, generated_tokens=1),
        )

    def test_summarizes_one_comparison_run(self):
        row = comparison_summary_row("gpt2", self._result(), elapsed_s=2.0, max_new_tokens=60)
        assert row == {
            "model": "gpt2",
            "output": "hello",
            "prompt_tokens": 5,
            "generated_tokens": 1,
            "total_tokens": 6,
            "elapsed_s": 2.0,
            "tokens_per_s": 0.5,
            "hit_max_tokens": False,
        }

    def test_flags_runs_that_reached_the_token_limit(self):
        result = GenerationResult(
            text="a" * 60,
            tokens=["a"] * 60,
            probabilities=[0.9] * 60,
            usage=TokenUsage(prompt_tokens=5, generated_tokens=60),
        )
        row = comparison_summary_row("gpt2", result, elapsed_s=2.0, max_new_tokens=60)
        assert row["hit_max_tokens"] is True
