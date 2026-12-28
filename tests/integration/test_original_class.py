"""Check that edited tokenizers keep the behaviour of their transformers class, and keep their edits when saved."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import transformers
from packaging.version import Version
from transformers import AutoConfig, AutoTokenizer, PreTrainedTokenizerFast

from skeletoken import TokenizerModel
from skeletoken.normalizers import LowercaseNormalizer

_FORCES_REGISTERED_CLASS = Version(transformers.__version__) > Version("5.3.0")


def _source_languages(languages: tuple[str, str]) -> Callable[[Any, str], Any]:
    def call(tokenizer: Any, text: str) -> Any:
        results = []
        for language in languages:
            tokenizer.src_lang = language
            results.append(tokenizer(text)["input_ids"])
        assert results[0] != results[1]
        return results

    return call


def _translation_batch(tokenizer: Any, text: str) -> Any:
    tokenizer.src_lang = "en_XX"
    tokenizer.tgt_lang = "fr_XX"
    return dict(tokenizer(text, text_target=text))


def _whisper_prefix(tokenizer: Any, text: str) -> Any:
    tokenizer.set_prefix_tokens(language="french", task="translate")
    return tokenizer(text)["input_ids"], tokenizer.prefix_tokens


def _whisper_timestamps(tokenizer: Any, text: str) -> Any:
    timestamps = tokenizer.timestamp_ids()
    ids = [timestamps[0], *tokenizer(text, add_special_tokens=False)["input_ids"], timestamps[50]]
    decoded = tokenizer.decode(ids, decode_with_timestamps=True)
    assert "<|1.00|>" in decoded
    return decoded


def _entities(tokenizer: Any, text: str) -> Any:
    encoded = dict(tokenizer(text, entity_spans=[(0, 5)]))
    assert "entity_position_ids" in encoded
    return encoded


def _decode(tokenizer: Any, text: str) -> Any:
    decoded = tokenizer.decode(tokenizer(text)["input_ids"], skip_special_tokens=True)
    assert "</w>" not in decoded
    return decoded


@pytest.mark.parametrize(
    ("repo", "behaviour"),
    [
        pytest.param("facebook/mbart-large-50", _source_languages(("en_XX", "fr_XX")), id="mbart50-src-lang"),
        pytest.param("facebook/mbart-large-50", _translation_batch, id="mbart50-text-target"),
        pytest.param("facebook/nllb-moe-54b", _source_languages(("eng_Latn", "fra_Latn")), id="nllb-src-lang"),
        pytest.param("facebook/hf-seamless-m4t-medium", _source_languages(("eng", "fra")), id="seamless-src-lang"),
        pytest.param("openai/whisper-tiny", _whisper_prefix, id="whisper-prefix"),
        pytest.param("openai/whisper-tiny", _whisper_timestamps, id="whisper-timestamps"),
        pytest.param("studio-ousia/luke-base", _entities, id="luke-entities"),
        pytest.param("openai/clip-vit-base-patch32", _decode, id="clip-decode"),
    ],
)
def test_edited_tokenizer_keeps_class_behaviour(repo: str, behaviour: Callable[[Any, str], Any]) -> None:
    """Class-specific behaviour works on an edited tokenizer."""
    original = AutoTokenizer.from_pretrained(repo)
    if not isinstance(original, PreTrainedTokenizerFast):
        pytest.skip("No fast tokenizer in this transformers version.")
    model = TokenizerModel.from_transformers_tokenizer(original).add_normalizer(LowercaseNormalizer())
    converted = model.to_transformers()

    assert type(converted) is type(original)
    assert behaviour(converted, "HELLO there") == behaviour(original, "hello there")


def test_code_llama_infilling() -> None:
    """The infilling format of CodeLlama matches the original."""
    original = AutoTokenizer.from_pretrained("codellama/CodeLlama-7b-hf")
    assert isinstance(original, PreTrainedTokenizerFast)
    converted = TokenizerModel.from_transformers_tokenizer(original).to_transformers()

    text = "def add(a, b):<FILL_ME>return c"
    ids = converted(text)["input_ids"]
    assert converted.middle_id in ids
    assert ids == original(text)["input_ids"]


@pytest.mark.parametrize("route", ["save_pretrained", "to_transformers"])
@pytest.mark.parametrize(
    ("repo", "model_type"),
    [
        ("google-bert/bert-base-cased", "bert"),
        ("tests/data/gpt2", "gpt2"),
        ("tests/data/multilingual-e5-base", "xlm-roberta"),
        pytest.param(
            "Qwen/Qwen2.5-0.5B",
            "qwen2",
            marks=pytest.mark.xfail(
                condition=_FORCES_REGISTERED_CLASS,
                reason="AutoTokenizer ignores the saved class for this model type.",
                strict=False,
            ),
        ),
    ],
)
def test_edit_survives_reload_next_to_model_config(repo: str, model_type: str, route: str, tmp_path: Path) -> None:
    """An edit survives a reload by `AutoTokenizer` from a folder that has a model config."""
    model = TokenizerModel.from_pretrained(repo).add_normalizer(LowercaseNormalizer())
    if route == "save_pretrained":
        model.save_pretrained(tmp_path)
    else:
        model.to_transformers().save_pretrained(tmp_path)
    AutoConfig.for_model(model_type).save_pretrained(tmp_path)

    expected = model.to_transformers()("HELLO There")["input_ids"]
    assert expected != TokenizerModel.from_pretrained(repo).to_transformers()("HELLO There")["input_ids"]
    assert AutoTokenizer.from_pretrained(tmp_path)("HELLO There")["input_ids"] == expected
    assert TokenizerModel.from_pretrained(tmp_path).to_transformers()("HELLO There")["input_ids"] == expected


@pytest.mark.parametrize("repo", ["google-bert/bert-base-cased", "google/rembert"])
def test_removed_special_token_stays_removed(repo: str, tmp_path: Path) -> None:
    """A removed special token is not added back by the original class, or after a reload."""
    original = AutoTokenizer.from_pretrained(repo)
    assert isinstance(original, PreTrainedTokenizerFast)
    model = TokenizerModel.from_transformers_tokenizer(original)
    model = model.remove_token_from_vocabulary(original.mask_token)
    converted = model.to_transformers()

    assert type(converted) is type(original)
    assert converted.mask_token is None
    assert converted.get_vocab() == model.vocabulary

    converted.save_pretrained(tmp_path)
    assert AutoTokenizer.from_pretrained(tmp_path).get_vocab() == model.vocabulary


@pytest.mark.parametrize("edit", ["remove", "rename"])
@pytest.mark.parametrize(
    ("repo", "token"),
    [
        ("google-t5/t5-small", "<extra_id_0>"),
        ("facebook/nllb-200-distilled-600M", "ace_Arab"),
        ("openai/whisper-tiny", "<|en|>"),
        ("lightonai/LightOnOCR-1B-1025", "<|im_start|>"),
        ("lightonai/LightOnOCR-1B-1025", "<|image_pad|>"),
    ],
)
def test_edited_extra_token_is_not_added_back(repo: str, token: str, edit: str, tmp_path: Path) -> None:
    """A removed or renamed extra special token stays that way, and the original class is kept."""
    original = AutoTokenizer.from_pretrained(repo)
    assert isinstance(original, PreTrainedTokenizerFast)
    model = TokenizerModel.from_transformers_tokenizer(original)
    if edit == "remove":
        model = model.remove_token_from_vocabulary(token)
    else:
        model = model.replace_token_in_vocabulary(token, "<new>", preprocess_token=False)
    converted = model.to_transformers()

    assert type(converted) is type(original)
    assert converted.get_vocab() == model.vocabulary

    converted.save_pretrained(tmp_path)
    assert AutoTokenizer.from_pretrained(tmp_path).get_vocab() == model.vocabulary


@pytest.mark.parametrize(
    ("repo", "names"),
    [
        ("unsloth/gemma-3-270m-it", ("boi_token", "eoi_token", "image_token")),
        ("tau/splinter-base", ("question_token",)),
        ("studio-ousia/luke-base", ("entity_mask_token", "entity_pad_token")),
        ("codellama/CodeLlama-7b-hf", ()),
    ],
)
def test_class_special_tokens_survive_reload(repo: str, names: tuple[str, ...], tmp_path: Path) -> None:
    """Special tokens with class-specific names are the same after a reload as the generic class."""
    original = AutoTokenizer.from_pretrained(repo)
    if not isinstance(original, PreTrainedTokenizerFast):
        pytest.skip("No fast tokenizer in this transformers version.")
    converted = TokenizerModel.from_transformers_tokenizer(original).to_transformers()
    converted.save_pretrained(tmp_path)
    assert json.loads((tmp_path / "tokenizer_config.json").read_text())["tokenizer_class"] == "PreTrainedTokenizerFast"

    reloaded = AutoTokenizer.from_pretrained(tmp_path)
    assert set(reloaded.all_special_tokens) == set(converted.all_special_tokens)
    assert reloaded.extra_special_tokens == converted.extra_special_tokens
    for name in names:
        assert getattr(reloaded, name, None) == getattr(converted, name, None)


def test_verify_matches_reload_next_to_model_config(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """The check warns exactly when `AutoTokenizer` drops an edit, and the suggested class keeps it."""
    model = TokenizerModel.from_pretrained("Qwen/Qwen2.5-0.5B").add_normalizer(LowercaseNormalizer())
    AutoConfig.for_model("qwen2").save_pretrained(tmp_path)
    caplog.clear()
    model.save_pretrained(tmp_path)

    expected = model.to_transformers()("HELLO There")["input_ids"]
    dropped = AutoTokenizer.from_pretrained(tmp_path)("HELLO There")["input_ids"] != expected
    assert model.verify_pretrained(tmp_path) == (["normalizer"] if dropped else [])
    assert ("which changes: normalizer" in caplog.text) == dropped
    assert PreTrainedTokenizerFast.from_pretrained(tmp_path)("HELLO There")["input_ids"] == expected


def test_verify_detects_edit_lost_by_explicit_class(tmp_path: Path) -> None:
    """The check reports an edit that is lost by saving an explicit class."""
    original = AutoTokenizer.from_pretrained("google-bert/bert-base-cased")
    assert isinstance(original, PreTrainedTokenizerFast)
    model = TokenizerModel.from_transformers_tokenizer(original).add_normalizer(LowercaseNormalizer())
    model.save_pretrained(tmp_path, tokenizer_class=type(original))
    expected = ["normalizer"] if Version(transformers.__version__).major >= 5 else []
    assert model.verify_pretrained(tmp_path) == expected
