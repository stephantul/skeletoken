import json
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from pytest import FixtureRequest, fixture
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast

from skeletoken.base import TokenizerModel
from skeletoken.merges import Merges
from skeletoken.models import BPE
from skeletoken.post_processors import TemplatePostProcessor


def call_tokenizer(model: TokenizerModel) -> None:
    """Call the tokenizer to ensure the model is correct."""
    tokenizer = model.to_tokenizer()
    tokenizer.encode("some text")


def assert_to_transformers_roundtrip(model: TokenizerModel, texts: Sequence[str] = ("hello world",)) -> None:
    """Assert that `to_transformers()` encodes each text identically to `to_tokenizer()`."""
    tokenizer = model.to_tokenizer()
    transformers_tokenizer = model.to_transformers()
    for text in texts:
        expected = tokenizer.encode(text)
        actual = transformers_tokenizer(text)
        assert actual["input_ids"] == expected.ids, f"Mismatch for {text!r}"


def assert_save_pretrained_roundtrip(
    model: TokenizerModel, texts: Sequence[str] = ("hello world", "Amsterdam in 2024", "")
) -> None:
    """Assert that `save_pretrained()` followed by `from_pretrained()` gives back an equivalent model."""
    with TemporaryDirectory() as directory:
        model.save_pretrained(directory)
        reloaded = TokenizerModel.from_pretrained(directory)
    assert reloaded.vocabulary == model.vocabulary
    assert reloaded.padding == model.padding
    assert reloaded.truncation == model.truncation
    tokenizer = model.to_tokenizer()
    reloaded_tokenizer = reloaded.to_tokenizer()
    for text in texts:
        assert reloaded_tokenizer.encode(text).ids == tokenizer.encode(text).ids, f"Mismatch for {text!r}"
    exported = model.to_transformers()
    reloaded_exported = reloaded.to_transformers()
    assert reloaded_exported.special_tokens_map == exported.special_tokens_map
    for text in texts:
        assert reloaded_exported(text)["input_ids"] == exported(text)["input_ids"], f"Mismatch for {text!r}"


def assert_vocabulary_consistent(model: TokenizerModel) -> None:
    """Assert that the model's vocabulary is internally consistent."""
    vocab = model.vocabulary
    size = model.vocabulary_size
    # IDs form a contiguous range [0, size)
    assert sorted(vocab.values()) == list(range(size))
    assert len(model.sorted_vocabulary) == size
    # Every added token lives in the vocabulary with a matching ID
    for token in model.added_tokens.root:
        assert token.content in vocab, f"Added token {token.content!r} missing from vocabulary"
        assert vocab[token.content] == token.id, (
            f"Added token {token.content!r} has id={token.id} but vocabulary says {vocab[token.content]}"
        )
    # Special token IDs are self-consistent
    if model.unk_token:
        assert model.unk_token in vocab
        assert vocab[model.unk_token] == model.unk_token_id
    if model.pad_token:
        assert model.pad_token in vocab
        assert vocab[model.pad_token] == model.pad_token_id


def assert_bpe_merges_consistent(model: TokenizerModel) -> None:
    """Assert every BPE merge rule's operands and result are in the vocabulary."""
    assert isinstance(model.model, BPE)
    vocab = model.vocabulary
    for left, right in model.model.merges.root:
        assert left in vocab, f"Merge component {left!r} missing from vocabulary"
        assert right in vocab, f"Merge component {right!r} missing from vocabulary"
        assert left + right in vocab, f"Merge result {left + right!r} missing from vocabulary"


def _get_path(name: str) -> Path:
    """Get the path to a test resource."""
    return Path("tests") / "data" / name


def _get_tokenizers_path(name: str) -> str:
    """Get the path to a test tokenizer resource."""
    return str(_get_path(name) / "tokenizer.json")


@fixture(scope="function")
def small_tokenizer_json(request: FixtureRequest) -> dict[str, Any]:
    """Load an extremely small tokenizer for testing purposes."""
    name = getattr(request, "param", None) or "wordpiece"
    return json.load(open(_get_tokenizers_path(name), encoding="utf-8"))


@fixture(scope="function")
def small_tokenizer(request: FixtureRequest) -> Tokenizer:
    """Load an extremely small tokenizer for testing purposes."""
    name = getattr(request, "param", None) or "wordpiece"
    return Tokenizer.from_file(_get_tokenizers_path(name))


@fixture(scope="function")
def small_merges() -> Merges:
    """Load an extremely small set of merges for testing purposes."""
    return Merges([("a", "b"), ("c", "d"), ("ab", "c"), ("a", "bc")])


@fixture(scope="function")
def transformers_tokenizer(request: FixtureRequest) -> PreTrainedTokenizerFast:
    """Load a small transformers tokenizer for testing purposes."""
    name = getattr(request, "param", None) or "wordpiece"
    tokenizer = PreTrainedTokenizerFast.from_pretrained(_get_path(name))
    return tokenizer


@fixture(scope="function")
def template_post_processor() -> TemplatePostProcessor:
    """Get a template post processor."""
    template_json = {
        "type": "TemplateProcessing",
        "single": [
            {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
            {"Sequence": {"id": "A", "type_id": 0}},
            {"SpecialToken": {"id": "[SEP]", "type_id": 0}},
        ],
        "pair": [
            {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
            {"Sequence": {"id": "A", "type_id": 0}},
            {"SpecialToken": {"id": "[SEP]", "type_id": 0}},
            {"Sequence": {"id": "B", "type_id": 0}},
            {"SpecialToken": {"id": "[SEP]", "type_id": 0}},
        ],
        "special_tokens": {
            "[CLS]": {"id": "[CLS]", "ids": [50281], "tokens": ["[CLS]"]},
            "[MASK]": {"id": "[MASK]", "ids": [50284], "tokens": ["[MASK]"]},
            "[PAD]": {"id": "[PAD]", "ids": [50283], "tokens": ["[PAD]"]},
            "[SEP]": {"id": "[SEP]", "ids": [50282], "tokens": ["[SEP]"]},
            "[UNK]": {"id": "[UNK]", "ids": [50280], "tokens": ["[UNK]"]},
        },
    }

    return TemplatePostProcessor.model_validate(template_json)
