import json
from pathlib import Path
from typing import Any, cast

import pytest
from tokenizers import normalizers
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from skeletoken import TokenizerModel
from skeletoken.normalizers import BertNormalizer, LowercaseNormalizer
from skeletoken.post_processors import TemplatePostProcessor
from skeletoken.transformers_compat import rename_tokens_in_transformers_config
from skeletoken.truncation import TruncationDirection

_BERT_PATH = "tests/data/bert-base-uncased"
_GPT2_PATH = "tests/data/gpt2"


def _load(path: str, **kwargs: Any) -> PreTrainedTokenizerFast:
    """Load a transformers tokenizer."""
    return cast(PreTrainedTokenizerFast, AutoTokenizer.from_pretrained(path, **kwargs))


def _save_and_reload(tokenizer: PreTrainedTokenizerFast, path: Path) -> tuple[dict[str, Any], PreTrainedTokenizerFast]:
    """Save a tokenizer, and return its saved config and the reloaded tokenizer."""
    tokenizer.save_pretrained(path)
    config = json.loads((path / "tokenizer_config.json").read_text())
    return config, _load(str(path))


def test_renamed_special_tokens_are_kept() -> None:
    """Renaming a special token renames it on the exported tokenizer instead of dropping it."""
    model = TokenizerModel.from_pretrained(_BERT_PATH)
    model = model.replace_token_in_vocabulary("[MASK]", "<mask>", preprocess_token=False)
    model = model.replace_token_in_vocabulary("[CLS]", "<cls>", preprocess_token=False)

    tokenizer = model.to_transformers()

    assert tokenizer.mask_token == "<mask>"
    assert tokenizer.cls_token == "<cls>"
    assert tokenizer.bos_token == "<cls>"


def test_consolidation_renames_config_tokens() -> None:
    """Tokens renamed by decasing the vocabulary are renamed in the transformers config."""
    model = TokenizerModel.from_pretrained(_GPT2_PATH)
    model._transformers_config["cls_token"] = "However"
    model._transformers_config["extra_special_tokens"] = ["However"]

    decased = model.decase_vocabulary()

    assert decased._transformers_config["cls_token"] == "however"
    assert decased._transformers_config["extra_special_tokens"] == ["however"]


def test_rename_tokens_in_transformers_config() -> None:
    """Renames apply to token keys and token lists, and leave other values alone."""
    config = {
        "mask_token": "a",
        "cls_token": "b",
        "add_bos_token": True,
        "additional_special_tokens": ["a", "c"],
        "extra_special_tokens": {"image_token": "a"},
    }
    renamed = rename_tokens_in_transformers_config(config, {"a": "x"})

    assert renamed == {
        "mask_token": "x",
        "cls_token": "b",
        "add_bos_token": True,
        "additional_special_tokens": ["x", "c"],
        "extra_special_tokens": {"image_token": "x"},
    }
    assert rename_tokens_in_transformers_config(config, {}) is config


def test_unchanged_post_processor_keeps_loaded_bos_and_eos() -> None:
    """Without edits, bos and eos come from the loaded tokenizer, not from the post-processor."""
    original = _load(_BERT_PATH)
    tokenizer = TokenizerModel.from_pretrained(_BERT_PATH).to_transformers()

    assert tokenizer.bos_token == original.bos_token
    assert tokenizer.eos_token == original.eos_token


def test_new_post_processor_sets_bos_and_eos() -> None:
    """Replacing the post-processor after loading updates bos and eos on the exported tokenizer."""
    model = TokenizerModel.from_pretrained(_BERT_PATH)
    vocabulary = model.vocabulary
    model.post_processor = TemplatePostProcessor.from_tokens(
        ("[unused1]", vocabulary["[unused1]"]), ("[unused2]", vocabulary["[unused2]"])
    )

    tokenizer = model.to_transformers()

    assert tokenizer.bos_token == "[unused1]"
    assert tokenizer.eos_token == "[unused2]"


def test_truncation_side_is_loaded_and_exported() -> None:
    """The truncation side is read on load, and changing it on the model changes the exported tokenizer."""
    original = _load(_GPT2_PATH, truncation_side="left", model_max_length=512)
    model = TokenizerModel.from_transformers_tokenizer(original)
    assert model.truncation is not None
    assert model.truncation.direction == TruncationDirection.LEFT

    model.truncation.direction = TruncationDirection.RIGHT
    tokenizer = model.to_transformers()

    text = "a b c d e f"
    assert tokenizer.truncation_side == "right"
    assert tokenizer(text, truncation=True, max_length=2)["input_ids"] == original(text)["input_ids"][:2]


def test_removed_additional_special_tokens_stay_removed(tmp_path: Path) -> None:
    """A removed token does not come back through the additional special tokens."""
    original = PreTrainedTokenizerFast(
        tokenizer_file=f"{_BERT_PATH}/tokenizer.json", additional_special_tokens=["[unused1]", "[unused2]"]
    )
    model = TokenizerModel.from_transformers_tokenizer(original).remove_token_from_vocabulary("[unused1]")

    tokenizer = model.to_transformers()
    config, reloaded = _save_and_reload(tokenizer, tmp_path)

    assert "[unused1]" not in json.dumps(config)
    assert "[unused2]" in json.dumps(config)
    assert len(tokenizer) == len(model.vocabulary)
    assert len(reloaded) == len(model.vocabulary)
    assert "[unused1]" not in reloaded.get_vocab()


def test_extra_ids_are_recounted() -> None:
    """`extra_ids` follows the number of extra id tokens left in the vocabulary."""
    model = TokenizerModel.from_pretrained(_BERT_PATH)
    model = model.replace_token_in_vocabulary("[unused1]", "<extra_id_0>", preprocess_token=False)
    model = model.replace_token_in_vocabulary("[unused2]", "<extra_id_1>", preprocess_token=False)
    model._transformers_config["extra_ids"] = 100

    tokenizer = model.remove_token_from_vocabulary("<extra_id_0>").to_transformers()

    assert tokenizer.init_kwargs["extra_ids"] == 1


def test_bert_normalizer_settings_follow_the_model(tmp_path: Path) -> None:
    """Turning off lowercasing is not undone by the saved `do_lower_case`, also with the original class."""
    original = _load(_BERT_PATH)
    model = TokenizerModel.from_pretrained(_BERT_PATH)
    assert isinstance(model.normalizer, BertNormalizer)
    model.normalizer.lowercase = False
    model.normalizer.strip_accents = False
    model.normalizer.handle_chinese_chars = False
    expected = model.to_tokenizer().encode("Héllo WORLD 你好", add_special_tokens=False).tokens

    for tokenizer_class in (None, type(original)):
        tokenizer = model.to_transformers(tokenizer_class)
        config, reloaded = _save_and_reload(tokenizer, tmp_path / str(tokenizer_class))

        assert config["do_lower_case"] is False
        assert config["strip_accents"] is False
        assert config["tokenize_chinese_chars"] is False
        assert tokenizer.tokenize("Héllo WORLD 你好") == expected
        assert reloaded.tokenize("Héllo WORLD 你好") == expected


def test_do_lower_case_follows_other_normalizers(tmp_path: Path) -> None:
    """With a normalizer other than BertNormalizer, `do_lower_case` follows whether the model lowercases."""
    model = TokenizerModel.from_pretrained(_BERT_PATH)
    model.normalizer = LowercaseNormalizer()
    config, _ = _save_and_reload(model.to_transformers(), tmp_path / "lowercase")
    assert config["do_lower_case"] is True

    model.normalizer = None
    config, _ = _save_and_reload(model.to_transformers(), tmp_path / "none")
    assert config["do_lower_case"] is False


def test_original_class_is_kept(tmp_path: Path) -> None:
    """Without edits, the exported tokenizer has the class of the loaded one, also after a reload."""
    original = _load(_BERT_PATH)
    tokenizer = TokenizerModel.from_pretrained(_BERT_PATH).to_transformers()
    _, reloaded = _save_and_reload(tokenizer, tmp_path)

    assert type(tokenizer) is type(original)
    assert type(reloaded) is type(original)


def test_explicit_tokenizer_class_is_used() -> None:
    """An explicitly passed tokenizer class is used as is."""
    tokenizer = TokenizerModel.from_pretrained(_BERT_PATH).to_transformers(PreTrainedTokenizerFast)

    assert type(tokenizer) is PreTrainedTokenizerFast


class _FailingTokenizer(PreTrainedTokenizerFast):
    """A tokenizer class that cannot be constructed."""

    def __init__(self, **kwargs: Any) -> None:
        raise ValueError("Cannot construct this tokenizer.")


class _ChangingTokenizer(PreTrainedTokenizerFast):
    """A tokenizer class that replaces the normalizer of the backend tokenizer."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.backend_tokenizer.normalizer = normalizers.Lowercase()


@pytest.mark.parametrize("original_class", [_FailingTokenizer, _ChangingTokenizer])
def test_unfaithful_original_class_falls_back(original_class: type[PreTrainedTokenizerFast]) -> None:
    """If the original class cannot reproduce the tokenizer, the generic class is used."""
    model = TokenizerModel.from_pretrained(_BERT_PATH)
    model._original_class = original_class

    tokenizer = model.to_transformers()

    assert type(tokenizer) is PreTrainedTokenizerFast


def test_original_class_that_loses_edits_on_reload_falls_back(tmp_path: Path) -> None:
    """An edit that the original class would undo on reload survives a save and reload."""
    model = TokenizerModel.from_pretrained(_GPT2_PATH)
    model.normalizer = LowercaseNormalizer()
    expected = model.to_tokenizer().encode("HELLO World", add_special_tokens=False).tokens

    _, reloaded = _save_and_reload(model.to_transformers(), tmp_path)

    assert reloaded.tokenize("HELLO World") == expected


def test_original_class_that_cannot_be_reloaded_falls_back() -> None:
    """If a save and reload does not give back the original class, the generic class is used."""
    model = TokenizerModel.from_pretrained(_BERT_PATH)
    model._original_class = _UnregisteredTokenizer

    assert type(model.to_transformers()) is PreTrainedTokenizerFast


class _UnregisteredTokenizer(PreTrainedTokenizerFast):
    """A tokenizer class that transformers cannot find by name on reload."""


class _UnsaveableTokenizer(PreTrainedTokenizerFast):
    """A tokenizer class that cannot be saved."""

    def save_pretrained(self, *args: Any, **kwargs: Any) -> Any:
        raise OSError("Cannot save this tokenizer.")


def test_original_class_that_cannot_be_saved_falls_back() -> None:
    """If a save and reload fails, the generic class is used."""
    model = TokenizerModel.from_pretrained(_BERT_PATH)
    model._original_class = _UnsaveableTokenizer

    assert type(model.to_transformers()) is PreTrainedTokenizerFast
