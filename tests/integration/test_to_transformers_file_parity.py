"""Compare the files a `to_transformers()` tokenizer writes on disk against the source."""

import json
from pathlib import Path
from typing import Any

import pytest
from transformers import AutoTokenizer

from skeletoken import TokenizerModel
from skeletoken.normalizers import LowercaseNormalizer

_REPOS_WITH_CONFIG = ["bert-base-uncased", "gpt2", "ModernBERT-base", "multilingual-e5-base"]
_SURFACE_ATTRIBUTES = (
    "model_input_names",
    "padding_side",
    "truncation_side",
    "chat_template",
    "special_tokens_map",
    "extra_special_tokens",
    "model_max_length",
    "clean_up_tokenization_spaces",
)


def _surface(tokenizer: Any) -> dict[str, Any]:
    surface = {name: getattr(tokenizer, name) for name in _SURFACE_ATTRIBUTES}
    surface["single"] = dict(tokenizer("Hello there, World!"))
    surface["pair"] = dict(tokenizer("Hello there", "general Kenobi"))
    return surface


@pytest.mark.parametrize("repo", _REPOS_WITH_CONFIG)
def test_saved_tokenizer_json_matches_to_tokenizer(repo: str, tmp_path: Path) -> None:
    """`tokenizer.json` written via `save_pretrained()` matches `to_tokenizer().save()`, ignoring `padding`."""
    path = Path("tests/data") / repo
    model = TokenizerModel.from_pretrained(str(path))

    model.to_tokenizer().save(str(tmp_path / "direct.json"))
    model.save_pretrained(tmp_path / "via_transformers")

    direct = json.loads((tmp_path / "direct.json").read_text())
    via_transformers = json.loads((tmp_path / "via_transformers" / "tokenizer.json").read_text())
    direct.pop("padding", None)
    via_transformers.pop("padding", None)
    assert via_transformers == direct


@pytest.mark.parametrize("repo", _REPOS_WITH_CONFIG)
def test_saved_tokenizer_config_json_matches_control_resave(repo: str, tmp_path: Path) -> None:
    """`tokenizer_config.json` from a skeletoken roundtrip vs. the same transformers version resaving the original."""
    path = Path("tests/data") / repo

    control_tokenizer = AutoTokenizer.from_pretrained(str(path))
    control_dir = tmp_path / "control"
    control_tokenizer.save_pretrained(control_dir)
    control = json.loads((control_dir / "tokenizer_config.json").read_text())

    model = TokenizerModel.from_pretrained(str(path))
    skeletoken_dir = tmp_path / "skeletoken"
    model.save_pretrained(skeletoken_dir)
    roundtripped = json.loads((skeletoken_dir / "tokenizer_config.json").read_text())

    # Not modeled, verified elsewhere, or only consumed by model-specific tokenizer classes.
    for key in (
        "max_length",
        "is_local",
        "add_prefix_space",
        "tokenizer_class",
        "do_lower_case",
        "tokenize_chinese_chars",
        "errors",
        "model_input_names",
    ):
        control.pop(key, None)
        roundtripped.pop(key, None)
    control = {key: value for key, value in control.items() if value is not None}
    roundtripped = {key: value for key, value in roundtripped.items() if value is not None}
    assert roundtripped == control


@pytest.mark.parametrize("repo", _REPOS_WITH_CONFIG)
def test_modified_tokenizer_survives_save_and_reload(repo: str, tmp_path: Path) -> None:
    """A modified pipeline survives `save_pretrained` and an `AutoTokenizer` reload."""
    path = Path("tests/data") / repo
    model = TokenizerModel.from_pretrained(str(path))
    model.normalizer = LowercaseNormalizer()

    model.save_pretrained(tmp_path)
    reloaded = AutoTokenizer.from_pretrained(str(tmp_path))

    assert reloaded.tokenize("HELLO World") == model.to_transformers().tokenize("HELLO World")
    assert TokenizerModel.from_pretrained(str(tmp_path)).to_transformers().tokenize("HELLO World") == reloaded.tokenize(
        "HELLO World"
    )


@pytest.mark.parametrize("repo", _REPOS_WITH_CONFIG)
def test_transformers_surface_survives_roundtrip(repo: str, tmp_path: Path) -> None:
    """Attributes and encodings of the original tokenizer survive `to_transformers()` and a save/reload."""
    path = Path("tests/data") / repo
    original = _surface(AutoTokenizer.from_pretrained(str(path)))

    model = TokenizerModel.from_pretrained(str(path))
    assert _surface(model.to_transformers()) == original

    model.save_pretrained(tmp_path)
    assert _surface(AutoTokenizer.from_pretrained(str(tmp_path))) == original
    assert _surface(TokenizerModel.from_pretrained(str(tmp_path)).to_transformers()) == original
