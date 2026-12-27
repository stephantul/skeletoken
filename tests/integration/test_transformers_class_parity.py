"""Check that converting a tokenizer keeps the transformers wrapper behaviour of its original class."""

from pathlib import Path
from typing import Any, Callable

import pytest
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer
from transformers import AutoTokenizer, TokenizersBackend

from skeletoken import TokenizerModel
from skeletoken.normalizers import LowercaseNormalizer

_TOKENIZER_FILES = [
    "tokenizer*",
    "vocab*",
    "merges*",
    "*.model",
    "special_tokens_map.json",
    "added_tokens.json",
    "config.json",
    "*.jinja",
]

_REPOS = {
    "AlbertTokenizer": "albert/albert-base-v2",
    "BertTokenizer": "google-bert/bert-base-uncased",
    "BigBirdTokenizer": "google/bigbird-roberta-base",
    "BlenderbotTokenizer": "facebook/blenderbot-400M-distill",
    "CLIPTokenizer": "openai/clip-vit-base-patch32",
    "CamembertTokenizer": "almanach/camembert-base",
    "CodeLlamaTokenizer": "codellama/CodeLlama-7b-hf",
    "CohereTokenizer": "hf-internal-testing/tiny-random-CohereForCausalLM",
    "DPRQuestionEncoderTokenizer": "facebook/dpr-question_encoder-single-nq-base",
    "DebertaTokenizer": "microsoft/deberta-base",
    "DebertaV2Tokenizer": "microsoft/deberta-v3-small",
    "FNetTokenizer": "google/fnet-base",
    "FunnelTokenizer": "funnel-transformer/small",
    "GPT2Tokenizer": "openai-community/gpt2",
    "GPTNeoXTokenizer": "EleutherAI/pythia-70m",
    "GemmaTokenizer": "unsloth/gemma-3-270m-it",
    "HerbertTokenizer": "allegro/herbert-base-cased",
    "LlamaTokenizer": "hf-internal-testing/llama-tokenizer",
    "LukeTokenizer": "studio-ousia/luke-base",
    "MBart50Tokenizer": "facebook/mbart-large-50",
    "MBartTokenizer": "facebook/mbart-large-cc25",
    "MPNetTokenizer": "microsoft/mpnet-base",
    "NllbTokenizer": "facebook/nllb-moe-54b",
    "NougatTokenizer": "facebook/nougat-base",
    "OpenAIGPTTokenizer": "openai-community/openai-gpt",
    "ParakeetTokenizer": "nvidia/parakeet-ctc-0.6b",
    "PegasusTokenizer": "google/pegasus-xsum",
    "Qwen2Tokenizer": "Qwen/Qwen2.5-0.5B",
    "ReformerTokenizer": "google/reformer-crime-and-punishment",
    "RemBertTokenizer": "google/rembert",
    "RobertaTokenizer": "FacebookAI/roberta-base",
    "SeamlessM4TTokenizer": "facebook/hf-seamless-m4t-medium",
    "SplinterTokenizer": "tau/splinter-base",
    "T5Tokenizer": "google-t5/t5-small",
    "TokenizersBackend": "answerdotai/ModernBERT-base",
    "WhisperTokenizer": "openai/whisper-tiny",
    "XGLMTokenizer": "facebook/xglm-564M",
    "XLMRobertaTokenizer": "FacebookAI/xlm-roberta-base",
    "XLNetTokenizer": "xlnet/xlnet-base-cased",
}

_KNOWN_FAILURES = {
    "CLIPTokenizer": "CLIPTokenizer replaces end-of-word suffixes in Python code wrapped around the backend decode.",
    "CamembertTokenizer": "The vocabulary has '<unk>' at ids 3 and 4, and skeletoken resolves the unk token to id 4.",
    "SeamlessM4TTokenizer": (
        "SeamlessM4TTokenizer stores the target-language post-processor and switches to the source-language one "
        "in Python on every call."
    ),
}

_GENERIC_FALLBACK = {"PegasusTokenizer"}

_SINGLE = "Hello there, General Kenobi!  ünïcödé 123 你好"
_PAIR = "You are a bold one."
_CHAT = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]

_UNCOMPARED_ATTRIBUTES = {
    "_tokenizer",
    "init_inputs",
    "init_kwargs",
    "name_or_path",
    "files_loaded",
    "_in_target_context_manager",
    "_special_tokens_map",
    "_extra_special_tokens",
    "_add_bos_token",
    "_add_eos_token",
    "_should_update_post_processor",
}


def _base_attributes() -> list[str]:
    tokenizer = TokenizersBackend(tokenizer_object=Tokenizer.from_file("tests/data/wordpiece/tokenizer.json"))
    return sorted(set(vars(tokenizer)) - _UNCOMPARED_ATTRIBUTES)


def _record(results: dict[str, Any], name: str, call: Callable[[], Any]) -> None:
    try:
        results[name] = call()
    except Exception as error:  # noqa: BLE001
        results[name] = f"{type(error).__name__}: {error}"


def _surface(tokenizer: Any) -> dict[str, Any]:
    surface: dict[str, Any] = {name: getattr(tokenizer, name, None) for name in _base_attributes()}
    surface["special_tokens_map"] = tokenizer.special_tokens_map
    surface["extra_special_tokens"] = list(tokenizer.extra_special_tokens)
    surface["all_special_ids"] = sorted(set(tokenizer.all_special_ids))
    surface["len"] = len(tokenizer)
    _record(surface, "single", lambda: dict(tokenizer(_SINGLE)))
    _record(surface, "pair", lambda: dict(tokenizer(_SINGLE, _PAIR)))
    _record(surface, "no_special", lambda: tokenizer(_SINGLE, add_special_tokens=False)["input_ids"])
    _record(
        surface,
        "special_mask",
        lambda: tokenizer(_SINGLE, _PAIR, return_special_tokens_mask=True)["special_tokens_mask"],
    )
    _record(surface, "offsets", lambda: tokenizer(_SINGLE, return_offsets_mapping=True)["offset_mapping"])
    _record(surface, "truncated", lambda: dict(tokenizer(_SINGLE, _PAIR, truncation=True, max_length=8)))
    if tokenizer.pad_token is not None:
        _record(surface, "padded", lambda: dict(tokenizer([_SINGLE, _PAIR], padding=True)))
    _record(surface, "tokens", lambda: tokenizer.tokenize(_SINGLE))
    ids = tokenizer(_SINGLE, _PAIR)["input_ids"]
    _record(surface, "decoded", lambda: tokenizer.decode(ids))
    _record(surface, "decoded_skip", lambda: tokenizer.decode(ids, skip_special_tokens=True))
    _record(surface, "converted", lambda: tokenizer.convert_ids_to_tokens(ids))
    if tokenizer.chat_template is not None:
        _record(surface, "chat", lambda: tokenizer.apply_chat_template(_CHAT, tokenize=False))
    return surface


def _params() -> list[Any]:
    params = []
    for class_name, repo in _REPOS.items():
        marks = []
        if class_name in _KNOWN_FAILURES:
            marks.append(pytest.mark.xfail(reason=_KNOWN_FAILURES[class_name], strict=True))
        params.append(pytest.param(class_name, repo, id=class_name, marks=marks))
    return params


@pytest.mark.parametrize(("class_name", "repo"), _params())
def test_converted_tokenizer_matches_original_class(class_name: str, repo: str, tmp_path: Path) -> None:
    """`to_transformers()` behaves like the original class, and a save/reload like the original's save/reload."""
    path = snapshot_download(repo, allow_patterns=_TOKENIZER_FILES, local_dir=tmp_path / "source")
    original = AutoTokenizer.from_pretrained(path)
    assert type(original).__name__ == class_name
    expected = _surface(original)

    model = TokenizerModel.from_transformers(path)
    converted = model.to_transformers()
    assert (type(converted) is type(original)) == (class_name not in _GENERIC_FALLBACK)
    assert _surface(converted) == expected

    original.save_pretrained(tmp_path / "original")
    model.save_pretrained(tmp_path / "converted")
    reloaded_original = _surface(AutoTokenizer.from_pretrained(str(tmp_path / "original")))
    assert _surface(AutoTokenizer.from_pretrained(str(tmp_path / "converted"))) == reloaded_original
    assert _surface(TokenizerModel.from_pretrained(str(tmp_path / "converted")).to_transformers()) == expected


@pytest.mark.parametrize(("class_name", "repo"), list(_REPOS.items()), ids=list(_REPOS))
def test_edited_tokenizer_keeps_class_and_edit(class_name: str, repo: str, tmp_path: Path) -> None:
    """An edited tokenizer keeps its class in memory, and its edit after a save and reload."""
    path = snapshot_download(repo, allow_patterns=_TOKENIZER_FILES, local_dir=tmp_path / "source")
    model = TokenizerModel.from_transformers(path).add_normalizer(LowercaseNormalizer())
    text = "HELLO There"
    generic = model.to_transformers(TokenizersBackend)
    expected = generic(text, add_special_tokens=False)["input_ids"]

    converted = model.to_transformers()
    assert (type(converted).__name__ == class_name) == (class_name not in _GENERIC_FALLBACK)
    assert converted(text, add_special_tokens=False)["input_ids"] == expected

    converted.save_pretrained(tmp_path / "converted")
    reloaded = AutoTokenizer.from_pretrained(str(tmp_path / "converted"))
    assert reloaded(text, add_special_tokens=False)["input_ids"] == expected
