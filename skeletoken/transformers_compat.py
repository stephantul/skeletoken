from __future__ import annotations

import copy
import json
import logging
import re
import tempfile
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from tokenizers import AddedToken
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from skeletoken.common import PathLike
from skeletoken.decoders import add_clean_up_tokenization_spaces, strip_clean_up_tokenization_spaces
from skeletoken.normalizers import BertNormalizer, add_prepend_normalizer
from skeletoken.padding import PaddingDirection, is_basic_padding, to_transformers_padding_kwargs
from skeletoken.post_processors import TemplatePostProcessor
from skeletoken.pre_tokenizers import already_adds_prefix_space
from skeletoken.truncation import Truncation, TruncationDirection, TruncationStrategy

if TYPE_CHECKING:
    from skeletoken.base import TokenizerModel

logger = logging.getLogger(__name__)

# transformers uses this as the sentinel for "model_max_length was never set".
_UNSET_MODEL_MAX_LENGTH = int(1e15)

_MODELED_CONFIG_KEYS = frozenset(
    {
        "added_tokens_decoder",
        "backend",
        "clean_up_tokenization_spaces",
        "is_local",
        "max_length",
        "merges_file",
        "model_max_length",
        "name_or_path",
        "pad_token",
        "stride",
        "tokenizer_file",
        "tokenizer_object",
        "truncation_strategy",
        "unk_token",
        "vocab_file",
    }
)


def _token_content(token: Any) -> Any:
    """Return the string content of an AddedToken, or the value unchanged."""
    return token.content if isinstance(token, AddedToken) else token


_POST_PROCESSOR_FLAGS = ("add_bos_token", "add_eos_token")

_TOKEN_LIST_KEYS = ("extra_special_tokens", "additional_special_tokens")

_EXTRA_ID_PATTERN = re.compile(r"<extra_id_\d+>")

_RESOLVED_ATTRIBUTE_DEFAULTS: dict[str, Any] = {
    "add_prefix_space": False,
    "add_bos_token": False,
    "add_eos_token": False,
    "model_input_names": PreTrainedTokenizerFast.model_input_names,
    "padding_side": PreTrainedTokenizerFast.padding_side,
    "truncation_side": PreTrainedTokenizerFast.truncation_side,
    "split_special_tokens": False,
    "chat_template": None,
    "response_schema": None,
}


def extract_transformers_config(hf_tokenizer: PreTrainedTokenizerFast) -> dict[str, Any]:
    """Get the wrapper configuration of a transformers tokenizer that skeletoken does not model."""
    config = {key: value for key, value in hf_tokenizer.init_kwargs.items() if key not in _MODELED_CONFIG_KEYS}
    for name, default in _RESOLVED_ATTRIBUTE_DEFAULTS.items():
        value = getattr(hf_tokenizer, name, default)
        if name in config or value != default:
            config[name] = value
    for name, token in hf_tokenizer.special_tokens_map.items():
        if name not in _MODELED_CONFIG_KEYS:
            config[name] = token
    if not isinstance(config.get("extra_special_tokens"), dict) and hf_tokenizer.extra_special_tokens:
        config["extra_special_tokens"] = list(hf_tokenizer.extra_special_tokens)
    for key, value in config.items():
        if key.endswith("_token"):
            config[key] = _token_content(value)
        elif key in _TOKEN_LIST_KEYS and isinstance(value, dict):
            config[key] = {name: _token_content(token) for name, token in value.items()}
        elif key in _TOKEN_LIST_KEYS and isinstance(value, (list, tuple)):
            config[key] = [_token_content(token) for token in value]
    return copy.deepcopy(config)


def _map_config_tokens(config: dict[str, Any], function: Callable[[str], str | None]) -> dict[str, Any]:
    """Apply `function` to every token in the config, dropping the tokens it maps to None."""
    result: dict[str, Any] = {}
    for key, value in config.items():
        if key.endswith("_token") and isinstance(value, str):
            mapped = function(value)
            if mapped is not None:
                result[key] = mapped
        elif key in _TOKEN_LIST_KEYS and isinstance(value, dict):
            mapped_dict = {name: function(token) for name, token in value.items()}
            result[key] = {name: token for name, token in mapped_dict.items() if token is not None}
        elif key in _TOKEN_LIST_KEYS and isinstance(value, list):
            result[key] = [mapped for token in value if (mapped := function(token)) is not None]
        else:
            result[key] = value
    return result


def rename_tokens_in_transformers_config(config: dict[str, Any], renames: dict[str, str]) -> dict[str, Any]:
    """Rename tokens everywhere in the config, using a mapping from old to new tokens."""
    if not renames:
        return config
    return _map_config_tokens(config, lambda token: renames.get(token, token))


def _drop_missing_tokens(config: dict[str, Any], vocabulary: dict[str, int]) -> dict[str, Any]:
    """Remove token-valued config entries whose tokens are no longer in the vocabulary."""
    return _map_config_tokens(config, lambda token: token if token in vocabulary else None)


def _sync_config_with_model(config: dict[str, Any], model: TokenizerModel) -> dict[str, Any]:
    """Update the config entries that describe state the model also holds."""
    config = dict(config)
    normalizer = model.normalizer
    if isinstance(normalizer, BertNormalizer):
        bert_values = {
            "do_lower_case": normalizer.lowercase,
            "strip_accents": normalizer.strip_accents,
            "tokenize_chinese_chars": normalizer.handle_chinese_chars,
        }
        for key, value in bert_values.items():
            if key in config:
                config[key] = value
    elif "do_lower_case" in config:
        config["do_lower_case"] = model.lowercases_input
    if "extra_ids" in config:
        config["extra_ids"] = sum(1 for token in model.vocabulary if _EXTRA_ID_PATTERN.fullmatch(token))
    if model.truncation is not None:
        truncation_side = model.truncation.direction.value.lower()
        if "truncation_side" in config or truncation_side != _RESOLVED_ATTRIBUTE_DEFAULTS["truncation_side"]:
            config["truncation_side"] = truncation_side
    return config


def _post_processor_tokens_changed(model: TokenizerModel, current: list[str] | None, attribute: str) -> bool:
    """Check whether the post-processor's bos or eos tokens differ from the ones it had when loaded."""
    if not model._transformers_config:
        return True
    original = getattr(model._original_tokenizer, attribute) or []
    return [model._content_history.get(token, token) for token in current or []] != original


def _post_processor_state(tokenizer: PreTrainedTokenizerFast) -> Any:
    """Return the post-processor of a transformers tokenizer, with a no-op template counted as none."""
    post_processor = tokenizer.backend_tokenizer.post_processor
    if post_processor is None:
        return None
    state = json.loads(post_processor.__getstate__())
    if state.get("type") == "TemplateProcessing" and not state.get("special_tokens"):
        return None
    return state


def _construct_with_post_processor_flags(
    tokenizer_class: type[PreTrainedTokenizerFast], kwargs: dict[str, Any], flag_kwargs: dict[str, Any]
) -> PreTrainedTokenizerFast:
    """Construct the tokenizer, passing the post-processor flags only if they keep its post-processor."""
    tokenizer = tokenizer_class(**kwargs)
    if not flag_kwargs:
        return tokenizer
    flagged = tokenizer_class(**kwargs, **flag_kwargs)
    if _post_processor_state(flagged) == _post_processor_state(tokenizer):
        return flagged
    logger.warning(f"Not passing {flag_kwargs} to transformers: they would replace the tokenizer's post-processor.")
    return tokenizer


def _backend_state(tokenizer: PreTrainedTokenizerFast) -> str:
    """Return the serialized backend tokenizer of a transformers tokenizer."""
    return tokenizer.backend_tokenizer.to_str()


def _reproduces(candidate: PreTrainedTokenizerFast, expected: PreTrainedTokenizerFast) -> bool:
    """Check whether a tokenizer has the same backend and length as the expected one."""
    return _backend_state(candidate) == _backend_state(expected) and len(candidate) == len(expected)


def _construct_original_class(
    original_class: type[PreTrainedTokenizerFast],
    generic: PreTrainedTokenizerFast,
    kwargs: dict[str, Any],
    flag_kwargs: dict[str, Any],
) -> PreTrainedTokenizerFast:
    """Construct the tokenizer with its original class, if that class keeps the backend unchanged after a reload."""
    fallback = f"using {type(generic).__name__} instead of {original_class.__name__}"
    try:
        tokenizer = _construct_with_post_processor_flags(original_class, kwargs, flag_kwargs)
    except Exception as error:  # noqa: BLE001
        logger.info(f"Construction failed, {fallback}: {error}")
        return generic
    if not _reproduces(tokenizer, generic):
        logger.info(f"Construction changes the tokenizer, {fallback}.")
        return generic
    try:
        with tempfile.TemporaryDirectory() as directory:
            tokenizer.save_pretrained(directory)
            reloaded = AutoTokenizer.from_pretrained(directory)
    except Exception as error:  # noqa: BLE001
        logger.info(f"Reloading failed, {fallback}: {error}")
        return generic
    if type(reloaded) is not original_class or not _reproduces(reloaded, generic):
        logger.info(f"Reloading changes the tokenizer, {fallback}.")
        return generic
    return tokenizer


def _construct(
    tokenizer_class: type[PreTrainedTokenizerFast] | None,
    original_class: type[PreTrainedTokenizerFast] | None,
    kwargs: dict[str, Any],
    flag_kwargs: dict[str, Any],
) -> PreTrainedTokenizerFast:
    """Construct the requested class, or else the original class if it is faithful, or else the generic class."""
    if tokenizer_class is not None:
        return _construct_with_post_processor_flags(tokenizer_class, kwargs, flag_kwargs)
    generic = _construct_with_post_processor_flags(PreTrainedTokenizerFast, kwargs, flag_kwargs)
    if original_class is None or original_class is type(generic):
        return generic
    return _construct_original_class(original_class, generic, kwargs, flag_kwargs)


def convert_transformers_tokenizer_to_model(  # noqa: C901  # Just complicated.
    cls: type[TokenizerModel], hf_tokenizer: PreTrainedTokenizerFast
) -> TokenizerModel:
    """Load a HuggingFace tokenizer from a local path or a model repo."""
    special_tokens = hf_tokenizer.special_tokens_map
    unk_token = special_tokens.get("unk_token", None)
    pad_token = special_tokens.get("pad_token", None)

    model = cls.from_tokenizer(hf_tokenizer.backend_tokenizer)

    if getattr(hf_tokenizer, "clean_up_tokenization_spaces", False):
        model.decoder = add_clean_up_tokenization_spaces(model.decoder)

    emulates_prefix_space = getattr(hf_tokenizer, "add_prefix_space", False) and not already_adds_prefix_space(
        model.pre_tokenizer
    )
    if emulates_prefix_space:
        model.normalizer = add_prepend_normalizer(model.normalizer, " ")

    if getattr(hf_tokenizer, "_should_update_post_processor", False):
        post_processor = model.post_processor
        if isinstance(post_processor, TemplatePostProcessor) and not post_processor.special_tokens:
            logger.warning(
                "The HuggingFace tokenizer had no post-processor, but transformers synthesized a "
                "no-op TemplateProcessing post-processor when loading it (a change in transformers>=5). "
                "Resetting Skeletoken's post_processor to None to match the original tokenizer."
            )
            model.post_processor = None

    if unk_token is not None and isinstance(unk_token, str):
        if model.unk_token is not None and model.unk_token != unk_token:
            logger.warning(
                f"Overriding existing unk_token '{model.unk_token}' with the one from "
                f"the HuggingFace tokenizer: '{unk_token}'."
            )
        if model.unk_token is None:
            logger.warning(
                "HuggingFace tokenizer defines an unk_token, but the Skeletoken model does not. "
                f"Setting it to '{unk_token}'."
            )
        model.unk_token = unk_token
    if pad_token is not None and isinstance(pad_token, str):
        if model.pad_token is not None and model.pad_token != pad_token:
            logger.warning(
                f"Overriding existing pad_token '{model.pad_token}' "
                f"with the one from the HuggingFace tokenizer: '{pad_token}'."
            )
        if model.pad_token is None:
            logger.warning(
                "HuggingFace tokenizer defines a pad_token, but the Skeletoken model does not. "
                f"Setting it to '{pad_token}'."
            )
        model.pad_token = pad_token
    if model.padding is not None:
        model.padding.direction = PaddingDirection(hf_tokenizer.padding_side.capitalize())

    model._transformers_config = extract_transformers_config(hf_tokenizer)
    model._original_class = type(hf_tokenizer)
    if emulates_prefix_space:
        model._transformers_config.pop("add_prefix_space", None)

    model_max_length = hf_tokenizer.model_max_length
    if model_max_length < _UNSET_MODEL_MAX_LENGTH:
        if model.truncation is None:
            model.truncation = Truncation(
                direction=TruncationDirection.RIGHT,
                max_length=model_max_length,
                strategy=TruncationStrategy.LONGEST_FIRST,
                stride=0,
            )
        else:
            model.truncation.max_length = model_max_length
    if model.truncation is not None:
        model.truncation.direction = TruncationDirection(hf_tokenizer.truncation_side.capitalize())

    return model


def load_transformers_model(cls: type[TokenizerModel], path: PathLike) -> TokenizerModel:  # pragma: nocover
    """Load a HuggingFace tokenizer from a local path or a model repo."""
    # transformers>=5's AutoTokenizer.from_pretrained stub returns TokenizersBackend |
    # SentencePieceBackend rather than PreTrainedTokenizerFast, even though
    # PreTrainedTokenizerFast is literally an alias for TokenizersBackend at runtime.
    # The mismatch (and whether it fires at all) depends on the installed transformers version.
    hf_tokenizer: PreTrainedTokenizerFast = AutoTokenizer.from_pretrained(path)  # type: ignore[assignment]
    return convert_transformers_tokenizer_to_model(cls, hf_tokenizer)


def convert_model_to_transformers_tokenizer(
    model: TokenizerModel, tokenizer_class: type[PreTrainedTokenizerFast] | None = None
) -> PreTrainedTokenizerFast:
    """Convert a TokenizerModel to a HuggingFace tokenizer."""
    model = model.deep_copy()
    pad_token = model.pad_token
    padding = model.padding
    if is_basic_padding(model.padding):
        # Unset the padding so it isn't baked into the tokenizer we hand to transformers.
        model.padding = None
    original_decoder = model.decoder
    model.decoder = strip_clean_up_tokenization_spaces(model.decoder)
    clean_up_tokenization_spaces = model.decoder != original_decoder
    tokenizer = model.to_tokenizer()
    padding_kwargs = to_transformers_padding_kwargs(padding)
    add_prefix_space = model.adds_prefix_space
    prefix_space_kwargs = {} if add_prefix_space is None else {"add_prefix_space": add_prefix_space}
    config_kwargs = _sync_config_with_model(_drop_missing_tokens(model._transformers_config, model.vocabulary), model)
    flag_kwargs = {name: config_kwargs.pop(name) for name in _POST_PROCESSOR_FLAGS if name in config_kwargs}
    kwargs = {
        **config_kwargs,
        "tokenizer_object": tokenizer,
        "clean_up_tokenization_spaces": clean_up_tokenization_spaces,
        **padding_kwargs,
        **prefix_space_kwargs,
    }
    tok = _construct(tokenizer_class, model._original_class, kwargs, flag_kwargs)
    if model.truncation is not None:
        tok.model_max_length = model.truncation.max_length
    tok.pad_token = pad_token
    tok.unk_token = model.unk_token
    if padding is not None:
        # transformers doesn't copy these from init_kwargs onto live attributes.
        tok.pad_to_multiple_of = padding.pad_to_multiple_of
        tok._pad_token_type_id = padding.pad_type_id
    if model.bos and _post_processor_tokens_changed(model, model.bos, "bos"):
        if len(model.bos) > 1:
            logger.warning(f"Tokenizer has multiple bos tokens: {model.bos}. Not setting it automatically.")
        else:
            tok.bos_token = model.bos[0]
    if model.eos and _post_processor_tokens_changed(model, model.eos, "eos"):
        if len(model.eos) > 1:
            logger.warning(f"Tokenizer has multiple eos tokens: {model.eos}. Not setting it automatically.")
        else:
            tok.eos_token = model.eos[0]

    return tok
