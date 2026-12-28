from __future__ import annotations

import copy
import functools
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tokenizers import AddedToken, Tokenizer
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from skeletoken.common import PathLike
from skeletoken.decoders import add_clean_up_tokenization_spaces, strip_clean_up_tokenization_spaces
from skeletoken.normalizers import add_prepend_normalizer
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


# The name of the generic class in every version of transformers.
_GENERIC_CLASS_NAME = "PreTrainedTokenizerFast"

_STANDARD_TOKEN_NAMES = frozenset(
    {"bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token"}
)

_TOKEN_COLLECTION_KEYS = frozenset(
    {"additional_special_tokens", "extra_special_tokens", "model_specific_special_tokens"}
)

# The files, besides tokenizer.json, that transformers reads tokenizer settings from.
_TRANSFORMERS_FILES = (
    "config.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "additional_chat_templates",
)

_POST_PROCESSOR_FLAGS = ("add_bos_token", "add_eos_token")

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


def has_transformers_files(path: Path) -> bool:
    """Whether a directory has files that transformers reads tokenizer settings from."""
    return any((path / name).exists() for name in _TRANSFORMERS_FILES)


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
        elif key in _TOKEN_COLLECTION_KEYS and isinstance(value, dict):
            config[key] = {name: _token_content(token) for name, token in value.items()}
        elif key in _TOKEN_COLLECTION_KEYS and isinstance(value, list | tuple):
            config[key] = [_token_content(token) for token in value]
    return copy.deepcopy(config)


def _drop_missing_tokens(config: dict[str, Any], vocabulary: dict[str, int]) -> dict[str, Any]:
    """Remove token-valued config entries whose tokens are no longer in the vocabulary."""
    result: dict[str, Any] = {}
    for key, value in config.items():
        if key.endswith("_token") and isinstance(value, str):
            if value in vocabulary:
                result[key] = value
        elif key in _TOKEN_COLLECTION_KEYS and isinstance(value, dict):
            result[key] = {name: token for name, token in value.items() if token in vocabulary}
        elif key in _TOKEN_COLLECTION_KEYS and isinstance(value, list):
            result[key] = [token for token in value if token in vocabulary]
        else:
            result[key] = value
    return result


def _sync_extra_ids(config: dict[str, Any]) -> dict[str, Any]:
    """Set `extra_ids`, if present, to the number of `<extra_id_*>` tokens in the config."""
    tokens = config.get("additional_special_tokens")
    if not config.get("extra_ids") or not isinstance(tokens, list):
        return config
    return {**config, "extra_ids": sum("<extra_id_" in token for token in tokens)}


def rename_tokens_in_config(config: dict[str, Any], renames: dict[str, str]) -> dict[str, Any]:
    """Rename tokens in the token-valued config entries."""
    result: dict[str, Any] = {}
    for key, value in config.items():
        if key.endswith("_token") and isinstance(value, str):
            result[key] = renames.get(value, value)
        elif key in _TOKEN_COLLECTION_KEYS and isinstance(value, dict):
            result[key] = {name: renames.get(token, token) for name, token in value.items()}
        elif key in _TOKEN_COLLECTION_KEYS and isinstance(value, list):
            result[key] = [renames.get(token, token) for token in value]
        else:
            result[key] = value
    return result


def sync_sequence_tokens(model: TokenizerModel) -> dict[str, Any]:
    """Return the transformers config, with bos and eos taken from the post-processor if it changed them."""
    config = dict(model._transformers_config)
    original = model._original_tokenizer
    for name, tokens, original_tokens in (("bos", model.bos, original.bos), ("eos", model.eos, original.eos)):
        if not tokens:
            continue
        if model._transformers_config and [model._content_history.get(t, t) for t in tokens] == original_tokens:
            continue
        if len(tokens) > 1:
            logger.warning(f"Tokenizer has multiple {name} tokens: {tokens}. Not setting it automatically.")
        else:
            config[f"{name}_token"] = tokens[0]
    return config


def _post_processor_state(tokenizer: Tokenizer) -> Any:
    """Return the state of the post-processor, with a no-op template counted as none."""
    post_processor = tokenizer.post_processor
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
    if _post_processor_state(flagged.backend_tokenizer) == _post_processor_state(tokenizer.backend_tokenizer):
        return flagged
    logger.warning(f"Not passing {flag_kwargs} to transformers: they would replace the tokenizer's post-processor.")
    return tokenizer


def _component_state(component: Any) -> Any:
    """Return the serialized state of a tokenizers component, or None."""
    return None if component is None else component.__getstate__()


def _pipeline_differences(tokenizer: Tokenizer, other: Tokenizer) -> list[str]:
    """Return the names of the components that differ between two tokenizers."""
    differences = [
        name
        for name in ("normalizer", "pre_tokenizer", "decoder")
        if _component_state(getattr(tokenizer, name)) != _component_state(getattr(other, name))
    ]
    if _post_processor_state(tokenizer) != _post_processor_state(other):
        differences.append("post_processor")
    state, other_state = json.loads(tokenizer.to_str()), json.loads(other.to_str())
    differences.extend(name for name in ("model", "added_tokens") if state[name] != other_state[name])
    return differences


def _restore_pipeline(tok: PreTrainedTokenizerFast, tokenizer: Tokenizer) -> None:
    """Reset the pipeline components that the transformers class changed."""
    backend = tok.backend_tokenizer
    for name in ("normalizer", "pre_tokenizer", "decoder"):
        component = getattr(tokenizer, name)
        if _component_state(getattr(backend, name)) != _component_state(component):
            setattr(backend, name, component)
    if _post_processor_state(backend) != _post_processor_state(tokenizer):
        backend.post_processor = tokenizer.post_processor


def _to_portable_config(config: dict[str, Any]) -> dict[str, Any]:
    """Convert a saved tokenizer config to one that transformers 4.x and 5.x can load as the generic class."""
    config = {**config, "tokenizer_class": _GENERIC_CLASS_NAME}
    if isinstance(config.get("extra_special_tokens"), list):
        config["additional_special_tokens"] = config.pop("extra_special_tokens")
    named_tokens = {
        name: token
        for name, token in config.items()
        if name.endswith("_token") and name not in _STANDARD_TOKEN_NAMES and isinstance(token, str)
    }
    if not config.get("extra_special_tokens"):
        # Some 5.x versions drop the list if the dict is also present, even if it is empty.
        if config.get("additional_special_tokens"):
            config.pop("extra_special_tokens", None)
        elif named_tokens:
            config["extra_special_tokens"] = named_tokens
    return config


def _save_pretrained_as_generic(
    tok: PreTrainedTokenizerFast, save_directory: PathLike, file_names: tuple[str, ...], *args: Any, **kwargs: Any
) -> tuple[str, ...]:
    """Make the saved config load as the generic class, then save the tokenizer files."""
    config_path = Path(file_names[0])
    config = _to_portable_config(json.loads(config_path.read_text(encoding="utf-8")))
    config_path.write_text(
        json.dumps(config, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return type(tok)._save_pretrained(tok, save_directory, file_names, *args, **kwargs)


def _added_special_tokens(tok: PreTrainedTokenizerFast, tokenizer: Tokenizer) -> dict[str, None]:
    """Map the names of special tokens that the transformers class added to the vocabulary to None."""
    vocabulary = tokenizer.get_vocab()
    return {
        name: None
        for name, token in tok.special_tokens_map.items()
        if isinstance(token, str) and token not in vocabulary
    }


def _construct_original_class(
    original_class: type[PreTrainedTokenizerFast], kwargs: dict[str, Any], flag_kwargs: dict[str, Any]
) -> PreTrainedTokenizerFast:
    """Construct the original class around the tokenizer, or the generic class if that fails."""
    tokenizer = kwargs["tokenizer_object"]
    try:
        tok = _construct_with_post_processor_flags(original_class, kwargs, flag_kwargs)
        if added := _added_special_tokens(tok, tokenizer):
            tok = _construct_with_post_processor_flags(original_class, {**kwargs, **added}, flag_kwargs)
        if tok.get_vocab() != tokenizer.get_vocab():
            raise ValueError("the class changes the vocabulary")
    except Exception as e:
        logger.warning(
            f"Could not construct {original_class.__name__}: {e}. Using {PreTrainedTokenizerFast.__name__} instead."
        )
        return _construct_with_post_processor_flags(PreTrainedTokenizerFast, kwargs, flag_kwargs)
    _restore_pipeline(tok, tokenizer)
    return tok


def convert_transformers_tokenizer_to_model(  # noqa: C901  # Just complicated.
    cls: type[TokenizerModel], hf_tokenizer: PreTrainedTokenizerFast
) -> TokenizerModel:
    """Create a TokenizerModel from a HuggingFace tokenizer instance."""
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
    if emulates_prefix_space:
        model._transformers_config.pop("add_prefix_space", None)
    if model.padding is not None:
        model._transformers_config.pop("padding_side", None)
        if "pad_to_multiple_of" in model._transformers_config:
            model.padding.pad_to_multiple_of = model._transformers_config.pop("pad_to_multiple_of")
        if "pad_token_type_id" in model._transformers_config:
            model.padding.pad_type_id = model._transformers_config.pop("pad_token_type_id")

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
        model._transformers_config.pop("truncation_side", None)

    model._original_class = type(hf_tokenizer)
    return model


def compare_to_saved_tokenizer(model: TokenizerModel, path: PathLike) -> tuple[str, list[str]]:
    """Load a saved tokenizer with AutoTokenizer, and return its class name and the components that differ."""
    loaded: PreTrainedTokenizerFast = AutoTokenizer.from_pretrained(str(path))  # type: ignore[assignment]
    expected = model.to_transformers(PreTrainedTokenizerFast)
    return type(loaded).__name__, _pipeline_differences(expected.backend_tokenizer, loaded.backend_tokenizer)


def warn_if_saved_tokenizer_differs(model: TokenizerModel, path: PathLike) -> None:
    """Log a warning if AutoTokenizer loads a saved tokenizer differently, or cannot load it."""
    try:
        class_name, differences = compare_to_saved_tokenizer(model, path)
    except Exception as e:
        logger.warning(f"AutoTokenizer could not load the tokenizer saved to '{path}': {e}")
        return
    if differences:
        logger.warning(
            f"AutoTokenizer loads the tokenizer saved to '{path}' as {class_name}, which changes: "
            f"{', '.join(differences)}. Load it with `PreTrainedTokenizerFast.from_pretrained` to keep it as saved."
        )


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
    truncation_kwargs = (
        {} if model.truncation is None else {"truncation_side": model.truncation.direction.value.lower()}
    )
    config_kwargs = _sync_extra_ids(_drop_missing_tokens(sync_sequence_tokens(model), model.vocabulary))
    flag_kwargs = {name: config_kwargs.pop(name) for name in _POST_PROCESSOR_FLAGS if name in config_kwargs}
    kwargs = {
        **config_kwargs,
        "tokenizer_object": tokenizer,
        "clean_up_tokenization_spaces": clean_up_tokenization_spaces,
        **padding_kwargs,
        **prefix_space_kwargs,
        **truncation_kwargs,
    }
    original_class = model._original_class
    if tokenizer_class is None and original_class not in (None, PreTrainedTokenizerFast):
        tok = _construct_original_class(original_class, kwargs, flag_kwargs)
    else:
        tok = _construct_with_post_processor_flags(tokenizer_class or PreTrainedTokenizerFast, kwargs, flag_kwargs)
    if tokenizer_class in (None, PreTrainedTokenizerFast):
        tok._save_pretrained = functools.partial(_save_pretrained_as_generic, tok)  # type: ignore[method-assign]
    if model.truncation is not None:
        tok.model_max_length = model.truncation.max_length
    tok.pad_token = pad_token
    tok.unk_token = model.unk_token
    if padding is not None:
        # transformers doesn't copy these from init_kwargs onto live attributes.
        tok.pad_to_multiple_of = padding.pad_to_multiple_of
        tok._pad_token_type_id = padding.pad_type_id

    return tok
