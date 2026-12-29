from __future__ import annotations

import logging
from collections.abc import Sequence
from copy import copy
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast

from skeletoken.addedtoken import AddedTokens
from skeletoken.cache_utils import resets_preprocessor_cache, resets_tokenizer_cache
from skeletoken.clean import clean_vocabulary, find_unpreprocessable_tokens
from skeletoken.common import Behavior, PathLike, PrependScheme, StringPattern
from skeletoken.decoders import DecoderDiscriminator
from skeletoken.models import (
    MODELS_THAT_NEED_UNK,
    ModelDiscriminator,
    WordPiece,
    convert_to_greedy,
    convert_to_unigram,
    get_continuing_subword_prefix_token,
    set_continuing_subword_prefix_token,
    squared_length_scores,
)
from skeletoken.normalizers import (
    LowercaseNormalizer,
    NormalizerDiscriminator,
    NormalizerSequence,
)
from skeletoken.padding import FixedStrategy, Padding, PaddingDirection
from skeletoken.post_processors import (
    PostProcessorDiscriminator,
    PostProcessorSequence,
    get_bos_token_from_post_processor,
    get_eos_token_from_post_processor,
    get_prompt_from_post_processor,
    get_tokens_from_post_processor,
    maybe_replace_token_in_post_processor,
    resync_post_processor_ids,
    set_prompt_in_post_processor,
    unset_prompt_in_post_processor,
)
from skeletoken.pre_tokenizers import (
    ByteLevelPreTokenizer,
    FixedLengthPreTokenizer,
    MetaspacePreTokenizer,
    PreTokenizerDiscriminator,
    PreTokenizerSequence,
    SplitPreTokenizer,
    get_add_prefix_space,
    get_metaspace,
    get_pretokenizer_of_type,
    remove_pretokenizer_of_type,
)
from skeletoken.transformers_compat import (
    compare_to_saved_tokenizer,
    convert_model_to_transformers_tokenizer,
    convert_transformers_tokenizer_to_model,
    has_transformers_files,
    load_transformers_model,
    rename_tokens_in_config,
    warn_if_saved_tokenizer_differs,
)
from skeletoken.truncation import Truncation
from skeletoken.vocabulary import tokens_ordered_by_id

if TYPE_CHECKING:
    from skeletoken.model_delta import ModelDelta  # pragma: nocover
    from skeletoken.preprocessor import Preprocessor  # pragma: nocover

logger = logging.getLogger(__name__)

_BYTE_LEVEL_SPACE = "Ġ"


class TokenizerModel(BaseModel):
    model_config = ConfigDict(extra="allow")

    version: Literal["1.0"] = "1.0"
    truncation: Truncation | None = None
    padding: Padding | None = None
    added_tokens: AddedTokens = Field(default_factory=lambda: AddedTokens.model_validate([]))
    normalizer: NormalizerDiscriminator | None = None
    pre_tokenizer: PreTokenizerDiscriminator | None = None
    post_processor: PostProcessorDiscriminator | None = None
    decoder: DecoderDiscriminator | None = None
    model: ModelDiscriminator
    _original_tokenizer: TokenizerModel = PrivateAttr(init=False)
    _content_history: dict[str, str] = PrivateAttr(default_factory=dict)
    _original_class: type[PreTrainedTokenizerFast] | None = PrivateAttr(default=None)
    _transformers_config: dict[str, Any] = PrivateAttr(default_factory=dict)
    _preprocessor: Preprocessor | None = None
    _tokenizer: Tokenizer | None = None

    if not TYPE_CHECKING:

        def __setattr__(self, name: str, value: Any) -> None:
            """Set an attribute, and reset the caches if it is a field."""
            super().__setattr__(name, value)
            if name in type(self).model_fields:
                self._preprocessor = None
                self._tokenizer = None

    def deep_copy(self) -> TokenizerModel:
        """Return a deep copy of this TokenizerModel."""
        self._preprocessor = None
        self._tokenizer = None
        return self.model_copy(deep=True)

    def model_post_init(self, __context: dict[Any, Any]) -> None:  # noqa: C901
        """Post-initialization processing."""
        # Add any missing added tokens to the vocabulary.
        # Sort to fill up the vocabulary in order.
        for token in sorted(self.added_tokens.root, key=lambda x: x.id):
            # Get the content of the token
            content = token.content
            in_vocab = content in self.model.vocab.vocabulary
            if not in_vocab:
                logger.warning(f"Adding missing added token '{content}' to the vocabulary.")
                self._add_token_to_vocabulary(content, is_added_token=True)
                in_vocab = True
            # Retro-actively set the ID.
            if in_vocab:
                curr_id = token.id
                new_id = self.model.vocab[content]
                if curr_id != new_id:
                    logger.warning(
                        f"Updating ID of added token '{content}' from {curr_id} to {new_id} to match vocabulary index."
                    )
                token.id = new_id
        # Set the unk token and pad token again, to trigger validation
        # Edge cases include:
        # - pad/unk token is not in vocab
        # - pad token has incorrect id
        # - pad/unk token in vocab, but not a special token
        self.unk_token = self.unk_token
        self.pad_token = self.pad_token
        self._original_tokenizer = self.deep_copy()

    @property
    def tokenizer(self) -> Tokenizer:
        """Return the actual tokenizer."""
        if self._tokenizer is None:
            self._tokenizer = self.to_tokenizer()
        return self._tokenizer

    @property
    def preprocessor(self) -> Preprocessor:
        """Return a cached preprocessor."""
        # To avoid circular import
        from skeletoken.preprocessor import Preprocessor

        if self._preprocessor is None:
            self._preprocessor = Preprocessor.from_tokenizer_model(self)
        return self._preprocessor

    def add_addedtoken(
        self,
        token: str,
        is_special: bool = False,
        normalized: bool = False,
        single_word: bool = False,
        lstrip: bool = False,
        rstrip: bool = False,
    ) -> TokenizerModel:
        """Add an added token to the tokenizer model."""
        return self.add_addedtokens([token], is_special, normalized, single_word, lstrip, rstrip)

    def add_addedtokens(
        self,
        tokens: Sequence[str],
        is_special: bool = False,
        normalized: bool = False,
        single_word: bool = False,
        lstrip: bool = False,
        rstrip: bool = False,
    ) -> TokenizerModel:
        """Add multiple added tokens to the tokenizer model."""
        model = self.deep_copy()
        for token in tokens:
            model._add_token_to_vocabulary(token, is_added_token=True)
            model._turn_into_addedtoken(
                token,
                is_special=is_special,
                normalized=normalized,
                single_word=single_word,
                lstrip=lstrip,
                rstrip=rstrip,
            )

        model._remap_added_token_ids()
        return model

    def pad_vocabulary_to_multiple_of(self, token_prefix: str = "new_", n: int = 128) -> TokenizerModel:
        """Pad the vocabulary with added tokens so its size becomes a multiple of `n`.

        This is useful for GPU speedups, since embedding matrices are often more efficient
        when their size is a multiple of a certain number (e.g. 64, 128). The padding tokens
        are added as `AddedToken`s, so they don't become part of the merge table: they only
        exist to resize the embedding table.

        Parameters
        ----------
        token_prefix: str
            The prefix used to generate padding token names: `f"{token_prefix}{i}"`.
        n: int
            The multiple the vocabulary size should be padded to.

        Returns
        -------
        TokenizerModel
            The tokenizer model with the padding tokens added.

        """
        remainder = self.vocabulary_size % n
        if remainder == 0:
            return self.deep_copy()

        num_to_add = n - remainder
        vocabulary = self.vocabulary
        new_tokens: list[str] = []
        i = 0
        while len(new_tokens) < num_to_add:
            candidate = f"{token_prefix}{i}"
            if candidate not in vocabulary:
                new_tokens.append(candidate)
            i += 1

        return self.add_addedtokens(new_tokens, is_special=True)

    @resets_tokenizer_cache
    def _turn_into_addedtoken(
        self,
        token: str,
        is_special: bool = False,
        normalized: bool = False,
        single_word: bool = False,
        lstrip: bool = False,
        rstrip: bool = False,
    ) -> None:
        """Turn an existing token into an added token and add it to added_tokens."""
        if token not in self.model.vocab.vocabulary:
            raise ValueError(
                f"Token '{token}' not found in the vocabulary. Please add it first using "
                "`add_token_to_vocabulary` or `add_addedtoken`."
            )
        self.added_tokens.upsert_token(
            token,
            is_special=is_special,
            normalized=normalized,
            single_word=single_word,
            lstrip=lstrip,
            rstrip=rstrip,
            id=self.model.vocab[token],
        )

    def add_tokens_to_vocabulary(
        self, tokens: Sequence[str], preprocess_tokens: bool = True, is_initial: bool = True
    ) -> TokenizerModel:
        """Add multiple tokens to the vocabulary.

        This can be much faster than calling `add_token_to_vocabulary` multiple times,
        because the copy only happens once.

        Parameters
        ----------
        tokens: Sequence[str]
            The tokens to add.
        preprocess_tokens: bool
            Whether to preprocess the tokens (normalize, pretokenize) before adding them.
        is_initial: bool
            Whether the tokens should be treated as word-initial (e.g. get a leading "▁" for
            Metaspace-based models, or "Ġ" for byte-level BPE with add_prefix_space=True) or as
            a non-initial/continuation piece (e.g. get a leading "##" for WordPiece, or no "▁"/
            "Ġ" marker). Defaults to True, i.e. tokens are added as standalone words.

        Returns
        -------
        TokenizerModel
            The tokenizer model with the tokens added.

        """
        model = self.deep_copy()
        if preprocess_tokens:
            tokens = [self._preprocess_token(token, is_initial=is_initial) for token in tokens]

        for token in tokens:
            model._add_token_to_vocabulary(token, is_added_token=False)

        return model

    def add_token_to_vocabulary(
        self, token: str, preprocess_token: bool = True, is_initial: bool = True
    ) -> TokenizerModel:
        """Add a token to the tokenizer's vocabulary.

        See `add_tokens_to_vocabulary` for the meaning of `is_initial`.
        """
        return self.add_tokens_to_vocabulary([token], preprocess_tokens=preprocess_token, is_initial=is_initial)

    def _preprocess_token(self, token: str, is_initial: bool = True) -> str:
        """Preprocesses a token."""
        had_continuing_subword_prefix = not is_initial and self.preprocessor.continuing_subword_prefix is not None
        token_list = self.preprocessor.preprocess(
            token, had_initial_subword_prefix=is_initial, had_continuing_subword_prefix=had_continuing_subword_prefix
        )
        if len(token_list) > 1:
            tokens_formatted = [f" '{token}'" for token in token_list]
            token_list_string = f"{','.join(tokens_formatted)}".strip()
            raise ValueError(
                f"You tried to add the token '{token}' to the vocabulary, but during preprocessing, this got split into"
                f" the following tokens: ({token_list_string}). This token is not suitable for addition. Consider "
                "adding it as an added token."
            )
        if len(token_list) == 0:
            raise ValueError(f"The token {token} got removed during preprocessing.")
        new_token, *_ = token_list

        if token != new_token:
            logger.info(f"Preprocessed '{token}' into '{new_token}'.")

        return new_token

    @resets_tokenizer_cache
    def _add_token_to_vocabulary(self, token: str, is_added_token: bool = False) -> None:
        """Add a token to the vocabulary."""
        self.model.add_token(token, is_added_token=is_added_token)

    def replace_tokens_in_vocabulary(
        self,
        old_tokens: Sequence[str],
        new_tokens: Sequence[str],
        preprocess_tokens: bool = True,
        is_initial: bool = True,
    ) -> TokenizerModel:
        """Replace a list of tokens with another list of tokens.

        The lists need to be matched: for each index in `old_tokens`, we expect a new token in `new_tokens`.
        The `preprocess_tokens` flag only applies to the new tokens, as the old tokens have been preprocessed already.
        See `add_tokens_to_vocabulary` for the meaning of `is_initial`.

        This can be much faster than repeated calls to `replace_token_in_vocabulary`.
        """
        model = self.deep_copy()
        if len(old_tokens) != len(new_tokens):
            raise ValueError(
                "The lists of tokens need to be of the same length. "
                f"'old_tokens' is {len(old_tokens)} while 'new_tokens' is {len(new_tokens)}"
            )

        if preprocess_tokens:
            new_tokens = [self._preprocess_token(token, is_initial=is_initial) for token in new_tokens]

        # Strict = True is not really necessary.
        for old_token, new_token in zip(old_tokens, new_tokens, strict=True):
            model._replace_token_in_vocabulary(old_token, new_token)

        return model

    def replace_token_in_vocabulary(
        self, old_token: str, new_token: str, preprocess_token: bool = True, is_initial: bool = True
    ) -> TokenizerModel:
        """Replace a token with another one.

        The `preprocess_token` flag only applies to the new token, as the old token has been preprocessed already.
        See `add_tokens_to_vocabulary` for the meaning of `is_initial`.
        """
        return self.replace_tokens_in_vocabulary(
            [old_token], [new_token], preprocess_tokens=preprocess_token, is_initial=is_initial
        )

    def _record_rename(self, old_token: str, new_token: str) -> None:
        """Track that `old_token` became `new_token`, chaining through any prior rename."""
        self._content_history[new_token] = self._content_history.pop(old_token, old_token)

    @resets_tokenizer_cache
    def _replace_token_in_vocabulary(self, old_token: str, new_token: str, is_added_token: bool = False) -> None:
        """Replace a token with another one. It keeps the old index in the vocabulary."""
        self.model.replace_token(old_token, new_token, is_added_token=is_added_token)
        self._record_rename(old_token, new_token)
        self._transformers_config = rename_tokens_in_config(self._transformers_config, {old_token: new_token})
        self.added_tokens.maybe_replace_token(old_token, new_token)
        if self.post_processor is not None and old_token != new_token:
            self.post_processor = maybe_replace_token_in_post_processor(
                old_token, new_token, self.model.vocab[new_token], self.post_processor
            )
        if self.pad_token == old_token:
            self.pad_token = new_token
        if self.unk_token == old_token:
            self.unk_token = new_token

    @resets_tokenizer_cache
    def _remap_added_token_ids(self) -> None:
        """Remap the IDs of added tokens to match the vocabulary."""
        vocabulary = self.model.vocab.vocabulary
        for token in self.added_tokens.root:
            remapped = vocabulary[token.content]
            if token.id != remapped:
                logger.info(f"Remapping ID of added token '{token.content}' from {token.id} to {remapped}.")
                token.id = remapped
        self.pad_token = self.pad_token  # Trigger pad_token remapping
        if self.post_processor is not None:
            self.post_processor = resync_post_processor_ids(self.post_processor, vocabulary)

    def remove_token_from_vocabulary(self, token: str) -> TokenizerModel:
        """Remove a token from the vocabulary."""
        return self.remove_tokens_from_vocabulary([token])

    def remove_tokens_from_vocabulary(self, tokens: Sequence[str]) -> TokenizerModel:
        """Remove multiple tokens from the vocabulary.

        This is a convenience method that removes tokens from the vocabulary.
        Because removal requires compactifying the original vocabulary, this is more
        efficient than doing it in multiple passes.

        Parameters
        ----------
        tokens: Sequence[str]
            The sequence of tokens to remove from the vocabulary.

        Returns
        -------
        TokenizerModel
            The tokenizer model with the tokens removed.

        """
        model = self.deep_copy()

        return model._remove_tokens_from_vocabulary(tokens)

    @resets_tokenizer_cache
    def _remove_tokens_from_vocabulary(self, tokens: Sequence[str]) -> TokenizerModel:
        """In-place version of `remove_tokens_from_vocabulary`."""
        if self.post_processor is not None:
            referenced = get_tokens_from_post_processor(self.post_processor) & set(tokens)
            if referenced:
                raise ValueError(
                    f"Cannot remove tokens {sorted(referenced)}: they are referenced by the post-processor. "
                    "Update or remove the post-processor before removing these tokens."
                )
        unk_token = self.unk_token
        if unk_token is not None and unk_token in tokens:
            try:
                self.unk_token = None
            except ValueError:
                logger.warning(
                    f"Could not remove unknown token '{unk_token}' from vocabulary. "
                    f"You are using a {self.model.type.value} model, which does not support this."
                )
                tokens = [x for x in tokens if x != unk_token]
        pad_token = self.pad_token
        if pad_token is not None and pad_token in tokens:
            self.pad_token = None

        for token in tokens:
            self.added_tokens.maybe_remove_token(token)
        self.model.remove_tokens(tokens)
        self._remap_added_token_ids()

        return self

    def decase_vocabulary(self, keep: bool = False) -> TokenizerModel:
        """Decases the vocabulary.

        Parameters
        ----------
        keep: bool
            Whether to keep duplicates or remove them.

        Returns
        -------
        TokenizerModel
            The tokenizer model with a decased vocabulary.

        """
        model = self.deep_copy()
        if not model.lowercases_input:
            model._add_normalizer_inplace(LowercaseNormalizer())
        return model._consolidate(
            keep=keep,
            old_preprocessor=model.preprocessor,
            new_preprocessor=model.preprocessor,
        )

    def consolidate_vocabulary(self, keep: bool = False) -> TokenizerModel:
        """Consolidate the vocabulary.

        Consolidate reinterprets tokens according to the current pretokenization rules AND removes tokens that:
            1. can't be found by the current pretokenization/normalization
            2. collide with other tokens because of pretokenization or normalization

        An example of the former is adding a pretokenizer which splits on punctuation. For example, if we
        have "..." in the vocabulary, and add a pretokenizer that splits on punctuation, it will become
        impossible for "..." to be found. An example of the latter is when lowercase normalization is applied:
        e.g., let's say 'dog' and 'Dog' are in the vocabulary. When normalization is applied, these two tokens
        have the same form, and the latter one will be removed.

        Parameters
        ----------
        keep: bool
            If this is set, duplicates are kept, even though these tokens can't be found anymore. If this
            is set to False, your tokenizer will no longer match your model, and you should remap your models input
            embeddings to match.

        Returns
        -------
        TokenizerModel
            The tokenizer model with a pruned vocabulary.

        """
        model = self.deep_copy()
        return model._consolidate(
            keep=keep,
            old_preprocessor=model.preprocessor,
            new_preprocessor=model.preprocessor,
        )

    def remove_unpreprocessable_tokens(self) -> TokenizerModel:
        """Remove tokens whose current spelling can't be reproduced by preprocessing raw text.

        Unlike `consolidate_vocabulary`, this never reinterprets a token into a new spelling:
        a token is either left exactly as-is, or removed outright. For example, if 'A' would be
        reinterpreted as 'a' under the current normalizer, `consolidate_vocabulary` renames it to
        'a' (merging with any existing 'a'), while this method just removes 'A' and leaves the rest
        of the vocabulary untouched.

        Returns
        -------
        TokenizerModel
            The tokenizer model with the unpreprocessable tokens removed.

        """
        model = self.deep_copy()
        sorted_vocab = tokens_ordered_by_id(model.model.vocab.inverse_vocabulary)
        tokens_to_remove = find_unpreprocessable_tokens(sorted_vocab, model.added_tokens.root, model.preprocessor)
        return model._remove_tokens_from_vocabulary(tokens_to_remove)

    @resets_tokenizer_cache
    def _consolidate(
        self, keep: bool, old_preprocessor: Preprocessor, new_preprocessor: Preprocessor
    ) -> TokenizerModel:
        """Private method to prune the vocabulary."""
        # Use the gap-safe helper, not `self.sorted_vocabulary`: input tokenizers loaded
        # from disk aren't guaranteed to have contiguous vocabulary IDs.
        sorted_vocab = tokens_ordered_by_id(self.model.vocab.inverse_vocabulary)
        new_vocabulary = clean_vocabulary(
            sorted_vocab,
            self.added_tokens.root,
            old_preprocessor=old_preprocessor,
            new_preprocessor=new_preprocessor,
            keep=keep,
        )
        pad_token_update = None
        unk_token_update = None
        renames: dict[str, str] = {}
        for old_token, token in zip(sorted_vocab, new_vocabulary, strict=True):
            if token is None:
                continue
            renames[old_token] = token
            self._record_rename(old_token, token)
            self.added_tokens.maybe_replace_token(old_token, token)
            if self.post_processor is not None and old_token != token:
                self.post_processor = maybe_replace_token_in_post_processor(
                    old_token, token, self.model.vocab[old_token], self.post_processor
                )
            if self.pad_token == old_token:
                pad_token_update = token
            if self.unk_token == old_token:
                unk_token_update = token

        # This needs to be done in one go, because of merges.
        self.model.replace_vocabulary(new_vocabulary)
        self._transformers_config = rename_tokens_in_config(self._transformers_config, renames)
        if pad_token_update is not None:
            self.pad_token = pad_token_update
        if unk_token_update is not None:
            self.unk_token = unk_token_update
        self._remap_added_token_ids()
        return self

    def add_pre_tokenizer(self, pre_tokenizer: PreTokenizerDiscriminator, prefix: bool = False) -> TokenizerModel:
        """Add a pre-tokenizer to the tokenizer model."""
        model = self.deep_copy()
        model._add_pretokenizer_inplace(pre_tokenizer, prefix)
        return model

    @resets_preprocessor_cache
    def _add_pretokenizer_inplace(self, pre_tokenizer: PreTokenizerDiscriminator, prefix: bool) -> None:
        """Add a pre-tokenizer to the tokenizer model in place."""
        if self.pre_tokenizer is None:
            self.pre_tokenizer = pre_tokenizer
        elif isinstance(self.pre_tokenizer, PreTokenizerSequence):
            if prefix:
                self.pre_tokenizer.pretokenizers.insert(0, pre_tokenizer)
            else:
                self.pre_tokenizer.pretokenizers.append(pre_tokenizer)
        else:
            if prefix:
                self.pre_tokenizer = PreTokenizerSequence(pretokenizers=[pre_tokenizer, self.pre_tokenizer])
            else:
                self.pre_tokenizer = PreTokenizerSequence(pretokenizers=[self.pre_tokenizer, pre_tokenizer])

    def add_post_processor(self, post_processor: PostProcessorDiscriminator) -> TokenizerModel:
        """Add a post-processor to the tokenizer model."""
        model = self.deep_copy()
        model._add_post_processor_inplace(post_processor)
        model = model._add_tokens_from_post_processor()
        model._remap_added_token_ids()
        return model

    def _add_tokens_from_post_processor(self) -> TokenizerModel:
        """Adds tokens that are in the post processor as added tokens."""
        assert self.post_processor is not None
        missing = sorted(get_tokens_from_post_processor(self.post_processor) - set(self.vocabulary))
        if not missing:
            return self
        return self.add_addedtokens(missing, is_special=True)

    @resets_tokenizer_cache
    def _add_post_processor_inplace(self, post_processor: PostProcessorDiscriminator) -> None:
        """Add a post-processor to the tokenizer model in place."""
        if self.post_processor is None:
            self.post_processor = post_processor
        elif isinstance(self.post_processor, PostProcessorSequence):
            self.post_processor.processors.append(post_processor)
        else:
            self.post_processor = PostProcessorSequence(processors=[self.post_processor, post_processor])

    def add_normalizer(self, normalizer: NormalizerDiscriminator, prefix: bool = False) -> TokenizerModel:
        """Add a normalizer to the tokenizer model.

        Parameters
        ----------
        normalizer: NormalizerDiscriminator
            The normalizer to add.
        prefix: bool
            Whether to add the normalizer before the other normalizers.
            This can be useful if, for example, one of your normalizers performs
            a destructive transform.

        Returns
        -------
        TokenizerModel
            The tokenizer model with the added normalizer.

        """
        model = self.deep_copy()
        model._add_normalizer_inplace(normalizer, prefix)
        return model

    @resets_preprocessor_cache
    def _add_normalizer_inplace(self, normalizer: NormalizerDiscriminator, prefix: bool = False) -> None:
        if self.normalizer is None:
            self.normalizer = normalizer
        elif isinstance(self.normalizer, NormalizerSequence):
            if prefix:
                self.normalizer.normalizers.insert(0, normalizer)
            else:
                self.normalizer.normalizers.append(normalizer)
        else:
            if prefix:
                self.normalizer = NormalizerSequence(normalizers=[normalizer, self.normalizer])
            else:
                self.normalizer = NormalizerSequence(normalizers=[self.normalizer, normalizer])

    @classmethod
    def from_tokenizer(cls: type[TokenizerModel], tokenizer: Tokenizer) -> TokenizerModel:
        """Create a TokenizerModel from a Tokenizer instance."""
        return cls.from_string(tokenizer.to_str())

    @classmethod
    def from_pretrained(cls: type[TokenizerModel], path_or_repo: PathLike) -> TokenizerModel:
        """Create a TokenizerModel from a pretrained tokenizer."""
        path = Path(path_or_repo)
        if path.exists() and path.is_dir():
            if not (path / "tokenizer.json").exists() or has_transformers_files(path):
                try:
                    return cls.from_transformers(str(path))
                except Exception as e:
                    logger.info(f"Tried to load tokenizer as a Hugging Face tokenizer, but failed: {e}")
            if not (path / "tokenizer.json").exists():
                raise FileNotFoundError(
                    f"No tokenizer.json found in the directory: {path}. Please provide a valid path."
                )
            # If a tokenizer.json file exists, load it directly
            return cls.from_tokenizer(Tokenizer.from_file(str(path / "tokenizer.json")))
        elif path.exists() and path.is_file():
            return cls.from_tokenizer(Tokenizer.from_file(str(path)))

        return cls._load_remote(path_or_repo)  # pragma: nocover

    @classmethod
    def _load_remote(cls: type[TokenizerModel], path_or_repo: PathLike) -> TokenizerModel:  # pragma: nocover
        """Load a remote tokenizer from a HuggingFace repo."""
        try:
            return cls.from_transformers(str(path_or_repo))
        except Exception as e:
            logger.info(f"Tried to load tokenizer as a Hugging Face tokenizer, but failed: {e}")
        tokenizer = Tokenizer.from_pretrained(str(path_or_repo))

        return cls.from_tokenizer(tokenizer)

    @classmethod
    def from_string(cls: type[TokenizerModel], json_str: str) -> TokenizerModel:
        """Create a TokenizerModel from a JSON string."""
        return cls.model_validate_json(json_str)

    def to_tokenizer(self) -> Tokenizer:
        """Convert the TokenizerModel back to a Tokenizer instance."""
        return Tokenizer.from_str(self.model_dump_json())

    def make_model_greedy(self, max_input_chars_per_word: int = 100) -> TokenizerModel:
        """Convert the TokenizerModel to a greedy tokenizer model."""
        model = self.deep_copy()
        model.model = convert_to_greedy(model.model)
        assert isinstance(model.model, WordPiece)
        model.model.max_input_chars_per_word = max_input_chars_per_word
        model = model.add_pre_tokenizer(FixedLengthPreTokenizer(length=max_input_chars_per_word))
        return model

    @property
    def lowercases_input(self) -> bool:
        """Check if the tokenizer lowercases the input."""
        return self.normalizer is not None and self.normalizer.lowercases

    @property
    def transforms_into_bytes(self) -> bool:
        """Check if the tokenizer transforms the input into bytes.

        There's two ways this can happen:
            1. If the pretokenizer is a ByteLevelPreTokenizer.
            2. If the normalizer is a ByteLevelNormalizer.

        This is a bit more complicated, because the pretokenizer can be a sequence of pretokenizers,
        and the normalizer can also be a sequence of normalizers.
        """
        if self.pre_tokenizer is not None and self.pre_tokenizer.byte_pretokenizes:
            return True
        if self.normalizer is not None and self.normalizer.byte_normalizes:
            return True
        return False

    @property
    def eos(self) -> list[str] | None:
        """Get the end-of-sequence tokens."""
        if self.post_processor is None:
            return None
        return get_eos_token_from_post_processor(self.post_processor)

    @property
    def eos_ids(self) -> list[int] | None:
        """Get the end-of-sequence token ids."""
        if eos_tokens := self.eos:
            return self.tokens_to_ids(eos_tokens)
        return None

    @property
    def bos(self) -> list[str] | None:
        """Get the beginning-of-sequence tokens."""
        if self.post_processor is None:
            return None
        return get_bos_token_from_post_processor(self.post_processor)

    @property
    def bos_ids(self) -> list[int] | None:
        """Get the beginning-of-sequence token ids."""
        if bos_tokens := self.bos:
            return self.tokens_to_ids(bos_tokens)
        return None

    @property
    def splits(self) -> bool:
        """Whether the tokenizer can split the string somehow."""
        if self.pre_tokenizer is None:
            return False
        return self.pre_tokenizer.splits

    @property
    def continuing_subword_prefix(self) -> str | None:
        """Get the prefix token, if any."""
        return get_continuing_subword_prefix_token(self.model)

    @continuing_subword_prefix.setter
    def continuing_subword_prefix(self, prefix: str | None) -> None:
        """Set the continuing subword prefix and re-encode the vocabulary. `None` removes the prefix."""
        old_preprocessor = self.preprocessor
        self._preprocessor = None
        self._tokenizer = None
        set_continuing_subword_prefix_token(self.model, prefix or "")
        new_preprocessor = self.preprocessor
        self._consolidate(
            keep=True,
            old_preprocessor=old_preprocessor,
            new_preprocessor=new_preprocessor,
        )

    @property
    def initial_subword_prefix(self) -> str | None:
        """Get the initial subword prefix token, if any."""
        # Initial subword prefixes are not handled by the model, but added
        # by pretokenizers
        if self.transforms_into_bytes:
            return _BYTE_LEVEL_SPACE if self.adds_prefix_space else None
        if self.pre_tokenizer is None:
            return None
        return get_metaspace(self.pre_tokenizer)

    @initial_subword_prefix.setter
    def initial_subword_prefix(self, prefix: str | None) -> None:
        """Set the initial subword prefix and re-encode the vocabulary."""
        if self.transforms_into_bytes:
            logger.warning(
                "This tokenizer transforms its input into bytes, so the initial subword prefix is fixed to the "
                "byte representation of ' ' and cannot be changed."
            )
            return
        if prefix is not None and len(prefix) != 1:
            raise ValueError(f"The initial subword prefix must be a single character or None, got '{prefix}'.")

        old_preprocessor = self.preprocessor
        self._preprocessor = None
        self._tokenizer = None

        existing_metaspace = (
            get_pretokenizer_of_type(self.pre_tokenizer, MetaspacePreTokenizer)
            if self.pre_tokenizer is not None
            else None
        )
        if existing_metaspace is not None:
            if prefix is None:
                assert self.pre_tokenizer is not None
                self.pre_tokenizer = remove_pretokenizer_of_type(self.pre_tokenizer, MetaspacePreTokenizer)
            else:
                existing_metaspace.replacement = prefix
        elif prefix is not None:
            self._add_pretokenizer_inplace(
                MetaspacePreTokenizer(replacement=prefix, prepend_scheme=PrependScheme.ALWAYS, split=False),
                prefix=False,
            )

        new_preprocessor = self.preprocessor
        self._consolidate(
            keep=True,
            old_preprocessor=old_preprocessor,
            new_preprocessor=new_preprocessor,
        )

    @property
    def unk_token(self) -> str | None:
        """Get the unk token, if any."""
        return self.model.unk_token

    @unk_token.setter
    @resets_tokenizer_cache
    def unk_token(self, token: str | None) -> None:
        """Set the unk token of the tokenizer model."""
        old_unk_token = self.unk_token
        if token is None:
            if isinstance(self.model, MODELS_THAT_NEED_UNK):
                raise ValueError("Cannot unset unk_token for WordPiece or WordLevel models.")
            if old_unk_token is not None:
                logger.info(f"Removing unk_token '{self.model.unk_token}' from the tokenizer.")
            self.model.unk_token = None
            return
        # If the new token was not in vocab, set it.
        if token not in self.model.vocab:
            logger.info(f"Setting unk_token to '{token}' and adding it to the vocabulary.")
            self._add_token_to_vocabulary(token, is_added_token=True)
        # Upsert the token regardless. This is a no op if it is already set.
        index = self.model.vocab[token]
        self.added_tokens.upsert_token(token=token, id=index, is_special=True)

        # If old_unk_token did not exist or wasn't in vocab, don't do anything.
        if old_unk_token is not None:
            if self.post_processor is not None and old_unk_token != token:
                self.post_processor = maybe_replace_token_in_post_processor(
                    old_unk_token, token, self.vocabulary[token], self.post_processor
                )

        self.model.unk_token = token

    @property
    def pad_token(self) -> str | None:
        """Get the padding token, if any."""
        if self.padding is None:
            return None
        return self.padding.pad_token

    @pad_token.setter
    @resets_tokenizer_cache
    def pad_token(self, token: str | None) -> None:
        """Set the padding token of the tokenizer model."""
        if token is None:
            current_token = self.pad_token
            if current_token is not None:
                logger.info("Removing padding token from the tokenizer.")

            self.padding = None
            return
        # No padding module set
        if self.padding is None:
            logger.info(f"Setting padding token to '{token}' and creating a padding module.")
            if token not in self.model.vocab:
                self.model.vocab.add_token(token)
            index = self.model.vocab[token]
            self.padding = Padding(
                strategy=FixedStrategy(Fixed=0),
                direction=PaddingDirection.RIGHT,
                pad_to_multiple_of=None,
                pad_id=index,
                pad_type_id=0,
                pad_token=token,
            )
        elif token in self.model.vocab:
            logger.info(f"Changing padding token to existing token '{token}'.")
            self.padding.pad_id = self.model.vocab[token]
            self.padding.pad_token = token
        elif self.padding.pad_token in self.model.vocab:
            logger.info(f"Changing padding token to new token '{token}'.")
            old_pad_token = self.padding.pad_token
            self._replace_token_in_vocabulary(old_pad_token, token, is_added_token=True)
            self.padding.pad_token = token
        else:
            logger.info(f"Adding new pad token to vocabulary '{token}'.")
            self._add_token_to_vocabulary(token, is_added_token=True)
            self.padding.pad_id = self.vocabulary[token]
            self.padding.pad_token = token

        # We know token is in vocab here.
        self.added_tokens.upsert_token(token, id=self.vocabulary[token], is_special=True)

    @classmethod
    def from_transformers_tokenizer(cls: type[TokenizerModel], hf_tokenizer: PreTrainedTokenizerFast) -> TokenizerModel:
        """Create a TokenizerModel from a HuggingFace tokenizer instance."""
        return convert_transformers_tokenizer_to_model(cls, hf_tokenizer)

    @classmethod
    def from_transformers(cls, path: PathLike) -> TokenizerModel:  # pragma: nocover
        """Load a HuggingFace tokenizer from a local path or a model repo."""
        return load_transformers_model(cls, path)

    def to_transformers(self, tokenizer_class: type[PreTrainedTokenizerFast] | None = None) -> PreTrainedTokenizerFast:
        """Convert the TokenizerModel to a HuggingFace tokenizer."""
        return convert_model_to_transformers_tokenizer(self, tokenizer_class)

    def save_pretrained(
        self, path: PathLike, tokenizer_class: type[PreTrainedTokenizerFast] | None = None, verify: bool = True
    ) -> tuple[str, ...]:
        """Save the tokenizer model to a directory in the transformers format.

        If `verify` is True, a warning is logged if `AutoTokenizer` loads the saved tokenizer differently.
        """
        files = self.to_transformers(tokenizer_class).save_pretrained(str(path))
        if verify:
            warn_if_saved_tokenizer_differs(self, path)
        return files

    def verify_pretrained(self, path: PathLike) -> list[str]:
        """Return the components that differ when `AutoTokenizer` loads the tokenizer saved in a directory."""
        _, differences = compare_to_saved_tokenizer(self, path)
        return differences

    @property
    def model_delta(self) -> ModelDelta:
        """Get the model delta between the original tokenizer and the current one."""
        from skeletoken.model_delta import compute_model_delta

        return compute_model_delta(self._original_tokenizer, self)

    def tokens_to_ids(self, tokens: Sequence[str]) -> list[int]:
        """Convert a list of tokens to their corresponding IDs."""
        return [self.model.vocab[token] for token in tokens]

    def ids_to_tokens(self, ids: list[int]) -> list[str]:
        """Convert a list of IDs to their corresponding tokens."""
        inv_vocab = self.model.vocab.inverse_vocabulary
        return [inv_vocab[id] for id in ids]

    @property
    def vocabulary_size(self) -> int:
        """Get the size of the vocabulary."""
        return len(self.model.vocab)

    @property
    def vocabulary(self) -> dict[str, int]:
        """Get the vocabulary as a dictionary."""
        return self.model.vocab.vocabulary

    @property
    def sorted_vocabulary(self) -> list[str]:
        """Get the vocabulary tokens ordered by ascending ID."""
        return self.model.vocab.sorted_vocabulary

    @property
    def unk_token_id(self) -> int | None:
        """Get the ID of the unk token, if any."""
        unk_token = self.unk_token
        if unk_token is None:
            return None
        return self.model.vocab[unk_token]

    @property
    def pad_token_id(self) -> int | None:
        """Get the ID of the pad token, if any."""
        if self.pad_token is None:
            return None
        assert self.padding is not None
        return self.padding.pad_id

    @property
    def adds_prefix_space(self) -> bool | None:
        """Return True if the tokenizer inserts a prefix space.

        This property returns a `bool` if and only if it has a ByteLevelPreTokenizer. In any other case,
        None will be returned.
        """
        if self.pre_tokenizer is None:
            return None
        return get_add_prefix_space(self.pre_tokenizer)

    @adds_prefix_space.setter
    @resets_preprocessor_cache
    def adds_prefix_space(self, value: bool) -> None:
        """Set the prefix space."""
        if self.pre_tokenizer is None:
            raise ValueError("You are trying to set the prefix space, but don't have a pretokenizer.")
        relevant_tokenizer = get_pretokenizer_of_type(self.pre_tokenizer, ByteLevelPreTokenizer)
        if relevant_tokenizer is None:
            raise ValueError(
                "You are trying to set the prefix space, but your pretokenizer is not a ByteLevelPreTokenizer."
            )
        relevant_tokenizer.add_prefix_space = value

    def prune_added_tokens(self) -> TokenizerModel:
        """Prune all added tokens that don't play a role in the model."""
        # Collect all added tokens that are useful.
        tokens_to_keep: set[str] = set()
        if self.post_processor is not None:
            tokens_to_keep.update(get_tokens_from_post_processor(self.post_processor))
        if unk_token := self.unk_token:
            tokens_to_keep.add(unk_token)
        if pad_token := self.pad_token:
            tokens_to_keep.add(pad_token)

        added_tokens_to_remove = [
            token.content for token in self.added_tokens.root if token.content not in tokens_to_keep
        ]
        return self.remove_tokens_from_vocabulary(added_tokens_to_remove)

    def to_normal_form(self) -> TokenizerModel:
        """Convert the tokenizer model to a normal model."""
        model = self.deep_copy()

        if model.transforms_into_bytes:
            if model.adds_prefix_space is not None:
                model.adds_prefix_space = True
            return model
        model.initial_subword_prefix = " "
        if model.continuing_subword_prefix:
            model.continuing_subword_prefix = None

        return model

    def _remove_byte_level_spaces(self) -> None:
        """Remove byte-level spaces from the pre-tokenized input and the vocabulary, in place."""
        old_preprocessor = copy(self.preprocessor)
        old_preprocessor.initial_subword_prefix = _BYTE_LEVEL_SPACE
        if self.adds_prefix_space:
            self.adds_prefix_space = False
        self._add_pretokenizer_inplace(
            SplitPreTokenizer(pattern=StringPattern(String=_BYTE_LEVEL_SPACE), behavior=Behavior.REMOVED, invert=False),
            prefix=False,
        )
        self._consolidate(keep=False, old_preprocessor=old_preprocessor, new_preprocessor=self.preprocessor)

    def to_flota(self, with_prefix: bool = False) -> TokenizerModel:
        """Convert to a Unigram model that uses as few tokens as possible, and prefers longer tokens in a tie."""
        model = self.to_normal_form()
        model.model = convert_to_unigram(model.model, {})
        # This is necessary because FLOTA
        # requires start of word tokens to be preferred
        # over continuing tokens.
        if not with_prefix:
            is_byte_level = model.transforms_into_bytes
            prefix = _BYTE_LEVEL_SPACE if is_byte_level else model.initial_subword_prefix or ""
            vocab = model.vocabulary
            added_tokens = {token.content for token in model.added_tokens.root}
            duplicates = [
                token[len(prefix) :]
                for token in vocab
                if token.startswith(prefix) and len(token) > len(prefix) and token[len(prefix) :] in vocab
            ]
            duplicates = [token for token in duplicates if token not in added_tokens]
            if duplicates:
                model = model.remove_tokens_from_vocabulary(duplicates)
            if is_byte_level:
                model._remove_byte_level_spaces()
            else:
                model.initial_subword_prefix = None

        model.model = convert_to_unigram(model.model, squared_length_scores(model.sorted_vocabulary))
        return model

    @property
    def prompt(self) -> list[str] | None:
        """Return the currently set prompt tokens, inserted right before every sequence, if any."""
        return get_prompt_from_post_processor(self.post_processor)

    @prompt.setter
    @resets_tokenizer_cache
    def prompt(self, prompt: str | None) -> None:
        """Set or unset a prompt inserted right before every sequence.

        If the post-processor already inserts a beginning-of-sequence token (e.g. `[CLS]`), the
        prompt is inserted right after it, so every sequence starts with e.g. `[CLS] search query:`
        instead of just `[CLS]`. If there is no such token, a slot holding just the prompt is
        inserted at the front (of an existing TemplatePostProcessor, or a new one if there is none).
        The prompt is never reported as `bos`. Set to `None` to remove a previously set prompt.
        """
        if prompt is None:
            self.post_processor = unset_prompt_in_post_processor(self.post_processor)
        else:
            encoding = self.tokenizer.encode(prompt, add_special_tokens=False)
            self.post_processor = set_prompt_in_post_processor(
                self.post_processor, cast(list[str], encoding.tokens), cast(list[int], encoding.ids)
            )
