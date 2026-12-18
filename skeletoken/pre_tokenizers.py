from __future__ import annotations

from enum import Enum
from typing import Annotated, Any, Literal, TypeVar, overload

from pydantic import BaseModel, Field, PrivateAttr, field_validator
from tokenizers.pre_tokenizers import PreTokenizer as TokenizersPreTokenizer

from skeletoken.common import (
    Behavior,
    PrependScheme,
    RegexPattern,
    RegexType,
    StringPattern,
    coerce_string_regex_pattern,
)
from skeletoken.empty import empty_tokenizer


class PreTokenizerType(str, Enum):
    BERT_PRETOKENIZER = "BertPreTokenizer"
    BYTELEVEL = "ByteLevel"
    CHARDELIMITERSPLIT = "CharDelimiterSplit"
    DIGITS = "Digits"
    FIXEDLENGTH = "FixedLength"
    METASPACE = "Metaspace"
    PUNCTUATION = "Punctuation"
    SPLIT = "Split"
    WHITESPACE = "Whitespace"
    WHITESPACESPLIT = "WhitespaceSplit"
    UNICODESCRIPTS = "UnicodeScripts"
    SEQUENCE = "Sequence"


class PreTokenizerSequence(BaseModel):
    """A sequence of pretokenizers to be applied in order."""

    type: Literal[PreTokenizerType.SEQUENCE] = PreTokenizerType.SEQUENCE
    pretokenizers: list[PreTokenizer]

    @property
    def byte_pretokenizes(self) -> bool:
        """Check if the sequence contains a byte-level pretokenizer."""
        return any(x.byte_pretokenizes for x in self.pretokenizers)

    @property
    def splits(self) -> bool:
        """Check if any pretokenizer in the sequence splits."""
        return any(x.splits for x in self.pretokenizers)


class BasePretokenizer(BaseModel):
    """A base class for pretokenizers."""

    _byte_pretokenizes: bool = PrivateAttr(default=False)

    @property
    def byte_pretokenizes(self) -> bool:
        """Check if the pretokenizer produces byte-level tokens."""
        return self._byte_pretokenizes

    @property
    def splits(self) -> bool:
        """Most pretokenizers split."""
        return True


class BertPreTokenizer(BasePretokenizer):
    """The BERT pretokenizer.

    This pretokenizer splits on spaces and punctuation.
    Each occurrence of a punctuation character counts separately,

    so: ",,," will be pretokenized as [",", ",", ","], despite these
    not being separated by spaces.

    Attributes
    ----------
    type : Literal[PreTokenizerType.BERT_PRETOKENIZER]
        The type of the pretokenizer. This is always "BertPreTokenizer".

    """

    type: Literal[PreTokenizerType.BERT_PRETOKENIZER] = PreTokenizerType.BERT_PRETOKENIZER


class ByteLevelPreTokenizer(BasePretokenizer):
    """The pretokenizer used for BPE.

    This pretokenizer converts your input text into a sequence of byte-level tokens.
    These byte level tokens are not exactly the standard byte ranges, but a remapped
    version.

    This pretokenizer only splits, i.e., creates pre-tokens, if use_regex is set. Otherwise,
    it creates a single token, and should be accompanied by another pretokenizer.

    Attributes
    ----------
    type : Literal[PreTokenizerType.BYTELEVEL]
        The type of the pretokenizer. This is always "ByteLevel".
    add_prefix_space : bool
        Whether to add a space before the first token. This is desirable because it
        creates more correspondence between tokens.
    use_regex: bool
        Whether to use regex for splitting. If this is not set, no splitting is performed.
    trim_offsets: bool
        Doesn't do anything
    _byte_pretokenizes: bool
        Whether this pretokenizer produces byte-level tokens. This is always True.

    """

    type: Literal[PreTokenizerType.BYTELEVEL] = PreTokenizerType.BYTELEVEL
    add_prefix_space: bool
    use_regex: bool
    trim_offsets: bool
    _byte_pretokenizes: bool = PrivateAttr(default=True)

    @property
    def splits(self) -> bool:
        """Only splits if use_regex is True."""
        return self.use_regex


class CharDelimiterSplitPreTokenizer(BasePretokenizer):
    """Pretokenizes on a specific delimiter.

    The delimiter should be a single character, and can't be a regular expression.

    Attributes
    ----------
    type : Literal[PreTokenizerType.CHARDELIMITERSPLIT]
        The type of the pretokenizer. This is always "CharDelimiterSplit".
    delimiter : str
        The character to split on.

    """

    type: Literal[PreTokenizerType.CHARDELIMITERSPLIT] = PreTokenizerType.CHARDELIMITERSPLIT
    delimiter: str


class DigitsPreTokenizer(BasePretokenizer):
    """Split on digits.

    This tokenizer splits digits, and possibly sequences of digits, into tokens.

    Attributes
    ----------
    type : Literal[PreTokenizerType.DIGITS]
        The type of the pretokenizer. This is always "Digits".
    individual_digits : bool
        If set, this splits on individual digits. If not, this splits on groups of digits.
        e.g. "111" -> ["1", "1", "1"] if this is set.

    """

    #: The type of the pretokenizer.
    type: Literal[PreTokenizerType.DIGITS] = PreTokenizerType.DIGITS
    individual_digits: bool


class FixedLengthPreTokenizer(BasePretokenizer):
    """Pretokenizes into fixed length sequences.

    Attributes
    ----------
    type : Literal[PreTokenizerType.FIXEDLENGTH]
        The type of the pretokenizer. This is always "FixedLength".
    length : int
        The length of each sequence.

    """

    type: Literal[PreTokenizerType.FIXEDLENGTH] = PreTokenizerType.FIXEDLENGTH
    length: int


class MetaspacePreTokenizer(BasePretokenizer):
    """The metaspace pretokenizer.

    This tokenizer replaces the space character by a single character. This is usually
    `▁` (U+2581).

    Attributes
    ----------
    type : Literal[PreTokenizerType.METASPACE]
        The type of the pretokenizer. This is always "Metaspace".
    replacement : str
        The character to replace spaces with.
    prepend_scheme : PrependScheme
        The scheme to use for prepending the sequence.
        If this is set to `FIRST`, it will prepend the replacement character to the
        first token in the sequence.
    split : bool
        Whether to split the input text into tokens.
        The split is done on the specified replacement character, but the split character
        is kept during splitting, and prepended to the token.

    """

    type: Literal[PreTokenizerType.METASPACE] = PreTokenizerType.METASPACE
    replacement: str
    prepend_scheme: PrependScheme
    split: bool

    @property
    def splits(self) -> bool:
        """Splits if split is set to True."""
        return self.split


class PunctuationPreTokenizer(BasePretokenizer):
    """Splits on punctuation, e.g., most punctuation characters.

    Note that the behavior for this is weird for unicode punctuation.

    Attributes
    ----------
    type : Literal[PreTokenizerType.PUNCTUATION]
        The type of the pretokenizer. This is always "Punctuation".
    behavior : Behavior
        See the Behavior docstring for how this functions.

    """

    type: Literal[PreTokenizerType.PUNCTUATION] = PreTokenizerType.PUNCTUATION
    behavior: Behavior


class SplitPreTokenizer(BasePretokenizer):
    """Split a sequence on a specified pattern.

    The specified pattern can either be a regex or a string. The string and regex
    can be specified as follows:

    {"String": my_string}
    or
    {"Regex": my_regex}

    Or can be added directly as a string or a re.regex or regex.regex Pattern object.
    """

    type: Literal[PreTokenizerType.SPLIT] = PreTokenizerType.SPLIT
    pattern: StringPattern | RegexPattern
    behavior: Behavior
    invert: bool

    @field_validator("pattern", mode="before")
    @classmethod
    def _coerce_pattern(cls, v: Any) -> StringPattern | RegexPattern:
        return coerce_string_regex_pattern(v)

    @overload
    def __init__(
        self,
        *,
        pattern: str,
        behavior: Behavior,
        invert: bool,
        type: Literal[PreTokenizerType.SPLIT] = PreTokenizerType.SPLIT,
        **data: Any,
    ) -> None: ...

    @overload
    def __init__(
        self,
        *,
        pattern: RegexType,
        behavior: Behavior,
        invert: bool,
        type: Literal[PreTokenizerType.SPLIT] = PreTokenizerType.SPLIT,
        **data: Any,
    ) -> None: ...

    @overload
    def __init__(
        self,
        *,
        pattern: StringPattern | RegexPattern | dict[str, str],
        behavior: Behavior,
        invert: bool,
        type: Literal[PreTokenizerType.SPLIT] = PreTokenizerType.SPLIT,
        **data: Any,
    ) -> None: ...

    # Concrete implementation required by typing rules
    def __init__(self, **data: Any) -> None:
        """Initialize the split pretokenizer."""
        super().__init__(**data)


class WhitespacePreTokenizer(BasePretokenizer):
    r"""Splits using the following regex: "\w+|[^\w\s]+".

    This can be seen as a standard word-based splitter, very similar to the
    one used in older tokenizers.

    """

    type: Literal[PreTokenizerType.WHITESPACE] = PreTokenizerType.WHITESPACE


class WhitespaceSplitPreTokenizer(BasePretokenizer):
    """Literally only splits on whitespace.

    This isn't really desirable, and can be considered a variant of CharDelimiterSplit.

    Attributes
    ----------
    type : Literal[PreTokenizerType.WHITESPACESPLIT]
        The type of the pretokenizer. This is always "WhitespaceSplit".

    """

    type: Literal[PreTokenizerType.WHITESPACESPLIT] = PreTokenizerType.WHITESPACESPLIT


class UnicodeScriptsPreTokenizer(BasePretokenizer):
    """Splits when encountering a new Unicode script.

    This is interesting when training multilingual tokenizers, because this guarantees
    that the tokenizer will split on script and language boundaries.

    Attributes
    ----------
    type : Literal[PreTokenizerType.UNICODESCRIPTS]
        The type of the pretokenizer. This is always "UnicodeScripts".

    Examples
    --------
    >>> s = "hello, ごきげんよう?"
    >>> tokenizer = UnicodeScriptsPreTokenizer()
    >>> tokenizer.pre_tokenize_str(s)
    [('hello', (0, 5)), (', ', (5, 7)), ('ごきげんよう', (7, 13)), ('?', (13, 14))]

    """

    type: Literal[PreTokenizerType.UNICODESCRIPTS] = PreTokenizerType.UNICODESCRIPTS


PreTokenizer = (
    BertPreTokenizer
    | ByteLevelPreTokenizer
    | CharDelimiterSplitPreTokenizer
    | DigitsPreTokenizer
    | FixedLengthPreTokenizer
    | MetaspacePreTokenizer
    | PunctuationPreTokenizer
    | SplitPreTokenizer
    | WhitespacePreTokenizer
    | WhitespaceSplitPreTokenizer
    | UnicodeScriptsPreTokenizer
    | PreTokenizerSequence
)
PreTokenizerDiscriminator = Annotated[PreTokenizer, Field(discriminator="type")]


def get_metaspace(pre_tokenizer: PreTokenizerDiscriminator) -> str | None:
    """Get the metaspace token from a pre-tokenizer."""
    if isinstance(pre_tokenizer, PreTokenizerSequence):
        for pt in pre_tokenizer.pretokenizers:
            result = get_metaspace(pt)
            if result is not None:
                return result
    elif isinstance(pre_tokenizer, MetaspacePreTokenizer):
        return pre_tokenizer.replacement
    return None


def get_add_prefix_space(pre_tokenizer: PreTokenizerDiscriminator) -> bool | None:
    """Get the insert_prefix_space property from a pre-tokenizer."""
    byte_pre_tokenizer = get_pretokenizer_of_type(pre_tokenizer, ByteLevelPreTokenizer)
    return byte_pre_tokenizer.add_prefix_space if byte_pre_tokenizer else None


def already_adds_prefix_space(pre_tokenizer: PreTokenizerDiscriminator | None) -> bool:
    """Return whether the pre-tokenizer already adds a leading space on its own."""
    if pre_tokenizer is None:
        return False
    if get_add_prefix_space(pre_tokenizer):
        return True
    metaspace = get_pretokenizer_of_type(pre_tokenizer, MetaspacePreTokenizer)
    return metaspace is not None and metaspace.prepend_scheme != PrependScheme.NEVER


T = TypeVar("T")


def get_pretokenizer_of_type(pre_tokenizer: PreTokenizerDiscriminator, pretokenizer_type: type[T]) -> T | None:
    """Get a pretokenizer of a specific type."""
    if isinstance(pre_tokenizer, pretokenizer_type):
        return pre_tokenizer
    elif isinstance(pre_tokenizer, PreTokenizerSequence):
        for pt in pre_tokenizer.pretokenizers:
            if result := get_pretokenizer_of_type(pt, pretokenizer_type):
                return result
    return None


def remove_pretokenizer_of_type(
    pre_tokenizer: PreTokenizerDiscriminator, pretokenizer_type: type[Any]
) -> PreTokenizerDiscriminator | None:
    """Return the pre-tokenizer tree with all instances of a given type removed."""
    if isinstance(pre_tokenizer, pretokenizer_type):
        return None
    if isinstance(pre_tokenizer, PreTokenizerSequence):
        remaining = [
            result
            for pt in pre_tokenizer.pretokenizers
            if (result := remove_pretokenizer_of_type(pt, pretokenizer_type)) is not None
        ]
        if not remaining:
            return None
        if len(remaining) == 1:
            return remaining[0]
        return PreTokenizerSequence(pretokenizers=remaining)
    return pre_tokenizer


def to_tokenizers_pretokenizer(pre_tokenizer: PreTokenizerDiscriminator) -> TokenizersPreTokenizer:
    """Convert a skeletoken pretokenizer into a tokenizers pretokenizer."""
    if not isinstance(pre_tokenizer, BasePretokenizer | PreTokenizerSequence):
        raise ValueError(f"Cannot convert pretokenizer of type {type(pre_tokenizer)} to a tokenizers pretokenizer.")
    tokenizer = empty_tokenizer()
    tokenizer.pre_tokenizer = pre_tokenizer

    return tokenizer.to_tokenizer().pre_tokenizer
