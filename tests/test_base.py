import copy
import json
import pickle
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from tokenizers import Tokenizer
from tokenizers.decoders import Fuse
from tokenizers.models import BPE as TokenizersBPE
from tokenizers.normalizers import Lowercase, Prepend
from tokenizers.pre_tokenizers import ByteLevel as TokenizersByteLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import BertProcessing, TemplateProcessing
from transformers import AutoTokenizer, PreTrainedTokenizerFast
from transformers.models.gpt2 import GPT2Tokenizer

from skeletoken.addedtoken import AddedTokens
from skeletoken.base import TokenizerModel
from skeletoken.common import PrependScheme
from skeletoken.merges import Merges
from skeletoken.models import BPE, ModelType, WordPiece, empty_model, squared_length_scores
from skeletoken.normalizers import (
    ByteLevelNormalizer,
    LowercaseNormalizer,
    NFKCNormalizer,
    Normalizer,
    NormalizerSequence,
    PrependNormalizer,
    ReplaceNormalizer,
)
from skeletoken.padding import FixedStrategy, Padding, PaddingDirection
from skeletoken.post_processors import (
    BertPostProcessor,
    ByteLevelPostProcessor,
    PostProcessorSequence,
    RobertaPostProcessor,
    SpecialTokenInfo,
    TemplatePostProcessor,
    Token,
    TokenSequence,
    TokenType,
)
from skeletoken.pre_tokenizers import (
    Behavior,
    BertPreTokenizer,
    ByteLevelPreTokenizer,
    DigitsPreTokenizer,
    FixedLengthPreTokenizer,
    MetaspacePreTokenizer,
    PreTokenizerSequence,
    SplitPreTokenizer,
    StringPattern,
    WhitespacePreTokenizer,
    WhitespaceSplitPreTokenizer,
    to_tokenizers_pretokenizer,
)
from skeletoken.transformers_compat import (
    _TRANSFORMERS_FILES,
    _drop_missing_tokens,
    _post_processor_state,
    _sync_extra_ids,
    _to_portable_config,
    extract_transformers_config,
)
from skeletoken.truncation import Truncation, TruncationDirection, TruncationStrategy
from skeletoken.vocabulary import Vocabulary
from tests.conftest import assert_bpe_merges_consistent, assert_vocabulary_consistent, call_tokenizer


def test_post_init(small_tokenizer_json: dict[str, Any]) -> None:
    """Test the post-initialization of the TokenizerModel."""
    # Remove UNK from the vocab
    small_tokenizer_json["model"]["vocab"].pop("[UNK]")
    # Remove UNK as an added token.
    small_tokenizer_json["added_tokens"] = []
    # Because the unk_token on the model is still [UNK], we will re-add it.
    model = TokenizerModel.model_validate(small_tokenizer_json)
    assert model.version == "1.0"
    assert model.model is not None
    assert isinstance(model.model, WordPiece)
    assert isinstance(model.added_tokens, AddedTokens)
    assert model.normalizer is None
    assert model.pre_tokenizer is None
    assert model.post_processor is None
    assert model.decoder is None
    assert model.unk_token == "[UNK]"
    assert "[UNK]" in model.model.vocab.vocabulary
    assert model.added_tokens.get_token("[UNK]") is not None


def test_add_addedtoken(small_tokenizer: Tokenizer) -> None:
    """Test the add_addedtoken functionality."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model = model.add_addedtoken("[OSTENTATIOUS]")
    # Test if it gets added to both the model and the vocabulary.
    assert model.added_tokens.get_token("[OSTENTATIOUS]") is not None
    assert "[OSTENTATIOUS]" in model.model.vocab


def test_turn_into_addedtoken(small_tokenizer: Tokenizer) -> None:
    """Test turning a regular token into an added token."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model = model.add_addedtoken("[OSTENTATIOUS]")
    # Should not crash, it is already an added token.
    model._turn_into_addedtoken("[OSTENTATIOUS]")
    # Should crash because it is not a regular token.
    with pytest.raises(ValueError):
        model._turn_into_addedtoken("bababbaa")


def test_pad_vocabulary_to_multiple_of(small_tokenizer: Tokenizer) -> None:
    """Test padding the vocabulary to a multiple of `n`."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    original_size = model.vocabulary_size
    assert original_size % 8 != 0

    padded = model.pad_vocabulary_to_multiple_of(n=8)
    assert padded.vocabulary_size % 8 == 0
    assert padded.vocabulary_size > original_size

    # The original model is untouched.
    assert model.vocabulary_size == original_size

    new_tokens = [token for token in padded.added_tokens.root if token.content.startswith("new_")]
    assert len(new_tokens) == padded.vocabulary_size - original_size
    for token in new_tokens:
        assert token.special
        assert token.content in padded.vocabulary

    assert_vocabulary_consistent(padded)
    call_tokenizer(padded)


def test_pad_vocabulary_to_multiple_of_noop(small_tokenizer: Tokenizer) -> None:
    """Test that no tokens are added when the vocabulary is already a multiple of `n`."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    n = model.vocabulary_size

    padded = model.pad_vocabulary_to_multiple_of(n=n)
    assert padded.vocabulary_size == model.vocabulary_size
    assert not [token for token in padded.added_tokens.root if token.content.startswith("new_")]


def test_pad_vocabulary_to_multiple_of_skips_existing_tokens(small_tokenizer: Tokenizer) -> None:
    """Test that padding skips candidate names that already exist in the vocabulary."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model = model.add_token_to_vocabulary("new_0", preprocess_token=False)
    original_size = model.vocabulary_size

    padded = model.pad_vocabulary_to_multiple_of(n=8)
    new_tokens = sorted(token.content for token in padded.added_tokens.root if token.content.startswith("new_"))
    assert "new_0" not in new_tokens
    assert len(new_tokens) == padded.vocabulary_size - original_size

    assert_vocabulary_consistent(padded)


def test_pad_vocabulary_to_multiple_of_does_not_add_merges() -> None:
    """Test that padding tokens are added as AddedTokens and never touch the BPE merge table."""
    vocab_tokens = list("abcdefghijklmnop") + ["ab", "cd"]
    bpe = BPE(
        vocab=Vocabulary({c: i for i, c in enumerate(vocab_tokens)}),
        merges=Merges([("a", "b"), ("c", "d")]),
        dropout=None,
        unk_token=None,
        continuing_subword_prefix="",
        end_of_word_suffix=None,
        fuse_unk=False,
        byte_fallback=False,
        ignore_merges=False,
    )
    model = TokenizerModel(model=bpe)
    assert isinstance(model.model, BPE)
    original_merges = list(model.model.merges.root)
    original_size = model.vocabulary_size

    padded = model.pad_vocabulary_to_multiple_of(n=32)
    assert padded.vocabulary_size == 32
    assert padded.vocabulary_size > original_size
    assert isinstance(padded.model, BPE)

    assert list(padded.model.merges.root) == original_merges

    assert_vocabulary_consistent(padded)
    assert_bpe_merges_consistent(padded)


def test_tokenizer_model_from_tokenizer(small_tokenizer: Tokenizer) -> None:
    """Test creating a TokenizerModel from a Tokenizer instance."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)

    assert model.version == "1.0"
    assert model.model is not None
    assert isinstance(model.model, WordPiece)
    assert isinstance(model.added_tokens, AddedTokens)
    assert model.normalizer is None
    assert model.pre_tokenizer is None
    assert model.post_processor is None
    assert model.decoder is None


def test_add_pre_tokenizer(small_tokenizer: Tokenizer) -> None:
    """Test adding a pre-tokenizer to the TokenizerModel."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)

    pre_tokenizer = ByteLevelPreTokenizer(add_prefix_space=True, use_regex=True, trim_offsets=True)
    model = model.add_pre_tokenizer(pre_tokenizer)

    # Tests removing None and adding a pre-tokenizer
    assert model.pre_tokenizer is not None
    assert isinstance(model.pre_tokenizer, ByteLevelPreTokenizer)

    model = model.add_pre_tokenizer(pre_tokenizer)

    # Tests adding a second pre-tokenizer and turning it into a sequence
    assert isinstance(model.pre_tokenizer, PreTokenizerSequence)
    assert len(model.pre_tokenizer.pretokenizers) == 2

    model = model.add_pre_tokenizer(pre_tokenizer)

    # Tests adding a third pre-tokenizer and keeping it as a sequence
    assert isinstance(model.pre_tokenizer, PreTokenizerSequence)
    assert len(model.pre_tokenizer.pretokenizers) == 3


def test_add_byte_pretokenizer(small_tokenizer: Tokenizer) -> None:
    """Test adding a byte-level pre-tokenizer to the TokenizerModel."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)

    pre_tokenizer = ByteLevelPreTokenizer(add_prefix_space=False, use_regex=True, trim_offsets=False)
    model = model.add_pre_tokenizer(pre_tokenizer)

    assert model.pre_tokenizer is not None
    assert isinstance(model.pre_tokenizer, ByteLevelPreTokenizer)

    model = model.add_pre_tokenizer(BertPreTokenizer(), prefix=True)

    assert isinstance(model.pre_tokenizer, PreTokenizerSequence)
    assert len(model.pre_tokenizer.pretokenizers) == 2
    assert isinstance(model.pre_tokenizer.pretokenizers[0], BertPreTokenizer)
    assert isinstance(model.pre_tokenizer.pretokenizers[1], ByteLevelPreTokenizer)

    model = model.add_pre_tokenizer(WhitespacePreTokenizer())

    assert isinstance(model.pre_tokenizer, PreTokenizerSequence)
    assert len(model.pre_tokenizer.pretokenizers) == 3

    assert isinstance(model.pre_tokenizer.pretokenizers[0], BertPreTokenizer)
    assert isinstance(model.pre_tokenizer.pretokenizers[1], ByteLevelPreTokenizer)
    assert isinstance(model.pre_tokenizer.pretokenizers[2], WhitespacePreTokenizer)

    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model = model.add_pre_tokenizer(BertPreTokenizer())

    assert model.pre_tokenizer is not None
    assert isinstance(model.pre_tokenizer, BertPreTokenizer)

    model = model.add_pre_tokenizer(WhitespacePreTokenizer())

    assert model.pre_tokenizer is not None
    assert isinstance(model.pre_tokenizer, PreTokenizerSequence)
    assert len(model.pre_tokenizer.pretokenizers) == 2
    assert isinstance(model.pre_tokenizer.pretokenizers[0], BertPreTokenizer)
    assert isinstance(model.pre_tokenizer.pretokenizers[1], WhitespacePreTokenizer)

    model = model.add_pre_tokenizer(FixedLengthPreTokenizer(length=10))

    assert isinstance(model.pre_tokenizer, PreTokenizerSequence)
    assert len(model.pre_tokenizer.pretokenizers) == 3
    assert isinstance(model.pre_tokenizer.pretokenizers[0], BertPreTokenizer)
    assert isinstance(model.pre_tokenizer.pretokenizers[1], WhitespacePreTokenizer)
    assert isinstance(model.pre_tokenizer.pretokenizers[2], FixedLengthPreTokenizer)

    model = model.add_pre_tokenizer(FixedLengthPreTokenizer(length=50), prefix=True)

    assert isinstance(model.pre_tokenizer, PreTokenizerSequence)
    assert len(model.pre_tokenizer.pretokenizers) == 4
    assert isinstance(model.pre_tokenizer.pretokenizers[0], FixedLengthPreTokenizer)
    assert isinstance(model.pre_tokenizer.pretokenizers[1], BertPreTokenizer)
    assert isinstance(model.pre_tokenizer.pretokenizers[2], WhitespacePreTokenizer)
    assert isinstance(model.pre_tokenizer.pretokenizers[3], FixedLengthPreTokenizer)


def test_add_normalizer(small_tokenizer: Tokenizer) -> None:
    """Test adding a normalizer to the TokenizerModel."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)

    normalizer = ByteLevelNormalizer()
    model = model.add_normalizer(normalizer)

    # Tests removing None and adding a normalizer
    assert model.normalizer is not None
    assert isinstance(model.normalizer, ByteLevelNormalizer)

    model = model.add_normalizer(normalizer)

    # Tests adding a second normalizer and turning it into a sequence
    assert isinstance(model.normalizer, NormalizerSequence)
    assert len(model.normalizer.normalizers) == 2

    model = model.add_normalizer(normalizer)

    # Tests adding a third normalizer and keeping it as a sequence
    assert isinstance(model.normalizer, NormalizerSequence)
    assert len(model.normalizer.normalizers) == 3

    model = model.add_normalizer(LowercaseNormalizer(), prefix=True)

    # Tests adding a third normalizer and keeping it as a sequence
    assert isinstance(model.normalizer, NormalizerSequence)
    assert len(model.normalizer.normalizers) == 4
    assert isinstance(model.normalizer.normalizers[0], LowercaseNormalizer)


def test_add_normalizer_prefix(small_tokenizer: Tokenizer) -> None:
    """Add a normalizer prefix."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)

    normalizer: Normalizer = ByteLevelNormalizer()
    model = model.add_normalizer(normalizer, prefix=True)

    # Tests removing None and adding a normalizer
    assert model.normalizer is not None
    assert isinstance(model.normalizer, ByteLevelNormalizer)

    normalizer = LowercaseNormalizer()
    model = model.add_normalizer(normalizer, prefix=True)

    # Tests adding a second normalizer and keeping it as a sequence
    assert isinstance(model.normalizer, NormalizerSequence)
    assert len(model.normalizer.normalizers) == 2
    assert isinstance(model.normalizer.normalizers[0], LowercaseNormalizer)
    assert isinstance(model.normalizer.normalizers[1], ByteLevelNormalizer)

    normalizer = NFKCNormalizer()
    model = model.add_normalizer(normalizer, prefix=False)

    # Tests adding a third normalizer and keeping it as a sequence
    assert isinstance(model.normalizer, NormalizerSequence)
    assert len(model.normalizer.normalizers) == 3
    assert isinstance(model.normalizer.normalizers[0], LowercaseNormalizer)
    assert isinstance(model.normalizer.normalizers[1], ByteLevelNormalizer)
    assert isinstance(model.normalizer.normalizers[2], NFKCNormalizer)


def test_add_processor(small_tokenizer: Tokenizer) -> None:
    """Test adding a post-processor to the TokenizerModel."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)

    post_processor = ByteLevelPostProcessor(add_prefix_space=True, trim_offsets=True, use_regex=True)
    model = model.add_post_processor(post_processor)

    # Tests removing None and adding a post-processor
    assert model.post_processor is not None
    assert isinstance(model.post_processor, ByteLevelPostProcessor)

    model = model.add_post_processor(post_processor)

    # Tests adding a second post-processor and turning it into a sequence
    assert isinstance(model.post_processor, PostProcessorSequence)
    assert len(model.post_processor.processors) == 2

    model = model.add_post_processor(post_processor)

    # Tests adding a third post-processor and keeping it as a sequence
    assert isinstance(model.post_processor, PostProcessorSequence)
    assert len(model.post_processor.processors) == 3

    call_tokenizer(model)


def test_from_pretrained(small_tokenizer: Tokenizer) -> None:
    """Test creating a TokenizerModel from a pretrained tokenizer."""
    with pytest.raises(FileNotFoundError), TemporaryDirectory() as tempdir:
        model = TokenizerModel.from_pretrained(tempdir)

    with TemporaryDirectory() as temp_dir:
        small_tokenizer.save(f"{temp_dir}/tokenizer.json")

        model = TokenizerModel.from_pretrained(f"{temp_dir}/tokenizer.json")

        assert model.version == "1.0"
        assert model.model is not None
        assert isinstance(model.model, WordPiece)
        assert isinstance(model.added_tokens, AddedTokens)
        assert model.normalizer is None
        assert model.pre_tokenizer is None
        assert model.post_processor is None
        assert model.decoder is None

        model = TokenizerModel.from_pretrained(temp_dir)

        assert model.version == "1.0"
        assert model.model is not None
        assert isinstance(model.model, WordPiece)
        assert isinstance(model.added_tokens, AddedTokens)
        assert model.normalizer is None
        assert model.pre_tokenizer is None
        assert model.post_processor is None
        assert model.decoder is None


def test_from_pretrained_falls_back_when_transformers_loading_fails(
    small_tokenizer: Tokenizer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test that from_pretrained loads tokenizer.json directly when the transformers path fails."""

    def _raise(cls: type[TokenizerModel], path: Any) -> TokenizerModel:
        raise ValueError("simulated transformers loading failure")

    monkeypatch.setattr(TokenizerModel, "from_transformers", classmethod(_raise))

    with TemporaryDirectory() as temp_dir:
        small_tokenizer.save(f"{temp_dir}/tokenizer.json")
        (Path(temp_dir) / "config.json").write_text("{}", encoding="utf-8")

        model = TokenizerModel.from_pretrained(temp_dir)

        assert model.version == "1.0"
        assert isinstance(model.model, WordPiece)
        assert isinstance(model.added_tokens, AddedTokens)


def test_from_pretrained_without_transformers_files(
    small_tokenizer: Tokenizer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A tokenizer.json without transformers files next to it is loaded without transformers."""

    def _fail(cls: type[TokenizerModel], path: Any) -> TokenizerModel:
        pytest.fail("transformers was used")

    monkeypatch.setattr(TokenizerModel, "from_transformers", classmethod(_fail))
    directory = tmp_path / "llama"
    directory.mkdir()
    small_tokenizer.save(str(directory / "tokenizer.json"))
    (directory / "README.md").write_text("# llama", encoding="utf-8")
    model = TokenizerModel.from_pretrained(directory)
    expected = TokenizerModel.from_tokenizer(small_tokenizer)
    assert model.model_dump() == expected.model_dump()


@pytest.mark.parametrize("name", _TRANSFORMERS_FILES)
def test_from_pretrained_with_transformers_files(
    name: str, small_tokenizer: Tokenizer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A tokenizer.json with a transformers file next to it is loaded with transformers."""
    expected = TokenizerModel.from_tokenizer(small_tokenizer)
    monkeypatch.setattr(TokenizerModel, "from_transformers", classmethod(lambda cls, path: expected))
    small_tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / name).touch()
    assert TokenizerModel.from_pretrained(tmp_path) is expected


def test_from_pretrained_without_tokenizer_json(
    small_tokenizer: Tokenizer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A directory without a tokenizer.json is loaded with transformers."""
    expected = TokenizerModel.from_tokenizer(small_tokenizer)
    monkeypatch.setattr(TokenizerModel, "from_transformers", classmethod(lambda cls, path: expected))
    (tmp_path / "vocab.txt").touch()
    assert TokenizerModel.from_pretrained(tmp_path) is expected


def test_make_greedy(small_tokenizer: Tokenizer) -> None:
    """Test whether the make greedy function works."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model = model.add_pre_tokenizer(ByteLevelPreTokenizer(add_prefix_space=True, use_regex=True, trim_offsets=True))
    model = model.make_model_greedy()
    assert model.model.type == ModelType.WORDPIECE
    call_tokenizer(model)
    pre_tok_length = None
    if model.pre_tokenizer is not None:
        if isinstance(model.pre_tokenizer, PreTokenizerSequence):
            for pt in model.pre_tokenizer.pretokenizers:
                if isinstance(pt, FixedLengthPreTokenizer):
                    pre_tok_length = pt.length
        elif isinstance(model.pre_tokenizer, FixedLengthPreTokenizer):
            pre_tok_length = model.pre_tokenizer.length
    assert pre_tok_length is not None
    assert pre_tok_length == model.model.max_input_chars_per_word


def test_lowercase(small_tokenizer: Tokenizer) -> None:
    """Tests whether the model performs the lowercase test correctly."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    assert not model.lowercases_input
    model.normalizer = LowercaseNormalizer()
    assert model.lowercases_input
    assert model.lowercases_input == model.normalizer._lowercases

    call_tokenizer(model)


def test_byte_normalizes(small_tokenizer: Tokenizer) -> None:
    """Tests whether the model performs byte normalization correctly."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    assert not model.transforms_into_bytes
    model.normalizer = ByteLevelNormalizer()
    assert model.transforms_into_bytes
    model.normalizer = None
    model.pre_tokenizer = ByteLevelPreTokenizer(add_prefix_space=True, use_regex=True, trim_offsets=False)
    assert model.transforms_into_bytes

    call_tokenizer(model)


def test_remove_token(small_tokenizer: Tokenizer) -> None:
    """Test removing a token from the vocabulary."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model = model.remove_token_from_vocabulary("a")
    with pytest.raises(ValueError):
        model = model.remove_token_from_vocabulary("a")
    assert "a" not in model.model.vocab.vocabulary

    call_tokenizer(model)


def test_add_token(small_tokenizer: Tokenizer) -> None:
    """Test adding a token to the vocabulary."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    with pytest.raises(ValueError):
        model = model.add_token_to_vocabulary("a")
    model = model.add_token_to_vocabulary("new_token")
    assert "new_token" in model.model.vocab.vocabulary

    call_tokenizer(model)


def test_replace_token(small_tokenizer: Tokenizer) -> None:
    """Test replace token interface."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    with pytest.raises(ValueError):
        model = model.replace_token_in_vocabulary("a", "b")
    model = model.replace_token_in_vocabulary("b", "x")
    assert "b" not in model.model.vocab.vocabulary
    assert "x" in model.model.vocab.vocabulary

    call_tokenizer(model)


def test_replace_unk_and_pad_token(small_tokenizer: Tokenizer) -> None:
    """Test replace token interface."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model.unk_token = "a"
    model = model.replace_token_in_vocabulary("a", "x")
    assert model.unk_token == "x"

    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model.pad_token = "a"
    model = model.replace_token_in_vocabulary("a", "x")
    assert model.pad_token == "x"

    call_tokenizer(model)


def test_replace_token_template(small_tokenizer: Tokenizer) -> None:
    """Test replace token interface."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    t = SpecialTokenInfo(id="bos", ids=[1], tokens=["a"])
    s = {"bos": t}
    tok = Token(id="bos", type_id=0, type=TokenType.SPECIAL)
    seq = Token(id="A", type_id=0, type=TokenType.SEQUENCE)
    seq2 = Token(id="B", type_id=1, type=TokenType.SEQUENCE)
    sequence = TokenSequence((tok, seq, tok))
    pair_seq = TokenSequence((tok, seq, tok, seq2, tok))
    model.post_processor = TemplatePostProcessor(special_tokens=s, single=sequence, pair=pair_seq)
    with pytest.raises(ValueError):
        model = model.replace_token_in_vocabulary("a", "b")
    model = model.replace_token_in_vocabulary("b", "x")
    assert "b" not in model.model.vocab.vocabulary
    assert "x" in model.model.vocab.vocabulary

    call_tokenizer(model)


def test_decase_vocabulary(small_tokenizer: Tokenizer) -> None:
    """Test the decasing of the vocabulary."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model.added_tokens = AddedTokens([])
    model = model.decase_vocabulary()
    # This tokenizer does not assign any special tokens, so this is true.
    if isinstance(model.normalizer, NormalizerSequence):
        assert any(isinstance(norm, LowercaseNormalizer) for norm in model.normalizer.normalizers)
    else:
        assert isinstance(model.normalizer, LowercaseNormalizer)
        assert model.model.vocab.sorted_vocabulary == [
            "[pad]",
            "[sep]",
            "[unk]",
            "[cls]",
            "[mask]",
            "a",
            "b",
            "c",
            "d",
            " ",
            "f",
        ]
    call_tokenizer(model)


def test_decase_vocabulary_with_added_token(small_tokenizer: Tokenizer) -> None:
    """Test the decasing of the vocabulary."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model = model.add_addedtoken("ADD", is_special=False, normalized=True)
    model = model.add_addedtoken("ADD_KEEP", is_special=False, normalized=False)
    model = model.decase_vocabulary(keep=True)
    # This tokenizer does not assign any special tokens, so this is true.
    # Added tokens are matched against raw input before the normalizer/pretokenizer ever run,
    # so their content stays unchanged regardless of `normalized`.
    assert model.model.vocab.sorted_vocabulary == [
        "[pad]",
        "[sep]",
        "[UNK]",
        "[cls]",
        "[mask]",
        "a",
        "b",
        "c",
        "d",
        " ",
        "F",
        "ADD",
        "ADD_KEEP",
    ]

    call_tokenizer(model)


def test_eos(small_tokenizer: Tokenizer) -> None:
    """Test getting the eos token."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    assert model.eos is None
    model.post_processor = ByteLevelPostProcessor(add_prefix_space=True, trim_offsets=True, use_regex=True)
    assert model.eos is None
    model.post_processor = None
    model.post_processor = RobertaPostProcessor(
        sep=("[SEP]", 1), cls=("[CLS]", 0), trim_offsets=True, add_prefix_space=False
    )
    assert model.eos == ["[SEP]"]
    model.post_processor = None
    model.post_processor = BertPostProcessor(sep=("[SEP]", 1), cls=("[CLS]", 0))
    assert model.eos == ["[SEP]"]
    model.post_processor = PostProcessorSequence(
        processors=[
            RobertaPostProcessor(sep=("[SEP]", 1), cls=("[CLS]", 0), trim_offsets=True, add_prefix_space=False),
            BertPostProcessor(sep=("[SEP]", 1), cls=("[CLS]", 0)),
        ]
    )
    assert model.eos == ["[SEP]"]

    call_tokenizer(model)


def test_bos(small_tokenizer: Tokenizer) -> None:
    """Test getting the eos token."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    assert model.bos is None
    model.post_processor = ByteLevelPostProcessor(add_prefix_space=True, trim_offsets=True, use_regex=True)
    assert model.bos is None
    model.post_processor = None
    model.post_processor = RobertaPostProcessor(
        sep=("[SEP]", 1), cls=("[CLS]", 0), trim_offsets=True, add_prefix_space=False
    )
    assert model.bos == ["[CLS]"]
    model.post_processor = None
    model.post_processor = BertPostProcessor(sep=("[SEP]", 1), cls=("[CLS]", 0))
    assert model.bos == ["[CLS]"]
    model.post_processor = PostProcessorSequence(
        processors=[
            RobertaPostProcessor(sep=("[SEP]", 1), cls=("[CLS]", 0), trim_offsets=True, add_prefix_space=False),
            BertPostProcessor(sep=("[SEP]", 1), cls=("[CLS]", 0)),
        ]
    )
    assert model.bos == ["[CLS]"]

    call_tokenizer(model)


def test_prompt_incompatible_post_processor(small_tokenizer: Tokenizer) -> None:
    """Test that setting a prompt raises for post-processor types that cannot hold one."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model.post_processor = RobertaPostProcessor(
        sep=("[SEP]", 1), cls=("[CLS]", 3), trim_offsets=True, add_prefix_space=False
    )
    assert model.prompt is None

    with pytest.raises(ValueError):
        model.prompt = "search query:"


def test_set_prompt_inserts_slot_when_no_post_processor(small_tokenizer: Tokenizer) -> None:
    """Test that setting a prompt with no post-processor at all creates one, and unsetting reverts it."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model = model.add_pre_tokenizer(WhitespaceSplitPreTokenizer())
    assert model.post_processor is None
    assert model.prompt is None

    # Unsetting when nothing was ever set is a no-op.
    model.prompt = None
    assert model.post_processor is None

    model.prompt = "a b c"
    assert model.prompt == ["a", "b", "c"]
    assert model.bos is None
    assert model.bos_ids is None
    encoding = model.tokenizer.encode("a")
    assert encoding.tokens == ["a", "b", "c", "a"]

    # Re-setting an already-synthetic prompt-only slot replaces it outright.
    model.prompt = "b"
    assert model.prompt == ["b"]
    assert model.bos is None

    # Unsetting fully reverts to having no post-processor at all.
    model.prompt = None
    assert model.prompt is None
    assert model.post_processor is None
    encoding = model.tokenizer.encode("a")
    assert encoding.tokens == ["a"]

    call_tokenizer(model)


def test_set_prompt_inserts_slot_when_template_has_no_bos(small_tokenizer: Tokenizer) -> None:
    """Test that setting a prompt on a TemplatePostProcessor without a BOS slot inserts one, keeping EOS intact."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model = model.add_pre_tokenizer(WhitespaceSplitPreTokenizer())
    model.post_processor = TemplatePostProcessor.from_tokens(None, ("[SEP]", model.vocabulary["[SEP]"]))
    assert model.eos == ["[SEP]"]
    assert model.prompt is None

    # Unsetting when there is a TemplatePostProcessor but no BOS slot at all is a no-op.
    model.prompt = None
    assert model.eos == ["[SEP]"]

    model.prompt = "a b"
    assert model.prompt == ["a", "b"]
    assert model.bos is None
    assert model.eos == ["[SEP]"]
    encoding = model.tokenizer.encode("a")
    assert encoding.tokens == ["a", "b", "a", "[SEP]"]

    # Unsetting drops only the synthesized BOS slot, keeping the pre-existing EOS.
    model.prompt = None
    assert model.prompt is None
    assert model.bos is None
    assert model.eos == ["[SEP]"]
    encoding = model.tokenizer.encode("a")
    assert encoding.tokens == ["a", "[SEP]"]

    call_tokenizer(model)


def test_set_prompt_with_existing_bos(small_tokenizer: Tokenizer) -> None:
    """Test setting and unsetting a prompt on a TemplatePostProcessor that already has a BOS token."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model = model.add_pre_tokenizer(WhitespaceSplitPreTokenizer())
    model.post_processor = TemplatePostProcessor.from_tokens(
        ("[CLS]", model.vocabulary["[CLS]"]), ("[SEP]", model.vocabulary["[SEP]"])
    )
    assert model.bos == ["[CLS]"]
    assert model.prompt is None

    model.prompt = "a b c"
    assert model.prompt == ["a", "b", "c"]
    # The prompt is its own slot, right after the real BOS token; .bos itself is unaffected.
    assert model.bos == ["[CLS]"]

    encoding = model.tokenizer.encode("a")
    assert encoding.tokens == ["[CLS]", "a", "b", "c", "a", "[SEP]"]
    assert encoding.ids == [model.vocabulary["[CLS]"], 5, 6, 7, 5, model.vocabulary["[SEP]"]]

    # Re-setting the prompt replaces it, and keeps the real BOS token untouched.
    model.prompt = "b"
    assert model.prompt == ["b"]
    assert model.bos == ["[CLS]"]

    # Unsetting removes the prompt but keeps the BOS token.
    model.prompt = None
    assert model.prompt is None
    assert model.bos == ["[CLS]"]
    encoding = model.tokenizer.encode("a")
    assert encoding.tokens == ["[CLS]", "a", "[SEP]"]

    call_tokenizer(model)


def test_set_prompt_does_not_mutate_shared_post_processor(small_tokenizer: Tokenizer) -> None:
    """Setting a prompt does not mutate a post-processor shared with another model."""
    model_a = TokenizerModel.from_tokenizer(small_tokenizer)
    model_a = model_a.add_pre_tokenizer(WhitespaceSplitPreTokenizer())
    model_a.post_processor = TemplatePostProcessor.from_tokens(
        ("[CLS]", model_a.vocabulary["[CLS]"]), ("[SEP]", model_a.vocabulary["[SEP]"])
    )
    model_b = TokenizerModel.from_tokenizer(small_tokenizer)
    model_b = model_b.add_pre_tokenizer(WhitespaceSplitPreTokenizer())
    model_b.post_processor = model_a.post_processor

    model_a.prompt = "a b c"

    assert model_a.prompt == ["a", "b", "c"]
    assert model_b.prompt is None


def test_split(small_tokenizer: Tokenizer) -> None:
    """Test whether the split works correctly."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    assert not model.splits
    pretokenizer = ByteLevelPreTokenizer(add_prefix_space=True, use_regex=False, trim_offsets=True)
    model = model.add_pre_tokenizer(pretokenizer)
    assert not model.splits
    pretokenizer = ByteLevelPreTokenizer(add_prefix_space=True, use_regex=True, trim_offsets=True)
    model = model.add_pre_tokenizer(pretokenizer)
    assert model.splits

    call_tokenizer(model)


def test_continuing_subword_prefix(small_tokenizer: Tokenizer) -> None:
    """Test getting the subword prefix token."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    assert model.continuing_subword_prefix == "##"

    call_tokenizer(model)


def test_initial_subword_prefix(small_tokenizer: Tokenizer) -> None:
    """Test getting the word prefix token."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    assert model.initial_subword_prefix is None

    model.pre_tokenizer = ByteLevelPreTokenizer(add_prefix_space=True, use_regex=True, trim_offsets=True)
    assert model.initial_subword_prefix == "Ġ"

    model.pre_tokenizer = MetaspacePreTokenizer(replacement="▁", split=True, prepend_scheme=PrependScheme.ALWAYS)
    assert model.initial_subword_prefix == "▁"

    call_tokenizer(model)


def test_replace_token_in_vocabulary(small_tokenizer: Tokenizer) -> None:
    """Test replacing a token in the vocabulary."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model = model.replace_token_in_vocabulary("F", "G")
    assert model.model.vocab["G"] is not None
    assert model.added_tokens.get_token("G") is not None

    call_tokenizer(model)


def test_remove_token_from_vocabulary(small_tokenizer: Tokenizer) -> None:
    """Test removing a token from the vocabulary."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    assert model.added_tokens.get_token("F") is not None
    model = model.remove_token_from_vocabulary("F")
    assert model.added_tokens.get_token("F") is None

    call_tokenizer(model)


def test_set_unk_token(small_tokenizer: Tokenizer) -> None:
    """Test setting the unknown token."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model.unk_token = "new_unk"
    assert model.model.vocab["new_unk"] is not None
    assert model.added_tokens.get_token("new_unk") is not None

    with pytest.raises(ValueError):
        model.unk_token = None

    assert isinstance(model.model, WordPiece)
    model.model = BPE(
        vocab=model.model.vocab,
        merges=Merges([]),
        dropout=0.0,
        unk_token="a",
        continuing_subword_prefix="",
        end_of_word_suffix="",
        fuse_unk=True,
        byte_fallback=False,
        ignore_merges=False,
    )
    model.unk_token = None

    model.unk_token = "a"
    model.unk_token = "b"
    model.unk_token = "a"

    model.unk_token = None
    model.unk_token = "OSTENTATIOUS"
    call_tokenizer(model)


def test_set_unk_token_template(small_tokenizer: Tokenizer) -> None:
    """Test setting the unknown token."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    t = SpecialTokenInfo(id="bos", ids=[1], tokens=["a"])
    s = {"bos": t}
    tok = Token(id="bos", type_id=1, type=TokenType.SPECIAL)
    seq = Token(id="A", type_id=0, type=TokenType.SEQUENCE)
    seq2 = Token(id="B", type_id=0, type=TokenType.SEQUENCE)
    sequence = TokenSequence((tok, seq, tok))
    pair_seq = TokenSequence((tok, seq, tok, seq2, tok))
    model.post_processor = TemplatePostProcessor(special_tokens=s, single=sequence, pair=pair_seq)
    model.unk_token = "a"
    model.unk_token = "b"

    assert isinstance(model.post_processor, TemplatePostProcessor)
    assert model.post_processor.special_tokens["bos"].tokens == ["b"]

    call_tokenizer(model)


def test_get_padding_token(small_tokenizer: Tokenizer) -> None:
    """Get the padding token from the tokenizer model."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    assert model.padding is None
    assert model.pad_token is None

    model.padding = Padding(
        strategy=FixedStrategy(Fixed=0),
        direction=PaddingDirection.RIGHT,
        pad_to_multiple_of=None,
        pad_token="[PAD]",
        pad_id=3,
        pad_type_id=0,
    )
    assert model.pad_token == "[PAD]"

    call_tokenizer(model)


def test_set_padding_token(small_tokenizer: Tokenizer) -> None:
    """Set the padding token for the tokenizer model."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model.pad_token = "[PAD]"
    assert model.added_tokens.get_token("[PAD]") is not None
    model.pad_token = None
    model.pad_token = "OSTENTATIOUS"
    assert model.added_tokens.get_token("OSTENTATIOUS") is not None
    assert model.added_tokens.get_token("[PAD]") is not None
    model.added_tokens = AddedTokens([])
    model.pad_token = "OSTENTATIOUS"
    assert model.added_tokens.get_token("OSTENTATIOUS") is not None
    model.pad_token = "OSTENTATIOUS"
    assert model.added_tokens.get_token("OSTENTATIOUS") is not None
    model.pad_token = "FUN"
    assert model.added_tokens.get_token("FUN") is not None

    call_tokenizer(model)


def test_from_transformers(transformers_tokenizer: PreTrainedTokenizerFast) -> None:
    """Test creating a TokenizerModel from a transformers tokenizer."""
    model = TokenizerModel.from_transformers_tokenizer(transformers_tokenizer)
    assert model.version == "1.0"
    assert model.model is not None
    assert isinstance(model.model, WordPiece)
    assert isinstance(model.added_tokens, AddedTokens)

    call_tokenizer(model)


def test_from_transformers_model_max_length_updates_existing_truncation(
    transformers_tokenizer: PreTrainedTokenizerFast,
) -> None:
    """model_max_length should override the max_length of a truncation config already present on the backend."""
    transformers_tokenizer.backend_tokenizer.enable_truncation(max_length=100)
    assert transformers_tokenizer.model_max_length == 8192

    model = TokenizerModel.from_transformers_tokenizer(transformers_tokenizer)
    assert model.truncation is not None
    assert model.truncation.max_length == 8192

    call_tokenizer(model)


def test_from_transformers_missing_unk(transformers_tokenizer: PreTrainedTokenizerFast) -> None:
    """Test creating a TokenizerModel from a transformers tokenizer."""
    transformers_tokenizer.SPECIAL_TOKENS_ATTRIBUTES.remove("unk_token")
    model = TokenizerModel.from_transformers_tokenizer(transformers_tokenizer)
    assert model.version == "1.0"
    assert model.model is not None
    assert isinstance(model.added_tokens, AddedTokens)

    call_tokenizer(model)


def test_from_transformers_missing_pad(transformers_tokenizer: PreTrainedTokenizerFast) -> None:
    """Test creating a TokenizerModel from a transformers tokenizer."""
    transformers_tokenizer.SPECIAL_TOKENS_ATTRIBUTES.remove("pad_token")
    model = TokenizerModel.from_transformers_tokenizer(transformers_tokenizer)
    assert model.version == "1.0"
    assert model.model is not None
    assert isinstance(model.model, WordPiece)
    assert isinstance(model.added_tokens, AddedTokens)

    call_tokenizer(model)


def test_missing_unk_model(transformers_tokenizer: PreTrainedTokenizerFast) -> None:
    """Test creating a TokenizerModel from a transformers tokenizer."""
    transformers_tokenizer.backend_tokenizer.model = TokenizersBPE(
        vocab={"a": 0, "b": 1, "c": 2, "d": 3, "e": 4, "f": 5, " ": 6}, merges=[], unk_token=None
    )  # type: ignore
    transformers_tokenizer.backend_tokenizer.enable_padding(pad_id=3, pad_token="[PAD]")

    model = TokenizerModel.from_transformers_tokenizer(transformers_tokenizer)
    assert model.version == "1.0"
    assert model.model is not None
    assert isinstance(model.added_tokens, AddedTokens)

    call_tokenizer(model)


def test_deep_copy(small_tokenizer: Tokenizer) -> None:
    """Test that deep copying doesn't crash."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model = model.add_normalizer(ReplaceNormalizer(pattern="hello", content="yello"))
    prep = model.preprocessor
    assert prep.normalizer is not None
    # This should not crash. It used to crash before
    copied_model = model.deep_copy()
    assert model._preprocessor is None
    assert copied_model._preprocessor is None


def test_model_delta(small_tokenizer: Tokenizer) -> None:
    """Test the model delta functionality."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model = model.add_token_to_vocabulary("new_token")
    model = model.remove_token_from_vocabulary("a")
    model = model.replace_token_in_vocabulary("b", "x")
    model = model.add_addedtoken("[ADDED]")
    model.unk_token = "new_unk"
    model.pad_token = "[PAD]"
    delta = model.model_delta
    assert delta.token_mapping == {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 6, 6: 7, 7: 8, 8: 9, 9: 10}
    assert delta.new_vocabulary_size == 13
    assert delta.new_tokens == {"[ADDED]": 11, "new_token": 10, "new_unk": 12}


def test_model_same_unk_and_pad(small_tokenizer: Tokenizer) -> None:
    """Test the model delta functionality."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model.add_pre_tokenizer(
        SplitPreTokenizer(pattern=StringPattern(String=" "), behavior=Behavior.ISOLATED, invert=False)
    )
    model = model.make_model_greedy()
    model.unk_token = "[UNK]"
    unk = model.added_tokens.get_token("[UNK]")
    length_tokens = len(model.added_tokens)
    assert unk is not None
    unk_id = unk.id
    model.pad_token = "[UNK]"
    pad = model.added_tokens.get_token("[UNK]")
    assert pad is not None
    pad_id = pad.id
    assert unk_id == pad_id
    assert len(model.added_tokens) == length_tokens

    assert model.unk_token == "[UNK]"
    assert model.pad_token == "[UNK]"

    tokenizer = model.to_tokenizer()
    encoded = tokenizer.encode("abcdeF")
    assert encoded.tokens == ["[UNK]", "F"]
    assert encoded.ids == [2, 10]


def test_token_to_id_and_id_to_token(small_tokenizer: Tokenizer) -> None:
    """Test the tokens_to_ids and ids_to_tokens methods."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    tokens = ["a", "b", "c", "D", "F"]
    ids = model.tokens_to_ids(tokens)
    assert ids == [5, 6, 7, 8, 10]
    recovered_tokens = model.ids_to_tokens(ids)
    assert recovered_tokens == tokens

    tokenizer = model.to_tokenizer()
    encoded = tokenizer.encode_batch(["a", "b", "c", "D", "F"])
    assert [enc.tokens[0] for enc in encoded] == tokens
    assert [enc.ids[0] for enc in encoded] == ids


def test_id_to_token_with_vocabulary_gap(small_tokenizer_json: dict[str, Any]) -> None:
    """`ids_to_tokens` must resolve tokens by their real ID even if the vocabulary has a gap.

    Positional lookups (indexing into a list sorted by ID) silently return the wrong
    token, or raise an IndexError, whenever an ID is missing below the queried ID.
    """
    small_tokenizer_json["model"]["vocab"] = {
        "[PAD]": 0,
        "[SEP]": 1,
        "[UNK]": 2,
        "[CLS]": 3,
        "[MASK]": 4,
        "a": 5,
        "b": 7,
        "c": 8,
        "D": 9,
        " ": 10,
    }
    small_tokenizer_json["added_tokens"] = [t for t in small_tokenizer_json["added_tokens"] if t["content"] != "F"]
    model = TokenizerModel.model_validate(small_tokenizer_json)

    assert model.tokens_to_ids(["b"]) == [7]
    assert model.ids_to_tokens([7]) == ["b"]
    assert model.ids_to_tokens([10]) == [" "]


def test_to_transformers(small_tokenizer: Tokenizer) -> None:
    """Test saving and loading a tokenizer model."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    transformers_tokenizer = model.to_transformers()
    assert transformers_tokenizer.pad_token is None
    assert transformers_tokenizer.unk_token == "[UNK]"

    model.pad_token = "[PAD]"
    transformers_tokenizer = model.to_transformers()
    assert transformers_tokenizer.pad_token == "[PAD]"

    model.post_processor = RobertaPostProcessor(
        sep=("[SEP]", 1), cls=("[CLS]", 0), trim_offsets=True, add_prefix_space=False
    )
    assert model.eos == ["[SEP]"]
    assert model.bos == ["[CLS]"]
    transformers_tokenizer = model.to_transformers()
    assert transformers_tokenizer.eos_token == "[SEP]"
    assert transformers_tokenizer.bos_token == "[CLS]"

    model.post_processor = TemplatePostProcessor(
        special_tokens={
            "sep": SpecialTokenInfo(id="sep", ids=[1, 2], tokens=["[SEP]", "</s>"]),
            "cls": SpecialTokenInfo(id="cls", ids=[0, 1], tokens=["[CLS]", "<s>"]),
        },
        single=TokenSequence(
            (
                Token(id="cls", type_id=0, type=TokenType.SPECIAL),
                Token(id="A", type_id=0, type=TokenType.SEQUENCE),
                Token(id="sep", type_id=1, type=TokenType.SPECIAL),
            )
        ),
        pair=TokenSequence(
            (
                Token(id="cls", type_id=0, type=TokenType.SPECIAL),
                Token(id="A", type_id=0, type=TokenType.SEQUENCE),
                Token(id="sep", type_id=1, type=TokenType.SPECIAL),
                Token(id="B", type_id=1, type=TokenType.SEQUENCE),
                Token(id="sep", type_id=1, type=TokenType.SPECIAL),
            )
        ),
    )
    assert model.eos == ["[SEP]", "</s>"]
    assert model.bos == ["[CLS]", "<s>"]

    transformers_tokenizer = model.to_transformers()
    assert transformers_tokenizer.eos_token is None
    assert transformers_tokenizer.bos_token is None


def test_to_transformers_model_max_length(small_tokenizer: Tokenizer) -> None:
    """Test that the truncation max_length is propagated to model_max_length."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model.truncation = Truncation(
        direction=TruncationDirection.RIGHT,
        max_length=50,
        strategy=TruncationStrategy.LONGEST_FIRST,
        stride=0,
    )
    transformers_tokenizer = model.to_transformers()
    assert transformers_tokenizer.model_max_length == 50


def test_from_transformers_truncation_side(transformers_tokenizer: PreTrainedTokenizerFast) -> None:
    """The truncation side of the transformers tokenizer becomes the truncation direction."""
    transformers_tokenizer.truncation_side = "left"
    model = TokenizerModel.from_transformers_tokenizer(transformers_tokenizer)
    assert model.truncation is not None
    assert model.truncation.direction == TruncationDirection.LEFT
    assert "truncation_side" not in model._transformers_config
    assert model.to_transformers().truncation_side == "left"


def test_to_transformers_truncation_side_follows_direction(transformers_tokenizer: PreTrainedTokenizerFast) -> None:
    """Changing the truncation direction after loading changes the exported truncation side."""
    transformers_tokenizer.truncation_side = "left"
    model = TokenizerModel.from_transformers_tokenizer(transformers_tokenizer)
    assert model.truncation is not None
    model.truncation.direction = TruncationDirection.RIGHT
    converted = model.to_transformers()
    assert converted.truncation_side == "right"
    assert converted.init_kwargs["truncation_side"] == "right"


def test_from_transformers_padding_kwargs(transformers_tokenizer: PreTrainedTokenizerFast) -> None:
    """Padding settings of the transformers tokenizer go into the padding config."""
    transformers_tokenizer.init_kwargs["pad_to_multiple_of"] = 8
    transformers_tokenizer.init_kwargs["pad_token_type_id"] = 1
    model = TokenizerModel.from_transformers_tokenizer(transformers_tokenizer)
    assert model.padding is not None
    assert model.padding.pad_to_multiple_of == 8
    assert model.padding.pad_type_id == 1
    assert not {"padding_side", "pad_to_multiple_of", "pad_token_type_id"} & set(model._transformers_config)


def test_save_pretrained_roundtrip(transformers_tokenizer: PreTrainedTokenizerFast) -> None:
    """Saving and loading a directory keeps the transformers config."""
    model = TokenizerModel.from_transformers_tokenizer(transformers_tokenizer)
    with TemporaryDirectory() as directory:
        model.save_pretrained(directory)
        reloaded = TokenizerModel.from_pretrained(directory)
    assert reloaded._transformers_config == model._transformers_config
    assert reloaded.padding == model.padding
    assert reloaded.to_transformers().special_tokens_map == model.to_transformers().special_tokens_map


def test_from_transformers_tokenizer_synthesizes_prefix_space_normalizer(small_tokenizer: Tokenizer) -> None:
    """`add_prefix_space=True` on a tokenizer with no native prefix-space mechanism gets a Prepend normalizer."""
    hf_tokenizer = PreTrainedTokenizerFast(tokenizer_object=small_tokenizer, add_prefix_space=True)
    model = TokenizerModel.from_transformers_tokenizer(hf_tokenizer)
    assert model.normalizer == PrependNormalizer(prepend=" ")


def test_from_transformers_tokenizer_skips_prefix_space_normalizer_when_already_present(
    small_tokenizer: Tokenizer,
) -> None:
    """`add_prefix_space=True` is not double-applied when a ByteLevel pre-tokenizer already handles it."""
    small_tokenizer.pre_tokenizer = to_tokenizers_pretokenizer(
        ByteLevelPreTokenizer(add_prefix_space=True, use_regex=True, trim_offsets=False)
    )
    hf_tokenizer = PreTrainedTokenizerFast(tokenizer_object=small_tokenizer, add_prefix_space=True)
    model = TokenizerModel.from_transformers_tokenizer(hf_tokenizer)
    assert model.normalizer is None


def test_to_transformers_to_class(small_tokenizer: Tokenizer) -> None:
    """Test saving and loading a tokenizer model."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    transformers_tokenizer = model.to_transformers(tokenizer_class=PreTrainedTokenizerFast)
    assert isinstance(transformers_tokenizer, PreTrainedTokenizerFast)

    transformers_tokenizer = model.to_transformers(tokenizer_class=GPT2Tokenizer)
    assert isinstance(transformers_tokenizer, GPT2Tokenizer)

    transformers_tokenizer = model.to_transformers()
    assert type(transformers_tokenizer) is PreTrainedTokenizerFast


def test_to_transformers_keeps_wrapper_config(transformers_tokenizer: PreTrainedTokenizerFast) -> None:
    """Wrapper settings that only live on the transformers tokenizer survive `to_transformers()`."""
    transformers_tokenizer.model_input_names = ["input_ids", "token_type_ids", "attention_mask"]
    transformers_tokenizer.chat_template = "{{ messages }}"
    model = TokenizerModel.from_transformers_tokenizer(transformers_tokenizer)
    converted = model.to_transformers()
    assert converted.model_input_names == ["input_ids", "token_type_ids", "attention_mask"]
    assert converted.chat_template == "{{ messages }}"
    assert converted.mask_token == transformers_tokenizer.mask_token


def test_to_transformers_drops_removed_special_tokens(transformers_tokenizer: PreTrainedTokenizerFast) -> None:
    """A special token that is no longer in the vocabulary is not passed on."""
    mask_token = transformers_tokenizer.mask_token
    assert isinstance(mask_token, str)
    model = TokenizerModel.from_transformers_tokenizer(transformers_tokenizer)
    model = model.remove_token_from_vocabulary(mask_token)
    assert model.to_transformers().mask_token is None


def test_to_transformers_follows_changed_post_processor(small_tokenizer: Tokenizer) -> None:
    """A post-processor changed after loading determines the bos and eos tokens."""
    hf_tokenizer = PreTrainedTokenizerFast(tokenizer_object=small_tokenizer, bos_token="[CLS]", eos_token="[SEP]")
    model = TokenizerModel.from_transformers_tokenizer(hf_tokenizer)
    vocabulary = model.vocabulary
    model.post_processor = BertPostProcessor(cls=("[MASK]", vocabulary["[MASK]"]), sep=("[PAD]", vocabulary["[PAD]"]))
    converted = model.to_transformers()
    assert converted.bos_token == "[MASK]"
    assert converted.eos_token == "[PAD]"


def test_to_transformers_keeps_config_with_unchanged_post_processor(small_tokenizer: Tokenizer) -> None:
    """Configured bos and eos tokens are kept if the post-processor is only affected by a rename."""
    vocabulary = small_tokenizer.get_vocab()
    small_tokenizer.post_processor = BertProcessing(("[SEP]", vocabulary["[SEP]"]), ("[CLS]", vocabulary["[CLS]"]))
    hf_tokenizer = PreTrainedTokenizerFast(tokenizer_object=small_tokenizer, bos_token="[MASK]")
    model = TokenizerModel.from_transformers_tokenizer(hf_tokenizer)
    model = model.replace_token_in_vocabulary("[CLS]", "<s>", preprocess_token=False)
    assert model.bos == ["<s>"]
    converted = model.to_transformers()
    assert converted.bos_token == "[MASK]"
    assert converted.eos_token is None


def test_to_transformers_follows_renamed_special_tokens(small_tokenizer: Tokenizer) -> None:
    """A renamed special token is passed on under its new name."""
    hf_tokenizer = PreTrainedTokenizerFast(tokenizer_object=small_tokenizer, bos_token="[CLS]", mask_token="[MASK]")
    hf_tokenizer.chat_template = "{{ messages }}"
    model = TokenizerModel.from_transformers_tokenizer(hf_tokenizer)
    model = model.replace_tokens_in_vocabulary(["[CLS]", "[MASK]"], ["<s>", "<mask>"], preprocess_tokens=False)
    converted = model.to_transformers()
    assert converted.bos_token == "<s>"
    assert converted.mask_token == "<mask>"
    assert converted.chat_template == "{{ messages }}"


@pytest.mark.parametrize(
    ("extra_special_tokens", "expected"),
    [
        (["[CLS]", "[MASK]"], ["<cls>", "[MASK]"]),
        ({"image_token": "[MASK]", "audio_token": "[CLS]"}, {"image_token": "[MASK]", "audio_token": "<cls>"}),
    ],
)
def test_to_transformers_follows_renamed_extra_special_tokens(
    small_tokenizer: Tokenizer, extra_special_tokens: list[str] | dict[str, str], expected: list[str] | dict[str, str]
) -> None:
    """Renamed extra special tokens are passed on under their new name."""
    hf_tokenizer = PreTrainedTokenizerFast(tokenizer_object=small_tokenizer, extra_special_tokens=extra_special_tokens)
    model = TokenizerModel.from_transformers_tokenizer(hf_tokenizer)
    model = model.replace_token_in_vocabulary("[CLS]", "<cls>", preprocess_token=False)
    assert model.to_transformers().init_kwargs["extra_special_tokens"] == expected


@pytest.mark.parametrize(
    ("extra_special_tokens", "expected"),
    [
        (["[CLS]", "[MASK]"], ["[CLS]"]),
        ({"image_token": "[MASK]", "audio_token": "[CLS]"}, {"audio_token": "[CLS]"}),
    ],
)
def test_to_transformers_filters_extra_special_tokens(
    small_tokenizer: Tokenizer, extra_special_tokens: list[str] | dict[str, str], expected: list[str] | dict[str, str]
) -> None:
    """Extra special tokens that are no longer in the vocabulary are not passed on."""
    hf_tokenizer = PreTrainedTokenizerFast(tokenizer_object=small_tokenizer, extra_special_tokens=extra_special_tokens)
    model = TokenizerModel.from_transformers_tokenizer(hf_tokenizer)
    model = model.remove_token_from_vocabulary("[MASK]")
    assert model.to_transformers().init_kwargs["extra_special_tokens"] == expected


@pytest.mark.parametrize("key", ["additional_special_tokens", "model_specific_special_tokens"])
def test_to_transformers_updates_version_specific_token_keys(small_tokenizer: Tokenizer, key: str) -> None:
    """Edited tokens are not added back through the token keys of a specific transformers version."""
    tokens = ["[CLS]", "[MASK]"]
    value = tokens if key == "additional_special_tokens" else {"image_token": "[CLS]", "audio_token": "[MASK]"}
    model = TokenizerModel.from_transformers_tokenizer(PreTrainedTokenizerFast(tokenizer_object=small_tokenizer))
    model._transformers_config[key] = value
    model = model.replace_token_in_vocabulary("[CLS]", "<cls>", preprocess_token=False)
    model = model.remove_token_from_vocabulary("[MASK]")
    expected = ["<cls>"] if key == "additional_special_tokens" else {"image_token": "<cls>"}
    assert _drop_missing_tokens(model._transformers_config, model.vocabulary)[key] == expected
    assert model.to_transformers().get_vocab() == model.vocabulary


def test_extract_transformers_config_without_extra_special_tokens(small_tokenizer: Tokenizer) -> None:
    """The config of a tokenizer whose `extra_special_tokens` is None can be extracted."""
    hf_tokenizer = PreTrainedTokenizerFast(tokenizer_object=small_tokenizer)
    hf_tokenizer.init_kwargs["extra_special_tokens"] = None
    assert extract_transformers_config(hf_tokenizer)["extra_special_tokens"] is None


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({"extra_ids": 2, "additional_special_tokens": ["<extra_id_0>", "<extra_id_1>", "<a>"]}, 2),
        ({"extra_ids": 2, "additional_special_tokens": ["<extra_id_1>", "<a>"]}, 1),
        ({"extra_ids": 2, "additional_special_tokens": []}, 0),
        ({"extra_ids": 0, "additional_special_tokens": ["<extra_id_0>"]}, 0),
        ({"extra_ids": 2}, 2),
        ({"additional_special_tokens": ["<extra_id_0>"]}, None),
    ],
)
def test_sync_extra_ids(config: dict[str, Any], expected: int | None) -> None:
    """`extra_ids` follows the number of `<extra_id_*>` tokens, and is not added if it was not there."""
    assert _sync_extra_ids(config).get("extra_ids") == expected


def test_to_transformers_keeps_consistent_post_processor_flags(small_tokenizer: Tokenizer) -> None:
    """`add_bos_token` is passed on when the post-processor it generates is the tokenizer's own."""
    hf_tokenizer = PreTrainedTokenizerFast(tokenizer_object=small_tokenizer, bos_token="[CLS]", add_bos_token=True)
    model = TokenizerModel.from_transformers_tokenizer(hf_tokenizer)
    converted = model.to_transformers()
    assert converted.add_bos_token
    assert converted("a")["input_ids"] == hf_tokenizer("a")["input_ids"]


def test_to_transformers_drops_conflicting_post_processor_flags(
    small_tokenizer: Tokenizer, caplog: pytest.LogCaptureFixture
) -> None:
    """`add_bos_token` is not passed on when it would replace a changed post-processor."""
    hf_tokenizer = PreTrainedTokenizerFast(tokenizer_object=small_tokenizer, bos_token="[CLS]", add_bos_token=True)
    model = TokenizerModel.from_transformers_tokenizer(hf_tokenizer)
    model.post_processor = None
    converted = model.to_transformers()
    assert not converted.add_bos_token
    assert converted("a")["input_ids"] == converted("a", add_special_tokens=False)["input_ids"]
    assert "would replace the tokenizer's post-processor" in caplog.text


def test_post_processor_state_without_post_processor(small_tokenizer: Tokenizer) -> None:
    """A tokenizer without a post-processor has no post-processor state."""
    hf_tokenizer = PreTrainedTokenizerFast(tokenizer_object=small_tokenizer)
    hf_tokenizer.backend_tokenizer.post_processor = None
    assert _post_processor_state(hf_tokenizer.backend_tokenizer) is None


def test_vocabulary(small_tokenizer: Tokenizer) -> None:
    """Test the vocabulary property."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    vocab = model.vocabulary
    assert isinstance(vocab, dict)
    assert len(vocab) == len(model.model.vocab)
    assert model.vocabulary_size == len(model.model.vocab)
    assert model.vocabulary == model.model.vocab.vocabulary
    assert model.sorted_vocabulary == model.model.vocab.sorted_vocabulary

    tokenizer = model.to_tokenizer()
    assert len(tokenizer.get_vocab()) == len(model.model.vocab)
    assert tokenizer.get_vocab() == model.model.vocab.vocabulary


def test_batch_remove_tokens(small_tokenizer: Tokenizer) -> None:
    """Test removing multiple tokens from the vocabulary."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    tokens_to_remove = ["a", "b", "c"]
    model = model.remove_tokens_from_vocabulary(tokens_to_remove)
    for token in tokens_to_remove:
        assert token not in model.model.vocab.vocabulary

    call_tokenizer(model)


def _model_with_hardcoded_ids(small_tokenizer_json: dict[str, Any]) -> TokenizerModel:
    """Build a model that hard-codes token ids in its padding and post-processor."""
    model = TokenizerModel.from_string(json.dumps(small_tokenizer_json))
    model.pad_token = "[MASK]"
    return model.add_post_processor(TemplatePostProcessor.from_tokens(None, ("F", model.vocabulary["F"])))


def test_remove_tokens_remaps_hardcoded_ids(small_tokenizer_json: dict[str, Any]) -> None:
    """Test that removing tokens moves the ids hard-coded outside the vocabulary."""
    model = _model_with_hardcoded_ids(small_tokenizer_json)
    assert model.vocabulary["F"] == 10
    assert model.pad_token_id == 4

    model = model.remove_tokens_from_vocabulary(["[PAD]", "[SEP]"])

    # Both tokens sat below "[MASK]" and "F", so both ids shift down by two.
    assert model.vocabulary["F"] == 8
    assert model.pad_token_id == 2
    assert isinstance(model.post_processor, TemplatePostProcessor)
    assert model.post_processor.special_tokens["F"].ids == [8]
    assert_vocabulary_consistent(model)

    # The symptom this guards against: an id pointing past the end of the vocabulary.
    assert max(model.to_tokenizer().encode("a b c").ids) < model.vocabulary_size

    call_tokenizer(model)


def test_remove_tokens_remaps_hardcoded_ids_when_chained(small_tokenizer_json: dict[str, Any]) -> None:
    """Test that removing tokens one at a time gives the same ids as removing them at once."""
    model = _model_with_hardcoded_ids(small_tokenizer_json)

    at_once = model.remove_tokens_from_vocabulary(["[PAD]", "[SEP]"])
    chained = model.remove_token_from_vocabulary("[PAD]").remove_token_from_vocabulary("[SEP]")

    assert chained.vocabulary == at_once.vocabulary
    assert chained.added_tokens.root == at_once.added_tokens.root
    assert chained.pad_token_id == at_once.pad_token_id
    assert chained.post_processor == at_once.post_processor
    assert_vocabulary_consistent(chained)

    call_tokenizer(chained)


def test_remove_tokens_remaps_non_added_special_tokens(small_tokenizer_json: dict[str, Any]) -> None:
    """Test that removal remaps post-processor ids for special tokens that are plain vocab entries.

    `[CLS]` here is a regular vocabulary token, not a registered added token, so this exercises
    the path that `_remap_added_token_ids` used to skip entirely.
    """
    model = TokenizerModel.from_string(json.dumps(small_tokenizer_json))
    assert "[CLS]" not in {token.content for token in model.added_tokens.root}
    model = model.add_post_processor(
        TemplatePostProcessor(
            single=(
                Token(id="[CLS]", type_id=0, type=TokenType.SPECIAL),
                Token(id="A", type_id=0, type=TokenType.SEQUENCE),
            ),
            pair=(
                Token(id="[CLS]", type_id=0, type=TokenType.SPECIAL),
                Token(id="A", type_id=0, type=TokenType.SEQUENCE),
                Token(id="B", type_id=1, type=TokenType.SEQUENCE),
            ),
            special_tokens={
                "[CLS]": SpecialTokenInfo(id="[CLS]", ids=[model.vocabulary["[CLS]"]], tokens=["[CLS]"]),
            },
        )
    )

    model = model.remove_token_from_vocabulary("[PAD]")

    assert isinstance(model.post_processor, TemplatePostProcessor)
    assert model.post_processor.special_tokens["[CLS]"].ids == [model.vocabulary["[CLS]"]]
    assert_vocabulary_consistent(model)
    call_tokenizer(model)


def test_prune(small_tokenizer: Tokenizer) -> None:
    """Test the removal of uppercase tokens from the vocabulary."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model = model.add_token_to_vocabulary("apa")
    model = model.add_normalizer(ReplaceNormalizer(pattern="a", content="G"))
    model = model.consolidate_vocabulary()
    assert model.sorted_vocabulary == [
        "[PAD]",
        "[SEP]",
        "[UNK]",
        "[CLS]",
        "[MASK]",
        "G",
        "b",
        "c",
        "D",
        " ",
        "F",
        "GpG",
    ]

    call_tokenizer(model)


def test_remap_added_token_ids(small_tokenizer: Tokenizer) -> None:
    """Test remapping an added token to a different token."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model = model.add_addedtoken("[NEW_TOKEN]")
    new_token = model.added_tokens.get_token("[NEW_TOKEN]")
    assert new_token is not None
    new_token_id = new_token.id
    assert new_token_id is not None
    assert model.model.vocab["[NEW_TOKEN]"] == new_token_id
    model.post_processor = TemplatePostProcessor(
        special_tokens={
            "bos": SpecialTokenInfo(id="bos", ids=[3], tokens=["[NEW_TOKEN]"]),
        },
        single=TokenSequence(
            (
                Token(id="bos", type_id=0, type=TokenType.SPECIAL),
                Token(id="A", type_id=0, type=TokenType.SEQUENCE),
            )
        ),
        pair=TokenSequence(
            (
                Token(id="bos", type_id=0, type=TokenType.SPECIAL),
                Token(id="A", type_id=0, type=TokenType.SEQUENCE),
                Token(id="B", type_id=1, type=TokenType.SEQUENCE),
            )
        ),
    )
    model._remap_added_token_ids()
    assert model.post_processor.special_tokens["bos"].ids == [new_token.id]

    call_tokenizer(model)


def test_get_pad_token_id(small_tokenizer: Tokenizer) -> None:
    """Test getting the padding token ID from the tokenizer model."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    assert model.pad_token_id is None

    model.pad_token = "[PAD_IN_DE_KORF]"
    assert model.pad_token_id == 11

    call_tokenizer(model)


def test_get_unk_token_id(small_tokenizer: Tokenizer) -> None:
    """Test getting the unknown token ID from the tokenizer model."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model.model = BPE(
        vocab=model.model.vocab,  # type: ignore
        merges=Merges([]),
        dropout=0.0,
        unk_token="[UNK]",
        continuing_subword_prefix="",
        end_of_word_suffix="",
        fuse_unk=True,
        byte_fallback=False,
        ignore_merges=False,
    )
    assert model.unk_token_id == 2

    model.unk_token = "[UNKY]"
    assert model.unk_token_id == 11

    model.unk_token = None
    assert model.unk_token_id is None

    call_tokenizer(model)


def test_add_pad_token_post_init_overlap(small_tokenizer_json: dict[str, Any]) -> None:
    """Test adding a pad token after initialization from a file."""
    small_tokenizer_json["padding"] = {
        "strategy": {"Fixed": 0},
        "direction": "Right",
        "pad_to_multiple_of": None,
        "pad_id": 5,
        "pad_type_id": 0,
        "pad_token": "[ZAAAA]",
    }
    model = TokenizerModel.model_validate(small_tokenizer_json)
    assert model.pad_token == "[ZAAAA]"
    assert model.pad_token_id == 11
    added_token = model.added_tokens.get_token("[ZAAAA]")
    assert added_token is not None
    assert model.pad_token_id == added_token.id


def test_load_pad_id_too_high_does_not_corrupt_rest_of_vocabulary(small_tokenizer_json: dict[str, Any]) -> None:
    """A pad_id past the end of the vocabulary is fixed up without touching unrelated tokens."""
    original_vocab = dict(small_tokenizer_json["model"]["vocab"])
    small_tokenizer_json["padding"] = {
        "strategy": {"Fixed": 0},
        "direction": "Right",
        "pad_to_multiple_of": None,
        "pad_id": 40000,
        "pad_type_id": 0,
        "pad_token": "[ZAAAA]",
    }
    model = TokenizerModel.model_validate(small_tokenizer_json)

    for token, idx in original_vocab.items():
        assert model.vocabulary[token] == idx

    assert_vocabulary_consistent(model)
    call_tokenizer(model)


def test_load_pad_id_mismatched_with_valid_pad_token_resyncs_id(small_tokenizer_json: dict[str, Any]) -> None:
    """A pad_token that is a real vocab entry but paired with a wrong pad_id gets its id corrected.

    In a previous version, only the id was reset (to match some unrelated token) while the
    token string was left as-is, leaving pad_token and pad_token_id pointing at different entries.
    """
    small_tokenizer_json["padding"] = {
        "strategy": {"Fixed": 0},
        "direction": "Right",
        "pad_to_multiple_of": None,
        "pad_id": 7,  # This is the id of 'c', not 'a'.
        "pad_type_id": 0,
        "pad_token": "a",
    }
    model = TokenizerModel.model_validate(small_tokenizer_json)

    assert model.pad_token == "a"
    assert model.pad_token_id == model.vocabulary["a"]
    # The token that used to sit at the bogus pad_id is untouched.
    assert model.vocabulary["c"] == 7
    assert model.vocabulary["a"] == 5

    assert_vocabulary_consistent(model)
    call_tokenizer(model)


def test_load_unk_token_oov_does_not_corrupt_rest_of_vocabulary(small_tokenizer_json: dict[str, Any]) -> None:
    """An unk_token that is not in the vocabulary is added, without disturbing other tokens."""
    original_vocab = dict(small_tokenizer_json["model"]["vocab"])
    small_tokenizer_json["model"]["unk_token"] = "[MISSING_UNK]"
    model = TokenizerModel.model_validate(small_tokenizer_json)

    assert model.unk_token == "[MISSING_UNK]"
    assert model.vocabulary["[MISSING_UNK]"] == model.unk_token_id
    added_token = model.added_tokens.get_token("[MISSING_UNK]")
    assert added_token is not None
    assert added_token.id == model.unk_token_id

    for token, idx in original_vocab.items():
        assert model.vocabulary[token] == idx
    # The old [UNK] entry is still a harmless leftover in the vocabulary.
    assert "[UNK]" in model.vocabulary

    assert_vocabulary_consistent(model)
    call_tokenizer(model)


def test_load_pad_and_unk_both_oov_do_not_collide(small_tokenizer_json: dict[str, Any]) -> None:
    """A tokenizer with both an OOV unk_token and an OOV pad_token loads without id collisions."""
    small_tokenizer_json["model"]["unk_token"] = "[MISSING_UNK]"
    small_tokenizer_json["padding"] = {
        "strategy": {"Fixed": 0},
        "direction": "Right",
        "pad_to_multiple_of": None,
        "pad_id": 999,
        "pad_type_id": 0,
        "pad_token": "[MISSING_PAD]",
    }
    model = TokenizerModel.model_validate(small_tokenizer_json)

    assert model.unk_token == "[MISSING_UNK]"
    assert model.pad_token == "[MISSING_PAD]"
    assert model.unk_token_id != model.pad_token_id
    assert model.vocabulary["[MISSING_UNK]"] == model.unk_token_id
    assert model.vocabulary["[MISSING_PAD]"] == model.pad_token_id

    assert_vocabulary_consistent(model)
    call_tokenizer(model)


def test_load_unigram_unk_id_out_of_range_is_cleared() -> None:
    """An out-of-range unk_id on a Unigram model is dropped instead of crashing on load."""
    model_dict: dict[Any, Any] = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": None,
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "Unigram",
            "unk_id": 100,
            "byte_fallback": False,
            "vocab": [["a", 0.0], ["b", -1.0], ["c", -2.0]],
        },
    }
    model = TokenizerModel.model_validate(model_dict)

    assert model.unk_token is None
    assert model.unk_token_id is None
    assert model.vocabulary == {"a": 0, "b": 1, "c": 2}

    assert_vocabulary_consistent(model)
    # Every character here is in the (tiny, byte_fallback-less) vocab, since this
    # model has no unk_token to fall back on for anything else.
    assert model.to_tokenizer().encode("abc").tokens == ["a", "b", "c"]


def test_preprocessor_property(small_tokenizer_json: dict[str, Any]) -> None:
    """Test the preprocessor property."""
    model = TokenizerModel.model_validate(small_tokenizer_json)
    assert model._preprocessor is None
    preprocessor = model.preprocessor
    assert model._preprocessor is not None
    assert model._preprocessor is preprocessor

    assert preprocessor.normalizer is None
    assert preprocessor.pretokenizer is None

    model = model.add_pre_tokenizer(WhitespacePreTokenizer())
    assert model._preprocessor is None
    new_preprocessor = model.preprocessor
    assert model._preprocessor is not None
    assert model._preprocessor is new_preprocessor

    assert new_preprocessor.normalizer is None
    assert new_preprocessor.pretokenizer is not None

    model = model.add_normalizer(LowercaseNormalizer())
    assert model._preprocessor is None
    newer_preprocessor = model.preprocessor
    assert model._preprocessor is not None
    assert model._preprocessor is newer_preprocessor

    assert newer_preprocessor.normalizer is not None
    assert newer_preprocessor.pretokenizer is not None


def test_preprocess_token(small_tokenizer_json: dict[str, Any]) -> None:
    """Test whether the token preprocessor works."""
    model = TokenizerModel.model_validate(small_tokenizer_json)
    assert model._preprocessor is None
    assert model._preprocess_token("hello") == "hello"
    assert model._preprocessor is not None


def test_preprocess_token_is_initial(small_tokenizer_json: dict[str, Any]) -> None:
    """Test that is_initial=False produces a continuation-piece form (e.g. "##hello" for WordPiece)."""
    model = TokenizerModel.model_validate(small_tokenizer_json)
    assert model.continuing_subword_prefix == "##"
    # Default (is_initial=True): a plain, word-initial piece.
    assert model._preprocess_token("hello") == "hello"
    # is_initial=False: the continuation marker is added instead.
    assert model._preprocess_token("hello", is_initial=False) == "##hello"


def test_add_token_to_vocabulary_is_initial(small_tokenizer: Tokenizer) -> None:
    """Test that add_token_to_vocabulary(is_initial=False) adds a usable mid-word continuation piece."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model = model.add_token_to_vocabulary("skeletonize", is_initial=False)
    assert "##skeletonize" in model.vocabulary
    assert "skeletonize" not in model.vocabulary
    call_tokenizer(model)


def test_preprocess_token_is_initial_byte_level_add_prefix_space() -> None:
    """Test is_initial on byte-level BPE with add_prefix_space=True, where "Ġ" IS deterministic."""
    bpe = BPE(
        vocab=Vocabulary({c: i for i, c in enumerate("abcdefghijklmnopqrstuvwxyzĠ")}),
        merges=Merges([]),
        dropout=None,
        unk_token=None,
        continuing_subword_prefix="",
        end_of_word_suffix=None,
        fuse_unk=False,
        byte_fallback=False,
        ignore_merges=False,
    )
    model = TokenizerModel(model=bpe)
    model.pre_tokenizer = ByteLevelPreTokenizer(add_prefix_space=True, use_regex=True, trim_offsets=True)
    assert model.transforms_into_bytes
    assert model.adds_prefix_space is True

    assert model._preprocess_token("skeletonize", is_initial=True) == "Ġskeletonize"
    assert model._preprocess_token("skeletonize", is_initial=False) == "skeletonize"


def test_preprocess_token_with_pretokenizer(small_tokenizer_json: dict[str, Any]) -> None:
    """Test whether the token preprocessor works."""
    model = TokenizerModel.model_validate(small_tokenizer_json)
    model = model.add_pre_tokenizer(WhitespacePreTokenizer())
    assert model._preprocessor is None

    with pytest.raises(ValueError):
        model._preprocess_token("hello    beepboop")
    with pytest.raises(ValueError):
        model._preprocess_token("   ")

    assert model._preprocessor is not None


def test_replace_tokens_in_vocabulary(small_tokenizer_json: dict[str, Any]) -> None:
    """Test replacement length issues."""
    model = TokenizerModel.model_validate(small_tokenizer_json)
    with pytest.raises(ValueError):
        model.replace_tokens_in_vocabulary(["a", "b"], ["a"])


def test_bos_ids(small_tokenizer_json: dict[str, Any]) -> None:
    """Test replacement length issues."""
    model = TokenizerModel.model_validate(small_tokenizer_json)

    assert model.eos is None
    assert model.bos is None
    assert model.eos_ids is None
    assert model.bos_ids is None

    post = BertPostProcessor(sep=("a", 0), cls=("b", 1))
    model = model.add_post_processor(post)

    assert model.eos == ["a"]
    assert model.bos == ["b"]
    assert model.eos_ids == [5]
    assert model.bos_ids == [6]


def test_adds_pretokenizer(small_tokenizer_json: dict[str, Any]) -> None:
    """Test whether the add pretokenizer is correct."""
    model = TokenizerModel.model_validate(small_tokenizer_json)

    assert model.adds_prefix_space is None

    with pytest.raises(ValueError):
        model.adds_prefix_space = True
    bert = BertPreTokenizer()
    model = model.add_pre_tokenizer(bert)
    with pytest.raises(ValueError):
        model.adds_prefix_space = True

    assert model.adds_prefix_space is None
    byt = ByteLevelPreTokenizer(add_prefix_space=False, use_regex=True, trim_offsets=True)
    model = model.add_pre_tokenizer(byt)
    assert not model.adds_prefix_space
    model.adds_prefix_space = True
    assert model.adds_prefix_space
    # Done in place.
    assert byt.add_prefix_space


def test_adds_prefix_space_invalidates_tokenizer_cache(small_tokenizer_json: dict[str, Any]) -> None:
    """Setting `adds_prefix_space` invalidates a warmed `.tokenizer` cache."""
    model = TokenizerModel.model_validate(small_tokenizer_json)
    byt = ByteLevelPreTokenizer(add_prefix_space=False, use_regex=True, trim_offsets=True)
    model = model.add_pre_tokenizer(byt)
    _ = model.tokenizer  # warm the cache

    model.adds_prefix_space = True

    assert model.tokenizer.encode("hello world").tokens == model.to_tokenizer().encode("hello world").tokens


def test_load_with_added(small_tokenizer_json: dict[str, Any]) -> None:
    """Tests whether added tokens are added to the vocabulary when loading."""
    json_data = json.dumps(small_tokenizer_json)
    model = TokenizerModel.from_string(json_data)
    assert "F" in model.sorted_vocabulary


def test_prune_added_tokens(small_tokenizer_json: dict[str, Any]) -> None:
    """Tests whether added tokens get pruned."""
    json_data = json.dumps(small_tokenizer_json)
    model = TokenizerModel.from_string(json_data)
    assert [x.content for x in model.added_tokens.root] == ["F", "[UNK]"]
    # Only tokens that aren't special tokens should get pruned.
    model = model.prune_added_tokens()
    assert [x.content for x in model.added_tokens.root] == ["[UNK]"]

    model.pad_token = "jello"
    assert [x.content for x in model.added_tokens.root] == ["[UNK]", "jello"]
    model = model.prune_added_tokens()
    assert [x.content for x in model.added_tokens.root] == ["[UNK]", "jello"]

    model = model.add_post_processor(
        RobertaPostProcessor(sep=("[B]", 0), cls=("[A]", 1), trim_offsets=True, add_prefix_space=True)
    )
    assert [x.content for x in model.added_tokens.root] == ["[UNK]", "jello", "[A]", "[B]"]
    model = model.prune_added_tokens()

    assert [x.content for x in model.added_tokens.root] == ["[UNK]", "jello", "[A]", "[B]"]


def test_prune_added_tokens_post_processor(
    small_tokenizer_json: dict[str, Any], template_post_processor: TemplatePostProcessor
) -> None:
    """Test that pruning keeps the post processor intact."""
    json_data = json.dumps(small_tokenizer_json)
    model = TokenizerModel.from_string(json_data)

    assert [(x.content, x.id) for x in model.added_tokens.root] == [("F", 10), ("[UNK]", 2)]

    for token in template_post_processor.special_tokens.values():
        for t in token.tokens:
            if t in model.vocabulary:
                model._turn_into_addedtoken(t)
            else:
                model.add_addedtoken(t)

    model = model.add_post_processor(template_post_processor)
    assert [(x.content, x.id) for x in model.added_tokens.root] == [
        ("F", 10),
        ("[UNK]", 2),
        ("[CLS]", 3),
        ("[MASK]", 4),
        ("[PAD]", 0),
        ("[SEP]", 1),
    ]

    model = model.prune_added_tokens()
    assert [(x.content, x.id) for x in model.added_tokens.root] == [("[UNK]", 1), ("[CLS]", 2), ("[SEP]", 0)]


def test_remove_token_unk_token(small_tokenizer_json: dict[str, Any]) -> None:
    """Test whether removing a token removes the unk token."""
    json_data = json.dumps(small_tokenizer_json)
    model = TokenizerModel.from_string(json_data)

    assert model.unk_token == "[UNK]"
    model = model.remove_token_from_vocabulary(model.unk_token)
    assert model.unk_token == "[UNK]"
    assert model.unk_token in model.vocabulary

    pad = "[OPAD]"

    assert pad not in model.vocabulary
    assert model.pad_token is None
    model.pad_token = pad
    assert pad in model.vocabulary
    assert model.pad_token == pad
    model = model.remove_token_from_vocabulary(pad)
    assert model.pad_token is None
    assert pad not in model.vocabulary


def test_remove_token_referenced_by_post_processor(
    small_tokenizer_json: dict[str, Any], template_post_processor: TemplatePostProcessor
) -> None:
    """Test that removing a token used by the post-processor raises instead of corrupting it."""
    json_data = json.dumps(small_tokenizer_json)
    model = TokenizerModel.from_string(json_data)

    for token in template_post_processor.special_tokens.values():
        for t in token.tokens:
            if t in model.vocabulary:
                model._turn_into_addedtoken(t)
            else:
                model.add_addedtoken(t)

    model = model.add_post_processor(template_post_processor)

    with pytest.raises(ValueError):
        model.remove_token_from_vocabulary("[CLS]")
    with pytest.raises(ValueError):
        model.remove_token_from_vocabulary("[SEP]")

    # [MASK] is in special_tokens but not referenced by single/pair, so it can be removed.
    model = model.remove_token_from_vocabulary("[MASK]")
    assert "[MASK]" not in model.vocabulary


def test_consolidate_with_post_processor_and_none_token(small_tokenizer: Tokenizer) -> None:
    """Test _consolidate covers the post_processor update and None-token continue paths."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    # 'A' after decasing collides with existing 'a' → maps to None (keep=False), covering the continue branch
    model = model.add_token_to_vocabulary("A")
    model.post_processor = BertPostProcessor(sep=("[SEP]", 1), cls=("[CLS]", 3))
    model = model.decase_vocabulary(keep=False)
    assert "A" not in model.sorted_vocabulary
    assert "a" in model.sorted_vocabulary
    assert model.post_processor is not None
    call_tokenizer(model)


def test_consolidate_remaps_post_processor_id_after_compaction(small_tokenizer: Tokenizer) -> None:
    """Test that consolidation resyncs a post-processor id after vocabulary compaction shifts it.

    A normalizer that folds "b" onto the existing "a" drops "b"'s vocabulary slot (index 6, before
    "D" at index 8), so every later token's id shifts down by one. "D" is a plain vocab token, not
    a registered added token, so its post-processor id must track that shift rather than staying
    at its pre-compaction value.
    """
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    assert "D" not in {token.content for token in model.added_tokens.root}
    model.post_processor = TemplatePostProcessor(
        single=(Token(id="D", type_id=0, type=TokenType.SPECIAL), Token(id="A", type_id=0, type=TokenType.SEQUENCE)),
        pair=(
            Token(id="D", type_id=0, type=TokenType.SPECIAL),
            Token(id="A", type_id=0, type=TokenType.SEQUENCE),
            Token(id="B", type_id=1, type=TokenType.SEQUENCE),
        ),
        special_tokens={"D": SpecialTokenInfo(id="D", ids=[model.vocabulary["D"]], tokens=["D"])},
    )
    model = model.add_normalizer(ReplaceNormalizer(pattern="b", content="a"))

    model = model.consolidate_vocabulary(keep=False)

    assert "b" not in model.sorted_vocabulary
    assert isinstance(model.post_processor, TemplatePostProcessor)
    assert model.post_processor.special_tokens["D"].ids == [model.vocabulary["D"]]
    assert_vocabulary_consistent(model)
    call_tokenizer(model)


def test_consolidate_pad_token_update(small_tokenizer: Tokenizer) -> None:
    """Test _consolidate exercises the pad_token update path (lines 461 and 468).

    The pad_token setter adds 'D' to added_tokens as normalized=True, so _process returns it
    unchanged. Lines 461 and 468 are still reached: pad_token_update is set and re-applied.
    """
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model.pad_token = "D"
    assert model.pad_token == "D"
    model = model.decase_vocabulary()
    # 'D' is a special normalized added token, so it is not renamed during consolidation
    assert model.pad_token == "D"
    call_tokenizer(model)


def test_remove_unpreprocessable_tokens_does_not_reinterpret(small_tokenizer: Tokenizer) -> None:
    """Test that unpreprocessable tokens are dropped outright, never renamed to their new form.

    Unlike `consolidate_vocabulary(keep=False)`, which would rename 'A' to 'a', this method
    just removes 'A' and leaves the existing 'a' untouched.
    """
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model = model.add_token_to_vocabulary("A")
    model._add_normalizer_inplace(LowercaseNormalizer())

    result = model.remove_unpreprocessable_tokens()

    assert "A" not in result.sorted_vocabulary
    assert "a" in result.sorted_vocabulary
    call_tokenizer(result)


def test_remove_unpreprocessable_tokens_removes_split_tokens(small_tokenizer: Tokenizer) -> None:
    """Test that a token which no longer preprocesses to a single token is removed."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    assert " " in model.sorted_vocabulary
    model = model.add_pre_tokenizer(WhitespaceSplitPreTokenizer())

    result = model.remove_unpreprocessable_tokens()

    assert " " not in result.sorted_vocabulary
    assert result.vocabulary_size == model.vocabulary_size - 1
    call_tokenizer(result)


def test_remove_unpreprocessable_tokens_keeps_added_tokens(small_tokenizer: Tokenizer) -> None:
    """Test that added tokens are never removed, even if they would otherwise be unpreprocessable."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model._add_normalizer_inplace(LowercaseNormalizer())
    assert "[UNK]" in {token.content for token in model.added_tokens.root}

    result = model.remove_unpreprocessable_tokens()

    assert "[UNK]" in result.sorted_vocabulary
    call_tokenizer(result)


def test_set_continuing_subword_prefix(small_tokenizer: Tokenizer) -> None:
    """Test that setting continuing_subword_prefix re-encodes the vocabulary."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    assert model.continuing_subword_prefix == "##"
    model.continuing_subword_prefix = "@@"
    assert model.continuing_subword_prefix == "@@"
    call_tokenizer(model)


def test_set_initial_subword_prefix_no_existing_pretokenizer(small_tokenizer: Tokenizer) -> None:
    """Setting initial_subword_prefix with no pretokenizer inserts a non-splitting Metaspace."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    assert model.initial_subword_prefix is None
    model.initial_subword_prefix = "▁"
    assert model.initial_subword_prefix == "▁"
    assert isinstance(model.pre_tokenizer, MetaspacePreTokenizer)
    assert model.pre_tokenizer.split is False
    # Bare (non-"##") vocabulary tokens are inferred to be word-initial and get the new prefix.
    assert "▁a" in model.vocabulary
    assert "a" not in model.vocabulary

    call_tokenizer(model)


def test_set_initial_subword_prefix_appends_after_existing_splitter(small_tokenizer: Tokenizer) -> None:
    """Setting initial_subword_prefix when a splitting pretokenizer exists appends Metaspace after it."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model.pre_tokenizer = BertPreTokenizer()
    model = model.add_token_to_vocabulary("ing", is_initial=False)
    model = model.add_token_to_vocabulary("run", is_initial=True)

    model.initial_subword_prefix = "▁"
    assert model.initial_subword_prefix == "▁"
    assert isinstance(model.pre_tokenizer, PreTokenizerSequence)
    assert isinstance(model.pre_tokenizer.pretokenizers[0], BertPreTokenizer)
    assert isinstance(model.pre_tokenizer.pretokenizers[1], MetaspacePreTokenizer)

    # Continuation pieces keep their subword marker and don't gain a word prefix.
    assert "##ing" in model.vocabulary
    # Previously word-initial (bare) tokens now carry the new word prefix.
    assert "▁run" in model.vocabulary

    tokenizer = model.to_tokenizer()
    assert tokenizer.encode("run").tokens == ["▁run"]
    assert tokenizer.encode("runing").tokens == ["▁run", "##ing"]


def test_set_initial_subword_prefix_replaces_existing_metaspace(small_tokenizer: Tokenizer) -> None:
    """Setting initial_subword_prefix when a Metaspace pretokenizer already exists replaces its character in place."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model.pre_tokenizer = MetaspacePreTokenizer(replacement="▁", split=True, prepend_scheme=PrependScheme.ALWAYS)
    model = model.consolidate_vocabulary(keep=True)

    model.initial_subword_prefix = "_"
    assert model.initial_subword_prefix == "_"
    assert isinstance(model.pre_tokenizer, MetaspacePreTokenizer)
    assert model.pre_tokenizer.split is True
    assert model.pre_tokenizer.prepend_scheme == PrependScheme.ALWAYS

    call_tokenizer(model)


def test_set_initial_subword_prefix_none_removes_existing_metaspace(small_tokenizer: Tokenizer) -> None:
    """Setting initial_subword_prefix to None removes a standalone Metaspace pretokenizer entirely."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model.pre_tokenizer = MetaspacePreTokenizer(replacement="▁", split=True, prepend_scheme=PrependScheme.ALWAYS)
    model = model.consolidate_vocabulary(keep=True)
    assert model.initial_subword_prefix == "▁"

    model.initial_subword_prefix = None
    assert model.initial_subword_prefix is None
    assert model.pre_tokenizer is None

    call_tokenizer(model)


def test_set_initial_subword_prefix_none_removes_metaspace_from_sequence(small_tokenizer: Tokenizer) -> None:
    """Setting initial_subword_prefix to None removes Metaspace from a sequence, keeping the other pretokenizers."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model.pre_tokenizer = BertPreTokenizer()
    model = model.add_token_to_vocabulary("ing", is_initial=False)
    model = model.add_token_to_vocabulary("run", is_initial=True)
    model.initial_subword_prefix = "▁"
    assert isinstance(model.pre_tokenizer, PreTokenizerSequence)

    model.initial_subword_prefix = None
    assert model.initial_subword_prefix is None
    assert isinstance(model.pre_tokenizer, BertPreTokenizer)

    call_tokenizer(model)


def test_set_initial_subword_prefix_none_is_no_op_without_existing_pretokenizer(small_tokenizer: Tokenizer) -> None:
    """Setting initial_subword_prefix to None when there's no pretokenizer at all is a no-op."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    assert model.initial_subword_prefix is None
    model.initial_subword_prefix = None
    assert model.initial_subword_prefix is None
    assert model.pre_tokenizer is None


def test_set_initial_subword_prefix_no_op_for_byte_transforming_model(small_tokenizer: Tokenizer) -> None:
    """Setting initial_subword_prefix on a model that transforms into bytes is a no-op."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model.pre_tokenizer = ByteLevelPreTokenizer(add_prefix_space=True, use_regex=True, trim_offsets=True)
    assert model.initial_subword_prefix == "Ġ"
    before = model.vocabulary_size

    model.initial_subword_prefix = "X"

    assert model.initial_subword_prefix == "Ġ"
    assert model.vocabulary_size == before


def test_set_initial_subword_prefix_requires_single_character(small_tokenizer: Tokenizer) -> None:
    """Setting initial_subword_prefix to a string that isn't a single character raises."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    with pytest.raises(ValueError):
        model.initial_subword_prefix = "ab"


def test_to_normal_form(small_tokenizer: Tokenizer) -> None:
    """to_normal_form gives the vocabulary a space word prefix and drops the subword prefix."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    assert model.initial_subword_prefix is None
    assert model.continuing_subword_prefix == "##"

    normal = model.to_normal_form()

    assert normal.initial_subword_prefix == " "
    assert normal.continuing_subword_prefix == ""
    # The original model is untouched.
    assert model.initial_subword_prefix is None
    assert model.continuing_subword_prefix == "##"

    call_tokenizer(normal)


def test_to_flota(small_tokenizer: Tokenizer) -> None:
    """to_flota goes through normal form, converts the model to Unigram, and drops the word prefix by default."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)

    flota = model.to_flota()

    assert flota.model.type == ModelType.UNIGRAM
    assert dict(flota.model.vocab.root) == squared_length_scores(flota.sorted_vocabulary)
    assert flota.initial_subword_prefix is None
    # The original model is untouched.
    assert model.model.type != ModelType.UNIGRAM

    call_tokenizer(flota)


def test_to_flota_with_prefix(small_tokenizer: Tokenizer) -> None:
    """to_flota keeps the word prefix from to_normal_form when with_prefix is set."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)

    flota = model.to_flota(with_prefix=True)

    assert flota.model.type == ModelType.UNIGRAM
    assert flota.initial_subword_prefix == " "

    call_tokenizer(flota)


def test_to_flota_dedupes_prefixed_and_bare_tokens(small_tokenizer: Tokenizer) -> None:
    """to_flota drops bare tokens that collide with a prefixed token once the prefix is stripped."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model = model.add_token_to_vocabulary(" a", preprocess_token=False)
    assert "a" in model.vocabulary
    assert " a" in model.vocabulary

    flota = model.to_flota()

    assert "a" in flota.vocabulary
    assert " a" not in flota.vocabulary
    assert flota.initial_subword_prefix is None
    call_tokenizer(flota)


def test_to_normal_form_no_op_for_byte_transforming_model(small_tokenizer: Tokenizer) -> None:
    """to_normal_form is a no-op for tokenizers that transform their input into bytes."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model.pre_tokenizer = ByteLevelPreTokenizer(add_prefix_space=True, use_regex=True, trim_offsets=True)
    assert model.transforms_into_bytes
    before = model.vocabulary_size

    normal = model.to_normal_form()

    assert normal.initial_subword_prefix == "Ġ"
    assert normal.vocabulary_size == before
    assert normal is not model

    call_tokenizer(normal)


def _byte_level_bpe_model() -> TokenizerModel:
    """Create a byte-level BPE model with prefixed, bare, and partial UTF-8 tokens."""
    alphabet = sorted(TokenizersByteLevel.alphabet())
    vocab = {token: index for index, token in enumerate([*alphabet, "Ġa", "ab", "Ġab", "Ġb", "ĠÃ", "ĠĠ", "<s>"])}
    merges = [("Ġ", "a"), ("a", "b"), ("Ġ", "ab"), ("Ġ", "b"), ("Ġ", "Ã"), ("Ġ", "Ġ")]
    tokenizer = Tokenizer(TokenizersBPE(vocab=vocab, merges=merges))
    tokenizer.pre_tokenizer = TokenizersByteLevel(add_prefix_space=False)
    tokenizer.add_special_tokens(["<s>"])
    model = TokenizerModel.from_tokenizer(tokenizer)
    model.unk_token = "<s>"
    return model


@pytest.mark.parametrize("as_normalizer", [False, True])
def test_to_flota_removes_byte_level_spaces(as_normalizer: bool) -> None:
    """to_flota removes the byte-level space from tokens and input, and keeps every other byte encodable."""
    model = _byte_level_bpe_model()
    if as_normalizer:
        model.pre_tokenizer = None
        model.normalizer = ByteLevelNormalizer()

    flota = model.to_flota()

    assert not any("Ġ" in token for token in flota.vocabulary)
    assert set(TokenizersByteLevel.alphabet()) - {"Ġ"} <= set(flota.vocabulary)
    assert flota.initial_subword_prefix is None
    assert flota.tokenizer.encode("ab  b é日<s>").tokens == ["ab", "b", "Ã", "©", "æ", "Ĺ", "¥", "<s>"]
    assert flota.unk_token == "<s>"
    assert flota.added_tokens.root[0].id == flota.vocabulary["<s>"]
    assert dict(flota.model.vocab.root) == squared_length_scores(flota.sorted_vocabulary)
    assert "Ġab" in model.vocabulary


@pytest.mark.parametrize("as_normalizer", [False, True])
def test_to_flota_with_prefix_keeps_byte_level_spaces(as_normalizer: bool) -> None:
    """to_flota keeps the byte-level space and the full vocabulary when with_prefix is set."""
    model = _byte_level_bpe_model()
    if as_normalizer:
        model.pre_tokenizer = None
        model.normalizer = ByteLevelNormalizer()

    flota = model.to_flota(with_prefix=True)

    assert flota.vocabulary == model.vocabulary
    assert flota.tokenizer.encode(" ab b").tokens == ["Ġab", "Ġb"]


def test_remove_byte_level_spaces_leaves_existing_preprocessor_unchanged() -> None:
    """Removing byte-level spaces does not modify a preprocessor that was created earlier."""
    model = _byte_level_bpe_model()
    preprocessor = model.preprocessor

    model._remove_byte_level_spaces()

    assert preprocessor.initial_subword_prefix is None
    assert model.preprocessor is not preprocessor


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("normalizer", LowercaseNormalizer()),
        ("pre_tokenizer", WhitespacePreTokenizer()),
        ("post_processor", BertPostProcessor(sep=("b", 0), cls=("a", 0))),
        ("decoder", None),
        ("padding", None),
        ("truncation", None),
        ("added_tokens", AddedTokens([])),
        ("model", empty_model(ModelType.WORDPIECE)),
    ],
)
def test_setting_field_resets_caches(small_tokenizer: Tokenizer, field: str, value: Any) -> None:
    """Assigning a field resets the cached tokenizer and preprocessor."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    tokenizer, preprocessor = model.tokenizer, model.preprocessor

    setattr(model, field, value)

    assert model.tokenizer is not tokenizer
    assert model.preprocessor is not preprocessor
    assert model.tokenizer.to_str() == model.to_tokenizer().to_str()


def test_setting_prefix_uses_current_pre_tokenizer(small_tokenizer: Tokenizer) -> None:
    """Setting initial_subword_prefix gives the same vocabulary with and without filled caches."""
    vocabularies = []
    for fill_cache in (False, True):
        model = TokenizerModel.from_tokenizer(small_tokenizer)
        model.initial_subword_prefix = "_"
        if fill_cache:
            _ = model.preprocessor
        model.pre_tokenizer = None
        model.initial_subword_prefix = "@"
        vocabularies.append(model.sorted_vocabulary)
    assert vocabularies[0] == vocabularies[1]


@pytest.mark.parametrize(
    "edit",
    [
        lambda model: model._add_token_to_vocabulary("new"),
        lambda model: model._turn_into_addedtoken("a"),
        lambda model: model._replace_token_in_vocabulary("a", "new"),
        lambda model: model._remap_added_token_ids(),
        lambda model: model._remove_tokens_from_vocabulary(["a"]),
        lambda model: model._consolidate(False, model.preprocessor, model.preprocessor),
        lambda model: model._add_post_processor_inplace(BertPostProcessor(sep=("b", 0), cls=("a", 0))),
    ],
)
def test_in_place_edit_resets_tokenizer(small_tokenizer: Tokenizer, edit: Callable[[TokenizerModel], Any]) -> None:
    """In-place edits reset the cached tokenizer."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    tokenizer = model.tokenizer

    edit(model)

    assert model.tokenizer is not tokenizer
    assert model.tokenizer.to_str() == model.to_tokenizer().to_str()


def test_set_adds_prefix_space_updates_preprocessor() -> None:
    """Setting adds_prefix_space is reflected in the preprocessor."""
    model = _byte_level_bpe_model()
    assert model.preprocessor.initial_subword_prefix is None

    model.adds_prefix_space = True

    assert model.preprocessor.initial_subword_prefix == "Ġ"
    assert model.preprocessor.preprocess("ab", had_initial_subword_prefix=True) == ["Ġab"]


def test_prune_added_tokens_keeps_tokens_in_post_processor_sequence(small_tokenizer: Tokenizer) -> None:
    """Pruning keeps tokens referenced by a template nested inside a PostProcessorSequence."""
    model = TokenizerModel.from_tokenizer(small_tokenizer).add_addedtokens(["[X]", "[Y]", "[Z]"])
    template = TemplatePostProcessor.from_tokens(("[X]", model.vocabulary["[X]"]), ("[Y]", model.vocabulary["[Y]"]))
    model = model.add_post_processor(
        PostProcessorSequence(
            processors=[ByteLevelPostProcessor(add_prefix_space=False, trim_offsets=False, use_regex=False), template]
        )
    )
    assert model.bos == ["[X]"]
    assert model.eos == ["[Y]"]

    model = model.prune_added_tokens()

    contents = [x.content for x in model.added_tokens.root]
    assert "[X]" in contents
    assert "[Y]" in contents
    assert "[Z]" not in contents
    call_tokenizer(model)


def test_add_post_processor_adds_missing_tokens_as_special(small_tokenizer: Tokenizer) -> None:
    """Tokens referenced by a new post-processor that are missing from the vocabulary become special added tokens."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model = model.add_post_processor(BertPostProcessor(sep=("[NEWSEP]", 0), cls=("[NEWCLS]", 0)))

    for token in ("[NEWSEP]", "[NEWCLS]"):
        added = model.added_tokens.get_token(token)
        assert added is not None
        assert added.special
    assert model.eos_ids == [model.vocabulary["[NEWSEP]"]]
    assert model.bos_ids == [model.vocabulary["[NEWCLS]"]]


def test_prompt_after_bos_keeps_bos(small_tokenizer: Tokenizer) -> None:
    """Setting a prompt after an existing BOS keeps that BOS as `bos`."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model = model.add_pre_tokenizer(WhitespaceSplitPreTokenizer())
    model.post_processor = TemplatePostProcessor.from_tokens(
        ("[CLS]", model.vocabulary["[CLS]"]), ("[SEP]", model.vocabulary["[SEP]"])
    )
    model.prompt = "a b"
    assert model.bos == ["[CLS]"]
    assert model.eos == ["[SEP]"]


def test_normalizer_sequence_serialization_has_no_extra_fields(small_tokenizer: Tokenizer) -> None:
    """A normalizer sequence serializes only `type` and `normalizers`."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model = model.add_normalizer(LowercaseNormalizer()).add_normalizer(NFKCNormalizer())
    assert set(json.loads(model.model_dump_json())["normalizer"]) == {"type", "normalizers"}


def test_initial_subword_prefix_byte_level_without_prefix_space(small_tokenizer: Tokenizer) -> None:
    """A byte-level model that doesn't add a prefix space has no initial subword prefix."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    model.pre_tokenizer = ByteLevelPreTokenizer(add_prefix_space=False, use_regex=True, trim_offsets=True)
    assert model.initial_subword_prefix is None
    assert model.preprocessor.initial_subword_prefix is None


def test_unset_continuing_subword_prefix_with_none(small_tokenizer: Tokenizer) -> None:
    """Setting the continuing subword prefix to None removes it."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    assert model.continuing_subword_prefix == "##"
    model.continuing_subword_prefix = None
    assert model.continuing_subword_prefix == ""
    call_tokenizer(model)


@pytest.mark.parametrize("is_initial,expected", [(True, "x"), (False, "##x")])
def test_replace_token_in_vocabulary_is_initial(small_tokenizer: Tokenizer, is_initial: bool, expected: str) -> None:
    """`is_initial` controls whether the replacement gets a continuing subword prefix."""
    model = TokenizerModel.from_tokenizer(small_tokenizer)
    old = next(token for token in model.vocabulary if token not in ("x", "##x") and not token.startswith("["))
    model = model.replace_token_in_vocabulary(old, "x", is_initial=is_initial)
    assert expected in model.vocabulary


class _MethodTokenizer(PreTrainedTokenizerFast):
    def custom_method(self) -> str:
        """Return a fixed string."""
        return "custom"


class _RebuildingTokenizer(PreTrainedTokenizerFast):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Replace the pipeline after construction."""
        super().__init__(*args, **kwargs)
        self.backend_tokenizer.normalizer = Prepend("x")
        self.backend_tokenizer.post_processor = TemplateProcessing(single="[SEP] $A", special_tokens=[("[SEP]", 1)])


class _DefaultTokenTokenizer(PreTrainedTokenizerFast):
    def __init__(self, *args: Any, mask_token: str | None = "<default_mask>", **kwargs: Any) -> None:
        """Set a default mask token."""
        super().__init__(*args, mask_token=mask_token, **kwargs)


class _VocabularyTokenizer(PreTrainedTokenizerFast):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Add a token to the vocabulary."""
        super().__init__(*args, **kwargs)
        self.add_tokens(["<extra>"])


class _FailingTokenizer(PreTrainedTokenizerFast):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Raise an error."""
        raise ValueError("no")


def _model_with_class(small_tokenizer: Tokenizer, tokenizer_class: type[PreTrainedTokenizerFast]) -> TokenizerModel:
    """Create a model that was loaded from the given transformers class."""
    model = TokenizerModel.from_transformers_tokenizer(PreTrainedTokenizerFast(tokenizer_object=small_tokenizer))
    model._original_class = tokenizer_class
    return model


def test_to_transformers_returns_original_class(small_tokenizer: Tokenizer) -> None:
    """`to_transformers()` returns the class the model was loaded from."""
    model = TokenizerModel.from_transformers_tokenizer(_MethodTokenizer(tokenizer_object=small_tokenizer))
    converted = model.add_normalizer(LowercaseNormalizer()).to_transformers()
    assert isinstance(converted, _MethodTokenizer)
    assert converted.custom_method() == "custom"


def test_to_transformers_restores_pipeline(small_tokenizer: Tokenizer) -> None:
    """The pipeline of the model replaces a pipeline built by the original class."""
    model = _model_with_class(small_tokenizer, _RebuildingTokenizer)
    model.normalizer = LowercaseNormalizer()
    converted = model.to_transformers()
    assert type(converted) is _RebuildingTokenizer
    expected = model.to_tokenizer().encode("Hello World").ids
    assert converted("Hello World")["input_ids"] == expected


def test_to_transformers_does_not_add_default_tokens(small_tokenizer: Tokenizer) -> None:
    """Default special tokens of the original class are not added to the vocabulary."""
    model = _model_with_class(small_tokenizer, _DefaultTokenTokenizer)
    converted = model.to_transformers()
    assert type(converted) is _DefaultTokenTokenizer
    assert converted.mask_token is None
    assert converted.get_vocab() == model.vocabulary


@pytest.mark.parametrize("tokenizer_class", [_FailingTokenizer, _VocabularyTokenizer])
def test_to_transformers_falls_back_to_generic_class(
    tokenizer_class: type[PreTrainedTokenizerFast], small_tokenizer: Tokenizer, caplog: pytest.LogCaptureFixture
) -> None:
    """The generic class is used if the original class cannot be constructed or changes the vocabulary."""
    model = _model_with_class(small_tokenizer, tokenizer_class)
    assert type(model.to_transformers()) is PreTrainedTokenizerFast
    assert f"Could not construct {tokenizer_class.__name__}" in caplog.text


@pytest.mark.parametrize(
    "transform",
    [lambda x: x, copy.deepcopy, lambda x: pickle.loads(pickle.dumps(x))],
    ids=["direct", "deepcopy", "pickle"],
)
@pytest.mark.parametrize("name", ["bert-base-uncased", "gpt2"])
def test_save_routes_are_equivalent(name: str, transform: Callable[[Any], Any], tmp_path: Path) -> None:
    """Saving via `to_transformers()` writes the same files as `save_pretrained()`, and keeps edits on reload."""
    original = AutoTokenizer.from_pretrained(f"tests/data/{name}")
    assert isinstance(original, PreTrainedTokenizerFast)
    model = TokenizerModel.from_transformers_tokenizer(original)
    model = model.add_pre_tokenizer(DigitsPreTokenizer(individual_digits=True))
    converted = transform(model.to_transformers())
    assert type(converted) is type(original)

    converted.save_pretrained(tmp_path / "transformers")
    model.save_pretrained(tmp_path / "skeletoken")
    files = {path.name: path.read_text() for path in (tmp_path / "transformers").iterdir()}
    assert files == {path.name: path.read_text() for path in (tmp_path / "skeletoken").iterdir()}
    assert json.loads(files["tokenizer_config.json"])["tokenizer_class"] == "PreTrainedTokenizerFast"

    reloaded = AutoTokenizer.from_pretrained(tmp_path / "transformers")
    assert reloaded("in 2024")["input_ids"] == model.to_tokenizer().encode("in 2024").ids


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({}, {}),
        (
            {"extra_special_tokens": ["<a>"], "mask_token": "<m>"},
            {"additional_special_tokens": ["<a>"], "mask_token": "<m>"},
        ),
        (
            {"image_token": "<i>", "add_bos_token": True},
            {"image_token": "<i>", "add_bos_token": True, "extra_special_tokens": {"image_token": "<i>"}},
        ),
        (
            {"extra_special_tokens": ["<a>"], "image_token": "<i>"},
            {"additional_special_tokens": ["<a>"], "image_token": "<i>"},
        ),
        (
            {"extra_special_tokens": {"image_token": "<i>"}, "additional_special_tokens": ["<a>"]},
            {"extra_special_tokens": {"image_token": "<i>"}, "additional_special_tokens": ["<a>"]},
        ),
        ({"extra_special_tokens": {}, "additional_special_tokens": ["<a>"]}, {"additional_special_tokens": ["<a>"]}),
    ],
    ids=["empty", "list", "named", "list-and-named", "list-and-dict", "list-and-empty-dict"],
)
def test_to_portable_config(config: dict[str, Any], expected: dict[str, Any]) -> None:
    """Special tokens are stored in fields that every supported transformers version reads."""
    result = _to_portable_config({"tokenizer_class": "TokenizersBackend", **config})
    assert result == {"tokenizer_class": "PreTrainedTokenizerFast", **expected}


@pytest.mark.parametrize("tokenizer_class", [None, PreTrainedTokenizerFast])
def test_generic_class_is_saved_with_portable_name(
    tokenizer_class: type[PreTrainedTokenizerFast] | None, small_tokenizer: Tokenizer, tmp_path: Path
) -> None:
    """A tokenizer without an original class is saved under the name that every transformers version has."""
    TokenizerModel.from_tokenizer(small_tokenizer).save_pretrained(tmp_path, tokenizer_class=tokenizer_class)
    config = json.loads((tmp_path / "tokenizer_config.json").read_text())
    assert config["tokenizer_class"] == "PreTrainedTokenizerFast"
    assert type(AutoTokenizer.from_pretrained(tmp_path)) is PreTrainedTokenizerFast


@pytest.mark.parametrize(
    "tokens",
    [
        {"additional_special_tokens": ["[SEP]"]},
        {"extra_special_tokens": {"image_token": "[MASK]"}},
        {"additional_special_tokens": ["[SEP]"], "image_token": "[MASK]"},
    ],
    ids=["list", "named", "list-and-named"],
)
def test_special_tokens_survive_save(tokens: dict[str, Any], small_tokenizer: Tokenizer, tmp_path: Path) -> None:
    """Listed and named special tokens are the same after saving and loading."""
    hf_tokenizer = PreTrainedTokenizerFast(tokenizer_object=small_tokenizer, **tokens)
    converted = TokenizerModel.from_transformers_tokenizer(hf_tokenizer).to_transformers()
    converted.save_pretrained(tmp_path)
    reloaded = AutoTokenizer.from_pretrained(tmp_path)
    assert set(reloaded.all_special_tokens) == set(converted.all_special_tokens)
    assert reloaded.extra_special_tokens == converted.extra_special_tokens
    assert getattr(reloaded, "image_token", None) == getattr(converted, "image_token", None)


def test_explicit_class_is_saved(tmp_path: Path) -> None:
    """An explicitly passed class is written to the saved config."""
    original = AutoTokenizer.from_pretrained("tests/data/gpt2")
    assert isinstance(original, PreTrainedTokenizerFast)
    model = TokenizerModel.from_transformers_tokenizer(original)
    model.save_pretrained(tmp_path, tokenizer_class=type(original))
    config = json.loads((tmp_path / "tokenizer_config.json").read_text())
    assert config["tokenizer_class"].removesuffix("Fast") == "GPT2Tokenizer"


class _LowercasingTokenizer(PreTrainedTokenizerFast):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Change every component of the pipeline."""
        super().__init__(*args, **kwargs)
        self.backend_tokenizer.normalizer = Lowercase()
        self.backend_tokenizer.pre_tokenizer = Whitespace()
        self.backend_tokenizer.decoder = Fuse()
        self.backend_tokenizer.post_processor = TemplateProcessing(single="[SEP] $A", special_tokens=[("[SEP]", 1)])
        self.add_tokens(["<extra>"])


@pytest.mark.parametrize("name", ["bert-base-uncased", "gpt2"])
def test_save_pretrained_verifies(name: str, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """An edited tokenizer is loaded as saved, and no warning is logged."""
    model = TokenizerModel.from_pretrained(f"tests/data/{name}")
    model = model.add_pre_tokenizer(DigitsPreTokenizer(individual_digits=True))
    caplog.clear()
    model.save_pretrained(tmp_path)
    assert "AutoTokenizer" not in caplog.text
    assert model.verify_pretrained(tmp_path) == []


def test_verify_pretrained_returns_differences(tmp_path: Path) -> None:
    """`verify_pretrained` returns the components that differ from the saved tokenizer."""
    model = TokenizerModel.from_pretrained("tests/data/bert-base-uncased")
    model.save_pretrained(tmp_path)
    assert model.add_normalizer(LowercaseNormalizer()).verify_pretrained(tmp_path) == ["normalizer"]
    assert model.add_token_to_vocabulary("skeletoken").verify_pretrained(tmp_path) == ["model"]


@pytest.mark.parametrize("verify", [True, False])
def test_save_pretrained_warns_if_loaded_differently(
    verify: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A warning names the class and the components that change on load, unless `verify` is False."""
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", _LowercasingTokenizer.from_pretrained)
    model = TokenizerModel.from_tokenizer(Tokenizer.from_file("tests/data/wordpiece/tokenizer.json"))
    model.save_pretrained(tmp_path, verify=verify)
    expected = "_LowercasingTokenizer, which changes: normalizer, pre_tokenizer, decoder, post_processor"
    assert (expected in caplog.text) == verify


def test_save_pretrained_warns_if_not_loadable(
    small_tokenizer: Tokenizer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A tokenizer that cannot be loaded is still saved, and logs a warning."""
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", _FailingTokenizer.from_pretrained)
    TokenizerModel.from_tokenizer(small_tokenizer).save_pretrained(tmp_path)
    assert "AutoTokenizer could not load" in caplog.text
    assert (tmp_path / "tokenizer.json").exists()
