from pathlib import Path

import pytest

pytest.importorskip("sentence_transformers")
torch = pytest.importorskip("torch")

from sentence_transformers import SentenceTransformer  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

from skeletoken import TokenizerModel  # noqa: E402
from skeletoken.external.sentence_transformers import reshape_embeddings  # noqa: E402
from skeletoken.pre_tokenizers import DigitsPreTokenizer  # noqa: E402

_TOKENIZER_PATH = "tests/data/bert-base-cased"


def test_reshape_embeddings_remaps_and_swaps_tokenizer(small_bert_checkpoint_dir: str) -> None:
    """Test that reshape_embeddings remaps existing rows and installs the new tokenizer."""
    model = SentenceTransformer(small_bert_checkpoint_dir, local_files_only=True)
    tokenizer_model = TokenizerModel.from_pretrained(_TOKENIZER_PATH)
    decased = tokenizer_model.decase_vocabulary()

    embeddings_before = model[0].get_parameter("auto_model.embeddings.word_embeddings.weight").clone()
    original_tokenizer = model.tokenizer
    original_tokenizer_class = type(original_tokenizer)

    reshaped = reshape_embeddings(model, decased)

    # reshape_embeddings must not mutate its input: same shape/values/tokenizer as before the call.
    assert reshaped is not model
    assert model[0].get_parameter("auto_model.embeddings.word_embeddings.weight").shape == embeddings_before.shape
    assert torch.equal(model[0].get_parameter("auto_model.embeddings.word_embeddings.weight"), embeddings_before)
    assert model.tokenizer is original_tokenizer

    embeddings_after = reshaped[0].get_parameter("auto_model.embeddings.word_embeddings.weight")
    assert embeddings_after.shape[0] == decased.vocabulary_size

    delta = decased.model_delta
    assert len(delta.token_mapping) > 1000
    for new_id, old_id in delta.token_mapping.items():
        assert torch.allclose(embeddings_after[new_id], embeddings_before[old_id])

    # The tokenizer actually got replaced, not just the embedding matrix.
    assert type(reshaped.tokenizer) is original_tokenizer_class
    assert reshaped.tokenizer("amsterdam")["input_ids"] == reshaped.tokenizer("Amsterdam")["input_ids"]

    old_id_amsterdam = tokenizer_model.vocabulary["Amsterdam"]
    new_id_amsterdam = decased.vocabulary["amsterdam"]
    assert "amsterdam" not in delta.new_tokens
    assert delta.token_mapping[new_id_amsterdam] == old_id_amsterdam
    assert torch.allclose(embeddings_after[new_id_amsterdam], embeddings_before[old_id_amsterdam])

    # encode() must not crash after the swap.
    vector = reshaped.encode("Hello Amsterdam")
    assert vector.shape == (8,)


def test_reshape_embeddings_refreshes_multi_vector_mask_skiplist(small_bert_checkpoint_dir: str) -> None:
    """MultiVectorMask caches skiplist token ids from the tokenizer at construction time.

    After decasing shifts the vocabulary, those ids must be re-resolved against the new
    tokenizer, not left pointing at whatever token now happens to sit at the old index.
    """
    pytest.importorskip("sentence_transformers.multi_vector_encoder")
    from sentence_transformers import MultiVectorEncoder  # type: ignore[attr-defined]
    from sentence_transformers.base.modules.transformer import Transformer
    from sentence_transformers.multi_vector_encoder.modules import MultiVectorMask

    transformer = Transformer(small_bert_checkpoint_dir)
    mask = MultiVectorMask(skiplist_words=["."], skiplist_tasks=["document"])
    model = MultiVectorEncoder(modules=[transformer, mask])

    tokenizer_model = TokenizerModel.from_pretrained(_TOKENIZER_PATH)
    decased = tokenizer_model.decase_vocabulary()
    old_id = tokenizer_model.vocabulary["."]
    new_id = decased.vocabulary["."]
    assert old_id != new_id

    reshaped = reshape_embeddings(model, decased)

    assert reshaped[1]._skiplist_ids.tolist() == [new_id]


def test_reshape_embeddings_preserves_encode_output_for_unchanged_case(small_bert_checkpoint_dir: str) -> None:
    """docs/3_editing_models.md example: decasing must not change encode() output."""
    np = pytest.importorskip("numpy")
    model = SentenceTransformer(small_bert_checkpoint_dir, local_files_only=True)
    tokenizer_model = TokenizerModel.from_pretrained(_TOKENIZER_PATH)
    decased = tokenizer_model.decase_vocabulary()

    test_string = "this is a test string"
    x = model.encode(test_string)

    decased_model = reshape_embeddings(model, decased)
    x2 = decased_model.encode(test_string)

    assert np.allclose(x, x2)


def test_reshape_embeddings_new_token_gets_a_row(small_bert_checkpoint_dir: str) -> None:
    """Test that a token added after loading gets a real (non-degenerate) embedding row."""
    model = SentenceTransformer(small_bert_checkpoint_dir, local_files_only=True)
    original_vocab_size = model[0].get_parameter("auto_model.embeddings.word_embeddings.weight").shape[0]
    tokenizer_model = TokenizerModel.from_pretrained(_TOKENIZER_PATH)
    added = tokenizer_model.add_token_to_vocabulary("skeletokentesttoken")

    reshaped = reshape_embeddings(model, added)

    # The original model's vocabulary size must be untouched by the reshape.
    assert model[0].get_parameter("auto_model.embeddings.word_embeddings.weight").shape[0] == original_vocab_size

    embeddings_after = reshaped[0].get_parameter("auto_model.embeddings.word_embeddings.weight")
    assert embeddings_after.shape[0] == added.vocabulary_size == tokenizer_model.vocabulary_size + 1

    new_id = added.vocabulary["skeletokentesttoken"]
    cls_id = added.vocabulary["[CLS]"]
    sep_id = added.vocabulary["[SEP]"]
    assert reshaped.tokenizer("skeletokentesttoken")["input_ids"] == [cls_id, new_id, sep_id]


def test_reshape_embeddings_batch_added_tokens_get_rows(small_bert_checkpoint_dir: str) -> None:
    """Test that batch-adding tokens via add_tokens_to_vocabulary each get a real embedding row."""
    model = SentenceTransformer(small_bert_checkpoint_dir, local_files_only=True)
    original_vocab_size = model[0].get_parameter("auto_model.embeddings.word_embeddings.weight").shape[0]
    tokenizer_model = TokenizerModel.from_pretrained(_TOKENIZER_PATH)
    new_tokens = ["skeletokentesttoken", "anothernewtoken"]
    added = tokenizer_model.add_tokens_to_vocabulary(new_tokens)

    reshaped = reshape_embeddings(model, added)

    assert model[0].get_parameter("auto_model.embeddings.word_embeddings.weight").shape[0] == original_vocab_size
    embeddings_after = reshaped[0].get_parameter("auto_model.embeddings.word_embeddings.weight")
    assert embeddings_after.shape[0] == added.vocabulary_size == tokenizer_model.vocabulary_size + len(new_tokens)

    cls_id = added.vocabulary["[CLS]"]
    sep_id = added.vocabulary["[SEP]"]
    for token in new_tokens:
        new_id = added.vocabulary[token]
        assert reshaped.tokenizer(token)["input_ids"] == [cls_id, new_id, sep_id]


def test_reshape_embeddings_new_added_token_gets_a_row(small_bert_checkpoint_dir: str) -> None:
    """Test that a special/added token added after loading gets a real (non-degenerate) row."""
    model = SentenceTransformer(small_bert_checkpoint_dir, local_files_only=True)
    original_vocab_size = model[0].get_parameter("auto_model.embeddings.word_embeddings.weight").shape[0]
    tokenizer_model = TokenizerModel.from_pretrained(_TOKENIZER_PATH)
    added = tokenizer_model.add_addedtoken("[SKELETOKEN]", is_special=True)

    reshaped = reshape_embeddings(model, added)

    assert model[0].get_parameter("auto_model.embeddings.word_embeddings.weight").shape[0] == original_vocab_size
    embeddings_after = reshaped[0].get_parameter("auto_model.embeddings.word_embeddings.weight")
    assert embeddings_after.shape[0] == added.vocabulary_size == tokenizer_model.vocabulary_size + 1

    new_id = added.vocabulary["[SKELETOKEN]"]
    cls_id = added.vocabulary["[CLS]"]
    sep_id = added.vocabulary["[SEP]"]
    assert reshaped.tokenizer("[SKELETOKEN]")["input_ids"] == [cls_id, new_id, sep_id]


def test_reshape_embeddings_batch_added_special_tokens_get_rows(small_bert_checkpoint_dir: str) -> None:
    """Test that batch-adding special tokens via add_addedtokens each get a real embedding row."""
    model = SentenceTransformer(small_bert_checkpoint_dir, local_files_only=True)
    original_vocab_size = model[0].get_parameter("auto_model.embeddings.word_embeddings.weight").shape[0]
    tokenizer_model = TokenizerModel.from_pretrained(_TOKENIZER_PATH)
    new_tokens = ["[PROTEIN]", "[DISEASE]", "[DRUG]"]
    added = tokenizer_model.add_addedtokens(new_tokens, is_special=True)

    reshaped = reshape_embeddings(model, added)

    assert model[0].get_parameter("auto_model.embeddings.word_embeddings.weight").shape[0] == original_vocab_size
    embeddings_after = reshaped[0].get_parameter("auto_model.embeddings.word_embeddings.weight")
    assert embeddings_after.shape[0] == added.vocabulary_size == tokenizer_model.vocabulary_size + len(new_tokens)

    cls_id = added.vocabulary["[CLS]"]
    sep_id = added.vocabulary["[SEP]"]
    for token in new_tokens:
        new_id = added.vocabulary[token]
        assert reshaped.tokenizer(token)["input_ids"] == [cls_id, new_id, sep_id]


def test_edited_tokenizer_survives_model_save(bert_class_checkpoint_dir: str, tmp_path: Path) -> None:
    """An edited tokenizer keeps its class in memory, and its edit when the model is saved and reloaded."""
    model = SentenceTransformer(bert_class_checkpoint_dir, local_files_only=True)
    tokenizer_class = type(model.tokenizer)
    assert tokenizer_class is not PreTrainedTokenizerFast
    edited = TokenizerModel.from_transformers_tokenizer(model.tokenizer)
    edited = edited.add_pre_tokenizer(DigitsPreTokenizer(individual_digits=True))
    expected = edited.to_transformers()("in 2024")["input_ids"]
    assert model.tokenizer("in 2024")["input_ids"] != expected

    reshaped = reshape_embeddings(model, edited)
    assert type(reshaped.tokenizer) is tokenizer_class
    assert reshaped.tokenizer("in 2024")["input_ids"] == expected

    reshaped.save_pretrained(str(tmp_path))
    reloaded = SentenceTransformer(str(tmp_path), local_files_only=True)
    assert reloaded.tokenizer("in 2024")["input_ids"] == expected
