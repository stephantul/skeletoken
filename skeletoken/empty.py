from typing import TYPE_CHECKING

from skeletoken.models import ModelType, empty_model

if TYPE_CHECKING:
    from skeletoken.base import TokenizerModel  # pragma: no cover


def empty_tokenizer(model_type: ModelType = ModelType.BPE) -> "TokenizerModel":
    """Create an empty tokenizer model. Used to start from scratch."""
    from skeletoken.base import TokenizerModel

    model = empty_model(model_type)
    return TokenizerModel(
        model=model,
        normalizer=None,
        pre_tokenizer=None,
        post_processor=None,
        decoder=None,
    )
