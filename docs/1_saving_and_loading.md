# Saving and loading a `TokenizerModel`

`skeletoken` supports saving and loading from a variety of formats, including.

1. transformers.PreTrainedTokenizerFast
2. Tokenizers

In all cases, loading from remote and local directories is handled by `skeletoken`, so no manual loading is necessary.

## Loading a `TokenizerModel`

Loading a tokenizer can be done using the `from_pretrained` function.

```python
from skeletoken import TokenizerModel
from transformers import AutoTokenizer

# Loads the mixedbread/mxbai/embed-large-v1 tokenizer
model = TokenizerModel.from_pretrained("mixedbread-ai/mxbai-embed-large-v1")

# Loading a local tokenizer
tokenizer = AutoTokenizer.from_pretrained("mixedbread-ai/mxbai-embed-large-v1")
tokenizer.save_pretrained("my_temporary_dir")

model = TokenizerModel.from_pretrained("my_temporary_dir")
# Explicit for hf tokenizers
model = TokenizerModel.from_transformers("my_temporary_dir")

# Works for tokenizer.json as well
model = TokenizerModel.from_pretrained("my_temporary_dir/tokenizer.json")

```

When in doubt, always use the folder, i.e., load from `my_temporary_dir` instead of `my_temporary_dir/tokenizer.json`. If present, this will give `skeletoken` extra context and attributes to work with. If there is no information present, it will be equivalent to `my_temporary_dir/tokenizer.json`.

You can also load a `TokenizerModel` from an in-memory tokenizer. This is otherwise equivalent to `from_pretrained`, above, but can be useful if you load your model in another way.

```python
from tokenizers import Tokenizer
from transformers import AutoTokenizer

from skeletoken import TokenizerModel

hf_tokenizer = AutoTokenizer.from_pretrained("mixedbread-ai/mxbai-embed-large-v1")

model = TokenizerModel.from_transformers_tokenizer(hf_tokenizer)

tokenizer = Tokenizer.from_pretrained("mixedbread-ai/mxbai-embed-large-v1")
model = TokenizerModel.from_tokenizer(tokenizer)

```

## Converting a `TokenizerModel` to a tokenizer

There's a couple of ways of turning a `TokenizerModel` into a tokenizer:

```python
from skeletoken import TokenizerModel
from transformers import AutoTokenizer

# Loads the mixedbread/mxbai/embed-large-v1 tokenizer
model = TokenizerModel.from_pretrained("mixedbread-ai/mxbai-embed-large-v1")

bare_tokenizer = model.to_tokenizer()
transformers_tokenizer = model.to_transformers()

```

`to_transformers` returns the class the tokenizer was loaded with, so methods and attributes specific to that class keep working. If the model was not loaded from a transformers tokenizer, it returns a `PreTrainedTokenizerFast`.

```python
from transformers import AutoTokenizer

from skeletoken import TokenizerModel

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = TokenizerModel.from_transformers_tokenizer(tokenizer)

print(type(model.to_transformers()).__name__)
# GPT2Tokenizer
# (GPT2TokenizerFast with transformers<5)
```

When you save the result, the generic class is written to `tokenizer_config.json`. This is `TokenizersBackend` in `transformers>=5`, and `PreTrainedTokenizerFast` in older versions. `model.save_pretrained(path)` and `model.to_transformers().save_pretrained(path)` write the same files.

This is because in `transformers>=5`, classes such as `BertTokenizer` and `GPT2Tokenizer` rebuild their normalizer, pre-tokenizer and decoder when they are loaded, so changes you made to these would be lost. The generic class loads `tokenizer.json` as is, but does not have the methods of the original class.

To save a specific class, pass it as `tokenizer_class` to `to_transformers` or `save_pretrained`. With `transformers>=5`, only do this if you did not change the normalizer, pre-tokenizer or decoder.

A tokenizer saved as `TokenizersBackend` cannot be loaded with `transformers<5`, because that class does not exist there.

## Saving a `TokenizerModel`

There's many ways to save a tokenizer.

### As a JSON object or string

While it is possible to directly dump the tokenizer object using pydantic's built-in model dump, it is actually preferred to first turn it into a tokenizer. That way, you get instant validation for your tokenizer. So, while this is possible:

```python
from tokenizers import Tokenizer

from skeletoken import TokenizerModel

model = TokenizerModel.from_pretrained("gpt2")
string = model.model_dump_json()

tokenizer = Tokenizer.from_str(string)

with open("temp.json", "w") as f:
    f.write(string)

tokenizer = Tokenizer.from_file("temp.json")

```

The preferred way to do it is by first converting, and then saving.

```python
from tokenizers import Tokenizer

from skeletoken import TokenizerModel

model = TokenizerModel.from_pretrained("gpt2")
tokenizer = model.to_tokenizer()

tokenizer.save("hello.json")

# Or to a HF tokenizer
tokenizer = model.to_transformers()

tokenizer.save_pretrained("my_tokenizer")

```
