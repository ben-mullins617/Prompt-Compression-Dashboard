# Data generation

`generate_hidden_states.py` downloads
[`google/gemma-4-31B-it`](https://huggingface.co/google/gemma-4-31B-it) and
[`obalcells/longfact-augmented-prompts`](https://huggingface.co/datasets/obalcells/longfact-augmented-prompts)
through the Hugging Face cache. It selects a dataset question, generates a
response, and saves the model's residual-stream states.

## Requirements

- Python 3.10 or newer
- A Hugging Face account with access to the model, if access is gated
- Enough disk, RAM, and accelerator memory for a 33B-parameter BF16 checkpoint

Create an environment and install the dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
hf auth login
```

On Linux or macOS, activate the environment with
`source .venv/bin/activate`.

## Run

```bash
python generate_hidden_states.py
```

The default run uses row `0`, truncates the formatted input to 256 tokens,
generates up to 64 tokens, and writes:

- `output/run.json`: prompt, response, dimensions, and run metadata
- `output/residual_stream.pt`: token IDs and the final-token residual vector
  at the embedding output and after every transformer block

Choose a different dataset row or supply a prompt directly:

```bash
python generate_hidden_states.py --row 42
python generate_hidden_states.py --prompt "Explain why the sky is blue."
```

Save every token position at every residual-stream point:

```bash
python generate_hidden_states.py --save-full-residual-stream
```

The full stream can consume hundreds of megabytes, depending on sequence
length. Load either artifact with:

```python
import torch

artifact = torch.load("output/residual_stream.pt", weights_only=True)
states = artifact["states"]
```

## Jacobian Scopes

`jacobian_scopes.py` implements the three token-level attribution methods from
[Jacobian Scopes](https://arxiv.org/abs/2601.16407):

- Semantic Scope: influence on a selected next-token logit
- Fisher Scope: influence along the predictive distribution's principal Fisher
  direction
- Temperature Scope: influence on the final hidden state's norm

Run it after generating `residual_stream.pt`:

```bash
python jacobian_scopes.py
python jacobian_scopes.py --target-token-id 1234
```

The script saves `output/jacobian_scopes.pt`, containing one influence score per
saved token for each method, plus `output/jacobian_scopes.json`. When no target
is supplied, Semantic Scope uses the model's argmax next token.

The residual tensors in `residual_stream.pt` are detached. Because all three
algorithms require the Jacobian from the final hidden state to each input
embedding, the script reloads the artifact's model and replays its saved token
IDs with gradients enabled. Fisher Scope uses matrix-free power iteration, so
it never materializes the vocabulary-sized Fisher covariance or the full
input-output Jacobian.

## Test

Install the development dependencies and run the test suite:

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use in-memory model, processor, and dataset fakes. They do not access
Hugging Face, download model weights, or require an accelerator.
