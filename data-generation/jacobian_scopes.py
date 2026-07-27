"""Compute the three Jacobian Scopes from a generated residual-stream artifact.

The saved states are detached, so this script reloads the model and replays the
saved token IDs with differentiable input embeddings.  This is necessary to
compute the input-to-final-hidden-state Jacobian used by all three methods.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from transformers import AutoModelForMultimodalLM, AutoProcessor


def fisher_matrix_vector_product(
    vector: torch.Tensor,
    probabilities: torch.Tensor,
    unembedding_weight: torch.Tensor,
) -> torch.Tensor:
    """Return Fv for F = W.T (diag(p) - p p.T) W without forming F."""
    projected = F.linear(vector, unembedding_weight)
    centered = probabilities * (
        projected - torch.dot(probabilities, projected)
    )
    return F.linear(centered, unembedding_weight.T)


def principal_fisher_direction(
    probabilities: torch.Tensor,
    unembedding_weight: torch.Tensor,
    iterations: int = 50,
    tolerance: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Find the leading Fisher eigenvector with matrix-free power iteration."""
    if iterations < 1:
        raise ValueError("iterations must be positive")
    vector = torch.ones(
        unembedding_weight.shape[1],
        device=unembedding_weight.device,
        dtype=unembedding_weight.dtype,
    )
    vector = F.normalize(vector, dim=0)
    for _ in range(iterations):
        updated = fisher_matrix_vector_product(
            vector, probabilities, unembedding_weight
        )
        norm = torch.linalg.vector_norm(updated)
        if norm <= torch.finfo(updated.dtype).eps:
            return vector, norm
        updated = updated / norm
        # Eigenvector sign is immaterial.
        if torch.minimum(
            torch.linalg.vector_norm(updated - vector),
            torch.linalg.vector_norm(updated + vector),
        ) <= tolerance:
            vector = updated
            break
        vector = updated
    eigenvalue = torch.dot(
        vector,
        fisher_matrix_vector_product(vector, probabilities, unembedding_weight),
    )
    return vector, eigenvalue


def influence_scores(
    scalar: torch.Tensor,
    input_embeddings: torch.Tensor,
    *,
    retain_graph: bool,
) -> torch.Tensor:
    """Compute ||d scalar / d x_t||_2 for every input position."""
    gradient = torch.autograd.grad(
        scalar, input_embeddings, retain_graph=retain_graph
    )[0]
    return torch.linalg.vector_norm(gradient[0].float(), dim=-1)


def compute_scopes(
    final_hidden: torch.Tensor,
    logits: torch.Tensor,
    input_embeddings: torch.Tensor,
    unembedding_weight: torch.Tensor,
    target_token_id: int,
    *,
    fisher_iterations: int = 50,
    fisher_tolerance: float = 1e-6,
) -> dict[str, torch.Tensor]:
    """Compute Semantic, Fisher, and Temperature Scope token influences."""
    if not 0 <= target_token_id < logits.numel():
        raise ValueError("target_token_id is outside the model vocabulary")

    # Keep the vocabulary-sized unembedding in its model dtype.  Casting Gemma
    # 4's full output head to float32 would add several GB of peak memory.
    weight = unembedding_weight.detach()
    probabilities = logits.detach().float().softmax(dim=-1).to(weight.dtype)
    fisher_direction, fisher_eigenvalue = principal_fisher_direction(
        probabilities, weight, fisher_iterations, fisher_tolerance
    )
    # Projection directions are constants in the paper's VJP definition.
    semantic_loss = torch.dot(
        final_hidden, unembedding_weight[target_token_id].detach()
    )
    fisher_loss = torch.dot(
        final_hidden, fisher_direction.detach().to(final_hidden.dtype)
    )
    temperature_loss = torch.linalg.vector_norm(final_hidden.float())

    return {
        "semantic": influence_scores(
            semantic_loss, input_embeddings, retain_graph=True
        ),
        "fisher": influence_scores(
            fisher_loss, input_embeddings, retain_graph=True
        ),
        "temperature": influence_scores(
            temperature_loss, input_embeddings, retain_graph=False
        ),
        "fisher_eigenvalue": fisher_eigenvalue.detach().cpu(),
    }


def extract_hidden_states(outputs: Any) -> tuple[torch.Tensor, ...]:
    hidden_states = getattr(outputs, "hidden_states", None)
    if hidden_states is None:
        language_output = getattr(outputs, "language_model_output", None)
        hidden_states = getattr(language_output, "hidden_states", None)
    if hidden_states is None:
        raise RuntimeError("The model returned no text hidden states.")
    return tuple(hidden_states)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact",
        type=Path,
        default=Path(__file__).parent / "output" / "residual_stream.pt",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--target-token-id",
        type=int,
        help="Semantic Scope target (default: model's argmax next token).",
    )
    parser.add_argument("--fisher-iterations", type=int, default=50)
    parser.add_argument("--fisher-tolerance", type=float, default=1e-6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact = torch.load(args.artifact, map_location="cpu", weights_only=True)
    model_id = artifact["model_id"]
    token_ids = artifact["token_ids"].long()
    model_path = snapshot_download(repo_id=model_id)
    processor = AutoProcessor.from_pretrained(model_path)
    model = AutoModelForMultimodalLM.from_pretrained(
        model_path,
        device_map="auto",
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    model.eval()

    embedding_layer = model.get_input_embeddings()
    device = embedding_layer.weight.device
    input_embeddings = embedding_layer(token_ids.unsqueeze(0).to(device))
    input_embeddings = input_embeddings.detach().requires_grad_(True)
    outputs = model(
        inputs_embeds=input_embeddings,
        attention_mask=torch.ones(
            (1, token_ids.numel()), dtype=torch.long, device=device
        ),
        output_hidden_states=True,
        return_dict=True,
        use_cache=False,
    )
    final_hidden = extract_hidden_states(outputs)[-1][0, -1]
    output_head = model.get_output_embeddings()
    logits = output_head(final_hidden)
    target_token_id = (
        args.target_token_id
        if args.target_token_id is not None
        else int(logits.argmax().item())
    )
    results = compute_scopes(
        final_hidden,
        logits,
        input_embeddings,
        output_head.weight,
        target_token_id,
        fisher_iterations=args.fisher_iterations,
        fisher_tolerance=args.fisher_tolerance,
    )

    output_dir = args.output_dir or args.artifact.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "jacobian_scopes.pt"
    tokens = processor.convert_ids_to_tokens(token_ids.tolist())
    torch.save(
        {
            "model_id": model_id,
            "token_ids": token_ids,
            "tokens": tokens,
            "target_token_id": target_token_id,
            "target_token": processor.decode([target_token_id]),
            **results,
        },
        output_path,
    )
    summary_path = output_dir / "jacobian_scopes.json"
    summary_path.write_text(
        json.dumps(
            {
                "model_id": model_id,
                "artifact": str(args.artifact),
                "target_token_id": target_token_id,
                "target_token": processor.decode([target_token_id]),
                "token_count": token_ids.numel(),
                "fisher_iterations": args.fisher_iterations,
                "fisher_tolerance": args.fisher_tolerance,
                "output": str(output_path),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved all three Jacobian Scopes to {output_path}")
    print(f"Saved run metadata to {summary_path}")


if __name__ == "__main__":
    main()
