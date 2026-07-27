"""Run Gemma 4 on a LongFact prompt and save its residual-stream states."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from huggingface_hub import snapshot_download
from transformers import AutoModelForMultimodalLM, AutoProcessor


MODEL_ID = "google/gemma-4-31B-it"
DATASET_ID = "obalcells/longfact-augmented-prompts"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--row",
        type=int,
        default=0,
        help="Zero-based row from the dataset's train split (default: 0).",
    )
    parser.add_argument(
        "--prompt",
        help="Use this prompt instead of the selected dataset question.",
    )
    parser.add_argument(
        "--max-input-tokens",
        type=int,
        default=256,
        help="Maximum chat-template input length (default: 256).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=64,
        help="Maximum response length (default: 64).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).parent / "output",
        help="Directory for residual_stream.pt and run.json.",
    )
    parser.add_argument(
        "--save-full-residual-stream",
        action="store_true",
        help=(
            "Save every token position. By default only the final-token vector "
            "from each layer is saved to keep the artifact small."
        ),
    )
    return parser.parse_args()


def input_device(model: torch.nn.Module) -> torch.device:
    """Find the device that owns the input embedding table."""
    return model.get_input_embeddings().weight.device


def extract_hidden_states(outputs: Any) -> tuple[torch.Tensor, ...]:
    """Get text hidden states across compatible Transformers output layouts."""
    hidden_states = getattr(outputs, "hidden_states", None)
    if hidden_states is None:
        language_output = getattr(outputs, "language_model_output", None)
        hidden_states = getattr(language_output, "hidden_states", None)
    if hidden_states is None:
        raise RuntimeError(
            "The model returned no text hidden states. Check that the installed "
            "Transformers version supports Gemma 4 output_hidden_states."
        )
    return tuple(hidden_states)


def main() -> None:
    args = parse_args()
    if args.row < 0:
        raise ValueError("--row must be non-negative.")

    # snapshot_download explicitly downloads the complete checkpoint into the
    # Hugging Face cache. The subsequent from_pretrained calls reuse that cache.
    model_path = snapshot_download(repo_id=MODEL_ID)
    dataset = load_dataset(DATASET_ID, split="train")
    if args.row >= len(dataset):
        raise IndexError(f"--row {args.row} is outside the {len(dataset)}-row split.")

    record = dataset[args.row]
    prompt = args.prompt or record["question"]

    processor = AutoProcessor.from_pretrained(model_path)
    model = AutoModelForMultimodalLM.from_pretrained(
        model_path,
        device_map="auto",
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    model.eval()

    messages = [
        {
            "role": "user",
            "content": [{"type": "text", "text": prompt}],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        truncation=True,
        max_length=args.max_input_tokens,
    ).to(input_device(model))

    with torch.inference_mode():
        sequences = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=args.max_new_tokens,
        )

        # Re-run the completed sequence once so hidden_states contains one
        # aligned tensor per residual-stream point for every token.
        traced_inputs = {
            "input_ids": sequences,
            "attention_mask": torch.ones_like(sequences),
        }
        outputs = model(
            **traced_inputs,
            output_hidden_states=True,
            return_dict=True,
            use_cache=False,
        )

    hidden_states = extract_hidden_states(outputs)
    generated_ids = sequences[0, inputs["input_ids"].shape[-1] :]
    response = processor.decode(generated_ids, skip_special_tokens=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    states_to_save: list[torch.Tensor] = []
    for state in hidden_states:
        selected = state[0] if args.save_full_residual_stream else state[0, -1]
        states_to_save.append(selected.detach().to(device="cpu", dtype=torch.float16))

    state_path = args.output_dir / "residual_stream.pt"
    torch.save(
        {
            "model_id": MODEL_ID,
            "token_ids": sequences[0].detach().cpu(),
            "states": states_to_save,
            "full_sequence": args.save_full_residual_stream,
        },
        state_path,
    )

    metadata = {
        "model_id": MODEL_ID,
        "dataset_id": DATASET_ID,
        "dataset_row": args.row,
        "prompt": prompt,
        "response": response,
        "input_tokens": inputs["input_ids"].shape[-1],
        "total_tokens": sequences.shape[-1],
        "residual_stream_points": len(hidden_states),
        "hidden_size": hidden_states[0].shape[-1],
        "saved_tensor_shapes": [list(state.shape) for state in states_to_save],
        "full_sequence": args.save_full_residual_stream,
    }
    metadata_path = args.output_dir / "run.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Prompt: {prompt}")
    print(f"Response: {response}")
    print(f"Saved {len(states_to_save)} residual-stream tensors to {state_path}")
    print(f"Saved run metadata to {metadata_path}")


if __name__ == "__main__":
    main()
