from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest
import torch

import generate_hidden_states as subject


class FakeBatch(dict):
    def to(self, device: torch.device) -> "FakeBatch":
        return FakeBatch({name: tensor.to(device) for name, tensor in self.items()})


class FakeProcessor:
    def __init__(self) -> None:
        self.messages = None
        self.template_kwargs = None

    def apply_chat_template(self, messages, **kwargs) -> FakeBatch:
        self.messages = messages
        self.template_kwargs = kwargs
        return FakeBatch(
            {
                "input_ids": torch.tensor([[2, 10, 11]]),
                "attention_mask": torch.ones((1, 3), dtype=torch.long),
            }
        )

    def decode(self, token_ids, skip_special_tokens: bool) -> str:
        assert skip_special_tokens is True
        assert token_ids.tolist() == [20, 21]
        return "Generated answer."


class FakeModel:
    def __init__(self) -> None:
        self.embedding = torch.nn.Embedding(32, 4)
        self.eval_called = False
        self.generate_kwargs = None
        self.forward_kwargs = None

    def get_input_embeddings(self) -> torch.nn.Embedding:
        return self.embedding

    def eval(self) -> None:
        self.eval_called = True

    def generate(self, **kwargs) -> torch.Tensor:
        self.generate_kwargs = kwargs
        return torch.tensor([[2, 10, 11, 20, 21]])

    def __call__(self, **kwargs):
        self.forward_kwargs = kwargs
        states = tuple(
            torch.full((1, 5, 4), fill_value=layer, dtype=torch.bfloat16)
            for layer in range(3)
        )
        return SimpleNamespace(hidden_states=states)


@pytest.fixture
def fake_pipeline(monkeypatch):
    processor = FakeProcessor()
    model = FakeModel()
    dataset = [
        {"question": "Dataset question?", "topic": "testing", "difficulty": 1}
    ]
    calls = {}

    def fake_snapshot_download(*, repo_id):
        calls["downloaded_model"] = repo_id
        return "/cached/model"

    def fake_load_dataset(dataset_id, *, split):
        calls["downloaded_dataset"] = (dataset_id, split)
        return dataset

    def fake_processor_load(model_path):
        calls["processor_path"] = model_path
        return processor

    def fake_model_load(model_path, **kwargs):
        calls["model_load"] = (model_path, kwargs)
        return model

    monkeypatch.setattr(subject, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(subject, "load_dataset", fake_load_dataset)
    monkeypatch.setattr(
        subject.AutoProcessor, "from_pretrained", fake_processor_load
    )
    monkeypatch.setattr(
        subject.AutoModelForMultimodalLM, "from_pretrained", fake_model_load
    )
    return SimpleNamespace(
        processor=processor,
        model=model,
        dataset=dataset,
        calls=calls,
    )


def run_main(monkeypatch, output_dir, *extra_args) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_hidden_states.py",
            "--output-dir",
            str(output_dir),
            *extra_args,
        ],
    )
    subject.main()


def test_extract_hidden_states_from_direct_output():
    states = (torch.zeros(1, 2, 3), torch.ones(1, 2, 3))

    result = subject.extract_hidden_states(SimpleNamespace(hidden_states=states))

    assert len(result) == 2
    assert result[0] is states[0]
    assert result[1] is states[1]


def test_extract_hidden_states_from_language_model_output():
    states = (torch.zeros(1, 2, 3),)
    output = SimpleNamespace(
        hidden_states=None,
        language_model_output=SimpleNamespace(hidden_states=states),
    )

    result = subject.extract_hidden_states(output)

    assert len(result) == 1
    assert result[0] is states[0]


def test_extract_hidden_states_rejects_missing_states():
    with pytest.raises(RuntimeError, match="returned no text hidden states"):
        subject.extract_hidden_states(SimpleNamespace())


def test_input_device_uses_embedding_device():
    model = FakeModel()

    assert subject.input_device(model) == model.embedding.weight.device


def test_main_downloads_expected_repositories_and_loads_bf16_model(
    monkeypatch, tmp_path, fake_pipeline
):
    run_main(monkeypatch, tmp_path)

    assert fake_pipeline.calls["downloaded_model"] == subject.MODEL_ID
    assert fake_pipeline.calls["downloaded_dataset"] == (
        subject.DATASET_ID,
        "train",
    )
    model_path, kwargs = fake_pipeline.calls["model_load"]
    assert model_path == "/cached/model"
    assert kwargs == {
        "device_map": "auto",
        "dtype": torch.bfloat16,
        "low_cpu_mem_usage": True,
    }
    assert fake_pipeline.model.eval_called


def test_main_uses_dataset_prompt_and_traces_generated_sequence(
    monkeypatch, tmp_path, fake_pipeline
):
    run_main(
        monkeypatch,
        tmp_path,
        "--max-input-tokens",
        "128",
        "--max-new-tokens",
        "7",
    )

    content = fake_pipeline.processor.messages[0]["content"]
    assert content == [{"type": "text", "text": "Dataset question?"}]
    assert fake_pipeline.processor.template_kwargs["max_length"] == 128
    assert fake_pipeline.model.generate_kwargs["max_new_tokens"] == 7
    assert fake_pipeline.model.forward_kwargs["input_ids"].tolist() == [
        [2, 10, 11, 20, 21]
    ]
    assert fake_pipeline.model.forward_kwargs["output_hidden_states"] is True
    assert fake_pipeline.model.forward_kwargs["use_cache"] is False


def test_main_saves_compact_final_token_states_and_metadata(
    monkeypatch, tmp_path, fake_pipeline
):
    run_main(monkeypatch, tmp_path)

    artifact = torch.load(tmp_path / "residual_stream.pt", weights_only=True)
    assert artifact["model_id"] == subject.MODEL_ID
    assert artifact["token_ids"].tolist() == [2, 10, 11, 20, 21]
    assert artifact["full_sequence"] is False
    assert len(artifact["states"]) == 3
    assert [list(state.shape) for state in artifact["states"]] == [[4], [4], [4]]
    assert all(state.dtype == torch.float16 for state in artifact["states"])
    assert artifact["states"][2].tolist() == [2.0, 2.0, 2.0, 2.0]

    metadata = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert metadata["prompt"] == "Dataset question?"
    assert metadata["response"] == "Generated answer."
    assert metadata["input_tokens"] == 3
    assert metadata["total_tokens"] == 5
    assert metadata["residual_stream_points"] == 3
    assert metadata["hidden_size"] == 4
    assert metadata["saved_tensor_shapes"] == [[4], [4], [4]]


def test_main_saves_full_residual_stream_and_accepts_prompt_override(
    monkeypatch, tmp_path, fake_pipeline
):
    run_main(
        monkeypatch,
        tmp_path,
        "--prompt",
        "A custom prompt.",
        "--save-full-residual-stream",
    )

    artifact = torch.load(tmp_path / "residual_stream.pt", weights_only=True)
    assert artifact["full_sequence"] is True
    assert [list(state.shape) for state in artifact["states"]] == [
        [5, 4],
        [5, 4],
        [5, 4],
    ]
    metadata = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert metadata["prompt"] == "A custom prompt."
    assert metadata["full_sequence"] is True


def test_main_rejects_negative_row_before_downloading(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        ["generate_hidden_states.py", "--row", "-1", "--output-dir", str(tmp_path)],
    )

    with pytest.raises(ValueError, match="--row must be non-negative"):
        subject.main()


def test_main_rejects_row_outside_dataset(
    monkeypatch, tmp_path, fake_pipeline
):
    with pytest.raises(IndexError, match="outside the 1-row split"):
        run_main(monkeypatch, tmp_path, "--row", "1")
