from __future__ import annotations

import pytest
import torch

import jacobian_scopes as subject


def test_fisher_matrix_vector_product_matches_explicit_matrix():
    torch.manual_seed(0)
    weight = torch.randn(5, 3, dtype=torch.float64)
    probabilities = torch.softmax(torch.randn(5, dtype=torch.float64), dim=0)
    vector = torch.randn(3, dtype=torch.float64)
    explicit = weight.T @ (
        torch.diag(probabilities) - torch.outer(probabilities, probabilities)
    ) @ weight

    actual = subject.fisher_matrix_vector_product(
        vector, probabilities, weight
    )

    assert torch.allclose(actual, explicit @ vector)


def test_principal_fisher_direction_matches_eigendecomposition():
    torch.manual_seed(1)
    weight = torch.randn(7, 4, dtype=torch.float64)
    probabilities = torch.softmax(torch.randn(7, dtype=torch.float64), dim=0)
    explicit = weight.T @ (
        torch.diag(probabilities) - torch.outer(probabilities, probabilities)
    ) @ weight
    eigenvalues, eigenvectors = torch.linalg.eigh(explicit)

    direction, eigenvalue = subject.principal_fisher_direction(
        probabilities, weight, iterations=500, tolerance=1e-12
    )

    assert abs(torch.dot(direction, eigenvectors[:, -1])) == pytest.approx(
        1.0, abs=1e-6
    )
    assert eigenvalue.item() == pytest.approx(eigenvalues[-1].item(), rel=1e-6)


def test_compute_scopes_matches_linear_jacobian_formulas():
    torch.manual_seed(2)
    embeddings = torch.randn(1, 3, 2, requires_grad=True)
    maps = torch.randn(3, 2, 2)
    hidden = sum(maps[index] @ embeddings[0, index] for index in range(3))
    weight = torch.randn(5, 2)
    logits = weight @ hidden
    target = 2

    result = subject.compute_scopes(
        hidden,
        logits,
        embeddings,
        weight,
        target,
        fisher_iterations=500,
        fisher_tolerance=1e-10,
    )
    probabilities = logits.detach().softmax(dim=0)
    fisher_direction, _ = subject.principal_fisher_direction(
        probabilities, weight, iterations=500, tolerance=1e-10
    )
    temperature_direction = hidden.detach() / torch.linalg.vector_norm(hidden)

    expected_semantic = torch.stack(
        [torch.linalg.vector_norm(weight[target] @ matrix) for matrix in maps]
    )
    expected_fisher = torch.stack(
        [torch.linalg.vector_norm(fisher_direction @ matrix) for matrix in maps]
    )
    expected_temperature = torch.stack(
        [torch.linalg.vector_norm(temperature_direction @ matrix) for matrix in maps]
    )

    assert torch.allclose(result["semantic"], expected_semantic, atol=1e-5)
    assert torch.allclose(result["fisher"], expected_fisher, atol=1e-5)
    assert torch.allclose(result["temperature"], expected_temperature, atol=1e-5)


def test_rejects_invalid_configuration():
    probabilities = torch.tensor([0.5, 0.5])
    weight = torch.eye(2)

    with pytest.raises(ValueError, match="positive"):
        subject.principal_fisher_direction(
            probabilities, weight, iterations=0
        )
