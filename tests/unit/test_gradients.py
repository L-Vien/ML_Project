# -*- coding: utf-8 -*-
"""
Unit tests for MiniFastText gradients, finite differences, SGD step,
and zero-output initialization behavior (Q07 & Q08).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from minifasttext.model import MiniFastText, collate_feature_bags


def _loss_from_arrays(A: np.ndarray, B: np.ndarray, bag: list[int], target: int) -> float:
    hidden = np.mean(A[bag], axis=0)
    logits = B @ hidden
    shifted = logits - np.max(logits)
    probs = np.exp(shifted) / np.sum(np.exp(shifted))
    return float(-np.log(probs[target]))


def _analytic_grads_numpy(
    A: np.ndarray, B: np.ndarray, bag: list[int], target: int
) -> tuple[np.ndarray, np.ndarray]:
    hidden = np.mean(A[bag], axis=0)
    logits = B @ hidden
    shifted = logits - np.max(logits)
    probs = np.exp(shifted) / np.sum(np.exp(shifted))

    d_logits = probs.copy()
    d_logits[target] -= 1.0  # shape (C,)

    grad_B = np.outer(d_logits, hidden)  # shape (C, h)
    d_hidden = B.T @ d_logits  # shape (h,)

    grad_A = np.zeros_like(A)
    scale = 1.0 / float(len(bag))
    for fid in bag:
        grad_A[fid] += d_hidden * scale
    return grad_A, grad_B


def test_q07_analytic_and_finite_difference_gradients_and_sgd_step():
    """
    Q07: Verify float64 gradients against finite differences (eps=1e-6, rtol=1e-4, atol=1e-6)
    and independent NumPy analytic gradients, plus one exact SGD step.
    """
    A_np = np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float64)
    B_np = np.array(
        [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]], dtype=np.float64
    )
    bag = [0, 1, 0]  # feature 0 repeated twice -> receives 2/3 of d_hidden
    target = 0

    model = MiniFastText(num_features=2, dim=2, num_classes=4, dtype=torch.float64)
    with torch.no_grad():
        model.embedding.weight.copy_(torch.from_numpy(A_np))
        model.fc.weight.copy_(torch.from_numpy(B_np))

    flat_ids, offsets = collate_feature_bags([bag])
    targets = torch.tensor([target], dtype=torch.long)

    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.0, weight_decay=0.0)
    optimizer.zero_grad()
    logits = model(flat_ids, offsets)
    loss = nn.CrossEntropyLoss()(logits, targets)
    loss.backward()

    # Extract dense representation of sparse embedding gradient
    pt_grad_A = model.embedding.weight.grad.to_dense().detach().numpy()
    pt_grad_B = model.fc.weight.grad.detach().numpy()

    np_grad_A, np_grad_B = _analytic_grads_numpy(A_np, B_np, bag, target)
    np.testing.assert_allclose(pt_grad_A, np_grad_A, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pt_grad_B, np_grad_B, rtol=1e-12, atol=1e-12)

    # Central finite difference check (eps=1e-6)
    eps = 1e-6
    fd_grad_A = np.zeros_like(A_np)
    for r in range(A_np.shape[0]):
        for c in range(A_np.shape[1]):
            A_plus = A_np.copy(); A_plus[r, c] += eps
            A_minus = A_np.copy(); A_minus[r, c] -= eps
            fd_grad_A[r, c] = (
                _loss_from_arrays(A_plus, B_np, bag, target)
                - _loss_from_arrays(A_minus, B_np, bag, target)
            ) / (2.0 * eps)

    fd_grad_B = np.zeros_like(B_np)
    for r in range(B_np.shape[0]):
        for c in range(B_np.shape[1]):
            B_plus = B_np.copy(); B_plus[r, c] += eps
            B_minus = B_np.copy(); B_minus[r, c] -= eps
            fd_grad_B[r, c] = (
                _loss_from_arrays(A_np, B_plus, bag, target)
                - _loss_from_arrays(A_np, B_minus, bag, target)
            ) / (2.0 * eps)

    np.testing.assert_allclose(pt_grad_A, fd_grad_A, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(pt_grad_B, fd_grad_B, rtol=1e-4, atol=1e-6)

    # Verify repeated feature 0 gets exactly 2x the gradient of feature 1 (since ID0 appears 2x, ID1 appears 1x)
    np.testing.assert_allclose(pt_grad_A[0], 2.0 * pt_grad_A[1], rtol=1e-12, atol=1e-12)

    # One SGD step update check
    optimizer.step()
    expected_A = A_np - 0.1 * np_grad_A
    expected_B = B_np - 0.1 * np_grad_B
    np.testing.assert_allclose(
        model.embedding.weight.detach().numpy(), expected_A, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        model.fc.weight.detach().numpy(), expected_B, rtol=1e-12, atol=1e-12
    )


def test_q08_zero_output_init_causes_zero_embedding_grad_on_step1():
    """
    Q08: With B=0 at initialization (fastText v0.9.2), step 1 has zero gradient
    for embedding A, nonzero gradient for B; step 2 has nonzero gradient for A.
    """
    torch.manual_seed(42)
    model = MiniFastText(num_features=3, dim=2, num_classes=4, dtype=torch.float64)
    # Confirm reset_parameters sets fc.weight to exact zeros
    assert torch.count_nonzero(model.fc.weight).item() == 0

    flat_ids, offsets = collate_feature_bags([[0, 1, 2]])
    targets = torch.tensor([1], dtype=torch.long)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.25, momentum=0.0, weight_decay=0.0)

    # Step 1
    optimizer.zero_grad()
    loss1 = criterion(model(flat_ids, offsets), targets)
    loss1.backward()

    grad_A_step1 = model.embedding.weight.grad.to_dense()
    grad_B_step1 = model.fc.weight.grad
    assert torch.all(grad_A_step1 == 0.0)
    assert torch.any(grad_B_step1 != 0.0)

    A_before = model.embedding.weight.detach().clone()
    optimizer.step()
    # A did not move on step 1; B did move
    torch.testing.assert_close(model.embedding.weight.detach(), A_before)
    assert torch.count_nonzero(model.fc.weight).item() > 0

    # Step 2: B is now nonzero, so A receives nonzero gradient and updates
    optimizer.zero_grad()
    loss2 = criterion(model(flat_ids, offsets), targets)
    loss2.backward()

    grad_A_step2 = model.embedding.weight.grad.to_dense()
    assert torch.any(grad_A_step2 != 0.0)
    optimizer.step()
    assert not torch.equal(model.embedding.weight.detach(), A_before)
