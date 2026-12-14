# -*- coding: utf-8 -*-
"""
Unit tests for MiniFastText forward math against hand-calculated golden fixture
and independent NumPy implementation (Q06).
"""
from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from minifasttext.model import MiniFastText, collate_feature_bags


def _numpy_forward(
    A: np.ndarray, B: np.ndarray, bag: list[int], target: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    hidden = np.mean(A[bag], axis=0)
    logits = B @ hidden
    shifted = logits - np.max(logits)
    exp_l = np.exp(shifted)
    probs = exp_l / np.sum(exp_l)
    loss = float(-np.log(probs[target]))
    return hidden, logits, probs, loss


def test_q06_golden_forward_hand_calculated_and_numpy():
    """Q06: Exact match against B04 golden fixture and independent NumPy float32 tolerance."""
    A_np = np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float32)
    B_np = np.array(
        [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]], dtype=np.float32
    )
    bag = [0, 1, 0]
    target = 0

    np_hidden, np_logits, np_probs, np_loss = _numpy_forward(A_np, B_np, bag, target)

    # Check against hand-calculated B04 values
    np.testing.assert_allclose(np_hidden, [2.0 / 3.0, 2.0 / 3.0], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        np_logits, [2.0 / 3.0, 2.0 / 3.0, -2.0 / 3.0, -2.0 / 3.0], rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        np_probs,
        [0.3956957363, 0.3956957363, 0.1043042637, 0.1043042637],
        rtol=1e-6,
        atol=1e-6,
    )
    assert np_loss == pytest.approx(0.9271097056, rel=1e-6, abs=1e-6)

    # PyTorch model with exact same weights
    model = MiniFastText(num_features=2, dim=2, num_classes=4, dtype=torch.float32)
    with torch.no_grad():
        model.embedding.weight.copy_(torch.from_numpy(A_np))
        model.fc.weight.copy_(torch.from_numpy(B_np))

    flat_ids, offsets = collate_feature_bags([bag])
    logits, hidden = model.forward_with_hidden(flat_ids, offsets)
    probs = torch.softmax(logits, dim=-1)
    loss = nn.CrossEntropyLoss()(logits, torch.tensor([target], dtype=torch.long))

    np.testing.assert_allclose(
        hidden.squeeze(0).detach().numpy(), np_hidden, rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(
        logits.squeeze(0).detach().numpy(), np_logits, rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(
        probs.squeeze(0).detach().numpy(), np_probs, rtol=1e-5, atol=1e-6
    )
    assert loss.item() == pytest.approx(np_loss, rel=1e-5, abs=1e-6)


def test_q06_variable_length_batch_collation():
    """Variable-length bags in a batch must match individual single-sample forwards."""
    torch.manual_seed(42)
    model = MiniFastText(num_features=5, dim=4, num_classes=4, dtype=torch.float32)
    with torch.no_grad():
        model.fc.weight.uniform_(-0.5, 0.5)

    bags = [[0, 1, 0], [3], [2, 4, 1, 0]]
    flat_ids, offsets = collate_feature_bags(bags)
    batch_logits = model(flat_ids, offsets)
    assert batch_logits.shape == (3, 4)

    for i, bag in enumerate(bags):
        s_ids, s_off = collate_feature_bags([bag])
        s_logits = model(s_ids, s_off)
        torch.testing.assert_close(batch_logits[i : i + 1], s_logits, rtol=1e-6, atol=1e-6)


def test_q06_reject_empty_bag():
    with pytest.raises(ValueError, match="Empty feature bag"):
        collate_feature_bags([[0, 1], []])
