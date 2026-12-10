import numpy as np
import pytest
import torch

from src.models.components.deep_forest import DeepForest

INPUT_DIM = 15
NUM_TREES = 8
DEPTH = 3
TREE_DIM = 2
BATCH_SIZE = 1024  # ODST warns when data-aware init sees fewer than 1000 rows


@pytest.mark.parametrize("flatten_output", [True, False])
def test_deep_forest_forward_shape(flatten_output: bool) -> None:
    """Tests that the backbone exposes its dimensions and returns the expected shape."""
    backbone = DeepForest(
        input_dim=INPUT_DIM,
        num_trees=NUM_TREES,
        depth=DEPTH,
        tree_dim=TREE_DIM,
        flatten_output=flatten_output,
    )

    assert backbone.input_dim == INPUT_DIM
    assert backbone.output_dim == NUM_TREES * TREE_DIM

    out = backbone(torch.randn(BATCH_SIZE, INPUT_DIM))

    if flatten_output:
        assert out.shape == (BATCH_SIZE, NUM_TREES * TREE_DIM)
    else:
        assert out.shape == (BATCH_SIZE, NUM_TREES, TREE_DIM)


def test_deep_forest_backward() -> None:
    """Tests that gradients flow back to the forest parameters."""
    backbone = DeepForest(input_dim=INPUT_DIM, num_trees=NUM_TREES, depth=DEPTH, tree_dim=TREE_DIM)

    backbone(torch.randn(BATCH_SIZE, INPUT_DIM)).sum().backward()

    assert backbone.odst.response.grad is not None
    assert backbone.odst.feature_selection_logits.grad is not None


def test_deep_forest_initializes_once() -> None:
    """Tests that ODST's data-aware init only runs on the first forward pass."""
    torch.manual_seed(0)
    np.random.seed(0)
    backbone = DeepForest(input_dim=INPUT_DIM, num_trees=NUM_TREES, depth=DEPTH)

    backbone(torch.randn(BATCH_SIZE, INPUT_DIM))
    thresholds = backbone.odst.feature_thresholds.detach().clone()

    backbone(torch.randn(BATCH_SIZE, INPUT_DIM))

    assert torch.equal(backbone.odst.feature_thresholds, thresholds)
