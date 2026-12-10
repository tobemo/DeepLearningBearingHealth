import torch

from src.models.model import BearingRULModule

INPUT_DIM = 15
NUM_TREES = 8
DEPTH = 3
HORIZON = 10
BATCH_SIZE = 1024  # ODST warns when data-aware init sees fewer than 1000 rows


def _make_module() -> BearingRULModule:
    return BearingRULModule(
        input_dim=INPUT_DIM,
        horizon=HORIZON,
        num_trees=NUM_TREES,
        depth=DEPTH,
        tree_dim=1,
        flatten_output=False,
    )


def _make_batch(batch_size: int = 32) -> dict[str, torch.Tensor]:
    return {
        "X": torch.randn(batch_size, INPUT_DIM),
        f"y_{HORIZON}": torch.rand(batch_size),
        f"w_{HORIZON}": torch.rand(batch_size),
    }


def test_forward_shape() -> None:
    """Tests that the mean aggregation produces one prediction per sample."""
    module = _make_module()
    module.initialize_backbone(torch.randn(BATCH_SIZE, INPUT_DIM))

    preds = module(torch.randn(16, INPUT_DIM))

    assert preds.shape == (16,)


def test_model_step_backward() -> None:
    """Tests the weighted Huber loss and that gradients reach the forest."""
    module = _make_module()
    module.initialize_backbone(torch.randn(BATCH_SIZE, INPUT_DIM))

    loss, preds, target = module.model_step(_make_batch())

    assert torch.isfinite(loss)
    assert preds.shape == target.shape == (32,)

    loss.backward()

    assert module.backbone.odst.response.grad is not None
    assert module.backbone.odst.feature_selection_logits.grad is not None
