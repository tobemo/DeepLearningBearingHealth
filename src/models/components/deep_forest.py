"""Deep-forest backbone built on a single NODE ``ODST`` layer.

The component intentionally stops at the feature-extraction stage: it maps a batch
of tabular features to the responses of a forest of oblivious trees
(``[..., num_trees, tree_dim]`` by default). Configurable prediction heads belong
to the LightningModule, not here.
"""
import torch
import torch.nn as nn

from src.models.components.node import ODST


class DeepForest(nn.Module):
    """A deep-forest backbone: one ODST layer over tabular features.

    ``ODST`` (Oblivious Differentiable Sparsemax Trees) learns a forest where all
    trees share the same split structure but select features softly via sparsemax.
    Its effective depth comes from the tree ``depth``, not from stacking layers.

    The first forward pass performs data-aware initialization of the split
    thresholds, so it should receive a 2-D batch ``[batch_size, input_dim]`` with
    roughly 1000 or more rows for stability.

    Example:
        >>> backbone = DeepForest(input_dim=15)
        >>> backbone(torch.randn(1024, 15)).shape
        torch.Size([1024, 128, 1])
    """

    def __init__(
        self,
        input_dim: int,
        num_trees: int = 128,
        depth: int = 5,
        tree_dim: int = 1,
        flatten_output: bool = False,
        **odst_kwargs,
    ) -> None:
        """Initialize a `DeepForest`.

        :param input_dim: The number of input features per sample.
        :param num_trees: The number of trees in the forest. Defaults to ``128``.
        :param depth: The number of binary splits per tree. Defaults to ``5``.
        :param tree_dim: The number of response channels per tree. Defaults to ``1``.
        :param flatten_output: If ``False`` (default), returns ``[..., num_trees, tree_dim]``;
            if ``True``, returns ``[..., num_trees * tree_dim]``.
        :param odst_kwargs: Forwarded to :class:`ODST`, e.g. ``choice_function``,
            ``bin_function``, ``threshold_init_beta`` or ``threshold_init_cutoff``.
        """
        super().__init__()

        self.odst = ODST(
            in_features=input_dim,
            num_trees=num_trees,
            depth=depth,
            tree_dim=tree_dim,
            flatten_output=flatten_output,
            **odst_kwargs,
        )

    @property
    def input_dim(self) -> int:
        """The number of input features the forest expects."""
        return self.odst.feature_selection_logits.shape[0]

    @property
    def output_dim(self) -> int:
        """The number of response values produced by the forest (``num_trees * tree_dim``)."""
        return self.odst.num_trees * self.odst.tree_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the forest responses for a batch of features.

        :param x: A tensor of shape ``[..., input_dim]``. The very first call must be
            2-D because ODST's data-aware initialization relies on a 2-D batch.
        :return: A tensor of shape ``[..., num_trees * tree_dim]`` when
            ``flatten_output=True``, else ``[..., num_trees, tree_dim]``.
        """
        return self.odst(x)
