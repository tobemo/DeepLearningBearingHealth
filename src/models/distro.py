"""`LightningModule` that predicts a SHASH distribution for one bearing target.

A `DeepForest` backbone produces four unconstrained parameters per tree. Those
responses are averaged over trees and mapped to a `SHASH` distribution, which is
trained by negative log-likelihood on the selected horizon. The reported point
estimate is the distribution location ``shash.loc``.
"""
from typing import Any, Dict, Tuple

import torch
from lightning import LightningModule
from torchmetrics import MeanAbsoluteError, MeanMetric

from src.models.components.deep_forest import DeepForest
from src.models.components.shash import SHASH, SHASHHeadBase


class BearingRULModule(LightningModule):
    """A `LightningModule` for one bearing target on top of a `DeepForest`.

    The dataset exposes, per horizon, a target ``y_<horizon>`` and a per-sample
    weight ``w_<horizon>``. Only the selected horizon is trained here. The
    backbone outputs four channels per tree (``loc``, ``scale``, ``skew`` and
    ``tail``); these are averaged over trees and mapped to a
    :class:`~src.models.components.shash.SHASH` distribution. Training minimises
    the SHASH negative log-likelihood. The weight is not used by the loss; it
    only splits healthy and faulty samples for the validation MAE metrics.

    The backbone is constructed internally from the constructor arguments, so no
    pre-built module needs to be passed in.
    """

    def __init__(
        self,
        input_dim: int,
        horizon: int,
        num_trees: int = 128,
        depth: int = 5,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        eta_min: float = 0.0,
        **odst_kwargs,
    ) -> None:
        """Initialize a `BearingRULModule`.

        :param input_dim: The number of input features per sample.
        :param horizon: The dataset horizon (days) to predict. Selects
            ``y_<horizon>`` and ``w_<horizon>`` from each batch.
        :param num_trees: The number of trees in the forest backbone. Defaults to ``128``.
        :param depth: The number of binary splits per tree. Defaults to ``5``.
        :param lr: The AdamW learning rate. Defaults to ``1e-3``.
        :param weight_decay: The AdamW weight decay. Defaults to ``0.0``.
        :param betas: The AdamW beta coefficients. Defaults to ``(0.9, 0.999)``.
        :param eps: The AdamW epsilon. Defaults to ``1e-8``.
        :param eta_min: The minimum learning rate of the cosine schedule. Defaults to ``0.0``.
        :param odst_kwargs: Forwarded to the forest backbone (and through it to ODST).

        The backbone always produces four response channels per tree, one for
        each SHASH parameter; ``tree_dim`` and ``flatten_output`` are not
        configurable.
        """
        super().__init__()
        self.save_hyperparameters(logger=False)

        self.backbone = DeepForest(
            input_dim=input_dim,
            num_trees=num_trees,
            depth=depth,
            tree_dim=4,  # one for each param
            flatten_output=False,
            **odst_kwargs,
        )
        self.head = SHASHHeadBase()

        self.target_key = f"y_{horizon}"
        self.weight_key = f"w_{horizon}"

        # for averaging the weighted loss across batches
        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()

        # for tracking unweighted prediction error
        self.train_mae = MeanAbsoluteError()
        self.val_mae = MeanAbsoluteError()

        self.mae_healthy = MeanAbsoluteError()
        self.mae_faulty = MeanAbsoluteError()

    def forward(self, x: torch.Tensor) -> SHASH:
        """Map a batch of features to a SHASH distribution.

        :param x: A tensor of shape ``[batch_size, input_dim]``.
        :return: A SHASH distribution with batch shape ``[batch_size]``.
        """
        features = self.backbone(x)
        assert features.ndim == 3, f"{features.shape=}"  # expected [B, tree_dim, trees]
        Z = features.mean(dim=1)  # [B, 4]
        y = self.head(Z)
        return y


    def initialize_backbone(self, features: torch.Tensor) -> None:
        """Trigger the forest's data-aware initialization on real features.

        ODST sets its split thresholds from the first batch it sees. Calling this
        with ~1000 real training rows avoids initializing from a small minibatch.

        :param features: A 2-D tensor of shape ``[num_samples, input_dim]``.
        """
        with torch.no_grad():
            self.backbone(features.to(self.device))

    def model_step(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute the SHASH negative log-likelihood and predictions for one batch.

        :param batch: A batch dict containing ``X`` and the selected target. The
            matching weight is not used by the loss.
        :return: A tuple of ``(loss, predictions, targets)``. Predictions are
            taken from ``shash.loc``.
        """
        target = batch[self.target_key]
        shash = self.forward(batch["X"])
        loss = self.head.compute_loss(shash, target=target)

        preds = shash.loc
        return loss, preds, target

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Perform a single training step."""
        loss, preds, target = self.model_step(batch)

        self.train_loss(loss)
        self.train_mae(preds, target)
        self.log("train/loss", self.train_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train/mae", self.train_mae, on_step=False, on_epoch=True, prog_bar=True)

        return loss

    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> None:
        """Perform a single validation step."""
        loss, preds, target = self.model_step(batch)

        self.val_loss(loss)
        self.val_mae(preds, target)
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/mae", self.val_mae, on_step=False, on_epoch=True, prog_bar=True)

        # log healthy vs faulty separately
        # ! HC: the dataset hard-codes the healthy weight as 0.2
        is_faulty = batch[self.weight_key] != 0.2  # ! HC
        is_healthy = batch[self.weight_key] == 0.2  # ! HC
        self.mae_faulty(preds[is_faulty], target[is_faulty])
        self.mae_healthy(preds[is_healthy], target[is_healthy])
        self.log("mae/faulty", self.mae_faulty, on_step=False, on_epoch=True)
        self.log("mae/healthy", self.mae_healthy, on_step=False, on_epoch=True)

    def on_train_start(self) -> None:
        """Reset validation metrics so they do not include sanity-check batches."""
        self.val_loss.reset()
        self.val_mae.reset()

    def predict_step(
        self, batch: Dict[str, torch.Tensor], batch_idx: int, dataloader_idx: int = 0
    ) -> SHASH:
        """Return the predicted SHASH distribution for a batch."""
        return self.forward(batch["X"])

    def configure_optimizers(self) -> Dict[str, Any]:
        """Use AdamW with a cosine-annealing learning-rate schedule."""
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
            betas=self.hparams.betas,
            eps=self.hparams.eps,
        )

        # T_max is the number of epochs the cosine schedule anneals over.
        try:
            t_max = self.trainer.max_epochs
        except RuntimeError:  # not attached to a Trainer (e.g. in unit tests)
            t_max = 1
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=t_max, eta_min=self.hparams.eta_min
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }
