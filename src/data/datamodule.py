"""`LightningDataModule` for the IMS bearing run-to-failure dataset.

A fold decides which IMS `*_test` directories are used for training and testing.
The fold is selected at construction time (``BearingDataModule(fold=...)``), so the
train/test split cannot be changed after the datamodule has been created.
"""
from typing import Any, Dict, List, Optional

import torch
from lightning import LightningDataModule
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from src.data.components.dataset import HORIZONS, BearingDataset

FOLDS = {
    0: {
        'train': ['1st_test', '2nd_test'],
        'test': ['4th_test'],  # file name structure is odd
    },
    1: {
        'train': ['2nd_test', '4th_test'],
        'test': ['1st_test'],
    },
    2: {
        'train': ['1st_test', '4th_test'],
        'test': ['2nd_test'],
    },
}

# Bearing ids that actually ran to failure within each IMS test directory.
FAILED_BEARINGS = {
    '1st_test': [2, 3],
    '2nd_test': [0],
    '4th_test': [2],
}


class BearingDataModule(LightningDataModule):
    """`LightningDataModule` for IMS bearing run-to-failure data.

    A fold maps to a set of IMS test directories used for training and another set
    used for testing. Only the bearings listed in :data:`FAILED_BEARINGS` are loaded,
    since those are the bearings that actually failed and therefore carry a useful
    remaining-useful-life signal.

    Example:
        >>> dm = BearingDataModule(fold=1)  # fold chosen at creation time
    """

    def __init__(
        self,
        fold: int = 0,
        oversample: bool = False,
        batch_size: int = 1024,
        num_workers: int = 0,
        pin_memory: bool = True,
    ) -> None:
        """Initialize a `BearingDataModule`.

        :param fold: The fold used for the train/test split. Must be a key of :data:`FOLDS`.
        :param oversample: Whether to balance healthy and near-failure samples in
            each dataset. Defaults to ``False``.
        :param batch_size: The batch size. Defaults to ``1024``.
        :param num_workers: The number of dataloader workers. Defaults to ``0``.
        :param pin_memory: Whether to pin memory. Defaults to ``True``.
        """
        super().__init__()
        self.save_hyperparameters()

        if fold not in FOLDS:
            raise ValueError(f"fold must be one of {sorted(FOLDS)}, got {fold!r}")

        # Resolve the fold eagerly so the split is fixed at creation time.
        self.fold = fold
        self.train_tests = list(FOLDS[fold]['train'])
        self.test_tests = list(FOLDS[fold]['test'])

        self.data_train: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None

    @property
    def horizons(self) -> List[int]:
        """Get the prediction horizons (in days) exposed by each sample."""
        return list(HORIZONS)

    @property
    def X_train(self) -> torch.Tensor:
        """Stack the raw feature tensors of all datasets in the training split."""
        if self.data_train is None:
            raise RuntimeError("Call setup() before accessing X_train.")
        datasets = (
            self.data_train.datasets
            if isinstance(self.data_train, ConcatDataset)
            else [self.data_train]
        )
        return torch.cat([ds.X for ds in datasets])

    def _build_dataset(self, test_ids: List[str]) -> Dataset:
        """Build a dataset over the failed bearings of the given IMS test directories."""
        datasets = [
            BearingDataset(test_id=test_id, bearing_id=bearing_id, oversample=self.hparams.oversample)
            for test_id in test_ids
            for bearing_id in FAILED_BEARINGS[test_id]
        ]
        return ConcatDataset(datasets)

    def setup(self, stage: Optional[str] = None) -> None:
        """Build the train and test datasets once, if they do not exist yet.

        :param stage: Lightning stage name; unused because both splits are built
            eagerly.
        """
        if self.data_train is None:
            self.data_train = self._build_dataset(self.train_tests)
        if self.data_test is None:
            self.data_test = self._build_dataset(self.test_tests)

    def _dataloader(self, dataset: Dataset, shuffle: bool) -> DataLoader[Any]:
        """Wrap a dataset in a ``DataLoader``.

        :param dataset: The dataset to load.
        :param shuffle: Whether to shuffle the samples each epoch.
        :return: The configured dataloader.
        """
        return DataLoader(
            dataset=dataset,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=shuffle,
        )

    def train_dataloader(self) -> DataLoader[Any]:
        """Create and return the train dataloader."""
        return self._dataloader(self.data_train, shuffle=True)

    def val_dataloader(self) -> DataLoader[Any]:
        """Create and return the validation dataloader.

        The fold only defines a train and a test split, so the test fold doubles as
        the validation set.
        """
        return self._dataloader(self.data_test, shuffle=False)
