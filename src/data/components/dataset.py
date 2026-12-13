"""IMS bearing feature extraction, target construction, and a `torch` dataset.

Each raw IMS file is a 1-second snapshot sampled at 20 kHz, usually recorded
every 10 minutes. :func:`aggregate` reduces one snapshot to a row of time- and
frequency-domain features, and :class:`BearingDataset` turns a run-to-failure
series into features ``X``, per-horizon targets ``y_<horizon>`` and weights
``w_<horizon>``.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import kurtosis, skew
from torch.utils.data import Dataset

SAMPLING_RATE_HZ = 20_000  # IMS accelerometer sampling frequency


ROOT = Path('storage/IMS')
assert ROOT.exists()

HORIZONS = [1, 5, 10]  # days
SEED = os.getenv('SEED', 48)


def aggregate(
    df: pd.Series,
    fs: int = SAMPLING_RATE_HZ,
) -> pd.Series:
    """Compute time- and frequency-domain vibration features for one snapshot.

    :param df: Raw accelerometer samples from a single 1-second window.
    :param fs: Sampling frequency in hertz. Defaults to :data:`SAMPLING_RATE_HZ`.
    :return: A series with one value per extracted feature.
    """
    features: dict[str, float] = {}
    n_samples = len(df)

    # Precompute frequency bins once for all channels in the window
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / fs)

    x = df.to_numpy(dtype=np.float64)

    # --- Time-Domain Features ---
    mean_val = np.mean(x)
    std_val = np.std(x, ddof=1)
    rms = np.sqrt(np.mean(x**2))
    peak = np.max(np.abs(x))
    peak_to_peak = np.ptp(x)
    mean_abs = np.mean(np.abs(x))
    root_amp = (np.mean(np.sqrt(np.abs(x)))) ** 2

    # Shape factors (with epsilon guard against zero division)
    eps = 1e-12
    crest_factor = peak / (rms + eps)
    impulse_factor = peak / (mean_abs + eps)
    clearance_factor = peak / (root_amp + eps)
    shape_factor = rms / (mean_abs + eps)

    # Higher-order moments (sensitive to early spalling impacts)
    skewness = float(skew(x, bias=False))
    kurt = float(kurtosis(x, fisher=True, bias=False))

    # --- Frequency-Domain Features (FFT) ---
    fft_mag = np.abs(np.fft.rfft(x - mean_val))
    power_spectrum = fft_mag**2
    total_power = np.sum(power_spectrum) + eps

    spectral_centroid = np.sum(freqs * power_spectrum) / total_power
    spectral_spread = np.sqrt(
        np.sum(((freqs - spectral_centroid) ** 2) * power_spectrum) / total_power
    )
    spectral_rms = np.sqrt(np.mean(power_spectrum))

    # Normalized spectral entropy
    psd_norm = power_spectrum / total_power
    spectral_entropy = -np.sum(psd_norm * np.log2(psd_norm + eps))

    features.update(
        {
            "mean": mean_val,
            "std": std_val,
            "rms": rms,
            "peak": peak,
            "p2p": peak_to_peak,
            "crest": crest_factor,
            "impulse": impulse_factor,
            "clearance": clearance_factor,
            "shape": shape_factor,
            "skew": skewness,
            "kurtosis": kurt,
            "spec_centroid": spectral_centroid,
            "spec_spread": spectral_spread,
            "spec_rms": spectral_rms,
            "spec_entropy": spectral_entropy,
        }
    )

    return pd.Series(features)


def read_one_file(fp: Path) -> pd.DataFrame:
    """Read one tab-separated IMS measurement file as a raw DataFrame."""
    assert isinstance(fp, Path)
    df = pd.read_csv(
        fp,
        sep='\t',
        header=None,
    )
    return df


def process_one_file(fp: Path, bearing_id: int) -> dict[pd.Timestamp, pd.Series]:
    """Read one measurement file, extract one bearing, and compute its features.

    :param fp: Path to a raw IMS measurement file.
    :param bearing_id: Column index of the bearing to extract.
    :return: A one-entry mapping from the measurement timestamp to its features.
    """
    assert isinstance(fp, Path)
    df = read_one_file(fp)
    df = df[bearing_id]
    data = aggregate(df)
    timestamp = pd.to_datetime(fp.name, format="%Y.%m.%d.%H.%M.%S")
    assert isinstance(data, pd.Series)
    return {timestamp: data}


def get_features(test_id: str, bearing_id: int) -> pd.DataFrame:
    """Build a time-indexed feature frame for one bearing of an IMS test run.

    :param test_id: IMS test directory name, e.g. ``"1st_test"``.
    :param bearing_id: Column index of the bearing within each measurement file.
    :return: A DataFrame indexed by timestamp with one column per feature.
    """
    root = ROOT / test_id
    assert root.exists(), f"Folder not found: {root}"
    # Some IMS dumps nest the measurement files in a subfolder (e.g. 4th_test/txt).
    fps = sorted(p for p in root.rglob('*') if p.is_file())
    assert fps, f"No measurement files found in {root}"

    all_features = map(process_one_file, fps, [bearing_id] * len(fps))
    df = pd.concat(
        dict((key,d[key]) for d in all_features for key in d),  # list of dicts to dict
        axis=0)
    df.index.names = ['timestamp', 'Bearing']
    df = df.unstack(level=1)
    df = df.sort_index()
    return df


def get_oversample_index(y: np.ndarray, seed: int = SEED) -> np.ndarray:
    """Return indices that balance every distinct value of ``y`` to the largest class.

    Each unique value is kept in full and padded with random draws (with
    replacement) until it matches the count of the largest class. The
    concatenated result is shuffled.

    :param y: Per-sample class proxy, e.g. the mean weight across horizons.
    :param seed: Random seed for the draws and the shuffle. Defaults to :data:`SEED`.
    :return: Array of indices into ``y``, with repeats.
    """
    rng = np.random.default_rng(seed)
    unique_vals, counts = np.unique(y, return_counts=True)
    max_count = counts.max()
    
    indices = []
    for val in unique_vals:
        val_indices = np.where(y == val)[0]
        # Keep original indices and randomly sample the difference
        extra = rng.choice(val_indices, size=max_count - len(val_indices), replace=True)
        indices.append(np.concatenate([val_indices, extra]))

    oversample_idx = np.concatenate(indices)
    rng.shuffle(oversample_idx)
    return oversample_idx


class BearingDataset(Dataset):
    """One bearing's run-to-failure series as a supervised dataset.

    Each sample is one feature row. For every horizon ``H`` in :data:`HORIZONS`
    the dataset exposes:

    * ``y_H = 1 - min(TTF, H) / H``, a score that reaches ``1`` at failure and is
      censored to ``0`` once more than ``H`` days remain. ``TTF`` is measured
      from the last timestamp in the run, which is assumed to be the failure
      time.
    * ``w_H = 1.0`` when the sample is within ``H`` days of failure
      (``y_H > 0``) and ``0.2`` otherwise.

    :meth:`__getitem__` returns ``X``, ``id``, and ``y_H``/``w_H`` for all
    horizons. With ``oversample=True``, samples are repeated so that each
    distinct weight value (healthy or near-failure) has the same count as the
    largest class.
    """

    @staticmethod
    def datetime_to_int(index: pd.DatetimeIndex) -> pd.Index:
        """Encode a ``DatetimeIndex`` as int64 microseconds since the Unix epoch."""
        return index.astype("int64")

    @staticmethod
    def int_to_datetime(index: pd.Index | np.ndarray | torch.Tensor) -> pd.DatetimeIndex:
        """Decode int64 microseconds since the Unix epoch back to a ``DatetimeIndex``."""
        _og_type = type(index)
        if isinstance(index, torch.Tensor):
            index = index.numpy()
        if isinstance(index, np.ndarray):
            index = pd.Index(index)
        if not isinstance(index, pd.Index):
            try:
                index = pd.Index(index)
            except Exception as e:
                raise TypeError(
                    f"Failed to convert index of type {_og_type} to pd.Index."
                ) from e
        return pd.to_datetime(index, unit="us")

    def __init__(self, test_id: str, bearing_id: int, oversample: bool = False):
        """Load one bearing and build its features, targets, and weights.

        :param test_id: IMS test directory name, e.g. ``"1st_test"``.
        :param bearing_id: Column index of the bearing within each measurement file.
        :param oversample: Whether to repeat samples so that healthy and
            near-failure rows are balanced. Defaults to ``False``.
        """
        super().__init__()
        assert 0 <= bearing_id <= 3
        df = get_features(test_id=test_id, bearing_id=bearing_id)

        targets = {}
        weights = {}
        for horizon in HORIZONS:
            max_delta = pd.Timedelta(days=horizon)
            
            delta = pd.Series(df.index[-1] - df.index, index=df.index)
            target = delta.clip(upper=max_delta)
            target /= max_delta
            target = -(target - 1)
            targets[horizon] = target.abs()

            weight = pd.Series(0.2, index=df.index)
            weight.loc[target != 0] = 1.
            weights[horizon] = weight

        # align indices
        # should already be ok but anyway
        index_reference = df.index
        for _df in targets.values():
            index_reference = index_reference.intersection(_df.index)
        for _df in weights.values():
            index_reference = index_reference.intersection(_df.index)

        if oversample:
            # get as many near-failure samples as healthy ones
            # by oversampling certain indices
            # use weights as a proxy for faulty/healthy
            weights = {k: v.loc[index_reference] for k, v in weights.items()}
            non_uniform = np.stack(tuple(weights.values())).mean(axis=0)
            uniform_idx = get_oversample_index(non_uniform)
            index_reference = index_reference[uniform_idx]
        
        df = df.loc[index_reference]
        targets = {k: v.loc[index_reference] for k, v in targets.items()}
        weights = {k: v.loc[index_reference] for k, v in weights.items()}

        self.index = torch.from_numpy(
            self.datetime_to_int(index_reference).to_numpy()
        ).long()
        self.X = torch.from_numpy(df.to_numpy()).float()
        self.ys = {
            k: torch.from_numpy(v.to_numpy()).float()
            for k, v in targets.items()
        }
        self.ws = {
            k: torch.from_numpy(v.to_numpy()).float()
            for k, v in weights.items()
        }

    def __len__(self) -> int:
        """Return the number of samples."""
        return self.X.shape[0]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Return one sample as ``X``, ``id``, and per-horizon targets/weights."""
        ret = {
            'X': self.X[index],
            'id': self.index[index],
        }
        for horizon in HORIZONS:
            ret[f"y_{horizon}"] = self.ys[horizon][index]
            ret[f"w_{horizon}"] = self.ws[horizon][index]
        return ret

    @property
    def timestamp(self) -> pd.DatetimeIndex:
        """Timestamps of the samples as a ``DatetimeIndex``."""
        return self.int_to_datetime(self.index)
