# Selection of design decisions
- Log healthy and faulty samples separately in MLflow.
    - This gives a proxy for the downstream task directly in the training logs, so the impact of a change can be inspected at a glance.
- Down-weight samples far from failure (healthy), since they are less interesting.
    - I chose a discrete weighting scheme (0.2 or 1.0) instead of a continuous one, because a continuous weight would simply mirror the target.
- Healthy/faulty imbalance: oversample near-failure samples.
    - Evaluation is still done on the original, non-oversampled distribution as to not distort results.

## Training set split

The datamodule uses leave-one-test-set-out folds:

| Fold | Train | Held out |
|------|-------|----------|
| 0 | `1st_test`, `2nd_test` | `4th_test` |
| 1 | `2nd_test`, `4th_test` | `1st_test` |
| 2 | `1st_test`, `4th_test` | `2nd_test` |

The held-out fold is used for validation during training. The raw IMS files are not tracked in this repository; place them under:

