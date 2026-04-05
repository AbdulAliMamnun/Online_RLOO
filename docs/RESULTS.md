# Online_RLOO Results

- Best method: `online_rloo`
- Reward gain vs baseline: `0.4659`
- Win-rate gain vs baseline: `0.5000`
- Yoruba transfer gain: `0.6734`

## Experiment Table

| Method | Mean Reward | Win Rate | EN | HI | YO |
| --- | ---: | ---: | ---: | ---: | ---: |
| `frozen_baseline` | `0.3864` | `0.2500` | `0.6776` | `0.3658` | `0.1158` |
| `best_of_k_no_update` | `0.7463` | `0.5833` | `1.0000` | `0.6776` | `0.5614` |
| `online_rloo` | `0.8523` | `0.7500` | `0.8838` | `0.8838` | `0.7892` |

## Interpretation

The strongest comparison in this MVP is between `best_of_k_no_update` and `online_rloo`.
The no-update control gets the benefit of multiple samples, but it never changes the policy.
The online RLOO branch uses the same multilingual prompt pool plus leave-one-out advantages to shift the policy toward higher-reward behavior.

In this run, online RLOO improves both overall reward and held-out low-resource transfer, which is the core thesis of the project.
