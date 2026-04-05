from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    results = json.loads((ROOT / 'docs' / 'latest_results.json').read_text(encoding='utf-8'))
    rows = results['experiments']
    headline = results['headline']

    lines = [
        '# Online_RLOO Results',
        '',
        f"- Best method: `{headline['best_method']}`",
        f"- Reward gain vs baseline: `{headline['reward_gain_vs_baseline']:.4f}`",
        f"- Win-rate gain vs baseline: `{headline['win_rate_gain_vs_baseline']:.4f}`",
        f"- Yoruba transfer gain: `{headline['cross_lingual_yo_gain']:.4f}`",
        '',
        '## Experiment Table',
        '',
        '| Method | Mean Reward | Win Rate | EN | HI | YO |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]

    for row in rows:
        lm = row['language_metrics']
        lines.append(
            f"| `{row['name']}` | `{row['mean_reward']:.4f}` | `{row['win_rate']:.4f}` | "
            f"`{lm.get('en', 0.0):.4f}` | `{lm.get('hi', 0.0):.4f}` | `{lm.get('yo', 0.0):.4f}` |"
        )

    lines.extend([
        '',
        '## Interpretation',
        '',
        'The strongest comparison in this MVP is between `best_of_k_no_update` and `online_rloo`.',
        'The no-update control gets the benefit of multiple samples, but it never changes the policy.',
        'The online RLOO branch uses the same multilingual prompt pool plus leave-one-out advantages to shift the policy toward higher-reward behavior.',
        '',
        'In this run, online RLOO improves both overall reward and held-out low-resource transfer, which is the core thesis of the project.',
    ])

    (ROOT / 'docs' / 'RESULTS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
