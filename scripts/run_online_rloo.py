from __future__ import annotations

import json
from pathlib import Path

import yaml

from alignment.lora import make_lora_policy
from alignment.trainer import OnlineRLOOTrainer
from eval.runner import evaluate_policy
from generation.dataset import group_by_language, load_examples, split_examples


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / 'configs' / 'mvp.yaml'


def main() -> None:
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding='utf-8'))
    config['data']['path'] = str(ROOT / config['data']['path'])
    examples = load_examples(config['data']['path'])
    train_examples, eval_examples = split_examples(
        examples,
        config['data']['train_languages'],
        config['data']['eval_languages'],
    )

    baseline_policy = make_lora_policy('frozen_baseline')
    same_budget_policy = baseline_policy.clone('best_of_k_no_update')
    online_policy = baseline_policy.clone('online_rloo')

    trainer = OnlineRLOOTrainer(config)
    train_summary = trainer.train(online_policy, train_examples[: config['generation']['max_prompt_examples']])

    k = int(config['generation']['samples_per_prompt'])
    temperature = float(config['generation']['temperature'])
    seed = int(config['seed'])

    baseline_metrics = evaluate_policy(baseline_policy, eval_examples, 1, temperature, seed, select_best=False)
    same_budget_metrics = evaluate_policy(same_budget_policy, eval_examples, k, temperature, seed + 1, select_best=True)
    online_metrics = evaluate_policy(online_policy, eval_examples, k, temperature, seed + 2, select_best=False)

    output = {
        'project': 'Online_RLOO',
        'dataset': {
            'total_examples': len(examples),
            'train_examples': len(train_examples),
            'eval_examples': len(eval_examples),
            'train_languages': config['data']['train_languages'],
            'eval_languages': config['data']['eval_languages'],
            'examples_by_language': {key: len(value) for key, value in group_by_language(eval_examples).items()},
        },
        'generation': config['generation'],
        'alignment': train_summary,
        'experiments': [
            {
                'name': 'frozen_baseline',
                'mean_reward': baseline_metrics['mean_reward'],
                'win_rate': baseline_metrics['win_rate'],
                'language_metrics': baseline_metrics['language_metrics'],
                'preview': baseline_metrics['preview'],
            },
            {
                'name': 'best_of_k_no_update',
                'mean_reward': same_budget_metrics['mean_reward'],
                'win_rate': same_budget_metrics['win_rate'],
                'language_metrics': same_budget_metrics['language_metrics'],
                'preview': same_budget_metrics['preview'],
            },
            {
                'name': 'online_rloo',
                'mean_reward': online_metrics['mean_reward'],
                'win_rate': online_metrics['win_rate'],
                'language_metrics': online_metrics['language_metrics'],
                'preview': online_metrics['preview'],
            },
        ],
        'headline': {
            'best_method': 'online_rloo' if online_metrics['mean_reward'] >= same_budget_metrics['mean_reward'] else 'best_of_k_no_update',
            'reward_gain_vs_baseline': round(online_metrics['mean_reward'] - baseline_metrics['mean_reward'], 4),
            'win_rate_gain_vs_baseline': round(online_metrics['win_rate'] - baseline_metrics['win_rate'], 4),
            'cross_lingual_yo_gain': round(
                online_metrics['language_metrics'].get('yo', 0.0) - baseline_metrics['language_metrics'].get('yo', 0.0),
                4,
            ),
        },
    }

    output_path = ROOT / config['outputs']['results_json']
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
