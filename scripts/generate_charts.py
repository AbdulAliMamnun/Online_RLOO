from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'docs' / 'assets'
ASSETS.mkdir(parents=True, exist_ok=True)


def _svg_bar_chart(title: str, labels: list[str], values: list[float], filename: str, color: str) -> None:
    width = 860
    height = 420
    margin_left = 120
    chart_height = 240
    chart_width = 620
    bar_width = chart_width / max(len(values), 1) * 0.55
    gap = chart_width / max(len(values), 1)

    max_value = max(values) if values else 1.0
    max_value = max(max_value, 1.0)

    bars = []
    for idx, value in enumerate(values):
        x = margin_left + idx * gap + (gap - bar_width) / 2
        bar_h = (value / max_value) * chart_height
        y = 300 - bar_h
        bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{bar_h:.1f}" rx="14" fill="{color}" opacity="0.88"/>'
            f'<text x="{x + bar_width / 2:.1f}" y="{y - 10:.1f}" text-anchor="middle" font-size="22" fill="#0f172a">{value:.4f}</text>'
            f'<text x="{x + bar_width / 2:.1f}" y="345" text-anchor="middle" font-size="22" fill="#334155">{labels[idx]}</text>'
        )

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#fffdf7"/>
  <text x="48" y="62" font-size="34" font-family="Georgia, serif" font-weight="700" fill="#0f172a">{title}</text>
  <line x1="{margin_left}" y1="300" x2="{margin_left + chart_width}" y2="300" stroke="#cbd5e1" stroke-width="2"/>
  <line x1="{margin_left}" y1="60" x2="{margin_left}" y2="300" stroke="#cbd5e1" stroke-width="2"/>
  {''.join(bars)}
</svg>
'''
    (ASSETS / filename).write_text(svg, encoding='utf-8')


def main() -> None:
    results = json.loads((ROOT / 'docs' / 'latest_results.json').read_text(encoding='utf-8'))
    experiments = results['experiments']
    labels = ['Baseline', 'Best-of-K', 'Online RLOO']
    reward_values = [exp['mean_reward'] for exp in experiments]
    win_values = [exp['win_rate'] for exp in experiments]
    yo_values = [exp['language_metrics'].get('yo', 0.0) for exp in experiments]

    _svg_bar_chart('Mean Reward by Method', labels, reward_values, 'reward_by_method.svg', '#0f766e')
    _svg_bar_chart('Win Rate by Method', labels, win_values, 'win_rate_by_method.svg', '#1d4ed8')
    _svg_bar_chart('Yoruba Transfer Reward', labels, yo_values, 'yoruba_transfer.svg', '#a16207')


if __name__ == '__main__':
    main()
