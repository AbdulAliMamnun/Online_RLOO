from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def display_name(name: str) -> str:
    return {
        'frozen_baseline': 'Frozen Baseline',
        'best_of_k_no_update': 'Best-of-K No Update',
        'online_rloo': 'Online RLOO',
    }.get(name, name)


def main() -> None:
    results = json.loads((ROOT / 'docs' / 'latest_results.json').read_text(encoding='utf-8'))
    headline = results['headline']
    experiments = results['experiments']
    rows = '\n'.join(
        f"<tr><td>{display_name(exp['name'])}</td><td>{exp['mean_reward']:.4f}</td><td>{exp['win_rate']:.4f}</td>"
        f"<td>{exp['language_metrics'].get('en', 0.0):.4f}</td><td>{exp['language_metrics'].get('hi', 0.0):.4f}</td>"
        f"<td>{exp['language_metrics'].get('yo', 0.0):.4f}</td></tr>"
        for exp in experiments
    )

    html = f'''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Online_RLOO Demo</title>
  <style>
    :root {{
      --bg: #f6f2e8;
      --panel: #fffdf7;
      --ink: #111827;
      --muted: #6b7280;
      --line: #d6d3d1;
      --accent: #0f766e;
      --accent2: #1d4ed8;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Georgia, 'Times New Roman', serif;
      background: radial-gradient(circle at top, #fffcf2, var(--bg) 60%);
      color: var(--ink);
    }}
    .wrap {{ max-width: 1180px; margin: 0 auto; padding: 28px; }}
    .hero, .panel {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 28px;
      padding: 28px 32px;
      box-shadow: 0 14px 45px rgba(15, 23, 42, 0.08);
      margin-bottom: 24px;
    }}
    h1 {{ font-size: clamp(3rem, 6vw, 5rem); line-height: 0.94; margin: 0 0 16px; }}
    h2 {{ font-size: 2.2rem; margin: 0 0 14px; }}
    p {{ color: var(--muted); font-size: 1.1rem; }}
    .grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 18px; }}
    .card {{ background: var(--panel); border: 1px solid var(--line); border-radius: 22px; padding: 22px; box-shadow: 0 10px 25px rgba(15, 23, 42, 0.06); }}
    .kicker {{ font-size: 0.95rem; letter-spacing: 0.03em; color: #475569; text-transform: uppercase; }}
    .metric {{ font-size: clamp(1.6rem, 3vw, 2.4rem); font-weight: 700; line-height: 1.05; overflow-wrap: anywhere; }}
    .good {{ color: var(--accent); }}
    .blue {{ color: var(--accent2); }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{ padding: 12px 8px; border-bottom: 1px solid #ece7dd; text-align: left; }}
    th {{ color: #64748b; font-size: 0.95rem; text-transform: uppercase; }}
    img {{ width: 100%; border: 1px solid var(--line); border-radius: 20px; background: #fff; }}
    .charts {{ display: grid; grid-template-columns: 1fr; gap: 18px; }}
    @media (max-width: 980px) {{ .grid {{ grid-template-columns: 1fr 1fr; }} }}
    @media (max-width: 680px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  </style>
</head>
<body>
  <div class="wrap">
    <section class="hero">
      <h1>Online RLOO</h1>
      <p>A compact multilingual online reinforcement-learning demo that samples multiple responses per prompt, scores them in real time, applies leave-one-out advantages, and measures cross-lingual transfer.</p>
    </section>

    <section class="grid">
      <div class="card"><div class="kicker">Best method</div><div class="metric">{display_name(headline['best_method'])}</div><p>Strongest mean reward after online adaptation.</p></div>
      <div class="card"><div class="kicker">Reward gain</div><div class="metric good">{headline['reward_gain_vs_baseline']:.4f}</div><p>Increase vs frozen baseline.</p></div>
      <div class="card"><div class="kicker">Win-rate gain</div><div class="metric blue">{headline['win_rate_gain_vs_baseline']:.4f}</div><p>Higher judged success after adaptation.</p></div>
      <div class="card"><div class="kicker">Yoruba transfer</div><div class="metric">{headline['cross_lingual_yo_gain']:.4f}</div><p>Held-out low-resource gain without direct optimization.</p></div>
    </section>

    <section class="panel">
      <h2>Method Comparison</h2>
      <table>
        <thead>
          <tr><th>Method</th><th>Mean Reward</th><th>Win Rate</th><th>EN</th><th>HI</th><th>YO</th></tr>
        </thead>
        <tbody>{rows}</tbody>
      </table>
    </section>

    <section class="panel charts">
      <h2>Results</h2>
      <img src="assets/reward_by_method.svg" alt="Mean reward chart" />
      <img src="assets/win_rate_by_method.svg" alt="Win rate chart" />
      <img src="assets/yoruba_transfer.svg" alt="Yoruba transfer chart" />
    </section>
  </div>
</body>
</html>
'''

    (ROOT / 'docs' / 'index.html').write_text(html, encoding='utf-8')


if __name__ == '__main__':
    main()
