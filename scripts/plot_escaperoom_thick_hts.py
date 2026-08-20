#!/usr/bin/env python3
"""Compare THICK and HTS training returns on MiniHack EscapeRoom."""

import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import wandb


ENTITY = 'ttdat170703-ho-chi-minh-city-university-of-technology'
PROJECT = 'THICK-MiniHack'
HTS_RUNS = {
    0: 'hm6zpvdq',
    1: 'f6wouwd3',
    2: '1sekyzgj',
    3: '1oaiq941',
    4: '9i9xk110',
}
BUDGET = 1_000_000
BIN_SIZE = 10_000
ROOT = Path('logs/minihack/escaperoomwater')


def load_thick(seed):
  points = []
  path = ROOT / 'thick' / str(seed) / 'metrics.jsonl'
  with path.open() as handle:
    for line in handle:
      row = json.loads(line)
      if 'train_return' in row and int(row['step']) <= BUDGET:
        points.append((int(row['step']), float(row['train_return'])))
  return np.asarray(points, dtype=np.float64)


def load_thick_eval(seed):
  grouped = {}
  path = ROOT / 'thick' / str(seed) / 'metrics.jsonl'
  with path.open() as handle:
    for line in handle:
      row = json.loads(line)
      step = int(row.get('step', BUDGET + 1))
      if 'eval_return' in row and step <= BUDGET:
        grouped.setdefault(step, []).append(float(row['eval_return']))
  steps = np.asarray(sorted(grouped), dtype=np.float64)
  values = np.asarray([np.mean(grouped[int(step)]) for step in steps])
  return steps, values


def load_hts(seed, api):
  cache_dir = ROOT / 'hts_wandb_history'
  cache_dir.mkdir(parents=True, exist_ok=True)
  path = cache_dir / f'seed{seed}.csv'
  if not path.exists():
    run = api.run(f'{ENTITY}/{PROJECT}/{HTS_RUNS[seed]}')
    history = run.history(keys=['_step', 'episode/score'], samples=10_000,
                          pandas=True).dropna()
    history.to_csv(path, index=False)
  return np.genfromtxt(path, delimiter=',', names=True,
                       dtype=np.float64).view(np.float64).reshape(-1, 2)


def binned_curve(points):
  # Average episodes within fixed environment-step bins for both methods.
  bins = np.arange(0, BUDGET + BIN_SIZE, BIN_SIZE)
  centers = bins[1:]
  ids = np.clip(np.digitize(points[:, 0], bins) - 1, 0, len(centers) - 1)
  values = np.full(len(centers), np.nan)
  for idx in np.unique(ids):
    values[idx] = points[ids == idx, 1].mean()
  valid = np.isfinite(values)
  values = np.interp(centers, centers[valid], values[valid])
  return centers, values


def summarize(curves):
  values = np.stack(curves)
  return values.mean(0), values.std(0, ddof=1) / math.sqrt(len(values))


def main():
  api = wandb.Api(timeout=90)
  thick_curves, thick_eval_curves, hts_curves = [], [], []
  for seed in range(5):
    grid, curve = binned_curve(load_thick(seed))
    thick_curves.append(curve)
    eval_steps, eval_values = load_thick_eval(seed)
    thick_eval_curves.append(np.interp(grid, eval_steps, eval_values,
                                       left=eval_values[0],
                                       right=eval_values[-1]))
    _, curve = binned_curve(load_hts(seed, api))
    hts_curves.append(curve)
  thick_mean, thick_sem = summarize(thick_curves)
  thick_eval_mean, thick_eval_sem = summarize(thick_eval_curves)
  hts_mean, hts_sem = summarize(hts_curves)

  out = ROOT / 'thick_vs_hts_train_return_5seeds.csv'
  with out.open('w', newline='') as handle:
    writer = csv.writer(handle)
    writer.writerow(['step', 'thick_train_mean', 'thick_train_sem',
                     'thick_eval_mean', 'thick_eval_sem',
                     'hts_train_mean', 'hts_train_sem'])
    writer.writerows(zip(grid.astype(int), thick_mean, thick_sem,
                         thick_eval_mean, thick_eval_sem,
                         hts_mean, hts_sem))

  plt.rcParams.update({
      'font.family': 'serif',
      'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
      'mathtext.fontset': 'dejavuserif',
      'axes.titlesize': 11,
      'axes.labelsize': 10,
      'xtick.labelsize': 9,
      'ytick.labelsize': 9,
      'legend.fontsize': 8,
  })
  fig, ax = plt.subplots(figsize=(3.25, 2.75), constrained_layout=True)
  x = grid / 100_000
  for label, mean, sem, color in [
      ('THICK train', thick_mean, thick_sem, '#a83b3b'),
      ('HTS train', hts_mean, hts_sem, '#337f8c'),
  ]:
    ax.plot(x, mean, label=label, color=color, linewidth=1.8)
    ax.fill_between(x, mean - sem, mean + sem, color=color,
                    alpha=0.22, linewidth=0)
  ax.plot(x, thick_eval_mean, label='THICK eval', color='#d18b28',
          linewidth=1.8, linestyle='--')
  ax.fill_between(x, thick_eval_mean - thick_eval_sem,
                  thick_eval_mean + thick_eval_sem, color='#d18b28',
                  alpha=0.18, linewidth=0)
  ax.set_xlim(0, 10)
  ax.set_ylim(-2.7, 1.2)
  ax.set_xticks(np.arange(0, 10.1, 2))
  ax.set_yticks([-2, -1, 0, 1])
  ax.set_xlabel(r'$10^5$ steps', labelpad=1)
  ax.set_ylabel('Mean return', labelpad=2)
  ax.set_title('EscapeRoom', fontweight='bold', pad=5)
  ax.grid(True, color='#bdbdbd', linewidth=0.7, alpha=0.8)
  ax.legend(loc='lower right', framealpha=0.9)
  for spine in ax.spines.values():
    spine.set_color('#444444')
    spine.set_linewidth(0.8)

  png = ROOT / 'thick_vs_hts_train_return_5seeds.png'
  pdf = ROOT / 'thick_vs_hts_train_return_5seeds.pdf'
  fig.savefig(png, dpi=220)
  fig.savefig(pdf)
  print(png)
  print(pdf)
  print(out)


if __name__ == '__main__':
  main()
