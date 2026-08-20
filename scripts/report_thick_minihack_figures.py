#!/usr/bin/env python3
"""Create paper-ready THICK MiniHack evaluation figures and summary metrics."""

import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path('logs/minihack')
OUT = ROOT / 'figures'
BUDGET = 1_000_000
INTERVAL = 10_000
SEEDS = range(5)
TASKS = [
    ('keyroomfixed5', 'KeyRoom-Fixed-S5'),
    ('miniwod', 'WandOfDeath-Adv.'),
    ('escaperoomwater', 'EscapeRoom'),
    ('watercrossing_ring', 'WaterCrossing-Ring'),
    ('river', 'River'),
]


def load_seed(task, seed, key):
  grouped = {}
  path = ROOT / task / 'thick' / str(seed) / 'metrics.jsonl'
  with path.open() as handle:
    for line in handle:
      row = json.loads(line)
      step = int(row.get('step', BUDGET + 1))
      if key in row and step <= BUDGET:
        grouped.setdefault(step, []).append(float(row[key]))
  if not grouped:
    raise RuntimeError(f'No {key} in {path}')
  steps = np.asarray(sorted(grouped), dtype=np.float64)
  values = np.asarray([np.mean(grouped[int(step)]) for step in steps])
  return steps, values


def align(task, key):
  grid = np.arange(0, BUDGET + 1, INTERVAL, dtype=np.float64)
  curves = []
  for seed in SEEDS:
    steps, values = load_seed(task, seed, key)
    curves.append(np.interp(grid, steps, values,
                            left=values[0], right=values[-1]))
  curves = np.stack(curves)
  mean = curves.mean(0)
  sem = curves.std(0, ddof=1) / math.sqrt(len(curves))
  return grid, curves, mean, sem


def final10(task, key):
  values = []
  for seed in SEEDS:
    records = []
    path = ROOT / task / 'thick' / str(seed) / 'metrics.jsonl'
    with path.open() as handle:
      for line in handle:
        row = json.loads(line)
        if key in row and int(row.get('step', BUDGET + 1)) <= BUDGET:
          records.append(float(row[key]))
    values.append(np.mean(records[-10:]))
  return np.asarray(values)


def style():
  plt.rcParams.update({
      'font.family': 'serif',
      'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
      'mathtext.fontset': 'dejavuserif',
      'axes.titlesize': 10,
      'axes.labelsize': 9,
      'xtick.labelsize': 8,
      'ytick.labelsize': 8,
  })


def plot_metric(key, ylabel, stem, success=False):
  style()
  fig, axes = plt.subplots(2, 3, figsize=(9.6, 5.1), constrained_layout=True)
  axes = axes.ravel()
  for index, (ax, (task, title)) in enumerate(zip(axes, TASKS)):
    grid, _, mean, sem = align(task, key)
    x = grid / 100_000
    color = '#a83b3b'
    ax.plot(x, mean, color=color, linewidth=1.7)
    ax.fill_between(x, mean - sem, mean + sem, color=color,
                    alpha=0.25, linewidth=0)
    ax.set_title(title, fontweight='bold', pad=4)
    ax.set_xlim(0, 10)
    ax.set_xticks(np.arange(0, 10.1, 2))
    if success:
      ax.set_ylim(-0.05, 1.05)
      ax.set_yticks([0, 0.5, 1.0])
    ax.grid(True, color='#bdbdbd', linewidth=0.65, alpha=0.8)
    ax.set_xlabel(r'$10^5$ steps', labelpad=1)
    if index % 3 == 0:
      ax.set_ylabel(ylabel, labelpad=2)
    for spine in ax.spines.values():
      spine.set_color('#444444')
      spine.set_linewidth(0.8)
  axes[-1].axis('off')
  png = OUT / f'{stem}_5seeds.png'
  pdf = OUT / f'{stem}_5seeds.pdf'
  fig.savefig(png, dpi=240)
  fig.savefig(pdf)
  plt.close(fig)
  return png, pdf


def main():
  OUT.mkdir(parents=True, exist_ok=True)
  summary = []
  curve_path = OUT / 'thick_minihack_eval_curves_5seeds.csv'
  with curve_path.open('w', newline='') as handle:
    writer = csv.writer(handle)
    writer.writerow(['task', 'step', 'mean_eval_return', 'sem_eval_return',
                     'mean_eval_success', 'sem_eval_success'])
    for task, title in TASKS:
      grid, _, ret_mean, ret_sem = align(task, 'eval_return')
      _, success_curves, suc_mean, suc_sem = align(
          task, 'max_eval_log_success')
      aucs = np.trapz(success_curves, grid, axis=1) / BUDGET
      final = final10(task, 'max_eval_log_success')
      summary.append((title, aucs.mean(),
                      aucs.std(ddof=1) / math.sqrt(len(aucs)),
                      final.mean(), final.std(ddof=1) / math.sqrt(len(final))))
      writer.writerows(zip([title] * len(grid), grid.astype(int),
                           ret_mean, ret_sem, suc_mean, suc_sem))

  summary_path = OUT / 'thick_minihack_success_summary_5seeds.csv'
  with summary_path.open('w', newline='') as handle:
    writer = csv.writer(handle)
    writer.writerow(['task', 'success_auc_mean', 'success_auc_sem',
                     'final10_success_mean', 'final10_success_sem'])
    writer.writerows(summary)

  paths = []
  paths += plot_metric('eval_return', 'Mean evaluation return',
                       'thick_minihack_eval_return')
  paths += plot_metric('max_eval_log_success', 'Evaluation success rate',
                       'thick_minihack_eval_success', success=True)
  for path in paths + [curve_path, summary_path]:
    print(path)
  for row in summary:
    print(f'{row[0]}: AUC={row[1]:.6f}±{row[2]:.6f}, '
          f'final={row[3]:.6f}±{row[4]:.6f}')


if __name__ == '__main__':
  main()
