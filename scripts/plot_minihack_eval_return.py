#!/usr/bin/env python3
"""Plot mean MiniHack evaluation return with SEM across seeds."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_curve(path, budget):
  grouped = {}
  with path.open() as handle:
    for line in handle:
      row = json.loads(line)
      step = int(row.get('step', budget + 1))
      if 'eval_return' in row and step <= budget:
        grouped.setdefault(step, []).append(float(row['eval_return']))
  if not grouped:
    raise ValueError(f'No evaluation returns found in {path}')
  steps = np.array(sorted(grouped), dtype=np.float64)
  returns = np.array([np.mean(grouped[int(step)]) for step in steps])
  return steps, returns


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--root', type=Path,
                      default=Path('logs/minihack/escaperoomwater/thick'))
  parser.add_argument('--seeds', default='0,1,2,3,4')
  parser.add_argument('--budget', type=int, default=1_000_000)
  parser.add_argument('--interval', type=int, default=10_000)
  args = parser.parse_args()

  seeds = [int(value) for value in args.seeds.split(',')]
  grid = np.arange(args.interval, args.budget + 1, args.interval,
                   dtype=np.float64)
  aligned = []
  for seed in seeds:
    steps, returns = load_curve(args.root / str(seed) / 'metrics.jsonl',
                                args.budget)
    aligned.append(np.interp(grid, steps, returns,
                             left=returns[0], right=returns[-1]))
  aligned = np.stack(aligned)
  mean = aligned.mean(axis=0)
  sem = aligned.std(axis=0, ddof=1) / math.sqrt(len(seeds))

  csv_path = args.root / 'eval_return_mean_5seeds.csv'
  with csv_path.open('w', newline='') as handle:
    writer = csv.writer(handle)
    writer.writerow(['step', 'mean_eval_return', 'sem_eval_return', 'num_seeds'])
    writer.writerows(zip(grid.astype(int), mean, sem, [len(seeds)] * len(grid)))

  plt.rcParams.update({
      'font.family': 'serif',
      'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
      'mathtext.fontset': 'dejavuserif',
      'axes.titlesize': 11,
      'axes.labelsize': 10,
      'xtick.labelsize': 9,
      'ytick.labelsize': 9,
  })
  fig, ax = plt.subplots(figsize=(3.0, 2.75), constrained_layout=True)
  color = '#a83b3b'
  scaled_grid = grid / 100_000
  ax.plot(scaled_grid, mean, color=color, linewidth=1.8)
  ax.fill_between(scaled_grid, mean - sem, mean + sem, color=color,
                  alpha=0.27, linewidth=0)
  ax.set_xlim(0, args.budget / 100_000)
  ax.set_ylim(-2.7, 1.2)
  ax.set_xticks(np.arange(0, args.budget / 100_000 + 0.1, 2))
  ax.set_yticks([-2, -1, 0, 1])
  ax.set_xlabel(r'$10^5$ steps', labelpad=1)
  ax.set_ylabel('Mean return', labelpad=2)
  ax.set_title('EscapeRoom', fontweight='bold', pad=5)
  ax.grid(True, color='#bdbdbd', linewidth=0.7, alpha=0.8)
  for spine in ax.spines.values():
    spine.set_color('#444444')
    spine.set_linewidth(0.8)

  png_path = args.root / 'eval_return_mean_5seeds.png'
  pdf_path = args.root / 'eval_return_mean_5seeds.pdf'
  fig.savefig(png_path, dpi=220)
  fig.savefig(pdf_path)
  print(png_path)
  print(pdf_path)
  print(csv_path)


if __name__ == '__main__':
  main()
