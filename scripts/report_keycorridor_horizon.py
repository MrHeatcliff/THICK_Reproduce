#!/usr/bin/env python3
"""Build the paired 500k-step KeyCorridor horizon-scaling table."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


LENGTHS = tuple(range(4, 12))
DEFAULT_METHODS = ('thick', 'htpwm')


def run_means(path, budget):
  rows = []
  with path.open() as handle:
    for line in handle:
      row = json.loads(line)
      if int(row.get('step', budget + 1)) <= budget and 'eval_return' in row:
        rows.append(row)
  if not rows:
    raise ValueError(f'No evaluation rows at or below {budget}: {path}')
  return (
      statistics.mean(float(row['eval_return']) for row in rows),
      statistics.mean(float(row['max_eval_log_success']) for row in rows),
  )


def mean_sem(values):
  mean = statistics.mean(values)
  sem = statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0
  return mean, sem


def rank(values):
  order = sorted(range(len(values)), key=values.__getitem__)
  result = [0.0] * len(values)
  index = 0
  while index < len(order):
    end = index + 1
    while end < len(order) and values[order[end]] == values[order[index]]:
      end += 1
    average_rank = (index + end - 1) / 2.0
    for position in order[index:end]:
      result[position] = average_rank
    index = end
  return result


def pearson(xs, ys):
  xmean, ymean = statistics.mean(xs), statistics.mean(ys)
  numerator = sum((x - xmean) * (y - ymean) for x, y in zip(xs, ys))
  denominator = math.sqrt(
      sum((x - xmean) ** 2 for x in xs) * sum((y - ymean) ** 2 for y in ys))
  return numerator / denominator if denominator else math.nan


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--root', type=Path, default=Path('logs/minihack/keycorridor_horizon'))
  parser.add_argument('--budget', type=int, default=500000)
  parser.add_argument('--seeds', default='0,1,2,3,4')
  parser.add_argument('--methods', default=','.join(DEFAULT_METHODS))
  args = parser.parse_args()
  seeds = [int(value) for value in args.seeds.split(',')]
  methods = tuple(value for value in args.methods.split(',') if value != 'dreamerv2')

  results = {}
  missing = []
  for length in LENGTHS:
    baseline = {}
    for seed in seeds:
      path = args.root / f'keycorridor{length}' / 'dreamerv2' / str(seed) / 'metrics.jsonl'
      if not path.exists():
        missing.append(path)
      else:
        baseline[seed] = run_means(path, args.budget)
    for method in methods:
      deltas = [[], []]
      for seed in seeds:
        path = args.root / f'keycorridor{length}' / method / str(seed) / 'metrics.jsonl'
        if not path.exists():
          missing.append(path)
          continue
        if seed in baseline:
          current = run_means(path, args.budget)
          deltas[0].append(current[0] - baseline[seed][0])
          deltas[1].append(current[1] - baseline[seed][1])
      if all(len(values) == len(seeds) for values in deltas):
        results[length, method] = tuple(mean_sem(values) for values in deltas)

  if missing:
    preview = '\n'.join(str(path) for path in missing[:12])
    raise SystemExit(f'Missing {len(missing)} required run files. First missing files:\n{preview}')

  output = args.root / 'horizon_scaling.csv'
  with output.open('w', newline='') as handle:
    writer = csv.writer(handle)
    writer.writerow(['length', 'method', 'delta_return_mean', 'delta_return_sem',
                     'delta_success_mean', 'delta_success_sem'])
    for length in LENGTHS:
      for method in methods:
        ret, success = results[length, method]
        writer.writerow([length, method, *ret, *success])

  lines = []
  for length in LENGTHS:
    cells = []
    for method in methods:
      ret, success = results[length, method]
      cells.extend([f'${ret[0]:.3f} \\pm {ret[1]:.3f}$',
                    f'${success[0]:.3f} \\pm {success[1]:.3f}$'])
    lines.append(f'{length} & ' + ' & '.join(cells) + r' \\')
  rhos = []
  for method in methods:
    for metric in (0, 1):
      means = [results[length, method][metric][0] for length in LENGTHS]
      rhos.append(pearson(rank(list(LENGTHS)), rank(means)))
  lines.append('Spearman $\\rho$ with corridor length & ' +
               ' & '.join(f'${rho:.3f}$' for rho in rhos) + r' \\')
  latex = args.root / 'horizon_scaling_rows.tex'
  latex.write_text('\n'.join(lines) + '\n')
  print(output)
  print(latex)


if __name__ == '__main__':
  main()
