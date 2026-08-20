#!/usr/bin/env python3
"""Aggregate the MiniHack metrics reported in the THICK paper across seeds."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


def mean_std(values):
  values = [float(value) for value in values]
  if not values:
    return math.nan, math.nan
  return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--task', default='escaperoomwater')
  parser.add_argument('--seeds', default='0,1,2,3,4')
  parser.add_argument('--log-root', type=Path, default=Path('logs/minihack'))
  args = parser.parse_args()

  seeds = [int(seed) for seed in args.seeds.split(',')]
  task_root = args.log_root / args.task / 'thick'
  per_seed = {}
  by_step = {}
  for seed in seeds:
    metrics_file = task_root / str(seed) / 'metrics.jsonl'
    rows = []
    if metrics_file.exists():
      for line in metrics_file.read_text().splitlines():
        row = json.loads(line)
        if 'eval_return' in row:
          rows.append(row)
          by_step.setdefault(int(row['step']), []).append(row)
    per_seed[seed] = rows

  curve_file = task_root / 'paper_metrics.csv'
  curve_file.parent.mkdir(parents=True, exist_ok=True)
  with curve_file.open('w', newline='') as handle:
    writer = csv.writer(handle)
    writer.writerow([
        'step', 'num_seeds', 'success_mean', 'success_std',
        'return_mean', 'return_std', 'context_change_rate_mean',
        'context_change_rate_std', 'mean_context_duration_mean',
        'mean_context_duration_std'])
    for step, rows in sorted(by_step.items()):
      success = mean_std([row['max_eval_log_success'] for row in rows
                          if 'max_eval_log_success' in row])
      returns = mean_std([row['eval_return'] for row in rows])
      change_rate = mean_std([row['eval_context_change_rate'] for row in rows
                              if 'eval_context_change_rate' in row])
      duration = mean_std([row['eval_mean_context_duration'] for row in rows
                           if 'eval_mean_context_duration' in row])
      writer.writerow([step, len(rows), *success, *returns, *change_rate, *duration])

  report_file = task_root / 'REPORT.md'
  lines = [
      f'# THICK MiniHack report: {args.task}', '',
      'Paper-aligned metrics: evaluation success rate, episode return, and '
      'learned context-change statistics.', '',
      '| Seed | Progress | Evaluations | Final-10 success | Final-10 return |',
      '|---:|---:|---:|---:|---:|']
  final_successes, final_returns = [], []
  for seed in seeds:
    rows = per_seed[seed]
    tail = rows[-10:]
    success = [row['max_eval_log_success'] for row in tail
               if 'max_eval_log_success' in row]
    returns = [row['eval_return'] for row in tail]
    success_mean, _ = mean_std(success)
    return_mean, _ = mean_std(returns)
    if success:
      final_successes.append(success_mean)
    if returns:
      final_returns.append(return_mean)
    progress = max((int(row['step']) for row in rows), default=0)
    lines.append(
        f'| {seed} | {progress:,} | {len(rows)} | '
        f'{success_mean:.3f} | {return_mean:.3f} |')
  success = mean_std(final_successes)
  returns = mean_std(final_returns)
  lines.extend([
      '', '## Aggregate final-window result', '',
      f'- Success rate: {success[0]:.3f} ± {success[1]:.3f}',
      f'- Episode return: {returns[0]:.3f} ± {returns[1]:.3f}',
      f'- Learning curve: `{curve_file.name}`', ''])
  report_file.write_text('\n'.join(lines))
  print(report_file)


if __name__ == '__main__':
  main()
