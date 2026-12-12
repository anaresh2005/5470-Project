"""Summarize completed harness logs; never infer a GPU result from CPU checks."""
import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

FIELDS = ['kind', 'algorithm', 'bytes', 'iteration', 'delay_ms',
          'physical_straggler', 'seed', 'runtime_ms', 'max_abs_error', 'correct']
PASS_RE = re.compile(r'^PASS: every sample on all (four|\d+) ranks matches ncclAllReduce$')


def read_logs(paths):
    rows = []
    for path in paths:
        text = Path(path).read_text()
        lines = text.splitlines()
        ranks = None
        for line in lines:
            m = PASS_RE.match(line)
            if m:
                ranks = 4 if m.group(1) == 'four' else int(m.group(1))
                break
        if ranks is None:
            raise ValueError(f'{path}: missing completion marker (failed or incomplete job)')
        if 'CHECK,reference_cpu,PASS' not in lines or any(line.startswith('FAIL') for line in lines):
            raise ValueError(f'{path}: reference check missing or failure recorded')
        min_div = 4 * (ranks - 1)
        seen = set()
        found = 0
        for line in lines:
            if not line.startswith('RESULT,'):
                continue
            cells = next(csv.reader([line]))
            if len(cells) != len(FIELDS):
                raise ValueError(f'{path}: malformed RESULT row')
            row = dict(zip(FIELDS, cells))
            if row['correct'] != 'PASS' or row['algorithm'] not in ('nccl', 'handwritten', 'generated'):
                raise ValueError(f'{path}: invalid or failed row')
            for key in ('bytes', 'iteration', 'physical_straggler', 'seed'):
                row[key] = int(row[key])
            for key in ('delay_ms', 'runtime_ms', 'max_abs_error'):
                row[key] = float(row[key])
                if not math.isfinite(row[key]) or row[key] < 0:
                    raise ValueError(f'{path}: invalid {key}')
            if row['runtime_ms'] <= 0 or row['bytes'] <= 0 or row['bytes'] % min_div or row['iteration'] < 0 or not 0 <= row['physical_straggler'] < ranks:
                raise ValueError(f'{path}: invalid sample')
            identity = tuple(row[key] for key in ('algorithm', 'bytes', 'iteration', 'delay_ms', 'physical_straggler', 'seed'))
            if identity in seen:
                raise ValueError(f'{path}: duplicate sample')
            seen.add(identity)
            row['ranks'] = ranks
            row['source'] = str(path)
            rows.append(row)
            found += 1
        if not found:
            raise ValueError(f'{path}: no measurements')
    return rows


def summarize(rows):
    # Keep source file in the key: never pair timings from separate jobs.
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in ('source', 'ranks', 'bytes', 'delay_ms', 'physical_straggler', 'seed'))
        groups[key].append(row)
    summaries = []
    for key, samples in sorted(groups.items()):
        by_alg = defaultdict(list)
        for row in samples:
            by_alg[row['algorithm']].append(row)
        reference = {r['iteration']: r['runtime_ms'] for r in by_alg.get('nccl', [])}
        for alg, values in sorted(by_alg.items()):
            indices = {r['iteration'] for r in values}
            if indices != set(range(len(values))):
                raise ValueError(f'{key}: non-contiguous {alg} iterations')
            if alg != 'nccl' and reference and indices != set(reference):
                raise ValueError(f'{key}: unmatched reference iterations for {alg}')
            times = [r['runtime_ms'] for r in values]
            med = median(times)
            delay_ms = key[3]
            summaries.append(dict(zip(('source', 'ranks', 'bytes', 'delay_ms', 'physical_straggler', 'seed'), key),
                                  algorithm=alg, samples=len(times), median_ms=med,
                                  post_delay_ms=max(0.0, med - delay_ms),
                                  min_ms=min(times), max_ms=max(times),
                                  median_paired_speedup=(median(reference[r['iteration']] / r['runtime_ms'] for r in values)
                                                         if reference else ''),
                                  max_abs_error=max(r['max_abs_error'] for r in values)))
    return summaries


def write_report(rows, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    summaries = summarize(rows)
    for name, data in [('samples.csv', rows), ('summary.csv', summaries)]:
        with (out / name).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader(); writer.writerows(data)
    generated = [s for s in summaries if s['algorithm'] == 'generated']
    rank_set = sorted({s['ranks'] for s in summaries})
    rank_label = '/'.join(str(r) for r in rank_set)
    panel = [f'RESULTS — {rank_label}-GPU TEST HARNESS', '',
             f'Validated {len(rows)} measured runs against NCCL AllReduce across {rank_label} ranks.',
             'The NCCL reference also passed an independent CPU sum check.',
             'Inputs vary by GPU and element; buffers reset before every run.',
             'Timing includes injected delay, ReduceScatter, communication, and synchronization.',
             'Initialization and result checking are outside the timed region.', '',
             'Generated program (median of paired NCCL / generated runtime ratios):']
    for s in generated:
        speedup = s['median_paired_speedup']
        ratio = f'{speedup:.3f}x' if speedup != '' else 'not measured (no timed NCCL baseline)'
        panel.append(f"  {s['ranks']} GPUs | {s['bytes']} bytes/GPU; nominal delay {s['delay_ms']:g} ms; slow GPU {s['physical_straggler']}: "
                     f"{s['median_ms']:.3f} ms (post-delay {s['post_delay_ms']:.3f} ms), speedup {ratio}, {s['samples']} samples.")
    if not generated:
        panel.append('  Generated GPU program not measured in these logs.')
    panel.extend(['', 'Above 1x means faster than NCCL; below 1x means slower.',
                  'Host-observed latency includes launch overhead. Delays are clock-based and nominal.'])
    (out / 'poster_results.txt').write_text('\n'.join(panel) + '\n')
    return summaries


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs', nargs='+', type=Path)
    parser.add_argument('--out', type=Path, default=Path('results/summary'))
    args = parser.parse_args()
    try:
        rows = read_logs(args.logs)
        write_report(rows, args.out)
    except (ValueError, OSError) as e:
        parser.exit(1, f'Cannot report results: {e}\n')
    print(f'Wrote {args.out}: {len(rows)} validated timing samples')
