"""Summarize complete, fixed-probe life traces without changing any learner."""
import argparse
import json
import statistics
from pathlib import Path


def summarize(rows, reference):
    expected = {(s, a) for s in (11, 13, 29, 37) for a in ('baseline', 'plants')}
    assert len(rows) == 8 and {(r['seed'], r['arm']) for r in rows} == expected
    assert all(r['days'] == 240 and r['size'] == 96 for r in rows)
    old = {(r['seed'], r['arm']): r for r in reference}
    result = {'days': 240, 'size': 96, 'seeds': [11, 13, 29, 37], 'arms': {}, 'lives': [],
              'caution': 'Fixed probes are read-only. Immediate learning effects include replay. '
                         'Source sums describe the observed trajectory, not total causal effects '
                         'of adding/removing a teacher across different trajectories.'}
    for r in sorted(rows, key=lambda x: (x['seed'], x['arm'])):
        previous = old[r['seed'], r['arm']]
        assert (r['standard_biology'], r['standard_physics'], r['bad_dreams']) == (
            previous['biology'], previous['physics'], previous['bad_dreams']), 'Trajectory result mismatch'
        curve = r['curve']
        intervals = [{'from_day': a['day'], 'to_day': b['day'],
                      'delta': b['score'] - a['score']} for a, b in zip(curve, curve[1:])]
        peak, worst = curve[0], {'points': 0.}
        for point in curve[1:]:
            if peak['score'] - point['score'] > worst['points']:
                worst = {'from_day': peak['day'], 'to_day': point['day'],
                         'points': peak['score'] - point['score']}
            if point['score'] > peak['score']:
                peak = point
        source = {}
        for d in r['daily_updates']:
            rec = source.setdefault(d['source'], {'updates': 0, 'negative_updates': 0, 'net_score_delta': 0.})
            for key in rec:
                rec[key] += d[key]
        result['lives'].append({'seed': r['seed'], 'arm': r['arm'],
                               'fixed_final': r['fixed_final']['score'],
                               'worst_five_day_interval': min(intervals, key=lambda x: x['delta']),
                               'largest_peak_to_later_trough': worst, 'source_totals': source,
                               'largest_single_drop': r['largest_drops'][0]})
    for arm in ('baseline', 'plants'):
        group = [r for r in rows if r['arm'] == arm]
        curve = [{'day': group[0]['curve'][i]['day'],
                  'mean_score': statistics.mean(r['curve'][i]['score'] for r in group)}
                 for i in range(len(group[0]['curve']))]
        sources = {}
        for life in [r for r in result['lives'] if r['arm'] == arm]:
            for source, values in life['source_totals'].items():
                total = sources.setdefault(source, {'updates': 0, 'negative_updates': 0, 'net_score_delta': 0.})
                for k in total:
                    total[k] += values[k]
        result['arms'][arm] = {'curve': curve, 'learning_source_totals': sources,
                               'final_fixed_mean': curve[-1]['mean_score'],
                               'standard_biology_mean': statistics.mean(r['standard_biology'] for r in group)}
    result['all_eight_match_previous_standard_biology_physics_dreams'] = True
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', default='notes/biology-trace-results.jsonl')
    ap.add_argument('--reference', default='notes/plant-teaching-long-results.jsonl')
    ap.add_argument('--output', default='notes/biology-trace-summary.json')
    a = ap.parse_args()
    load = lambda p: [json.loads(line) for line in Path(p).read_text(encoding='utf-8').splitlines() if line.strip()]
    result = summarize(load(a.input), load(a.reference))
    Path(a.output).write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'validated_lives': len(result['lives']),
                      'fixed_final_means': {a: r['final_fixed_mean'] for a, r in result['arms'].items()}}))


if __name__ == '__main__':
    main()
