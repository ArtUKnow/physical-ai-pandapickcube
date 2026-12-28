"""Check the model × seed pairing and the initial PPO actions before handover."""
import csv
import json
import math
from statistics import mean

from verify_ik import HERE, validate, validate_episode

DATA = HERE / 'data'
TRIALS = ('baseline_dt25', 'max_iters_500', 'box_target_strong', 'qpos_strong', 'floor_2p5')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_traces(rows):
    with (DATA / 'episodes.csv').open() as stream:
        measured = {(r['trial'], int(r['seed'])): r for r in csv.DictReader(stream)}
    expected = {(name, 499 if name == 'max_iters_500' else 1000, seed)
                for name in TRIALS for seed in range(42, 52)}
    expected |= {('baseline_dt25', idx, seed)
                 for idx in (50, 250, 500, 750) for seed in range(42, 52)}
    require(len(rows) == len(expected), 'wrong trace count')
    for r in rows:
        key = r['trial'], r['checkpoint'], r['seed']
        require(key in expected, f'unexpected trace {key}')
        expected.remove(key)
        require(0 < r['steps'] <= 150, f'{key}: episode length')
        require(bool(r['reached']) == (r['first_reach'] is not None), f'{key}: reach')
        require((r['max_z_cm'] > 20) == r['grasp'], f'{key}: lift')
        if r['checkpoint'] in (499, 1000):
            obs = measured[r['trial'], r['seed']]
            require(r['success'] == int(obs['success']), f'{key}: success')
            require(r['grasp'] == int(obs['grasp']), f'{key}: grasp')
            require(abs(r['error_m'] - float(obs['error_m'])) < 1e-5, f'{key}: distance')


def verify_switch(rows, reference):
    goals = {r['seed']: r for r in reference}
    expected = {(name, seed) for name in TRIALS for seed in goals}
    require(len(rows) == len(expected), 'wrong paired trial count')
    for r in rows:
        validate_episode(r)
        seed = r['seed']
        key = r['trial'], seed
        require(key in expected, f'unexpected pair {key}')
        expected.remove(key)
        require(r['checkpoint'] == (499 if r['trial'] == 'max_iters_500' else 1000),
                f'{key}: checkpoint')
        for k in ('box', 'goal'):
            require(math.dist(goals[seed][k], r[k]) < 1e-6, f'{key}: unmatched {k}')
        require(len(r['prefix']) == 12 and len(r['joints_at_switch']) == 7,
                f'{key}: handover')
        require(all(len(action) == 8 and all(abs(x) <= 1 for x in action)
                    for action in r['prefix']), f'{key}: invalid actions')
        require(all(map(math.isfinite, r['joints_at_switch'])), f'{key}: joints')


if __name__ == '__main__':
    traces = json.loads((DATA / 'traces.json').read_text())
    verify_traces(traces)
    print(len(traces), 'PPO episodes checked')
    _, comparison = validate(json.loads((DATA / 'ik_eval.json').read_text()))
    hybrid = json.loads((DATA / 'handover.json').read_text())
    verify_switch(hybrid, comparison)
    for name in TRIALS:
        group = [r for r in hybrid if r['trial'] == name]
        errors = [1000*math.dist(r['goal'], r['final']) for r in group]
        print(name, sum(r['success'] for r in group), '/', len(group),
              'mean / max in mm', round(mean(errors), 2), round(max(errors), 2))
    revised = json.loads((DATA / 'replan.json').read_text())
    verify_switch(revised, comparison)
    initial = {(r['trial'], r['seed']): r for r in hybrid}
    for r in revised:
        key = r['trial'], r['seed']
        before = initial[key]
        require(max(math.dist(a, b) for a, b in zip(r['prefix'], before['prefix'])) < 1e-5,
                f'{key}: different PPO actions')
        require(math.dist(r['joints_at_switch'], before['joints_at_switch']) < 1e-5,
                f'{key}: changed robot state before handover')
        require(len(r['box_at_36']) == 3 and all(map(math.isfinite, r['box_at_36'])),
                f'{key}: invalid observation before replan')
    for series in (hybrid, revised):
        errors = [1000*math.dist(r['goal'], r['final']) for r in series]
        print('success', sum(r['success'] for r in series), '/', len(series),
              'mean / max in mm', round(mean(errors), 2), round(max(errors), 2))
