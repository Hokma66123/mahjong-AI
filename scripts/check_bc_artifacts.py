"""Independent, standard-library-only checks of BC smoke JSON artifacts.

This checks recorded arithmetic, not Mahjong rules or unrecorded observations.
"""
import argparse
import json
import math
from pathlib import Path

EXPECTED_BC = 'b94b6768f6dbcc0b92a23faa1173b70936fc5db1413312c0488e293c5d86d512'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value, name, minimum=None):
    require(type(value) is int, f'{name}: expected integer')
    require(minimum is None or value >= minimum, f'{name}: below minimum')
    return value


def points(value, name):
    require(isinstance(value, list) and len(value) == 4, f'{name}: expected four seats')
    for x in value:
        require(type(x) in (int, float) and math.isfinite(x) and x == round(x),
                f'{name}: expected finite whole points')
    return [int(x) for x in value]


def check_directory(directory, initial_points=25000, expected_hands=2):
    root = Path(directory)
    summary = json.loads((root / 'summary.json').read_text(encoding='utf-8'))
    require(summary['status'] == 'PASS', 'summary is not PASS')
    require(summary['checkpoint_sha256'] == EXPECTED_BC, 'unexpected checkpoint hash')
    require(summary['versions']['jax'] == '0.6.2', 'unexpected JAX version')
    require(summary['versions']['mahjax'] == '0.1.6', 'unexpected MahJax version')
    require(summary['acting_seats'] == [0, 1, 2, 3], 'summary seat coverage')
    hands = summary['hands']
    require(len(hands) == expected_hands and expected_hands >= 1, 'unexpected hand count')
    expected_names = {f'hand-{seed}.jsonl' for seed in range(expected_hands)}
    require({p.name for p in root.glob('hand-*.jsonl')} == expected_names, 'missing/extra hand logs')
    for name in ('planes', 'scalars', 'logits', 'probabilities'):
        error = summary['max_abs_errors'][name]
        require(type(error) in (int, float) and math.isfinite(error) and error >= 0,
                f'invalid recorded error: {name}')
    total, seats, reports = 0, set(), []
    for seed, hand in enumerate(hands):
        require(hand['seed'] == seed, 'hand order/identity mismatch')
        wall = hand['wall_sha256']
        require(isinstance(wall, str) and len(wall) == 64
                and all(c in '0123456789abcdef' for c in wall), 'invalid wall hash')
        rows = [json.loads(line) for line in
                (root / f'hand-{seed}.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
        require(len(rows) > 0, f'hand {seed}: empty log')
        previous = [initial_points] * 4
        cumulative = [0] * 4
        nonzero_events = 0
        for t, row in enumerate(rows):
            where = f'hand {seed}, step {t}'
            require(row['seed'] == seed and row['wall_sha256'] == wall, f'{where}: identity mismatch')
            require(integer(row['step'], 'step', 0) == t, f'{where}: missing/duplicate step')
            seat = integer(row['player'], 'player', 0)
            action = integer(row['action'], 'action', 0)
            require(seat < 4 and action < 87, f'{where}: invalid player/action')
            seats.add(seat)
            legal = row['legal_actions']
            require(isinstance(legal, list) and len(legal) > 0, f'{where}: empty legal set')
            require(all(type(a) is int and 0 <= a < 87 for a in legal)
                    and len(legal) == len(set(legal)), f'{where}: invalid legal set')
            require(action in legal, f'{where}: illegal action')
            prob = row['behavior_probability']
            require(type(prob) in (int, float) and math.isfinite(prob) and 0 < prob <= 1,
                    f'{where}: invalid probability')
            if len(legal) == 1:
                require(abs(prob - 1) <= 1e-12, f'{where}: forced action probability')
            reward = points(row['rewards_points'], 'reward')
            score = points(row['scores_points'], 'score')
            require(reward == [s-p for s, p in zip(score, previous)], f'{where}: reward != score delta')
            cumulative = [a+b for a, b in zip(cumulative, reward)]
            pot = integer(row['kyotaku'], 'kyotaku', 0)
            require(sum(cumulative) + 1000 * pot == 0, f'{where}: player/table conservation failed')
            require(type(row['terminated']) is bool and type(row['truncated']) is bool,
                    f'{where}: flags must be boolean')
            require(not row['truncated'], f'{where}: unexpected truncation')
            require(row['terminated'] == (t == len(rows)-1), f'{where}: terminal boundary mismatch')
            nonzero_events += int(any(reward))
            previous = score
        require(integer(hand['steps'], 'hand steps', 1) == len(rows), 'summary steps mismatch')
        require(points(hand['returns_points'], 'summary returns') == cumulative, 'summary returns mismatch')
        require(integer(hand['unclaimed_sticks'], 'summary pot', 0) == pot, 'summary pot mismatch')
        reports.append(dict(seed=seed, steps=len(rows), returns_points=cumulative,
                            unclaimed_sticks=pot, nonzero_reward_events=nonzero_events))
        total += len(rows)
    require(seats == {0, 1, 2, 3}, 'actual logs do not cover four acting seats')
    require(integer(summary['checked_decisions'], 'checked_decisions', 1) == total,
            'summary decision count mismatch')
    return dict(status='PASS', checked_decisions=total, hands=reports,
                scope='recorded legality, boundaries and arithmetic only; NOT rule/strength proof')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory')
    parser.add_argument('--initial-points', type=int, default=25000)
    parser.add_argument('--hands', type=int, default=2)
    args = parser.parse_args()
    try:
        report = check_directory(args.directory, args.initial_points, args.hands)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(1, f'ARTIFACT_CHECK_FAIL: {exc}\n')
    print(json.dumps(report, indent=2))
    print('ARTIFACT_CHECK_PASS')


if __name__ == '__main__':
    main()
