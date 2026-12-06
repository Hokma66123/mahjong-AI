"""Audit complete BC logs -> same-seat returns, with no learning or resampling."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np

# Direct execution from the scripts directory must use this checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mahjong_zero.advantages import decision_gae

FIELDS = ('advantages', 'targets', 'interval_rewards', 'discounts', 'durations')


def audit_hand(rows, *, device_fn=None):
    """Caller validates the raw artifacts first. Complete single hand, no padding.

    Test baselines are zero and a deterministic synthetic signal, NOT BC value
    predictions or a trained critic. Points are divided by 1000 exactly once.
    """
    players = np.array([r['player'] for r in rows], dtype=np.int32)[:, None]
    rewards = np.array([r['rewards_points'] for r in rows], dtype=np.float64)[:, None, :] / 1000
    terminal = np.array([r['terminated'] for r in rows], dtype=bool)[:, None]
    if not len(rows) or not terminal[-1, 0] or terminal[:-1].any():
        raise ValueError('requires one complete hand, final terminal only')
    if any(r['truncated'] for r in rows):
        raise ValueError('unexpected truncation')
    boot = np.zeros((1, 4))
    # Independent future-payment oracle: simple forward slice per real decision.
    mc = np.array([rewards[t:, 0, players[t, 0]].sum() for t in range(len(rows))])
    errors = {name: 0.0 for name in FIELDS}
    zero_mc = None
    for baseline in ('zero', 'synthetic'):
        values = np.zeros_like(players, dtype=float) if baseline == 'zero' else (
            0.1 * (players + 1) + 0.01 * (np.arange(len(rows))[:, None] % 7))
        for lam in (1.0, 0.95):
            ref = decision_gae(players, values, rewards, terminal, boot, gamma=1.0, gae_lambda=lam)
            if lam == 1.0:
                np.testing.assert_allclose(ref.targets[:, 0], mc, rtol=0, atol=1e-10)
                np.testing.assert_allclose(ref.advantages[:, 0], mc-values[:, 0], rtol=0, atol=1e-10)
                if baseline == 'zero':
                    zero_mc = ref
            if device_fn is not None:
                out = device_fn(players, values, rewards, terminal, boot, gae_lambda=lam)
                for name in FIELDS:
                    actual, expected = np.asarray(getattr(out, name)), getattr(ref, name)
                    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
                    errors[name] = max(errors[name], float(np.max(np.abs(actual-expected))))
    details = []
    for t, row in enumerate(rows):
        details.append(dict(step=t, player=int(players[t,0]), action=row['action'],
                            own_immediate_points=row['rewards_points'][players[t,0]],
                            future_own_points=float(mc[t]*1000),
                            zero_value_mc_advantage=float(zero_mc.advantages[t,0]),
                            duration=int(zero_mc.durations[t,0])))
    off_actor = sum(int(any(x != 0 for p,x in enumerate(r['rewards_points']) if p != r['player'])) for r in rows)
    return dict(decisions=len(rows), nonactor_payment_events=off_actor,
                cases_checked=4, device_max_abs_errors=errors if device_fn else None), details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory')
    parser.add_argument('--output', required=True)
    parser.add_argument('--jax', action='store_true', dest='use_jax')
    args = parser.parse_args()
    from check_bc_artifacts import check_directory
    raw = check_directory(args.directory)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)  # Never overwrite earlier evidence.
    device_fn, devices = None, []
    if args.use_jax:
        import jax
        from mahjong_zero.jax_advantages import decision_gae_jax
        devices = [str(d) for d in jax.devices()]
        if not all(d.platform == 'gpu' for d in jax.devices()):
            raise RuntimeError('--jax audit requires allocated GPU')
        device_fn = jax.jit(decision_gae_jax, static_argnames=('gae_lambda',))
    hands = []
    for hand in raw['hands']:
        seed = hand['seed']
        rows = [json.loads(line) for line in (Path(args.directory)/f'hand-{seed}.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
        result, details = audit_hand(rows, device_fn=device_fn)
        result['seed'] = seed
        hands.append(result)
        with (output/f'hand-{seed}-returns.csv').open('w',encoding='utf-8',newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(details[0]), lineterminator='\n')
            writer.writeheader(); writer.writerows(details)
    if not sum(h['nonactor_payment_events'] for h in hands):
        raise ValueError('no nonactor payments; insufficient coverage for this milestone')
    report = dict(status='PASS', source_directory=str(Path(args.directory).resolve()),
                  reward_scale_points=1000, baselines=['zero','synthetic_NOT_trained_critic'],
                  gamma=1.0, lambdas=[1.0,0.95], jax_checked=args.use_jax,
                  devices=devices, hands=hands,
                  scope='complete logged hand return attribution; NOT collector/padding/critic/learning validation')
    (output/'summary.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))
    print('REAL_TRAJECTORY_RETURNS_PASS')


if __name__ == '__main__':
    main()
