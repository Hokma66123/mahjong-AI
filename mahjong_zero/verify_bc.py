"""Host-driven BC smoke with upstream differential checks; not a trainer."""
import argparse
import importlib.util
import importlib.metadata
import json
from pathlib import Path
import sys
import hashlib
import numpy as np
from .bc_policy import BCPolicy, masked_distribution
from .bc_observation import legacy_encoder_view, COMPATIBILITY_ID
from .kyoku import make_single_kyoku_env, SingleKyokuAudit

def _load_source_module(name, path):
    """Match Python import ordering: register BEFORE executing class bodies."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot load reference module: {path}')
    module = importlib.util.module_from_spec(spec)
    sentinel = object()
    previous = sys.modules.get(name, sentinel)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if previous is sentinel:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise
    return module


def upstream_reference(root, source):
    directory = Path(root) / 'jax_rl'
    for name, entry in source['files'].items():
        digest = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        if digest != entry['upstream_sha256']:
            raise ValueError(f'upstream reference hash mismatch: {name}')
    def load(name, file):
        return _load_source_module(name, directory / file)
    previous = sys.modules.get('obs_lean')
    try:
        sys.modules['obs_lean'] = load('obs_lean', 'obs_lean.py')
        obs = load('_bc_reference_obs', 'obs_v2.py')
    finally:
        if previous is None:
            sys.modules.pop('obs_lean', None)
        else:
            sys.modules['obs_lean'] = previous
    network = load('_bc_reference_net', 'net_lean.py')
    return obs.observe_v2, network.LeanACNet(channels=256, blocks=10)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--upstream-root', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--hands', type=int, default=2)
    parser.add_argument('--max-steps', type=int, default=2000)
    args = parser.parse_args()
    if args.hands < 1 or args.max_steps < 1:
        parser.error('hands and max-steps must be positive')
    import jax
    import jax.numpy as jnp
    import mahjax
    print('Devices:', jax.devices(), flush=True)
    if not all(d.platform == 'gpu' for d in jax.devices()):
        raise RuntimeError('this smoke requires allocated GPU resources')
    if jax.__version__ != '0.6.2' or mahjax.__version__ != '0.1.6':
        raise RuntimeError('expected JAX 0.6.2 and MahJax 0.1.6 baseline')
    policy = BCPolicy(args.checkpoint)
    encode_ref, net_ref = upstream_reference(args.upstream_root, policy.source)
    # Reference retains upstream encoding code but receives the explicitly
    # versioned view too: this is same-code compatibility, NOT historical
    # stale-cache equivalence or an independent engine validation.
    original_encode_ref = encode_ref
    encode_ref = jax.jit(lambda s: original_encode_ref(legacy_encoder_view(s)))
    apply_ref = jax.jit(net_ref.apply)
    env = make_single_kyoku_env()
    init, step = jax.jit(env.init), jax.jit(env.step)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    results, checked, seats, errors = [], 0, set(), np.zeros(4)
    # Split action sampling from environment PRNG; no training RNG exists yet.
    for seed in range(args.hands):
        state = init(jax.random.PRNGKey(seed))
        audit = SingleKyokuAudit.from_state(state)
        action_rng = np.random.default_rng(np.random.SeedSequence([20261108, seed]))
        step_key = jax.random.fold_in(jax.random.PRNGKey(seed), 410)
        wall_hash = hashlib.sha256(np.asarray(state.round_state.deck).tobytes()).hexdigest()
        result = None
        with (out / f'hand-{seed}.jsonl').open('w', encoding='utf-8') as log:
            for t in range(args.max_steps):
                player = int(state.current_player)
                seats.add(player)
                obs, logits, probabilities = policy.infer(state)
                original_obs = encode_ref(state)
                reference_logits = np.asarray(apply_ref(policy.variables, original_obs)[0])[0]
                for i, field in enumerate(('planes', 'scalars')):
                    errors[i] = max(errors[i], float(np.max(np.abs(
                        np.asarray(obs[field]) - np.asarray(original_obs[field])))))
                    np.testing.assert_allclose(obs[field], original_obs[field], atol=1e-5, rtol=1e-5)
                reference_p = masked_distribution(reference_logits, state.legal_action_mask)
                errors[2] = max(errors[2], float(np.max(np.abs(logits-reference_logits))))
                errors[3] = max(errors[3], float(np.max(np.abs(probabilities-reference_p))))
                np.testing.assert_allclose(logits, reference_logits, atol=1e-5, rtol=1e-5)
                np.testing.assert_allclose(probabilities, reference_p, atol=1e-5, rtol=1e-5)
                checked += 1
                action = int(action_rng.choice(87, p=probabilities))
                if not bool(state.legal_action_mask[action]):
                    raise AssertionError('sampled an illegal action')
                next_state = step(state, jnp.int32(action), jax.random.fold_in(step_key, t))
                result = audit.append_state(next_state)
                record = dict(seed=seed, wall_sha256=wall_hash, step=t, player=player,
                    action=action, behavior_probability=float(probabilities[action]),
                    legal_actions=np.flatnonzero(np.asarray(state.legal_action_mask)).tolist(),
                    rewards_points=(np.asarray(next_state.rewards, dtype=np.float64)*100).tolist(),
                    scores_points=(np.asarray(next_state.round_state.score, dtype=np.int64)*100).tolist(),
                    kyotaku=int(next_state.round_state.kyotaku),
                    terminated=bool(next_state.terminated), truncated=bool(next_state.truncated))
                log.write(json.dumps(record)+chr(10))
                state = next_state
                if result is not None:
                    break
        if result is None:
            raise RuntimeError(f'hand {seed} exceeded max-steps; NOT treated as terminal or silently dropped')
        item = dict(seed=seed, wall_sha256=wall_hash, steps=result.steps,
                    returns_points=result.returns_points.tolist(), unclaimed_sticks=result.unclaimed_sticks)
        results.append(item)
        print('BC_HAND_OK', json.dumps(item), flush=True)
    if seats != {0, 1, 2, 3}:
        raise AssertionError('smoke did not cover all four acting seats')
    summary = dict(status='PASS', observation_compatibility=COMPATIBILITY_ID,
        parameter_count=policy.parameter_count,
        versions={n:importlib.metadata.version(n) for n in ('jax','jaxlib','flax','numpy','mahjax')},
        checkpoint_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
        source=policy.source, checked_decisions=checked, acting_seats=sorted(seats),
        max_abs_errors=dict(zip(('planes','scalars','logits','probabilities'), errors.tolist())),
        hands=results, scope='same-code inference equivalence and score audit; NOT independent feature/rule or strength validation')
    (out / 'summary.json').write_text(json.dumps(summary, indent=2)+chr(10), encoding='utf-8')
    print('PASS: BC_V2_INFERENCE_AND_KYOKU_AUDIT', flush=True)

if __name__ == '__main__':
    main()
