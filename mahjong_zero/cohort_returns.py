"""Host validation/oracle for a cohort of ONE complete hand per table.

No resets inside a cohort; valid rows are a nonempty prefix per table.
This is a return-layer contract, not an environment collector.
"""
import numpy as np
from .advantages import decision_gae, AdvantageResult


def validate_complete_cohort(players, values, rewards, terminated, valid_steps):
    players, values, rewards, terminated, valid = map(
        np.asarray, (players, values, rewards, terminated, valid_steps))
    if valid.ndim != 2 or min(valid.shape) < 1 or valid.dtype != np.bool_:
        raise ValueError('valid_steps must be nonempty bool (T,B)')
    T,B = valid.shape
    if (players.shape != (T,B) or players.dtype.kind not in 'iu'
            or values.shape != (T,B) or rewards.shape != (T,B,4)
            or terminated.shape != (T,B) or terminated.dtype != np.bool_):
        raise ValueError('invalid cohort shapes/dtypes; exactly four seats required')
    lengths = valid.sum(axis=0)
    if (lengths == 0).any() or not np.array_equal(valid, np.arange(T)[:,None] < lengths):
        raise ValueError('each table requires a nonempty valid prefix')
    if (players[valid] < 0).any() or (players[valid] >= 4).any():
        raise ValueError('active seat out of range')
    for x in (values, rewards):
        if x.dtype.kind not in 'fiu' or not np.isfinite(x[valid]).all():
            raise ValueError('active numeric values must be finite real numbers')
    for b,n in enumerate(lengths):
        if not terminated[n-1,b] or terminated[:n-1,b].any():
            raise ValueError('exactly one terminal at final real event per table')
    return lengths


def complete_cohort_reference(players, values, rewards, terminated, valid_steps,
                              *, gamma=1.0, gae_lambda=0.95):
    lengths = validate_complete_cohort(players, values, rewards, terminated, valid_steps)
    players,values,rewards,terminated = map(np.asarray,(players,values,rewards,terminated))
    shape = players.shape
    arrays = [np.zeros(shape, dtype=np.int64 if k==4 else np.float64) for k in range(5)]
    for b,n in enumerate(lengths):
        result = decision_gae(players[:n,b:b+1], values[:n,b:b+1], rewards[:n,b:b+1],
                              terminated[:n,b:b+1], np.zeros((1,4)),
                              gamma=gamma, gae_lambda=gae_lambda)
        for out, name in zip(arrays, ('advantages','targets','interval_rewards','discounts','durations')):
            out[:n,b] = getattr(result,name)[:,0]
    return AdvantageResult(*arrays)
