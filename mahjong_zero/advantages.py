"""Auditable NumPy reference for variable-turn, multi-player GAE.

Input arrays are time-major. There is one real decision per table/timestep.
No dummy reset transitions are permitted. See README for exact discount units.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class AdvantageResult:
    advantages: np.ndarray  # (T, B), only for the acting player
    targets: np.ndarray     # (T, B), value-regression targets
    interval_rewards: np.ndarray  # discounted reward until same player's next decision
    discounts: np.ndarray   # gamma ** duration, zero at true terminal boundaries
    durations: np.ndarray   # number of environment actions in that interval


def decision_gae(
    players, values, rewards, terminated, bootstrap_values, *,
    gamma=1.0, gae_lambda=0.95, truncated=None, truncation_values=None,
):
    """Estimate advantages along each seat's own decision sequence.

    players/values: (T,B), acting seat and PRE-action scalar value for that seat.
    rewards: (T,B,P), raw POST-action rewards for every seat.
    terminated: (T,B), true task termination (no bootstrap).
    bootstrap_values: (B,P), each seat's value at the FINAL post-step state,
        before any reset. Used only for unfinished episodes at the chunk edge.
    truncated: (T,B), externally reset episodes that are not true terminals.
    truncation_values: (T,B,P), values at PRE-RESET post-action states. Required
        if any truncated & ~terminated; reset-state values are incorrect.

    gamma discounts per ENVIRONMENT action; lambda applies per SAME-SEAT decision.
    gamma=1 is the natural starting point for an undiscounted match objective.
    A rollout boundary bootstraps but never links to a new episode. Values for
    non-acting seats at boundaries require a seat-conditioned value interface;
    do not reuse the current actor's scalar for all four seats.
    """
    if not (0 <= gamma <= 1 and 0 <= gae_lambda <= 1):
        raise ValueError("gamma and gae_lambda must lie in [0, 1]")
    players = np.asarray(players)
    values = np.asarray(values, dtype=np.float64)
    rewards = np.asarray(rewards, dtype=np.float64)
    terminated = np.asarray(terminated)
    bootstrap_values = np.asarray(bootstrap_values, dtype=np.float64)
    if rewards.ndim != 3 or min(rewards.shape) < 1:
        raise ValueError("rewards must have nonempty shape (T,B,P)")
    T, B, P = rewards.shape
    if (players.shape != (T, B) or players.dtype.kind not in "iu"
            or (players < 0).any() or (players >= P).any()):
        raise ValueError("players must contain integer seat indices with shape (T,B)")
    if values.shape != (T, B) or bootstrap_values.shape != (B, P):
        raise ValueError("values or bootstrap_values have incorrect shape")
    truncated = (np.zeros((T, B), dtype=bool) if truncated is None
                 else np.asarray(truncated))
    for flags in (terminated, truncated):
        if flags.shape != (T, B) or flags.dtype != np.bool_:
            raise ValueError("end flags must be boolean with shape (T,B)")
    if not all(np.isfinite(x).all() for x in (values, rewards, bootstrap_values)):
        raise ValueError("values and rewards must be finite")
    needs_bootstrap = truncated & ~terminated
    if needs_bootstrap.any():
        if truncation_values is None:
            raise ValueError("truncated episodes require pre-reset truncation_values")
        truncation_values = np.asarray(truncation_values, dtype=np.float64)
        if (truncation_values.shape != (T, B, P)
                or not np.isfinite(truncation_values[needs_bootstrap]).all()):
            raise ValueError("invalid truncation_values")

    adv = np.zeros((T, B), dtype=np.float64)
    targets = np.zeros_like(adv)
    interval_rewards = np.zeros_like(adv)
    discounts = np.zeros_like(adv)
    durations = np.zeros((T, B), dtype=np.int64)
    ended = terminated | truncated

    for b in range(B):
        start = 0
        # Segment first, so neither rewards nor GAE can leak across resets.
        ends = list(np.flatnonzero(ended[:, b]) + 1)
        if not ends or ends[-1] != T:
            ends.append(T)
        for end in ends:
            terminal = bool(terminated[end - 1, b])
            if terminal:
                boundary_values = np.zeros(P)
            elif truncated[end - 1, b]:
                boundary_values = truncation_values[end - 1, b]
            else:
                boundary_values = bootstrap_values[b]
            for p in range(P):
                decisions = np.flatnonzero(players[start:end, b] == p) + start
                next_adv = 0.0
                next_value = boundary_values[p]
                stop = end
                for t in decisions[::-1]:
                    duration = int(stop - t)
                    r = float(np.dot(
                        np.power(gamma, np.arange(duration)), rewards[t:stop, b, p]
                    ))
                    d = 0.0 if terminal and stop == end else gamma ** duration
                    delta = r + d * next_value - values[t, b]
                    # No advantage continuation beyond a terminal/truncation/chunk.
                    a = delta + d * gae_lambda * next_adv
                    adv[t, b] = a
                    targets[t, b] = a + values[t, b]
                    interval_rewards[t, b] = r
                    discounts[t, b] = d
                    durations[t, b] = duration
                    next_adv, next_value, stop = a, values[t, b], int(t)
            start = end
    return AdvantageResult(adv, targets, interval_rewards, discounts, durations)
