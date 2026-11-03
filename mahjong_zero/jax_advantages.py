"""Device-side same-seat GAE; compare against advantages.decision_gae.

Shapes/contracts match the NumPy reference. JIT callers must validate finite
inputs, integer seats in range, boolean flags, gamma/lambda in [0,1] upstream.
No host conversion or normalization is performed inside the scan.
"""
from typing import NamedTuple


class JaxAdvantageResult(NamedTuple):
    advantages: object
    targets: object
    interval_rewards: object
    discounts: object
    durations: object


def decision_gae_jax(players, values, rewards, terminated, bootstrap_values, *,
                     gamma=1.0, gae_lambda=0.95, truncated=None,
                     truncation_values=None):
    """Reverse scan over (T,B) decisions with per-table, per-seat carry.

    gamma: per environment action; lambda: per same-seat decision interval.
    If truncated is provided, truncation_values MUST also be provided (even
    when flags happen to be false), so the function has a static JIT contract.
    True termination overrides truncation. Chunk/episode boundaries bootstrap
    each seat separately and never import the next episode's advantages.
    """
    import jax
    import jax.numpy as jnp

    players = jnp.asarray(players)
    values = jnp.asarray(values, dtype=jnp.float32)
    rewards = jnp.asarray(rewards, dtype=values.dtype)
    terminated = jnp.asarray(terminated)
    bootstrap_values = jnp.asarray(bootstrap_values, dtype=values.dtype)
    if rewards.ndim != 3 or min(rewards.shape) < 1:
        raise ValueError('rewards must have nonempty shape (T,B,P)')
    T, B, P = rewards.shape
    if players.shape != (T,B) or not jnp.issubdtype(players.dtype, jnp.integer):
        raise ValueError('players must be integer (T,B)')
    if values.shape != (T,B) or bootstrap_values.shape != (B,P):
        raise ValueError('values or bootstrap_values have incorrect shape')
    if truncated is None:
        truncated = jnp.zeros((T,B), dtype=bool)
        truncation_values = jnp.zeros_like(rewards)
    elif truncation_values is None:
        raise ValueError('explicit truncated flags require pre-reset truncation_values')
    else:
        truncated = jnp.asarray(truncated)
        truncation_values = jnp.asarray(truncation_values, dtype=values.dtype)
    if truncation_values.shape != (T,B,P):
        raise ValueError('truncation_values must have shape (T,B,P)')
    for flags in (terminated, truncated):
        if flags.shape != (T,B) or flags.dtype != jnp.bool_:
            raise ValueError('end flags must be boolean (T,B)')
    rows = jnp.arange(B)
    zeros = jnp.zeros((B,P), dtype=values.dtype)
    ones = jnp.ones_like(zeros)
    # Accumulated interval rewards, discount, duration, next value, next GAE.
    initial = (zeros, ones, jnp.zeros((B,P), dtype=jnp.int32),
               bootstrap_values, zeros)

    def reverse_step(carry, transition):
        accum, discount, duration, next_value, next_adv = carry
        player, value, reward, terminal, cut, cut_value = transition
        boundary = (terminal | cut)[:, None]
        boundary_value = jnp.where(terminal[:, None], 0., cut_value)
        accum = jnp.where(boundary, 0., accum)
        discount = jnp.where(boundary, jnp.where(terminal[:, None], 0., 1.), discount)
        duration = jnp.where(boundary, 0, duration)
        next_value = jnp.where(boundary, boundary_value, next_value)
        next_adv = jnp.where(boundary, 0., next_adv)

        accum = reward + gamma * accum
        discount = gamma * discount
        duration = duration + 1
        r = accum[rows, player]
        d = discount[rows, player]
        steps = duration[rows, player]
        delta = r + d * next_value[rows, player] - value
        advantage = delta + d * gae_lambda * next_adv[rows, player]
        target = advantage + value
        # This decision is now the endpoint for that seat's earlier interval.
        new_carry = (
            accum.at[rows, player].set(0.),
            discount.at[rows, player].set(1.),
            duration.at[rows, player].set(0),
            next_value.at[rows, player].set(value),
            next_adv.at[rows, player].set(advantage),
        )
        return new_carry, (advantage, target, r, d, steps)

    _, output = jax.lax.scan(
        reverse_step, initial,
        (players, values, rewards, terminated, truncated, truncation_values),
        reverse=True,
    )
    return JaxAdvantageResult(*output)
