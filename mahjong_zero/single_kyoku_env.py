"""JIT-compatible isolated-kyoku boundary adapter for MahJax 773e9ef.

No resetting, scoring changes or reward shaping. Uses upstream's KYUUSHU-only
mask to detect forced special draws; this contract is version-specific.
"""


class SingleKyokuEnv:
    def __init__(self, base_env):
        if base_env.id != 'red_mahjong' or base_env.round_mode != 'single':
            raise ValueError('adapter requires red_mahjong single mode')
        self.base_env = base_env

    def __getattr__(self, name):
        return getattr(self.base_env, name)

    def step(self, state, action, key=None):
        import jax
        import jax.numpy as jnp
        from mahjax.red_mahjong.action import Action
        if key is None:
            raise ValueError('step requires a PRNG key')

        def close(s):
            # Keep the terminal state's REAL last reward (including triple-ron
            # rollback); don't replace the state by a new deal.
            return s.replace(
                terminated=jnp.ones_like(s.terminated),
                round_state=s.round_state.replace(
                    terminated_round=jnp.ones_like(s.round_state.terminated_round)),
                legal_action_mask=jnp.ones_like(s.legal_action_mask),
            )

        def finish_selected_draw(s):
            # KYUUSHU normally invokes upstream redeal. Intercept it BEFORE
            # dispatch and clear the previous transition's reward exactly once.
            return close(s.replace(
                rewards=jnp.zeros_like(s.rewards),
                step_count=s.step_count + jnp.ones_like(s.step_count),
            ))

        def regular_step(s):
            out = self.base_env.step(s, action, key)
            mask = out.legal_action_mask
            forced_draw = (
                ~out.terminated & ~out.truncated
                & mask[Action.KYUUSHU] & (jnp.sum(mask) == 1)
            )
            # Optional nine-terminals declaration has other legal moves and
            # must NOT end the episode unless the player chooses KYUUSHU.
            return jax.lax.cond(forced_draw, close, lambda x: x, out)

        def active_step(s):
            selected_draw = (action == Action.KYUUSHU) & s.legal_action_mask[action]
            return jax.lax.cond(selected_draw, finish_selected_draw, regular_step, s)

        # Terminal steps must not redeal or repay a terminal reward.
        return jax.lax.cond(
            state.terminated | state.truncated,
            lambda s: s.replace(rewards=jnp.zeros_like(s.rewards)),
            active_step, state,
        )
