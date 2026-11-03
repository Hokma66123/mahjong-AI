"""Opt-in tests against MahJax 773e9ef; synthetic fixtures are labelled.

Run on an allocated GPU node (or explicitly choose CPU):
  MAHJONG_RUN_INTEGRATION=1 python -m unittest discover -s tests -p 'test_mahjax_integration.py' -v
"""
import os
import unittest
import numpy as np
from mahjong_zero.kyoku import SingleKyokuAudit, make_single_kyoku_env


@unittest.skipUnless(os.environ.get('MAHJONG_RUN_INTEGRATION') == '1',
                     'opt-in: requires MahJax/JAX and compute resources')
class MahJaxIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax
        import jax.numpy as jnp
        import mahjax.red_mahjong.env as implementation
        cls.jax, cls.jnp, cls.impl = jax, jnp, implementation
        cls.env = make_single_kyoku_env(adapt_special_draws=False)
        cls.isolated_env = make_single_kyoku_env()
        print('Integration devices:', jax.devices(), flush=True)

    def test_controlled_riichi_and_exhaustive_draw(self):
        # Deliberately constructed rule-function fixture, NOT a legal replay.
        # It isolates payment and settlement behavior from random policies.
        jnp, impl = self.jnp, self.impl
        state = self.env.init(self.jax.random.PRNGKey(12))
        audit = SingleKyokuAudit.from_state(state)
        state = impl._replace_state(
            state, last_player=jnp.int8(0),
            riichi_declared=jnp.array([True, False, False, False]),
        )
        state = impl._accept_riichi(state)
        np.testing.assert_array_equal(state.rewards, [-10, 0, 0, 0])
        audit.append(state.rewards, state.round_state.score, state.round_state.kyotaku,
                     terminated=False)
        waits = jnp.zeros((4, 34), dtype=bool).at[0, 0].set(True)
        state = impl._replace_state(state, can_win=waits,
                                    has_nagashi_mangan=jnp.zeros(4, dtype=bool))
        state = impl._abortive_draw_normal(state)
        result = audit.append(state.rewards, state.round_state.score,
                              state.round_state.kyotaku, terminated=True)
        np.testing.assert_array_equal(result.returns_points, [2000,-1000,-1000,-1000])
        self.assertEqual(result.unclaimed_sticks, 1)

    def _settlement_fixture(self, winners, *, tsumo=False):
        """Synthetic legal masks/cached yaku, NOT a tile-valid game replay.

        Exercise public env.step settlement with an accepted 1000-point deposit
        by seat 3. All winners are nondealer, 5 han / 30 fu (mangan).
        """
        from mahjax.red_mahjong.action import Action
        jnp, impl = self.jnp, self.impl
        state = self.env.init(self.jax.random.PRNGKey(25))
        audit = SingleKyokuAudit.from_state(state)
        state = impl._replace_state(
            state, last_player=jnp.int8(3),
            riichi_declared=jnp.array([False, False, False, True]),
        )
        state = impl._accept_riichi(state)
        audit.append(state.rewards, state.round_state.score,
                     state.round_state.kyotaku, terminated=False)
        mask = jnp.zeros_like(state.players.legal_action_mask)
        for seat in winners:
            mask = mask.at[seat, Action.TSUMO if tsumo else Action.RON].set(True)
        # Never narrow a state field: lax.switch traces every action branch,
        # including redeal, even when the selected action is RON or TSUMO.
        original_signature = [
            (x.shape, x.dtype) for x in self.jax.tree.leaves(state)
        ]
        state = impl._replace_state(
            state, current_player=jnp.int8(winners[0]), last_player=jnp.int8(3),
            dealer=jnp.int8(3), legal_action_mask=mask,
            fan=state.players.fan.at[:, 0].set(5),
            fu=state.players.fu.at[:, 0].set(30),
            ippatsu=jnp.zeros(4, dtype=bool), double_riichi=jnp.zeros(4, dtype=bool),
            next_deck_ix=jnp.full_like(state.round_state.next_deck_ix, 60), is_haitei=jnp.bool_(False),
            can_after_kan=jnp.bool_(False), kan_declared=jnp.bool_(False),
            draw_next=jnp.bool_(False),
        )
        self.assertEqual(
            original_signature,
            [(x.shape, x.dtype) for x in self.jax.tree.leaves(state)],
            "Synthetic fixture changed state shapes/dtypes",
        )
        return state, audit

    def _book_step(self, audit, state):
        # Fixture deposit used an internal function, so step_count is offset.
        return audit.append(state.rewards, state.round_state.score,
                            state.round_state.kyotaku,
                            terminated=bool(state.terminated),
                            truncated=bool(state.truncated))

    def test_controlled_ron_settlement(self):
        from mahjax.red_mahjong.action import Action
        state, audit = self._settlement_fixture([0])
        state = self.env.step(state, self.jnp.int8(Action.RON), self.jax.random.PRNGKey(30))
        result = self._book_step(audit, state)
        self.assertIsNotNone(result)
        np.testing.assert_array_equal(result.returns_points, [9000, 0, 0, -9000])
        self.assertEqual(result.unclaimed_sticks, 0)

    def test_controlled_tsumo_settlement(self):
        from mahjax.red_mahjong.action import Action
        state, audit = self._settlement_fixture([0], tsumo=True)
        state = self.env.step(state, self.jnp.int8(Action.TSUMO), self.jax.random.PRNGKey(31))
        result = self._book_step(audit, state)
        self.assertIsNotNone(result)
        np.testing.assert_array_equal(result.returns_points, [9000, -2000, -2000, -5000])
        self.assertEqual(result.unclaimed_sticks, 0)

    def test_controlled_double_ron_settlement(self):
        from mahjax.red_mahjong.action import Action
        state, audit = self._settlement_fixture([0, 1])
        for index in range(2):
            state = self.env.step(state, self.jnp.int8(Action.RON),
                                  self.jax.random.PRNGKey(32 + index))
            result = self._book_step(audit, state)
            if index == 0:
                self.assertIsNone(result)
                self.assertEqual(int(state.current_player), 1)
        self.assertIsNotNone(result)
        np.testing.assert_array_equal(result.returns_points, [9000, 8000, 0, -17000])
        self.assertEqual(result.unclaimed_sticks, 0)

    def test_controlled_triple_ron_rollback(self):
        from mahjax.red_mahjong.action import Action
        state, audit = self._settlement_fixture([0, 1, 2])
        for index in range(3):
            state = self.env.step(state, self.jnp.int8(Action.RON),
                                  self.jax.random.PRNGKey(40 + index))
            result = self._book_step(audit, state)
        # Upstream routes the abort through KYUUSHU; it is not yet an episode
        # terminal. Do not mislabel this check as completed independent kyoku.
        self.assertIsNone(result)
        np.testing.assert_array_equal(audit.returns, [0, 0, 0, -1000])
        self.assertEqual(int(state.round_state.kyotaku), 1)
        self.assertFalse(bool(state.players.has_won.any()))
        self.assertTrue(bool(state.legal_action_mask[Action.KYUUSHU]))
        print('TRIPLE_RON_ROLLBACK_OK: special-draw episode boundary still requires adapter',
              flush=True)

    def test_adapter_selected_kyuushu_preserves_state(self):
        from mahjax.red_mahjong.action import Action
        state, _ = self._settlement_fixture([0])
        mask = self.jnp.zeros_like(state.players.legal_action_mask)
        mask = mask.at[0, Action.KYUUSHU].set(True).at[0, 0].set(True)
        state = self.impl._replace_state(state, legal_action_mask=mask)
        # This is an event-level fixture; the tiles need not form nine terminals.
        out = self.jax.jit(self.isolated_env.step)(
            state, self.jnp.int8(Action.KYUUSHU), self.jax.random.PRNGKey(50))
        self.assertTrue(bool(out.terminated))
        self.assertTrue(bool(out.round_state.terminated_round))
        self.assertEqual(int(out.step_count), int(state.step_count) + 1)
        for field in ['deck', 'score', 'honba', 'kyotaku']:
            np.testing.assert_array_equal(getattr(out.round_state, field),
                                          getattr(state.round_state, field))
        np.testing.assert_array_equal(out.rewards, 0)
        # A repeated terminal call must not pay again or change the board.
        again = self.isolated_env.step(out, self.jnp.int8(Action.KYUUSHU),
                                       self.jax.random.PRNGKey(51))
        self.assertEqual(int(again.step_count), int(out.step_count))
        np.testing.assert_array_equal(again.round_state.deck, out.round_state.deck)
        np.testing.assert_array_equal(again.rewards, 0)

    def test_adapter_closes_triple_ron_with_rollback_reward(self):
        from mahjax.red_mahjong.action import Action
        state, audit = self._settlement_fixture([0, 1, 2])
        deck = np.asarray(state.round_state.deck).copy()
        step = self.jax.jit(self.isolated_env.step)
        for index in range(3):
            state = step(state, self.jnp.int8(Action.RON), self.jax.random.PRNGKey(60+index))
            result = self._book_step(audit, state)
            if index < 2:
                self.assertIsNone(result)
        self.assertIsNotNone(result)
        np.testing.assert_array_equal(result.returns_points, [0, 0, 0, -1000])
        # Undo two 8000-point payments. The winner also returns the 1000
        # pot to the TABLE, not to the discarder: reward sum is -10 units.
        np.testing.assert_array_equal(state.rewards, [-90, -80, 0, 160])
        np.testing.assert_array_equal(state.round_state.deck, deck)
        self.assertEqual(result.unclaimed_sticks, 1)

    def test_adapter_matches_base_on_normal_ron(self):
        from mahjax.red_mahjong.action import Action
        state, _ = self._settlement_fixture([0])
        action, key = self.jnp.int8(Action.RON), self.jax.random.PRNGKey(70)
        base = self.env.step(state, action, key)
        adapted = self.jax.jit(self.isolated_env.step)(state, action, key)
        for a, b in zip(self.jax.tree.leaves(base), self.jax.tree.leaves(adapted)):
            np.testing.assert_array_equal(a, b)

    def test_real_single_kyoku_rollouts(self):
        jax, jnp = self.jax, self.jnp
        # Independent episodes, strict stepwise reward audit, before reset.
        @jax.jit
        def step(state, key):
            ak, ek = jax.random.split(key)
            action = jax.random.categorical(
                ak, jnp.where(state.legal_action_mask, 0., -jnp.inf)
            ).astype(jnp.int32)
            legal = state.legal_action_mask[action]
            return self.isolated_env.step(state, action, ek), legal

        for seed in range(4):
            key = jax.random.PRNGKey(seed)
            key, ik = jax.random.split(key)
            state = self.env.init(ik)
            audit = SingleKyokuAudit.from_state(state)
            result = None
            for _ in range(3000):
                key, sk = jax.random.split(key)
                state, legal = step(state, sk)
                self.assertTrue(bool(legal))
                result = audit.append_state(state)
                if result is not None:
                    break
            self.assertIsNotNone(result, f'seed {seed}: exceeded step budget')
            print(f'seed={seed} steps={result.steps} '
                  f'returns={result.returns_points.tolist()} '
                  f'pot={result.unclaimed_sticks}', flush=True)


if __name__ == '__main__':
    unittest.main()
