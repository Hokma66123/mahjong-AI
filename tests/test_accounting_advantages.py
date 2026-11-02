import unittest
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from mahjong_zero import RewardLedger, decision_gae


def sample(players, rewards, values=None, terminated=None, bootstrap=None, **kwargs):
    players = np.asarray(players, dtype=int)[:, None]
    rewards = np.asarray(rewards, dtype=float)[:, None, :]
    T, _, P = rewards.shape
    values = np.zeros((T, 1)) if values is None else np.asarray(values)[:, None]
    terminated = (np.zeros((T, 1), dtype=bool) if terminated is None
                  else np.asarray(terminated, dtype=bool)[:, None])
    bootstrap = (np.zeros((1, P)) if bootstrap is None
                 else np.asarray(bootstrap)[None, :])
    return decision_gae(players, values, rewards, terminated, bootstrap, **kwargs)


class AdvantageTests(unittest.TestCase):
    def test_rewards_during_others_turns(self):
        # A acts, B acts, C wins. A must receive its -1 even at C's action.
        out = sample([0, 1, 2], [[0, 0, 0, 0], [0, 0, 0, 0], [-1, -2, 3, 0]],
                     terminated=[False, False, True])
        assert_allclose(out.targets[:, 0], [-1, -2, 3])
        assert_array_equal(out.durations[:, 0], [3, 2, 1])
        assert_allclose(out.discounts, 0)

    def test_same_seat_gae_not_next_actor(self):
        out = sample([0, 1, 0], [[1, 0], [2, 4], [3, 5]],
                     values=[10, 100, 20], terminated=[False, False, True],
                     gae_lambda=0.5)
        # A: delta0=3+20-10=13; delta2=3-20=-17 => A0=4.5
        assert_allclose(out.advantages[:, 0], [4.5, -91, -17])
        assert_allclose(out.targets[:, 0], [14.5, 9, 3])

    def test_discount_per_environment_action(self):
        out = sample([0, 1, 0], [[1, 0], [2, 0], [3, 0]],
                     values=[0, 0, 8], bootstrap=[10, 20], gamma=0.5,
                     gae_lambda=0)
        # A0: 1 + .5*2 + .5**2*8 = 4; A2: 3 + .5*10 = 8
        assert_allclose(out.targets[:, 0], [4, 5, 8])
        assert_allclose(out.discounts[:, 0], [0.25, 0.25, 0.5])

    def test_terminal_has_no_bootstrap(self):
        out = sample([0], [[7, -7]], values=[2], terminated=[True],
                     bootstrap=[999, 999])
        assert_allclose(out.advantages, [[5]])

    def test_no_cross_episode_leak(self):
        out = sample([0, 0], [[1, -1], [1000, -1000]],
                     terminated=[True, True])
        assert_allclose(out.targets[:, 0], [1, 1000])

    def test_truncation_bootstraps_final_not_reset_state(self):
        out = sample([0, 0], [[1, -1], [1000, -1000]],
                     terminated=[False, True], gamma=0.9,
                     truncated=np.array([[True], [False]]),
                     truncation_values=np.array([[[10, -10]], [[0, 0]]]))
        assert_allclose(out.targets[:, 0], [10, 1000])

    def test_truncation_requires_values(self):
        with self.assertRaisesRegex(ValueError, 'pre-reset'):
            sample([0], [[0, 0]], truncated=np.array([[True]]))

    def test_terminal_overrides_truncation(self):
        out = sample([0], [[2, -2]], terminated=[True],
                     truncated=np.array([[True]]))
        assert_allclose(out.targets, [[2]])

    def test_chunk_boundary_uses_each_seats_value(self):
        out = sample([0, 1], [[0, 0], [0, 0]], bootstrap=[3, -8], gamma=1)
        assert_allclose(out.targets[:, 0], [3, -8])

    def test_batch_independence(self):
        players = np.array([[0, 1], [1, 0]])
        rewards = np.array([[[1, 2], [30, 40]], [[3, 4], [50, 60]]])
        out = decision_gae(players, np.zeros((2, 2)), rewards,
                           np.array([[True, False], [True, True]]), np.zeros((2, 2)))
        assert_allclose(out.targets, [[1, 100], [4, 50]])

    def test_lambda_one_matches_independent_monte_carlo_oracle(self):
        rng = np.random.default_rng(15)
        for gamma in [0, 0.9, 1]:
            T, B, P = 31, 3, 4
            players = rng.integers(P, size=(T, B))
            rewards = rng.normal(size=(T, B, P))
            values = rng.normal(size=(T, B))
            bootstrap = rng.normal(size=(B, P))
            terminated = rng.random((T, B)) < 0.15
            truncated = (rng.random((T, B)) < 0.15) & ~terminated
            final_values = rng.normal(size=(T, B, P))
            out = decision_gae(players, values, rewards, terminated, bootstrap,
                               gamma=gamma, gae_lambda=1, truncated=truncated,
                               truncation_values=final_values)
            for b in range(B):
                for t in range(T):
                    p = players[t, b]
                    expected, discount = 0.0, 1.0
                    for u in range(t, T):
                        expected += discount * rewards[u, b, p]
                        discount *= gamma
                        if terminated[u, b]:
                            break
                        if truncated[u, b]:
                            expected += discount * final_values[u, b, p]
                            break
                    else:
                        expected += discount * bootstrap[b, p]
                    assert_allclose(out.targets[t, b], expected, atol=1e-12)

    def test_invalid_inputs(self):
        for kwargs in [dict(gamma=-1), dict(gae_lambda=float('nan'))]:
            with self.assertRaises(ValueError):
                sample([0], [[0, 0]], **kwargs)
        with self.assertRaises(ValueError):
            sample([2], [[0, 0]])
        with self.assertRaises(ValueError):
            sample([0], [[float('nan'), 0]])
        with self.assertRaises(ValueError):
            decision_gae(np.array([[0.5]]), [[0]], [[[0, 0]]],
                         np.array([[False]]), [[0, 0]])


class LedgerTests(unittest.TestCase):
    def test_all_seats_terminal_reward_and_reset(self):
        ledger = RewardLedger(1, 4)
        self.assertEqual(ledger.append([[1, 2, 3, 4]], [False]), [])
        result, = ledger.append([[-2, 4, 0, 5]], [True])
        assert_allclose(result.returns, [-1, 6, 3, 9])
        self.assertEqual(result.length, 2)
        self.assertTrue(result.terminated)
        assert_allclose(ledger.returns, 0)
        ledger.append([[100, 0, 0, 0]], [False])
        assert_allclose(result.returns, [-1, 6, 3, 9])  # no shared storage

    def test_chunk_boundary_does_not_flush_and_restore(self):
        ledger = RewardLedger(2, 2)
        ledger.append([[1, -1], [2, -2]], [False, True])
        restored = RewardLedger(2, 2)
        restored.load_state_dict(ledger.state_dict())
        results = restored.append([[3, -3], [4, -4]], [True, False])
        assert_allclose(results[0].returns, [4, -4])
        self.assertEqual(results[0].length, 2)
        assert_array_equal(restored.completed, [1, 1])

    def test_truncated_episode_flushes(self):
        ledger = RewardLedger(1, 2)
        result, = ledger.append([[5, -5]], [False], [True])
        self.assertTrue(result.truncated)
        self.assertFalse(result.terminated)
        assert_allclose(result.returns, [5, -5])

    def test_reject_bad_flags_without_mutation(self):
        ledger = RewardLedger(1, 2)
        with self.assertRaises(ValueError):
            ledger.append([[1, 2]], [1])
        assert_allclose(ledger.returns, 0)


if __name__ == '__main__':
    unittest.main()
