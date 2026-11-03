"""Opt-in GPU/CPU JAX equivalence checks, without Mahjong compilation."""
import os
import unittest
import numpy as np
from mahjong_zero.advantages import decision_gae


@unittest.skipUnless(os.environ.get('MAHJONG_RUN_JAX_TESTS') == '1',
                     'opt-in: requires JAX and compute resources')
class JaxAdvantageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax
        from mahjong_zero.jax_advantages import decision_gae_jax
        cls.jax = jax
        cls.calculate = staticmethod(jax.jit(decision_gae_jax))
        print('GAE devices:', jax.devices(), flush=True)

    def compare(self, players, values, rewards, ended, bootstrap, **kwargs):
        expected = decision_gae(players, values, rewards, ended, bootstrap, **kwargs)
        actual = self.jax.device_get(self.calculate(
            players, values, rewards, ended, bootstrap, **kwargs))
        for field in ['advantages','targets','interval_rewards','discounts','durations']:
            np.testing.assert_allclose(getattr(actual,field), getattr(expected,field),
                                       rtol=2e-5, atol=2e-5, err_msg=field)
        return actual

    def test_hand_calculation_and_terminal_override(self):
        out = self.compare(np.array([[0],[1],[0]],dtype=np.int32),
                           np.array([[10],[100],[20]],dtype=np.float32),
                           np.array([[[1,0]],[[2,4]],[[3,5]]],dtype=np.float32),
                           np.array([[False],[False],[True]]), np.array([[999,999]]),
                           gae_lambda=0.5,
                           truncated=np.array([[False],[False],[True]]),
                           truncation_values=np.full((3,1,2),999.))
        np.testing.assert_allclose(out.advantages[:,0], [4.5,-91,-17])

    def test_randomized_batches_and_boundaries(self):
        rng = np.random.default_rng(818)
        count = 0
        for gamma in [0., 0.9, 1.]:
            for lam in [0., 0.5, 1.]:
                for T,B,P in [(1,1,4),(37,3,4),(23,2,2)]:
                    players = rng.integers(P,size=(T,B),dtype=np.int32)
                    values = rng.normal(size=(T,B)).astype(np.float32)
                    rewards = rng.normal(size=(T,B,P)).astype(np.float32)
                    terminal = rng.random((T,B)) < .2
                    cut = rng.random((T,B)) < .15
                    bootstrap = rng.normal(size=(B,P)).astype(np.float32)
                    final = rng.normal(size=(T,B,P)).astype(np.float32)
                    self.compare(players,values,rewards,terminal,bootstrap,
                                 gamma=gamma,gae_lambda=lam,
                                 truncated=cut,truncation_values=final)
                    count += 1
        print(f'GAE_EQUIVALENCE_OK: {count} randomized cases',flush=True)

    def test_chunk_bootstrap_and_zero_cross_episode_leak(self):
        players = np.array([[0],[0]],dtype=np.int32)
        out = self.compare(players,np.zeros((2,1)),np.array([[[1,0]],[[1000,0]]]),
                           np.array([[True],[False]]),np.array([[7,-7]]))
        np.testing.assert_allclose(out.targets[:,0],[1,1007])


if __name__ == '__main__':
    unittest.main()
