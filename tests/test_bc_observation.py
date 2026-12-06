"""CPU view checks + opt-in real JIT/vmap feature semantics tests."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from mahjong_zero.bc_observation import legacy_encoder_view, current_hand_shanten


class BCObservationViewTests(unittest.TestCase):
    def test_view_preserves_state_and_other_fields(self):
        original = SimpleNamespace(round_state=SimpleNamespace(score=[250]*4),
                                   current_player=2, players=object())
        view = legacy_encoder_view(original, shanten=1)
        self.assertEqual(view.round_state.shanten_current_player, 1)
        self.assertIs(view.players, original.players)
        self.assertIs(view.round_state.score, original.round_state.score)
        self.assertEqual(view.current_player, 2)
        self.assertFalse(hasattr(original.round_state, 'shanten_current_player'))
        with self.assertRaises(AttributeError):
            _ = view.round_state.nonexistent_other_field

    def test_explicit_value_not_replaced_by_constant(self):
        state = SimpleNamespace(round_state=object())
        for x in (-1, 0, 1, 6):
            self.assertEqual(legacy_encoder_view(state, shanten=x).round_state.shanten_current_player, x)

    def test_derived_value_is_requested_fresh(self):
        state = SimpleNamespace(round_state=object())
        with patch('mahjong_zero.bc_observation.current_hand_shanten', side_effect=[0, 1]) as fn:
            self.assertEqual(legacy_encoder_view(state).round_state.shanten_current_player, 0)
            self.assertEqual(legacy_encoder_view(state).round_state.shanten_current_player, 1)
            self.assertEqual(fn.call_count, 2)


@unittest.skipUnless(os.environ.get('MAHJONG_RUN_BC_OBS_TESTS') == '1',
                     'opt-in: requires MahJax/JAX allocated compute')
class BCObservationDeviceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax
        import jax.numpy as jnp
        from mahjong_zero.kyoku import make_single_kyoku_env
        from mahjong_zero.bc_observation import make_bc_encoder
        cls.jax, cls.jnp = jax, jnp
        cls.env = make_single_kyoku_env()
        cls.state = jax.jit(cls.env.init)(jax.random.PRNGKey(902))
        # Factory loads module-level JAX arrays BEFORE a trace exists.
        encode = make_bc_encoder()
        from mahjong_zero.vendor.tanyaodojo.obs_v2 import DORA_NEXT
        if isinstance(DORA_NEXT, jax.core.Tracer):
            raise AssertionError('module constant escaped JIT tracing')
        cls.encode = staticmethod(jax.jit(encode))
        # Catch future global tracer escapes on the FIRST compilation.
        with jax.checking_leaks():
            first = cls.encode(cls.state)
            jax.block_until_ready(first)
        print('BC observation devices:', jax.devices(), flush=True)

    def fixture_hands(self):
        # 112233m445566p77s complete; removing one 7s gives tenpai.
        complete = np.zeros(34, dtype=np.int8)
        complete[[0,1,2,12,13,14,24]] = 2
        tenpai = complete.copy(); tenpai[24] = 1
        # Five pairs + three isolated honors: chiitoitsu is one-shanten;
        # no standard-hand tenpai or kokushi tenpai is possible.
        one = np.zeros(34, dtype=np.int8)
        one[[0,1,11,12,22]] = 2
        one[[27,28,29]] = 1
        # Concealed 111222333m5p, with one open meld: tanki tenpai.
        opened = np.zeros(34, dtype=np.int8)
        opened[[0,1,2]] = 3; opened[13] = 1
        return np.stack([complete,tenpai,one,opened])

    def test_known_hands_seats_jit_and_vmap(self):
        hands = self.jnp.asarray(self.fixture_hands())
        state = self.state.replace(players=self.state.players.replace(hand=hands))
        def get(seat):
            return current_hand_shanten(state.replace(current_player=seat))
        values = np.asarray(self.jax.jit(self.jax.vmap(get))(self.jnp.arange(4)))
        np.testing.assert_array_equal(values, [-1,0,1,0])
        # These are hand-calculation fixtures, NOT playable full environment states.
        print('BC_SHANTEN_ORACLE_OK: [-1, 0, 1, 0]', flush=True)

    def test_feature_slot_native_reference_and_hidden_hand(self):
        from mahjax.red_mahjong.observation import _observe_dict
        from mahjong_zero.vendor.tanyaodojo.obs_v2 import observe_v2
        state = self.state
        obs = self.encode(state)
        native = self.jax.jit(_observe_dict)(state)
        shanten = native['shanten_count']
        self.assertEqual(obs['planes'].shape, (34,36))
        self.assertEqual(obs['scalars'].shape, (32,))
        np.testing.assert_allclose(obs['scalars'][8], shanten/6.0, atol=1e-7)
        # Upstream encoder with an independently obtained native feature.
        reference = self.jax.jit(lambda s, v: observe_v2(legacy_encoder_view(s, shanten=v)))(state, shanten)
        for name in ('planes','scalars'):
            np.testing.assert_allclose(obs[name], reference[name], rtol=1e-5, atol=1e-5)
        # Mutate only an opponent's concealed count array. Narrow feature-level
        # perturbation test, not a physically valid redeal / full secrecy proof.
        other = (int(state.current_player)+1)%4
        changed = state.replace(players=state.players.replace(hand=state.players.hand.at[other].set(0)))
        again = self.encode(changed)
        for name in ('planes','scalars'):
            np.testing.assert_array_equal(obs[name], again[name])

    def test_each_seat_and_fresh_hand_changes(self):
        hands = self.jnp.asarray(self.fixture_hands())
        state = self.state.replace(players=self.state.players.replace(hand=hands))
        values = []
        for seat, expected in enumerate((-1,0,1,0)):
            s = state.replace(current_player=self.jnp.asarray(seat,dtype=state.current_player.dtype))
            obs = self.encode(s)
            np.testing.assert_allclose(obs['scalars'][8], expected/6.0, atol=1e-7)
            values.append(float(obs['scalars'][8]))
        self.assertNotEqual(values[1],values[2])
