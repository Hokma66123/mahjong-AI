import unittest
from types import SimpleNamespace
import numpy as np
from numpy.testing import assert_array_equal
from mahjong_zero.kyoku import SingleKyokuAudit


class SingleKyokuTests(unittest.TestCase):
    def setUp(self):
        self.audit = SingleKyokuAudit([250] * 4)

    def deposit(self):
        self.audit.append([-10, 0, 0, 0], [240, 250, 250, 250], 1, terminated=False)

    def test_draw_no_refund(self):
        self.deposit()
        result = self.audit.append([30, -10, -10, -10], [270, 240, 240, 240],
                                   1, terminated=True)
        assert_array_equal(result.returns_points, [2000, -1000, -1000, -1000])
        self.assertEqual(result.unclaimed_sticks, 1)
        self.assertEqual(result.steps, 2)

    def test_ron_winner_gets_pot(self):
        self.deposit()
        result = self.audit.append([-80, 90, 0, 0], [160, 340, 250, 250],
                                   0, terminated=True)
        assert_array_equal(result.returns_points, [-9000, 9000, 0, 0])

    def test_tsumo_riichi_winner_recovers_own_stick(self):
        self.deposit()
        result = self.audit.append([70, -20, -20, -20], [310, 230, 230, 230],
                                   0, terminated=True)
        assert_array_equal(result.returns_points, [6000, -2000, -2000, -2000])

    def test_two_winners_settle_sequentially(self):
        self.deposit()
        self.audit.append([-80, 90, 0, 0], [160, 340, 250, 250], 0, terminated=False)
        result = self.audit.append([-40, 0, 40, 0], [120, 340, 290, 250], 0, terminated=True)
        assert_array_equal(result.returns_points, [-13000, 9000, 4000, 0])

    def test_abortive_draw_retains_accepted_deposits(self):
        self.deposit()
        result = self.audit.append([0]*4, [240, 250, 250, 250], 1, terminated=True)
        assert_array_equal(result.returns_points, [-1000, 0, 0, 0])

    def test_triple_ron_rollback_restores_pot_not_deposit_to_player(self):
        # Seat 3 deposits 1000; two nondealers provisionally win mangan.
        self.audit.append([0, 0, 0, -10], [250,250,250,240], 1, terminated=False)
        self.audit.append([90, 0, 0, -80], [340,250,250,160], 0, terminated=False)
        self.audit.append([0, 80, 0, -80], [340,330,250,80], 0, terminated=False)
        # Third ron cancels prior wins and returns the pot to the table.
        result = self.audit.append([-90,-80,0,160], [250,250,250,240], 1,
                                   terminated=True)
        assert_array_equal(result.returns_points, [0,0,0,-1000])
        self.assertEqual(result.unclaimed_sticks, 1)

    def test_four_riichi_draw(self):
        result = self.audit.append([-10]*4, [240]*4, 4, terminated=True)
        assert_array_equal(result.returns_points, [-1000]*4)

    def test_missing_deposit_fails_without_mutation(self):
        with self.assertRaisesRegex(ValueError, 'delta mismatch'):
            self.audit.append([0]*4, [240, 250, 250, 250], 1, terminated=False)
        self.assertEqual(self.audit.steps, 0)
        assert_array_equal(self.audit.returns, 0)

    def test_bad_pot_conservation(self):
        with self.assertRaisesRegex(ValueError, 'not conserved'):
            self.audit.append([-10, 0, 0, 0], [240, 250, 250, 250], 0, terminated=False)

    def test_no_append_after_terminal(self):
        self.audit.append([0]*4, [250]*4, 0, terminated=True)
        with self.assertRaisesRegex(ValueError, 'already ended'):
            self.audit.append([0]*4, [250]*4, 0, terminated=True)

    def test_reject_truncation(self):
        with self.assertRaisesRegex(ValueError, 'truncation'):
            self.audit.append([0]*4, [250]*4, 0, terminated=False, truncated=True)

    def test_state_adapter_and_step_continuity(self):
        def state(step, scores, reward, done=False):
            return SimpleNamespace(
                step_count=step, terminated=done, truncated=False,
                rewards=np.array(reward), round_state=SimpleNamespace(
                    score=np.array(scores), kyotaku=0, honba=0))
        fresh = state(0, [250]*4, [0]*4)
        audit = SingleKyokuAudit.from_state(fresh)
        with self.assertRaisesRegex(ValueError, 'missing/duplicate'):
            audit.append_state(state(2, [250]*4, [0]*4))
        audit.append_state(state(1, [250]*4, [0]*4))
        with self.assertRaisesRegex(ValueError, 'missing/duplicate'):
            audit.append_state(fresh)
        result = audit.append_state(state(2, [330,170,250,250], [80,-80,0,0], True))
        assert_array_equal(result.returns_points, [8000,-8000,0,0])

    def test_state_adapter_rejects_nonfresh_start(self):
        base = dict(step_count=0, terminated=False, truncated=False,
                    round_state=SimpleNamespace(score=np.array([250]*4), kyotaku=0, honba=0))
        for updates in [dict(step_count=1), dict(terminated=True), dict(truncated=True),
                        dict(round_state=SimpleNamespace(score=np.array([250]*4), kyotaku=0, honba=1))]:
            with self.assertRaises(ValueError):
                SingleKyokuAudit.from_state(SimpleNamespace(**{**base, **updates}))

    def test_reject_invalid_inputs(self):
        for scores, pot in [([250]*3, 0), ([250,250,250,251],0), ([250]*4,1)]:
            with self.assertRaises(ValueError):
                SingleKyokuAudit(scores,pot)
        for pot in [-1, 0.5]:
            with self.assertRaises(ValueError):
                self.audit.append([0]*4,[250]*4,pot,terminated=False)
        with self.assertRaises(ValueError):
            self.audit.append([np.nan]*4,[250]*4,0,terminated=False)


if __name__ == '__main__':
    unittest.main()
