import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('artifact_checker', Path(__file__).parents[1] / 'scripts/check_bc_artifacts.py')
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


class ArtifactCheckerTests(unittest.TestCase):
    def fixture(self):
        rows = [dict(seed=0, wall_sha256='a'*64, step=t, player=t,
                     action=1, legal_actions=[1], behavior_probability=1.0,
                     rewards_points=[0, 0, 0, 0], scores_points=[25000]*4,
                     kyotaku=0, terminated=(t==3), truncated=False) for t in range(4)]
        summary = dict(status='PASS', checkpoint_sha256=checker.EXPECTED_BC,
                       versions=dict(jax='0.6.2', mahjax='0.1.6'), acting_seats=[0,1,2,3],
                       max_abs_errors={k:0 for k in ('planes','scalars','logits','probabilities')},
                       checked_decisions=4, hands=[dict(seed=0,wall_sha256='a'*64,steps=4,
                       returns_points=[0]*4,unclaimed_sticks=0)])
        return rows, summary

    def run_fixture(self, rows, summary):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'summary.json').write_text(json.dumps(summary), encoding='utf-8')
            (root/'hand-0.jsonl').write_text('\n'.join(map(json.dumps, rows)), encoding='utf-8')
            return checker.check_directory(root, expected_hands=1)

    def test_valid_zero_payoff(self):
        self.assertEqual(self.run_fixture(*self.fixture())['checked_decisions'], 4)

    def test_valid_unclaimed_deposit(self):
        rows, summary = self.fixture()
        rows[-1].update(rewards_points=[-1000,0,0,0],scores_points=[24000,25000,25000,25000],kyotaku=1)
        summary['hands'][0].update(returns_points=[-1000,0,0,0],unclaimed_sticks=1)
        self.assertEqual(self.run_fixture(rows,summary)['hands'][0]['nonzero_reward_events'],1)

    def test_reject_corruptions(self):
        changes = [dict(action=87),dict(action=2),dict(behavior_probability=0),
                   dict(behavior_probability=float('nan')),dict(step=8),
                   dict(rewards_points=[1000,0,0,0]),dict(kyotaku=1),
                   dict(terminated=True),dict(truncated=True),dict(player=True)]
        for change in changes:
            with self.subTest(change=change):
                rows, summary = self.fixture()
                rows[0].update(change)
                with self.assertRaises(ValueError):
                    self.run_fixture(rows,summary)

    def test_reject_summary_mismatch(self):
        for field,value in [('steps',5),('returns_points',[1,0,0,0]),('unclaimed_sticks',1)]:
            with self.subTest(field=field):
                rows,summary=self.fixture()
                summary['hands'][0][field]=value
                with self.assertRaises(ValueError):
                    self.run_fixture(rows,summary)

    def test_reject_missing_terminal(self):
        rows,summary=self.fixture()
        rows[-1]['terminated']=False
        with self.assertRaises(ValueError):
            self.run_fixture(rows,summary)

    def test_reject_forged_seat_coverage(self):
        rows,summary=self.fixture()
        for row in rows:
            row['player']=0
        with self.assertRaises(ValueError):
            self.run_fixture(rows,summary)
