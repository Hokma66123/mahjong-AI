import os
import unittest
import numpy as np
from mahjong_zero.cohort_returns import complete_cohort_reference, validate_complete_cohort

FIELDS=('advantages','targets','interval_rewards','discounts','durations')


def fixture():
    valid=np.arange(6)[:,None] < np.array([2,4,6])
    players=np.full((6,3),-999,dtype=np.int32)
    values=np.full((6,3),np.nan)
    rewards=np.full((6,3,4),np.nan)
    terminal=np.ones((6,3),dtype=bool)  # deliberate garbage on padding
    for b,n in enumerate((2,4,6)):
        players[:n,b]=np.arange(n)%4
        values[:n,b]=np.arange(n)*.2
        rewards[:n,b]=0
        rewards[n-1,b]=[-8,8,0,0]
        terminal[:n,b]=False;terminal[n-1,b]=True
    return players,values,rewards,terminal,valid


class CohortReferenceTests(unittest.TestCase):
    def test_compact_oracle_and_zero_padding(self):
        args=fixture(); out=complete_cohort_reference(*args,gae_lambda=1)
        for field in FIELDS:
            self.assertTrue(np.all(np.asarray(getattr(out,field))[~args[-1]]==0))
        self.assertEqual(out.targets[0,0],-8)
        self.assertEqual(out.targets[1,0],8)
        self.assertEqual(out.durations[0,0],2)

    def test_reject_hole_empty_and_wrong_boundary(self):
        for case in ('hole','empty','early_terminal','no_terminal','bad_actor','nan_active'):
            args=list(fixture())
            if case=='hole':args[-1][0,0]=False
            if case=='empty':args[-1][:,0]=False
            if case=='early_terminal':args[3][0,0]=True
            if case=='no_terminal':args[3][1,0]=False
            if case=='bad_actor':args[0][0,0]=4
            if case=='nan_active':args[1][0,0]=np.nan
            with self.subTest(case=case), self.assertRaises(ValueError):validate_complete_cohort(*args)

    def test_padding_content_does_not_change_oracle(self):
        args=fixture(); old=complete_cohort_reference(*args)
        args[0][~args[-1]]=99;args[1][~args[-1]]=1e30;args[2][~args[-1]]=1e30
        new=complete_cohort_reference(*args)
        for name in FIELDS:np.testing.assert_array_equal(getattr(old,name),getattr(new,name))


@unittest.skipUnless(os.environ.get('MAHJONG_RUN_PADDING_TESTS')=='1', 'opt-in: JAX allocated compute')
class CohortDeviceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax
        from mahjong_zero.jax_advantages import decision_gae_jax
        cls.jax=jax
        cls.fn=staticmethod(jax.jit(decision_gae_jax))
        print('Padding devices:',jax.devices(),flush=True)

    def compare(self,args,gamma,lam):
        p,v,r,t,valid=args
        expected=complete_cohort_reference(*args,gamma=gamma,gae_lambda=lam)
        actual=self.fn(p,v,r,t,np.zeros((p.shape[1],4)),valid_steps=valid,gamma=gamma,gae_lambda=lam)
        for name in FIELDS:
            a=np.asarray(getattr(actual,name));e=getattr(expected,name)
            np.testing.assert_allclose(a,e,rtol=2e-5,atol=2e-5)
            self.assertTrue(np.isfinite(a).all())
            np.testing.assert_array_equal(a[~valid],0)

    def test_asynchronous_ends_with_poison_padding(self):
        for gamma in (0.,.9,1.):
            for lam in (0.,.95,1.):self.compare(fixture(),gamma,lam)

    def test_randomized_lengths_same_seat_and_payments(self):
        rng=np.random.default_rng(7521)
        for k in range(12):
            T,B=19,4
            lengths=rng.integers(1,T+1,size=B)
            valid=np.arange(T)[:,None]<lengths
            p=rng.integers(0,4,size=(T,B),dtype=np.int32)
            v=rng.normal(size=(T,B));r=rng.normal(size=(T,B,4))
            t=np.zeros((T,B),dtype=bool);t[lengths-1,np.arange(B)]=True
            p[~valid]=-99;v[~valid]=np.nan;r[~valid]=np.nan;t[~valid]=True
            self.compare((p,v,r,t,valid),.9 if k%2 else 1.,.95)
        print('PADDING_EQUIVALENCE_OK: 9 fixed + 12 randomized cases',flush=True)
