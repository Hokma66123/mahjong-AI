"""Single-kyoku point accounting; NumPy reference, not a JIT collector."""
from dataclasses import dataclass
import numpy as np

MAHJAX_POINTS_PER_UNIT = 100


def make_single_kyoku_env(*, adapt_special_draws=True):
    """Lazy import keeps CPU unit tests independent of MahJax/JAX.

    Use env.init for each independent episode. Do not apply a match-final
    settlement or refund unclaimed sticks. Audit BEFORE any auto-reset wrapper.
    """
    import mahjax
    env = mahjax.make("red_mahjong", round_mode="single",
                      observe_type="dict", order_points=[0, 0, 0, 0])
    if adapt_special_draws:
        from .single_kyoku_env import SingleKyokuEnv
        return SingleKyokuEnv(env)
    return env


def _points(values, name):
    x = np.asarray(values, dtype=np.float64)
    if x.shape != (4,) or not np.isfinite(x).all():
        raise ValueError(f"{name} must contain four finite values")
    points = x * MAHJAX_POINTS_PER_UNIT
    if not np.allclose(points, np.round(points), rtol=0, atol=1e-6):
        raise ValueError(f"{name} must represent whole points")
    return np.round(points).astype(np.int64)


def _sticks(value):
    x = np.asarray(value)
    if x.shape != () or x.dtype.kind not in 'iu' or int(x) < 0:
        raise ValueError("kyotaku must be a nonnegative integer scalar")
    return int(x)


@dataclass(frozen=True)
class KyokuResult:
    returns_points: np.ndarray
    final_scores_points: np.ndarray
    unclaimed_sticks: int
    steps: int


class SingleKyokuAudit:
    """Audit ONE table. All score/reward inputs use MahJax hundred-point units.

    Raw rewards are converted to points, not shaped, centered or normalized.
    Validate every transition, not only terminal totals. This catches dropped
    riichi deposits and premature resets. Raises before changing audit state.
    No truncation bootstrap or illegal-action penalties are accepted here.
    """
    def __init__(self, initial_scores, initial_kyotaku=0):
        scores = _points(initial_scores, 'initial_scores')
        sticks = _sticks(initial_kyotaku)
        if sticks != 0 or not np.all(scores == scores[0]):
            raise ValueError("independent kyoku requires equal scores and zero initial pot")
        self.initial_scores = scores.copy()
        self.scores = scores.copy()
        self.returns = np.zeros(4, dtype=np.int64)
        self.steps = 0
        self.closed = False

    @classmethod
    def from_state(cls, state):
        if bool(state.terminated) or bool(state.truncated):
            raise ValueError("start from a fresh, nonterminal state")
        if int(state.step_count) != 0 or int(state.round_state.honba) != 0:
            raise ValueError("start from env.init with zero honba")
        return cls(state.round_state.score, state.round_state.kyotaku)

    def append(self, rewards, scores, kyotaku, *, terminated, truncated=False):
        if self.closed:
            raise ValueError("episode already ended; construct a new audit after reset")
        if not isinstance(terminated, (bool, np.bool_)) or not isinstance(truncated, (bool, np.bool_)):
            raise ValueError("end flags must be boolean scalars")
        if truncated:
            raise ValueError("truncation is not a completed single-kyoku result")
        r = _points(rewards, 'rewards')
        s = _points(scores, 'scores')
        k = _sticks(kyotaku)
        total = self.returns + r
        if not np.array_equal(r, s - self.scores):
            raise ValueError("reward/score delta mismatch: dropped reward, illegal action or reset")
        if int((s - self.initial_scores).sum()) + 1000 * k != 0:
            raise ValueError("player points plus table pot are not conserved")
        if not np.array_equal(total, s - self.initial_scores):
            raise ValueError("cumulative rewards differ from score changes")
        self.scores, self.returns = s.copy(), total.copy()
        self.steps += 1
        self.closed = bool(terminated)
        if self.closed:
            return KyokuResult(total.copy(), s.copy(), k, self.steps)
        return None

    def append_state(self, state):
        """Pass env.step's result BEFORE reset; requires one real step per call."""
        if int(state.step_count) != self.steps + 1:
            raise ValueError("missing/duplicate step or reset state supplied")
        return self.append(state.rewards, state.round_state.score,
                           state.round_state.kyotaku,
                           terminated=bool(state.terminated),
                           truncated=bool(state.truncated))
