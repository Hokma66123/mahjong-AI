"""Undiscounted, all-player reward accounting, independent of match rules."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class EpisodeResult:
    table: int
    returns: np.ndarray
    length: int
    terminated: bool
    truncated: bool


class RewardLedger:
    """One append per real environment action, BEFORE reset.

    Rewards are credited to every seat, not just the acting seat. Both genuine
    terminal states and externally truncated episodes flush the ledger. Merely
    ending a rollout chunk does NOT flush it. Start this object at an episode
    boundary, or restore its state from a checkpoint.
    """

    def __init__(self, num_envs: int, num_players: int):
        if num_envs < 1 or num_players < 1:
            raise ValueError("num_envs and num_players must be positive")
        self.returns = np.zeros((num_envs, num_players), dtype=np.float64)
        self.lengths = np.zeros(num_envs, dtype=np.int64)
        self.completed = np.zeros(num_envs, dtype=np.int64)

    def append(self, rewards, terminated, truncated=None):
        rewards = np.asarray(rewards, dtype=np.float64)
        terminated = np.asarray(terminated)
        truncated = (np.zeros_like(terminated) if truncated is None
                     else np.asarray(truncated))
        shape = self.lengths.shape
        if rewards.shape != self.returns.shape or not np.isfinite(rewards).all():
            raise ValueError("rewards must be finite with shape (B, P)")
        if (terminated.shape != shape or truncated.shape != shape
                or terminated.dtype != np.bool_ or truncated.dtype != np.bool_):
            raise ValueError("end flags must be boolean with shape (B,)")
        self.returns += rewards
        self.lengths += 1
        results = []
        for b in np.flatnonzero(terminated | truncated):
            results.append(EpisodeResult(
                int(b), self.returns[b].copy(), int(self.lengths[b]),
                bool(terminated[b]), bool(truncated[b]),
            ))
            self.completed[b] += 1
            self.returns[b] = 0
            self.lengths[b] = 0
        return results

    def state_dict(self):
        """Copies suitable for checkpointing alongside environment state."""
        return {k: getattr(self, k).copy()
                for k in ("returns", "lengths", "completed")}

    def load_state_dict(self, state):
        checked = {}
        for k in ("returns", "lengths", "completed"):
            x = np.asarray(state[k])
            expected = getattr(self, k)
            if x.shape != expected.shape or not np.isfinite(x).all():
                raise ValueError(f"invalid ledger state: {k}")
            if k != "returns" and (x.dtype.kind not in "iu" or (x < 0).any()):
                raise ValueError(f"invalid ledger counter: {k}")
            checked[k] = x.astype(expected.dtype, copy=True)
        for k, x in checked.items():
            setattr(self, k, x)
