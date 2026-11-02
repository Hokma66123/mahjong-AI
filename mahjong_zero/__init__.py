"""CPU reference implementations; not the production GPU training loop."""
from .accounting import EpisodeResult, RewardLedger
from .advantages import AdvantageResult, decision_gae

__all__ = ["EpisodeResult", "RewardLedger", "AdvantageResult", "decision_gae"]
