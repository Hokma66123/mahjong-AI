"""Explicit BC-v2 / MahJax-773e9e observation compatibility.

The upstream encoder expects a removed cached RoundState field. Supply a
read-only, trace-local view calculated from the CURRENT actor's concealed hand.
Never pass the view into env.step/observe or store it as environment state.
No vendor source, checkpoint, reward, action mapping or feature layout changes.
"""
COMPATIBILITY_ID = 'mahjax773e9e-current-hand-shanten-v1'


class _RoundView:
    __slots__ = ('_source', 'shanten_current_player')

    def __init__(self, source, shanten):
        self._source = source
        self.shanten_current_player = shanten

    def __getattr__(self, name):
        return getattr(self._source, name)


class _StateView:
    __slots__ = ('_source', 'round_state')

    def __init__(self, source, shanten):
        self._source = source
        self.round_state = _RoundView(source.round_state, shanten)

    def __getattr__(self, name):
        return getattr(self._source, name)


def current_hand_shanten(state):
    """Same formula as pinned MahJax _observe_dict['shanten_count'].

    Standard notation: -1 complete, 0 tenpai. This is NOT a reconstruction of
    historic stale cache contents; the compatibility choice is versioned.
    Only the current player's hand is accessed, not opponents or the wall.
    """
    from mahjax.red_mahjong.shanten import Shanten
    return Shanten.number(state.players.hand[state.current_player])


def legacy_encoder_view(state, *, shanten=None):
    """Provide just the removed field; all other attributes delegate unchanged.

    Optional shanten is for independently supplied reference values in tests.
    This Python view is constructed INSIDE a JIT function, never a PyTree input.
    """
    if shanten is None:
        shanten = current_hand_shanten(state)
    return _StateView(state, shanten)


def make_bc_encoder():
    """Call on the HOST before jax.jit: module arrays must not be tracers.

    Imports remain lazy for NumPy-only tooling, but never occur in the returned
    traced function. Capture both functions before tracing starts.
    """
    from mahjax.red_mahjong.shanten import Shanten
    from .vendor.tanyaodojo.obs_v2 import observe_v2
    number = Shanten.number

    def encode(state):
        shanten = number(state.players.hand[state.current_player])
        return observe_v2(legacy_encoder_view(state, shanten=shanten))

    return encode
