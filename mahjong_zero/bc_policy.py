"""Pinned BC-v2 inference. Importing this module needs only NumPy."""
from pathlib import Path
import hashlib
import json
import numpy as np

BC_SHA256 = 'b94b6768f6dbcc0b92a23faa1173b70936fc5db1413312c0488e293c5d86d512'
BC_BYTES = 25015327

def verify_checkpoint(path):
    path = Path(path)
    data = path.read_bytes()
    if len(data) != BC_BYTES or hashlib.sha256(data).hexdigest() != BC_SHA256:
        raise ValueError('BC checkpoint size/SHA256 mismatch; refusing pickle load')
    return data

def verify_vendor():
    root = Path(__file__).parent / 'vendor' / 'tanyaodojo'
    manifest = json.loads((root / 'SOURCE.json').read_text(encoding='utf-8'))
    for name, record in manifest['files'].items():
        digest = hashlib.sha256((root / name).read_bytes()).hexdigest()
        if digest != record['vendored_sha256']:
            raise ValueError(f'vendored source mismatch: {name}')
    return manifest

def masked_distribution(logits, legal_mask):
    """Strict host reference; no probability on illegal actions."""
    z = np.asarray(logits, dtype=np.float64)
    mask = np.asarray(legal_mask)
    if (z.shape != (87,) or mask.shape != (87,)
            or mask.dtype != np.bool_ or not mask.any()):
        raise ValueError('expected 87 logits and a nonempty boolean legal mask')
    if not np.isfinite(z).all():
        raise ValueError('logits must be finite')
    shifted = z[mask] - z[mask].max()
    weights = np.exp(shifted)
    probabilities = np.zeros(87, dtype=np.float64)
    probabilities[mask] = weights / weights.sum()
    return probabilities

class BCPolicy:
    """Frozen actor, host diagnostics only; BC value head is not a critic."""
    def __init__(self, checkpoint):
        # Check bytes BEFORE deserialization; this is a trusted, pinned artifact.
        data = verify_checkpoint(checkpoint)
        self.source = verify_vendor()
        import pickle
        import jax
        from .vendor.tanyaodojo.net_lean import LeanACNet
        from .bc_observation import make_bc_encoder
        self.variables = pickle.loads(data)
        self.network = LeanACNet(channels=256, blocks=10)
        self.encode = jax.jit(make_bc_encoder())
        self.apply = jax.jit(self.network.apply)
        leaves = jax.tree_util.tree_leaves(self.variables)
        if not leaves or not all(np.isfinite(np.asarray(x)).all() for x in leaves):
            raise ValueError('empty or nonfinite BC parameters')
        self.parameter_count = sum(x.size for x in leaves)

    def infer(self, state):
        if bool(state.terminated) or bool(state.truncated):
            raise ValueError('BC inference requires an active state')
        obs = self.encode(state)
        if obs['planes'].shape != (34, 36) or obs['scalars'].shape != (32,):
            raise ValueError('BC-v2 observation shape mismatch')
        if not all(np.isfinite(np.asarray(x)).all() for x in obs.values()):
            raise ValueError('nonfinite observation')
        logits, unused_bc_value = self.apply(self.variables, obs)
        logits = np.asarray(logits)
        if logits.shape != (1, 87):
            raise ValueError('BC network output shape mismatch')
        probabilities = masked_distribution(logits[0], state.legal_action_mask)
        return obs, logits[0], probabilities
