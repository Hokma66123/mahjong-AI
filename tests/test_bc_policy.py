import unittest
from unittest.mock import patch
import tempfile
from pathlib import Path
import numpy as np
from mahjong_zero.bc_policy import (BCPolicy, masked_distribution, verify_vendor)

class BCPolicyReferenceTests(unittest.TestCase):
    def test_distribution_and_shift(self):
        z = np.linspace(-100, 100, 87)
        mask = np.zeros(87, dtype=bool)
        mask[[0, 8, 86]] = True
        p = masked_distribution(z, mask)
        self.assertEqual(p[~mask].sum(), 0)
        self.assertAlmostEqual(p.sum(), 1)
        np.testing.assert_allclose(p, masked_distribution(z + 10000, mask))

    def test_forced_action(self):
        mask = np.zeros(87, dtype=bool)
        mask[3] = True
        p = masked_distribution(np.zeros(87), mask)
        self.assertEqual(p[3], 1)
        self.assertEqual(np.count_nonzero(p), 1)

    def test_invalid_inputs(self):
        for logits, mask in [
            (np.zeros(87), np.zeros(87, dtype=bool)),
            (np.zeros(87), np.ones(87, dtype=int)),
            (np.zeros(86), np.ones(87, dtype=bool)),
            (np.full(87, np.nan), np.ones(87, dtype=bool)),
        ]:
            with self.assertRaises(ValueError):
                masked_distribution(logits, mask)

    def test_invalid_checkpoint_never_deserialized(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / 'bad.pkl'
            p.write_bytes(b'version https://git-lfs.github.com/spec/v1')
            with patch('pickle.loads') as load:
                with self.assertRaises(ValueError):
                    BCPolicy(p)
                load.assert_not_called()

    def test_vendor_integrity(self):
        self.assertEqual(verify_vendor()['commit'],
                         '0ea35103c7cb2a17e8775b582488e13a666b4bcb')


class ReferenceModuleLoadingTests(unittest.TestCase):
    def test_future_annotation_dataclass_registration(self):
        import sys
        from mahjong_zero.verify_bc import _load_source_module
        name = '_bc_dataclass_regression_test'
        source = chr(10).join([
            'from __future__ import annotations',
            'import sys',
            'from dataclasses import dataclass, KW_ONLY',
            'registered = __name__ in sys.modules',
            '@dataclass',
            'class Fixture:',
            '    _: KW_ONLY',
            '    channels: int = 256',
        ])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'fixture.py'
            path.write_text(source, encoding='utf-8')
            try:
                module = _load_source_module(name, path)
                self.assertTrue(module.registered)
                self.assertIs(sys.modules[name], module)
                self.assertEqual(module.Fixture().channels, 256)
                with self.assertRaises(TypeError):
                    module.Fixture(128)
            finally:
                sys.modules.pop(name, None)

    def test_failed_import_restores_previous_module(self):
        import sys
        import types
        from mahjong_zero.verify_bc import _load_source_module
        name = '_bc_failed_import_test'
        original = types.ModuleType(name)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'broken.py'
            path.write_text('raise RuntimeError("fixture failure")', encoding='utf-8')
            try:
                sys.modules[name] = original
                with self.assertRaisesRegex(RuntimeError, 'fixture failure'):
                    _load_source_module(name, path)
                self.assertIs(sys.modules[name], original)
                del sys.modules[name]
                with self.assertRaises(RuntimeError):
                    _load_source_module(name, path)
                self.assertNotIn(name, sys.modules)
            finally:
                sys.modules.pop(name, None)
