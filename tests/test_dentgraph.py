import copy
import os
import unittest
import numpy as np
from dentgraph import DentGraphCompiler, apply_dentpatch
from dentgraph import interfaces, protocol
from prior.assets import asset_root, verify


class ProtocolTests(unittest.TestCase):
    def test_round_trip(self):
        for text in (
            '{"upper":{"teeth":{"11":{"semantic_delta":{"md_width_mm":0.2}}}}}',
            '{"condition":{"kind":"extract","fdi":14,"value":1.25}}',
        ):
            edit = protocol.parse(text)
            for arm in interfaces.ARMS:
                with self.subTest(arm=arm):
                    wire = interfaces.encode(arm, edit)
                    self.assertEqual(interfaces.parse(arm, wire), edit)

    def test_reject_duplicates_wrong_jaw_and_nonfinite(self):
        for text in (
            '{"upper":{},"upper":{}}',
            '{"upper":{"teeth":{"31":{"pose":{"dx_mm":0.5}}}}}',
            '{"lower":{"teeth":{"31":{"pose":{"dz_mm":NaN}}}}}',
        ):
            with self.assertRaises(ValueError):
                protocol.parse(text)


@unittest.skipUnless(os.environ.get("HD_DENTAL_ASSETS"), "Requires private model assets")
class CompilerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.compiler = DentGraphCompiler(device="cpu")

    def test_asset_contract(self):
        self.assertEqual(verify(asset_root(), "default"), 18)
        self.assertEqual(len(self.compiler.engine.ckpts), 16)
        for name, ck in self.compiler.engine.ckpts.items():
            k = 5 if int(name[1]) <= 3 else 6
            self.assertEqual(tuple(ck["state_dict"]["W_res"].shape), (18 - k, 52))

    def test_frozen_crown_subdivision(self):
        import torch
        from geometry.tensors import Fine

        if not torch.cuda.is_available():
            self.skipTest("Crown subdivision requires CUDA")
        with torch.no_grad():
            for name, ck in self.compiler.engine.ckpts.items():
                with self.subTest(tooth=name):
                    v = self.compiler.engine.priors[name].v_mean[None].cuda()
                    fine = Fine(ck)
                    y = fine(v)
                    self.assertTrue(torch.equal(y, fine(v)))
                    # Independent CPU reference in the original edge order.
                    x = v[:, fine.use].cpu().numpy()
                    a, b = fine.i.cpu().numpy(), fine.j.cpu().numpy()
                    total = np.zeros_like(x[0])
                    np.add.at(total, np.r_[a, b], x[0, np.r_[b, a]])
                    deg = np.bincount(np.r_[a, b]).astype(np.float32)
                    expected = 0.70 * x[0] + 0.30 * total / deg[:, None]
                    np.testing.assert_array_equal(y[0, :len(deg)].cpu().numpy(), expected)

    def test_failed_patch_is_atomic(self):
        state = self.compiler.new_state()
        before = copy.deepcopy(state)
        patch = {
            "upper": {"teeth": {"11": {"semantic_delta": {"md_width_mm": 0.2}}}},
            "lower": {"arch_form": "invalid"},
        }
        value, _, errors = apply_dentpatch(state, patch, self.compiler.atlas)
        self.assertTrue(errors)
        self.assertEqual(value, before)
        self.assertEqual(state, before)

    def test_documented_edit(self):
        state = self.compiler.new_state()
        patch = {"upper": {"teeth": {"11": {"semantic_delta": {"md_width_mm": 0.2}}}}}
        changed, _, errors = apply_dentpatch(state, patch, self.compiler.atlas)
        self.assertFalse(errors)
        before = self.compiler.compile(state)
        after = self.compiler.compile(changed)
        self.assertEqual([len(after[j]) for j in ("upper", "lower")], [14, 14])
        self.assertFalse(np.array_equal(before["upper"][11]["v"], after["upper"][11]["v"]))
        for jaw in ("upper", "lower"):
            for tooth in after[jaw].values():
                self.assertTrue(np.isfinite(tooth["v"]).all())
                self.assertEqual(len(tooth["v"]), len(tooth["is_crown"]))
