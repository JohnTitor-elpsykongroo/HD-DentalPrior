"""Deterministic geometry contracts using tiny arrays, without models or patient data."""

import unittest

import numpy as np
import torch

from geometry.engine import make_patch, seat
from geometry.mesh import front, motion
from geometry.physical import execute, metric, part_edit


class GeometryTests(unittest.TestCase):
    def test_patch_groups_edits_and_rejects_duplicate_paths(self):
        classes = {"U1": {"names": ["md_width_mm"]}}
        width = {"fdi": 11, "op": "md_width_mm", "value": 0.25}
        patch = make_patch([width, {"fdi": 21, "op": "dx_mm", "value": -1}], classes)
        self.assertEqual(
            patch["upper"]["teeth"]["11"]["semantic_delta"], {"md_width_mm": 0.25}
        )
        self.assertEqual(patch["upper"]["teeth"]["21"]["pose"], {"dx_mm": -1.0})
        with self.assertRaises(ValueError):
            make_patch([width, width], classes)
        for op, value in [("md_width_mm", np.nan), ("central_fossa", 0.4)]:
            with self.assertRaises(ValueError):
                make_patch([dict(width, op=op, value=value)], classes)

    def test_seating_changes_only_lower_arch(self):
        faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]], dtype=np.int32)
        tetrahedron = np.array(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32
        )
        obj = {fd: (tetrahedron.copy(), faces) for fd in (11, 21, 31, 41)}
        out = seat(obj, {"bite": {"overjet_mm": 2.5, "overbite_mm": 1.25}})
        np.testing.assert_allclose(front(out), (1.25, 2.5), atol=1e-6)
        for fd in obj:
            np.testing.assert_array_equal(obj[fd][0], tetrahedron)
            np.testing.assert_array_equal(out[fd][1], faces)
            if fd < 30:
                np.testing.assert_array_equal(out[fd][0], tetrahedron)
            else:
                delta, rot = motion(tetrahedron, out[fd][0], np.eye(3))
                np.testing.assert_allclose(delta, (0, 2.5, 0.25), atol=1e-6)
                self.assertAlmostEqual(rot, 0.0, places=5)

    def test_semantic_width_and_height_on_box(self):
        # Three axial slices yield a nonempty body and a known cervical span.
        box = torch.cartesian_prod(
            torch.tensor([-2.0, 2.0]),
            torch.tensor([-3.0, 3.0]),
            torch.tensor([0.0, 2.0, 8.0]),
        )[None]
        initial = box.clone()
        for k in (5, 6):
            with self.subTest(dimensions=k):
                dx = torch.zeros(1, k)
                dx[0, 0] = 0.5
                dx[0, 2] = -0.25
                result = execute(box, dx, k, torch.ones(k))
                torch.testing.assert_close(
                    metric(result, k)[0, :3], torch.tensor([4.5, 6.0, 7.75])
                )
                torch.testing.assert_close(box, initial)

    def test_incisal_delta_moves_peak_and_keeps_neck(self):
        tooth = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 5.0]]])
        edited = part_edit(tooth, "incisal_edge", 0.5)
        torch.testing.assert_close(edited[0, :, 2], torch.tensor([0.0, 1.0, 5.5]))
        torch.testing.assert_close(edited[0, :, :2], tooth[0, :, :2])


if __name__ == "__main__":
    unittest.main()
