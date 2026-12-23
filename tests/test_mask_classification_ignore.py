"""Regression checks for ignore labels without importing the training registry."""
import importlib.util
from pathlib import Path
import unittest

import torch

module_path = Path(__file__).resolve().parents[1] / "care3r/models/mask_classification_loss.py"
spec = importlib.util.spec_from_file_location("mask_classification_loss", module_path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class IgnoreLossTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.loss = module.MaskClassificationLoss(2, num_points=64)
        self.ignore = torch.zeros(4, 4, dtype=torch.bool)
        self.ignore[0:2] = True
        self.target = torch.zeros(1, 4, 4)
        self.target[:, 2:, :2] = 1

    def inputs(self):
        torch.manual_seed(123)
        pred = {"mask_logits": torch.randn(1, 1, 3, 4, 4, requires_grad=True),
                "class_logits": torch.randn(1, 1, 3, 3, requires_grad=True)}
        gt = {"batch_idxs": torch.tensor([0]), "segmask": [self.target.clone()],
              "segclass": [torch.tensor([1])], "ignore_masks": [self.ignore.clone()]}
        return pred, gt

    def test_ignored_logits_and_labels_do_not_change_loss_or_assignment(self):
        pred, gt = self.inputs()
        torch.manual_seed(5)
        before = self.loss(pred, gt)[0]
        other = {k: v.detach().clone() for k, v in pred.items()}
        other["mask_logits"][..., self.ignore] = torch.tensor([-100., 0., 100.])[:, None]
        gt["segmask"][0][:, self.ignore] = 1
        torch.manual_seed(5)
        after = self.loss(other, gt)[0]
        torch.testing.assert_close(before, after, rtol=0, atol=0)

    def test_ignored_pixels_have_zero_gradient(self):
        pred, gt = self.inputs()
        total, _ = self.loss(pred, gt)
        total.backward()
        grad = pred["mask_logits"].grad
        self.assertEqual(grad[..., self.ignore].abs().sum().item(), 0)
        self.assertGreater(grad[..., ~self.ignore].abs().sum().item(), 0)

    def test_non_power_of_two_grid_has_exactly_zero_ignored_gradient(self):
        pred, gt = self.inputs()
        pred["mask_logits"] = torch.randn(1, 1, 3, 5, 7, requires_grad=True)
        gt["segmask"] = [torch.ones(1, 5, 7)]
        ignore = torch.zeros(5, 7, dtype=torch.bool)
        ignore[:3] = True
        gt["ignore_masks"] = [ignore]
        self.loss(pred, gt)[0].backward()
        self.assertEqual(pred["mask_logits"].grad[..., ignore].abs().sum().item(), 0)

    def test_all_ignored_frame_has_no_mask_or_class_gradient(self):
        pred, gt = self.inputs()
        gt["ignore_masks"] = [torch.ones(4, 4, dtype=torch.bool)]
        total, _ = self.loss(pred, gt)
        self.assertEqual(total.item(), 0)
        total.backward()
        self.assertEqual(pred["mask_logits"].grad.abs().sum().item(), 0)
        self.assertEqual(pred["class_logits"].grad.abs().sum().item(), 0)

    def test_no_ignore_preserves_original_path(self):
        pred, gt = self.inputs()
        gt["ignore_masks"] = [torch.zeros(4, 4, dtype=torch.bool)]
        torch.manual_seed(8)
        present = self.loss(pred, gt)[0]
        del gt["ignore_masks"]
        torch.manual_seed(8)
        absent = self.loss(pred, gt)[0]
        torch.testing.assert_close(present, absent, rtol=0, atol=0)

    def test_frame_major_alignment_with_two_batches_two_frames(self):
        masks = torch.zeros(2, 2, 1, 4, 4)
        for b in range(2):
            for n in range(2):
                masks[b, n, 0, 2:, b+n:b+n+1] = 1
        pred = {"mask_logits": (masks * 20 - 10).requires_grad_(),
                "class_logits": torch.tensor([-10., 10., -10.]).expand(2, 2, 1, 3).clone().requires_grad_()}
        gt = {"batch_idxs": torch.tensor([0, 1]),
              "segmask": [masks[b, n].clone() for n in range(2) for b in range(2)],
              "segclass": [torch.tensor([1]) for _ in range(4)],
              "ignore_masks": [self.ignore.clone() for _ in range(4)]}
        total, _ = self.loss(pred, gt)
        self.assertLess(total.item(), 0.001)

    def test_different_prediction_resolution_is_finite(self):
        pred, gt = self.inputs()
        pred["mask_logits"] = torch.randn(1, 1, 3, 2, 2, requires_grad=True)
        total, _ = self.loss(pred, gt)
        total.backward()
        self.assertTrue(torch.isfinite(total))
        self.assertTrue(torch.isfinite(pred["mask_logits"].grad).all())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_autocast_ignore_gradients(self):
        pred, gt = self.inputs()
        pred = {k: v.cuda().detach().requires_grad_() for k, v in pred.items()}
        gt = {k: [x.cuda() for x in v] if isinstance(v, list) else v.cuda() for k, v in gt.items()}
        loss = self.loss.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            total, _ = loss(pred, gt)
        total.backward()
        self.assertTrue(torch.isfinite(total))
        self.assertTrue(torch.isfinite(pred["mask_logits"].grad).all())
        self.assertEqual(pred["mask_logits"].grad[..., self.ignore.cuda()].abs().sum().item(), 0)
        self.assertGreater(pred["mask_logits"].grad[..., ~self.ignore.cuda()].abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
