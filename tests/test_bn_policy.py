import copy
from pathlib import Path
import sys
import unittest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coupled_semantic_distortion.engine.bn_policy import edited_batchnorm_statistics


class BNPolicyTests(unittest.TestCase):
    def test_edited_outputs_gradients_equal_but_only_shared_updates_buffers(self):
        torch.manual_seed(7)
        shared = nn.Sequential(
            nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4), nn.ReLU(), nn.Flatten(), nn.Linear(144, 2)
        ).train()
        factual = copy.deepcopy(shared)
        x = torch.randn(8, 3, 8, 8)
        edit = torch.randn(8, 3, 8, 8) + 2
        shared(x)
        factual(x)
        before = {k: v.clone() for k, v in factual.named_buffers()}
        a = shared(edit)
        with edited_batchnorm_statistics(factual, "factual_only"):
            b = factual(edit)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        a.square().mean().backward()
        b.square().mean().backward()
        for p, q in zip(shared.parameters(), factual.parameters()):
            torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
        for k, v in factual.named_buffers():
            torch.testing.assert_close(v, before[k], rtol=0, atol=0)
        self.assertFalse(torch.equal(shared[1].running_mean, factual[1].running_mean))
        self.assertEqual(shared[1].num_batches_tracked.item(), 2)
        self.assertEqual(factual[1].num_batches_tracked.item(), 1)
        self.assertTrue(factual[1].track_running_stats)

    def test_exception_restores_policy(self):
        model = nn.BatchNorm2d(3).train()
        with self.assertRaisesRegex(RuntimeError, "intentional"):
            with edited_batchnorm_statistics(model, "factual_only"):
                self.assertFalse(model.track_running_stats)
                raise RuntimeError("intentional")
        self.assertTrue(model.track_running_stats)

    def test_eval_keeps_saved_statistics(self):
        model = nn.BatchNorm2d(3).eval()
        x = torch.ones(2, 3, 4, 4)
        a = model(x)
        with edited_batchnorm_statistics(model, "factual_only"):
            b = model(x)
        torch.testing.assert_close(a, b, rtol=0, atol=0)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
