from pathlib import Path
import sys, unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch.nn import functional as F
from coupled_semantic_distortion.engine.lowlabel import lowlabel_terms

torch.set_num_threads(1)


class ThresholdControls(unittest.TestCase):
    def make(self):
        out = {
            "clean_logits": torch.tensor(
                [[5.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.0]], requires_grad=True
            ),
            "recv_logits": torch.tensor(
                [[1.0, 0.0, 0.0], [0.3, 0.2, 0.0], [0.0, 0.2, 0.1]], requires_grad=True
            ),
        }
        edited = {
            "recv_logits": torch.tensor(
                [[0.5, 0.2, 0.0], [0.0, 0.5, 0.2], [0.1, 0.6, 0.2]], requires_grad=True
            )
        }
        return out, edited, torch.tensor([0, -100, -100]), torch.tensor([True, False, False])

    def test_thresholds_control_actual_acceptance(self):
        for threshold, n in [(0.95, 0), (0.5, 1), (0.0, 2)]:
            out, edited, y, labeled = self.make()
            t = lowlabel_terms(out, edited, y, labeled, threshold)
            self.assertEqual(t["accepted_count"], n)
            self.assertEqual(t["unlabeled_count"], 2)

    def test_filtered_ce_uses_all_unlabeled_denominator_and_detached_teacher(self):
        out, edited, y, labeled = self.make()
        t = lowlabel_terms(out, edited, y, labeled, 0.5)
        expected = F.cross_entropy(edited["recv_logits"][1:2], torch.tensor([0])) / 2
        self.assertTrue(torch.allclose(t["pseudo_ce"], expected))
        t["pseudo_ce"].backward()
        self.assertIsNone(out["clean_logits"].grad)
        self.assertTrue(torch.all(edited["recv_logits"].grad[0] == 0))
        self.assertTrue(torch.all(edited["recv_logits"].grad[2] == 0))
        self.assertGreater(float(edited["recv_logits"].grad[1].abs().sum()), 0)

    def test_unfiltered_ce_has_gradients_for_both_unlabeled_examples(self):
        out, edited, y, labeled = self.make()
        t = lowlabel_terms(out, edited, y, labeled, 0.0)
        t["pseudo_ce"].backward()
        self.assertTrue(torch.all(edited["recv_logits"].grad[0] == 0))
        for row in [1, 2]:
            self.assertGreater(float(edited["recv_logits"].grad[row].abs().sum()), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
