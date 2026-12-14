import unittest
import torch
from coupled_semantic_distortion.engine.lowlabel import lowlabel_terms


class LowLabelTests(unittest.TestCase):
    def outputs(self):
        torch.manual_seed(19)
        return (
            {
                "recv_logits": torch.randn(8, 4, requires_grad=True),
                "clean_logits": torch.randn(8, 4, requires_grad=True),
            },
            {"recv_logits": torch.randn(8, 4, requires_grad=True)},
        )

    def test_supervision_does_not_touch_unlabeled_logits(self):
        out, edit = self.outputs()
        l = torch.tensor([True, False] * 4)
        y = torch.tensor([0, -100, 1, -100, 2, -100, 3, -100])
        t = lowlabel_terms(out, edit, y, l)
        (t["task"] + 0.2 * t["clean"] + 0.5 * t["edited_ce"]).backward()
        for logits in [out["recv_logits"], out["clean_logits"], edit["recv_logits"]]:
            self.assertEqual(float(logits.grad[~l].abs().sum()), 0.0)
            self.assertGreater(float(logits.grad[l].abs().sum()), 0.0)

    def test_js_does_not_touch_labeled_logits(self):
        out, edit = self.outputs()
        l = torch.tensor([True, False] * 4)
        y = torch.tensor([0, -100, 1, -100, 2, -100, 3, -100])
        t = lowlabel_terms(out, edit, y, l)
        t["js"].backward()
        for logits in [out["recv_logits"], edit["recv_logits"]]:
            self.assertEqual(float(logits.grad[l].abs().sum()), 0.0)
            self.assertGreater(float(logits.grad[~l].abs().sum()), 0.0)

    def test_unredacted_labels_fail(self):
        out, edit = self.outputs()
        l = torch.zeros(8, dtype=torch.bool)
        with self.assertRaises(AssertionError):
            lowlabel_terms(out, edit, torch.zeros(8, dtype=torch.long), l)

    def test_empty_labeled_or_unlabeled_part(self):
        for flag in [False, True]:
            out, edit = self.outputs()
            l = torch.full((8,), flag, dtype=torch.bool)
            y = torch.full((8,), 0 if flag else -100)
            t = lowlabel_terms(out, edit, y, l)
            loss = t["task"] + t["clean"] + t["edited_ce"] + t["js"] + t["kl"] + t["pseudo_ce"]
            self.assertTrue(torch.isfinite(loss))
            loss.backward()

    def test_pseudo_teacher_detached(self):
        out, edit = self.outputs()
        l = torch.zeros(8, dtype=torch.bool)
        y = torch.full((8,), -100)
        t = lowlabel_terms(out, edit, y, l, pseudo_threshold=0.0)
        t["pseudo_ce"].backward()
        self.assertIsNone(out["clean_logits"].grad)
        self.assertGreater(float(edit["recv_logits"].grad.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
