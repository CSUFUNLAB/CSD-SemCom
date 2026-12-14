import unittest

import torch

from coupled_semantic_distortion.engine.trainer import Trainer


class GroupDROModeTests(unittest.TestCase):
    def test_exponentiated_gradient_upweights_high_loss_group(self):
        trainer = object.__new__(Trainer)
        trainer.config = {
            "data": {"num_classes": 2, "num_styles": 2},
            "loss": {"group_dro_mode": "exponentiated_gradient", "group_dro_eta": 1.0},
        }
        trainer.group_dro_q = None
        losses = torch.tensor([0.1, 0.1, 2.0, 2.0], requires_grad=True)
        y = torch.tensor([0, 0, 1, 1])
        style = torch.tensor([0, 0, 0, 0])
        value = trainer._group_dro_loss(losses, y, style)
        self.assertGreater(float(trainer.group_dro_q[2]), float(trainer.group_dro_q[0]))
        value.backward()
        self.assertIsNotNone(losses.grad)

    def test_legacy_mode_is_minibatch_max(self):
        trainer = object.__new__(Trainer)
        trainer.config = {
            "data": {"num_classes": 2},
            "loss": {"group_dro_mode": "minibatch_max_surrogate"},
        }
        trainer.group_dro_q = None
        losses = torch.tensor([0.2, 0.8])
        y = torch.tensor([0, 1])
        style = torch.tensor([0, 0])
        self.assertAlmostEqual(float(trainer._group_dro_loss(losses, y, style)), 0.8, places=6)


if __name__ == "__main__":
    unittest.main()
