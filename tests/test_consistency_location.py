import unittest

import torch

from coupled_semantic_distortion.engine.trainer import resolve_pair_csd_logits


class ConsistencyLocationPairCsdLocationTest(unittest.TestCase):
    def setUp(self):
        self.output = {
            "recv_logits": torch.tensor([[1.0, 2.0]]),
            "clean_logits": torch.tensor([[3.0, 4.0]]),
        }
        self.counterfactual = {
            "recv_logits": torch.tensor([[5.0, 6.0]]),
            "clean_logits": torch.tensor([[7.0, 8.0]]),
        }

    def test_receiver_task_selects_postchannel_logits(self):
        factual, edited = resolve_pair_csd_logits(
            self.output,
            self.counterfactual,
            "receiver_task",
        )
        self.assertIs(factual, self.output["recv_logits"])
        self.assertIs(edited, self.counterfactual["recv_logits"])

    def test_prechannel_task_selects_clean_logits(self):
        factual, edited = resolve_pair_csd_logits(
            self.output,
            self.counterfactual,
            "prechannel_task",
        )
        self.assertIs(factual, self.output["clean_logits"])
        self.assertIs(edited, self.counterfactual["clean_logits"])

    def test_unknown_location_fails_closed(self):
        with self.assertRaisesRegex(
            ValueError,
            "counterfactual_csd_location",
        ):
            resolve_pair_csd_logits(
                self.output,
                self.counterfactual,
                "channel_symbols",
            )


if __name__ == "__main__":
    unittest.main()
