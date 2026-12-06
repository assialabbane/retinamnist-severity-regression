import unittest

import torch

from src.losses import expected_severity, ordinal_loss, ordinal_targets, rounded_severity
from src.models import OrdinalHead


class OrdinalRegressionTests(unittest.TestCase):
    def test_labels_encode_as_ordered_threshold_targets(self):
        labels = torch.tensor([0, 2, 4])
        expected = torch.tensor(
            [
                [0.0, 0.0, 0.0, 0.0],
                [1.0, 1.0, 0.0, 0.0],
                [1.0, 1.0, 1.0, 1.0],
            ]
        )
        self.assertTrue(torch.equal(ordinal_targets(labels), expected))

    def test_loss_is_finite_and_differentiable(self):
        logits = torch.zeros((3, 4), requires_grad=True)
        loss = ordinal_loss(logits, torch.tensor([0, 2, 4]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(logits.grad)

    def test_head_produces_monotone_threshold_logits(self):
        head = OrdinalHead(in_features=8)
        logits = head(torch.randn(5, 8))
        self.assertEqual(tuple(logits.shape), (5, 4))
        self.assertTrue(torch.all(logits[:, :-1] > logits[:, 1:]))

    def test_score_and_rounded_class_stay_in_valid_range(self):
        logits = torch.tensor([[10.0, 0.0, -10.0, -20.0], [-10.0, -20.0, -30.0, -40.0]])
        scores = expected_severity(logits)
        classes = rounded_severity(torch.tensor([1.5, 0.49]))
        self.assertTrue(torch.all((scores >= 0) & (scores <= 4)))
        self.assertTrue(torch.equal(classes, torch.tensor([2, 0])))

    def test_invalid_ordinal_labels_are_rejected(self):
        with self.assertRaises(ValueError):
            ordinal_targets(torch.tensor([5]))
        with self.assertRaises(ValueError):
            ordinal_targets(torch.tensor([1.5]))


if __name__ == "__main__":
    unittest.main()
