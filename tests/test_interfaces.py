"""Small CPU-only checks using synthetic arrays and residue symbols."""
import unittest
from scripts.check_config import missing_values


class InterfaceTests(unittest.TestCase):
    def test_configuration_placeholders(self):
        self.assertEqual(missing_values({"model": {"hidden_size": None}}), ["model.hidden_size"])

    def test_vocabulary_condition_mapping(self):
        import torch
        from hightopoflow.data.format import VOCAB
        from hightopoflow.models.flow.conditions import create_one_hot, vocab_ids_to_condition_indices
        symbols = VOCAB.amino_acid_symbols
        raw = torch.tensor([VOCAB.symbol_to_idx(s) for s in symbols], device="cpu")
        mapped = vocab_ids_to_condition_indices(raw)
        self.assertEqual(mapped.tolist(), [VOCAB.symbol_to_condition_idx(s) for s in symbols])
        self.assertEqual(tuple(create_one_hot(symbols[0], device="cpu").shape), (20,))
        with self.assertRaises(ValueError):
            create_one_hot(20, device="cpu")

    def test_rigid_frame(self):
        import torch
        from hightopoflow.models.flow.fape_loss import compute_rigid_from_3_points
        n = torch.tensor([[0., 1., 0.]], device="cpu")
        ca = torch.zeros((1, 3), device="cpu")
        c = torch.tensor([[1., 0., 0.]], device="cpu")
        rotation, translation = compute_rigid_from_3_points(n, ca, c)
        self.assertEqual(tuple(rotation.shape), (1, 3, 3))
        self.assertTrue(torch.allclose(rotation.transpose(-1, -2) @ rotation, torch.eye(3).unsqueeze(0), atol=1e-5))
        self.assertTrue(torch.allclose(translation, ca))

    def test_kl_identity(self):
        from hightopoflow.evaluation.distributions import kl_divergence
        self.assertAlmostEqual(float(kl_divergence([1, 2, 3], [1, 2, 3])), 0., places=8)

    def test_rotamer_input_is_explicit(self):
        import os
        from unittest.mock import patch
        from hightopoflow.models.autoencoder.sidechain.rotamer_library import _load_rotamer_library
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(FileNotFoundError, "HIGHTOPOFLOW_ROTAMER_JSON"):
                _load_rotamer_library()

    def test_matched_threshold_and_denominators(self):
        from unittest.mock import patch
        from hightopoflow.evaluation import matched
        rows = [dict(target_id="synthetic", target_order=0, candidate_index=j, generation_seed=j, raw_pdb="synthetic", success=j == 3) for j in range(5)]
        with patch.object(matched, "matched_success", side_effect=lambda row, condition: row["success"]):
            _, summary = matched.evaluate(rows, ["synthetic"], "C2", first_seed=0)
        self.assertEqual(summary["Pass@5_numerator"], 1)
        self.assertEqual(summary["Pass@5_denominator"], 1)
        self.assertEqual(summary["Pass@1_numerator"], 0)
        self.assertEqual(summary["sample_success_denominator"], 5)
        with patch.object(matched, "residues_and_sequence", return_value=([object(), object()], "AA")):
            with patch.object(matched, "distance", return_value=5.0):
                self.assertFalse(matched.matched_success({}, "C2"))
            with patch.object(matched, "distance", return_value=4.99):
                self.assertTrue(matched.matched_success({}, "C2"))


if __name__ == "__main__":
    unittest.main()
