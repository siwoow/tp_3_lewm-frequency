import importlib.util
import unittest
import numpy as np
from frequency_filter import numpy_filter


class NumpyFrequencyTests(unittest.TestCase):
    def test_complementary_reconstruction(self):
        x = np.random.default_rng(42).normal(size=(2, 4, 3, 64, 80))
        low = numpy_filter(x, "low")
        high = numpy_filter(x, "high")
        np.testing.assert_allclose(low + high, x, atol=2e-12, rtol=1e-12)

    def test_known_spatial_frequencies(self):
        pos = np.arange(64)
        low = np.broadcast_to(np.cos(2 * np.pi * 2 * pos / 64), (64, 64))
        high = np.broadcast_to(np.cos(2 * np.pi * 20 * pos / 64), (64, 64))
        np.testing.assert_allclose(numpy_filter(low + high, "low"), low, atol=1e-12)
        np.testing.assert_allclose(numpy_filter(low + high, "high"), high, atol=1e-12)

    def test_dc_removed_from_high(self):
        high = numpy_filter(np.full((3, 32, 32), 0.7), "high")
        np.testing.assert_allclose(high, 0, atol=1e-14)

    def test_no_temporal_or_channel_mixing(self):
        x = np.random.default_rng(7).normal(size=(2, 4, 3, 32, 32))
        whole = numpy_filter(x, "low")
        for b in range(2):
            for t in range(4):
                for c in range(3):
                    np.testing.assert_allclose(whole[b, t, c], numpy_filter(x[b, t, c], "low"))

    def test_identity_and_validation(self):
        x = np.zeros((3, 16, 16))
        self.assertIs(numpy_filter(x, "all"), x)
        for cutoff in (0, -0.2, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                numpy_filter(x, "low", cutoff)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable in this execution environment")
class TorchFrequencyTests(unittest.TestCase):
    def test_numpy_agreement_and_gradients(self):
        import torch
        from frequency_filter import torch_filter
        x = torch.tensor(np.random.default_rng(42).normal(size=(2, 3, 32, 48)), dtype=torch.float32,
                         requires_grad=True)
        for mode in ("low", "high"):
            y = torch_filter(x, mode)
            np.testing.assert_allclose(y.detach().numpy(), numpy_filter(x.detach().numpy(), mode),
                                       atol=1e-6, rtol=1e-5)
            y.square().mean().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            x.grad.zero_()

    def test_normalization_is_reversed_before_filter(self):
        import torch
        from frequency_filter import filter_imagenet_normalized
        pixels = torch.full((2, 4, 3, 32, 32), 0.7)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        normalized = (pixels - mean) / std
        result = filter_imagenet_normalized(normalized, "high") * std + mean
        torch.testing.assert_close(result, torch.zeros_like(result), atol=2e-7, rtol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
