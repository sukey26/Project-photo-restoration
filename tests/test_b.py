import unittest
import numpy as np

from modules import denoise, adjust, preprocess


class TestB(unittest.TestCase):
    def setUp(self):
        self.image = np.full((33, 33, 3), 100, dtype=np.uint8)

    def test_median_removes_impulse(self):
        noisy = self.image.copy()
        noisy[16, 16] = 255
        r = denoise.run(noisy, {"kernel_size": 3})
        self.assertTrue(r["success"])
        np.testing.assert_array_equal(r["image"], self.image)

    def test_gaussian_reduces_noise_on_flat_patch(self):
        rng = np.random.default_rng(7)
        noisy = np.clip(self.image.astype(float)
                        + rng.normal(0, 8, self.image.shape), 0, 255)
        noisy = np.rint(noisy).astype(np.uint8)
        r = denoise.run(noisy, {"method": "gaussian"})
        self.assertTrue(r["success"])
        mse_in = np.mean((noisy.astype(float) - 100) ** 2)
        mse_out = np.mean((r["image"].astype(float) - 100) ** 2)
        self.assertLess(mse_out, mse_in)

    def test_neutral_adjust_exactly_equal(self):
        rng = np.random.default_rng(4)
        im = rng.integers(0, 256, (12, 14, 3), dtype=np.uint8)
        r = adjust.run(im)
        self.assertTrue(r["success"])
        np.testing.assert_array_equal(r["image"], im)

    def test_brightness_and_clipping(self):
        dark = adjust.run(self.image, {"brightness": -20})
        self.assertTrue((dark["image"] == 80).all())
        white = np.full_like(self.image, 250)
        bright = adjust.run(white, {"brightness": 20})
        self.assertTrue((bright["image"] == 255).all())

    def test_no_inplace_change(self):
        for func in (denoise.run, adjust.run):
            original = self.image.copy()
            r = func(self.image)
            np.testing.assert_array_equal(self.image, original)
            self.assertFalse(np.shares_memory(r["image"], self.image))

    def test_invalid_inputs_and_params(self):
        bad = denoise.run(self.image, {"kernel_size": 4})
        self.assertFalse(bad["success"])
        np.testing.assert_array_equal(bad["image"], self.image)
        for func in (denoise.run, adjust.run):
            self.assertFalse(func(self.image.astype(float))["success"])
            self.assertFalse(func(self.image, [])["success"])
        self.assertFalse(adjust.run(
            self.image, {"brightness": float("nan")})["success"])

    # 以下为原项目功能的保留性检查
    def test_nlm_denoise_runs(self):
        r = denoise.run(self.image, {"method": "nlm"})
        self.assertTrue(r["success"])
        self.assertEqual(r["image"].shape, self.image.shape)

    def test_auto_keeps_clean_image(self):
        r = denoise.run(self.image, {"method": "auto"})
        self.assertTrue(r["success"])
        np.testing.assert_array_equal(r["image"], self.image)

    def test_auto_reduces_realistic_noise(self):
        rng = np.random.default_rng(21)
        noisy = np.clip(self.image.astype(float)
                        + rng.normal(0, 18, self.image.shape), 0, 255)
        noisy = np.rint(noisy).astype(np.uint8)
        r = denoise.run(noisy, {"method": "auto"})
        self.assertTrue(r["success"])
        mse_in = np.mean((noisy.astype(float) - 100) ** 2)
        mse_out = np.mean((r["image"].astype(float) - 100) ** 2)
        self.assertLess(mse_out, mse_in)
        self.assertGreater(r["metadata"]["params"]["estimated_sigma"], 0)

    def test_auto_routes_salt_pepper_to_median(self):
        rng = np.random.default_rng(4)
        noisy = self.image.copy()
        mask = rng.random(noisy.shape[:2]) < 0.05
        noisy[mask] = 255
        r = denoise.run(noisy, {"method": "auto"})
        self.assertTrue(r["success"])
        self.assertEqual(r["metadata"]["params"]["applied"], "median")
        mse_in = np.mean((noisy.astype(float) - 100) ** 2)
        mse_out = np.mean((r["image"].astype(float) - 100) ** 2)
        self.assertLess(mse_out, mse_in)

    def test_equalize_hist_runs(self):
        rng = np.random.default_rng(11)
        im = rng.integers(0, 256, (20, 20, 3), dtype=np.uint8)
        r = adjust.run(im, {"equalize_hist": True})
        self.assertTrue(r["success"])
        self.assertEqual(r["image"].dtype, np.uint8)
        self.assertEqual(r["image"].shape, im.shape)

    def test_saturation_zero_makes_grayscale(self):
        im = np.zeros((8, 8, 3), dtype=np.uint8)
        im[:, :, 0] = 200
        im[:, :, 1] = 40
        r = adjust.run(im, {"saturation": 0})
        self.assertTrue(r["success"])
        self.assertTrue((r["image"][:, :, 0] == r["image"][:, :, 1]).all())
        self.assertTrue((r["image"][:, :, 1] == r["image"][:, :, 2]).all())

    # F2 预处理：灰度/RGBA 转 RGB、尺寸归一
    def test_preprocess_grayscale_to_rgb(self):
        gray = np.full((10, 12), 128, dtype=np.uint8)
        r = preprocess.run(gray)
        self.assertTrue(r["success"])
        self.assertEqual(r["image"].shape, (10, 12, 3))
        self.assertEqual(r["image"].dtype, np.uint8)

    def test_preprocess_rgba_to_rgb(self):
        rgba = np.zeros((8, 8, 4), dtype=np.uint8)
        r = preprocess.run(rgba)
        self.assertTrue(r["success"])
        self.assertEqual(r["image"].shape, (8, 8, 3))

    def test_preprocess_resizes_long_side(self):
        im = np.zeros((300, 600, 3), dtype=np.uint8)
        r = preprocess.run(im, {"max_side": 300})
        self.assertTrue(r["success"])
        self.assertEqual(r["image"].shape, (150, 300, 3))
        self.assertTrue(r["metadata"]["resized"])

    def test_preprocess_rejects_invalid(self):
        r = preprocess.run(self.image.astype(np.float32))
        self.assertFalse(r["success"])
        self.assertFalse(preprocess.run(self.image, {"max_side": -1})["success"])


if __name__ == "__main__":
    unittest.main()
