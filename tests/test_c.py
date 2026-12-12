import unittest
from io import BytesIO

import numpy as np
from PIL import Image

from modules import inpaint
from core.mask_utils import load_mask


class TestC(unittest.TestCase):
    def setUp(self):
        self.clean = np.full((40, 60, 3), 120, dtype=np.uint8)
        self.image = self.clean.copy()
        self.image[10:30, 29:31] = 255
        self.mask = np.zeros((40, 60), dtype=np.uint8)
        self.mask[10:30, 28:32] = 255

    def test_telea_improves_synthetic_scratch(self):
        r = inpaint.run(self.image, mask=self.mask)
        self.assertTrue(r["success"])
        s = self.mask == 255
        before = np.mean((self.image[s].astype(float)-120)**2)
        after = np.mean((r["image"][s].astype(float)-120)**2)
        self.assertLess(after, before)

    def test_unmasked_pixels_and_inputs_unchanged(self):
        image_before, mask_before = self.image.copy(), self.mask.copy()
        r = inpaint.run(self.image, mask=self.mask)
        self.assertTrue(r["success"])
        np.testing.assert_array_equal(
            r["image"][self.mask == 0], self.image[self.mask == 0])
        np.testing.assert_array_equal(self.image, image_before)
        np.testing.assert_array_equal(self.mask, mask_before)
        self.assertEqual(r["image"].dtype, np.uint8)
        self.assertEqual(r["image"].shape, self.image.shape)

    def test_ns_can_run(self):
        r = inpaint.run(self.image, {"method": "ns"}, self.mask)
        self.assertTrue(r["success"])

    def test_missing_mask(self):
        r = inpaint.run(self.image)
        self.assertFalse(r["success"])
        self.assertEqual(r["metadata"]["error_code"], "MASK_REQUIRED")

    def test_invalid_masks(self):
        masks = [np.zeros_like(self.mask), np.full_like(self.mask, 255),
                 self.mask[:10], self.mask.astype(float),
                 np.full_like(self.mask, 128)]
        for bad in masks:
            with self.subTest(shape=bad.shape, dtype=str(bad.dtype)):
                r = inpaint.run(self.image, mask=bad)
                self.assertFalse(r["success"])
                np.testing.assert_array_equal(r["image"], self.image)

    def test_invalid_parameters(self):
        for params in ({"radius": 0}, {"method": "wrong"}, []):
            self.assertFalse(inpaint.run(
                self.image, params, self.mask)["success"])

    def test_png_mask_upload(self):
        buffer = BytesIO()
        Image.fromarray(self.mask).save(buffer, format="PNG")
        parsed = load_mask(buffer.getvalue(), self.mask.shape)
        np.testing.assert_array_equal(parsed, self.mask)
        with self.assertRaises(ValueError):
            load_mask(buffer.getvalue(), (20, 30))


if __name__ == "__main__":
    unittest.main()
