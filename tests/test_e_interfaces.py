import unittest
from unittest.mock import patch
import numpy as np

from models import _e_runtime as runtime
from models import gfpgan_adapter, lama_adapter


class TestE(unittest.TestCase):
    def setUp(self):
        self.image = np.full(
            (16, 24, 3), [17, 91, 203], np.uint8
        )
        self.mask = np.zeros((16, 24), np.uint8)
        self.mask[3:7, 4:10] = 255

    def test_invalid_image(self):
        for adapter in (gfpgan_adapter, lama_adapter):
            result = adapter.run(self.image.astype(np.float32))
            self.assertFalse(result["success"])
            self.assertIsNone(result["image"])

    def test_masks(self):
        cases = [
            (None, "MASK_REQUIRED"),
            (np.zeros_like(self.mask), "EMPTY_MASK"),
            (np.ones_like(self.mask), "INVALID_MASK"),
            (np.ones((8, 8), np.uint8), "INVALID_MASK"),
        ]
        for mask, code in cases:
            result = lama_adapter.run(self.image, mask=mask)
            self.assertEqual(
                result["metadata"]["error_code"], code
            )
            np.testing.assert_array_equal(
                result["image"], self.image
            )

    def test_success_and_nonmutation(self):
        before = self.image.copy()

        def fake(kind, image, params, mask):
            image[:] = [91, 17, 203]
            return image, {
                "device": "cuda",
                "variant": "finetuned",
            }

        with patch.object(
            runtime, "check_available",
            return_value={"available": True}
        ), patch.object(runtime, "execute", side_effect=fake):
            for adapter in (gfpgan_adapter, lama_adapter):
                result = adapter.run(
                    self.image, {"device": "cuda"}, self.mask
                )
                self.assertTrue(result["success"])
                self.assertEqual(
                    result["metadata"]["device"], "cuda"
                )
                self.assertEqual(
                    set(result),
                    {"success", "image", "message", "metadata"},
                )
                np.testing.assert_array_equal(
                    result["image"][0, 0], [91, 17, 203]
                )

        np.testing.assert_array_equal(self.image, before)

    def test_no_face(self):
        with patch.object(
            runtime, "check_available",
            return_value={"available": True}
        ), patch.object(
            runtime, "execute",
            return_value=(None, {
                "message": "未检测到人脸",
                "error_code": "NO_FACE",
                "device": "cuda",
            })
        ):
            result = gfpgan_adapter.run(self.image)
            self.assertFalse(result["success"])
            self.assertEqual(
                result["metadata"]["error_code"], "NO_FACE"
            )


if __name__ == "__main__":
    unittest.main()
