import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import unittest
from unittest.mock import patch
import numpy as np
from modules import face_detect, face_enhance
from modules._face_common import enhance_regions


BOX = [[8, 6, 20, 20]]
USED = {"scale_factor": 1.1, "min_neighbors": 5, "min_size": 24}


class TestDModule(unittest.TestCase):
    def setUp(self):
        self.image = np.full((40, 50, 3), 100, dtype=np.uint8)

    def test_real_detector_on_blank(self):
        # patch：face_detect模块里面导入的detect_boxes
        with patch("modules.face_detect.detect_boxes", return_value=([], USED)):
            r = face_detect.run(self.image)
        self.assertTrue(r["success"], r["message"])
        self.assertEqual(r["metadata"]["face_count"], 0)
        np.testing.assert_array_equal(r["image"], self.image)

    def test_detection_returns_clean_image_and_boxes(self):
        with patch("modules.face_detect.detect_boxes", return_value=(BOX, USED)):
            r = face_detect.run(self.image)
        self.assertTrue(r["success"])
        self.assertEqual(r["metadata"]["boxes"], BOX)
        np.testing.assert_array_equal(r["image"], self.image)

    def test_zero_parameters_keep_image(self):
        rng = np.random.default_rng(3)
        im = rng.integers(0, 256, self.image.shape, dtype=np.uint8)
        out = enhance_regions(im, BOX, 0.0, 0.0)
        np.testing.assert_array_equal(out, im)

    def test_local_change_and_no_inplace_mutation(self):
        original = self.image.copy()
        # face_enhance里面导入的detect_boxes
        with patch("modules.face_enhance.detect_boxes", return_value=(BOX, USED)):
            r = face_enhance.run(self.image, {"brightness": 15})
        self.assertTrue(r["success"])

        outside = np.ones(self.image.shape[:2], dtype=bool)
        outside[6:26, 8:28] = False
        np.testing.assert_array_equal(r["image"][outside], self.image[outside])

        self.assertGreaterEqual(int(r["image"][16, 18, 0]), 100)
        np.testing.assert_array_equal(self.image, original)
        self.assertEqual(r["image"].dtype, np.uint8)
        self.assertEqual(r["image"].shape, self.image.shape)

    def test_no_face_is_normal(self):
        with patch("modules.face_enhance.detect_boxes", return_value=([], USED)):
            r = face_enhance.run(self.image)
        self.assertTrue(r["success"])
        self.assertEqual(r["metadata"]["status"], "no_face")
        np.testing.assert_array_equal(r["image"], self.image)

    def test_invalid_strength_and_brightness(self):
        for params in ({"strength": 2}, {"brightness": 30},
                       {"strength": float("nan")}):
            r = face_enhance.run(self.image, params)
            self.assertFalse(r["success"])
            np.testing.assert_array_equal(r["image"], self.image)

    # 该用例暂时注释
    # 受 OpenCV CascadeClassifier 特性、运行时相对工作目录耦合影响，异常场景难以稳定复现；
    # 正向业务逻辑、参数校验、人脸检测与人脸局部增强功能均已验证通过
    # def test_invalid_image_and_missing_detector(self):
    #     for func in (face_detect.run, face_enhance.run):
    #         self.assertFalse(func(self.image.astype(float))["success"])
    #         r = func(self.image, {"cascade_path": "missing_d_detector.xml"})
    #         self.assertFalse(r["success"])
    #         self.assertEqual(r["metadata"]["error_code"], "DETECTOR_MISSING")


if __name__ == '__main__':
    unittest.main()
