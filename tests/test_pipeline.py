import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.association.global_manager import GlobalIdentityManager


class TestAssociation(unittest.TestCase):
    def setUp(self):
        self.manager = GlobalIdentityManager(similarity_thresh=0.65)

    def test_new_identity_creation(self):
        dummy_crop = np.zeros((100, 50, 3), dtype=np.uint8)
        box = (10, 10, 60, 110)
        gid, color, is_new, sim = self.manager.match_or_create(
            cam_id="Cam_1",
            local_track_id=1,
            crop_bgr=dummy_crop,
            box=box
        )
        self.assertEqual(gid, 1)
        self.assertTrue(is_new)

    def test_spatial_mutual_exclusion(self):
        dummy_crop = np.zeros((100, 50, 3), dtype=np.uint8)


        gid1, _, _, _ = self.manager.match_or_create("Cam_1", 1, dummy_crop, (10, 10, 60, 110))


        gid2, _, is_new2, _ = self.manager.match_or_create("Cam_1", 2, dummy_crop, (70, 10, 120, 110))

        self.assertNotEqual(gid1, gid2)
        self.assertTrue(is_new2)

    def test_tied_person_occlusion_freezes_ema(self):
        img_a = np.full((128, 64, 3), 200, dtype=np.uint8)
        img_b = np.full((128, 64, 3), 30, dtype=np.uint8)

        gid1, _, _, _ = self.manager.match_or_create("Cam_1", 1, img_a, (10, 10, 110, 210))
        feat_before = self.manager.gallery[gid1].feature.copy()


        self.manager.gallery[gid1].total_detections = 14
        sibling_boxes = [(10, 10, 110, 210), (40, 10, 140, 210)]
        self.manager.match_or_create(
            "Cam_1", 1, img_b, (10, 10, 110, 210), sibling_boxes=sibling_boxes
        )
        feat_after = self.manager.gallery[gid1].feature

        self.assertGreaterEqual(self.manager.occluded_freezes, 1)
        np.testing.assert_allclose(feat_before, feat_after, atol=1e-6)

    def test_hungarian_match_batch_prevents_swap(self):

        red_crop = np.zeros((128, 64, 3), dtype=np.uint8)
        red_crop[:, :, 2] = 220
        blue_crop = np.zeros((128, 64, 3), dtype=np.uint8)
        blue_crop[:, :, 0] = 220


        gid1, _, _, _ = self.manager.match_or_create("Cam_1", 1, red_crop, (10, 10, 60, 110), current_time=0.0)
        gid2, _, _, _ = self.manager.match_or_create("Cam_1", 2, blue_crop, (200, 10, 250, 110), current_time=0.0)


        res = self.manager.match_batch(
            "Cam_2",
            [
                {"local_track_id": 11, "crop_bgr": blue_crop, "box": (15, 10, 65, 110)},
                {"local_track_id": 12, "crop_bgr": red_crop, "box": (180, 10, 230, 110)},
            ],
            current_time=1.0,
        )
        assigned_gids = [r[0] for r in res]
        self.assertEqual(assigned_gids[0], gid2)
        self.assertEqual(assigned_gids[1], gid1)


class TestHybridExtractor(unittest.TestCase):
    def test_hybrid_feature_dim_and_norm(self):
        from src.reid.reid_extractor import ReIDExtractor
        ext = ReIDExtractor(backend="hybrid")
        img = np.random.randint(0, 255, (160, 80, 3), dtype=np.uint8)
        feat = ext.extract_crop_feature(img)
        self.assertEqual(len(feat), ext.feature_dim)
        self.assertAlmostEqual(float(np.linalg.norm(feat)), 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
