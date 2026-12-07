"""Regression checks for multi-pose landmarks and supervised depth warm-up."""

from pathlib import Path
import json
from copy import deepcopy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch as mock_patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from calibration_workbench.alignment import landmark_pose_result, landmark_selections, summarize_poses, translation_candidate  # noqa: E402
from calibration_workbench.cameras import Cameras  # noqa: E402
from calibration_workbench.geometry import write_json  # noqa: E402
from calibration_workbench.session import CalibrationSession, ROLES  # noqa: E402


class TestLandmarkQuality(unittest.TestCase):
    @staticmethod
    def repeated_observations():
        poses = []
        landmarks = np.array([[30.,40.,450.], [100.,40.,450.]])
        for index, shift in enumerate(([.3,2.3,.4],[.5,2.1,.2])):
            poses.append({
                "id":str(index), "raw":[f"ALIGN_{index}_V1", f"ALIGN_{index}_V2"],
                "roi_source":"a3_common_region", "overlap_ratios":[.95,.96], "plane_angle_deg":.13,
                "landmarks_v1_depth_mm":landmarks.tolist(),
                "landmarks_v2_in_v1_mm":(landmarks-np.asarray(shift)).tolist(),
                "pass":False, "p95_mm":2.8, "landmark_errors_mm":[2.4,2.4], "rois":[],
            })
        return poses

    def test_depth_translation_rejects_unstable_or_angular_errors(self):
        poses = self.repeated_observations()
        self.assertIn("reason", translation_candidate(poses[:1]))
        plan = translation_candidate(poses)
        np.testing.assert_allclose(plan["translation_v1_mm"], [.4,2.2,.3])
        angle = deepcopy(poses)
        angle[1]["plane_angle_deg"] = .7
        self.assertIn("夹角", translation_candidate(angle)["reason"])
        moved = deepcopy(poses)
        moved[1]["landmarks_v2_in_v1_mm"] = [[30.,43.,450.], [100.,43.,450.]]
        self.assertIn("不一致", translation_candidate(moved)["reason"])

    def test_correspondences_reject_lateral_shift_on_flat_surface(self):
        x, y = np.mgrid[:120,:80]
        cloud = np.c_[3*x.ravel(), 3*y.ravel(), np.full(x.size,450.)]
        with tempfile.TemporaryDirectory() as tmp:
            factory = Path(tmp)/"camera.json"
            write_json(factory, {
                "rgb_intrinsic":{"fx":450.,"fy":450.,"cx":0.,"cy":0.,"width":400,"height":300,
                                 "dist_coeffs":[0.]*5},
                "transform_d2c":{"R":np.eye(3).tolist(),"t_mm":[0,0,0]},
            })
            marks = [[[.3,.3],[.55,.55]]]*2
            r = landmark_pose_result([cloud,cloud],[factory,factory],marks,np.eye(4))
            self.assertTrue(r["pass"])
            self.assertEqual(r["voxel_mm"], 3.)
            shifted = np.eye(4)
            shifted[0,3] = 15
            r = landmark_pose_result([cloud,cloud],[factory,factory],marks,shifted,voxel_mm=2.)
            self.assertEqual(r["voxel_mm"], 2.)
            self.assertEqual(r["tol_p95_mm"], 2.)
            self.assertTrue(r["cloud_pass"])
            np.testing.assert_allclose(r["landmark_errors_mm"],[15,15],atol=.001)
            self.assertFalse(r["pass"])

    def test_requires_three_different_normal_directions(self):
        def pose(key, degrees, axis):
            tilt = np.radians(degrees)
            normal = [0.,0.,np.cos(tilt)]
            normal[axis] = np.sin(tilt)
            return {"id":key, "pass":True, "normal_v1":normal, "p95_mm":1.,
                    "overlap_ratios":[.9,.9], "landmark_errors_mm":[.8,1.], "rois":[]}
        one, two, three = pose("a",0,0), pose("b",16,0), pose("c",32,0)
        self.assertFalse(summarize_poses([one,two,three])["pass"])
        three = pose("d",16,1)
        self.assertTrue(summarize_poses([one,two,three])["pass"])
        self.assertFalse(summarize_poses([one,two,{**three,"pass":False}])["pass"])
        with self.assertRaises(ValueError):
            landmark_selections([[[.3,.3],[.4,.4]]]*2,[[.6,.2,.9,.8]]*2)
