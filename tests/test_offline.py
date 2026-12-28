# -*- coding: utf-8 -*-
"""Offline tests for the desktop auto-annotation package.

Run from repository root:
    python -m unittest discover -s tests -v

No API key and no network connection are used. HTTP calls inside LabelingWorker.run
are replaced with mocks; GUI windows can also be launched in QT_QPA_PLATFORM=offscreen.
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from unittest import mock

from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import logic  # noqa: E402
import logic_v34_20260326 as logic_v34  # noqa: E402


def make_fake_response(content, cost="¥0.0001"):
    class _Resp:
        def json(self):
            return {
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 500, "completion_tokens": 30, "cost": cost},
            }
    return _Resp()


class TestV33Logic(unittest.TestCase):
    def test_documented_hash_invariants(self):
        with open(os.path.join(REPO, "main.py"), "rb") as f:
            h_main = hashlib.sha256(f.read()).hexdigest()
        with open(os.path.join(REPO, "logic.py"), "rb") as f:
            h_logic = hashlib.sha256(f.read()).hexdigest()
        self.assertEqual(h_main, "aa24a4211fad93d3b4a850da11547990bc2737c3655886a77b73aed21393e1bb")
        self.assertEqual(h_logic, "b7c9db07abab9a127363ce11c81f31b1b8e77fc8e5eb01853964b45425682f4e")

    def test_parse_boxes_and_iou(self):
        self.assertEqual(
            logic.parse_boxes("[[100, 200, 300, 400], [1, 2, 3, 4]]"),
            [[100.0, 200.0, 300.0, 400.0], [1.0, 2.0, 3.0, 4.0]],
        )
        self.assertAlmostEqual(logic.calculate_iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertEqual(logic.calculate_iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)

    def test_nms_class_aware(self):
        import inspect
        b = [[0, 100, 100, 200, 200], [0, 105, 105, 205, 205], [1, 100, 100, 200, 200]]
        kept = logic.nms(b, threshold=0.5)
        self.assertEqual(len(kept), 2)
        self.assertEqual({k[0] for k in kept}, {0, 1})
        self.assertEqual(inspect.signature(logic.nms).parameters["threshold"].default, 0.5)
        self.assertEqual(inspect.signature(logic_v34.nms).parameters["threshold"].default, 0.6)

    def test_save_yolo_label_multi(self):
        with tempfile.TemporaryDirectory() as td:
            ip = os.path.join(td, "img_a.jpg")
            with open(ip, "wb") as f:
                f.write(b"")
            logic.save_yolo_label_multi(ip, [[3, 100.0, 200.0, 500.0, 800.0]], td)
            with open(os.path.join(td, "img_a.txt"), encoding="utf-8") as f:
                txt = f.read().strip()
            parts = txt.split()
            self.assertEqual(parts[0], "3")
            self.assertEqual([round(float(x), 4) for x in parts[1:]], [0.5, 0.3, 0.6, 0.4])

    def test_yolotxt_to_voc(self):
        with tempfile.TemporaryDirectory() as td:
            idir = os.path.join(td, "img")
            ldir = os.path.join(td, "lbl")
            odir = os.path.join(td, "voc")
            os.makedirs(idir)
            os.makedirs(ldir)
            Image.new("RGB", (200, 100), (255, 255, 255)).save(os.path.join(idir, "s1.jpg"))
            with open(os.path.join(ldir, "s1.txt"), "w", encoding="utf-8") as f:
                f.write("0 0.5 0.5 0.4 0.2\n")
            ok = logic.yolotxt_to_voc(idir, ldir, odir, lambda _msg: None)
            self.assertTrue(ok)
            tree = ET.parse(os.path.join(odir, "s1.xml"))
            rt = tree.getroot()
            self.assertEqual(rt.find("size/width").text, "200")
            self.assertEqual(rt.find("size/height").text, "100")
            self.assertEqual(rt.find("object/name").text, "class_0")

    def test_worker_payload_and_signal_flow(self):
        with tempfile.TemporaryDirectory() as td:
            img = os.path.join(td, "w1.jpg")
            Image.new("RGB", (64, 64), (200, 200, 200)).save(img)
            raw = "[100, 200, 500, 600, bluegrass]\n[105, 205, 505, 605, bluegrass]"
            cfg = {
                "base_url": "https://example.invalid/v1",
                "api_key": "dummy-test-key",
                "model_name": "mock-vlm",
                "cat_map": {"bluegrass": 0},
            }
            w = logic.LabelingWorker("single", cfg, [img])
            results, logs = [], []
            w.result_ready.connect(results.append)
            w.log.connect(logs.append)
            with mock.patch.object(logic.requests, "post", return_value=make_fake_response(raw)) as mp, \
                 mock.patch.object(logic.time, "sleep", return_value=None):
                w.run()
            self.assertEqual(len(results), 1)
            self.assertEqual(len(results[0]["display_boxes"]), 1)
            payload = mp.call_args.kwargs["json"]
            self.assertEqual(set(payload.keys()), {"model", "messages", "temperature"})
            self.assertEqual(payload["temperature"], 0.1)
            self.assertEqual(payload["model"], "mock-vlm")
            self.assertIn("请检测图中所有的[bluegrass]", payload["messages"][0]["content"][0]["text"])


class TestV34Logic(unittest.TestCase):
    def test_worker_v34_payload_and_v34_export(self):
        with tempfile.TemporaryDirectory() as td:
            img = os.path.join(td, "v34.jpg")
            Image.new("RGB", (64, 64), (200, 200, 200)).save(img)
            raw = "[100, 200, 500, 600, 'bluegrass']"
            cfg = {
                "base_url": "https://example.invalid/v1",
                "api_key": "dummy-test-key",
                "model_name": "mock-vlm",
                "cat_map": {"bluegrass": 0},
            }
            w = logic_v34.LabelingWorker("single", cfg, [img])
            results = []
            w.result_ready.connect(results.append)
            with mock.patch.object(logic_v34.requests, "post", return_value=make_fake_response(raw)) as mp, \
                 mock.patch.object(logic_v34.time, "sleep", return_value=None):
                w.run()
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["boxes_with_ids"][0][0], 0)
            payload = mp.call_args.kwargs["json"]
            self.assertEqual(payload["temperature"], 0.2)
            self.assertIn("请检测并将以下对象的位置以[ymin, xmin, ymax, xmax, 类别名称]", payload["messages"][0]["content"][0]["text"])


class TestCoordinateTool(unittest.TestCase):
    def test_demo_selects_yxyx_and_force_order(self):
        demo = os.path.join(REPO, "examples", "pilot_order_demo.json")
        out = subprocess.check_output(
            [sys.executable, os.path.join(REPO, "tools", "check_coordinate_order.py"), demo],
            text=True, encoding="utf-8",
        )
        rep = json.loads(out)
        self.assertEqual(rep["selected_order"], "yxyx")
        self.assertEqual(rep["yxyx_metrics"]["F1_pct"], 100.0)
        self.assertLess(rep["xyxy_metrics"]["F1_pct"], rep["yxyx_metrics"]["F1_pct"])

        out_xy = subprocess.check_output(
            [sys.executable, os.path.join(REPO, "tools", "check_coordinate_order.py"), demo, "--order", "xyxy"],
            text=True, encoding="utf-8",
        )
        self.assertEqual(json.loads(out_xy)["selected_order"], "xyxy")


if __name__ == "__main__":
    unittest.main()
