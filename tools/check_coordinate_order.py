#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline coordinate-order calibration for OpenAI-compatible VLM replies.

Why this exists:
A model may emit bounding-box coordinates in xyxy ([xmin, ymin, xmax, ymax]) order
even when the prompt asks for yxyx ([ymin, xmin, ymax, xmax]), or switch order when
decoding settings (such as reasoning / thinking mode) change. Because four-number
tuples look syntactically valid either way, coordinate order must be checked on a
small human-labelled pilot before batch label export.

Input JSON format (UTF-8):
{
  "cat_map": {"bluegrass": 0, "corn": 3},   // dict, or list of class names (index = id)
  "nms_threshold": 0.5,                      // optional, default 0.5 (matches v3.3)
  "iou_threshold": 0.5,                      // optional, default 0.5
  "items": [
    {
      "id": "img_001",
      "target_class": "bluegrass",           // class name of this pilot image
      "raw_content": "[120, 310, 450, 620, bluegrass]",
      "gt_xyxy_01": [[0.31, 0.12, 0.62, 0.45]]   // human boxes [x1, y1, x2, y2] in 0..1
      // For multi-class pilot images you may instead pass "gt" entries:
      // "gt": [[0, 0.31, 0.12, 0.62, 0.45]]  ([class_id, x1, y1, x2, y2] in 0..1)
    }
  ]
}

Class matching, scaling, and NMS follow the v3.3 desktop worker:
- exact then substring match against cat_map keys,
- values <= 1.1 scaled by 1000 to the 0..1000 range,
- class-aware NMS in descending area order (no confidence score, IoU >= threshold).

Usage:
    python tools/check_coordinate_order.py examples/pilot_order_demo.json
    python tools/check_coordinate_order.py my_pilot.json --order xyxy
    python tools/check_coordinate_order.py my_pilot.json --json-out result.json
"""
import argparse
import json
import re
import sys

TUPLE5_RE = re.compile(
    r'\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,'
    r'\s*(\d+(?:\.\d+)?)\s*,\s*["\']?([^"\'\]]+)["\']?\s*\]'
)


def iou_xyxy(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def map_class(name, cat_map):
    name = name.strip()
    if name in cat_map:
        return cat_map[name]
    for k, v in cat_map.items():
        if k in name or name in k:
            return v
    return None


def postprocess(raw_content, cat_map, order, nms_th):
    raw = []
    for m in TUPLE5_RE.finditer(raw_content or ""):
        g = m.groups()
        vals = [float(x) for x in g[:4]]
        cid = map_class(g[4], cat_map)
        if cid is None:
            continue
        if all(v <= 1.1 for v in vals):
            vals = [v * 1000.0 for v in vals]
        if order == "yxyx":
            y1, x1, y2, x2 = vals
        else:
            x1, y1, x2, y2 = vals
        raw.append((cid, x1, y1, x2, y2))
    nb = sorted(raw, key=lambda b: (b[4] - b[2]) * (b[3] - b[1]), reverse=True)
    kept = []
    while nb:
        best = nb.pop(0)
        kept.append(best)
        bb = (best[1], best[2], best[3], best[4])
        nb = [
            b for b in nb
            if b[0] != best[0] or iou_xyxy(bb, (b[1], b[2], b[3], b[4])) < nms_th
        ]
    return kept


def item_gt_boxes(it, cat_map):
    """Return list of (class_id, x1, y1, x2, y2) in 0..1000 scale."""
    out = []
    if "gt" in it and it["gt"]:
        for row in it["gt"]:
            cid, x1, y1, x2, y2 = row
            out.append((int(cid), x1 * 1000.0, y1 * 1000.0, x2 * 1000.0, y2 * 1000.0))
    else:
        target = it.get("target_class")
        if target in cat_map:
            cid = cat_map[target]
        elif target is not None:
            raise ValueError(f"target_class '{target}' is not present in cat_map")
        else:
            raise ValueError("Each item must have 'target_class' (with gt_xyxy_01) or 'gt'")
        for box in it.get("gt_xyxy_01") or []:
            x1, y1, x2, y2 = box
            out.append((cid, x1 * 1000.0, y1 * 1000.0, x2 * 1000.0, y2 * 1000.0))
    return out


def metrics_for_order(items, cat_map, order, nms_th, iou_th):
    tp = fp = fn = 0
    for it in items:
        gt_l = item_gt_boxes(it, cat_map)
        pr = postprocess(it.get("raw_content", ""), cat_map, order, nms_th)
        cand = []
        for gi, g in enumerate(gt_l):
            gb = (g[1], g[2], g[3], g[4])
            for pi, p in enumerate(pr):
                if g[0] == p[0]:
                    v = iou_xyxy(gb, (p[1], p[2], p[3], p[4]))
                    if v >= iou_th:
                        cand.append((v, gi, pi))
        cand.sort(reverse=True)
        ug, up = set(), set()
        for _, gi, pi in cand:
            if gi not in ug and pi not in up:
                ug.add(gi)
                up.add(pi)
        tp += len(ug)
        fp += len(pr) - len(up)
        fn += len(gt_l) - len(ug)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "TP": tp, "FP": fp, "FN": fn,
        "P_pct": round(100 * prec, 2),
        "R_pct": round(100 * rec, 2),
        "F1_pct": round(100 * f1, 2),
    }


def main():
    ap = argparse.ArgumentParser(description="Pilot coordinate-order calibration (xyxy vs yxyx)")
    ap.add_argument("input", help="Path to pilot JSON file")
    ap.add_argument("--order", choices=["xyxy", "yxyx"], help="Force coordinate order instead of auto-selecting best F1")
    ap.add_argument("--json-out", help="Optional path to save the full JSON report")
    args = ap.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)
    cm = data["cat_map"]
    if isinstance(cm, list):
        cm = {name: i for i, name in enumerate(cm)}
    nms_th = float(data.get("nms_threshold", 0.5))
    iou_th = float(data.get("iou_threshold", 0.5))
    items = data["items"]
    if not items:
        sys.exit("Input contains no items")

    mx = metrics_for_order(items, cm, "xyxy", nms_th, iou_th)
    my = metrics_for_order(items, cm, "yxyx", nms_th, iou_th)
    recommended = args.order or ("xyxy" if mx["F1_pct"] >= my["F1_pct"] else "yxyx")
    report = {
        "n_items": len(items),
        "xyxy_metrics": mx,
        "yxyx_metrics": my,
        "selected_order": recommended,
        "selection_source": "forced by --order" if args.order else "highest pilot F1",
        "note": "Use human-verified pilot boxes for calibration only. Confirm order again whenever model or decoding settings change.",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
