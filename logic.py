import os
import shutil
import random
import json
import base64
import requests
import re
import time
import xml.etree.ElementTree as ET
from PIL import Image
from PySide6.QtCore import QThread, Signal


def parse_boxes(text):
    pattern = r'\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]'
    matches = re.findall(pattern, text)
    boxes = []
    for m in matches:
        try:
            boxes.append([float(x) for x in m])
        except Exception:
            continue
    return boxes


def save_yolo_label(img_path, boxes, label_dir, obj_name, cls_id=0):
    if not os.path.exists(label_dir):
        os.makedirs(label_dir)
    file_name = os.path.splitext(os.path.basename(img_path))[0] + ".txt"
    save_path = os.path.join(label_dir, file_name)
    with open(save_path, "w") as f:
        for box in boxes:
            ymin, xmin, ymax, xmax = box
            if any(val > 1.1 for val in [ymin, xmin, ymax, xmax]):
                ymin, xmin, ymax, xmax = ymin / 1000.0, xmin / 1000.0, ymax / 1000.0, xmax / 1000.0
            x_center, y_center = (xmin + xmax) / 2, (ymin + ymax) / 2
            width, height = xmax - xmin, ymax - ymin
            f.write(f"{cls_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")


def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def nms(boxes, threshold=0.5):
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: (b[3] - b[1]) * (b[4] - b[2]), reverse=True)
    keep = []
    while boxes:
        best = boxes.pop(0)
        keep.append(best)
        boxes = [b for b in boxes if b[0] != best[0] or calculate_iou(best[1:], b[1:]) < threshold]
    return keep


def calculate_iou(boxA, boxB):
    yA, xA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
    yB, xB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    union = areaA + areaB - interArea
    return interArea / float(union) if union > 0 else 0


def save_yolo_label_multi(img_path, boxes_with_ids, label_dir):
    if not os.path.exists(label_dir):
        os.makedirs(label_dir)
    file_name = os.path.splitext(os.path.basename(img_path))[0] + ".txt"
    save_path = os.path.join(label_dir, file_name)
    with open(save_path, "w") as f:
        for box in boxes_with_ids:
            cid, ymin, xmin, ymax, xmax = box
            if any(val > 1.1 for val in [ymin, xmin, ymax, xmax]):
                ymin, xmin, ymax, xmax = ymin / 1000.0, xmin / 1000.0, ymax / 1000.0, xmax / 1000.0
            xc, yc, w, h = (xmin + xmax) / 2, (ymin + ymax) / 2, (xmax - xmin), (ymax - ymin)
            f.write(f"{cid} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")


class LabelingWorker(QThread):
    progress = Signal(int)
    log = Signal(str)
    result_ready = Signal(dict)
    finished = Signal()

    def __init__(self, mode, config, files):
        super().__init__()
        self.mode = mode
        self.config = config
        self.files = files
        self.is_running = True

    def run(self):
        total = len(self.files)
        cat_names = ", ".join(self.config["cat_map"].keys())
        prompt = f"请检测图中所有的[{cat_names}]。对于每个目标，必须按以下格式返回: [ymin, xmin, ymax, xmax, 类别名称]。坐标使用0-1000归一化，确保框选紧凑准确。直接输出结果列表，不要有额外解释。"
        for i, file_p in enumerate(self.files):
            if not self.is_running:
                break
            try:
                b64_img = encode_image(file_p)
                headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.config['api_key']}"}
                payload = {"model": self.config["model_name"], "messages": [{"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}}
                ]}], "temperature": 0.1}
                retries, data = 3, {}
                while retries > 0:
                    try:
                        resp = requests.post(self.config["base_url"] + "/chat/completions", headers=headers, json=payload, timeout=40)
                        data = resp.json()
                        if "error" in data and "limit" in str(data["error"]):
                            self.log.emit("触发频率限制，等待 5s 重试...")
                            time.sleep(5)
                            retries -= 1
                            continue
                        break
                    except Exception:
                        retries -= 1
                        time.sleep(2)
                if "choices" in data:
                    content = data["choices"][0]["message"]["content"]
                    pattern = r'\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*["\']?([^"\'\]]+)["\']?\s*\]'
                    matches = re.findall(pattern, content)
                    raw_boxes = []
                    for m in matches:
                        coords = [float(x) for x in m[:4]]
                        cat_name = m[4].strip()
                        cid = self.config["cat_map"].get(cat_name)
                        if cid is None:
                            for k, v in self.config["cat_map"].items():
                                if k in cat_name or cat_name in k:
                                    cid = v
                                    break
                        if cid is not None:
                            if all(v <= 1.1 for v in coords):
                                coords = [v * 1000 for v in coords]
                            raw_boxes.append([cid, cat_name] + coords)
                    nms_input = [[b[0], b[2], b[3], b[4], b[5]] for b in raw_boxes]
                    filtered = nms(nms_input)
                    display_boxes, boxes_with_ids = [], []
                    for f in filtered:
                        name = next(b[1] for b in raw_boxes if b[0] == f[0])
                        display_boxes.append(f[1:] + [name])
                        boxes_with_ids.append(f[1:])
                    self.result_ready.emit({"file": file_p, "display_boxes": display_boxes,
                                           "boxes_with_ids": boxes_with_ids, "raw_content": content})
                    self.log.emit(f"处理 {os.path.basename(file_p)}: 发现 {len(display_boxes)} 个目标 (已过滤重叠)")
                else:
                    self.log.emit(f"API 异常: {data.get('error', {}).get('message', '未知错误')}")
            except Exception as e:
                self.log.emit(f"系统错误: {str(e)}")
            self.progress.emit(int((i + 1) / total * 100))
            if self.mode == "batch":
                time.sleep(2.0)
        self.finished.emit()

    def stop(self):
        self.is_running = False


def split_dataset(img_dir, label_dir, train_r, val_r, test_r, log_cb):
    try:
        if not os.path.exists(img_dir) or not os.path.exists(label_dir):
            log_cb("错误: 图像或标签文件夹不存在")
            return
        images = [f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
        if not images:
            log_cb("错误: 图像文件夹内没有图片")
            return
        random.shuffle(images)
        total = len(images)
        tr_c = int(total * (train_r / 100))
        val_c = int(total * (val_r / 100))
        sets = {"train": images[:tr_c], "val": images[tr_c:tr_c + val_c], "test": images[tr_c + val_c:]}
        for s_name, s_files in sets.items():
            if not s_files:
                continue
            s_img, s_lbl = os.path.join(img_dir, s_name), os.path.join(label_dir, s_name)
            os.makedirs(s_img, exist_ok=True)
            os.makedirs(s_lbl, exist_ok=True)
            for f in s_files:
                shutil.move(os.path.join(img_dir, f), os.path.join(s_img, f))
                l = os.path.splitext(f)[0] + ".txt"
                if os.path.exists(os.path.join(label_dir, l)):
                    shutil.move(os.path.join(label_dir, l), os.path.join(s_lbl, l))
        log_cb(f"划分成功! 总计 {total} 组. Train:{len(sets['train'])}, Val:{len(sets['val'])}, Test:{len(sets['test'])}")
        return True
    except Exception as e:
        log_cb(f"划分失败: {str(e)}")
        return False


def yolotxt_to_voc(img_dir, txt_dir, xml_dir, log_cb):
    if not os.path.exists(img_dir) or not os.path.exists(txt_dir):
        log_cb("错误: 图像或TXT文件夹不存在")
        return
    os.makedirs(xml_dir, exist_ok=True)
    count = 0
    try:
        txts = [f for f in os.listdir(txt_dir) if f.endswith(".txt") and f != "classes.txt"]
        for t in txts:
            fn = os.path.splitext(t)[0]
            ip = None
            for ex in [".jpg", ".png", ".jpeg", ".JPG", ".PNG", ".JPEG"]:
                p = os.path.join(img_dir, fn + ex)
                if os.path.exists(p):
                    ip = p
                    break
            if not ip:
                continue
            im = Image.open(ip)
            w, h = im.size
            rt = ET.Element("annotation")
            ET.SubElement(rt, "filename").text = os.path.basename(ip)
            sz = ET.SubElement(rt, "size")
            ET.SubElement(sz, "width").text = str(w)
            ET.SubElement(sz, "height").text = str(h)
            ET.SubElement(sz, "depth").text = "3"
            with open(os.path.join(txt_dir, t), "r") as f:
                for ln in f:
                    pt = ln.strip().split()
                    if len(pt) < 5:
                        continue
                    cid, xc, yc, bw, bh = map(float, pt[:5])
                    xi, yi = max(0, int((xc - bw / 2) * w)), max(0, int((yc - bh / 2) * h))
                    xa, ya = min(w, int((xc + bw / 2) * w)), min(h, int((yc + bh / 2) * h))
                    ob = ET.SubElement(rt, "object")
                    ET.SubElement(ob, "name").text = f"class_{int(cid)}"
                    bx = ET.SubElement(ob, "bndbox")
                    ET.SubElement(bx, "xmin").text = str(xi)
                    ET.SubElement(bx, "ymin").text = str(yi)
                    ET.SubElement(bx, "xmax").text = str(xa)
                    ET.SubElement(bx, "ymax").text = str(ya)
            ET.ElementTree(rt).write(os.path.join(xml_dir, fn + ".xml"))
            count += 1
            if count % 10 == 0:
                log_cb(f"已转换 {count}...")
        log_cb(f"转换完成! 共处理 {count} 个文件, 结果保存在: {xml_dir}")
        return True
    except Exception as e:
        log_cb(f"转换错误: {str(e)}")
        return False
