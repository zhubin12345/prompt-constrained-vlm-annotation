# Prompt-Constrained VLM Auto-Annotation Desktop Tool

A PySide6 desktop application that uses OpenAI-compatible multimodal large language models (VLMs) to propose bounding boxes from natural-language class prompts, convert them into YOLO labels, build train/val/test dataset splits, convert labels to Pascal VOC XML, and support manual review with LabelImg.

This repository accompanies the manuscript *"A Prompt-Constrained Structured Multimodal LLM Pipeline for High-Recall Open-Vocabulary Object-Detection Annotation"* (Signal, Image and Video Processing, under revision). The four core source files are released **byte-for-byte identical** to the files archived in the paper's `supplementary_files.zip`.

中文说明请参阅 [README.zh-CN.md](README.zh-CN.md)，详细图文手册见 [docs/USER_GUIDE_zh.md](docs/USER_GUIDE_zh.md)。

![Desktop GUI](docs/screenshot.png)

## Highlights

- **Prompt-constrained VLM labelling**: single-image and batch modes through a background `QThread` worker with progress bar and log console.
- **Class mapping and overlap filtering**: maps returned class names through a user-editable mapping table (`cat_map`), applies class-aware non-maximum suppression (NMS), and exports normalized YOLO labels (`class_id x_center y_center width height`).
- **Built-in dataset utilities**: train/val/test splitting and YOLO TXT to Pascal VOC XML conversion.
- **Human-in-the-loop review**: one-click launch of an external LabelImg executable to inspect and correct boxes before training detectors.
- **Two archived logic versions included**: the exact bytecode-verified v3.3 worker (`logic.py`) and the later 2026-03-26 source revision (`logic_v34_20260326.py`).
- **Provenance integrity**: `SHA256SUMS.txt` and `.gitattributes` guarantee that the four core files keep their exact verified hashes on checkout.

## Important: Coordinate Order (`xyxy` vs `yxyx`)

The archived GUI worker prompts the model for `[ymin, xmin, ymax, xmax, 类别名称]` (**y first, `yxyx`**) and parses the four numbers in that order. In controlled experiments on 1,246 crop-weed images, we found that **a model's emitted coordinate order depends on both the model and its decoding settings**, and does not always follow the order named in the prompt:

- Non-thinking `qwen3-vl-plus` (the historical GUI default field) tended to emit `xyxy` coordinates under the `yxyx` prompt; reading those tuples as `yxyx` transposes boxes.
- `doubao-seed-2-0-pro-260215` and Seed 2.0 Lite (`bytedance-seed/seed-2.0-lite`) natively emitted `yxyx` under the archived prompts.
- `qwen3.5-flash` with thinking disabled natively emitted `xyxy` (V1 strict F1 89.85% on 1,246 images), whereas default thinking shifted its best order toward `yxyx`.

**Recommendation**: before batch export with any model or decoding setting, run a small human-labelled pilot and check which coordinate order matches human boxes. An offline calibration helper is included (`tools/check_coordinate_order.py`). The original `main.py` and `logic.py` are intentionally left unmodified to preserve exact reproducibility of the archived v3.3 system.

## Two Logic Versions Included

| File | Role | Prompt | Temperature | NMS threshold | How to run |
| --- | --- | --- | --- | --- | --- |
| `logic.py` | **Packaged v3.3 logic** (source reconstruction verified against the PyInstaller `PYZ` bytecode) | `请检测图中所有的[{cat_names}]。对于每个目标，必须按以下格式返回: [ymin, xmin, ymax, xmax, 类别名称]。...` | `0.1` | `0.5` | `python main.py` |
| `logic_v34_20260326.py` | Later source revision saved on 2026-03-26 (11 min after the v3.3 build) | `请检测并将以下对象的位置以[ymin, xmin, ymax, xmax, 类别名称]列表格式返回: {cat_names}` | `0.2` | `0.6` | `python run_v34.py` |

Both versions use a minimal three-key request payload (`model`, `messages`, `temperature`) with no `max_tokens` or `enable_thinking` override, a 40 s HTTP timeout, up to 3 attempts, a 5 s sleep on rate-limit responses, and a 2 s pause between batch images. `run_v34.py` is a small launcher that binds `logic_v34_20260326` into `sys.modules["logic"]` before importing `main.py`, so no original file needs to be renamed or overwritten.

## Quick Start

### Requirements

- Python **3.10+** (original bytecode was built with Python 3.11; tested on Python 3.12 with PySide6 6.12)
- Packages in `requirements.txt`: `PySide6`, `requests`, `Pillow`

### Install and run

```bash
git clone https://github.com/zhubin12345/prompt-constrained-vlm-annotation.git
cd <your-repo>

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
python main.py        # packaged v3.3 logic
# or
python run_v34.py     # 2026-03-26 v3.4 logic
```

Any OpenAI-compatible multimodal chat-completions endpoint works. The interface defaults `https://www.dmxapi.cn/v1` and `qwen3-vl-plus` are editable text fields; you can point **平台 URL** to your preferred provider endpoint (e.g., an official cloud VLM compatible-mode base URL) and fill in your own **API Key**.

### Typical workflow

1. **System config (系统配置)**: enter base URL, API key (masked input), and model name.
2. **Category mapping (检测类别映射)**: set "模型识别名称" (the class name sent in the prompt and matched in replies; keep it consistent with your target folder, e.g. `bluegrass` or `corn`) and integer YOLO class ID (`0`, `1`, ...). If the model returns a class name not in `cat_map`, it is dropped.
3. **Single (单张标注) or batch (批量标注)**: choose image(s), a folder for `.txt` YOLO labels, and a folder for annotated preview images. Only boxes remaining after NMS and mapping are exported. The GUI does **not** write raw model text replies to disk.
4. **Pilot coordinate-order check**: on ~60 labelled pilot images (e.g., 12 per species for 5 classes), export or collect raw model replies and run:

   ```bash
   python tools/check_coordinate_order.py examples/pilot_order_demo.json
   python tools/check_coordinate_order.py my_pilot.json
   ```

   The script scores strict five-tuple parsing under both `xyxy` and `yxyx` interpretations and reports which order yields higher F1 against your human boxes.
5. **Manual review (LabelImg)**: install [labelImg](https://github.com/tzutalin/labelImg) (`pip install labelImg` or download its release executable), select the `labelImg` executable in **程序路径**, click **打开 LabelImg**, and review YOLO labels in the image/label folders. Select the executable file (`.exe` on Windows) rather than a `.py` script.

## Dataset Utilities and Caveats

Please read these notes before using the built-in tools on irreplaceable data:

- **Dataset split moves files**: `split_dataset` uses `shutil.move` to move images and matching `.txt` files into `train/`, `val/`, and `test/` subfolders inside your chosen folders. **Always run it on a copy of your dataset or back up first.** Train and val counts are `int(total * ratio)`; all remaining images go into `test/` (so ensure Train % + Val % ≤ 100; the Test % spin box does not separately truncate the remainder).
- **Random split seed**: `split_dataset` calls `random.shuffle` without a fixed seed, so splits differ across runs unless you seed Python's `random` module yourself.
- **VOC class names**: `yolotxt_to_voc` writes `<name>class_<id></name>` from numeric YOLO IDs and sets bounding-box pixel coordinates from image dimensions.

## Offline Tests (No API Key Required)

```bash
python -m unittest discover -s tests -v
```

A GitHub Actions workflow (`.github/workflows/tests.yml`) runs the offline test suite on Windows and Ubuntu with Python 3.11 and 3.12.



The test suite checks SHA-256 provenance of core files, regex parsing, class-aware NMS defaults (`0.5` vs `0.6`), YOLO export scaling and formatting, VOC XML generation, mocked `LabelingWorker` request payloads and signal emission, and the pilot coordinate-order CLI on `examples/pilot_order_demo.json`.

## Building a Standalone Executable (Optional)

```bash
pip install pyinstaller
pyinstaller --noconfirm --windowed --name AutoLabelingTool main.py
```

## Repository Layout

```text
.
├── main.py                      # Original v3.3 PySide6 GUI (unmodified)
├── logic.py                     # Bytecode-verified v3.3 worker and dataset helpers (unmodified)
├── logic_v34_20260326.py        # Later 2026-03-26 logic source revision (unmodified)
├── styles.py                    # Qt stylesheet (unmodified)
├── run_v34.py                   # Launcher for logic_v34_20260326.py (no original files changed)
├── tools/
│   └── check_coordinate_order.py# Offline xyxy/yxyx pilot calibration CLI (stdlib only)
├── examples/
│   └── pilot_order_demo.json    # Synthetic demo input for the calibration CLI
├── tests/
│   └── test_offline.py          # Offline unit tests (mocked HTTP, stdlib unittest)
├── docs/
│   ├── screenshot.png           # GUI screenshot (API key field empty)
│   ├── USER_GUIDE_zh.md         # Detailed Chinese user guide
│   └── PROVENANCE.md            # Version provenance, bytecode reconciliation and hashes
├── SHA256SUMS.txt               # SHA-256 of the four original source files
├── requirements.txt
├── CITATION.cff
└── LICENSE                      # MIT License
```

## What Is Not Included (and Why)

- **No API keys or credentials**: none are stored in the code or this repository. Enter your own key in the GUI at runtime. Never commit `.env` files containing real keys (`.gitignore` blocks them by default).
- **Third-party package binaries**: `PySide6` (Qt, LGPL-3.0 / GPL-3.0 / commercial dual licensing), `requests` (Apache-2.0), and `Pillow` (MIT-CMU) are installed from PyPI under their own licenses and are not redistributed inside this repository.
- **Benchmark images and labels**: the crop-weed benchmark images used in the paper belong to their respective datasets and licences (e.g. CWC / Weed-AI under CC BY 4.0 and CottonWeedDet12), so they are not bundled here. See the paper's Data Availability statement for public source links (`https://github.com/RuiXing123/PDT_CWC_YOLO-DP`, `https://huggingface.co/datasets/qwer0213/CWC_dataset`, `https://zenodo.org/records/7535814`).
- **Full offline calibration pipeline scripts**: extended evaluation scripts and raw responses for the paper's experiments are archived in the paper's `supplementary_files.zip`.

## Privacy, Cost and Responsible Use

- Selected images are encoded as base64 and sent to the `base_url` you configure. Do not upload private, confidential, or third-party-restricted images unless you have permission and accept the provider's data policy.
- API calls consume paid provider tokens; default-thinking models may use substantially more reasoning tokens per image than non-thinking modes. Monitor your provider balance and rate limits.
- Automatic labels are proposals for pre-annotation. Review boxes manually (especially species identity on unseen or multi-species imagery) before using labels for training or agronomic decisions.

## Citation

If you use this software, please cite the accompanying manuscript (metadata also provided in `CITATION.cff`):

```bibtex
@article{zhu2026promptconstrained,
  title   = {A Prompt-Constrained Structured Multimodal LLM Pipeline for High-Recall Open-Vocabulary Object-Detection Annotation},
  author  = {Zhu, Bin and Wang, Qingqing and Zhou, Peng and Chen, Zhaojun and Ding, Xiaolong and Yang, Ru},
  journal = {Signal, Image and Video Processing},
  year    = {2026},
  note    = {Manuscript under revision}
}
```

## License

Released under the [MIT License](LICENSE) (Copyright (c) 2026 Bin Zhu and contributors). Third-party dependencies remain subject to their respective licences.
