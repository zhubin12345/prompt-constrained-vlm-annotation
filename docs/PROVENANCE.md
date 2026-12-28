# Provenance, Version Reconciliation and Integrity Hashes

## 1. What the four core files are

The four core files (`main.py`, `logic.py`, `logic_v34_20260326.py`, `styles.py`) are distributed here **byte-for-byte unchanged** from `files/S6_code/` in the manuscript's `supplementary_files.zip`.

### SHA-256 manifest

| File | Bytes | Line endings | SHA-256 |
| --- | ---: | --- | --- |
| `main.py` | 12,453 | LF | `aa24a4211fad93d3b4a850da11547990bc2737c3655886a77b73aed21393e1bb` |
| `logic.py` | 10,970 | LF | `b7c9db07abab9a127363ce11c81f31b1b8e77fc8e5eb01853964b45425682f4e` |
| `logic_v34_20260326.py` | 8,878 | LF | `21d714ea3f8eeeffd70a9bbcd4bec8039c219211faf13fb5202d3ac52a47f70f` |
| `styles.py` | 1,816 | LF | `c4e75a492b0ff612204e842d103701e35f19f792f135f74b9cb76354f4b11527` |

To verify on Linux, macOS, WSL or Git Bash:

```bash
sha256sum -c SHA256SUMS.txt
```

`.gitattributes` marks these four files as `-text` so Git does not convert LF to CRLF on Windows checkout; Git object blobs and checked-out files therefore retain the hashes above.

## 2. How `logic.py` was matched to packaged v3.3

Inspection of the PyInstaller executable bundle of packaged v3.3 (`PYZ-00.pyz`, Python 3.11 code objects, disassembled and compared) showed that the packaged application executed the following logic:

- **Prompt template**: `请检测图中所有的[{cat_names}]。对于每个目标，必须按以下格式返回: [ymin, xmin, ymax, xmax, 类别名称]。坐标使用0-1000归一化，确保框选紧凑准确。直接输出结果列表，不要有额外解释。`
- **Request payload**: keys `model`, `messages`, `temperature` only, `temperature = 0.1` (no `max_tokens` and no `enable_thinking` override).
- **Retries and timeouts**: `timeout=40`, 3 attempts, 5 s sleep on rate-limit responses, 2 s sleep on other request exceptions, 2.0 s pause between batch images.
- **NMS**: class-aware, area-descending order, no confidence scores, default `threshold = 0.5`.
- **Mapping and scaling**: regex extraction of `[y1, x1, y2, x2, label]` five-tuples, exact-then-substring `cat_map` matching; worker scales values to 0–1000 when `all(v <= 1.1)`; `save_yolo_label_multi` divides by 1000 when any coordinate exceeds `1.1` and writes YOLO values with `:.6f`.
- **GUI file output**: `main.py` (SHA-256 above, saved 74 s before the PyInstaller build) writes YOLO `.txt` labels via `save_yolo_label_multi` and preview images via `QPixmap.save`.

`logic.py` is the source reconstruction whose function line offsets, constants, default arguments, regular expressions, log strings and control flow were verified against the packaged disassembly and behavior tests. `styles.py` supplies the Qt stylesheet.

## 3. What `logic_v34_20260326.py` is

The file that had been copied next to `main.py` in earlier archives was actually a later source file saved on **2026-03-26 at 21:50**, about 11 minutes **after** the v3.3 executable build. Compared with `logic.py` it uses:

- a shorter prompt (`请检测并将以下对象的位置以[ymin, xmin, ymax, xmax, 类别名称]列表格式返回: {cat_names}`),
- `temperature = 0.2`, and
- `nms(..., threshold = 0.6)`.

It is preserved unchanged as `logic_v34_20260326.py` so that neither version is lost or conflated with packaged v3.3. `run_v34.py` lets you run this revision without renaming or editing any of the four original files.

## 4. Why archived v3.3 model IDs are labelled "Archived v3.3" in the paper

`main.py` sets editable GUI defaults `base_url = "https://www.dmxapi.cn/v1"` and `model_name = "qwen3-vl-plus"`, and builds `cat_map` from the GUI category table. However, neither `model_name` nor `base_url` is written into exported YOLO `.txt` files or into a persistent run log, and the emitted `raw_content` string is not saved to disk by `handle_result`.

Consequently, historical labels produced before source-level logging was added cannot by themselves prove which backend model ID generated them (interface screenshots show editable text fields, which are not run identifiers). The manuscript and tables therefore label those historical labels `Archived v3.3` (packaged v3.3 behaviour) and evaluate documented model IDs directly in controlled runs. This repository keeps that historical behaviour faithful rather than silently adding fields to the verified files.

## 5. Provenance of the added files in this repository

`run_v34.py`, `tools/check_coordinate_order.py`, `tests/test_offline.py`, the README files, and the contents of `docs/` were prepared for the open-source release to make installation, usage, and pilot coordinate-order checking convenient. They are new files and do not alter the computational logic of any archived file.
