# 图像自动标注与数据集构建系统（开源版）

一个基于 **PySide6** 的桌面端自动标注工具：调用任意 **OpenAI 兼容接口**的多模态视觉大模型（VLM），按文本类别提示生成边界框，经类别映射与同类非极大值抑制（NMS）后导出 YOLO 标签，并内置数据集划分、YOLO 转 VOC XML 与 LabelImg 人工复核入口。

本仓库是论文 *"A Prompt-Constrained Structured Multimodal LLM Pipeline for High-Recall Open-Vocabulary Object-Detection Annotation"*（*Signal, Image and Video Processing*，修订中）的配套桌面软件开源代码。**四个核心源文件与论文 `supplementary_files.zip` 中的存档文件逐字节一致**（可用 `SHA256SUMS.txt` 核验）。

- English README: [README.md](README.md)
- 详细图文使用手册与避坑说明: [docs/USER_GUIDE_zh.md](docs/USER_GUIDE_zh.md)
- 版本溯源与字节码核验说明: [docs/PROVENANCE.md](docs/PROVENANCE.md)

![软件界面](docs/screenshot.png)

## 功能一览

- **单张 / 批量自动标注**：后台 `QThread` 线程请求接口，不卡死主界面，带进度条、实时日志与“停止”按钮。
- **类别映射与 NMS**：在表格中维护“模型识别名称 → YOLO 类别 ID”映射，支持精确与子串匹配，按同类 IoU 阈值做 NMS 去重，导出标准 YOLO 归一化标签。
- **可视化预览**：右侧画布叠加绘制彩色边界框与类别标签，保存带框预览图。
- **数据集工具**：一键划分 Train / Val / Test 目录、YOLO TXT 转 Pascal VOC XML。
- **人工复核衔接**：选择本地 LabelImg 可执行文件路径后直接唤起，进行人工修改与质检。
- **双版本逻辑完整保留**：既包含与 v3.3 打包字节码核验一致的 `logic.py`，也保留打包后 11 分钟保存的 `logic_v34_20260326.py` 源码修订版，并附带不覆盖原文件的启动器 `run_v34.py`。

## ⚠️ 使用前必看：坐标顺序（`xyxy` 与 `yxyx`）

原始 GUI（v3.3/v3.4）提示词要求模型返回 `[ymin, xmin, ymax, xmax, 类别名称]`，并按 **y 在前（`yxyx`）** 解析四个坐标值。但我们在 1,246 张作物/杂草图像上的受控实验表明：**模型实际输出的坐标顺序取决于具体模型和解码设置，未必服从提示词里写的顺序**：

- 非思考模式的 `qwen3-vl-plus`（界面默认填写的历史模型名）在该提示词下倾向于输出 **`xyxy`**（x 在前），若直接按 `yxyx` 解释会导致框的横纵坐标颠倒。
- `doubao-seed-2-0-pro-260215` 和 Seed 2.0 Lite 原生按 **`yxyx`** 输出。
- `qwen3.5-flash` 关闭思考时原生顺序为 `xyxy`（全量 1,246 张 V1 严格 F1 = 89.85%），开启默认思考后最佳严格语法顺序转为 `yxyx`。

**强烈建议**：在更换模型、后端或思考/解码参数后，先用几十张已有人工标注的图片做小样本试点（pilot）核对坐标顺序，再批量导出标签。仓库内置了纯标准库的离线核验脚本 `tools/check_coordinate_order.py`。为保证与论文中 v3.3 系统完全可复现，原始 `main.py` 和 `logic.py` 未做任何改动。

## 两个逻辑版本的区别与启动方式

| 逻辑文件 | 定位 | 提示词风格 | 温度 | NMS 阈值 | 启动命令 |
| --- | --- | --- | --- | --- | --- |
| `logic.py` | 打包 v3.3 字节码核验重建版（默认） | 完整长指令 `请检测图中所有的[...]` | `0.1` | `0.5` | `python main.py` |
| `logic_v34_20260326.py` | 2026-03-26 21:50 保存的后续源码修订版 | 简短指令 `请检测并将以下对象的位置...` | `0.2` | `0.6` | `python run_v34.py` |

两者发送的请求体均只有 `model`、`messages`、`temperature` 三个键（不传 `max_tokens` 和 `enable_thinking`），HTTP 超时 40 秒、最多重试 3 次、限流时等待 5 秒、批量图片间隔 2 秒。`run_v34.py` 通过 `sys.modules` 预先绑定模块的方式运行 v3.4 逻辑，**无需把 `logic_v34_20260326.py` 改名覆盖 `logic.py`**。

## 安装与运行

### 环境要求

- Python **3.10 及以上**（推荐 3.11 或 3.12；原始打包环境为 Python 3.11）
- 第三方库：`PySide6`、`requests`、`Pillow`（已写入 `requirements.txt`）

### 三步启动

```bash
# 1. 克隆仓库（或直接下载 ZIP 解压）
git clone https://github.com/<你的用户名>/<仓库名>.git
cd <仓库名>

# 2. 建议创建虚拟环境并安装依赖
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate
pip install -r requirements.txt

# 3. 启动图形界面
python main.py        # 运行 v3.3 字节码核验逻辑（默认）
# 或
python run_v34.py     # 运行 2026-03-26 v3.4 逻辑
```

**API 配置**：界面左侧“系统配置”中填入平台 URL（OpenAI 兼容的 `/v1` 根地址，程序会自动拼接 `/chat/completions`）、你自己的 API Key（密码框隐藏显示）和模型名称。默认的 `https://www.dmxapi.cn/v1` 与 `qwen3-vl-plus` 只是可编辑的初始文本，可以直接改成你使用的平台（如官方模型兼容接口）和模型 ID。

## 基本使用流程

1. **填写类别映射**：在“检测类别映射”表中填写“模型识别名称”（它会被直接放进提示词的 `[...]` 里让模型识别，也会用来匹配返回的类别文字）和整数 YOLO 类别 ID（`0`、`1`、`2`……）。默认预填了 `行人 -> 0` 演示行，可按需删除或修改。建议一个文件夹只标注单一目标类别或明确的一组目标。
2. **单张标注（单张标注页签）**：选择一张图片、YOLO 标签 `.txt` 保存目录、带框结果图保存目录，点击“开始标注”。
3. **批量标注（批量标注页签）**：选择图片文件夹（自动读取 `.jpg/.png/.jpeg`）、标签目录和结果目录，点击“批量开始”。处理期间可随时点击“停止任务”（当前这张请求结束后停止后续图片）。
4. **小样本坐标顺序核验（强烈推荐）**：先用人工标注好的小样本（例如 5 类各 12 张共 60 张）跑一遍或整理出模型的原始文本回复，然后执行：

   ```bash
   python tools/check_coordinate_order.py examples/pilot_order_demo.json
   # 检查你自己的试点数据（格式见工具文件头部注释）：
   python tools/check_coordinate_order.py my_pilot.json
   ```

   脚本会分别按 `xyxy` 和 `yxyx` 两种顺序解析同一份回复并计算严格五元组 P / R / F1，输出与人工框匹配更好的顺序。
5. **人工复核（LabelImg）**：通过 `pip install labelImg` 或下载其发行版程序安装 LabelImg；在左侧“手动复核 (LabelImg)”中选择 **LabelImg 的可执行文件**（Windows 下选 `labelImg.exe` 或 `labelImg` 启动脚本生成的 exe，不要直接选 `.py` 源码文件，因为程序用 `subprocess.Popen([路径])` 直接启动它），点击“打开 LabelImg”，在 LabelImg 中打开图像目录与标签目录逐张核查修改。

## 内置工具的重要注意事项（避免误操作）

- **数据集划分会“移动”原图和标签，不是复制**：`split_dataset` 内部使用 `shutil.move` 把图像和同名 `.txt` 移入选定图像文件夹与标签文件夹下的 `train/`、`val/`、`test/` 子目录。**请务必先备份数据集，或在数据集副本上执行划分！**
- **划分数量规则**：Train 数量为 `int(总数 × Train%)`，Val 数量为 `int(总数 × Val%)`，**剩余全部归入 Test**（界面上的 Test % 数字框不会单独截断余数；请保证 Train% + Val% ≤ 100，例如 70/20/10）。
- **随机性**：原代码 `random.shuffle` 未固定随机种子，每次划分结果不同；若需可复现划分，请在外部先调用 `random.seed(...)`。
- **原始回复不自动落盘**：`logic.py` 的信号里有 `raw_content`，但原版 `main.py` 只保存 YOLO 标签 `.txt` 和带框预览图，不把模型原始文本写到磁盘（这也是论文中归档 v3.3 历史标签无法回溯原始文本与运行模型 ID 的原因）。
- **VOC 转换的类别名**：YOLO 转 VOC 时 `<name>` 写为 `class_<数字ID>`（例如 `class_0`），框像素坐标根据真实图片宽高换算。

## 运行离线单元测试（无需 API Key、无需联网）

```bash
python -m unittest discover -s tests -v
```

仓库同时附带 GitHub Actions 工作流（`.github/workflows/tests.yml`），会在 Windows 和 Ubuntu 环境、Python 3.11/3.12 版本下自动运行离线测试套件。



测试内容涵盖：核心文件 SHA-256 一致性、五元组/四元组解析、NMS 类别隔离与默认阈值（0.5 与 0.6）、YOLO 归一化导出与 VOC XML 坐标换算、Mock 模拟 HTTP 响应下的 `LabelingWorker` 请求体与信号输出，以及 `tools/check_coordinate_order.py` 示例数据核验。

## 打包为 Windows 可执行程序（可选）

```bash
pip install pyinstaller
pyinstaller --noconfirm --windowed --name AutoLabelingTool main.py
# 如需打包 v3.4 逻辑启动器：
pyinstaller --noconfirm --windowed --name AutoLabelingTool_v34 run_v34.py
```

## 哪些内容没有放进仓库、为什么

- **不包含任何 API Key**：四个核心源文件和仓库内所有文件均已扫描确认不含密钥；运行密钥只在界面输入并在内存中作为 `Bearer` 头发送。
- **不打包第三方库本体**：`PySide6`（LGPL-3.0 / GPL-3.0 / 商业许可）、`requests`（Apache-2.0）、`Pillow`（MIT-CMU）请通过 PyPI 自行安装，遵守各自许可证。
- **不附带论文数据集图像**：论文中的农田杂草/作物数据集受原始数据集版权与 CC BY 4.0 等许可约束，请从论文 Data Availability 列出的公开地址获取（如 `https://github.com/RuiXing123/PDT_CWC_YOLO-DP`、`https://huggingface.co/datasets/qwer0213/CWC_dataset`、`https://zenodo.org/records/7535814`）。
- **不包含个人本机路径或私有日志**：开源目录中无任何个人电脑路径、内部接口密钥或运行账单文件。

## 隐私、计费与合规提示

- 选中的图片会以 base64 形式上传到你填写的 `base_url` 接口服务方；请勿上传涉密或未经授权的图像。
- 调用云端 API 会产生 token 费用；开启模型默认思考（thinking）后，推理 token 消耗可能是非思考模式的数十倍，请留意平台余额与频率限制。
- 本软件输出属于“预标注”建议。物种命名准确率高度依赖模型本身与目标类别范围，在用于模型训练或农艺决策前，请进行人工复核。

## 引用与许可证

如本软件对你的研究有帮助，请引用配套论文（同时支持 GitHub 右侧的 `Cite this repository` / `CITATION.cff`）：

```bibtex
@article{zhu2026promptconstrained,
  title   = {A Prompt-Constrained Structured Multimodal LLM Pipeline for High-Recall Open-Vocabulary Object-Detection Annotation},
  author  = {Zhu, Bin and Wang, Qingqing and Zhou, Peng and Chen, Zhaojun and Ding, Xiaolong and Yang, Ru},
  journal = {Signal, Image and Video Processing},
  year    = {2026},
  note    = {Manuscript under revision}
}
```

代码采用 [MIT 许可证](LICENSE) 开源（Copyright (c) 2026 Bin Zhu and contributors）。