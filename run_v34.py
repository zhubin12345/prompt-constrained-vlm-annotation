# -*- coding: utf-8 -*-
"""Launch the desktop GUI with the 2026-03-26 source revision (logic_v34_20260326.py).

The original files (main.py, logic.py, logic_v34_20260326.py, styles.py) are not
modified. This launcher binds sys.modules["logic"] to logic_v34_20260326 before
main.py performs its `from logic import ...` statements.
"""
import sys

import logic_v34_20260326 as _logic_v34


def main():
    # Redirect `from logic import ...` inside main.py to the v3.4 logic module.
    sys.modules["logic"] = _logic_v34
    from PySide6.QtWidgets import QApplication
    from main import AutoLabelApp

    app = QApplication(sys.argv)
    window = AutoLabelApp()
    window.setWindowTitle("图像自动标注与数据集构建系统 v3.4 (logic 2026-03-26)")
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
