import sys
import os
import subprocess
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                             QGroupBox, QLabel, QLineEdit, QPushButton, QTabWidget, 
                             QProgressBar, QTextEdit, QFileDialog, QSpinBox, QTableWidget, QTableWidgetItem, QHeaderView)
from PySide6.QtGui import QPixmap, QPainter, QColor, QPen, QFont
from PySide6.QtCore import Qt, QSize, QPoint
from styles import STYLES
from logic import LabelingWorker, split_dataset, yolotxt_to_voc, save_yolo_label_multi

class ImageBox(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setObjectName("display-placeholder")
        self.setText("识别结果将显示在此处")
        self.current_pixmap = None
        self.boxes = []

    def set_image(self, path, boxes=[]):
        self.current_pixmap = QPixmap(path)
        self.boxes = boxes
        self.update_display()

    def update_display(self):
        if not self.current_pixmap: return
        scaled_pix = self.current_pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        sw, sh = scaled_pix.width(), scaled_pix.height()
        painter = QPainter(scaled_pix)
        
        colors = [QColor(255, 176, 5), QColor(0, 255, 0), QColor(0, 0, 255), QColor(255, 0, 0), QColor(255, 0, 255), QColor(0, 255, 255)]
        unique_labels = sorted(list(set(box[4] for box in self.boxes)))
        label_colors = {label: colors[i % len(colors)] for i, label in enumerate(unique_labels)}
        
        for box in self.boxes:
            ymin, xmin, ymax, xmax, label = box
            color = label_colors.get(label, colors[0])
            painter.setPen(QPen(color, 3))
            painter.setFont(QFont("Arial", 12, QFont.Bold))
            x, y = (xmin/1000.0)*sw, (ymin/1000.0)*sh
            w, h = ((xmax-xmin)/1000.0)*sw, ((ymax-ymin)/1000.0)*sh
            painter.drawRect(x, y, w, h)
            painter.setBrush(QColor(color.red(), color.green(), color.blue(), 40))
            painter.drawRect(x, y, w, h)
            painter.setBrush(Qt.NoBrush)
            painter.drawText(x, y-5, label)
        painter.end()
        self.setPixmap(scaled_pix)

class AutoLabelApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.worker = None
        self.setWindowTitle("图像自动标注与数据集构建系统 v3.3")
        self.setMinimumSize(1200, 950)
        self.setStyleSheet(STYLES)
        
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)
        
        left_sidebar = QVBoxLayout()
        main_layout.addLayout(left_sidebar, 1)
        
        # System Config
        sys_config = QGroupBox("系统配置")
        sys_layout = QVBoxLayout(sys_config)
        self.base_url = self.create_field(sys_layout, "平台 URL:", "https://www.dmxapi.cn/v1")
        self.api_key = self.create_field(sys_layout, "API Key:", "")
        self.api_key.setEchoMode(QLineEdit.Password)
        self.model_name = self.create_field(sys_layout, "模型名称:", "qwen3-vl-plus")
        left_sidebar.addWidget(sys_config)
        
        # Category Table
        cat_group = QGroupBox("检测类别映射")
        cat_layout = QVBoxLayout(cat_group)
        self.cat_table = QTableWidget(0, 2)
        self.cat_table.setHorizontalHeaderLabels(["模型识别名称", "YOLO 类别 ID"])
        self.cat_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.cat_table.setFixedHeight(150)
        cat_layout.addWidget(self.cat_table)
        cat_ctrl = QHBoxLayout()
        btn_add = QPushButton("添加类别"); btn_add.clicked.connect(self.add_category); cat_ctrl.addWidget(btn_add)
        btn_del = QPushButton("删除选中"); btn_del.clicked.connect(self.del_category); cat_ctrl.addWidget(btn_del)
        cat_layout.addLayout(cat_ctrl)
        left_sidebar.addWidget(cat_group)
        self.add_category("行人", "0")
        
        split_group = QGroupBox("数据集划分")
        split_layout = QVBoxLayout(split_group)
        self.split_img_p = self.create_file_field(split_layout, "图像文件夹:", "选择")
        self.split_lbl_p = self.create_file_field(split_layout, "标签文件夹:", "选择")
        r_lay = QHBoxLayout()
        self.train_s = self.create_spin(r_lay, "Train %", 70); self.val_s = self.create_spin(r_lay, "Val %", 20); self.test_s = self.create_spin(r_lay, "Test %", 10)
        split_layout.addLayout(r_lay)
        self.btn_split = QPushButton("执行划分"); self.btn_split.clicked.connect(self.run_split); split_layout.addWidget(self.btn_split)
        left_sidebar.addWidget(split_group)
        
        # Conversion
        conv_group = QGroupBox("格式转换 (TXT -> VOC)")
        conv_layout = QVBoxLayout(conv_group)
        conv_layout.addWidget(QLabel("<font color='gray' size='2'>* 注意: 转换需读取图像以计算宽高像素</font>"))
        self.cv_img = self.create_file_field(conv_layout, "图像文件夹:", "选择")
        self.cv_txt = self.create_file_field(conv_layout, "TXT 文件夹:", "选择")
        self.cv_voc = self.create_file_field(conv_layout, "VOC 保存:", "选择")
        self.btn_cv = QPushButton("开始转换格式"); self.btn_cv.clicked.connect(self.run_conversion); self.btn_cv.setObjectName("utility-btn"); conv_layout.addWidget(self.btn_cv)
        left_sidebar.addWidget(conv_group)

        # LabelImg
        rev_group = QGroupBox("手动复核 (LabelImg)")
        rev_lay = QVBoxLayout(rev_group)
        self.l_path = self.create_file_field(rev_lay, "程序路径:", "选择")
        btn_li = QPushButton("打开 LabelImg"); btn_li.clicked.connect(self.open_labelimg); btn_li.setObjectName("utility-btn")
        rev_lay.addWidget(btn_li)
        left_sidebar.addStretch(); left_sidebar.addWidget(rev_group)
        
        right_panel = QVBoxLayout()
        main_layout.addLayout(right_panel, 2)
        self.img_box = ImageBox(); right_panel.addWidget(self.img_box, 1)
        self.tabs = QTabWidget(); right_panel.addWidget(self.tabs)
        
        tab1 = QWidget(); l1 = QVBoxLayout(tab1); g1 = QGroupBox("单张标注设置"); gl1 = QVBoxLayout(g1)
        self.s_img = self.create_file_field(gl1, "选择图像:", "文件", True)
        self.s_lbl_dir = self.create_file_field(gl1, "标签保存:", "目录")
        self.s_res_dir = self.create_file_field(gl1, "结果保存:", "目录")
        l1.addWidget(g1)
        cl1 = QHBoxLayout(); self.btn_ss = QPushButton("开始标注"); self.btn_st = QPushButton("停止")
        self.btn_ss.clicked.connect(lambda: self.start_labeling("single"))
        self.btn_st.setEnabled(False); self.btn_st.setObjectName("accent-btn"); self.btn_st.clicked.connect(self.stop_labeling)
        cl1.addStretch(); cl1.addWidget(self.btn_ss); cl1.addWidget(self.btn_st); cl1.addStretch()
        l1.addLayout(cl1); self.tabs.addTab(tab1, "单张标注")
        
        tab2 = QWidget(); l2 = QVBoxLayout(tab2); g2 = QGroupBox("批量标注设置"); gl2 = QVBoxLayout(g2)
        self.b_dir = self.create_file_field(gl2, "图像目录:", "目录")
        self.b_lbl_dir = self.create_file_field(gl2, "标签目录:", "目录")
        self.b_res_dir = self.create_file_field(gl2, "结果目录:", "目录")
        l2.addWidget(g2)
        self.b_info = QLabel("等待处理任务..."); self.b_info.setAlignment(Qt.AlignCenter); l2.addWidget(self.b_info)
        cl2 = QHBoxLayout(); self.btn_bs = QPushButton("批量开始"); self.btn_bt = QPushButton("停止任务")
        self.btn_bs.clicked.connect(lambda: self.start_labeling("batch"))
        self.btn_bt.setEnabled(False); self.btn_bt.setObjectName("accent-btn"); self.btn_bt.clicked.connect(self.stop_labeling)
        cl2.addStretch(); cl2.addWidget(self.btn_bs); cl2.addWidget(self.btn_bt); cl2.addStretch()
        l2.addLayout(cl2); self.tabs.addTab(tab2, "批量标注")
        
        self.progress = QProgressBar(); right_panel.addWidget(self.progress)
        self.log_out = QTextEdit(); self.log_out.setReadOnly(True); self.log_out.setMaximumHeight(150); right_panel.addWidget(self.log_out)
        self.btn_clr = QPushButton("清空日志"); self.btn_clr.setFixedWidth(100); self.btn_clr.clicked.connect(self.log_out.clear); right_panel.addWidget(self.btn_clr, 0, Qt.AlignRight)

    def add_category(self, name="", tid=""):
        row = self.cat_table.rowCount(); self.cat_table.insertRow(row)
        self.cat_table.setItem(row, 0, QTableWidgetItem(name)); self.cat_table.setItem(row, 1, QTableWidgetItem(tid))
    def del_category(self): self.cat_table.removeRow(self.cat_table.currentRow())
    def create_field(self, l, txt, d=""):
        h = QHBoxLayout(); lb = QLabel(txt); lb.setFixedWidth(120); h.addWidget(lb); f = QLineEdit(d); h.addWidget(f); l.addLayout(h); return f
    def create_file_field(self, l, txt, bt, is_f=False):
        h = QHBoxLayout(); lb = QLabel(txt); lb.setFixedWidth(120); h.addWidget(lb); f = QLineEdit(); h.addWidget(f); b = QPushButton(bt); b.clicked.connect(lambda: self.select_p(f, is_f)); h.addWidget(b); l.addLayout(h); return f
    def create_spin(self, l, txt, v): l.addWidget(QLabel(txt)); s = QSpinBox(); s.setValue(v); l.addWidget(s); return s
    def select_p(self, f, is_f):
        p = QFileDialog.getOpenFileName(self, "选文件")[0] if is_f else QFileDialog.getExistingDirectory(self, "选目录")
        if p: f.setText(p)

    def start_labeling(self, mode):
        cat_map = {}
        for r in range(self.cat_table.rowCount()):
            it0, it1 = self.cat_table.item(r, 0), self.cat_table.item(r, 1)
            if it0 and it1:
                n, t = it0.text().strip(), it1.text().strip()
                if n and t: cat_map[n] = int(t)
        config = {"base_url": self.base_url.text(), "api_key": self.api_key.text(), "model_name": self.model_name.text(), "cat_map": cat_map}
        if not config["api_key"] or not cat_map: self.log_out.append("> 错误: 请配置 API Key 和 类别映射"); return
        files = []
        if mode == "single":
            img = self.s_img.text(); 
            if os.path.exists(img): files = [img]
        else:
            d = self.b_dir.text(); 
            if os.path.exists(d): files = [os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(('.jpg','.png','.jpeg'))]
        if not files: self.log_out.append("> 错误: 无找到图像"); return
        self.btn_ss.setEnabled(False); self.btn_bs.setEnabled(False); self.btn_st.setEnabled(True); self.btn_bt.setEnabled(True)
        self.worker = LabelingWorker(mode, config, files)
        self.worker.progress.connect(self.progress.setValue); self.worker.log.connect(lambda m: self.log_out.append(f"> {m}")); self.worker.result_ready.connect(self.handle_result); self.worker.finished.connect(self.on_fin); self.worker.start()

    def handle_result(self, res):
        lbl_dir = self.s_lbl_dir.text() if self.tabs.currentIndex() == 0 else self.b_lbl_dir.text()
        if lbl_dir: save_yolo_label_multi(res["file"], res["boxes_with_ids"], lbl_dir)
        self.img_box.set_image(res["file"], res["display_boxes"])
        res_dir = self.s_res_dir.text() if self.tabs.currentIndex() == 0 else self.b_res_dir.text()
        if res_dir:
            if not os.path.exists(res_dir): os.makedirs(res_dir)
            if self.img_box.pixmap(): self.img_box.pixmap().save(os.path.join(res_dir, os.path.basename(res["file"])))

    def stop_labeling(self):
        if self.worker: self.worker.stop(); self.log_out.append("> 正在停止任务...")
    def on_fin(self): self.btn_ss.setEnabled(True); self.btn_bs.setEnabled(True); self.btn_st.setEnabled(False); self.btn_bt.setEnabled(False); self.log_out.append("> 任务完毕")
    def run_split(self): split_dataset(self.split_img_p.text(), self.split_lbl_p.text(), self.train_s.value(), self.val_s.value(), self.test_s.value(), lambda m: self.log_out.append(f"> {m}"))
    def run_conversion(self): yolotxt_to_voc(self.cv_img.text(), self.cv_txt.text(), self.cv_voc.text(), lambda m: self.log_out.append(f"> {m}"))
    def open_labelimg(self):
        p = self.l_path.text(); 
        if p and os.path.exists(p): subprocess.Popen([p])

if __name__ == "__main__":
    app = QApplication(sys.argv); window = AutoLabelApp(); window.show(); sys.exit(app.exec())
