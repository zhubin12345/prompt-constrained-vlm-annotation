STYLES = """
QMainWindow {
    background-color: #f5f7fa;
}

QWidget {
    font-family: 'Segoe UI', 'Roboto', 'Microsoft YaHei', sans-serif;
    font-size: 14px;
    color: #333;
}

QGroupBox {
    border: 2px solid #e0e6ed;
    border-radius: 8px;
    margin-top: 20px;
    background-color: white;
    font-weight: bold;
    color: #2d3436;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 0 10px;
    left: 10px;
}

QLineEdit {
    border: 1px solid #ccc;
    border-radius: 4px;
    padding: 8px;
    background-color: white;
}

QLineEdit:focus {
    border: 2px solid #3498db;
}

QPushButton {
    background-color: #3498db;
    color: white;
    border: none;
    padding: 10px 20px;
    border-radius: 6px;
    font-weight: bold;
}

QPushButton:hover {
    background-color: #2980b9;
}

QPushButton:pressed {
    background-color: #1c5980;
}

QPushButton#utility-btn {
    background-color: #8ed1fc;
    color: #2c3e50;
}

QPushButton#utility-btn:hover {
    background-color: #7abce6;
}

QPushButton#accent-btn {
    background-color: #fab005;
}

QTabWidget::pane {
    border: 1px solid #e0e6ed;
    background: white;
}

QTabBar::tab {
    background: #e0e6ed;
    padding: 10px 20px;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
}

QTabBar::tab:selected {
    background: #3498db;
    color: white;
}

QProgressBar {
    border: 1px solid #ccc;
    border-radius: 5px;
    text-align: center;
}

QProgressBar::chunk {
    background-color: #3498db;
    width: 20px;
}

QTextEdit {
    border: 1px solid #ccc;
    border-radius: 4px;
    background-color: #fdfdfd;
}

QLabel#display-placeholder {
    color: #95a5a6;
    font-size: 18px;
    border: 2px dashed #bdc3c7;
    border-radius: 10px;
    background-color: #f9f9f9;
}
"""
