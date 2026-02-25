import sys
import os
from pathlib import Path

BASE_DIR = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "lib"))

os.environ["PATH"] = str(BASE_DIR / "lib" / "PyQt5" / "Qt5" / "bin") + ";" + os.environ.get("PATH", "")

from loguru import logger
from config.config import LOG_DIR

logger.add(
    LOG_DIR / "trade_{time}.log",
    rotation="1 day",
    retention="30 days",
    level="INFO",
    encoding="utf-8"
)

from PyQt5.QtWidgets import QApplication
from ui.main_window import MainWindow


def main():
    """主函数"""
    try:
        app = QApplication(sys.argv)
        
        app.setStyle("Fusion")
        
        window = MainWindow()
        window.show()
        
        logger.info("程序启动")
        
        sys.exit(app.exec_())
    except Exception as e:
        logger.error(f"程序异常退出: {e}")
        import traceback
        traceback.print_exc()
        input("按回车键退出...")


if __name__ == "__main__":
    main()
