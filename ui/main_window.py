import sys
import json
from pathlib import Path
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTabWidget, QLabel, QPushButton, QLineEdit,
    QTextEdit, QTableWidget, QTableWidgetItem,
    QGroupBox, QComboBox, QSpinBox, QDoubleSpinBox,
    QSplitter, QFrame, QMessageBox, QHeaderView,
    QDateEdit, QCheckBox, QListWidget, QListWidgetItem,
    QScrollArea
)
from PyQt5.QtCore import Qt, QDate, QThread, pyqtSignal
from PyQt5.QtGui import QFont, QColor
from datetime import datetime
from typing import Optional, Dict, Any, List
from loguru import logger
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import pandas as pd

from modules.query import DataFetcher, StockVisualizer
from modules.strategy import TrendStrategy, AIAnalyzer
from modules.trade import QMTTrader, PositionManager
from modules.backtest import BacktestPanel
from modules.data import DataManager
from config.config import TRADING_CONFIG, CACHE_DIR


class ChartCanvas(FigureCanvas):
    """图表画布"""
    
    def __init__(self, figsize=(12, 8), parent=None):
        self.fig = Figure(figsize=figsize, dpi=100)
        super().__init__(self.fig)
        self.setParent(parent)
    
    def clear(self):
        self.fig.clear()
        self.draw()


class WorkerThread(QThread):
    """后台工作线程"""
    finished = pyqtSignal(object)
    error = pyqtSignal(str)
    
    def __init__(self, func, *args, **kwargs):
        super().__init__()
        self.func = func
        self.args = args
        self.kwargs = kwargs
    
    def run(self):
        try:
            result = self.func(*self.args, **self.kwargs)
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(str(e))


class MainWindow(QMainWindow):
    """主窗口"""
    
    MAX_RECENT_STOCKS = 10
    
    def __init__(self):
        super().__init__()
        
        self.data_fetcher = DataFetcher()
        self.visualizer = StockVisualizer()
        self.strategy = TrendStrategy()
        self.ai_analyzer = AIAnalyzer()
        self.trader = QMTTrader()
        self.position_manager = PositionManager(self.trader)
        self.data_manager = DataManager()
        
        self.current_stock_code = None
        self.current_stock_name = None
        self.current_df = None
        self.recent_stocks: List[Dict[str, str]] = []
        
        self._init_ui()
        self._load_history()
        self._connect_signals()
        
        logger.info("程序启动成功")
    
    def _load_history(self):
        """加载历史记录"""
        history = self.data_manager.get_search_history()
        for item in history:
            self.recent_stocks.append({"code": item["code"], "name": item["name"]})
            self._add_to_recent_list(item["code"], item["name"])
        
        self._load_favorites()
        self._load_sector_leaders()
    
    def _load_favorites(self):
        """加载收藏股票"""
        favorites = self.data_manager.get_favorites()
        self.favorites_table.setRowCount(0)
        
        for item in favorites:
            row = self.favorites_table.rowCount()
            self.favorites_table.insertRow(row)
            
            code_item = QTableWidgetItem(item.get('code', ''))
            code_item.setForeground(QColor("#3498db"))
            self.favorites_table.setItem(row, 0, code_item)
            
            self.favorites_table.setItem(row, 1, QTableWidgetItem(item.get('name', '')))
            
            signal = item.get('signal', '--')
            signal_item = QTableWidgetItem(signal)
            if signal == '买入':
                signal_item.setForeground(QColor("#27ae60"))
            elif signal == '卖出':
                signal_item.setForeground(QColor("#e74c3c"))
            self.favorites_table.setItem(row, 2, signal_item)
            
            ai_score = item.get('ai_score', '--')
            score_item = QTableWidgetItem(str(ai_score) if ai_score else '--')
            if isinstance(ai_score, (int, float)):
                if ai_score >= 70:
                    score_item.setForeground(QColor("#27ae60"))
                elif ai_score >= 50:
                    score_item.setForeground(QColor("#f39c12"))
                else:
                    score_item.setForeground(QColor("#e74c3c"))
            self.favorites_table.setItem(row, 3, score_item)
        
        refresh_time = self.data_manager._load_json(
            self.data_manager.favorites_file.replace('.json', '_refresh_time.json')
        )
        if refresh_time:
            self.refresh_time_label.setText(f"刷新时间: {refresh_time.get('time', '--')}")
    
    def _on_favorite_table_double_clicked(self, row, col):
        """收藏表格双击事件"""
        code_item = self.favorites_table.item(row, 0)
        if code_item:
            code = code_item.text()
            self.stock_input.setText(code)
            self._on_search()
    
    def _refresh_favorites_data(self):
        """刷新收藏股票数据"""
        from datetime import datetime
        favorites = self.data_manager.get_favorites()
        
        for i, item in enumerate(favorites):
            code = item.get('code', '')
            try:
                df = self.data_fetcher.get_daily_data(code)
                if df is not None and len(df) > 0:
                    analysis = self.strategy.analyze(df)
                    ai_details = analysis.get('ai_confidence_details', {})
                    
                    position = analysis['position_signal']['position']
                    signal_map = {
                        'strong_buy': '强烈买入',
                        'buy': '买入',
                        'hold': '持有',
                        'sell': '卖出',
                        'strong_sell': '强烈卖出'
                    }
                    signal = signal_map.get(position, '持有')
                    ai_score = ai_details.get('total_score', 0)
                    price = df['close'].iloc[-1] if len(df) > 0 else 0
                    
                    favorites[i]['signal'] = signal
                    favorites[i]['ai_score'] = ai_score
                    
                    self.data_manager.save_signal_history(code, signal, ai_score, price)
            except Exception as e:
                logger.warning(f"刷新收藏股票 {code} 失败: {e}")
        
        self.data_manager._save_json(self.data_manager.favorites_file, favorites)
        
        refresh_time_data = {"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
        self.data_manager._save_json(
            self.data_manager.favorites_file.replace('.json', '_refresh_time.json'),
            refresh_time_data
        )
        
        self._load_favorites()
        QMessageBox.information(self, "刷新完成", "收藏股票数据已更新")
    
    def _load_sector_leaders(self):
        """加载板块龙头"""
        leaders = self.data_manager.get_sector_leaders()
        self.sector_leaders_data = leaders
        self._display_sector_leaders()
    
    def _display_sector_leaders(self):
        """显示板块龙头"""
        if not hasattr(self, 'sector_leaders_table'):
            return
        
        self.sector_leaders_table.setRowCount(0)
        
        for sector_data in self.sector_leaders_data:
            sector_name = sector_data.get("sector", "")
            sector_desc = sector_data.get("description", "")
            stocks = sector_data.get("stocks", [])
            
            for stock in stocks:
                row = self.sector_leaders_table.rowCount()
                self.sector_leaders_table.insertRow(row)
                
                self.sector_leaders_table.setItem(row, 0, QTableWidgetItem(sector_name))
                
                code_item = QTableWidgetItem(stock.get("code", ""))
                code_item.setForeground(QColor("#3498db"))
                self.sector_leaders_table.setItem(row, 1, code_item)
                
                self.sector_leaders_table.setItem(row, 2, QTableWidgetItem(stock.get("name", "")))
                self.sector_leaders_table.setItem(row, 3, QTableWidgetItem(stock.get("advantage", "")))
    
    def _add_to_recent_list(self, code: str, name: str):
        """添加到最近查询列表控件"""
        if hasattr(self, 'recent_list'):
            for i in range(self.recent_list.count()):
                item = self.recent_list.item(i)
                if item.data(Qt.UserRole) == code:
                    self.recent_list.takeItem(i)
                    break
            
            list_item = QListWidgetItem(f"{code} {name}")
            list_item.setData(Qt.UserRole, code)
            self.recent_list.insertItem(0, list_item)
            
            while self.recent_list.count() > self.MAX_RECENT_STOCKS:
                self.recent_list.takeItem(self.recent_list.count() - 1)
    
    def _init_ui(self):
        """初始化界面"""
        self.setWindowTitle("A股日线趋势交易系统")
        self.setGeometry(100, 100, 1800, 1000)
        
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QHBoxLayout(central_widget)
        
        left_panel = self._create_left_panel()
        main_layout.addWidget(left_panel, stretch=1)
        
        right_panel = self._create_right_panel()
        main_layout.addWidget(right_panel, stretch=2)
    
    def _create_left_panel(self) -> QWidget:
        """创建左侧面板"""
        panel = QWidget()
        panel.setMaximumWidth(320)
        layout = QVBoxLayout(panel)
        
        sector_group = QGroupBox("板块龙头")
        sector_layout = QVBoxLayout(sector_group)
        self.sector_leaders_table = QTableWidget()
        self.sector_leaders_table.setColumnCount(4)
        self.sector_leaders_table.setHorizontalHeaderLabels(["板块", "代码", "名称", "核心优势"])
        self.sector_leaders_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.sector_leaders_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.sector_leaders_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.sector_leaders_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.sector_leaders_table.verticalHeader().setVisible(False)
        self.sector_leaders_table.setMaximumHeight(200)
        self.sector_leaders_table.setStyleSheet("""
            QTableWidget {
                gridline-color: #bdc3c7;
                border: 1px solid #bdc3c7;
                border-radius: 4px;
                font-size: 11px;
            }
            QHeaderView::section {
                background-color: #e74c3c;
                color: white;
                padding: 4px;
                border: none;
                font-weight: bold;
            }
        """)
        self.sector_leaders_table.cellDoubleClicked.connect(self._on_sector_leader_double_clicked)
        sector_layout.addWidget(self.sector_leaders_table)
        layout.addWidget(sector_group)
        
        search_group = QGroupBox("股票查询")
        search_layout = QVBoxLayout(search_group)
        search_layout.setSpacing(3)
        
        type_layout = QHBoxLayout()
        type_layout.addWidget(QLabel("类型:"))
        self.stock_type_combo = QComboBox()
        self.stock_type_combo.addItems(["A股", "ETF"])
        self.stock_type_combo.currentTextChanged.connect(self._on_stock_type_changed)
        type_layout.addWidget(self.stock_type_combo)
        
        self.etf_combo = QComboBox()
        self.etf_combo.setEditable(True)
        self.etf_combo.addItems([
            "510300 - 沪深300ETF",
            "510500 - 中证500ETF",
            "510050 - 上证50ETF",
            "515450 - 红利低波ETF",
            "512880 - 证券ETF",
            "512690 - 酒ETF",
            "512480 - 半导体ETF",
            "512760 - 芯片ETF",
            "159915 - 创业板ETF",
            "159949 - 创业板50ETF",
            "159919 - 沪深300ETF",
            "159922 - 中证500ETF"
        ])
        self.etf_combo.setVisible(False)
        type_layout.addWidget(self.etf_combo)
        type_layout.addStretch()
        search_layout.addLayout(type_layout)
        
        input_layout = QHBoxLayout()
        self.stock_input = QLineEdit()
        self.stock_input.setPlaceholderText("输入股票代码或名称...")
        self.search_btn = QPushButton("查询")
        input_layout.addWidget(self.stock_input)
        input_layout.addWidget(self.search_btn)
        search_layout.addLayout(input_layout)
        
        date_layout = QHBoxLayout()
        date_layout.addWidget(QLabel("日期:"))
        self.start_date = QDateEdit()
        self.start_date.setCalendarPopup(True)
        self.start_date.setDate(QDate.currentDate().addYears(-2))
        self.start_date.setMaximumWidth(100)
        date_layout.addWidget(self.start_date)
        date_layout.addWidget(QLabel("-"))
        self.end_date = QDateEdit()
        self.end_date.setCalendarPopup(True)
        self.end_date.setDate(QDate.currentDate())
        self.end_date.setMaximumWidth(100)
        date_layout.addWidget(self.end_date)
        
        date_layout.addWidget(QLabel("|"))
        self.quick_1month_btn = QPushButton("1月")
        self.quick_1month_btn.setMaximumWidth(35)
        self.quick_3month_btn = QPushButton("3月")
        self.quick_3month_btn.setMaximumWidth(35)
        self.quick_1year_btn = QPushButton("1年")
        self.quick_1year_btn.setMaximumWidth(35)
        self.quick_2year_btn = QPushButton("2年")
        self.quick_2year_btn.setMaximumWidth(35)
        date_layout.addWidget(self.quick_1month_btn)
        date_layout.addWidget(self.quick_3month_btn)
        date_layout.addWidget(self.quick_1year_btn)
        date_layout.addWidget(self.quick_2year_btn)
        date_layout.addStretch()
        search_layout.addLayout(date_layout)
        
        layout.addWidget(search_group)
        
        history_group = QGroupBox("历史记录")
        history_layout = QVBoxLayout(history_group)
        history_layout.setSpacing(3)
        self.recent_list = QListWidget()
        self.recent_list.setMaximumHeight(80)
        self.recent_list.setStyleSheet("""
            QListWidget {
                border: 1px solid #bdc3c7;
                border-radius: 4px;
            }
            QListWidget::item {
                padding: 2px;
                border-bottom: 1px solid #ecf0f1;
            }
            QListWidget::item:hover {
                background-color: #ecf0f1;
            }
            QListWidget::item:selected {
                background-color: #3498db;
                color: #2c3e50;
            }
        """)
        self.recent_list.itemDoubleClicked.connect(self._on_recent_item_double_clicked)
        history_layout.addWidget(self.recent_list)
        
        clear_history_btn = QPushButton("清空")
        clear_history_btn.setMaximumWidth(50)
        clear_history_btn.setStyleSheet("background-color: #e74c3c; color: white;")
        clear_history_btn.clicked.connect(self._clear_history)
        clear_layout = QHBoxLayout()
        clear_layout.addStretch()
        clear_layout.addWidget(clear_history_btn)
        history_layout.addLayout(clear_layout)
        layout.addWidget(history_group)
        
        favorites_group = QGroupBox("收藏栏")
        favorites_layout = QVBoxLayout(favorites_group)
        favorites_layout.setSpacing(3)
        
        self.favorites_table = QTableWidget()
        self.favorites_table.setColumnCount(4)
        self.favorites_table.setHorizontalHeaderLabels(["代码", "名称", "信号", "AI分数"])
        self.favorites_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.favorites_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.favorites_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.favorites_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.favorites_table.verticalHeader().setVisible(False)
        self.favorites_table.setMaximumHeight(120)
        self.favorites_table.setStyleSheet("""
            QTableWidget {
                border: 1px solid #bdc3c7;
                border-radius: 4px;
                gridline-color: #ecf0f1;
            }
            QTableWidget::item {
                padding: 1px;
            }
            QTableWidget::item:selected {
                background-color: #3498db;
                color: #2c3e50;
            }
            QHeaderView::section {
                background-color: #27ae60;
                color: white;
                padding: 2px;
                border: none;
                font-weight: bold;
                font-size: 11px;
            }
        """)
        self.favorites_table.cellDoubleClicked.connect(self._on_favorite_table_double_clicked)
        favorites_layout.addWidget(self.favorites_table)
        
        fav_btn_layout = QHBoxLayout()
        self.add_favorite_btn = QPushButton("收藏")
        self.add_favorite_btn.setMaximumWidth(50)
        self.add_favorite_btn.setStyleSheet("background-color: #27ae60; color: white;")
        self.remove_favorite_btn = QPushButton("移除")
        self.remove_favorite_btn.setMaximumWidth(50)
        self.remove_favorite_btn.setStyleSheet("background-color: #e74c3c; color: white;")
        self.refresh_favorites_btn = QPushButton("刷新")
        self.refresh_favorites_btn.setMaximumWidth(50)
        self.refresh_favorites_btn.setStyleSheet("background-color: #3498db; color: white;")
        self.signal_trend_btn = QPushButton("信号趋势")
        self.signal_trend_btn.setMaximumWidth(70)
        self.signal_trend_btn.setStyleSheet("background-color: #9b59b6; color: white;")
        fav_btn_layout.addWidget(self.add_favorite_btn)
        fav_btn_layout.addWidget(self.remove_favorite_btn)
        fav_btn_layout.addWidget(self.refresh_favorites_btn)
        fav_btn_layout.addWidget(self.signal_trend_btn)
        fav_btn_layout.addStretch()
        favorites_layout.addLayout(fav_btn_layout)
        
        self.refresh_time_label = QLabel("刷新时间: --")
        self.refresh_time_label.setStyleSheet("color: #7f8c8d; font-size: 10px;")
        favorites_layout.addWidget(self.refresh_time_label)
        
        layout.addWidget(favorites_group)
        
        layout.addStretch()
        
        return panel
    
    def _create_strategy_tab(self) -> QWidget:
        """创建策略分析标签页"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        self.strategy_tabs = QTabWidget()
        self.strategy_tabs.setStyleSheet("""
            QTabWidget::pane {
                border: 2px solid #3498db;
                border-radius: 8px;
            }
            QTabBar::tab {
                background: #ecf0f1;
                border: 1px solid #bdc3c7;
                padding: 8px 16px;
                margin-right: 2px;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
            }
            QTabBar::tab:selected {
                background: #3498db;
                color: white;
            }
            QTabBar::tab:hover {
                background: #2980b9;
                color: white;
            }
        """)
        
        indicator_tab = QWidget()
        indicator_layout = QVBoxLayout(indicator_tab)
        self.indicator_table = QTableWidget()
        self.indicator_table.setColumnCount(5)
        self.indicator_table.setHorizontalHeaderLabels(["指标名称", "计算方式", "核心作用", "阈值/判定标准", "判定结果"])
        self.indicator_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.indicator_table.verticalHeader().setVisible(False)
        self.indicator_table.setStyleSheet("""
            QTableWidget {
                gridline-color: #bdc3c7;
                border: 1px solid #bdc3c7;
                border-radius: 4px;
            }
            QHeaderView::section {
                background-color: #3498db;
                color: white;
                padding: 6px;
                border: none;
                font-weight: bold;
            }
        """)
        indicator_layout.addWidget(self.indicator_table)
        self.strategy_tabs.addTab(indicator_tab, "技术指标")
        
        signal_tab = QWidget()
        signal_layout = QVBoxLayout(signal_tab)
        signal_layout.setSpacing(5)
        
        self.signal_conclusion_frame = QFrame()
        self.signal_conclusion_frame.setStyleSheet("""
            QFrame {
                background-color: #ecf0f1;
                border: 2px solid #3498db;
                border-radius: 8px;
                padding: 10px;
            }
        """)
        conclusion_layout = QVBoxLayout(self.signal_conclusion_frame)
        
        self.signal_position_label = QLabel("建议: --")
        self.signal_position_label.setFont(QFont("Microsoft YaHei", 16, QFont.Bold))
        self.signal_position_label.setAlignment(Qt.AlignCenter)
        conclusion_layout.addWidget(self.signal_position_label)
        
        self.signal_confidence_label = QLabel("AI置信度: -- | 等级: --")
        self.signal_confidence_label.setFont(QFont("Microsoft YaHei", 12))
        self.signal_confidence_label.setAlignment(Qt.AlignCenter)
        conclusion_layout.addWidget(self.signal_confidence_label)
        
        self.signal_warning_label = QLabel("")
        self.signal_warning_label.setFont(QFont("Microsoft YaHei", 10))
        self.signal_warning_label.setAlignment(Qt.AlignCenter)
        self.signal_warning_label.setStyleSheet("color: #e74c3c;")
        conclusion_layout.addWidget(self.signal_warning_label)
        
        signal_layout.addWidget(self.signal_conclusion_frame)
        
        self.signal_scroll = QScrollArea()
        self.signal_scroll.setWidgetResizable(True)
        self.signal_scroll.setStyleSheet("QScrollArea { border: none; }")
        
        self.signal_content_widget = QWidget()
        self.signal_content_layout = QVBoxLayout(self.signal_content_widget)
        self.signal_content_layout.setSpacing(8)
        
        self.trend_group = self._create_collapsible_group("📈 趋势分析")
        self.trend_content = QVBoxLayout()
        self.trend_label = QLabel("--")
        self.trend_label.setWordWrap(True)
        self.trend_content.addWidget(self.trend_label)
        self.trend_group.layout().addLayout(self.trend_content)
        self.signal_content_layout.addWidget(self.trend_group)
        
        self.price_group = self._create_collapsible_group("💰 关键价位")
        self.price_content = QVBoxLayout()
        self.price_bar_widget = QWidget()
        self.price_bar_layout = QHBoxLayout(self.price_bar_widget)
        self.price_bar_layout.setContentsMargins(0, 0, 0, 0)
        self.support_bar = QLabel()
        self.support_bar.setStyleSheet("background-color: #27ae60; border-radius: 3px;")
        self.price_bar_layout.addWidget(self.support_bar)
        self.current_price_bar = QLabel()
        self.current_price_bar.setStyleSheet("background-color: #3498db; border-radius: 3px;")
        self.price_bar_layout.addWidget(self.current_price_bar)
        self.resistance_bar = QLabel()
        self.resistance_bar.setStyleSheet("background-color: #e74c3c; border-radius: 3px;")
        self.price_bar_layout.addWidget(self.resistance_bar)
        self.price_content.addWidget(self.price_bar_widget)
        self.price_detail_label = QLabel("--")
        self.price_detail_label.setWordWrap(True)
        self.price_content.addWidget(self.price_detail_label)
        self.price_group.layout().addLayout(self.price_content)
        self.signal_content_layout.addWidget(self.price_group)
        
        self.risk_group = self._create_collapsible_group("⚠️ 风险等级")
        self.risk_content = QVBoxLayout()
        self.risk_label = QLabel("--")
        self.risk_label.setWordWrap(True)
        self.risk_content.addWidget(self.risk_label)
        self.risk_group.layout().addLayout(self.risk_content)
        self.signal_content_layout.addWidget(self.risk_group)
        
        self.volume_group = self._create_collapsible_group("📊 量能分析")
        self.volume_content = QVBoxLayout()
        self.volume_label = QLabel("--")
        self.volume_label.setWordWrap(True)
        self.volume_content.addWidget(self.volume_label)
        self.volume_group.layout().addLayout(self.volume_content)
        self.signal_content_layout.addWidget(self.volume_group)
        
        self.score_group = self._create_collapsible_group("🎯 AI置信度评分")
        self.score_content = QVBoxLayout()
        
        self.score_total_label = QLabel("总分: --")
        self.score_total_label.setFont(QFont("Microsoft YaHei", 12, QFont.Bold))
        self.score_content.addWidget(self.score_total_label)
        
        self.score_bars_widget = QWidget()
        self.score_bars_layout = QVBoxLayout(self.score_bars_widget)
        self.score_bars_layout.setSpacing(4)
        self.score_content.addWidget(self.score_bars_widget)
        
        self.score_group.layout().addLayout(self.score_content)
        self.signal_content_layout.addWidget(self.score_group)
        
        self.signal_content_layout.addStretch()
        
        self.signal_scroll.setWidget(self.signal_content_widget)
        signal_layout.addWidget(self.signal_scroll)
        
        self.analyze_btn = QPushButton("分析当前股票")
        self.analyze_btn.setStyleSheet("""
            QPushButton {
                background-color: #3498db;
                color: white;
                border: none;
                padding: 10px;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
        """)
        signal_layout.addWidget(self.analyze_btn)
        self.strategy_tabs.addTab(signal_tab, "交易信号")
        
        divergence_tab = QWidget()
        divergence_layout = QVBoxLayout(divergence_tab)
        self.divergence_table = QTableWidget()
        self.divergence_table.setColumnCount(5)
        self.divergence_table.setHorizontalHeaderLabels(["分歧类型", "判定条件", "当前状态", "是否满足", "影响程度"])
        self.divergence_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.divergence_table.verticalHeader().setVisible(False)
        self.divergence_table.setStyleSheet("""
            QTableWidget {
                gridline-color: #bdc3c7;
                border: 1px solid #bdc3c7;
                border-radius: 4px;
            }
            QHeaderView::section {
                background-color: #e74c3c;
                color: white;
                padding: 6px;
                border: none;
                font-weight: bold;
            }
        """)
        divergence_layout.addWidget(self.divergence_table)
        self.strategy_tabs.addTab(divergence_tab, "市场分歧")
        
        ai_tab = QWidget()
        ai_layout = QVBoxLayout(ai_tab)
        self.ai_text = QTextEdit()
        self.ai_text.setReadOnly(True)
        self.ai_text.setStyleSheet("""
            QTextEdit {
                border: 1px solid #bdc3c7;
                border-radius: 4px;
                padding: 8px;
                font-size: 13px;
            }
        """)
        ai_layout.addWidget(self.ai_text)
        self.ai_analyze_btn = QPushButton("AI智能分析")
        self.ai_analyze_btn.setStyleSheet("""
            QPushButton {
                background-color: #9b59b6;
                color: white;
                border: none;
                padding: 10px;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #8e44ad;
            }
        """)
        ai_layout.addWidget(self.ai_analyze_btn)
        self.strategy_tabs.addTab(ai_tab, "AI分析")
        
        layout.addWidget(self.strategy_tabs)
        
        return tab
    
    def _create_trade_tab(self) -> QWidget:
        """创建交易操作标签页"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        account_group = QGroupBox("账户信息")
        account_layout = QVBoxLayout(account_group)
        
        self.account_table = QTableWidget()
        self.account_table.setColumnCount(2)
        self.account_table.setHorizontalHeaderLabels(["项目", "金额/数量"])
        self.account_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        account_layout.addWidget(self.account_table)
        
        self.refresh_account_btn = QPushButton("刷新账户")
        account_layout.addWidget(self.refresh_account_btn)
        
        layout.addWidget(account_group)
        
        trade_group = QGroupBox("交易下单")
        trade_layout = QVBoxLayout(trade_group)
        
        type_layout = QHBoxLayout()
        self.trade_type = QComboBox()
        self.trade_type.addItems(["买入", "卖出"])
        self.trade_type.setCurrentText("买入")
        type_layout.addWidget(QLabel("交易类型:"))
        type_layout.addWidget(self.trade_type)
        trade_layout.addLayout(type_layout)
        
        price_layout = QHBoxLayout()
        self.trade_price = QDoubleSpinBox()
        self.trade_price.setDecimals(2)
        self.trade_price.setRange(0.01, 10000)
        self.trade_price.setSingleStep(0.01)
        price_layout.addWidget(QLabel("委托价格:"))
        price_layout.addWidget(self.trade_price)
        trade_layout.addLayout(price_layout)
        
        qty_layout = QHBoxLayout()
        self.trade_qty = QSpinBox()
        self.trade_qty.setRange(100, 1000000)
        self.trade_qty.setSingleStep(100)
        self.trade_qty.setValue(100)
        qty_layout.addWidget(QLabel("委托数量:"))
        qty_layout.addWidget(self.trade_qty)
        trade_layout.addLayout(qty_layout)
        
        self.trade_btn = QPushButton("确认下单")
        self.trade_btn.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold;")
        trade_layout.addWidget(self.trade_btn)
        
        layout.addWidget(trade_group)
        
        order_group = QGroupBox("当日委托")
        order_layout = QVBoxLayout(order_group)
        
        self.order_table = QTableWidget()
        self.order_table.setColumnCount(6)
        self.order_table.setHorizontalHeaderLabels(["代码", "方向", "价格", "数量", "状态", "操作"])
        self.order_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        order_layout.addWidget(self.order_table)
        
        layout.addWidget(order_group)
        
        return tab
    
    def _create_position_tab(self) -> QWidget:
        """创建持仓管理标签页"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        position_group = QGroupBox("当前持仓")
        position_layout = QVBoxLayout(position_group)
        
        self.position_table = QTableWidget()
        self.position_table.setColumnCount(8)
        self.position_table.setHorizontalHeaderLabels([
            "代码", "名称", "数量", "成本", "现价", "市值", "盈亏", "盈亏%"
        ])
        self.position_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        position_layout.addWidget(self.position_table)
        
        btn_layout = QHBoxLayout()
        self.refresh_position_btn = QPushButton("刷新持仓")
        self.sync_position_btn = QPushButton("同步持仓")
        btn_layout.addWidget(self.refresh_position_btn)
        btn_layout.addWidget(self.sync_position_btn)
        position_layout.addLayout(btn_layout)
        
        layout.addWidget(position_group)
        
        history_group = QGroupBox("交易历史")
        history_layout = QVBoxLayout(history_group)
        
        self.history_table = QTableWidget()
        self.history_table.setColumnCount(6)
        self.history_table.setHorizontalHeaderLabels([
            "时间", "代码", "方向", "价格", "数量", "金额"
        ])
        self.history_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        history_layout.addWidget(self.history_table)
        
        layout.addWidget(history_group)
        
        return tab
    
    def _on_sector_leader_double_clicked(self, row, col):
        """板块龙头双击事件"""
        code_item = self.sector_leaders_table.item(row, 1)
        name_item = self.sector_leaders_table.item(row, 2)
        if code_item and name_item:
            code = code_item.text()
            name = name_item.text()
            self.stock_input.setText(code)
            self._on_search()
    
    def _on_recent_item_double_clicked(self, item):
        """历史记录双击事件"""
        code = item.data(Qt.UserRole)
        self.stock_input.setText(code)
        self._on_search()
    
    def _clear_history(self):
        """清空历史记录"""
        self.recent_list.clear()
        self.recent_stocks.clear()
        self.data_manager.clear_search_history()
    
    def _add_to_favorites(self):
        """添加当前股票到收藏"""
        if self.current_stock_code and self.current_stock_name:
            if self.data_manager.add_favorite(self.current_stock_code, self.current_stock_name):
                self._load_favorites()
                QMessageBox.information(self, "成功", f"已收藏 {self.current_stock_code} {self.current_stock_name}")
            else:
                QMessageBox.warning(self, "提示", "该股票已在收藏列表中")
    
    def _remove_from_favorites(self):
        """从收藏中移除"""
        current_row = self.favorites_table.currentRow()
        if current_row >= 0:
            code_item = self.favorites_table.item(current_row, 0)
            if code_item:
                code = code_item.text()
                self.data_manager.remove_favorite(code)
                self._load_favorites()
    
    def _show_signal_trend(self):
        """显示信号趋势图"""
        current_row = self.favorites_table.currentRow()
        if current_row < 0:
            QMessageBox.warning(self, "提示", "请先选择一只股票")
            return
        
        code_item = self.favorites_table.item(current_row, 0)
        name_item = self.favorites_table.item(current_row, 1)
        if not code_item:
            return
        
        code = code_item.text()
        name = name_item.text() if name_item else code
        
        signal_history = self.data_manager.get_signal_history(code, 60)
        
        if not signal_history:
            QMessageBox.warning(self, "提示", f"{code} 暂无信号历史记录，请先刷新数据")
            return
        
        try:
            price_df = self.data_fetcher.get_daily_data(code)
        except:
            price_df = None
        
        self._create_signal_trend_dialog(code, name, signal_history, price_df)
    
    def _create_signal_trend_dialog(self, code: str, name: str, signal_history: list, price_df):
        """创建信号趋势图对话框"""
        from PyQt5.QtWidgets import QDialog, QVBoxLayout, QHBoxLayout, QComboBox, QLabel
        
        dialog = QDialog(self)
        dialog.setWindowTitle(f"{code} {name} - 信号趋势图")
        dialog.setMinimumSize(1000, 700)
        
        layout = QVBoxLayout(dialog)
        
        control_layout = QHBoxLayout()
        period_label = QLabel("显示周期:")
        period_combo = QComboBox()
        period_combo.addItems(["近30天", "近60天", "近90天", "全部"])
        period_combo.setCurrentIndex(1)
        control_layout.addWidget(period_label)
        control_layout.addWidget(period_combo)
        control_layout.addStretch()
        layout.addLayout(control_layout)
        
        canvas = ChartCanvas(figsize=(12, 8), parent=dialog)
        layout.addWidget(canvas)
        
        def update_chart():
            period_map = {"近30天": 30, "近60天": 60, "近90天": 90, "全部": 365}
            days = period_map.get(period_combo.currentText(), 60)
            history = signal_history[-days:] if len(signal_history) > days else signal_history
            self._draw_signal_trend(canvas, code, name, history, price_df)
        
        period_combo.currentTextChanged.connect(update_chart)
        update_chart()
        
        dialog.exec_()
    
    def _draw_signal_trend(self, canvas, code: str, name: str, signal_history: list, price_df):
        """绘制信号趋势图"""
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
        from datetime import datetime
        
        canvas.clear()
        
        dates = [datetime.strptime(h['date'], '%Y-%m-%d') for h in signal_history]
        ai_scores = [h.get('ai_score', 0) for h in signal_history]
        signals = [h.get('signal', '持有') for h in signal_history]
        prices = [h.get('price', 0) for h in signal_history]
        
        signal_values = []
        for s in signals:
            if '强烈买入' in s:
                signal_values.append(2)
            elif '买入' in s:
                signal_values.append(1)
            elif '持有' in s:
                signal_values.append(0)
            elif '卖出' in s:
                signal_values.append(-1)
            elif '强烈卖出' in s:
                signal_values.append(-2)
            else:
                signal_values.append(0)
        
        fig = canvas.fig
        
        if price_df is not None and len(price_df) > 0:
            ax1 = fig.add_subplot(3, 1, 1)
            ax1.plot(price_df['date'], price_df['close'], color='#2E4B88', linewidth=1.5, label='收盘价')
            
            for i, (d, sv, p) in enumerate(zip(dates, signal_values, prices)):
                if sv >= 1:
                    ax1.scatter(d, p, color='#E53E3E', marker='^', s=100, zorder=5, alpha=0.8)
                elif sv <= -1:
                    ax1.scatter(d, p, color='#3182CE', marker='v', s=100, zorder=5, alpha=0.8)
            
            ax1.set_ylabel('价格', fontsize=10)
            ax1.set_title(f'{code} {name} K线与买卖信号', fontsize=12, fontweight='bold')
            ax1.legend(loc='upper left')
            ax1.grid(True, alpha=0.3)
            ax1.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
        else:
            ax1 = fig.add_subplot(3, 1, 1)
            ax1.plot(dates, prices, color='#2E4B88', linewidth=1.5, label='价格')
            ax1.set_ylabel('价格', fontsize=10)
            ax1.set_title(f'{code} {name} 价格走势', fontsize=12, fontweight='bold')
            ax1.legend(loc='upper left')
            ax1.grid(True, alpha=0.3)
        
        ax2 = fig.add_subplot(3, 1, 2)
        colors = ['#38A169' if s >= 60 else '#D69E2E' if s >= 40 else '#E53E3E' for s in ai_scores]
        ax2.bar(dates, ai_scores, color=colors, alpha=0.7, width=0.8)
        ax2.axhline(y=60, color='#38A169', linestyle='--', linewidth=1, label='强势线(60)')
        ax2.axhline(y=40, color='#E53E3E', linestyle='--', linewidth=1, label='弱势线(40)')
        ax2.set_ylabel('AI置信分数', fontsize=10)
        ax2.set_title('AI置信分数趋势', fontsize=11)
        ax2.set_ylim(0, 100)
        ax2.legend(loc='upper left')
        ax2.grid(True, alpha=0.3)
        
        ax3 = fig.add_subplot(3, 1, 3)
        signal_colors = ['#E53E3E' if sv >= 1 else '#3182CE' if sv <= -1 else '#718096' for sv in signal_values]
        ax3.scatter(dates, signal_values, c=signal_colors, s=50, alpha=0.8)
        ax3.plot(dates, signal_values, color='#718096', linewidth=1, alpha=0.5)
        ax3.axhline(y=0, color='#D1D9E6', linestyle='-', linewidth=1)
        ax3.set_yticks([-2, -1, 0, 1, 2])
        ax3.set_yticklabels(['强烈卖出', '卖出', '持有', '买入', '强烈买入'])
        ax3.set_ylabel('信号强度', fontsize=10)
        ax3.set_title('买卖信号变化', fontsize=11)
        ax3.grid(True, alpha=0.3)
        
        fig.tight_layout()
        canvas.draw()
    
    def _create_right_panel(self) -> QWidget:
        """创建右侧面板"""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setSpacing(10)
        
        info_group = QGroupBox("股票信息")
        info_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                font-size: 14px;
                border: 2px solid #3498db;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                color: #3498db;
            }
        """)
        info_layout = QVBoxLayout(info_group)
        
        self.stock_name_label = QLabel("--")
        self.stock_name_label.setFont(QFont("Microsoft YaHei", 18, QFont.Bold))
        self.stock_name_label.setStyleSheet("color: #2c3e50;")
        info_layout.addWidget(self.stock_name_label)
        
        self.stock_price_label = QLabel("--")
        self.stock_price_label.setFont(QFont("Microsoft YaHei", 24, QFont.Bold))
        info_layout.addWidget(self.stock_price_label)
        
        self.stock_change_label = QLabel("--")
        self.stock_change_label.setFont(QFont("Microsoft YaHei", 14))
        info_layout.addWidget(self.stock_change_label)
        
        cards_layout = QHBoxLayout()
        
        self.volume_card = self._create_info_card("成交量", "--")
        cards_layout.addWidget(self.volume_card)
        
        self.amount_card = self._create_info_card("成交额", "--")
        cards_layout.addWidget(self.amount_card)
        
        self.high_card = self._create_info_card("最高", "--")
        cards_layout.addWidget(self.high_card)
        
        self.low_card = self._create_info_card("最低", "--")
        cards_layout.addWidget(self.low_card)
        
        info_layout.addLayout(cards_layout)
        
        self.data_source_label = QLabel("数据源: --")
        self.data_source_label.setStyleSheet("color: #7f8c8d; font-size: 11px;")
        info_layout.addWidget(self.data_source_label)
        
        layout.addWidget(info_group)
        
        self.tabs = QTabWidget()
        
        kline_tab = QWidget()
        kline_layout = QVBoxLayout(kline_tab)
        
        toolbar_layout = QHBoxLayout()
        
        self.show_kline_btn = QPushButton("显示K线图")
        self.show_kline_btn.setStyleSheet("""
            QPushButton {
                background-color: #3498db;
                color: white;
                border: none;
                padding: 8px 16px;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
        """)
        toolbar_layout.addWidget(self.show_kline_btn)
        
        self.export_btn = QPushButton("导出图片")
        self.export_btn.setStyleSheet("""
            QPushButton {
                background-color: #95a5a6;
                color: white;
                border: none;
                padding: 8px 16px;
                border-radius: 4px;
            }
            QPushButton:hover {
                background-color: #7f8c8d;
            }
        """)
        toolbar_layout.addWidget(self.export_btn)
        
        toolbar_layout.addStretch()
        
        ma_label = QLabel("均线:")
        ma_label.setStyleSheet("font-weight: bold;")
        toolbar_layout.addWidget(ma_label)
        
        self.ma5_btn = QPushButton("MA5")
        self.ma5_btn.setCheckable(True)
        self.ma5_btn.setChecked(True)
        self.ma5_btn.setStyleSheet(self._get_ma_button_style("#f39c12"))
        toolbar_layout.addWidget(self.ma5_btn)
        
        self.ma10_btn = QPushButton("MA10")
        self.ma10_btn.setCheckable(True)
        self.ma10_btn.setChecked(True)
        self.ma10_btn.setStyleSheet(self._get_ma_button_style("#1abc9c"))
        toolbar_layout.addWidget(self.ma10_btn)
        
        self.ma20_btn = QPushButton("MA20")
        self.ma20_btn.setCheckable(True)
        self.ma20_btn.setChecked(True)
        self.ma20_btn.setStyleSheet(self._get_ma_button_style("#9b59b6"))
        toolbar_layout.addWidget(self.ma20_btn)
        
        self.ma60_btn = QPushButton("MA60")
        self.ma60_btn.setCheckable(True)
        self.ma60_btn.setChecked(True)
        self.ma60_btn.setStyleSheet(self._get_ma_button_style("#e74c3c"))
        toolbar_layout.addWidget(self.ma60_btn)
        
        toolbar_layout.addSpacing(10)
        
        self.atr_btn = QPushButton("ATR通道")
        self.atr_btn.setCheckable(True)
        self.atr_btn.setChecked(True)
        self.atr_btn.setStyleSheet(self._get_ma_button_style("#3498db"))
        toolbar_layout.addWidget(self.atr_btn)
        
        kline_layout.addLayout(toolbar_layout)
        
        self.kline_info_label = QLabel("悬停K线查看详细数据")
        self.kline_info_label.setStyleSheet("""
            QLabel {
                background-color: #ecf0f1;
                padding: 8px;
                border-radius: 4px;
                font-size: 12px;
            }
        """)
        kline_layout.addWidget(self.kline_info_label)
        
        self.chart_canvas = ChartCanvas(figsize=(20, 8))
        kline_layout.addWidget(self.chart_canvas)
        
        self.tabs.addTab(kline_tab, "K线图")
        
        strategy_tab = self._create_strategy_tab()
        self.tabs.addTab(strategy_tab, "策略分析")
        
        trade_tab = self._create_trade_tab()
        self.tabs.addTab(trade_tab, "交易操作")
        
        position_tab = self._create_position_tab()
        self.tabs.addTab(position_tab, "持仓管理")
        
        self.backtest_panel = BacktestPanel()
        self.tabs.addTab(self.backtest_panel, "回测工具")
        
        layout.addWidget(self.tabs)
        
        return panel
    
    def _create_info_card(self, title: str, value: str) -> QFrame:
        """创建信息卡片"""
        card = QFrame()
        card.setStyleSheet("""
            QFrame {
                background-color: #ecf0f1;
                border-radius: 6px;
                padding: 8px;
            }
        """)
        layout = QVBoxLayout(card)
        layout.setSpacing(2)
        
        title_label = QLabel(title)
        title_label.setStyleSheet("color: #7f8c8d; font-size: 11px;")
        layout.addWidget(title_label)
        
        value_label = QLabel(value)
        value_label.setObjectName("valueLabel")
        value_label.setStyleSheet("font-size: 14px; font-weight: bold; color: #2c3e50;")
        layout.addWidget(value_label)
        
        return card
    
    def _create_collapsible_group(self, title: str) -> QGroupBox:
        """创建可折叠分组"""
        group = QGroupBox(title)
        group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                font-size: 12px;
                border: 1px solid #bdc3c7;
                border-radius: 6px;
                margin-top: 12px;
                padding-top: 8px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                color: #2c3e50;
            }
        """)
        group.setCheckable(True)
        group.setChecked(True)
        layout = QVBoxLayout(group)
        layout.setSpacing(4)
        return group
    
    def _get_ma_button_style(self, color: str) -> str:
        """获取均线按钮样式"""
        return f"""
            QPushButton {{
                background-color: #ecf0f1;
                border: 2px solid {color};
                border-radius: 4px;
                padding: 4px 8px;
                font-size: 11px;
            }}
            QPushButton:checked {{
                background-color: {color};
                color: white;
            }}
            QPushButton:hover {{
                background-color: {color};
                color: white;
            }}
        """
    
    def _connect_signals(self):
        """连接信号"""
        self.search_btn.clicked.connect(self._on_search)
        self.stock_input.returnPressed.connect(self._on_search)
        
        self.quick_1month_btn.clicked.connect(lambda: self._set_quick_date(1))
        self.quick_3month_btn.clicked.connect(lambda: self._set_quick_date(3))
        self.quick_1year_btn.clicked.connect(lambda: self._set_quick_date(12))
        self.quick_2year_btn.clicked.connect(lambda: self._set_quick_date(24))
        
        self.show_kline_btn.clicked.connect(self._show_kline)
        self.export_btn.clicked.connect(self._export_chart)
        
        self.ma5_btn.clicked.connect(self._on_ma_button_changed)
        self.ma10_btn.clicked.connect(self._on_ma_button_changed)
        self.ma20_btn.clicked.connect(self._on_ma_button_changed)
        self.ma60_btn.clicked.connect(self._on_ma_button_changed)
        
        self.atr_btn.clicked.connect(self._on_ma_button_changed)
        
        self.analyze_btn.clicked.connect(self._analyze_stock)
        self.ai_analyze_btn.clicked.connect(self._ai_analyze)
        
        self.trade_btn.clicked.connect(self._place_order)
        self.refresh_account_btn.clicked.connect(self._refresh_account)
        
        self.refresh_position_btn.clicked.connect(self._refresh_positions)
        self.sync_position_btn.clicked.connect(self._sync_positions)
        
        self.add_favorite_btn.clicked.connect(self._add_to_favorites)
        self.remove_favorite_btn.clicked.connect(self._remove_from_favorites)
        self.refresh_favorites_btn.clicked.connect(self._refresh_favorites_data)
        self.signal_trend_btn.clicked.connect(self._show_signal_trend)
    
    def _set_quick_date(self, months: int):
        """设置快捷日期范围
        
        Args:
            months: 月数（1=1个月，3=3个月，12=1年，24=2年）
        """
        self.end_date.setDate(QDate.currentDate())
        self.start_date.setDate(QDate.currentDate().addMonths(-months))
    
    def _on_ma_button_changed(self):
        """MA按钮状态改变时刷新K线图"""
        if self.current_df is not None:
            self._show_kline()
    
    def _export_chart(self):
        """导出K线图"""
        if self.current_df is None:
            return
        
        from PyQt5.QtWidgets import QFileDialog
        file_path, _ = QFileDialog.getSaveFileName(
            self, "导出K线图", 
            f"{self.current_stock_code}_{datetime.now().strftime('%Y%m%d')}.png",
            "PNG图片 (*.png);;JPEG图片 (*.jpg)"
        )
        
        if file_path:
            self.chart_canvas.figure.savefig(file_path, dpi=150, bbox_inches='tight')
            self.kline_info_label.setText(f"图表已导出: {file_path}")
    
    def _on_stock_type_changed(self, stock_type: str):
        """切换股票类型"""
        if stock_type == "ETF":
            self.stock_input.setVisible(False)
            self.etf_combo.setVisible(True)
        else:
            self.stock_input.setVisible(True)
            self.etf_combo.setVisible(False)
    
    def _on_search(self):
        """搜索股票"""
        stock_type = self.stock_type_combo.currentText()
        
        if stock_type == "ETF":
            etf_text = self.etf_combo.currentText()
            keyword = etf_text.split(" - ")[0].strip() if " - " in etf_text else etf_text.strip()
        else:
            keyword = self.stock_input.text().strip()
        
        if not keyword:
            return
        
        results = self.data_fetcher.search_stock(keyword)
        
        if not results:
            self.data_source_label.setText("未找到匹配的股票")
            return
        
        if len(results) == 1:
            self._load_stock_data(results[0]["code"], results[0]["name"])
        else:
            self._load_stock_data(results[0]["code"], results[0]["name"])
    
    def _load_stock_data(self, code: str, name: str):
        """加载股票数据"""
        self.current_stock_code = code
        self.current_stock_name = name
        
        start = self.start_date.date().toString("yyyyMMdd")
        end = self.end_date.date().toString("yyyyMMdd")
        
        self.data_source_label.setText(f"正在加载 {code} {name} 的数据...")
        
        def fetch_data():
            return self.data_fetcher.get_daily_data(code, start, end)
        
        self.worker = WorkerThread(fetch_data)
        self.worker.finished.connect(self._on_data_loaded)
        self.worker.error.connect(lambda e: self.data_source_label.setText(f"加载失败: {e}"))
        self.worker.start()
    
    def _on_data_loaded(self, df):
        """数据加载完成"""
        try:
            if df is None or df.empty:
                self.stock_name_label.setText("未获取到数据")
                return
            
            self.current_df = df
            
            data_source = self.data_fetcher.last_data_source or "未知"
            source_names = {
                "akshare_em": "东方财富(akshare)",
                "akshare_sina": "新浪(akshare)",
                "eastmoney": "东方财富API",
                "sina": "新浪财经API",
                "cache": "本地缓存"
            }
            source_display = source_names.get(data_source, data_source)
            
            latest = df.iloc[-1]
            
            self.stock_name_label.setText(f"{self.current_stock_code} {self.current_stock_name}")
            
            close_price = latest['close']
            self.stock_price_label.setText(f"¥{close_price:.2f}")
            
            pct_change = latest.get('pct_change', 0)
            if pct_change > 0:
                self.stock_price_label.setStyleSheet("color: #e74c3c; font-size: 24px; font-weight: bold;")
                self.stock_change_label.setStyleSheet("color: #e74c3c; font-size: 14px;")
                self.stock_change_label.setText(f"↑ +{pct_change:.2f}%")
            elif pct_change < 0:
                self.stock_price_label.setStyleSheet("color: #27ae60; font-size: 24px; font-weight: bold;")
                self.stock_change_label.setStyleSheet("color: #27ae60; font-size: 14px;")
                self.stock_change_label.setText(f"↓ {pct_change:.2f}%")
            else:
                self.stock_price_label.setStyleSheet("color: #7f8c8d; font-size: 24px; font-weight: bold;")
                self.stock_change_label.setStyleSheet("color: #7f8c8d; font-size: 14px;")
                self.stock_change_label.setText(f"-- {pct_change:.2f}%")
            
            def format_volume(vol):
                if vol >= 1e8:
                    return f"{vol/1e8:.2f}亿"
                elif vol >= 1e4:
                    return f"{vol/1e4:.2f}万"
                else:
                    return f"{vol:.0f}"
            
            volume_label = self.volume_card.findChild(QLabel, "valueLabel")
            if volume_label:
                volume_label.setText(format_volume(latest['volume']))
            
            amount_label = self.amount_card.findChild(QLabel, "valueLabel")
            if amount_label:
                amount_label.setText(format_volume(latest.get('amount', 0)))
            
            high_label = self.high_card.findChild(QLabel, "valueLabel")
            if high_label:
                high_label.setText(f"¥{latest['high']:.2f}")
            
            low_label = self.low_card.findChild(QLabel, "valueLabel")
            if low_label:
                low_label.setText(f"¥{latest['low']:.2f}")
            
            self.data_source_label.setText(f"数据源: {source_display} | 日期: {latest['date'].strftime('%Y-%m-%d')}")
            
            self.data_manager.add_search_history(self.current_stock_code, self.current_stock_name)
            self._add_to_recent_list(self.current_stock_code, self.current_stock_name)
            
            self._show_kline()
            
            self._analyze_stock()
        except Exception as e:
            logger.error(f"数据加载处理失败: {e}")
            import traceback
            traceback.print_exc()
    
    def _show_kline(self):
        """显示K线图"""
        if self.current_df is None:
            return
        
        ma_periods = []
        if self.ma5_btn.isChecked():
            ma_periods.append(5)
        if self.ma10_btn.isChecked():
            ma_periods.append(10)
        if self.ma20_btn.isChecked():
            ma_periods.append(20)
        if self.ma60_btn.isChecked():
            ma_periods.append(60)
        
        show_atr = self.atr_btn.isChecked()
        
        title = f"{self.current_stock_code} {self.current_stock_name} 日K线图"
        
        try:
            self.visualizer.plot_candlestick_on_figure(
                self.current_df,
                self.chart_canvas.fig,
                title=title,
                ma_periods=ma_periods,
                show_volume=True,
                show_atr=show_atr
            )
            self.chart_canvas.draw()
        except Exception as e:
            logger.error(f"绘制K线图失败: {e}")
            self.kline_info_label.setText(f"绘制K线图失败: {e}")
    
    def _analyze_stock(self):
        """分析股票"""
        if self.current_df is None:
            return
        
        analysis = self.strategy.analyze(self.current_df)
        
        if "error" in analysis:
            self.signal_text.setText(f"分析失败: {analysis['error']}")
            return
        
        self.indicator_table.setRowCount(0)
        
        detailed_indicators = analysis.get("detailed_indicators", [])
        for indicator in detailed_indicators:
            row = self.indicator_table.rowCount()
            self.indicator_table.insertRow(row)
            self.indicator_table.setItem(row, 0, QTableWidgetItem(indicator.get("name", "")))
            self.indicator_table.setItem(row, 1, QTableWidgetItem(indicator.get("formula", "")))
            self.indicator_table.setItem(row, 2, QTableWidgetItem(indicator.get("function", "")))
            self.indicator_table.setItem(row, 3, QTableWidgetItem(indicator.get("threshold", "")))
            
            judgment_item = QTableWidgetItem(indicator.get("judgment", ""))
            judgment = indicator.get("judgment", "")
            if "多头" in judgment or "看涨" in judgment or "优质" in judgment or "可持仓" in judgment or "增量" in judgment:
                judgment_item.setForeground(QColor("#27ae60"))
                judgment_item.setBackground(QColor("#d5f4e6"))
            elif "空头" in judgment or "看跌" in judgment or "风险" in judgment or "清仓" in judgment or "缩量" in judgment:
                judgment_item.setForeground(QColor("#e74c3c"))
                judgment_item.setBackground(QColor("#fadbd8"))
            elif "中性" in judgment or "观望" in judgment:
                judgment_item.setForeground(QColor("#f39c12"))
                judgment_item.setBackground(QColor("#fef9e7"))
            self.indicator_table.setItem(row, 4, judgment_item)
        
        self.indicator_table.resizeRowsToContents()
        
        divergence_analysis = analysis.get('divergence_analysis', {})
        divergence_score = divergence_analysis.get('score', 0)
        divergence_level = divergence_analysis.get('level', '未知')
        divergence_decision = divergence_analysis.get('decision', '未知')
        
        self.divergence_table.setRowCount(0)
        
        summary_row = self.divergence_table.rowCount()
        self.divergence_table.insertRow(summary_row)
        self.divergence_table.setItem(summary_row, 0, QTableWidgetItem("综合评分"))
        self.divergence_table.setItem(summary_row, 1, QTableWidgetItem("基于4项分歧指标计算"))
        self.divergence_table.setItem(summary_row, 2, QTableWidgetItem(f"{divergence_score}/4 {'★' * divergence_score}{'☆' * (4 - divergence_score)}"))
        
        satisfied_item = QTableWidgetItem("是" if divergence_score > 0 else "否")
        if divergence_score > 0:
            satisfied_item.setForeground(QColor("#e74c3c"))
            satisfied_item.setBackground(QColor("#fadbd8"))
        else:
            satisfied_item.setForeground(QColor("#27ae60"))
            satisfied_item.setBackground(QColor("#d5f4e6"))
        self.divergence_table.setItem(summary_row, 3, satisfied_item)
        
        level_item = QTableWidgetItem(f"{divergence_level}")
        if divergence_score >= 3:
            level_item.setForeground(QColor("#e74c3c"))
            level_item.setBackground(QColor("#fadbd8"))
        elif divergence_score >= 1:
            level_item.setForeground(QColor("#f39c12"))
            level_item.setBackground(QColor("#fef9e7"))
        else:
            level_item.setForeground(QColor("#27ae60"))
            level_item.setBackground(QColor("#d5f4e6"))
        self.divergence_table.setItem(summary_row, 4, level_item)
        
        for detail in divergence_analysis.get('details', []):
            row = self.divergence_table.rowCount()
            self.divergence_table.insertRow(row)
            self.divergence_table.setItem(row, 0, QTableWidgetItem(detail.get('name', '')))
            self.divergence_table.setItem(row, 1, QTableWidgetItem(detail.get('condition', '')))
            self.divergence_table.setItem(row, 2, QTableWidgetItem(detail.get('current_value', '--')))
            
            satisfied = detail.get('satisfied', '否')
            satisfied_item = QTableWidgetItem(satisfied)
            if satisfied == '是':
                satisfied_item.setForeground(QColor("#e74c3c"))
                satisfied_item.setBackground(QColor("#fadbd8"))
            else:
                satisfied_item.setForeground(QColor("#27ae60"))
                satisfied_item.setBackground(QColor("#d5f4e6"))
            self.divergence_table.setItem(row, 3, satisfied_item)
            
            impact = detail.get('impact', '中等')
            impact_item = QTableWidgetItem(impact)
            if impact in ['高', '严重']:
                impact_item.setForeground(QColor("#e74c3c"))
            elif impact in ['中', '中等']:
                impact_item.setForeground(QColor("#f39c12"))
            else:
                impact_item.setForeground(QColor("#27ae60"))
            self.divergence_table.setItem(row, 4, impact_item)
        
        decision_row = self.divergence_table.rowCount()
        self.divergence_table.insertRow(decision_row)
        self.divergence_table.setItem(decision_row, 0, QTableWidgetItem("交易决策"))
        self.divergence_table.setItem(decision_row, 1, QTableWidgetItem("基于分歧评分的建议"))
        self.divergence_table.setItem(decision_row, 2, QTableWidgetItem(divergence_decision))
        self.divergence_table.setItem(decision_row, 3, QTableWidgetItem("--"))
        self.divergence_table.setItem(decision_row, 4, QTableWidgetItem(divergence_level))
        
        self.divergence_table.resizeRowsToContents()
        
        position = analysis['position_signal']['position']
        score = analysis['position_signal']['score']
        
        position_emoji = {
            'strong_buy': '🟢 强烈买入',
            'buy': '🟢 买入',
            'hold': '🟡 持有',
            'sell': '🔴 卖出',
            'strong_sell': '🔴 强烈卖出'
        }
        position_text = position_emoji.get(position, position)
        
        position_colors = {
            'strong_buy': ('#27ae60', '#d5f4e6'),
            'buy': ('#27ae60', '#d5f4e6'),
            'hold': ('#f39c12', '#fef9e7'),
            'sell': ('#e74c3c', '#fadbd8'),
            'strong_sell': ('#e74c3c', '#fadbd8')
        }
        pos_color, pos_bg = position_colors.get(position, ('#2c3e50', '#ecf0f1'))
        
        self.signal_position_label.setText(f"建议: {position_text}")
        self.signal_position_label.setStyleSheet(f"color: {pos_color}; font-size: 16px; font-weight: bold;")
        
        ai_details = analysis.get('ai_confidence_details', {})
        ai_total = ai_details.get('total_score', 0)
        ai_level = ai_details.get('level', '未知')
        ai_level_desc = ai_details.get('level_desc', '')
        
        self.signal_confidence_label.setText(f"AI置信度: {ai_total}分 | 等级: {ai_level}")
        
        if ai_total < 50:
            self.signal_warning_label.setText("⚠️ 无效信号，不建议操作")
            self.signal_warning_label.setStyleSheet("color: #e74c3c; font-size: 10px; font-weight: bold;")
        elif ai_total < 60:
            self.signal_warning_label.setText("⚠️ 谨慎信号，趋势模糊，观望为主")
            self.signal_warning_label.setStyleSheet("color: #f39c12; font-size: 10px;")
        elif ai_total < 70:
            self.signal_warning_label.setText("📋 合格信号，趋势明确，可轻仓操作")
            self.signal_warning_label.setStyleSheet("color: #3498db; font-size: 10px;")
        elif ai_total < 85:
            self.signal_warning_label.setText("✓ 优质信号，明确看多/看空，可重仓跟进")
            self.signal_warning_label.setStyleSheet("color: #27ae60; font-size: 10px;")
        else:
            self.signal_warning_label.setText("★ 极优信号，强烈看多/看空，胜率极高")
            self.signal_warning_label.setStyleSheet("color: #27ae60; font-size: 10px; font-weight: bold;")
        
        self.trend_label.setText(f"方向: {analysis['trend']}\n强度: {analysis['trend_strength']}")
        
        support_levels = analysis.get('support_levels', [])
        resistance_levels = analysis.get('resistance_levels', [])
        current_price = analysis.get('latest_price', 0)
        
        if support_levels and resistance_levels and current_price > 0:
            min_price = min(support_levels[0] if support_levels else current_price, current_price) * 0.95
            max_price = max(resistance_levels[-1] if resistance_levels else current_price, current_price) * 1.05
            price_range = max_price - min_price
            
            if price_range > 0:
                support_width = max(10, int((support_levels[0] - min_price) / price_range * 100))
                current_width = max(10, int(100 - support_width - ((max_price - current_price) / price_range * 100)))
                resistance_width = max(10, 100 - support_width - current_width)
            else:
                support_width = current_width = resistance_width = 33
        else:
            support_width = current_width = resistance_width = 33
        
        self.support_bar.setFixedWidth(support_width)
        self.support_bar.setMinimumWidth(10)
        self.current_price_bar.setFixedWidth(current_width)
        self.current_price_bar.setMinimumWidth(10)
        self.resistance_bar.setFixedWidth(resistance_width)
        self.resistance_bar.setMinimumWidth(10)
        
        self.price_detail_label.setText(
            f"支撑位: {', '.join([str(x) for x in support_levels])}\n"
            f"当前价: {current_price:.2f}\n"
            f"阻力位: {', '.join([str(x) for x in resistance_levels])}"
        )
        
        self.risk_label.setText(analysis.get('risk_level', '--'))
        
        vol_analysis = analysis.get('volume_analysis', {})
        vol_ratio = vol_analysis.get('vol_ratio_5', 0)
        self.volume_label.setText(
            f"状态: {vol_analysis.get('status', '--')}\n"
            f"量比: {vol_ratio:.2f}"
        )
        
        self.score_total_label.setText(f"总分: {ai_total}分 | 等级: {ai_level} | {ai_level_desc}")
        
        while self.score_bars_layout.count():
            item = self.score_bars_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        
        details = ai_details.get('details', {})
        score_items = [
            ('分线打分', 'trend_alignment', '#9b59b6'),
            ('MA偏离度', 'ma_deviation', '#f39c12'),
            ('量能比值', 'volume_ratio', '#1abc9c'),
            ('近5日涨跌', 'recent_return', '#e67e22'),
            ('胜率历史', 'win_rate', '#3498db')
        ]
        
        for name, key, color in score_items:
            detail = details.get(key, {})
            score_val = detail.get('score', 0)
            max_score = detail.get('max_score', 25)
            weight = detail.get('weight', '--')
            desc = detail.get('description', '')
            
            row_widget = QWidget()
            row_layout = QHBoxLayout(row_widget)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(5)
            
            name_label = QLabel(f"{name}({weight})")
            name_label.setFixedWidth(100)
            name_label.setStyleSheet("font-size: 11px;")
            row_layout.addWidget(name_label)
            
            bar_bg = QFrame()
            bar_bg.setStyleSheet("background-color: #ecf0f1; border-radius: 3px;")
            bar_bg.setFixedHeight(16)
            bar_layout = QHBoxLayout(bar_bg)
            bar_layout.setContentsMargins(0, 0, 0, 0)
            
            bar_fill = QFrame()
            fill_width = int(score_val / max_score * 100) if max_score > 0 else 0
            bar_fill.setStyleSheet(f"background-color: {color}; border-radius: 3px;")
            bar_fill.setFixedWidth(max(1, fill_width))
            bar_layout.addWidget(bar_fill)
            bar_layout.addStretch()
            
            row_layout.addWidget(bar_bg, 1)
            
            score_label = QLabel(f"{score_val:.1f}")
            score_label.setFixedWidth(35)
            score_label.setStyleSheet(f"font-size: 11px; font-weight: bold; color: {color};")
            row_layout.addWidget(score_label)
            
            self.score_bars_layout.addWidget(row_widget)
        
        if analysis['position_signal']['position'] in ['buy', 'strong_buy']:
            self.trade_type.setCurrentText("买入")
        elif analysis['position_signal']['position'] in ['sell', 'strong_sell']:
            self.trade_type.setCurrentText("卖出")
        
        latest_price = analysis['latest_price']
        self.trade_price.setValue(latest_price)
    
    def _ai_analyze(self):
        """AI分析"""
        if self.current_df is None:
            return
        
        self.ai_text.setText("正在进行AI分析，请稍候...")
        
        def analyze():
            return self.ai_analyzer.analyze_stock(
                self.current_df,
                self.current_stock_code,
                self.current_stock_name
            )
        
        self.ai_worker = WorkerThread(analyze)
        self.ai_worker.finished.connect(self._on_ai_finished)
        self.ai_worker.error.connect(lambda e: self.ai_text.setText(f"AI分析失败: {e}"))
        self.ai_worker.start()
    
    def _on_ai_finished(self, result):
        """AI分析完成"""
        if result.get("success"):
            self.ai_text.setText(result["analysis"])
        else:
            self.ai_text.setText(f"AI分析结果:\n{result.get('analysis', '分析失败')}")
    
    def _place_order(self):
        """下单"""
        if not self.current_stock_code:
            QMessageBox.warning(self, "提示", "请先选择股票")
            return
        
        side = "buy" if self.trade_type.currentText() == "买入" else "sell"
        price = self.trade_price.value()
        quantity = self.trade_qty.value()
        
        reply = QMessageBox.question(
            self,
            "确认下单",
            f"确认{self.trade_type.currentText()}:\n"
            f"股票: {self.current_stock_code}\n"
            f"价格: {price}\n"
            f"数量: {quantity}\n"
            f"金额: {price * quantity:.2f}",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply != QMessageBox.Yes:
            return
        
        if side == "buy":
            order = self.trader.buy(self.current_stock_code, price, quantity)
        else:
            order = self.trader.sell(self.current_stock_code, price, quantity)
        
        if order.status.value == "rejected":
            QMessageBox.critical(self, "下单失败", order.message)
        else:
            QMessageBox.information(self, "下单成功", f"订单号: {order.order_id}")
            
            if order.status.value == "filled":
                if side == "buy":
                    self.position_manager.update_position_after_buy(
                        self.current_stock_code,
                        self.current_stock_name,
                        quantity,
                        price
                    )
                else:
                    self.position_manager.update_position_after_sell(
                        self.current_stock_code,
                        quantity,
                        price
                    )
            
            self._refresh_positions()
    
    def _refresh_account(self):
        """刷新账户信息"""
        info = self.trader.get_account_info()
        
        self.account_table.setRowCount(0)
        
        items = [
            ("账户ID", info.get("account_id", "N/A")),
            ("总资产", f"{info.get('total_asset', 0):.2f}"),
            ("可用资金", f"{info.get('cash', 0):.2f}"),
            ("持仓市值", f"{info.get('market_value', 0):.2f}"),
            ("模拟模式", "是" if info.get("is_simulation") else "否"),
        ]
        
        for name, value in items:
            row = self.account_table.rowCount()
            self.account_table.insertRow(row)
            self.account_table.setItem(row, 0, QTableWidgetItem(name))
            self.account_table.setItem(row, 1, QTableWidgetItem(str(value)))
    
    def _refresh_positions(self):
        """刷新持仓"""
        positions = self.position_manager.get_all_positions()
        
        self.position_table.setRowCount(0)
        
        for code, pos in positions.items():
            row = self.position_table.rowCount()
            self.position_table.insertRow(row)
            self.position_table.setItem(row, 0, QTableWidgetItem(code))
            self.position_table.setItem(row, 1, QTableWidgetItem(pos.get("stock_name", "")))
            self.position_table.setItem(row, 2, QTableWidgetItem(str(pos.get("quantity", 0))))
            self.position_table.setItem(row, 3, QTableWidgetItem(f"{pos.get('cost_price', 0):.2f}"))
            self.position_table.setItem(row, 4, QTableWidgetItem(f"{pos.get('current_price', 0):.2f}"))
            self.position_table.setItem(row, 5, QTableWidgetItem(f"{pos.get('market_value', 0):.2f}"))
            self.position_table.setItem(row, 6, QTableWidgetItem(f"{pos.get('profit', 0):.2f}"))
            self.position_table.setItem(row, 7, QTableWidgetItem(f"{pos.get('profit_pct', 0):.2f}%"))
        
        history = self.position_manager.get_trade_history(limit=20)
        self.history_table.setRowCount(0)
        
        for trade in reversed(history):
            row = self.history_table.rowCount()
            self.history_table.insertRow(row)
            self.history_table.setItem(row, 0, QTableWidgetItem(trade.get("datetime", "")))
            self.history_table.setItem(row, 1, QTableWidgetItem(trade.get("stock_code", "")))
            self.history_table.setItem(row, 2, QTableWidgetItem(trade.get("side", "")))
            self.history_table.setItem(row, 3, QTableWidgetItem(f"{trade.get('price', 0):.2f}"))
            self.history_table.setItem(row, 4, QTableWidgetItem(str(trade.get("quantity", 0))))
            self.history_table.setItem(row, 5, QTableWidgetItem(f"{trade.get('amount', 0):.2f}"))
    
    def _sync_positions(self):
        """同步持仓"""
        self.position_manager.sync_positions()
        self._refresh_positions()
        QMessageBox.information(self, "提示", "持仓已同步")
