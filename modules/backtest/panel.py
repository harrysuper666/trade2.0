from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QLineEdit, QComboBox, QCheckBox, QGroupBox, QTableWidget,
    QTableWidgetItem, QDateEdit, QDoubleSpinBox, QSpinBox,
    QSplitter, QFrame, QMessageBox, QFileDialog, QProgressBar,
    QTabWidget, QScrollArea
)
from PyQt5.QtCore import Qt, QDate, QThread, pyqtSignal
from PyQt5.QtGui import QFont, QColor
from datetime import datetime
from typing import Optional, Dict, Any, List
from loguru import logger
import pandas as pd
import json

from modules.backtest.engine import BacktestEngine, BacktestConfig
from modules.query import DataFetcher


class BacktestWorker(QThread):
    progress = pyqtSignal(float)
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)
    
    def __init__(self, engine: BacktestEngine, price_data: pd.DataFrame,
                 valuation_data: pd.DataFrame, benchmark_data: pd.DataFrame):
        super().__init__()
        self.engine = engine
        self.price_data = price_data
        self.valuation_data = valuation_data
        self.benchmark_data = benchmark_data
    
    def run(self):
        try:
            results = self.engine.run_backtest(
                self.price_data, 
                self.valuation_data,
                self.benchmark_data,
                progress_callback=lambda p: self.progress.emit(p)
            )
            self.finished.emit(results)
        except Exception as e:
            self.error.emit(str(e))


class BacktestPanel(QWidget):
    """回测工具面板"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.data_fetcher = DataFetcher()
        self.engine = None
        self.results = None
        self._init_ui()
    
    def _init_ui(self):
        layout = QHBoxLayout(self)
        
        left_panel = self._create_config_panel()
        
        right_panel = self._create_result_panel()
        
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 3)
        
        layout.addWidget(splitter)
    
    def _create_config_panel(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(300)
        panel.setStyleSheet("background-color: #F5F7FA;")
        main_layout = QVBoxLayout(panel)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(8)
        
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QFrame.NoFrame)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll_area.setStyleSheet("QScrollArea { background-color: transparent; }")
        
        scroll_widget = QWidget()
        scroll_widget.setStyleSheet("background-color: transparent;")
        layout = QVBoxLayout(scroll_widget)
        layout.setSpacing(8)
        
        group_style = """
            QGroupBox {
                font-weight: bold;
                font-size: 12px;
                color: #2E4B88;
                border: 1px solid #D1D9E6;
                border-radius: 6px;
                margin-top: 8px;
                padding-top: 8px;
                background-color: #FFFFFF;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                background-color: #FFFFFF;
            }
        """
        
        label_style = "QLabel { color: #4A5568; font-size: 11px; }"
        input_style = """
            QComboBox, QDateEdit, QSpinBox, QDoubleSpinBox {
                border: 1px solid #D1D9E6;
                border-radius: 4px;
                padding: 4px 8px;
                background-color: #FFFFFF;
                color: #2D3748;
            }
            QComboBox:focus, QDateEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {
                border-color: #2E4B88;
            }
        """
        
        data_group = QGroupBox("📂 数据加载")
        data_group.setStyleSheet(group_style)
        data_layout = QVBoxLayout(data_group)
        data_layout.setSpacing(6)
        
        type_layout = QHBoxLayout()
        type_label = QLabel("数据类型:")
        type_label.setStyleSheet(label_style)
        type_layout.addWidget(type_label)
        self.data_type_combo = QComboBox()
        self.data_type_combo.setStyleSheet(input_style)
        self.data_type_combo.addItems(["A股ETF", "A股股票"])
        self.data_type_combo.currentTextChanged.connect(self._on_data_type_changed)
        type_layout.addWidget(self.data_type_combo)
        data_layout.addLayout(type_layout)
        
        code_layout = QHBoxLayout()
        code_label = QLabel("标的代码:")
        code_label.setStyleSheet(label_style)
        code_layout.addWidget(code_label)
        self.code_input = QComboBox()
        self.code_input.setStyleSheet(input_style)
        self.code_input.setEditable(True)
        self.code_input.addItems([
            "510300", "515450", "510500", "159915",
            "510050", "512880", "512690", "159949"
        ])
        code_layout.addWidget(self.code_input)
        data_layout.addLayout(code_layout)
        
        date_layout = QHBoxLayout()
        start_label = QLabel("开始日期:")
        start_label.setStyleSheet(label_style)
        date_layout.addWidget(start_label)
        self.start_date = QDateEdit()
        self.start_date.setStyleSheet(input_style)
        self.start_date.setCalendarPopup(True)
        self.start_date.setDate(QDate(2019, 1, 1))
        date_layout.addWidget(self.start_date)
        data_layout.addLayout(date_layout)
        
        date_layout2 = QHBoxLayout()
        end_label = QLabel("结束日期:")
        end_label.setStyleSheet(label_style)
        date_layout2.addWidget(end_label)
        self.end_date = QDateEdit()
        self.end_date.setStyleSheet(input_style)
        self.end_date.setCalendarPopup(True)
        self.end_date.setDate(QDate(2024, 12, 31))
        date_layout2.addWidget(self.end_date)
        data_layout.addLayout(date_layout2)
        
        checkbox_style = "QCheckBox { color: #4A5568; font-size: 11px; }"
        
        self.load_price_cb = QCheckBox("加载行情数据")
        self.load_price_cb.setStyleSheet(checkbox_style)
        self.load_price_cb.setChecked(True)
        data_layout.addWidget(self.load_price_cb)
        
        self.load_valuation_cb = QCheckBox("加载估值数据")
        self.load_valuation_cb.setStyleSheet(checkbox_style)
        self.load_valuation_cb.setChecked(True)
        data_layout.addWidget(self.load_valuation_cb)
        
        self.load_adj_cb = QCheckBox("前复权数据")
        self.load_adj_cb.setStyleSheet(checkbox_style)
        self.load_adj_cb.setChecked(True)
        data_layout.addWidget(self.load_adj_cb)
        
        layout.addWidget(data_group)
        
        strategy_group = QGroupBox("📊 交易策略")
        strategy_group.setStyleSheet(group_style)
        strategy_layout = QVBoxLayout(strategy_group)
        strategy_layout.setSpacing(6)
        
        strategy_select_layout = QHBoxLayout()
        strategy_label = QLabel("选择策略:")
        strategy_label.setStyleSheet(label_style)
        strategy_select_layout.addWidget(strategy_label)
        self.strategy_combo = QComboBox()
        self.strategy_combo.setStyleSheet(input_style)
        self.strategy_combo.addItems([
            "60日均线趋势策略",
            "双均线金叉死叉策略",
            "固定回撤止盈止损策略",
            "低波动强弱动量策略",
            "估值+趋势双因子策略"
        ])
        self.strategy_combo.currentTextChanged.connect(self._on_strategy_changed)
        strategy_select_layout.addWidget(self.strategy_combo)
        strategy_layout.addLayout(strategy_select_layout)
        
        self.strategy_desc_label = QLabel()
        self.strategy_desc_label.setWordWrap(True)
        self.strategy_desc_label.setStyleSheet("color: #718096; font-size: 10px; padding: 4px; background-color: #F7FAFC; border-radius: 4px;")
        self._update_strategy_desc("60日均线趋势策略")
        strategy_layout.addWidget(self.strategy_desc_label)
        
        layout.addWidget(strategy_group)
        
        capital_group = QGroupBox("💰 资金参数")
        capital_group.setStyleSheet(group_style)
        capital_layout = QVBoxLayout(capital_group)
        capital_layout.setSpacing(6)
        
        init_layout = QHBoxLayout()
        init_label = QLabel("初始本金:")
        init_label.setStyleSheet(label_style)
        init_layout.addWidget(init_label)
        self.initial_capital = QDoubleSpinBox()
        self.initial_capital.setStyleSheet(input_style)
        self.initial_capital.setRange(10000, 10000000)
        self.initial_capital.setValue(200000)
        self.initial_capital.setSingleStep(10000)
        init_layout.addWidget(self.initial_capital)
        unit_label = QLabel("元")
        unit_label.setStyleSheet("color: #718096; font-size: 10px;")
        init_layout.addWidget(unit_label)
        capital_layout.addLayout(init_layout)
        
        pos_layout = QHBoxLayout()
        pos_label = QLabel("最大仓位:")
        pos_label.setStyleSheet(label_style)
        pos_layout.addWidget(pos_label)
        self.max_position = QDoubleSpinBox()
        self.max_position.setStyleSheet(input_style)
        self.max_position.setRange(10, 100)
        self.max_position.setValue(60)
        self.max_position.setSuffix("%")
        pos_layout.addWidget(self.max_position)
        capital_layout.addLayout(pos_layout)
        
        layout.addWidget(capital_group)
        
        trade_group = QGroupBox("⚙️ 交易规则")
        trade_group.setStyleSheet(group_style)
        trade_layout = QVBoxLayout(trade_group)
        trade_layout.setSpacing(6)
        
        add_layout = QHBoxLayout()
        add_label = QLabel("加仓阈值:")
        add_label.setStyleSheet(label_style)
        add_layout.addWidget(add_label)
        self.add_threshold = QDoubleSpinBox()
        self.add_threshold.setStyleSheet(input_style)
        self.add_threshold.setRange(0, 100)
        self.add_threshold.setValue(20)
        self.add_threshold.setSuffix("%")
        add_layout.addWidget(self.add_threshold)
        trade_layout.addLayout(add_layout)
        
        reduce_layout = QHBoxLayout()
        reduce_label = QLabel("减仓阈值:")
        reduce_label.setStyleSheet(label_style)
        reduce_layout.addWidget(reduce_label)
        self.reduce_threshold = QDoubleSpinBox()
        self.reduce_threshold.setStyleSheet(input_style)
        self.reduce_threshold.setRange(0, 100)
        self.reduce_threshold.setValue(80)
        self.reduce_threshold.setSuffix("%")
        reduce_layout.addWidget(self.reduce_threshold)
        trade_layout.addLayout(reduce_layout)
        
        invest_layout = QHBoxLayout()
        invest_label = QLabel("定投金额:")
        invest_label.setStyleSheet(label_style)
        invest_layout.addWidget(invest_label)
        self.invest_amount = QDoubleSpinBox()
        self.invest_amount.setStyleSheet(input_style)
        self.invest_amount.setRange(100, 100000)
        self.invest_amount.setValue(4000)
        invest_layout.addWidget(self.invest_amount)
        invest_unit = QLabel("元")
        invest_unit.setStyleSheet("color: #718096; font-size: 10px;")
        invest_layout.addWidget(invest_unit)
        trade_layout.addLayout(invest_layout)
        
        pe_layout = QHBoxLayout()
        pe_label = QLabel("低PE阈值:")
        pe_label.setStyleSheet(label_style)
        pe_layout.addWidget(pe_label)
        self.low_pe = QDoubleSpinBox()
        self.low_pe.setStyleSheet(input_style)
        self.low_pe.setRange(1, 100)
        self.low_pe.setValue(10)
        pe_layout.addWidget(self.low_pe)
        pe_unit = QLabel("倍")
        pe_unit.setStyleSheet("color: #718096; font-size: 10px;")
        pe_layout.addWidget(pe_unit)
        trade_layout.addLayout(pe_layout)
        
        pe_layout2 = QHBoxLayout()
        pe_label2 = QLabel("高PE阈值:")
        pe_label2.setStyleSheet(label_style)
        pe_layout2.addWidget(pe_label2)
        self.high_pe = QDoubleSpinBox()
        self.high_pe.setStyleSheet(input_style)
        self.high_pe.setRange(1, 100)
        self.high_pe.setValue(15)
        pe_layout2.addWidget(self.high_pe)
        pe_unit2 = QLabel("倍")
        pe_unit2.setStyleSheet("color: #718096; font-size: 10px;")
        pe_layout2.addWidget(pe_unit2)
        trade_layout.addLayout(pe_layout2)
        
        stop_layout = QHBoxLayout()
        stop_label = QLabel("止损阈值:")
        stop_label.setStyleSheet(label_style)
        stop_layout.addWidget(stop_label)
        self.stop_loss = QDoubleSpinBox()
        self.stop_loss.setStyleSheet(input_style)
        self.stop_loss.setRange(1, 50)
        self.stop_loss.setValue(8)
        self.stop_loss.setSuffix("%")
        stop_layout.addWidget(self.stop_loss)
        trade_layout.addLayout(stop_layout)
        
        dd_layout = QHBoxLayout()
        dd_label = QLabel("回撤熔断:")
        dd_label.setStyleSheet(label_style)
        dd_layout.addWidget(dd_label)
        self.max_drawdown = QDoubleSpinBox()
        self.max_drawdown.setStyleSheet(input_style)
        self.max_drawdown.setRange(1, 50)
        self.max_drawdown.setValue(10)
        self.max_drawdown.setSuffix("%")
        dd_layout.addWidget(self.max_drawdown)
        trade_layout.addLayout(dd_layout)
        
        layout.addWidget(trade_group)
        
        cost_group = QGroupBox("💰 成本参数")
        cost_group.setStyleSheet(group_style)
        cost_layout = QVBoxLayout(cost_group)
        cost_layout.setSpacing(6)
        
        comm_layout = QHBoxLayout()
        comm_label = QLabel("佣金率:")
        comm_label.setStyleSheet(label_style)
        comm_layout.addWidget(comm_label)
        self.commission = QDoubleSpinBox()
        self.commission.setStyleSheet(input_style)
        self.commission.setRange(0, 1)
        self.commission.setDecimals(4)
        self.commission.setValue(0.0001)
        self.commission.setSingleStep(0.0001)
        comm_layout.addWidget(self.commission)
        comm_unit = QLabel("(0.01%)")
        comm_unit.setStyleSheet("color: #718096; font-size: 10px;")
        comm_layout.addWidget(comm_unit)
        cost_layout.addLayout(comm_layout)
        
        slip_layout = QHBoxLayout()
        slip_label = QLabel("滑点:")
        slip_label.setStyleSheet(label_style)
        slip_layout.addWidget(slip_label)
        self.slippage = QDoubleSpinBox()
        self.slippage.setStyleSheet(input_style)
        self.slippage.setRange(0, 5)
        self.slippage.setDecimals(3)
        self.slippage.setValue(0.001)
        slip_layout.addWidget(self.slippage)
        slip_unit = QLabel("%")
        slip_unit.setStyleSheet("color: #718096; font-size: 10px;")
        slip_layout.addWidget(slip_unit)
        cost_layout.addLayout(slip_layout)
        
        self.stamp_tax_cb = QCheckBox("印花税(ETF不适用)")
        self.stamp_tax_cb.setStyleSheet(checkbox_style)
        self.stamp_tax_cb.setChecked(False)
        cost_layout.addWidget(self.stamp_tax_cb)
        
        layout.addWidget(cost_group)
        
        freq_group = QGroupBox("📅 调仓频率")
        freq_group.setStyleSheet(group_style)
        freq_layout = QVBoxLayout(freq_group)
        freq_layout.setSpacing(6)
        
        freq_combo_layout = QHBoxLayout()
        freq_label = QLabel("频率:")
        freq_label.setStyleSheet(label_style)
        freq_combo_layout.addWidget(freq_label)
        self.freq_combo = QComboBox()
        self.freq_combo.setStyleSheet(input_style)
        self.freq_combo.addItems(["周度", "月度", "季度", "年度"])
        self.freq_combo.setCurrentText("月度")
        freq_combo_layout.addWidget(self.freq_combo)
        freq_layout.addLayout(freq_combo_layout)
        
        day_layout = QHBoxLayout()
        day_label = QLabel("调仓日:")
        day_label.setStyleSheet(label_style)
        day_layout.addWidget(day_label)
        self.rebalance_day = QSpinBox()
        self.rebalance_day.setStyleSheet(input_style)
        self.rebalance_day.setRange(1, 5)
        self.rebalance_day.setValue(2)
        day_layout.addWidget(self.rebalance_day)
        day_unit = QLabel("个交易日")
        day_unit.setStyleSheet("color: #718096; font-size: 10px;")
        day_layout.addWidget(day_unit)
        freq_layout.addLayout(day_layout)
        
        freq_note = QLabel("月度:每月第N个交易日 | 季度:1/4/7/10月第N个")
        freq_note.setStyleSheet("color: #718096; font-size: 9px; padding: 2px;")
        freq_note.setWordWrap(True)
        freq_layout.addWidget(freq_note)
        
        layout.addWidget(freq_group)
        
        layout.addStretch()
        
        scroll_area.setWidget(scroll_widget)
        main_layout.addWidget(scroll_area)
        
        btn_widget = QWidget()
        btn_widget.setStyleSheet("background-color: #FFFFFF; border-top: 1px solid #D1D9E6;")
        btn_layout = QVBoxLayout(btn_widget)
        btn_layout.setContentsMargins(8, 8, 8, 8)
        
        self.run_btn = QPushButton("🚀 开始回测")
        self.run_btn.setStyleSheet("""
            QPushButton {
                background-color: #2E4B88;
                color: white;
                border: none;
                padding: 12px;
                border-radius: 6px;
                font-weight: bold;
                font-size: 13px;
            }
            QPushButton:hover {
                background-color: #3D5A9C;
            }
            QPushButton:disabled {
                background-color: #A0AEC0;
            }
        """)
        self.run_btn.clicked.connect(self._run_backtest)
        btn_layout.addWidget(self.run_btn)
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setMaximumHeight(20)
        self.progress_bar.setStyleSheet("QProgressBar { border: 1px solid #D1D9E6; border-radius: 4px; text-align: center; } QProgressBar::chunk { background-color: #2E4B88; }")
        btn_layout.addWidget(self.progress_bar)
        
        data_source_label = QLabel("数据来源: Sina/Tushare/Baostock")
        data_source_label.setStyleSheet("color: #718096; font-size: 10px;")
        data_source_label.setAlignment(Qt.AlignCenter)
        btn_layout.addWidget(data_source_label)
        
        main_layout.addWidget(btn_widget)
        
        return panel
    
    def _create_result_panel(self) -> QWidget:
        panel = QWidget()
        panel.setStyleSheet("background-color: #F5F7FA;")
        layout = QVBoxLayout(panel)
        
        indicator_group = QGroupBox("📊 核心指标")
        indicator_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                font-size: 12px;
                color: #2E4B88;
                border: 1px solid #D1D9E6;
                border-radius: 6px;
                margin-top: 8px;
                padding-top: 8px;
                background-color: #FFFFFF;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                background-color: #FFFFFF;
            }
        """)
        indicator_layout = QHBoxLayout(indicator_group)
        indicator_layout.setSpacing(8)
        indicator_layout.setContentsMargins(8, 4, 8, 8)
        
        self.total_return_label = self._create_indicator_card("总收益率", "--")
        self.annual_return_label = self._create_indicator_card("年化收益率", "--")
        self.max_dd_label = self._create_indicator_card("最大回撤", "--")
        self.trades_label = self._create_indicator_card("交易次数", "--")
        self.win_rate_label = self._create_indicator_card("胜率", "--")
        self.sharpe_label = self._create_indicator_card("夏普比率", "--")
        
        indicator_layout.addWidget(self.total_return_label)
        indicator_layout.addWidget(self.annual_return_label)
        indicator_layout.addWidget(self.max_dd_label)
        indicator_layout.addWidget(self.trades_label)
        indicator_layout.addWidget(self.win_rate_label)
        indicator_layout.addWidget(self.sharpe_label)
        
        layout.addWidget(indicator_group)
        
        self.risk_warning_label = QLabel()
        self.risk_warning_label.setStyleSheet("color: #C05621; font-size: 11px; padding: 4px; background-color: #FFE0B2; border-radius: 4px;")
        self.risk_warning_label.setVisible(False)
        layout.addWidget(self.risk_warning_label)
        
        chart_group = QGroupBox("📈 可视化图表")
        chart_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                font-size: 12px;
                color: #2E4B88;
                border: 1px solid #D1D9E6;
                border-radius: 6px;
                margin-top: 8px;
                padding-top: 8px;
                background-color: #FFFFFF;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                background-color: #FFFFFF;
            }
        """)
        chart_layout = QVBoxLayout(chart_group)
        
        chart_type_layout = QHBoxLayout()
        chart_type_label = QLabel("图表类型:")
        chart_type_label.setStyleSheet("color: #4A5568; font-size: 11px;")
        chart_type_layout.addWidget(chart_type_label)
        self.chart_type_combo = QComboBox()
        self.chart_type_combo.setStyleSheet("""
            QComboBox {
                border: 1px solid #D1D9E6;
                border-radius: 4px;
                padding: 4px 8px;
                background-color: #FFFFFF;
                color: #2D3748;
            }
        """)
        self.chart_type_combo.addItems(["累计收益曲线", "回撤曲线", "仓位变化曲线"])
        self.chart_type_combo.currentTextChanged.connect(self._update_chart)
        chart_type_layout.addWidget(self.chart_type_combo)
        chart_type_layout.addStretch()
        chart_layout.addLayout(chart_type_layout)
        
        self.chart_canvas = ChartCanvas(figsize=(10, 5))
        chart_layout.addWidget(self.chart_canvas)
        
        layout.addWidget(chart_group)
        
        log_group = QGroupBox("📋 交易日志")
        log_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                font-size: 12px;
                color: #2E4B88;
                border: 1px solid #D1D9E6;
                border-radius: 6px;
                margin-top: 8px;
                padding-top: 8px;
                background-color: #FFFFFF;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                background-color: #FFFFFF;
            }
        """)
        log_layout = QVBoxLayout(log_group)
        
        filter_layout = QHBoxLayout()
        filter_layout.addWidget(QLabel("筛选:"))
        self.log_filter = QComboBox()
        self.log_filter.addItems(["全部", "买入", "卖出", "风控减仓"])
        self.log_filter.currentTextChanged.connect(self._filter_trade_log)
        filter_layout.addWidget(self.log_filter)
        
        self.export_btn = QPushButton("导出")
        self.export_btn.clicked.connect(self._export_results)
        filter_layout.addWidget(self.export_btn)
        filter_layout.addStretch()
        log_layout.addLayout(filter_layout)
        
        self.trade_log_table = QTableWidget()
        self.trade_log_table.setColumnCount(8)
        self.trade_log_table.setHorizontalHeaderLabels([
            "日期", "代码", "操作", "价格", "数量", "金额", "手续费", "原因"
        ])
        self.trade_log_table.horizontalHeader().setStretchLastSection(True)
        self.trade_log_table.verticalHeader().setVisible(False)
        self.trade_log_table.setMaximumHeight(200)
        log_layout.addWidget(self.trade_log_table)
        
        layout.addWidget(log_group)
        
        return panel
    
    def _create_indicator_card(self, title: str, value: str) -> QFrame:
        frame = QFrame()
        frame.setStyleSheet("""
            QFrame {
                background-color: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 4px;
            }
        """)
        frame.setMinimumWidth(80)
        layout = QVBoxLayout(frame)
        layout.setSpacing(2)
        layout.setContentsMargins(6, 6, 6, 6)
        
        title_label = QLabel(title)
        title_label.setStyleSheet("color: #718096; font-size: 10px;")
        title_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(title_label)
        
        value_label = QLabel(value)
        value_label.setStyleSheet("font-size: 14px; font-weight: bold; color: #2D3748;")
        value_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(value_label)
        
        if title == "总收益率":
            self.total_return_value = value_label
        elif title == "年化收益率":
            self.annual_return_value = value_label
        elif title == "最大回撤":
            self.max_dd_value = value_label
        elif title == "交易次数":
            self.trades_value = value_label
        elif title == "胜率":
            self.win_rate_value = value_label
        elif title == "夏普比率":
            self.sharpe_value = value_label
        
        return frame
    
    STRATEGY_DESC = {
        "60日均线趋势策略": "【最稳】收盘价站上60日均线→满仓，跌破→空仓。每月判断一次，避开大部分大跌，年化8%-12%，一年交易3-6次。",
        "双均线金叉死叉策略": "【周频】20日均线上穿60日均线→买入，下穿→卖出。比单均线更稳定，避开大部分主跌段。",
        "固定回撤止盈止损策略": "【全自动】亏损8%减仓50%，再跌5%清仓；盈利15%卖出一半。完全不用盯盘，券商条件单一键设置。",
        "低波动强弱动量策略": "【简单】近20日涨幅>0→持有，<0→空仓。熊市空仓，牛市持股，回撤天然小。",
        "估值+趋势双因子策略": "【推荐】PE分位<20%加仓，>80%减仓；股价>60日均线持股，<60日均线空仓。回撤≤10%。"
    }
    
    def _update_strategy_desc(self, strategy: str):
        """更新策略描述"""
        self.strategy_desc_label.setText(self.STRATEGY_DESC.get(strategy, ""))
    
    def _on_strategy_changed(self, strategy: str):
        """策略切换"""
        self._update_strategy_desc(strategy)
        
        if strategy == "60日均线趋势策略":
            self.freq_combo.setCurrentText("月度")
            self.rebalance_day.setValue(2)
        elif strategy == "双均线金叉死叉策略":
            self.freq_combo.setCurrentText("周度")
            self.rebalance_day.setValue(5)
        elif strategy == "固定回撤止盈止损策略":
            self.freq_combo.setCurrentText("月度")
            self.rebalance_day.setValue(1)
        elif strategy == "低波动强弱动量策略":
            self.freq_combo.setCurrentText("月度")
            self.rebalance_day.setValue(2)
        elif strategy == "估值+趋势双因子策略":
            self.freq_combo.setCurrentText("月度")
            self.rebalance_day.setValue(2)
    
    def _on_data_type_changed(self, data_type: str):
        self.code_input.clear()
        
        if data_type == "A股ETF":
            self.code_input.addItems([
                "510300", "515450", "510500", "159915",
                "510050", "512880", "512690", "159949"
            ])
        elif data_type == "A股股票":
            self.code_input.addItems([
                "600519", "000001", "000002", "600036"
            ])
    
    def _get_config(self) -> BacktestConfig:
        freq_map = {"月度": "monthly", "季度": "quarterly", "年度": "yearly", "周度": "weekly"}
        
        return BacktestConfig(
            initial_capital=self.initial_capital.value(),
            max_position_pct=self.max_position.value() / 100,
            add_valuation_threshold=self.add_threshold.value() / 100,
            reduce_valuation_threshold=self.reduce_threshold.value() / 100,
            base_invest_amount=self.invest_amount.value(),
            low_pe_threshold=self.low_pe.value(),
            high_pe_threshold=self.high_pe.value(),
            stop_loss_threshold=self.stop_loss.value() / 100,
            max_drawdown_threshold=self.max_drawdown.value() / 100,
            commission_rate=self.commission.value(),
            slippage=self.slippage.value() / 100,
            stamp_tax=self.stamp_tax_cb.isChecked(),
            rebalance_freq=freq_map.get(self.freq_combo.currentText(), "monthly"),
            rebalance_day=self.rebalance_day.value(),
            strategy_name=self.strategy_combo.currentText()
        )
    
    def _run_backtest(self):
        code = self.code_input.currentText()
        start_date = self.start_date.date().toString("yyyy-MM-dd")
        end_date = self.end_date.date().toString("yyyy-MM-dd")
        data_type = self.data_type_combo.currentText()
        
        self.run_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        
        try:
            price_data = None
            valuation_data = None
            benchmark_data = None
            
            price_data = self._fetch_data_from_akshare(code, start_date, end_date, data_type)
            
            if price_data is None or len(price_data) == 0:
                QMessageBox.warning(self, "错误", "无法获取数据，请检查代码和日期范围")
                self.run_btn.setEnabled(True)
                self.progress_bar.setVisible(False)
                return
            
            benchmark_data = self._fetch_benchmark_from_akshare(start_date, end_date)
            
            config = self._get_config()
            self.engine = BacktestEngine(config)
            
            self.worker = BacktestWorker(self.engine, price_data, valuation_data, benchmark_data)
            self.worker.progress.connect(lambda p: self.progress_bar.setValue(int(p * 100)))
            self.worker.finished.connect(self._on_backtest_finished)
            self.worker.error.connect(self._on_backtest_error)
            self.worker.start()
            
        except Exception as e:
            logger.error(f"回测失败: {e}")
            QMessageBox.warning(self, "错误", f"回测失败: {e}")
            self.run_btn.setEnabled(True)
            self.progress_bar.setVisible(False)
    
    def _fetch_data_from_akshare(self, code: str, start_date: str, end_date: str, data_type: str) -> Optional[pd.DataFrame]:
        """使用统一数据源获取数据"""
        try:
            symbol = code.split('.')[0] if '.' in code else code
            
            df = self.data_fetcher.get_daily_data(symbol, start_date.replace('-', ''), end_date.replace('-', ''))
            
            if df is not None and len(df) > 0:
                if 'code' not in df.columns:
                    df['code'] = symbol
                logger.info(f"获取数据成功: {code}, 数据源: {self.data_fetcher.last_data_source}")
                return df
            
            logger.warning(f"获取数据失败: {code}")
        except Exception as e:
            logger.error(f"获取数据失败: {e}")
        return None
    
    def _fetch_benchmark_from_akshare(self, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """获取基准指数数据(沪深300)"""
        try:
            df = self.data_fetcher.get_daily_data("000300", start_date.replace('-', ''), end_date.replace('-', ''))
            if df is not None and len(df) > 0:
                if 'code' not in df.columns:
                    df['code'] = '000300'
                logger.info("获取基准指数数据成功")
                return df
        except Exception as e:
            logger.warning(f"获取基准指数失败: {e}")
        return None
    
    def _on_backtest_finished(self, results: Dict):
        self.results = results
        self.run_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        
        if 'error' in results:
            QMessageBox.warning(self, "错误", results['error'])
            return
        
        self._update_indicators(results)
        self._update_chart()
        self._update_trade_log(results.get('trade_records', []))
    
    def _on_backtest_error(self, error: str):
        QMessageBox.warning(self, "错误", f"回测失败: {error}")
        self.run_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
    
    def _update_indicators(self, results: Dict):
        total_return = results['total_return']
        self.total_return_value.setText(f"{total_return:.2f}%")
        if total_return >= 0:
            self.total_return_value.setStyleSheet("color: #38A169; font-size: 14px; font-weight: bold;")
        else:
            self.total_return_value.setStyleSheet("color: #E53E3E; font-size: 14px; font-weight: bold;")
        
        annual_return = results['annual_return']
        self.annual_return_value.setText(f"{annual_return:.2f}%")
        if annual_return >= 0:
            self.annual_return_value.setStyleSheet("color: #38A169; font-size: 14px; font-weight: bold;")
        else:
            self.annual_return_value.setStyleSheet("color: #E53E3E; font-size: 14px; font-weight: bold;")
        
        max_dd = results['max_drawdown']
        self.max_dd_value.setText(f"{max_dd:.2f}%")
        if max_dd <= self.max_drawdown.value():
            self.max_dd_value.setStyleSheet("color: #38A169; font-size: 14px; font-weight: bold;")
        else:
            self.max_dd_value.setStyleSheet("color: #DD6B20; font-size: 14px; font-weight: bold;")
        
        self.trades_value.setText(str(results['total_trades']))
        
        win_rate = results['win_rate']
        self.win_rate_value.setText(f"{win_rate:.1f}%")
        
        sharpe = results.get('sharpe_ratio', 0)
        self.sharpe_value.setText(f"{sharpe:.2f}")
        if sharpe >= 1:
            self.sharpe_value.setStyleSheet("color: #38A169; font-size: 14px; font-weight: bold;")
        elif sharpe >= 0:
            self.sharpe_value.setStyleSheet("color: #D69E2E; font-size: 14px; font-weight: bold;")
        else:
            self.sharpe_value.setStyleSheet("color: #E53E3E; font-size: 14px; font-weight: bold;")
        
        warnings = []
        if max_dd > 10:
            warnings.append("⚠️ 最大回撤超过10%，风险较高，需谨慎操作")
        if win_rate < 50 and results['total_trades'] > 5:
            warnings.append("⚠️ 胜率低于50%，依赖盈亏比，需严格止损")
        
        if warnings:
            self.risk_warning_label.setText("\n".join(warnings))
            self.risk_warning_label.setVisible(True)
        else:
            self.risk_warning_label.setVisible(False)
    
    def _update_chart(self):
        if self.results is None or 'daily_values' not in self.results:
            return
        
        df = pd.DataFrame(self.results['daily_values'])
        chart_type = self.chart_type_combo.currentText()
        
        self.chart_canvas.clear()
        ax = self.chart_canvas.figure.add_subplot(111)
        
        if chart_type == "累计收益曲线":
            df['cum_return'] = (df['total_value'] / self.results['config']['initial_capital'] - 1) * 100
            ax.plot(df['date'], df['cum_return'], label='策略收益', color='#2E4B88', linewidth=1.5)
            
            if 'benchmark_value' in df.columns:
                df['benchmark_return'] = (df['benchmark_value'] / self.results['config']['initial_capital'] - 1) * 100
                ax.plot(df['date'], df['benchmark_return'], label='沪深300', color='#CCCCCC', linestyle='--', linewidth=1)
            
            trade_records = self.results.get('trade_records', [])
            buy_dates = []
            buy_returns = []
            sell_dates = []
            sell_returns = []
            
            for trade in trade_records:
                trade_date = pd.to_datetime(trade['date'])
                if trade_date in df['date'].values:
                    idx = df[df['date'] == trade_date].index[0]
                    ret = df.loc[idx, 'cum_return']
                    
                    if '买入' in trade['action']:
                        buy_dates.append(trade_date)
                        buy_returns.append(ret)
                    elif '卖出' in trade['action']:
                        sell_dates.append(trade_date)
                        sell_returns.append(ret)
            
            if buy_dates:
                ax.scatter(buy_dates, buy_returns, color='#E53E3E', marker='^', s=80, label='买入', zorder=5, edgecolors='white', linewidths=0.5)
            if sell_dates:
                ax.scatter(sell_dates, sell_returns, color='#3182CE', marker='v', s=80, label='卖出', zorder=5, edgecolors='white', linewidths=0.5)
            
            ax.axhline(y=0, color='#D1D9E6', linestyle='-', linewidth=0.5)
            ax.set_ylabel('累计收益率(%)')
            ax.legend(loc='upper left', fontsize=9)
            
        elif chart_type == "回撤曲线":
            ax.fill_between(df['date'], 0, -df['drawdown'] * 100, color='#E53E3E', alpha=0.3)
            ax.plot(df['date'], -df['drawdown'] * 100, color='#E53E3E', linewidth=1.5)
            ax.axhline(y=-self.max_drawdown.value(), color='#DD6B20', linestyle='--', 
                      label=f'熔断阈值({self.max_drawdown.value()}%)', linewidth=1)
            ax.set_ylabel('回撤(%)')
            ax.legend(loc='upper left', fontsize=9)
            
        elif chart_type == "仓位变化曲线":
            ax.bar(df['date'], df['position'], color='#2E4B88', alpha=0.6, width=1)
            ax.set_ylabel('持仓数量')
        
        ax.set_title(chart_type, fontsize=11, color='#2D3748')
        ax.grid(True, alpha=0.3, color='#E2E8F0')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#D1D9E6')
        ax.spines['bottom'].set_color('#D1D9E6')
        self.chart_canvas.figure.tight_layout()
        self.chart_canvas.draw()
    
    def _update_trade_log(self, records: List[Dict]):
        self.trade_log_table.setRowCount(0)
        
        for record in records:
            row = self.trade_log_table.rowCount()
            self.trade_log_table.insertRow(row)
            
            self.trade_log_table.setItem(row, 0, QTableWidgetItem(record.get('date', '')))
            self.trade_log_table.setItem(row, 1, QTableWidgetItem(record.get('code', '')))
            
            action = record.get('action', '')
            action_item = QTableWidgetItem(action)
            if '买入' in action:
                action_item.setForeground(QColor('#27ae60'))
            elif '卖出' in action or '减仓' in action:
                action_item.setForeground(QColor('#e74c3c'))
            self.trade_log_table.setItem(row, 2, action_item)
            
            self.trade_log_table.setItem(row, 3, QTableWidgetItem(f"{record.get('price', 0):.2f}"))
            self.trade_log_table.setItem(row, 4, QTableWidgetItem(str(record.get('shares', 0))))
            self.trade_log_table.setItem(row, 5, QTableWidgetItem(f"{record.get('amount', 0):.2f}"))
            self.trade_log_table.setItem(row, 6, QTableWidgetItem(f"{record.get('commission', 0):.2f}"))
            self.trade_log_table.setItem(row, 7, QTableWidgetItem(record.get('reason', '')))
    
    def _filter_trade_log(self, filter_type: str):
        if self.results is None:
            return
        
        records = self.results.get('trade_records', [])
        
        if filter_type != "全部":
            if filter_type == "买入":
                records = [r for r in records if '买入' in r.get('action', '')]
            elif filter_type == "卖出":
                records = [r for r in records if '卖出' in r.get('action', '')]
            elif filter_type == "风控减仓":
                records = [r for r in records if '风控' in r.get('reason', '')]
        
        self._update_trade_log(records)
    
    def _export_results(self):
        if self.results is None:
            QMessageBox.warning(self, "提示", "暂无回测结果可导出")
            return
        
        file_path, _ = QFileDialog.getSaveFileName(
            self, "导出结果", "", "Excel文件(*.xlsx);;CSV文件(*.csv)"
        )
        
        if not file_path:
            return
        
        try:
            if file_path.endswith('.xlsx'):
                with pd.ExcelWriter(file_path, engine='openpyxl') as writer:
                    pd.DataFrame([{
                        '总收益率': self.results['total_return'],
                        '年化收益率': self.results['annual_return'],
                        '最大回撤': self.results['max_drawdown'],
                        '交易次数': self.results['total_trades'],
                        '胜率': self.results['win_rate']
                    }]).to_excel(writer, sheet_name='核心指标', index=False)
                    
                    pd.DataFrame(self.results['trade_records']).to_excel(
                        writer, sheet_name='交易日志', index=False)
                    
                    pd.DataFrame(self.results['daily_values']).to_excel(
                        writer, sheet_name='每日数据', index=False)
            else:
                pd.DataFrame(self.results['trade_records']).to_csv(file_path, index=False)
            
            QMessageBox.information(self, "成功", f"结果已导出至: {file_path}")
        except Exception as e:
            QMessageBox.warning(self, "错误", f"导出失败: {e}")


class ChartCanvas(QWidget):
    def __init__(self, figsize=(10, 5)):
        super().__init__()
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
        from matplotlib.figure import Figure
        
        self.figure = Figure(figsize=figsize, dpi=100)
        self.canvas = FigureCanvas(self.figure)
        self.figure.set_facecolor('#f5f5f5')
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas)
    
    def clear(self):
        self.figure.clear()
    
    def draw(self):
        self.canvas.draw()
