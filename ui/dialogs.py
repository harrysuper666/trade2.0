from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel,
    QLineEdit, QPushButton, QTableWidget, QTableWidgetItem,
    QHeaderView, QDoubleSpinBox, QSpinBox, QComboBox,
    QMessageBox, QGroupBox
)
from PyQt5.QtCore import Qt
from typing import Optional, List, Dict

from modules.query import DataFetcher


class StockSearchDialog(QDialog):
    """股票搜索对话框"""
    
    def __init__(self, data_fetcher: DataFetcher, parent=None):
        super().__init__(parent)
        self.data_fetcher = data_fetcher
        self.selected_code = None
        self.selected_name = None
        
        self._init_ui()
    
    def _init_ui(self):
        self.setWindowTitle("股票搜索")
        self.setMinimumSize(500, 400)
        
        layout = QVBoxLayout(self)
        
        search_layout = QHBoxLayout()
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("输入股票代码或名称...")
        self.search_btn = QPushButton("搜索")
        search_layout.addWidget(self.search_input)
        search_layout.addWidget(self.search_btn)
        layout.addLayout(search_layout)
        
        self.result_table = QTableWidget()
        self.result_table.setColumnCount(3)
        self.result_table.setHorizontalHeaderLabels(["代码", "名称", "选择"])
        self.result_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.result_table.setSelectionBehavior(QTableWidget.SelectRows)
        layout.addWidget(self.result_table)
        
        btn_layout = QHBoxLayout()
        self.confirm_btn = QPushButton("确认")
        self.cancel_btn = QPushButton("取消")
        btn_layout.addStretch()
        btn_layout.addWidget(self.confirm_btn)
        btn_layout.addWidget(self.cancel_btn)
        layout.addLayout(btn_layout)
        
        self.search_btn.clicked.connect(self._search)
        self.search_input.returnPressed.connect(self._search)
        self.confirm_btn.clicked.connect(self.accept)
        self.cancel_btn.clicked.connect(self.reject)
        
        self.result_table.doubleClicked.connect(self.accept)
    
    def _search(self):
        keyword = self.search_input.text().strip()
        if not keyword:
            return
        
        results = self.data_fetcher.search_stock(keyword)
        
        self.result_table.setRowCount(0)
        
        for r in results:
            row = self.result_table.rowCount()
            self.result_table.insertRow(row)
            self.result_table.setItem(row, 0, QTableWidgetItem(r["code"]))
            self.result_table.setItem(row, 1, QTableWidgetItem(r["name"]))
    
    def get_selected(self) -> tuple:
        return self.selected_code, self.selected_name
    
    def accept(self):
        selected = self.result_table.selectedItems()
        if selected:
            row = selected[0].row()
            self.selected_code = self.result_table.item(row, 0).text()
            self.selected_name = self.result_table.item(row, 1).text()
        super().accept()


class TradeDialog(QDialog):
    """交易对话框"""
    
    def __init__(self, stock_code: str, stock_name: str, current_price: float, parent=None):
        super().__init__(parent)
        self.stock_code = stock_code
        self.stock_name = stock_name
        self.current_price = current_price
        
        self.trade_side = None
        self.trade_price = None
        self.trade_quantity = None
        
        self._init_ui()
    
    def _init_ui(self):
        self.setWindowTitle(f"交易 - {self.stock_code} {self.stock_name}")
        self.setMinimumSize(400, 300)
        
        layout = QVBoxLayout(self)
        
        info_group = QGroupBox("股票信息")
        info_layout = QVBoxLayout(info_group)
        info_layout.addWidget(QLabel(f"代码: {self.stock_code}"))
        info_layout.addWidget(QLabel(f"名称: {self.stock_name}"))
        info_layout.addWidget(QLabel(f"现价: {self.current_price:.2f}"))
        layout.addWidget(info_group)
        
        trade_group = QGroupBox("交易设置")
        trade_layout = QVBoxLayout(trade_group)
        
        type_layout = QHBoxLayout()
        type_layout.addWidget(QLabel("交易类型:"))
        self.side_combo = QComboBox()
        self.side_combo.addItems(["买入", "卖出"])
        type_layout.addWidget(self.side_combo)
        trade_layout.addLayout(type_layout)
        
        price_layout = QHBoxLayout()
        price_layout.addWidget(QLabel("委托价格:"))
        self.price_spin = QDoubleSpinBox()
        self.price_spin.setDecimals(2)
        self.price_spin.setRange(0.01, 10000)
        self.price_spin.setValue(self.current_price)
        price_layout.addWidget(self.price_spin)
        trade_layout.addLayout(price_layout)
        
        qty_layout = QHBoxLayout()
        qty_layout.addWidget(QLabel("委托数量:"))
        self.qty_spin = QSpinBox()
        self.qty_spin.setRange(100, 1000000)
        self.qty_spin.setSingleStep(100)
        self.qty_spin.setValue(100)
        qty_layout.addWidget(self.qty_spin)
        trade_layout.addLayout(qty_layout)
        
        amount_label = QLabel(f"委托金额: {self.current_price * 100:.2f}")
        trade_layout.addWidget(amount_label)
        
        def update_amount():
            amount = self.price_spin.value() * self.qty_spin.value()
            amount_label.setText(f"委托金额: {amount:.2f}")
        
        self.price_spin.valueChanged.connect(update_amount)
        self.qty_spin.valueChanged.connect(update_amount)
        
        layout.addWidget(trade_group)
        
        btn_layout = QHBoxLayout()
        self.confirm_btn = QPushButton("确认下单")
        self.cancel_btn = QPushButton("取消")
        btn_layout.addStretch()
        btn_layout.addWidget(self.confirm_btn)
        btn_layout.addWidget(self.cancel_btn)
        layout.addLayout(btn_layout)
        
        self.confirm_btn.clicked.connect(self._confirm)
        self.cancel_btn.clicked.connect(self.reject)
    
    def _confirm(self):
        self.trade_side = "buy" if self.side_combo.currentText() == "买入" else "sell"
        self.trade_price = self.price_spin.value()
        self.trade_quantity = self.qty_spin.value()
        
        reply = QMessageBox.question(
            self,
            "确认下单",
            f"确认{self.side_combo.currentText()}:\n"
            f"股票: {self.stock_code}\n"
            f"价格: {self.trade_price:.2f}\n"
            f"数量: {self.trade_quantity}\n"
            f"金额: {self.trade_price * self.trade_quantity:.2f}",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            self.accept()
    
    def get_trade_params(self) -> dict:
        return {
            "side": self.trade_side,
            "price": self.trade_price,
            "quantity": self.trade_quantity
        }
