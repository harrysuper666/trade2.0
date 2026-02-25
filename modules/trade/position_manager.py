import json
from datetime import datetime
from typing import Dict, List, Optional, Any
from pathlib import Path
from loguru import logger

from config.config import DATA_DIR, TRADING_CONFIG
from modules.trade.qmt_trader import QMTTrader, Position, Order, OrderSide


class PositionManager:
    """持仓管理类"""
    
    def __init__(self, trader: QMTTrader):
        self.trader = trader
        self.position_file = DATA_DIR / "positions.json"
        self.trade_history_file = DATA_DIR / "trade_history.json"
        self.positions: Dict[str, Dict] = {}
        self.trade_history: List[Dict] = []
        
        self._load_data()
    
    def _load_data(self):
        """加载本地数据"""
        if self.position_file.exists():
            try:
                with open(self.position_file, "r", encoding="utf-8") as f:
                    self.positions = json.load(f)
            except Exception as e:
                logger.warning(f"加载持仓数据失败: {e}")
        
        if self.trade_history_file.exists():
            try:
                with open(self.trade_history_file, "r", encoding="utf-8") as f:
                    self.trade_history = json.load(f)
            except Exception as e:
                logger.warning(f"加载交易历史失败: {e}")
    
    def _save_positions(self):
        """保存持仓数据"""
        try:
            with open(self.position_file, "w", encoding="utf-8") as f:
                json.dump(self.positions, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"保存持仓数据失败: {e}")
    
    def _save_trade_history(self):
        """保存交易历史"""
        try:
            with open(self.trade_history_file, "w", encoding="utf-8") as f:
                json.dump(self.trade_history, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"保存交易历史失败: {e}")
    
    def sync_positions(self) -> List[Position]:
        """同步持仓信息
        
        Returns:
            持仓列表
        """
        broker_positions = self.trader.get_positions()
        
        for pos in broker_positions:
            code = pos.stock_code
            if code not in self.positions:
                self.positions[code] = {
                    "stock_code": code,
                    "stock_name": pos.stock_name,
                    "quantity": pos.quantity,
                    "available": pos.available,
                    "cost_price": pos.cost_price,
                    "buy_date": datetime.now().strftime("%Y-%m-%d"),
                    "stop_loss_price": pos.cost_price * (1 - TRADING_CONFIG["stop_loss_pct"]),
                    "take_profit_price": pos.cost_price * (1 + TRADING_CONFIG["take_profit_pct"]),
                }
            else:
                self.positions[code]["quantity"] = pos.quantity
                self.positions[code]["available"] = pos.available
                self.positions[code]["cost_price"] = pos.cost_price
        
        codes_to_remove = [code for code in self.positions if self.positions[code]["quantity"] <= 0]
        for code in codes_to_remove:
            del self.positions[code]
        
        self._save_positions()
        return broker_positions
    
    def get_position(self, stock_code: str) -> Optional[Dict]:
        """获取指定股票持仓
        
        Args:
            stock_code: 股票代码
            
        Returns:
            持仓信息
        """
        return self.positions.get(stock_code)
    
    def get_all_positions(self) -> Dict[str, Dict]:
        """获取所有持仓
        
        Returns:
            持仓字典
        """
        return self.positions
    
    def update_position_after_buy(
        self,
        stock_code: str,
        stock_name: str,
        quantity: int,
        price: float
    ):
        """买入后更新持仓
        
        Args:
            stock_code: 股票代码
            stock_name: 股票名称
            quantity: 买入数量
            price: 买入价格
        """
        if stock_code in self.positions:
            pos = self.positions[stock_code]
            total_cost = pos["cost_price"] * pos["quantity"] + price * quantity
            total_quantity = pos["quantity"] + quantity
            pos["cost_price"] = total_cost / total_quantity
            pos["quantity"] = total_quantity
            pos["available"] = total_quantity
        else:
            self.positions[stock_code] = {
                "stock_code": stock_code,
                "stock_name": stock_name,
                "quantity": quantity,
                "available": quantity,
                "cost_price": price,
                "buy_date": datetime.now().strftime("%Y-%m-%d"),
                "stop_loss_price": price * (1 - TRADING_CONFIG["stop_loss_pct"]),
                "take_profit_price": price * (1 + TRADING_CONFIG["take_profit_pct"]),
            }
        
        self._save_positions()
        
        self._record_trade("buy", stock_code, stock_name, quantity, price)
    
    def update_position_after_sell(
        self,
        stock_code: str,
        quantity: int,
        price: float
    ):
        """卖出后更新持仓
        
        Args:
            stock_code: 股票代码
            quantity: 卖出数量
            price: 卖出价格
        """
        if stock_code in self.positions:
            pos = self.positions[stock_code]
            pos["quantity"] -= quantity
            pos["available"] -= quantity
            
            if pos["quantity"] <= 0:
                del self.positions[stock_code]
            
            self._save_positions()
            
            self._record_trade("sell", stock_code, pos.get("stock_name", ""), quantity, price)
    
    def _record_trade(
        self,
        side: str,
        stock_code: str,
        stock_name: str,
        quantity: int,
        price: float
    ):
        """记录交易
        
        Args:
            side: 买卖方向
            stock_code: 股票代码
            stock_name: 股票名称
            quantity: 数量
            price: 价格
        """
        trade = {
            "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "side": side,
            "stock_code": stock_code,
            "stock_name": stock_name,
            "quantity": quantity,
            "price": price,
            "amount": quantity * price
        }
        
        self.trade_history.append(trade)
        self._save_trade_history()
    
    def set_stop_loss(self, stock_code: str, stop_loss_price: float):
        """设置止损价
        
        Args:
            stock_code: 股票代码
            stop_loss_price: 止损价格
        """
        if stock_code in self.positions:
            self.positions[stock_code]["stop_loss_price"] = stop_loss_price
            self._save_positions()
    
    def set_take_profit(self, stock_code: str, take_profit_price: float):
        """设置止盈价
        
        Args:
            stock_code: 股票代码
            take_profit_price: 止盈价格
        """
        if stock_code in self.positions:
            self.positions[stock_code]["take_profit_price"] = take_profit_price
            self._save_positions()
    
    def check_stop_loss_take_profit(
        self,
        stock_code: str,
        current_price: float
    ) -> Optional[str]:
        """检查是否触发止损止盈
        
        Args:
            stock_code: 股票代码
            current_price: 当前价格
            
        Returns:
            触发类型 (stop_loss/take_profit) 或 None
        """
        if stock_code not in self.positions:
            return None
        
        pos = self.positions[stock_code]
        stop_loss = pos.get("stop_loss_price", 0)
        take_profit = pos.get("take_profit_price", float("inf"))
        
        if current_price <= stop_loss:
            return "stop_loss"
        elif current_price >= take_profit:
            return "take_profit"
        
        return None
    
    def calculate_position_value(
        self,
        price_dict: Dict[str, float]
    ) -> Dict[str, Any]:
        """计算持仓市值
        
        Args:
            price_dict: 价格字典 {股票代码: 当前价格}
            
        Returns:
            持仓分析结果
        """
        total_cost = 0
        total_market_value = 0
        total_profit = 0
        details = []
        
        for code, pos in self.positions.items():
            current_price = price_dict.get(code, pos["cost_price"])
            market_value = current_price * pos["quantity"]
            cost = pos["cost_price"] * pos["quantity"]
            profit = market_value - cost
            profit_pct = (profit / cost * 100) if cost > 0 else 0
            
            total_cost += cost
            total_market_value += market_value
            total_profit += profit
            
            details.append({
                "stock_code": code,
                "stock_name": pos["stock_name"],
                "quantity": pos["quantity"],
                "cost_price": pos["cost_price"],
                "current_price": current_price,
                "market_value": round(market_value, 2),
                "profit": round(profit, 2),
                "profit_pct": round(profit_pct, 2),
                "stop_loss_price": pos.get("stop_loss_price", 0),
                "take_profit_price": pos.get("take_profit_price", 0),
            })
        
        return {
            "total_cost": round(total_cost, 2),
            "total_market_value": round(total_market_value, 2),
            "total_profit": round(total_profit, 2),
            "total_profit_pct": round(total_profit / total_cost * 100, 2) if total_cost > 0 else 0,
            "position_count": len(self.positions),
            "details": details
        }
    
    def get_trade_history(
        self,
        stock_code: Optional[str] = None,
        limit: int = 100
    ) -> List[Dict]:
        """获取交易历史
        
        Args:
            stock_code: 股票代码（可选）
            limit: 返回条数限制
            
        Returns:
            交易历史列表
        """
        history = self.trade_history
        
        if stock_code:
            history = [t for t in history if t["stock_code"] == stock_code]
        
        return history[-limit:]
    
    def get_trade_statistics(self) -> Dict[str, Any]:
        """获取交易统计
        
        Returns:
            统计结果
        """
        if not self.trade_history:
            return {
                "total_trades": 0,
                "buy_count": 0,
                "sell_count": 0,
                "total_buy_amount": 0,
                "total_sell_amount": 0,
            }
        
        buy_trades = [t for t in self.trade_history if t["side"] == "buy"]
        sell_trades = [t for t in self.trade_history if t["side"] == "sell"]
        
        return {
            "total_trades": len(self.trade_history),
            "buy_count": len(buy_trades),
            "sell_count": len(sell_trades),
            "total_buy_amount": round(sum(t["amount"] for t in buy_trades), 2),
            "total_sell_amount": round(sum(t["amount"] for t in sell_trades), 2),
            "first_trade_date": self.trade_history[0]["datetime"] if self.trade_history else "",
            "last_trade_date": self.trade_history[-1]["datetime"] if self.trade_history else "",
        }
