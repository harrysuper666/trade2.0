import sys
import os
from typing import Dict, List, Optional, Any
from datetime import datetime
from dataclasses import dataclass
from enum import Enum
from loguru import logger

from config.config import QMT_CONFIG, TRADING_CONFIG


class OrderStatus(Enum):
    PENDING = "pending"
    SUBMITTED = "submitted"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


class OrderSide(Enum):
    BUY = "buy"
    SELL = "sell"


@dataclass
class Order:
    """订单信息"""
    order_id: str
    stock_code: str
    stock_name: str
    side: OrderSide
    price: float
    quantity: int
    status: OrderStatus
    filled_quantity: int = 0
    filled_price: float = 0.0
    create_time: datetime = None
    update_time: datetime = None
    message: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "order_id": self.order_id,
            "stock_code": self.stock_code,
            "stock_name": self.stock_name,
            "side": self.side.value,
            "price": self.price,
            "quantity": self.quantity,
            "status": self.status.value,
            "filled_quantity": self.filled_quantity,
            "filled_price": self.filled_price,
            "create_time": self.create_time.strftime("%Y-%m-%d %H:%M:%S") if self.create_time else "",
            "update_time": self.update_time.strftime("%Y-%m-%d %H:%M:%S") if self.update_time else "",
            "message": self.message
        }


@dataclass
class Position:
    """持仓信息"""
    stock_code: str
    stock_name: str
    quantity: int
    available: int
    cost_price: float
    current_price: float
    market_value: float
    profit: float
    profit_pct: float
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "stock_code": self.stock_code,
            "stock_name": self.stock_name,
            "quantity": self.quantity,
            "available": self.available,
            "cost_price": round(self.cost_price, 2),
            "current_price": round(self.current_price, 2),
            "market_value": round(self.market_value, 2),
            "profit": round(self.profit, 2),
            "profit_pct": round(self.profit_pct, 2)
        }


class QMTTrader:
    """国金证券QMT交易接口"""
    
    def __init__(self):
        self.account_id = QMT_CONFIG["account_id"]
        self.trade_password = QMT_CONFIG["trade_password"]
        self.mini_qmt_path = QMT_CONFIG["mini_qmt_path"]
        self.is_simulation = QMT_CONFIG["is_simulation"]
        
        self.xt_trader = None
        self.xt_account = None
        self.connected = False
        
        self._init_qmt()
    
    def _init_qmt(self):
        """初始化QMT连接"""
        if not self.account_id or not self.mini_qmt_path:
            logger.warning("QMT配置不完整，将使用模拟模式")
            self.is_simulation = True
            return
        
        try:
            if self.mini_qmt_path not in sys.path:
                sys.path.append(self.mini_qmt_path)
            
            from xtquant import xtconstant
            from xtquant.xttrader import XtQuantTrader, XtAccount
            from xtquant.xttype import StockAccount
            
            self.xt_constant = xtconstant
            self.XtQuantTrader = XtQuantTrader
            self.StockAccount = StockAccount
            
            session_id = int(datetime.now().timestamp() * 1000)
            self.xt_trader = XtQuantTrader(self.mini_qmt_path, session_id)
            
            self.xt_account = StockAccount(self.account_id, "STOCK")
            
            if not self.is_simulation:
                connect_result = self.xt_trader.connect()
                if connect_result == 0:
                    self.connected = True
                    logger.info("QMT连接成功")
                else:
                    logger.warning("QMT连接失败，将使用模拟模式")
                    self.is_simulation = True
            else:
                logger.info("使用模拟交易模式")
                
        except ImportError as e:
            logger.warning(f"无法导入QMT模块: {e}，将使用模拟模式")
            self.is_simulation = True
        except Exception as e:
            logger.error(f"QMT初始化失败: {e}")
            self.is_simulation = True
    
    def is_connected(self) -> bool:
        """检查是否已连接"""
        return self.connected or self.is_simulation
    
    def buy(
        self,
        stock_code: str,
        price: float,
        quantity: int,
        order_type: str = "limit"
    ) -> Order:
        """买入股票
        
        Args:
            stock_code: 股票代码
            price: 委托价格
            quantity: 委托数量（必须是100的整数倍）
            order_type: 订单类型 (limit-限价, market-市价)
            
        Returns:
            订单信息
        """
        quantity = int(quantity / 100) * 100
        if quantity <= 0:
            return Order(
                order_id="",
                stock_code=stock_code,
                stock_name="",
                side=OrderSide.BUY,
                price=price,
                quantity=quantity,
                status=OrderStatus.REJECTED,
                message="委托数量必须大于0且为100的整数倍"
            )
        
        if self.is_simulation:
            return self._simulate_order(stock_code, OrderSide.BUY, price, quantity)
        
        try:
            if order_type == "market":
                order_type_const = self.xt_constant.MARKET_ORDER
            else:
                order_type_const = self.xt_constant.LIMIT_ORDER
            
            order_id = self.xt_trader.order_stock(
                self.xt_account,
                stock_code,
                self.xt_constant.STOCK_BUY,
                quantity,
                order_type_const,
                price
            )
            
            logger.info(f"买入委托成功: {stock_code}, 价格: {price}, 数量: {quantity}, 订单号: {order_id}")
            
            return Order(
                order_id=str(order_id),
                stock_code=stock_code,
                stock_name="",
                side=OrderSide.BUY,
                price=price,
                quantity=quantity,
                status=OrderStatus.SUBMITTED,
                create_time=datetime.now(),
                update_time=datetime.now()
            )
            
        except Exception as e:
            logger.error(f"买入委托失败: {e}")
            return Order(
                order_id="",
                stock_code=stock_code,
                stock_name="",
                side=OrderSide.BUY,
                price=price,
                quantity=quantity,
                status=OrderStatus.REJECTED,
                message=str(e)
            )
    
    def sell(
        self,
        stock_code: str,
        price: float,
        quantity: int,
        order_type: str = "limit"
    ) -> Order:
        """卖出股票
        
        Args:
            stock_code: 股票代码
            price: 委托价格
            quantity: 委托数量
            order_type: 订单类型
            
        Returns:
            订单信息
        """
        quantity = int(quantity / 100) * 100
        if quantity <= 0:
            return Order(
                order_id="",
                stock_code=stock_code,
                stock_name="",
                side=OrderSide.SELL,
                price=price,
                quantity=quantity,
                status=OrderStatus.REJECTED,
                message="委托数量必须大于0且为100的整数倍"
            )
        
        if self.is_simulation:
            return self._simulate_order(stock_code, OrderSide.SELL, price, quantity)
        
        try:
            if order_type == "market":
                order_type_const = self.xt_constant.MARKET_ORDER
            else:
                order_type_const = self.xt_constant.LIMIT_ORDER
            
            order_id = self.xt_trader.order_stock(
                self.xt_account,
                stock_code,
                self.xt_constant.STOCK_SELL,
                quantity,
                order_type_const,
                price
            )
            
            logger.info(f"卖出委托成功: {stock_code}, 价格: {price}, 数量: {quantity}, 订单号: {order_id}")
            
            return Order(
                order_id=str(order_id),
                stock_code=stock_code,
                stock_name="",
                side=OrderSide.SELL,
                price=price,
                quantity=quantity,
                status=OrderStatus.SUBMITTED,
                create_time=datetime.now(),
                update_time=datetime.now()
            )
            
        except Exception as e:
            logger.error(f"卖出委托失败: {e}")
            return Order(
                order_id="",
                stock_code=stock_code,
                stock_name="",
                side=OrderSide.SELL,
                price=price,
                quantity=quantity,
                status=OrderStatus.REJECTED,
                message=str(e)
            )
    
    def cancel_order(self, order_id: str) -> bool:
        """撤单
        
        Args:
            order_id: 订单ID
            
        Returns:
            是否成功
        """
        if self.is_simulation:
            logger.info(f"[模拟] 撤单成功: {order_id}")
            return True
        
        try:
            self.xt_trader.cancel_order(self.xt_account, int(order_id))
            logger.info(f"撤单成功: {order_id}")
            return True
        except Exception as e:
            logger.error(f"撤单失败: {e}")
            return False
    
    def get_order_status(self, order_id: str) -> Optional[Order]:
        """查询订单状态
        
        Args:
            order_id: 订单ID
            
        Returns:
            订单信息
        """
        if self.is_simulation:
            return None
        
        try:
            orders = self.xt_trader.query_stock_order(self.xt_account, int(order_id))
            if orders:
                order = orders[0]
                return self._convert_order(order)
        except Exception as e:
            logger.error(f"查询订单状态失败: {e}")
        
        return None
    
    def get_orders(self, stock_code: Optional[str] = None) -> List[Order]:
        """查询当日委托
        
        Args:
            stock_code: 股票代码（可选）
            
        Returns:
            订单列表
        """
        if self.is_simulation:
            return []
        
        try:
            orders = self.xt_trader.query_stock_orders(self.xt_account)
            result = [self._convert_order(o) for o in orders]
            
            if stock_code:
                result = [o for o in result if o.stock_code == stock_code]
            
            return result
        except Exception as e:
            logger.error(f"查询委托失败: {e}")
            return []
    
    def get_positions(self) -> List[Position]:
        """查询持仓
        
        Returns:
            持仓列表
        """
        if self.is_simulation:
            return self._get_simulated_positions()
        
        try:
            positions = self.xt_trader.query_stock_positions(self.xt_account)
            result = []
            
            for pos in positions:
                if pos.volume > 0:
                    profit = (pos.market_value - pos.volume * pos.open_price) if pos.market_value > 0 else 0
                    profit_pct = (pos.market_value / (pos.volume * pos.open_price) - 1) * 100 if pos.volume * pos.open_price > 0 else 0
                    
                    result.append(Position(
                        stock_code=pos.stock_code,
                        stock_name="",
                        quantity=pos.volume,
                        available=pos.can_use_volume,
                        cost_price=pos.open_price,
                        current_price=pos.market_value / pos.volume if pos.volume > 0 else 0,
                        market_value=pos.market_value,
                        profit=profit,
                        profit_pct=profit_pct
                    ))
            
            return result
        except Exception as e:
            logger.error(f"查询持仓失败: {e}")
            return []
    
    def get_account_info(self) -> Dict[str, Any]:
        """查询账户信息
        
        Returns:
            账户信息
        """
        if self.is_simulation:
            return self._get_simulated_account()
        
        try:
            asset = self.xt_trader.query_stock_asset(self.xt_account)
            
            return {
                "total_asset": asset.total_asset,
                "cash": asset.cash,
                "market_value": asset.market_value,
                "account_id": self.account_id,
                "is_simulation": self.is_simulation
            }
        except Exception as e:
            logger.error(f"查询账户信息失败: {e}")
            return {}
    
    def _simulate_order(self, stock_code: str, side: OrderSide, price: float, quantity: int) -> Order:
        """模拟下单"""
        order_id = f"SIM_{datetime.now().strftime('%Y%m%d%H%M%S')}_{stock_code}"
        
        logger.info(f"[模拟] {'买入' if side == OrderSide.BUY else '卖出'}委托: {stock_code}, 价格: {price}, 数量: {quantity}")
        
        return Order(
            order_id=order_id,
            stock_code=stock_code,
            stock_name="",
            side=side,
            price=price,
            quantity=quantity,
            status=OrderStatus.FILLED,
            filled_quantity=quantity,
            filled_price=price,
            create_time=datetime.now(),
            update_time=datetime.now(),
            message="[模拟交易]"
        )
    
    def _get_simulated_positions(self) -> List[Position]:
        """获取模拟持仓"""
        return []
    
    def _get_simulated_account(self) -> Dict[str, Any]:
        """获取模拟账户信息"""
        return {
            "total_asset": TRADING_CONFIG["initial_capital"],
            "cash": TRADING_CONFIG["initial_capital"],
            "market_value": 0,
            "account_id": "SIMULATION",
            "is_simulation": True
        }
    
    def _convert_order(self, xt_order) -> Order:
        """转换QMT订单格式"""
        status_map = {
            48: OrderStatus.PENDING,
            49: OrderStatus.SUBMITTED,
            50: OrderStatus.FILLED,
            51: OrderStatus.CANCELLED,
            52: OrderStatus.REJECTED,
        }
        
        side = OrderSide.BUY if xt_order.order_type == 23 else OrderSide.SELL
        
        return Order(
            order_id=str(xt_order.order_sysid),
            stock_code=xt_order.stock_code,
            stock_name="",
            side=side,
            price=xt_order.price,
            quantity=xt_order.order_volume,
            status=status_map.get(xt_order.order_status, OrderStatus.PENDING),
            filled_quantity=xt_order.traded_volume,
            filled_price=xt_order.traded_price,
            create_time=datetime.fromtimestamp(xt_order.order_time),
            update_time=datetime.now()
        )
