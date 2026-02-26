import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Any, Tuple
from datetime import datetime, timedelta
from loguru import logger
from dataclasses import dataclass, field
import json


@dataclass
class BacktestConfig:
    initial_capital: float = 200000.0
    max_position_pct: float = 0.6
    add_valuation_threshold: float = 0.2
    reduce_valuation_threshold: float = 0.8
    base_invest_amount: float = 4000.0
    low_pe_threshold: float = 10.0
    high_pe_threshold: float = 15.0
    stop_loss_threshold: float = 0.08
    max_drawdown_threshold: float = 0.10
    commission_rate: float = 0.0001
    slippage: float = 0.001
    stamp_tax: bool = False
    rebalance_freq: str = "monthly"
    rebalance_day: int = 2
    strategy_name: str = "60日均线趋势策略"
    
    def to_dict(self) -> Dict:
        return {
            'initial_capital': self.initial_capital,
            'max_position_pct': self.max_position_pct,
            'add_valuation_threshold': self.add_valuation_threshold,
            'reduce_valuation_threshold': self.reduce_valuation_threshold,
            'base_invest_amount': self.base_invest_amount,
            'low_pe_threshold': self.low_pe_threshold,
            'high_pe_threshold': self.high_pe_threshold,
            'stop_loss_threshold': self.stop_loss_threshold,
            'max_drawdown_threshold': self.max_drawdown_threshold,
            'commission_rate': self.commission_rate,
            'slippage': self.slippage,
            'stamp_tax': self.stamp_tax,
            'rebalance_freq': self.rebalance_freq,
            'rebalance_day': self.rebalance_day,
            'strategy_name': self.strategy_name
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'BacktestConfig':
        return cls(**{k: v for k, v in data.items() if hasattr(cls, k)})


@dataclass
class TradeRecord:
    date: datetime
    code: str
    action: str
    price: float
    shares: int
    amount: float
    commission: float
    shares_after: int
    reason: str = ""
    
    def to_dict(self) -> Dict:
        return {
            'date': self.date.strftime('%Y-%m-%d'),
            'code': self.code,
            'action': self.action,
            'price': self.price,
            'shares': self.shares,
            'amount': self.amount,
            'commission': self.commission,
            'shares_after': self.shares_after,
            'reason': self.reason
        }


class BacktestEngine:
    """回测引擎"""
    
    DRAWDOWN_EXIT_THRESHOLD = 0.05
    
    def __init__(self, config: BacktestConfig = None):
        self.config = config or BacktestConfig()
        self.reset()
    
    def reset(self):
        self.cash = self.config.initial_capital
        self.position = 0
        self.position_value = 0.0
        self.total_value = self.config.initial_capital
        self.peak_value = self.config.initial_capital
        self.trade_records: List[TradeRecord] = []
        self.daily_values: List[Dict] = []
        self.drawdown_triggered = False
        self.drawdown_peak_at_trigger = 0.0
    
    def run_backtest(self, price_data: pd.DataFrame, valuation_data: pd.DataFrame = None,
                     benchmark_data: pd.DataFrame = None, progress_callback=None) -> Dict[str, Any]:
        self.reset()
        
        if price_data is None or len(price_data) == 0:
            return {'error': '无价格数据'}
        
        price_data = price_data.sort_values('date').reset_index(drop=True)
        price_data['ma20'] = price_data['close'].rolling(20).mean()
        price_data['ma60'] = price_data['close'].rolling(60).mean()
        price_data['return_20d'] = price_data['close'].pct_change(20)
        
        strategy_map = {
            "60日均线趋势策略": self._strategy_ma60_trend,
            "双均线金叉死叉策略": self._strategy_double_ma,
            "固定回撤止盈止损策略": self._strategy_stop_loss,
            "低波动强弱动量策略": self._strategy_momentum,
            "估值+趋势双因子策略": self._strategy_valuation_trend,
        }
        
        strategy_func = strategy_map.get(self.config.strategy_name, self._strategy_ma60_trend)
        
        total_steps = len(price_data)
        
        for i, row in price_data.iterrows():
            current_date = row['date']
            current_price = row['close']
            
            self.position_value = self.position * current_price
            self.total_value = self.cash + self.position_value
            
            if self.total_value > self.peak_value:
                self.peak_value = self.total_value
            
            current_drawdown = (self.peak_value - self.total_value) / self.peak_value
            
            if current_drawdown >= self.config.max_drawdown_threshold and not self.drawdown_triggered:
                self._execute_risk_control(current_date, row.get('code', 'ETF'), current_price, 
                                          f"回撤达{current_drawdown*100:.1f}%触发熔断")
                self.drawdown_triggered = True
                self.drawdown_peak_at_trigger = self.peak_value
            
            if self.drawdown_triggered:
                recovery_ratio = (self.peak_value - self.total_value) / self.peak_value
                if recovery_ratio < self.DRAWDOWN_EXIT_THRESHOLD:
                    self.drawdown_triggered = False
            
            if not self.drawdown_triggered:
                strategy_func(i, row, price_data, valuation_data)
            
            self.daily_values.append({
                'date': current_date,
                'cash': self.cash,
                'position': self.position,
                'position_value': self.position_value,
                'total_value': self.total_value,
                'drawdown': current_drawdown,
                'price': current_price,
                'drawdown_triggered': self.drawdown_triggered
            })
            
            if progress_callback and i % 50 == 0:
                progress_callback(i / total_steps)
        
        if benchmark_data is not None:
            self._add_benchmark_values(benchmark_data)
        
        results = self._calculate_results(price_data, benchmark_data)
        
        return results
    
    def _strategy_ma60_trend(self, idx: int, row: pd.Series, price_data: pd.DataFrame, valuation_data: pd.DataFrame):
        """策略1：60日均线趋势策略"""
        current_date = row['date']
        current_price = row['close']
        ma60 = row['ma60']
        code = row.get('code', 'ETF')
        
        if pd.isna(ma60):
            return
        
        rebalance_dates = self._get_rebalance_dates(price_data)
        
        if current_date not in rebalance_dates:
            return
        
        if current_price > ma60:
            max_shares = int((self.cash * self.config.max_position_pct) / current_price)
            if max_shares > 0 and self.position == 0:
                self._execute_buy(current_date, code, current_price, max_shares, "站上60日均线，满仓买入")
        else:
            if self.position > 0:
                self._execute_sell(current_date, code, current_price, self.position, "跌破60日均线，空仓卖出")
    
    def _strategy_double_ma(self, idx: int, row: pd.Series, price_data: pd.DataFrame, valuation_data: pd.DataFrame):
        """策略2：双均线金叉死叉策略"""
        current_date = row['date']
        current_price = row['close']
        ma20 = row['ma20']
        ma60 = row['ma60']
        code = row.get('code', 'ETF')
        
        if pd.isna(ma20) or pd.isna(ma60):
            return
        
        if idx < 1:
            return
        
        prev_ma20 = price_data.iloc[idx - 1]['ma20']
        prev_ma60 = price_data.iloc[idx - 1]['ma60']
        
        if pd.isna(prev_ma20) or pd.isna(prev_ma60):
            return
        
        if ma20 > ma60 and prev_ma20 <= prev_ma60:
            max_shares = int((self.cash * self.config.max_position_pct) / current_price)
            if max_shares > 0:
                self._execute_buy(current_date, code, current_price, max_shares, "20日均线金叉60日均线，买入")
        
        elif ma20 < ma60 and prev_ma20 >= prev_ma60:
            if self.position > 0:
                self._execute_sell(current_date, code, current_price, self.position, "20日均线死叉60日均线，卖出")
    
    def _strategy_stop_loss(self, idx: int, row: pd.Series, price_data: pd.DataFrame, valuation_data: pd.DataFrame):
        """策略3：固定回撤止盈止损策略"""
        current_date = row['date']
        current_price = row['close']
        code = row.get('code', 'ETF')
        
        if self.position == 0:
            if idx > 0 and idx % 20 == 0:
                max_shares = int((self.cash * self.config.max_position_pct) / current_price)
                if max_shares > 0:
                    self._execute_buy(current_date, code, current_price, max_shares, "定期买入")
            return
        
        buy_price = self._get_avg_buy_price()
        pnl_pct = (current_price - buy_price) / buy_price
        
        if pnl_pct <= -self.config.stop_loss_threshold:
            sell_shares = int(self.position * 0.5)
            if sell_shares > 0:
                self._execute_sell(current_date, code, current_price, sell_shares, 
                                  f"亏损{pnl_pct*100:.1f}%触发止损，减仓50%")
        
        elif pnl_pct <= -self.config.stop_loss_threshold - 0.05:
            if self.position > 0:
                self._execute_sell(current_date, code, current_price, self.position, 
                                  f"亏损{pnl_pct*100:.1f}%触发清仓止损")
        
        elif pnl_pct >= 0.15:
            sell_shares = int(self.position * 0.5)
            if sell_shares > 0:
                self._execute_sell(current_date, code, current_price, sell_shares, 
                                  f"盈利{pnl_pct*100:.1f}%止盈，卖出50%")
    
    def _strategy_momentum(self, idx: int, row: pd.Series, price_data: pd.DataFrame, valuation_data: pd.DataFrame):
        """策略4：低波动强弱动量策略"""
        current_date = row['date']
        current_price = row['close']
        return_20d = row['return_20d']
        code = row.get('code', 'ETF')
        
        if pd.isna(return_20d):
            return
        
        rebalance_dates = self._get_rebalance_dates(price_data)
        
        if current_date not in rebalance_dates:
            return
        
        if return_20d > 0:
            max_shares = int((self.cash * self.config.max_position_pct) / current_price)
            if max_shares > 0 and self.position == 0:
                self._execute_buy(current_date, code, current_price, max_shares, "近20日涨幅为正，买入持有")
        else:
            if self.position > 0:
                self._execute_sell(current_date, code, current_price, self.position, "近20日涨幅为负，空仓")
    
    def _strategy_valuation_trend(self, idx: int, row: pd.Series, price_data: pd.DataFrame, valuation_data: pd.DataFrame):
        """策略5：估值+趋势双因子策略"""
        current_date = row['date']
        current_price = row['close']
        ma60 = row['ma60']
        code = row.get('code', 'ETF')
        
        if pd.isna(ma60):
            return
        
        rebalance_dates = self._get_rebalance_dates(price_data)
        
        if current_date not in rebalance_dates:
            return
        
        valuation_signal = self._get_valuation_signal(current_date, valuation_data)
        
        if current_price > ma60:
            if valuation_signal == 'low':
                max_shares = int((self.cash * self.config.max_position_pct) / current_price)
                if max_shares > 0:
                    shares_to_buy = max_shares if self.position == 0 else max_shares - self.position
                    if shares_to_buy > 0:
                        self._execute_buy(current_date, code, current_price, shares_to_buy, "低估值+趋势向上，加仓")
            elif valuation_signal == 'high':
                if self.position > 0:
                    sell_shares = int(self.position * 0.5)
                    if sell_shares > 0:
                        self._execute_sell(current_date, code, current_price, sell_shares, "高估值+趋势向上，减仓50%")
            else:
                max_shares = int((self.cash * self.config.max_position_pct) / current_price)
                if max_shares > 0 and self.position == 0:
                    self._execute_buy(current_date, code, current_price, max_shares, "趋势向上，持有")
        else:
            if self.position > 0:
                self._execute_sell(current_date, code, current_price, self.position, "趋势向下，空仓")
    
    def _get_avg_buy_price(self) -> float:
        """计算平均买入价格"""
        buy_records = [r for r in self.trade_records if '买入' in r.action]
        if not buy_records:
            return 0
        total_amount = sum(r.amount for r in buy_records)
        total_shares = sum(r.shares for r in buy_records)
        return total_amount / total_shares if total_shares > 0 else 0
    
    def _get_rebalance_dates(self, price_data: pd.DataFrame) -> List[datetime]:
        dates = []
        price_data = price_data.copy()
        price_data['year'] = price_data['date'].dt.year
        price_data['month'] = price_data['date'].dt.month
        price_data['quarter'] = price_data['date'].dt.quarter
        price_data['week'] = price_data['date'].dt.isocalendar().week
        
        rebalance_day = max(1, min(self.config.rebalance_day, 5))
        
        if self.config.rebalance_freq == "weekly":
            grouped = price_data.groupby(['year', 'week'])
        elif self.config.rebalance_freq == "monthly":
            grouped = price_data.groupby(['year', 'month'])
        elif self.config.rebalance_freq == "quarterly":
            grouped = price_data.groupby(['year', 'quarter'])
        else:
            grouped = price_data.groupby(['year'])
        
        for _, group in grouped:
            if len(group) > 0:
                sorted_group = group.sort_values('date').reset_index(drop=True)
                
                if rebalance_day <= len(sorted_group):
                    rebalance_date = sorted_group.iloc[rebalance_day - 1]['date']
                else:
                    rebalance_date = sorted_group.iloc[-1]['date']
                dates.append(rebalance_date)
        
        return sorted(list(set(dates)))
    
    def _execute_rebalance(self, date: datetime, price_row: pd.Series, 
                          valuation_data: pd.DataFrame = None):
        code = price_row['code']
        current_price = price_row['close']
        
        valuation_signal = self._get_valuation_signal(date, valuation_data)
        
        if valuation_signal == 'low':
            invest_amount = self.config.base_invest_amount * 2
            action = '定投(低估值加倍)'
        elif valuation_signal == 'high':
            invest_amount = 0
            action = '定投(高估值暂停)'
        else:
            invest_amount = self.config.base_invest_amount
            action = '定投'
        
        max_position_value = self.total_value * self.config.max_position_pct
        current_position_value = self.position * current_price
        
        if valuation_signal == 'very_high':
            target_position_value = current_position_value * 0.5
            shares_to_sell = int((current_position_value - target_position_value) / current_price)
            if shares_to_sell > 0:
                self._execute_sell(date, code, current_price, shares_to_sell, 
                                 f"估值分位>{self.config.reduce_valuation_threshold*100:.0f}%触发减仓")
            return
        
        if valuation_signal == 'very_low':
            target_position_value = max_position_value
            shares_to_buy = int((target_position_value - current_position_value) / current_price)
            available_cash = self.cash * (1 - self.config.slippage) / (1 + self.config.commission_rate)
            shares_affordable = int(available_cash / current_price)
            shares_to_buy = min(shares_to_buy, shares_affordable)
            if shares_to_buy > 0:
                self._execute_buy(date, code, current_price, shares_to_buy,
                                f"估值分位<{self.config.add_valuation_threshold*100:.0f}%触发加仓")
            return
        
        if invest_amount > 0 and current_position_value < max_position_value:
            available_cash = min(invest_amount, self.cash)
            shares_to_buy = int(available_cash * (1 - self.config.slippage) / 
                               (current_price * (1 + self.config.commission_rate)))
            if shares_to_buy > 0:
                self._execute_buy(date, code, current_price, shares_to_buy, action)
    
    def _get_valuation_signal(self, date: datetime, valuation_data: pd.DataFrame = None) -> str:
        if valuation_data is None or len(valuation_data) == 0:
            return 'normal'
        
        try:
            val_row = valuation_data[valuation_data['date'] == date]
            if len(val_row) == 0:
                val_row = valuation_data[valuation_data['date'] <= date].tail(1)
            
            if len(val_row) == 0:
                return 'normal'
            
            pe = val_row['pe_ttm'].iloc[0] if 'pe_ttm' in val_row.columns else val_row['pe'].iloc[0]
            
            if pd.isna(pe):
                return 'normal'
            
            if pe <= self.config.low_pe_threshold:
                return 'very_low'
            elif pe <= self.config.high_pe_threshold:
                return 'low'
            elif pe >= self.config.high_pe_threshold * 1.5:
                return 'very_high'
            elif pe >= self.config.high_pe_threshold:
                return 'high'
            else:
                return 'normal'
                
        except Exception as e:
            logger.warning(f"获取估值信号失败: {e}")
            return 'normal'
    
    def _execute_buy(self, date: datetime, code: str, price: float, shares: int, reason: str):
        actual_price = price * (1 + self.config.slippage)
        amount = shares * actual_price
        commission = max(5.0, amount * self.config.commission_rate)
        
        total_cost = amount + commission
        
        if total_cost > self.cash:
            shares = int((self.cash - 5) / (actual_price * (1 + self.config.commission_rate)))
            amount = shares * actual_price
            commission = max(5.0, amount * self.config.commission_rate)
            total_cost = amount + commission
        
        if shares <= 0:
            return
        
        self.cash -= total_cost
        self.position += shares
        
        record = TradeRecord(
            date=date,
            code=code,
            action='买入',
            price=actual_price,
            shares=shares,
            amount=amount,
            commission=commission,
            shares_after=self.position,
            reason=reason
        )
        self.trade_records.append(record)
    
    def _execute_sell(self, date: datetime, code: str, price: float, shares: int, reason: str):
        actual_price = price * (1 - self.config.slippage)
        shares = min(shares, self.position)
        
        if shares <= 0:
            return
        
        amount = shares * actual_price
        commission = max(5.0, amount * self.config.commission_rate)
        stamp_tax = amount * 0.001 if self.config.stamp_tax else 0
        
        self.cash += amount - commission - stamp_tax
        self.position -= shares
        
        record = TradeRecord(
            date=date,
            code=code,
            action='卖出',
            price=actual_price,
            shares=shares,
            amount=amount,
            commission=commission + stamp_tax,
            shares_after=self.position,
            reason=reason
        )
        self.trade_records.append(record)
    
    def _execute_risk_control(self, date: datetime, code: str, price: float, reason: str):
        shares_to_sell = int(self.position * 0.5)
        if shares_to_sell > 0:
            self._execute_sell(date, code, price, shares_to_sell, reason)
    
    def _add_benchmark_values(self, benchmark_data: pd.DataFrame):
        benchmark_data = benchmark_data.sort_values('date').reset_index(drop=True)
        benchmark_data['benchmark_value'] = (
            benchmark_data['close'] / benchmark_data['close'].iloc[0] * self.config.initial_capital
        )
        
        for i, dv in enumerate(self.daily_values):
            benchmark_row = benchmark_data[benchmark_data['date'] == dv['date']]
            if len(benchmark_row) > 0:
                self.daily_values[i]['benchmark_value'] = benchmark_row['benchmark_value'].iloc[0]
            else:
                prev_benchmark = benchmark_data[benchmark_data['date'] <= dv['date']].tail(1)
                if len(prev_benchmark) > 0:
                    self.daily_values[i]['benchmark_value'] = prev_benchmark['benchmark_value'].iloc[0]
    
    def _calculate_results(self, price_data: pd.DataFrame, 
                          benchmark_data: pd.DataFrame = None) -> Dict[str, Any]:
        if len(self.daily_values) == 0:
            return {'error': '无回测数据'}
        
        df = pd.DataFrame(self.daily_values)
        
        total_return = (df['total_value'].iloc[-1] / self.config.initial_capital - 1) * 100
        
        days = (df['date'].iloc[-1] - df['date'].iloc[0]).days
        years = days / 365.25
        annual_return = ((df['total_value'].iloc[-1] / self.config.initial_capital) ** (1/years) - 1) * 100 if years > 0 else 0
        
        max_drawdown = df['drawdown'].max() * 100
        
        trades = self.trade_records
        buy_trades = [t for t in trades if t.action == '买入']
        sell_trades = [t for t in trades if t.action == '卖出']
        
        total_trades = len(trades)
        
        win_trades = 0
        total_profit = 0
        for i, sell in enumerate(sell_trades):
            if i < len(buy_trades):
                buy = buy_trades[i]
                profit = (sell.price - buy.price) * sell.shares - sell.commission - buy.commission
                total_profit += profit
                if profit > 0:
                    win_trades += 1
        
        win_rate = (win_trades / len(sell_trades) * 100) if len(sell_trades) > 0 else 0
        
        benchmark_return = 0
        if 'benchmark_value' in df.columns and df['benchmark_value'].iloc[-1] > 0:
            benchmark_return = (df['benchmark_value'].iloc[-1] / self.config.initial_capital - 1) * 100
        
        df['daily_return'] = df['total_value'].pct_change()
        excess_returns = df['daily_return'] - 0.03/252
        std_excess = excess_returns.std()
        mean_excess = excess_returns.mean()
        sharpe_ratio = (mean_excess / std_excess * np.sqrt(252)) if std_excess and std_excess > 0 else 0
        
        return {
            'total_return': round(total_return, 2),
            'annual_return': round(annual_return, 2),
            'max_drawdown': round(max_drawdown, 2),
            'total_trades': total_trades,
            'win_rate': round(win_rate, 2),
            'benchmark_return': round(benchmark_return, 2),
            'sharpe_ratio': round(sharpe_ratio, 2),
            'final_value': round(df['total_value'].iloc[-1], 2),
            'trade_records': [t.to_dict() for t in trades],
            'daily_values': df.to_dict('records'),
            'config': self.config.to_dict()
        }
