from enum import Enum
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Dict, Any
import pandas as pd
import numpy as np
from loguru import logger

from .indicators import TechnicalIndicators


class SignalType(Enum):
    BUY = "buy"
    SELL = "sell"
    HOLD = "hold"


@dataclass
class TradingSignal:
    """交易信号"""
    date: datetime
    signal_type: SignalType
    price: float
    confidence: float
    reason: str
    indicators: Dict[str, float]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "date": self.date.strftime("%Y-%m-%d"),
            "signal_type": self.signal_type.value,
            "price": self.price,
            "confidence": self.confidence,
            "reason": self.reason,
            "indicators": self.indicators
        }


class TrendStrategy:
    """趋势交易策略"""
    
    def __init__(
        self,
        ma_fast: int = 5,
        ma_slow: int = 20,
        rsi_oversold: float = 30,
        rsi_overbought: float = 70,
        stop_loss_pct: float = 0.08,
        take_profit_pct: float = 0.15
    ):
        self.ma_fast = ma_fast
        self.ma_slow = ma_slow
        self.rsi_oversold = rsi_oversold
        self.rsi_overbought = rsi_overbought
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
    
    def analyze(self, df: pd.DataFrame) -> Dict[str, Any]:
        """分析股票数据
        
        Args:
            df: 日线数据
            
        Returns:
            分析结果字典
        """
        if len(df) < self.ma_slow:
            return {"error": "数据不足"}
        
        indicators = TechnicalIndicators.calculate_all(df)
        
        latest = {
            "close": df["close"].iloc[-1],
            "volume": df["volume"].iloc[-1],
            "high": df["high"].iloc[-1],
            "low": df["low"].iloc[-1],
            "open": df["open"].iloc[-1],
        }
        
        for name, series in indicators.items():
            if not series.empty:
                latest[name] = series.iloc[-1]
        
        ma20_deviation = TechnicalIndicators.ma_deviation(df["close"], indicators["ma20"]).iloc[-1]
        ma60_deviation = TechnicalIndicators.ma_deviation(df["close"], indicators["ma60"]).iloc[-1] if len(df) >= 60 else 0
        
        vol_ratio = latest["volume"] / latest["vol_ma10"] if latest["vol_ma10"] > 0 else 1
        
        # 计算市场分歧相关变量
        open_price = df["close"].iloc[-2] if len(df) >= 2 else df["close"].iloc[-1]
        close_price = df["close"].iloc[-1]
        high_price = df["high"].iloc[-1]
        pct_change = (close_price - open_price) / open_price * 100
        k_body = abs(close_price - open_price)
        upper_shadow = high_price - max(open_price, close_price)
        
        divergence_score_series = TechnicalIndicators.market_divergence_score(
            df["close"], df["high"], df["low"], df["volume"], indicators["vol_ma10"]
        )
        divergence_score = int(divergence_score_series.iloc[-1])
        
        recent_return_5d = (df["close"].iloc[-1] / df["close"].iloc[-6] - 1) * 100 if len(df) >= 6 else 0
        
        ai_confidence_result = TechnicalIndicators.calculate_ai_confidence(
            ma20_deviation, ma60_deviation, vol_ratio, divergence_score, recent_return_5d,
            indicators.get("ma5"), indicators.get("ma10"), indicators.get("ma20"), indicators.get("ma60"),
            win_rate=50.0
        )
        ai_confidence = ai_confidence_result.get("total_score", 0)
        
        trend = self._determine_trend(indicators)
        strength = self._calculate_trend_strength(indicators)
        position = self._calculate_position(df, indicators)
        
        support_levels = self._find_support_levels(df, indicators)
        resistance_levels = self._find_resistance_levels(df, indicators)
        
        detailed_indicators = self._build_detailed_indicators(
            df, indicators, latest, ma20_deviation, ma60_deviation, 
            vol_ratio, divergence_score, ai_confidence_result
        )
        
        # 市场分歧分析
        divergence_analysis = {
            "score": divergence_score,
            "level": "完全一致" if divergence_score == 0 else 
                     "轻微分歧" if divergence_score == 1 else
                     "健康分歧" if divergence_score == 2 else
                     "严重分歧" if divergence_score == 3 else
                     "极端分歧",
            "decision": "可开仓、加仓、持有" if divergence_score == 0 else
                        "可开仓、持有，谨慎加仓" if divergence_score == 1 else
                        "可持有，禁止开仓、加仓" if divergence_score == 2 else
                        "立即减仓，禁止开仓、加仓" if divergence_score == 3 else
                        "强制清仓，暂停开仓1个交易日",
            "details": [
                {
                    "name": "量能分歧",
                    "condition": "当日成交量＞1.2×VOL10 且 当日涨幅＜1%",
                    "current_value": f"量比:{vol_ratio:.2f} 涨幅:{pct_change:.2f}%",
                    "satisfied": "是" if (vol_ratio > 1.2) and (pct_change < 1) else "否",
                    "impact": "高"
                },
                {
                    "name": "价格分歧",
                    "condition": "当日涨幅＜1% 且 长上影线长度＞2×K线实体长度",
                    "current_value": f"涨幅:{pct_change:.2f}% 上影线/实体:{upper_shadow/k_body:.1f}倍" if k_body > 0 else f"涨幅:{pct_change:.2f}%",
                    "satisfied": "是" if (pct_change < 1) and (k_body > 0) and (upper_shadow > 2 * k_body) else "否",
                    "impact": "高"
                },
                {
                    "name": "结构分歧",
                    "condition": "标的所属板块下跌家数＞上涨家数 且 标的当日涨跌幅＜对应大盘指数涨跌幅",
                    "current_value": "需板块数据",
                    "satisfied": "未计算",
                    "impact": "中"
                },
                {
                    "name": "龙头分歧",
                    "condition": "标的所属板块龙头股当日冲高回落≥2%",
                    "current_value": "需龙头数据",
                    "satisfied": "未计算",
                    "impact": "中"
                }
            ]
        }
        
        analysis = {
            "latest_price": latest["close"],
            "latest_date": df["date"].iloc[-1].strftime("%Y-%m-%d"),
            "indicators": {k: round(v, 4) if isinstance(v, (int, float)) else v 
                          for k, v in latest.items() if not pd.isna(v)},
            "detailed_indicators": detailed_indicators,
            "trend": trend,
            "trend_strength": strength,
            "position_signal": position,
            "support_levels": support_levels,
            "resistance_levels": resistance_levels,
            "volume_analysis": self._analyze_volume(df, indicators),
            "risk_level": self._calculate_risk_level(df, indicators),
            "ma20_deviation": round(ma20_deviation, 2),
            "ma60_deviation": round(ma60_deviation, 2),
            "vol_ratio": round(vol_ratio, 2),
            "divergence_score": divergence_score,
            "divergence_analysis": divergence_analysis,
            "ai_confidence": round(ai_confidence, 1),
            "ai_confidence_details": ai_confidence_result,
        }
        
        return analysis
    
    def _build_detailed_indicators(
        self, 
        df: pd.DataFrame, 
        indicators: Dict[str, pd.Series],
        latest: Dict,
        ma20_deviation: float,
        ma60_deviation: float,
        vol_ratio: float,
        divergence_score: int,
        ai_confidence_result: Dict[str, Any]
    ) -> List[Dict[str, str]]:
        """构建详细指标列表"""
        close = latest["close"]
        
        ai_confidence = ai_confidence_result.get("total_score", 0)
        ai_level = ai_confidence_result.get("level", "未知")
        ai_details = ai_confidence_result.get("details", {})
        
        detailed = [
            {
                "name": "MA20（20日均线）",
                "formula": "近20日收盘价算术平均值",
                "function": "判断短期趋势",
                "threshold": f"当前: {latest['ma20']:.2f} | 偏离度: {ma20_deviation:+.2f}%",
                "judgment": "收盘价>MA20=短期多头" if close > latest["ma20"] else "收盘价<MA20=短期空头"
            },
            {
                "name": "MA60（60日均线）",
                "formula": "近60日收盘价算术平均值",
                "function": "确认中期趋势、过滤假突破",
                "threshold": f"当前: {latest['ma60']:.2f} | 偏离度: {ma60_deviation:+.2f}%",
                "judgment": "收盘价>MA60=中期多头(可开仓)" if close > latest["ma60"] else "收盘价<MA60=中期空头(观望)"
            },
            {
                "name": "VOL10（10日均量）",
                "formula": "近10日成交量算术平均值",
                "function": "验证量能有效性",
                "threshold": f"当前: {latest['vol_ma10']:.0f} | 量比: {vol_ratio:.2f}",
                "judgment": self._get_volume_judgment(vol_ratio)
            },
            {
                "name": "AI置信度",
                "formula": f"MA偏离度({ai_details.get('ma_deviation', {}).get('score', 0):.1f}分) + 量能比值({ai_details.get('volume_ratio', {}).get('score', 0):.1f}分) + 分线打分({ai_details.get('trend_alignment', {}).get('score', 0):.1f}分) + 近5日涨跌幅({ai_details.get('recent_return', {}).get('score', 0):.1f}分) + 胜率历史({ai_details.get('win_rate', {}).get('score', 0):.1f}分)",
                "function": "过滤假信号、提升胜率",
                "threshold": f"总分: {ai_confidence:.1f}分 | 等级: {ai_level}",
                "judgment": f"{ai_level} - {ai_confidence_result.get('level_desc', '')}"
            },
            {
                "name": "止损比例",
                "formula": "浮亏=(现价-持仓成本)/持仓成本×100%",
                "function": "严控下行风险、强制止损",
                "threshold": "A股: 10% | 纳指ETF/比特币: 8%",
                "judgment": f"建议止损价: {close * 0.9:.2f} (10%)"
            },
            {
                "name": "RSI（相对强弱指数）",
                "formula": "RSI=100-100/(1+RS)，RS=N日上涨均值/N日下跌均值",
                "function": "判断超买超卖状态",
                "threshold": f"当前: {latest['rsi']:.1f}",
                "judgment": self._get_rsi_judgment(latest["rsi"])
            },
            {
                "name": "MACD",
                "formula": "MACD线=EMA12-EMA26，信号线=EMA9(MACD线)",
                "function": "判断趋势方向和动能",
                "threshold": f"DIF: {latest['macd']:.4f} | DEA: {latest['macd_signal']:.4f}",
                "judgment": "MACD金叉，看涨" if latest["macd"] > latest["macd_signal"] else "MACD死叉，看跌"
            },
            {
                "name": "KDJ指标",
                "formula": "K=RSV的M1日移动平均，D=K的M2日移动平均，J=3K-2D",
                "function": "判断超买超卖和转折点",
                "threshold": f"K: {latest['k']:.1f} | D: {latest['d']:.1f} | J: {latest['j']:.1f}",
                "judgment": self._get_kdj_judgment(latest["k"], latest["d"], latest["j"])
            },
            {
                "name": "布林带",
                "formula": "中轨=MA20，上轨=中轨+2σ，下轨=中轨-2σ",
                "function": "判断价格波动区间",
                "threshold": f"上轨: {latest['boll_upper']:.2f} | 下轨: {latest['boll_lower']:.2f}",
                "judgment": self._get_boll_judgment(close, latest["boll_upper"], latest["boll_lower"])
            },
            {
                "name": "ATR通道",
                "formula": "中轨=MA20，上轨=中轨+2×ATR，下轨=中轨-2×ATR",
                "function": "基于波动率的趋势通道",
                "threshold": f"上轨: {latest.get('atr_upper', 0):.2f} | 下轨: {latest.get('atr_lower', 0):.2f} | ATR: {latest.get('atr_channel', 0):.2f}",
                "judgment": self._get_atr_judgment(close, latest.get("atr_upper", 0), latest.get("atr_lower", 0), latest.get("atr_middle", 0), latest.get("atr_signal", "in_channel"))
            },
        ]
        
        return detailed
    
    def _get_atr_judgment(self, close: float, atr_upper: float, atr_lower: float, atr_middle: float, atr_signal: str) -> str:
        """ATR通道判断"""
        if atr_signal == 'breakout_up':
            return f"突破上轨({atr_upper:.2f})，波动率放大，多头强势"
        elif atr_signal == 'breakout_down':
            return f"跌破下轨({atr_lower:.2f})，波动率放大，空头强势"
        elif atr_signal == 'above_middle':
            return f"通道上半区，多头占优，中轨{atr_middle:.2f}"
        elif atr_signal == 'below_middle':
            return f"通道下半区，空头占优，中轨{atr_middle:.2f}"
        else:
            return f"通道内运行，波动率正常"
    
    def _get_volume_judgment(self, vol_ratio: float) -> str:
        if vol_ratio > 1.2:
            return "放量(量能充足)"
        elif vol_ratio < 0.8:
            return "缩量(量能不足)"
        else:
            return "量能正常"
    
    def _get_divergence_judgment(self, score: int) -> str:
        if score == 0:
            return "完全一致，可开仓、加仓、持有"
        elif score == 1:
            return "轻微分歧，可开仓、持有，谨慎加仓"
        elif score == 2:
            return "健康分歧，可持有，禁止开仓、加仓"
        elif score == 3:
            return "严重分歧，立即减仓，禁止开仓、加仓"
        else:
            return "极端分歧，强制清仓，暂停开仓1个交易日"
    
    def _get_ai_confidence_judgment(self, confidence: float) -> str:
        if confidence >= 80:
            return "极端优质信号"
        elif confidence >= 60:
            return "优质信号"
        elif confidence >= 40:
            return "有效信号"
        elif confidence >= 30:
            return "信号较弱"
        else:
            return "信号无效"
    
    def _get_rsi_judgment(self, rsi: float) -> str:
        if rsi > 80:
            return "严重超买，注意回调风险"
        elif rsi > 70:
            return "超买区域"
        elif rsi < 20:
            return "严重超卖，可能反弹"
        elif rsi < 30:
            return "超卖区域"
        else:
            return "正常区间"
    
    def _get_kdj_judgment(self, k: float, d: float, j: float) -> str:
        if k > 80 and d > 80:
            return "超买区域，注意风险"
        elif k < 20 and d < 20:
            return "超卖区域，关注机会"
        elif k > d:
            return "K线在D线上方，偏多"
        else:
            return "K线在D线下方，偏空"
    
    def _get_boll_judgment(self, close: float, upper: float, lower: float) -> str:
        if close > upper:
            return "突破上轨，强势或超买"
        elif close < lower:
            return "跌破下轨，弱势或超卖"
        elif close > (upper + lower) / 2:
            return "中轨上方，偏强"
        else:
            return "中轨下方，偏弱"
    
    def _determine_trend(self, indicators: Dict[str, pd.Series]) -> str:
        """判断趋势方向"""
        ma5 = indicators["ma5"].iloc[-1]
        ma10 = indicators["ma10"].iloc[-1]
        ma20 = indicators["ma20"].iloc[-1]
        ma60 = indicators.get("ma60")
        
        if ma60 is not None and not ma60.empty:
            ma60_val = ma60.iloc[-1]
        else:
            ma60_val = ma20
        
        if ma5 > ma10 > ma20 > ma60_val:
            return "strong_up"
        elif ma5 > ma10 > ma20:
            return "up"
        elif ma5 < ma10 < ma20 < ma60_val:
            return "strong_down"
        elif ma5 < ma10 < ma20:
            return "down"
        else:
            return "sideways"
    
    def _calculate_trend_strength(self, indicators: Dict[str, pd.Series]) -> float:
        """计算趋势强度"""
        strength = indicators["trend_strength"].iloc[-1]
        if pd.isna(strength):
            return 50.0
        return round(strength, 2)
    
    def _calculate_position(self, df: pd.DataFrame, indicators: Dict[str, pd.Series]) -> Dict[str, Any]:
        """计算持仓建议"""
        close = df["close"].iloc[-1]
        ma5 = indicators["ma5"].iloc[-1]
        ma20 = indicators["ma20"].iloc[-1]
        rsi = indicators["rsi"].iloc[-1]
        macd = indicators["macd"].iloc[-1]
        macd_signal = indicators["macd_signal"].iloc[-1]
        
        score = 0
        signals = []
        
        if close > ma5:
            score += 1
            signals.append("价格在MA5上方")
        else:
            score -= 1
            signals.append("价格在MA5下方")
        
        if close > ma20:
            score += 1
            signals.append("价格在MA20上方")
        else:
            score -= 1
            signals.append("价格在MA20下方")
        
        if ma5 > ma20:
            score += 1
            signals.append("MA5在MA20上方")
        else:
            score -= 1
            signals.append("MA5在MA20下方")
        
        if rsi < self.rsi_oversold:
            score += 2
            signals.append(f"RSI超卖({rsi:.1f})")
        elif rsi > self.rsi_overbought:
            score -= 2
            signals.append(f"RSI超买({rsi:.1f})")
        
        if macd > macd_signal and macd > 0:
            score += 1
            signals.append("MACD金叉且为正")
        elif macd < macd_signal and macd < 0:
            score -= 1
            signals.append("MACD死叉且为负")
        
        if score >= 3:
            position = "strong_buy"
        elif score >= 1:
            position = "buy"
        elif score <= -3:
            position = "strong_sell"
        elif score <= -1:
            position = "sell"
        else:
            position = "hold"
        
        return {
            "position": position,
            "score": score,
            "signals": signals
        }
    
    def _find_support_levels(self, df: pd.DataFrame, indicators: Dict[str, pd.Series]) -> List[float]:
        """寻找支撑位"""
        support = indicators["support"].iloc[-1]
        ma20 = indicators["ma20"].iloc[-1]
        boll_lower = indicators["boll_lower"].iloc[-1]
        
        levels = [support, ma20, boll_lower]
        levels = [l for l in levels if not pd.isna(l) and l > 0]
        levels = sorted(set([round(l, 2) for l in levels]), reverse=True)
        
        return levels[:3]
    
    def _find_resistance_levels(self, df: pd.DataFrame, indicators: Dict[str, pd.Series]) -> List[float]:
        """寻找阻力位"""
        resistance = indicators["resistance"].iloc[-1]
        boll_upper = indicators["boll_upper"].iloc[-1]
        
        levels = [resistance, boll_upper]
        levels = [l for l in levels if not pd.isna(l) and l > 0]
        levels = sorted(set([round(l, 2) for l in levels]))
        
        return levels[:3]
    
    def _analyze_volume(self, df: pd.DataFrame, indicators: Dict[str, pd.Series]) -> Dict[str, Any]:
        """分析成交量"""
        volume = df["volume"].iloc[-1]
        vol_ma5 = indicators["vol_ma5"].iloc[-1]
        vol_ma10 = indicators["vol_ma10"].iloc[-1]
        
        vol_ratio_5 = volume / vol_ma5 if vol_ma5 > 0 else 1
        vol_ratio_10 = volume / vol_ma10 if vol_ma10 > 0 else 1
        
        if vol_ratio_5 > 2:
            status = "放量"
        elif vol_ratio_5 > 1.5:
            status = "温和放量"
        elif vol_ratio_5 < 0.5:
            status = "缩量"
        else:
            status = "量能正常"
        
        return {
            "volume": volume,
            "vol_ma5": vol_ma5,
            "vol_ma10": vol_ma10,
            "vol_ratio_5": round(vol_ratio_5, 2),
            "vol_ratio_10": round(vol_ratio_10, 2),
            "status": status
        }
    
    def _calculate_risk_level(self, df: pd.DataFrame, indicators: Dict[str, pd.Series]) -> str:
        """计算风险等级"""
        close = df["close"].iloc[-1]
        atr = indicators["atr"].iloc[-1]
        rsi = indicators["rsi"].iloc[-1]
        
        atr_pct = atr / close * 100
        
        risk_score = 0
        
        if atr_pct > 5:
            risk_score += 2
        elif atr_pct > 3:
            risk_score += 1
        
        if rsi > 80:
            risk_score += 2
        elif rsi > 70:
            risk_score += 1
        elif rsi < 20:
            risk_score -= 1
        
        if risk_score >= 3:
            return "高风险"
        elif risk_score >= 1:
            return "中风险"
        elif risk_score <= -1:
            return "低风险"
        else:
            return "正常"
    
    def generate_signals(self, df: pd.DataFrame) -> List[TradingSignal]:
        """生成交易信号
        
        Args:
            df: 日线数据
            
        Returns:
            交易信号列表
        """
        signals = []
        indicators = TechnicalIndicators.calculate_all(df)
        
        # 计算市场分歧打分和AI置信度
        divergence_score_series = TechnicalIndicators.market_divergence_score(
            df["close"], df["high"], df["low"], df["volume"], indicators["vol_ma10"]
        )
        
        # 计算MA20和MA60
        ma20 = indicators["ma20"]
        ma60 = indicators.get("ma60", pd.Series([float('nan')] * len(df)))
        
        # 计算成交量相关指标
        vol_ma10 = indicators["vol_ma10"]
        
        # 计算近5日涨跌幅
        recent_return_5d = (df["close"] / df["close"].shift(5) - 1) * 100
        
        # 计算MA偏离度
        ma20_deviation = TechnicalIndicators.ma_deviation(df["close"], ma20)
        ma60_deviation = TechnicalIndicators.ma_deviation(df["close"], ma60)
        
        # 计算量能比值
        vol_ratio = df["volume"] / vol_ma10
        
        # 计算AI置信度
        ai_confidence = []
        for i in range(len(df)):
            if i >= 5 and not pd.isna(ma20_deviation.iloc[i]) and not pd.isna(ma60_deviation.iloc[i]):
                conf = TechnicalIndicators.calculate_ai_confidence(
                    ma20_deviation.iloc[i],
                    ma60_deviation.iloc[i],
                    vol_ratio.iloc[i],
                    int(divergence_score_series.iloc[i]),
                    recent_return_5d.iloc[i]
                )
            else:
                conf = 0
            ai_confidence.append(conf)
        ai_confidence = pd.Series(ai_confidence, index=df.index)
        
        # 持仓状态跟踪（模拟）
        holding = False
        position_size = 0  # 0: 空仓, 1: 底仓(1/3), 2: 半仓(2/3), 3: 满仓
        
        for i in range(max(self.ma_slow, 60), len(df)):
            date = df["date"].iloc[i]
            close = df["close"].iloc[i]
            volume = df["volume"].iloc[i]
            
            # 获取当前指标值
            current_ma20 = ma20.iloc[i]
            current_ma60 = ma60.iloc[i] if i < len(ma60) else float('nan')
            current_vol_ma10 = vol_ma10.iloc[i]
            current_divergence = int(divergence_score_series.iloc[i])
            current_ai_confidence = ai_confidence.iloc[i]
            current_vol_ratio = vol_ratio.iloc[i]
            
            # 检查连续条件
            # 连续3日收盘价站稳MA20+MA60
            consecutive_ma_days = 0
            for j in range(max(0, i-2), i+1):
                if df["close"].iloc[j] > ma20.iloc[j] and (pd.isna(ma60.iloc[j]) or df["close"].iloc[j] > ma60.iloc[j]):
                    consecutive_ma_days += 1
            
            # 连续5日收盘价站稳MA20
            consecutive_ma20_days = 0
            for j in range(max(0, i-4), i+1):
                if df["close"].iloc[j] > ma20.iloc[j]:
                    consecutive_ma20_days += 1
            
            # 连续3日成交量>1.2×VOL10
            consecutive_vol_days = 0
            for j in range(max(0, i-2), i+1):
                if df["volume"].iloc[j] > 1.2 * vol_ma10.iloc[j]:
                    consecutive_vol_days += 1
            
            # 连续2日缩量且价格未创新高
            consecutive_shrink_days = 0
            price_innovated = False
            for j in range(max(0, i-1), i+1):
                if df["volume"].iloc[j] < 0.8 * vol_ma10.iloc[j]:
                    consecutive_shrink_days += 1
            # 检查是否创新高（最近10天）
            recent_high = df["high"].iloc[max(0, i-9):i+1].max()
            if close >= recent_high:
                price_innovated = True
            
            # 单日跌幅
            if i > 0:
                daily_pct_change = (close - df["close"].iloc[i-1]) / df["close"].iloc[i-1] * 100
            else:
                daily_pct_change = 0
            
            # 卖出信号判断（满足任一即触发）
            sell_signal = False
            sell_reasons = []
            
            # 1. 趋势破位
            if close < current_ma20 or (not pd.isna(current_ma60) and close < current_ma60):
                sell_signal = True
                sell_reasons.append("趋势破位")
            
            # 2. 量能失效
            if consecutive_shrink_days >= 2 and not price_innovated:
                sell_signal = True
                sell_reasons.append("量能失效")
            
            # 3. 风控触发
            if current_divergence >= 3:
                sell_signal = True
                sell_reasons.append("市场严重分歧")
            
            # 4. AI预警
            if current_ai_confidence < 30:
                sell_signal = True
                sell_reasons.append("AI信号无效")
            
            # 买入信号判断
            buy_signal = False
            buy_reasons = []
            buy_type = ""
            
            # 底仓买入
            if not holding and close > current_ma20 and volume > 1.2 * current_vol_ma10 and current_divergence <= 2 and current_ai_confidence >= 40:
                buy_signal = True
                buy_reasons.append("底仓买入条件满足")
                buy_type = "底仓买入"
            
            # 常规加仓
            elif holding and position_size < 2:
                # 条件1: 连续3日收盘价站稳MA20+MA60 + 每日成交量>1×VOL10
                condition1 = consecutive_ma_days >= 3
                vol_condition1 = True
                for j in range(max(0, i-2), i+1):
                    if df["volume"].iloc[j] <= vol_ma10.iloc[j]:
                        vol_condition1 = False
                        break
                
                # 条件2: 单日跌幅≥2.5% 且 收盘价>MA20 + AI置信度≥60分
                condition2 = daily_pct_change <= -2.5 and close > current_ma20 and current_ai_confidence >= 60
                
                if (condition1 and vol_condition1) or condition2:
                    buy_signal = True
                    buy_reasons.append("常规加仓条件满足")
                    buy_type = "常规加仓"
            
            # 极端加仓
            elif holding and position_size < 3 and consecutive_ma20_days >= 5 and consecutive_vol_days >= 3 and current_ai_confidence >= 80 and current_divergence <= 1:
                buy_signal = True
                buy_reasons.append("极端加仓条件满足")
                buy_type = "极端加仓"
            
            # 生成卖出信号
            if sell_signal:
                signal = TradingSignal(
                    date=date,
                    signal_type=SignalType.SELL,
                    price=close,
                    confidence=1.0,
                    reason="; ".join(sell_reasons),
                    indicators={
                        "ma20": round(current_ma20, 2),
                        "ma60": round(current_ma60, 2) if not pd.isna(current_ma60) else None,
                        "divergence_score": current_divergence,
                        "ai_confidence": round(current_ai_confidence, 1),
                        "volume_ratio": round(current_vol_ratio, 2)
                    }
                )
                signals.append(signal)
                holding = False
                position_size = 0
            
            # 生成买入信号
            elif buy_signal:
                signal = TradingSignal(
                    date=date,
                    signal_type=SignalType.BUY,
                    price=close,
                    confidence=current_ai_confidence / 100,
                    reason=f"{buy_type}; ".join(buy_reasons),
                    indicators={
                        "ma20": round(current_ma20, 2),
                        "ma60": round(current_ma60, 2) if not pd.isna(current_ma60) else None,
                        "divergence_score": current_divergence,
                        "ai_confidence": round(current_ai_confidence, 1),
                        "volume_ratio": round(current_vol_ratio, 2)
                    }
                )
                signals.append(signal)
                holding = True
                # 更新持仓大小
                if buy_type == "底仓买入":
                    position_size = 1
                elif buy_type == "常规加仓":
                    position_size = min(2, position_size + 1)
                elif buy_type == "极端加仓":
                    position_size = 3
            
            # 持有信号（如果没有买入或卖出信号）
            elif holding:
                # 检查持有条件
                hold_condition = True
                
                # 1. 收盘价>MA20
                if close <= current_ma20:
                    hold_condition = False
                
                # 2. 市场分歧打分≤2分
                if current_divergence > 2:
                    hold_condition = False
                
                # 3. AI置信度≥30分
                if current_ai_confidence < 30:
                    hold_condition = False
                
                # 4. 未出现连续2日缩量且价格未创新高
                if consecutive_shrink_days >= 2 and not price_innovated:
                    hold_condition = False
                
                if hold_condition:
                    signal = TradingSignal(
                        date=date,
                        signal_type=SignalType.HOLD,
                        price=close,
                        confidence=0.5,
                        reason="持有条件满足",
                        indicators={
                            "ma20": round(current_ma20, 2),
                            "divergence_score": current_divergence,
                            "ai_confidence": round(current_ai_confidence, 1)
                        }
                    )
                    signals.append(signal)
        
        return signals
    
    def calculate_position_size(
        self,
        total_capital: float,
        current_price: float,
        atr: float,
        risk_per_trade: float = 0.02
    ) -> Dict[str, Any]:
        """计算仓位大小
        
        Args:
            total_capital: 总资金
            current_price: 当前价格
            atr: ATR值
            risk_per_trade: 单笔风险比例
            
        Returns:
            仓位信息
        """
        risk_amount = total_capital * risk_per_trade
        stop_loss_price = current_price - 2 * atr
        stop_loss_pct = (current_price - stop_loss_price) / current_price
        
        position_value = risk_amount / stop_loss_pct
        shares = int(position_value / current_price / 100) * 100
        
        return {
            "shares": shares,
            "position_value": shares * current_price,
            "stop_loss_price": round(stop_loss_price, 2),
            "stop_loss_pct": round(stop_loss_pct * 100, 2),
            "take_profit_price": round(current_price * (1 + self.take_profit_pct), 2),
            "risk_amount": round(risk_amount, 2)
        }
