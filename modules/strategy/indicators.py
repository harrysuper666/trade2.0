import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional, Any
from loguru import logger


class TechnicalIndicators:
    """技术指标计算类"""
    
    @staticmethod
    def sma(data: pd.Series, period: int) -> pd.Series:
        """简单移动平均线"""
        return data.rolling(window=period).mean()
    
    @staticmethod
    def ema(data: pd.Series, period: int) -> pd.Series:
        """指数移动平均线"""
        return data.ewm(span=period, adjust=False).mean()
    
    @staticmethod
    def macd(
        close: pd.Series,
        fast_period: int = 12,
        slow_period: int = 26,
        signal_period: int = 9
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """MACD指标
        
        Returns:
            (MACD线, 信号线, 柱状图)
        """
        ema_fast = TechnicalIndicators.ema(close, fast_period)
        ema_slow = TechnicalIndicators.ema(close, slow_period)
        macd_line = ema_fast - ema_slow
        signal_line = TechnicalIndicators.ema(macd_line, signal_period)
        histogram = macd_line - signal_line
        return macd_line, signal_line, histogram
    
    @staticmethod
    def rsi(close: pd.Series, period: int = 14) -> pd.Series:
        """相对强弱指数"""
        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    @staticmethod
    def kdj(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        n: int = 9,
        m1: int = 3,
        m2: int = 3
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """KDJ指标
        
        Returns:
            (K值, D值, J值)
        """
        lowest_low = low.rolling(window=n).min()
        highest_high = high.rolling(window=n).max()
        
        rsv = (close - lowest_low) / (highest_high - lowest_low) * 100
        rsv = rsv.fillna(50)
        
        k = rsv.ewm(alpha=1/m1, adjust=False).mean()
        d = k.ewm(alpha=1/m2, adjust=False).mean()
        j = 3 * k - 2 * d
        
        return k, d, j
    
    @staticmethod
    def bollinger_bands(
        close: pd.Series,
        period: int = 20,
        std_dev: float = 2.0
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """布林带
        
        Returns:
            (上轨, 中轨, 下轨)
        """
        middle = close.rolling(window=period).mean()
        std = close.rolling(window=period).std()
        upper = middle + std_dev * std
        lower = middle - std_dev * std
        return upper, middle, lower
    
    @staticmethod
    def atr(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        period: int = 14
    ) -> pd.Series:
        """平均真实波幅 (ATR) - Wilder平滑法
        
        计算逻辑:
        1. TR(真实波幅) = max(H-L, |H-前C|, |L-前C|)
        2. 初始ATR = 前N日TR的总和 / N
        3. 后续ATR = 前一日ATR × (N-1)/N + 当日TR × 1/N
        
        Args:
            high: 最高价序列
            low: 最低价序列
            close: 收盘价序列
            period: ATR周期，日线默认14日
            
        Returns:
            ATR序列
        """
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        
        atr = pd.Series(index=close.index, dtype=float)
        
        if len(tr) < period:
            return atr
        
        atr.iloc[:period] = np.nan
        
        first_atr = tr.iloc[1:period+1].mean()
        atr.iloc[period] = first_atr
        
        for i in range(period + 1, len(tr)):
            if pd.notna(tr.iloc[i]) and pd.notna(atr.iloc[i-1]):
                atr.iloc[i] = atr.iloc[i-1] * (period - 1) / period + tr.iloc[i] / period
            else:
                atr.iloc[i] = np.nan
        
        return atr
    
    @staticmethod
    def atr_channel(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        period: int = 14,
        multiplier: float = 2.0,
        use_ma: bool = True,
        ma_period: int = 20
    ) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
        """ATR通道
        
        基于ATR构建趋势通道:
        - 中轨 = 收盘价 或 MA20均线
        - 上轨 = 中轨 + 倍数 × ATR
        - 下轨 = 中轨 - 倍数 × ATR
        
        用法:
        - 价格突破上轨: 波动率放大，趋势强势（多头延续）
        - 价格跌破下轨: 波动率放大，趋势弱势（空头延续）
        - 价格回到通道内: 波动率收敛，趋势可能反转
        
        Args:
            high: 最高价序列
            low: 最低价序列
            close: 收盘价序列
            period: ATR周期，日线默认14日
            multiplier: ATR倍数，默认2倍（常规趋势跟踪）
                       1.5倍: 敏感型策略（抓短期突破）
                       2.5倍: 稳健型策略（过滤假突破）
            use_ma: 是否使用均线作为中轨，True使用MA20，False使用收盘价
            ma_period: 均线周期，默认20
            
        Returns:
            (上轨, 中轨, 下轨, ATR)
        """
        atr = TechnicalIndicators.atr(high, low, close, period)
        
        if use_ma:
            middle = TechnicalIndicators.sma(close, ma_period)
        else:
            middle = close
        
        upper = middle + multiplier * atr
        lower = middle - multiplier * atr
        
        return upper, middle, lower, atr
    
    @staticmethod
    def atr_signal(
        close: pd.Series,
        atr_upper: pd.Series,
        atr_lower: pd.Series,
        atr_middle: pd.Series
    ) -> pd.Series:
        """ATR通道信号
        
        Args:
            close: 收盘价序列
            atr_upper: ATR通道上轨
            atr_lower: ATR通道下轨
            atr_middle: ATR通道中轨
            
        Returns:
            信号序列: 'breakout_up', 'breakout_down', 'above_middle', 'below_middle', 'in_channel'
        """
        signals = pd.Series('in_channel', index=close.index)
        
        signals[close > atr_upper] = 'breakout_up'
        signals[close < atr_lower] = 'breakout_down'
        
        in_channel = (close >= atr_lower) & (close <= atr_upper)
        above_middle = (close > atr_middle) & in_channel
        below_middle = (close < atr_middle) & in_channel
        
        signals[above_middle] = 'above_middle'
        signals[below_middle] = 'below_middle'
        
        return signals
    
    @staticmethod
    def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
        """能量潮指标"""
        direction = np.where(close > close.shift(1), 1, 
                            np.where(close < close.shift(1), -1, 0))
        obv = (volume * direction).cumsum()
        return pd.Series(obv, index=close.index)
    
    @staticmethod
    def williams_r(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        period: int = 14
    ) -> pd.Series:
        """威廉指标"""
        highest_high = high.rolling(window=period).max()
        lowest_low = low.rolling(window=period).min()
        wr = (highest_high - close) / (highest_high - lowest_low) * -100
        return wr
    
    @staticmethod
    def cci(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        period: int = 20
    ) -> pd.Series:
        """顺势指标"""
        tp = (high + low + close) / 3
        sma_tp = tp.rolling(window=period).mean()
        mad = tp.rolling(window=period).apply(lambda x: np.abs(x - x.mean()).mean())
        cci = (tp - sma_tp) / (0.015 * mad)
        return cci
    
    @staticmethod
    def volume_ma(volume: pd.Series, period: int = 5) -> pd.Series:
        """成交量均线"""
        return volume.rolling(window=period).mean()
    
    @staticmethod
    def trend_strength(close: pd.Series, period: int = 20) -> pd.Series:
        """趋势强度 (ADX简化版)"""
        returns = close.pct_change()
        up_moves = returns.where(returns > 0, 0)
        down_moves = (-returns).where(returns < 0, 0)
        
        up_avg = up_moves.rolling(window=period).mean()
        down_avg = down_moves.rolling(window=period).mean()
        
        strength = (up_avg - down_avg).abs() / (up_avg + down_avg + 1e-10) * 100
        return strength
    
    @staticmethod
    def support_resistance(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        period: int = 20
    ) -> Tuple[pd.Series, pd.Series]:
        """支撑位和阻力位"""
        resistance = high.rolling(window=period).max()
        support = low.rolling(window=period).min()
        return support, resistance
    
    @staticmethod
    def calculate_all(df: pd.DataFrame) -> Dict[str, pd.Series]:
        """计算所有常用指标
        
        Args:
            df: 包含OHLCV数据的DataFrame
            
        Returns:
            指标字典
        """
        indicators = {}
        
        indicators["ma5"] = TechnicalIndicators.sma(df["close"], 5)
        indicators["ma10"] = TechnicalIndicators.sma(df["close"], 10)
        indicators["ma20"] = TechnicalIndicators.sma(df["close"], 20)
        indicators["ma60"] = TechnicalIndicators.sma(df["close"], 60)
        
        indicators["ema12"] = TechnicalIndicators.ema(df["close"], 12)
        indicators["ema26"] = TechnicalIndicators.ema(df["close"], 26)
        
        macd, signal, hist = TechnicalIndicators.macd(df["close"])
        indicators["macd"] = macd
        indicators["macd_signal"] = signal
        indicators["macd_hist"] = hist
        
        indicators["rsi"] = TechnicalIndicators.rsi(df["close"])
        
        k, d, j = TechnicalIndicators.kdj(df["high"], df["low"], df["close"])
        indicators["k"] = k
        indicators["d"] = d
        indicators["j"] = j
        
        upper, middle, lower = TechnicalIndicators.bollinger_bands(df["close"])
        indicators["boll_upper"] = upper
        indicators["boll_middle"] = middle
        indicators["boll_lower"] = lower
        
        indicators["atr"] = TechnicalIndicators.atr(df["high"], df["low"], df["close"])
        
        atr_upper, atr_middle, atr_lower, atr_val = TechnicalIndicators.atr_channel(
            df["high"], df["low"], df["close"], period=14, multiplier=2.0, use_ma=True, ma_period=20
        )
        indicators["atr_upper"] = atr_upper
        indicators["atr_middle"] = atr_middle
        indicators["atr_lower"] = atr_lower
        indicators["atr_channel"] = atr_val
        
        indicators["atr_signal"] = TechnicalIndicators.atr_signal(
            df["close"], atr_upper, atr_lower, atr_middle
        )
        
        indicators["obv"] = TechnicalIndicators.obv(df["close"], df["volume"])
        indicators["wr"] = TechnicalIndicators.williams_r(df["high"], df["low"], df["close"])
        indicators["cci"] = TechnicalIndicators.cci(df["high"], df["low"], df["close"])
        
        indicators["vol_ma5"] = TechnicalIndicators.volume_ma(df["volume"], 5)
        indicators["vol_ma10"] = TechnicalIndicators.volume_ma(df["volume"], 10)
        
        indicators["trend_strength"] = TechnicalIndicators.trend_strength(df["close"])
        
        support, resistance = TechnicalIndicators.support_resistance(
            df["high"], df["low"], df["close"]
        )
        indicators["support"] = support
        indicators["resistance"] = resistance
        
        return indicators
    
    @staticmethod
    def ma_deviation(close: pd.Series, ma: pd.Series) -> pd.Series:
        """MA偏离度"""
        return (close - ma) / ma * 100
    
    @staticmethod
    def market_divergence_score(
        close: pd.Series,
        high: pd.Series,
        low: pd.Series,
        volume: pd.Series,
        vol_ma10: pd.Series
    ) -> pd.Series:
        """市场分歧打分 (0-4分)
        
        评分规则:
        1. 量能分歧：当日成交量＞1.2×VOL10 且 当日涨幅＜1%
        2. 价格分歧：当日涨幅＜1% 且 长上影线长度＞2×K线实体长度
        3. 结构分歧：板块跌多涨少 - 需外部数据（暂不计算）
        4. 龙头分歧：板块龙头冲高回落≥2% - 需外部数据（暂不计算）
        
        Returns:
            分数序列
        """
        # 计算当日涨幅 = (收盘价 - 开盘价) / 开盘价 × 100%
        # 注意：这里假设数据中包含open列
        open_price = close.shift(1)  # 假设前一天收盘价作为当天开盘价
        pct_change = (close - open_price) / open_price * 100
        
        vol_ratio = volume / vol_ma10
        
        score = pd.Series(0, index=close.index)
        
        # 1. 量能分歧
        condition1 = (vol_ratio > 1.2) & (pct_change < 1)
        score = score + condition1.astype(int)
        
        # 2. 价格分歧
        k_body = abs(close - open_price)
        upper_shadow = high - pd.concat([open_price, close], axis=1).max(axis=1)
        condition2 = (pct_change < 1) & (upper_shadow > 2 * k_body)
        score = score + condition2.astype(int)
        
        # 3. 结构分歧 - 需外部数据（暂不计算）
        # 4. 龙头分歧 - 需外部数据（暂不计算）
        
        return score
    
    @staticmethod
    def calculate_ai_confidence(
        ma20_deviation: float,
        ma60_deviation: float,
        vol_ratio: float,
        divergence_score: int,
        recent_return_5d: float,
        ma5: pd.Series = None,
        ma10: pd.Series = None,
        ma20: pd.Series = None,
        ma60: pd.Series = None,
        win_rate: float = 50.0
    ) -> Dict[str, Any]:
        """计算AI置信度 (0-100分)
        
        评分维度（梯度化 + 有限保底）:
        - 分线打分 (25分, 保底5分) - 核心趋势维度
        - MA偏离度 (20分, 保底4分) - 价格回归概率
        - 量能比值 (20分, 保底4分) - 量价匹配度
        - 近5日涨跌幅 (15分, 无保底) - 短期动能
        - 胜率历史 (20分, 保底5分) - 策略有效性
        
        Returns:
            包含总分和各维度得分的字典
        """
        trend_score = 5
        trend_desc = "均线数据不足"
        if ma5 is not None and ma10 is not None and ma20 is not None and ma60 is not None:
            ma5_val = ma5.iloc[-1] if len(ma5) > 0 else 0
            ma10_val = ma10.iloc[-1] if len(ma10) > 0 else 0
            ma20_val = ma20.iloc[-1] if len(ma20) > 0 else 0
            ma60_val = ma60.iloc[-1] if len(ma60) > 0 else 0
            
            ma5_prev = ma5.iloc[-2] if len(ma5) > 1 else ma5_val
            ma10_prev = ma10.iloc[-2] if len(ma10) > 1 else ma10_val
            ma20_prev = ma20.iloc[-2] if len(ma20) > 1 else ma20_val
            ma60_prev = ma60.iloc[-2] if len(ma60) > 1 else ma60_val
            
            ma5_up = ma5_val > ma5_prev
            ma10_up = ma10_val > ma10_prev
            ma20_up = ma20_val > ma20_prev
            ma60_up = ma60_val > ma60_prev
            
            is_bullish = ma5_val > ma10_val > ma20_val > ma60_val
            is_bearish = ma5_val < ma10_val < ma20_val < ma60_val
            
            if is_bullish:
                all_up = ma5_up and ma10_up and ma20_up and ma60_up
                if all_up:
                    trend_score = 25
                    trend_desc = "完美多头排列，趋势极强"
                elif ma60_up:
                    trend_score = 24
                    trend_desc = "强多头排列，MA60微向上"
                else:
                    trend_score = 20
                    trend_desc = "强多头排列，MA60走平"
            elif ma5_val > ma10_val and ma20_up:
                if ma20_val > ma60_val:
                    trend_score = 19
                    trend_desc = "弱多头排列，短期趋势明确"
                else:
                    trend_score = 15
                    trend_desc = "弱多头排列，MA20走平/微向上"
            elif ma5_val > ma10_val and not ma20_up:
                trend_score = max(8, 8 + (ma20_val - ma60_val) / ma60_val * 100)
                trend_score = min(14, max(8, trend_score))
                trend_desc = "混合排列，趋势分歧"
            elif is_bearish:
                trend_score = max(5, 5 + (1 if ma5_up else 0) + (1 if ma10_up else 0))
                trend_desc = "空头排列，趋势走弱"
            else:
                trend_score = 5
                trend_desc = "均线混乱"
        
        trend_score = max(5, min(25, trend_score))
        
        ma20_deviation_pct = abs(ma20_deviation) if ma20_deviation else 0
        ma60_deviation_pct = abs(ma60_deviation) if ma60_deviation else 0
        avg_deviation = ma20_deviation_pct * 0.6 + ma60_deviation_pct * 0.4
        
        if avg_deviation < 3:
            ma_score = 20
            ma_desc = "回归概率极高，趋势易延续"
        elif avg_deviation < 6:
            ma_score = 15 + (6 - avg_deviation) * 1.33
            ma_desc = "正常波动，趋势稳定"
        elif avg_deviation < 10:
            ma_score = max(8, 8 + (10 - avg_deviation) * 1.5)
            ma_desc = "轻度偏离，注意回归"
        elif avg_deviation < 15:
            ma_score = max(4, 4 + (15 - avg_deviation) * 0.8)
            ma_desc = "中度偏离，趋势可能反转"
        else:
            ma_score = max(0, 3 - (avg_deviation - 15) * 0.2)
            ma_desc = "极端偏离，趋势易反转"
        ma_score = max(4, min(20, ma_score))
        
        if 1.2 <= vol_ratio <= 2.0:
            vol_score = 20
            vol_desc = "放量确认趋势，量价匹配"
        elif 0.8 <= vol_ratio < 1.2:
            vol_score = 15 + (vol_ratio - 0.8) * 10
            vol_desc = "量能正常"
        elif 0.5 <= vol_ratio < 0.8:
            vol_score = max(8, 8 + (vol_ratio - 0.5) * 20)
            vol_desc = "缩量但未背离"
        elif 0.3 <= vol_ratio < 0.5:
            vol_score = max(4, 4 + (vol_ratio - 0.3) * 20)
            vol_desc = "明显缩量"
        elif vol_ratio < 0.3 or vol_ratio > 3.0:
            vol_score = max(0, 3 - abs(vol_ratio - 1.5) * 0.1)
            vol_desc = "极端量能，趋势不可信"
        else:
            vol_score = max(4, 4 + (3.0 - vol_ratio) * 2)
            vol_desc = "量能偏高"
        vol_score = max(4, min(20, vol_score))
        
        if 2 <= recent_return_5d <= 8:
            return_score = 15
            return_desc = "健康上涨，趋势可持续"
        elif 0 <= recent_return_5d < 2:
            return_score = 10 + recent_return_5d * 2
            return_desc = "温和上涨"
        elif -2 <= recent_return_5d < 0:
            return_score = 5 + (recent_return_5d + 2) * 2
            return_desc = "弱势整理"
        elif -5 <= recent_return_5d < -2:
            return_score = 1 + (recent_return_5d + 5) * 1
            return_desc = "小幅下跌，动能不足"
        else:
            return_score = 0
            return_desc = "超跌/过热，信号无效"
        return_score = max(0, min(15, return_score))
        
        if win_rate >= 70:
            win_score = 20
            win_desc = "策略有效性高"
        elif win_rate >= 60:
            win_score = 15 + (win_rate - 60) * 0.5
            win_desc = "策略较有效"
        elif win_rate >= 50:
            win_score = 10 + (win_rate - 50) * 0.5
            win_desc = "策略中性有效"
        elif win_rate >= 40:
            win_score = max(5, 5 + (win_rate - 40) * 0.5)
            win_desc = "策略有效性一般"
        else:
            win_score = max(0, win_rate * 0.1)
            win_desc = "策略有效性差"
        win_score = max(5, min(20, win_score))
        
        total_score = trend_score + ma_score + vol_score + return_score + win_score
        
        if total_score >= 85:
            level = "极优信号"
            level_desc = "强烈看多/看空，胜率极高"
        elif total_score >= 70:
            level = "优质信号"
            level_desc = "明确看多/看空，可重仓跟进"
        elif total_score >= 60:
            level = "合格信号"
            level_desc = "趋势明确，可轻仓操作"
        elif total_score >= 50:
            level = "谨慎信号"
            level_desc = "趋势模糊，观望为主"
        else:
            level = "无效信号"
            level_desc = "不建议操作"
        
        return {
            "total_score": round(total_score, 1),
            "level": level,
            "level_desc": level_desc,
            "details": {
                "trend_alignment": {
                    "score": round(trend_score, 1),
                    "weight": "25%",
                    "max_score": 25,
                    "description": trend_desc
                },
                "ma_deviation": {
                    "score": round(ma_score, 1),
                    "weight": "20%",
                    "max_score": 20,
                    "ma20_deviation": round(ma20_deviation_pct, 2),
                    "ma60_deviation": round(ma60_deviation_pct, 2),
                    "description": ma_desc
                },
                "volume_ratio": {
                    "score": round(vol_score, 1),
                    "weight": "20%",
                    "max_score": 20,
                    "value": round(vol_ratio, 2),
                    "description": vol_desc
                },
                "recent_return": {
                    "score": round(return_score, 1),
                    "weight": "15%",
                    "max_score": 15,
                    "value": round(recent_return_5d, 2),
                    "description": return_desc
                },
                "win_rate": {
                    "score": round(win_score, 1),
                    "weight": "20%",
                    "max_score": 20,
                    "value": round(win_rate, 1),
                    "description": win_desc
                }
            }
        }
