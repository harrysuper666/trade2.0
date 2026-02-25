import json
from typing import Dict, Any, Optional, List
from loguru import logger
import pandas as pd

from config.config import AI_CONFIG
from .indicators import TechnicalIndicators
from .strategy import TrendStrategy


class AIAnalyzer:
    """AI辅助分析类"""
    
    def __init__(self):
        self.api_key = AI_CONFIG["api_key"]
        self.base_url = AI_CONFIG["base_url"]
        self.model = AI_CONFIG["model"]
        self.client = None
        
        if self.api_key:
            self._init_client()
    
    def _init_client(self):
        """初始化OpenAI客户端"""
        try:
            from openai import OpenAI
            self.client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url
            )
            logger.info("AI客户端初始化成功")
        except Exception as e:
            logger.warning(f"AI客户端初始化失败: {e}")
            self.client = None
    
    def is_available(self) -> bool:
        """检查AI服务是否可用"""
        return self.client is not None
    
    def analyze_stock(
        self,
        df: pd.DataFrame,
        stock_code: str,
        stock_name: str = "",
        additional_info: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """AI分析股票
        
        Args:
            df: 日线数据
            stock_code: 股票代码
            stock_name: 股票名称
            additional_info: 额外信息
            
        Returns:
            AI分析结果
        """
        if not self.is_available():
            return {
                "success": False,
                "error": "AI服务未配置或不可用",
                "analysis": self._generate_local_analysis(df, stock_code, stock_name)
            }
        
        try:
            indicators = TechnicalIndicators.calculate_all(df)
            strategy = TrendStrategy()
            analysis = strategy.analyze(df)
            
            prompt = self._build_analysis_prompt(
                df, stock_code, stock_name, indicators, analysis, additional_info
            )
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": """你是一位专业的A股投资分析师，擅长技术分析和趋势交易。
请基于提供的数据进行客观分析，给出专业的投资建议。
分析时请注意：
1. 综合考虑多个技术指标，不要过度依赖单一指标
2. 关注风险控制，给出止损和止盈建议
3. 分析要简洁明了，重点突出
4. 给出明确的操作建议和风险提示"""
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.7,
                max_tokens=2000
            )
            
            ai_analysis = response.choices[0].message.content
            
            return {
                "success": True,
                "stock_code": stock_code,
                "stock_name": stock_name,
                "analysis": ai_analysis,
                "technical_data": {
                    "trend": analysis["trend"],
                    "trend_strength": analysis["trend_strength"],
                    "position_signal": analysis["position_signal"]["position"],
                    "risk_level": analysis["risk_level"]
                }
            }
            
        except Exception as e:
            logger.error(f"AI分析失败: {e}")
            return {
                "success": False,
                "error": str(e),
                "analysis": self._generate_local_analysis(df, stock_code, stock_name)
            }
    
    def _build_analysis_prompt(
        self,
        df: pd.DataFrame,
        stock_code: str,
        stock_name: str,
        indicators: Dict[str, pd.Series],
        analysis: Dict[str, Any],
        additional_info: Optional[Dict] = None
    ) -> str:
        """构建分析提示词"""
        latest = df.iloc[-1]
        prev = df.iloc[-2] if len(df) > 1 else latest
        
        prompt = f"""请分析以下A股股票的投资价值：

【基本信息】
股票代码：{stock_code}
股票名称：{stock_name}
分析日期：{latest['date'].strftime('%Y-%m-%d')}

【最新行情】
收盘价：{latest['close']:.2f}元
涨跌幅：{latest.get('pct_change', 0):.2f}%
成交量：{latest['volume']:.0f}手
换手率：{latest.get('turnover', 0):.2f}%

【技术指标】
移动平均线：
- MA5: {indicators['ma5'].iloc[-1]:.2f}元
- MA10: {indicators['ma10'].iloc[-1]:.2f}元
- MA20: {indicators['ma20'].iloc[-1]:.2f}元
- MA60: {indicators.get('ma60', pd.Series([0])).iloc[-1]:.2f}元

MACD：
- DIF: {indicators['macd'].iloc[-1]:.4f}
- DEA: {indicators['macd_signal'].iloc[-1]:.4f}
- 柱状图: {indicators['macd_hist'].iloc[-1]:.4f}

RSI(14): {indicators['rsi'].iloc[-1]:.2f}

KDJ：
- K: {indicators['k'].iloc[-1]:.2f}
- D: {indicators['d'].iloc[-1]:.2f}
- J: {indicators['j'].iloc[-1]:.2f}

布林带：
- 上轨: {indicators['boll_upper'].iloc[-1]:.2f}元
- 中轨: {indicators['boll_middle'].iloc[-1]:.2f}元
- 下轨: {indicators['boll_lower'].iloc[-1]:.2f}元

ATR(14): {indicators['atr'].iloc[-1]:.2f}元

【趋势分析】
趋势方向：{analysis['trend']}
趋势强度：{analysis['trend_strength']:.1f}
持仓建议：{analysis['position_signal']['position']}
风险等级：{analysis['risk_level']}

【支撑位与阻力位】
支撑位：{', '.join([f'{x:.2f}' for x in analysis['support_levels']])}
阻力位：{', '.join([f'{x:.2f}' for x in analysis['resistance_levels']])}

【成交量分析】
量能状态：{analysis['volume_analysis']['status']}
量比(5日)：{analysis['volume_analysis']['vol_ratio_5']:.2f}

请给出：
1. 技术面综合分析（趋势判断、关键位置）
2. 操作建议（买入/卖出/持有，具体价位）
3. 风险提示
4. 止损止盈建议
"""
        
        if additional_info:
            prompt += f"\n【额外信息】\n{json.dumps(additional_info, ensure_ascii=False, indent=2)}"
        
        return prompt
    
    def _generate_local_analysis(
        self,
        df: pd.DataFrame,
        stock_code: str,
        stock_name: str
    ) -> str:
        """生成本地分析报告（当AI不可用时）"""
        strategy = TrendStrategy()
        analysis = strategy.analyze(df)
        
        trend_desc = {
            "strong_up": "强势上涨趋势",
            "up": "上涨趋势",
            "strong_down": "强势下跌趋势",
            "down": "下跌趋势",
            "sideways": "横盘震荡"
        }
        
        position_desc = {
            "strong_buy": "强烈建议买入",
            "buy": "建议买入",
            "strong_sell": "强烈建议卖出",
            "sell": "建议卖出",
            "hold": "建议持有观望"
        }
        
        analysis_text = f"""
【本地技术分析报告】
股票：{stock_code} {stock_name}

一、趋势分析
当前趋势：{trend_desc.get(analysis['trend'], analysis['trend'])}
趋势强度：{analysis['trend_strength']:.1f}/100

二、技术信号
"""
        
        for signal in analysis['position_signal']['signals']:
            analysis_text += f"- {signal}\n"
        
        analysis_text += f"""
三、关键价位
支撑位：{', '.join([f'{x:.2f}元' for x in analysis['support_levels']])}
阻力位：{', '.join([f'{x:.2f}元' for x in analysis['resistance_levels']])}

四、量能分析
{analysis['volume_analysis']['status']}，量比{analysis['volume_analysis']['vol_ratio_5']:.2f}

五、风险等级
{analysis['risk_level']}

六、操作建议
{position_desc.get(analysis['position_signal']['position'], '持有观望')}

注意：此为本地技术分析，仅供参考，不构成投资建议。
"""
        
        return analysis_text
    
    def get_trading_suggestion(
        self,
        df: pd.DataFrame,
        stock_code: str,
        position_info: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """获取交易建议
        
        Args:
            df: 日线数据
            stock_code: 股票代码
            position_info: 持仓信息
            
        Returns:
            交易建议
        """
        strategy = TrendStrategy()
        analysis = strategy.analyze(df)
        signals = strategy.generate_signals(df)
        
        latest_signal = signals[-1] if signals else None
        
        suggestion = {
            "stock_code": stock_code,
            "current_price": analysis["latest_price"],
            "trend": analysis["trend"],
            "position_signal": analysis["position_signal"]["position"],
            "risk_level": analysis["risk_level"],
            "support_levels": analysis["support_levels"],
            "resistance_levels": analysis["resistance_levels"],
            "latest_signal": latest_signal.to_dict() if latest_signal else None,
        }
        
        if position_info:
            cost_price = position_info.get("cost_price", 0)
            current_price = analysis["latest_price"]
            
            if cost_price > 0:
                profit_pct = (current_price - cost_price) / cost_price * 100
                suggestion["position_analysis"] = {
                    "cost_price": cost_price,
                    "current_price": current_price,
                    "profit_pct": round(profit_pct, 2),
                    "profit_amount": round((current_price - cost_price) * position_info.get("shares", 0), 2),
                    "suggestion": self._get_position_suggestion(profit_pct, analysis)
                }
        
        return suggestion
    
    def _get_position_suggestion(self, profit_pct: float, analysis: Dict) -> str:
        """根据盈亏和趋势给出持仓建议"""
        if profit_pct > 15:
            if analysis["trend"] in ["up", "strong_up"]:
                return "趋势良好，可继续持有，建议设置移动止盈"
            else:
                return "趋势转弱，建议逐步减仓锁定利润"
        elif profit_pct > 5:
            if analysis["trend"] in ["up", "strong_up"]:
                return "盈利中，趋势向好，可继续持有"
            else:
                return "趋势不明朗，建议谨慎持有"
        elif profit_pct < -8:
            return "亏损较大，建议止损离场"
        elif profit_pct < -5:
            if analysis["trend"] in ["down", "strong_down"]:
                return "趋势走弱，建议止损"
            else:
                return "关注支撑位，跌破建议止损"
        else:
            return "小幅波动，可继续观察"
