import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import mplfinance as mpf
import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Any, Tuple
from loguru import logger

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


class StockVisualizer:
    """股票数据可视化类"""
    
    def __init__(self, figsize: tuple = (14, 10)):
        self.figsize = figsize
        self.colors = {
            "up": "#FF4136",
            "down": "#2ECC40",
            "volume": "#7FDBFF",
            "ma5": "#FFD700",
            "ma10": "#FF6B6B",
            "ma20": "#4ECDC4",
            "ma60": "#9B59B6",
        }
        self.ma_colors = {
            5: "#FFD700",
            10: "#FF6B6B",
            20: "#4ECDC4",
            60: "#9B59B6",
        }
    
    def plot_candlestick(
        self,
        df: pd.DataFrame,
        title: str = "",
        ma_periods: List[int] = [5, 10, 20, 60],
        show_volume: bool = True,
        show_signals: bool = False,
        signals: Optional[List[Dict]] = None,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """绘制K线图
        
        Args:
            df: 日线数据
            title: 图表标题
            ma_periods: 均线周期列表
            show_volume: 是否显示成交量
            show_signals: 是否显示交易信号
            signals: 交易信号列表
            save_path: 保存路径
            
        Returns:
            matplotlib Figure对象
        """
        df = df.copy()
        df = df.set_index("date")
        
        mc = mpf.make_marketcolors(
            up=self.colors["up"],
            down=self.colors["down"],
            edge="inherit",
            wick="inherit",
            volume=self.colors["volume"],
        )
        style = mpf.make_mpf_style(
            marketcolors=mc,
            gridstyle="--",
            gridcolor="#E0E0E0",
            facecolor="white",
            figcolor="white"
        )
        
        addplot = []
        
        if ma_periods:
            for period in ma_periods:
                if len(df) >= period:
                    ma = df["close"].rolling(window=period).mean()
                    df[f"ma{period}"] = ma
        
        if show_signals and signals:
            buy_signals = pd.Series(index=df.index, dtype=float)
            sell_signals = pd.Series(index=df.index, dtype=float)
            
            for signal in signals:
                date = signal["date"]
                if date in df.index:
                    if signal["type"] == "buy":
                        buy_signals[date] = df.loc[date, "low"] * 0.98
                    elif signal["type"] == "sell":
                        sell_signals[date] = df.loc[date, "high"] * 1.02
            
            if not buy_signals.isna().all():
                addplot.append(mpf.make_addplot(
                    buy_signals,
                    type="scatter",
                    markersize=100,
                    marker="^",
                    color="red"
                ))
            if not sell_signals.isna().all():
                addplot.append(mpf.make_addplot(
                    sell_signals,
                    type="scatter",
                    markersize=100,
                    marker="v",
                    color="green"
                ))
        
        kwargs = {
            "type": "candle",
            "style": style,
            "title": title,
            "ylabel": "价格",
            "volume": show_volume,
            "figsize": self.figsize,
            "returnfig": True,
        }
        
        if ma_periods:
            ma_cols = [f"ma{p}" for p in ma_periods if f"ma{p}" in df.columns]
            if ma_cols:
                kwargs["mav"] = ma_periods
        
        if addplot:
            kwargs["addplot"] = addplot
        
        fig, axes = mpf.plot(df, **kwargs)
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info(f"图表已保存: {save_path}")
        
        return fig

    def plot_candlestick_on_figure(
        self,
        df: pd.DataFrame,
        fig: plt.Figure,
        title: str = "",
        ma_periods: List[int] = [5, 10, 20, 60],
        show_volume: bool = True,
        show_atr: bool = True,
    ) -> plt.Figure:
        """在指定的Figure上绘制K线图
        
        Args:
            df: 日线数据
            fig: matplotlib Figure对象
            title: 图表标题
            ma_periods: 均线周期列表
            show_volume: 是否显示成交量
            show_atr: 是否显示ATR通道
            
        Returns:
            matplotlib Figure对象
        """
        df = df.copy()
        df = df.reset_index(drop=True)
        
        fig.clear()
        
        if show_volume:
            gs = fig.add_gridspec(3, 1, height_ratios=[3, 1, 0.5], hspace=0)
            ax1 = fig.add_subplot(gs[0])
            ax2 = fig.add_subplot(gs[1], sharex=ax1)
            ax3 = fig.add_subplot(gs[2], sharex=ax1)
        else:
            gs = fig.add_gridspec(2, 1, height_ratios=[3, 0.5], hspace=0)
            ax1 = fig.add_subplot(gs[0])
            ax2 = None
            ax3 = fig.add_subplot(gs[1], sharex=ax1)
        
        up_color = self.colors["up"]
        down_color = self.colors["down"]
        
        width = 0.6
        
        for i in range(len(df)):
            open_price = df["open"].iloc[i]
            close_price = df["close"].iloc[i]
            high_price = df["high"].iloc[i]
            low_price = df["low"].iloc[i]
            
            if close_price >= open_price:
                color = up_color
                body_bottom = open_price
                body_height = close_price - open_price
            else:
                color = down_color
                body_bottom = close_price
                body_height = open_price - close_price
            
            rect = Rectangle((i - width/2, body_bottom), width, body_height, 
                            facecolor=color, edgecolor=color, linewidth=0.5)
            ax1.add_patch(rect)
            
            ax1.plot([i, i], [low_price, min(open_price, close_price)], 
                    color=color, linewidth=1)
            ax1.plot([i, i], [max(open_price, close_price), high_price], 
                    color=color, linewidth=1)
        
        ma_lines = {}
        for period in ma_periods:
            if len(df) >= period:
                ma = df["close"].rolling(window=period).mean()
                color = self.ma_colors.get(period, f"C{period}")
                line, = ax1.plot(range(len(df)), ma, label=f"MA{period}", 
                        color=color, linewidth=1, alpha=0.8)
                ma_lines[period] = ma
        
        from modules.strategy import TechnicalIndicators
        if show_atr:
            try:
                atr_upper, atr_middle, atr_lower, atr_val = TechnicalIndicators.atr_channel(
                    df["high"], df["low"], df["close"], period=14, multiplier=2.0, use_ma=True, ma_period=20
                )
                
                ax1.fill_between(range(len(df)), atr_upper, atr_lower, alpha=0.1, color='#3498db', label='ATR通道')
                ax1.plot(range(len(df)), atr_upper, '--', color='#3498db', linewidth=1, alpha=0.6)
                ax1.plot(range(len(df)), atr_lower, '--', color='#3498db', linewidth=1, alpha=0.6)
                ax1.plot(range(len(df)), atr_middle, ':', color='#3498db', linewidth=1, alpha=0.4)
            except Exception as e:
                logger.warning(f"绘制ATR通道失败: {e}")
        
        ax1.set_title(title, fontsize=12, fontweight="bold")
        ax1.set_ylabel("价格", fontsize=10)
        ax1.legend(loc="upper left", fontsize=8)
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim(-1, len(df))
        
        if show_volume and ax2 is not None:
            colors = [up_color if df["close"].iloc[i] >= df["open"].iloc[i] 
                     else down_color for i in range(len(df))]
            ax2.bar(range(len(df)), df["volume"], color=colors, alpha=0.7, width=0.6)
            ax2.set_ylabel("成交量", fontsize=10)
            ax2.grid(True, alpha=0.3)
            ax2.set_xlim(-1, len(df))
            
            vol_ma5 = df["volume"].rolling(window=5).mean()
            vol_ma10 = df["volume"].rolling(window=10).mean()
            ax2.plot(range(len(df)), vol_ma5, label="VOL5", 
                    color=self.colors["ma5"], linewidth=1, alpha=0.8)
            ax2.plot(range(len(df)), vol_ma10, label="VOL10", 
                    color=self.colors["ma10"], linewidth=1, alpha=0.8)
            ax2.legend(loc="upper left", fontsize=8)
        
        step = max(1, len(df) // 10)
        tick_positions = list(range(0, len(df), step))
        tick_labels = [df["date"].iloc[i].strftime("%m-%d") if hasattr(df["date"].iloc[i], "strftime") 
                      else str(df["date"].iloc[i])[-5:] for i in tick_positions]
        
        ax3.set_xticks(tick_positions)
        ax3.set_xticklabels(tick_labels, fontsize=8, rotation=45, ha="right")
        ax3.set_xlabel("日期", fontsize=10)
        ax3.set_xlim(-1, len(df))
        ax3.set_yticks([])
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)
        ax3.spines["left"].set_visible(False)
        
        for ax in [ax1, ax2] if ax2 else [ax1]:
            if ax:
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
        
        annot = ax1.annotate("", xy=(0,0), xytext=(20, 20),
            textcoords="offset points",
            bbox=dict(boxstyle="round,pad=0.5", fc="white", alpha=0.9, ec="gray"),
            arrowprops=dict(arrowstyle="->", color="gray"),
            fontsize=9, family="Microsoft YaHei",
            clip_on=True
        )
        annot.set_visible(False)
        
        vline1 = ax1.axvline(x=0, color='gray', linestyle='--', alpha=0.5, visible=False)
        if ax2:
            vline2 = ax2.axvline(x=0, color='gray', linestyle='--', alpha=0.5, visible=False)
        else:
            vline2 = None
        
        def format_number(num):
            if num >= 1e8:
                return f"{num/1e8:.2f}亿"
            elif num >= 1e4:
                return f"{num/1e4:.2f}万"
            else:
                return f"{num:.0f}"
        
        def on_motion(event):
            if event.inaxes != ax1:
                annot.set_visible(False)
                vline1.set_visible(False)
                if vline2:
                    vline2.set_visible(False)
                fig.canvas.draw_idle()
                return
            
            x = event.xdata
            if x is None:
                annot.set_visible(False)
                vline1.set_visible(False)
                if vline2:
                    vline2.set_visible(False)
                fig.canvas.draw_idle()
                return
            
            idx = int(round(x))
            if idx < 0 or idx >= len(df):
                annot.set_visible(False)
                vline1.set_visible(False)
                if vline2:
                    vline2.set_visible(False)
                fig.canvas.draw_idle()
                return
            
            row = df.iloc[idx]
            date_str = row["date"].strftime("%Y-%m-%d") if hasattr(row["date"], "strftime") else str(row["date"])
            open_p = row["open"]
            high_p = row["high"]
            low_p = row["low"]
            close_p = row["close"]
            volume = row["volume"]
            
            pct_change = row.get("pct_change", ((close_p - open_p) / open_p * 100) if open_p > 0 else 0)
            
            ma_values = []
            for period in ma_periods:
                if period in ma_lines and idx < len(ma_lines[period]):
                    ma_val = ma_lines[period].iloc[idx]
                    if not pd.isna(ma_val):
                        ma_values.append(f"MA{period}: {ma_val:.2f}")
            
            text = f"日期: {date_str}\n"
            text += f"开盘: {open_p:.2f}\n"
            text += f"最高: {high_p:.2f}\n"
            text += f"最低: {low_p:.2f}\n"
            text += f"收盘: {close_p:.2f}\n"
            text += f"涨跌: {pct_change:+.2f}%\n"
            text += f"成交量: {format_number(volume)}"
            if ma_values:
                text += "\n" + "\n".join(ma_values[:3])
            
            annot.set_text(text)
            annot.xy = (idx, high_p)
            
            xlim = ax1.get_xlim()
            ylim = ax1.get_ylim()
            x_ratio = (idx - xlim[0]) / (xlim[1] - xlim[0])
            
            y_pos = event.ydata if event.ydata else high_p
            y_ratio = (y_pos - ylim[0]) / (ylim[1] - ylim[0])
            
            if x_ratio > 0.7:
                x_offset = -150
            else:
                x_offset = 20
            
            if y_ratio > 0.7:
                y_offset = -100
            else:
                y_offset = 20
            
            annot.set_position((x_offset, y_offset))
            
            annot.set_visible(True)
            vline1.set_xdata([idx, idx])
            vline1.set_visible(True)
            if vline2:
                vline2.set_xdata([idx, idx])
                vline2.set_visible(True)
            
            fig.canvas.draw_idle()
        
        def on_leave(event):
            annot.set_visible(False)
            vline1.set_visible(False)
            if vline2:
                vline2.set_visible(False)
            fig.canvas.draw_idle()
        
        fig.canvas.mpl_connect("motion_notify_event", on_motion)
        fig.canvas.mpl_connect("axes_leave_event", on_leave)
        
        fig.tight_layout()
        
        return fig
    
    def plot_with_indicators(
        self,
        df: pd.DataFrame,
        indicators: Dict[str, pd.Series],
        title: str = "",
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """绘制带指标的价格走势图
        
        Args:
            df: 日线数据
            indicators: 指标字典 {名称: 数据序列}
            title: 图表标题
            save_path: 保存路径
            
        Returns:
            matplotlib Figure对象
        """
        n_plots = 1 + len(indicators)
        fig, axes = plt.subplots(n_plots, 1, figsize=(14, 4 * n_plots), sharex=True)
        
        if n_plots == 1:
            axes = [axes]
        
        ax_price = axes[0]
        ax_price.plot(df["date"], df["close"], label="收盘价", color="black", linewidth=1)
        
        if "ma5" in indicators:
            ax_price.plot(df["date"], indicators["ma5"], label="MA5", color=self.colors["ma5"], linewidth=0.8)
        if "ma10" in indicators:
            ax_price.plot(df["date"], indicators["ma10"], label="MA10", color=self.colors["ma10"], linewidth=0.8)
        if "ma20" in indicators:
            ax_price.plot(df["date"], indicators["ma20"], label="MA20", color=self.colors["ma20"], linewidth=0.8)
        
        ax_price.set_ylabel("价格")
        ax_price.set_title(title)
        ax_price.legend(loc="upper left")
        ax_price.grid(True, alpha=0.3)
        
        for i, (name, series) in enumerate(indicators.items(), 1):
            if i < len(axes):
                ax = axes[i]
                ax.plot(df["date"], series, label=name, color=f"C{i}")
                ax.set_ylabel(name)
                ax.legend(loc="upper left")
                ax.grid(True, alpha=0.3)
                
                if name.upper() == "MACD":
                    ax.axhline(y=0, color="black", linestyle="-", linewidth=0.5)
                elif name.upper() == "RSI":
                    ax.axhline(y=70, color="red", linestyle="--", linewidth=0.5)
                    ax.axhline(y=30, color="green", linestyle="--", linewidth=0.5)
        
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info(f"图表已保存: {save_path}")
        
        return fig
    
    def plot_volume_profile(
        self,
        df: pd.DataFrame,
        title: str = "成交量分布",
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """绘制成交量分布图
        
        Args:
            df: 日线数据
            title: 图表标题
            save_path: 保存路径
            
        Returns:
            matplotlib Figure对象
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        colors = [self.colors["up"] if df["close"].iloc[i] >= df["open"].iloc[i] 
                  else self.colors["down"] for i in range(len(df))]
        
        ax1.bar(df["date"], df["volume"], color=colors, alpha=0.7)
        ax1.set_xlabel("日期")
        ax1.set_ylabel("成交量")
        ax1.set_title(f"{title} - 时间序列")
        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
        ax1.grid(True, alpha=0.3)
        
        price_bins = np.linspace(df["low"].min(), df["high"].max(), 50)
        volume_by_price = np.zeros(len(price_bins) - 1)
        
        for i in range(len(df)):
            price_idx = np.digitize(df["close"].iloc[i], price_bins) - 1
            if 0 <= price_idx < len(volume_by_price):
                volume_by_price[price_idx] += df["volume"].iloc[i]
        
        ax2.barh(price_bins[:-1], volume_by_price, height=price_bins[1]-price_bins[0], 
                 color="steelblue", alpha=0.7)
        ax2.set_xlabel("成交量")
        ax2.set_ylabel("价格")
        ax2.set_title(f"{title} - 价格分布")
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info(f"图表已保存: {save_path}")
        
        return fig
    
    def plot_returns(
        self,
        df: pd.DataFrame,
        title: str = "收益分析",
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """绘制收益分析图
        
        Args:
            df: 日线数据
            title: 图表标题
            save_path: 保存路径
            
        Returns:
            matplotlib Figure对象
        """
        df = df.copy()
        df["returns"] = df["close"].pct_change()
        df["cum_returns"] = (1 + df["returns"]).cumprod()
        df["drawdown"] = (df["cum_returns"] / df["cum_returns"].cummax() - 1) * 100
        
        fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
        
        ax1 = axes[0]
        ax1.plot(df["date"], df["cum_returns"], label="累计收益", color="blue")
        ax1.set_ylabel("累计收益")
        ax1.set_title(title)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        ax2 = axes[1]
        ax2.fill_between(df["date"], df["drawdown"], 0, color="red", alpha=0.3, label="回撤")
        ax2.set_ylabel("回撤 (%)")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        ax3 = axes[2]
        ax3.bar(df["date"], df["returns"] * 100, 
                color=[self.colors["up"] if r > 0 else self.colors["down"] for r in df["returns"]],
                alpha=0.7)
        ax3.set_ylabel("日收益率 (%)")
        ax3.set_xlabel("日期")
        ax3.grid(True, alpha=0.3)
        
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info(f"图表已保存: {save_path}")
        
        return fig
    
    def plot_comparison(
        self,
        data_dict: Dict[str, pd.DataFrame],
        title: str = "股票对比",
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """绘制多股票对比图
        
        Args:
            data_dict: 股票数据字典 {名称: DataFrame}
            title: 图表标题
            save_path: 保存路径
            
        Returns:
            matplotlib Figure对象
        """
        fig, ax = plt.subplots(figsize=(14, 8))
        
        for name, df in data_dict.items():
            normalized = df["close"] / df["close"].iloc[0] * 100
            ax.plot(df["date"], normalized, label=name, linewidth=1.5)
        
        ax.set_xlabel("日期")
        ax.set_ylabel("归一化价格 (起始=100)")
        ax.set_title(title)
        ax.legend(loc="upper left")
        ax.grid(True, alpha=0.3)
        
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info(f"图表已保存: {save_path}")
        
        return fig
