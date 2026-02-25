import pandas as pd
import numpy as np
from modules.strategy.strategy import TrendStrategy, SignalType

# 创建测试数据
def create_test_data():
    dates = pd.date_range('2024-01-01', periods=100)
    
    # 创建一个上升趋势的数据集
    close = []
    high = []
    low = []
    volume = []
    
    base_price = 100
    for i in range(100):
        # 前30天: 横盘
        if i < 30:
            price = base_price + np.random.randn() * 2
        # 30-60天: 缓慢上升
        elif i < 60:
            price = base_price + (i - 30) * 0.2 + np.random.randn() * 2
        # 60-80天: 加速上升
        elif i < 80:
            price = base_price + (i - 30) * 0.3 + np.random.randn() * 2
        # 80-100天: 开始下跌
        else:
            price = base_price + (80 - 30) * 0.3 - (i - 80) * 0.4 + np.random.randn() * 2
        
        close.append(price)
        high.append(price + np.random.rand() * 3)
        low.append(price - np.random.rand() * 3)
        
        # 模拟成交量
        if i < 30:
            vol = 1000000 + np.random.randint(500000)
        elif 30 <= i < 60:
            vol = 1500000 + np.random.randint(500000)
        elif 60 <= i < 80:
            vol = 2000000 + np.random.randint(1000000)
        else:
            vol = 1200000 + np.random.randint(500000)
        volume.append(vol)
    
    df = pd.DataFrame({
        'date': dates,
        'open': close,
        'close': close,
        'high': high,
        'low': low,
        'volume': volume
    })
    
    return df

# 测试交易信号生成
def test_signal_generation():
    df = create_test_data()
    
    strategy = TrendStrategy()
    signals = strategy.generate_signals(df)
    
    print(f"生成的信号数量: {len(signals)}")
    print("\n信号列表:")
    
    for signal in signals:
        print(f"日期: {signal.date.strftime('%Y-%m-%d')}, 类型: {signal.signal_type.value}, 价格: {signal.price:.2f}, 置信度: {signal.confidence:.2f}")
        print(f"  原因: {signal.reason}")
        print(f"  指标: {signal.indicators}")
        print()

if __name__ == "__main__":
    test_signal_generation()
