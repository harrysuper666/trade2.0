import pandas as pd
import numpy as np
from modules.strategy.indicators import TechnicalIndicators
from modules.strategy.strategy import TrendStrategy

# 创建测试数据
def create_test_data():
    dates = pd.date_range('2024-01-01', periods=30)
    close = [100 + i * 0.5 + np.random.randn() * 2 for i in range(30)]
    high = [c + np.random.rand() * 3 for c in close]
    low = [c - np.random.rand() * 3 for c in close]
    volume = [1000000 + np.random.randint(500000) for _ in range(30)]
    
    df = pd.DataFrame({
        'date': dates,
        'open': close,
        'close': close,
        'high': high,
        'low': low,
        'volume': volume
    })
    
    return df

# 测试市场分歧打分
def test_divergence_score():
    df = create_test_data()
    
    # 计算指标
    indicators = TechnicalIndicators.calculate_all(df)
    
    # 计算市场分歧打分
    divergence_score = TechnicalIndicators.market_divergence_score(
        df['close'], df['high'], df['low'], df['volume'], indicators['vol_ma10']
    )
    
    print("市场分歧打分:")
    print(divergence_score.tail())
    
    # 测试策略分析
    strategy = TrendStrategy()
    analysis = strategy.analyze(df)
    
    print("\n策略分析结果:")
    print(f"市场分歧分数: {analysis['divergence_score']}")
    print(f"市场分歧分析: {analysis['divergence_analysis']}")

if __name__ == "__main__":
    test_divergence_score()
