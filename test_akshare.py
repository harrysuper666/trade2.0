import akshare as ak
import pandas as pd
from datetime import datetime

print('akshare version:', ak.__version__)

try:
    print('\n测试 1: 获取股票列表...')
    df = ak.stock_zh_a_spot_em()
    print('成功获取股票列表，共', len(df), '只股票')
    print('前5只股票:', list(df['代码'][:5]))
except Exception as e:
    print('获取股票列表失败:', e)

try:
    print('\n测试 2: 获取单只股票数据...')
    code = '000001'
    end_date = datetime.now().strftime('%Y%m%d')
    df = ak.stock_zh_a_hist(
        symbol=code,
        period='daily',
        start_date='20240101',
        end_date=end_date,
        adjust='qfq'
    )
    print('成功获取', code, '数据，共', len(df), '条记录')
    print('最近5条数据:')
    print(df.tail())
except Exception as e:
    print('获取股票数据失败:', e)