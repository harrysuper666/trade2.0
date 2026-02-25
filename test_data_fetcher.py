from modules.query.data_fetcher import DataFetcher

# 测试数据获取功能
def test_data_fetcher():
    fetcher = DataFetcher()
    
    # 测试股票代码标准化
    print("测试股票代码标准化...")
    code = fetcher.normalize_code("000001")
    print(f"标准化代码: {code}")
    
    # 测试搜索股票
    print("\n测试搜索股票...")
    results = fetcher.search_stock("平安")
    print(f"搜索结果: {results}")
    
    # 测试获取日线数据
    print("\n测试获取日线数据...")
    df = fetcher.get_daily_data("000001")
    if df is not None:
        print(f"获取数据成功，共 {len(df)} 条记录")
        print(df.head())
    else:
        print("获取数据失败")

if __name__ == "__main__":
    test_data_fetcher()
