import akshare as ak
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import json
import requests
import time
from loguru import logger
from typing import Optional, List, Dict, Any

from config.config import DATA_DIR, CACHE_DIR, DATA_CONFIG


class DataFetcher:
    """A股数据获取类，支持多种数据源"""
    
    DATA_SOURCES = ["akshare_em", "akshare_sina", "eastmoney", "sina"]
    
    def __init__(self, use_cache: bool = True):
        self.use_cache = use_cache
        self.cache_dir = CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.stock_list = None
        self._load_stock_list()
        self.current_source = 0
        self.source_failures = {source: 0 for source in self.DATA_SOURCES}
        self.last_data_source = None
    
    def _load_stock_list(self):
        """加载A股股票列表"""
        try:
            cache_file = self.cache_dir / "stock_list.json"
            if cache_file.exists():
                with open(cache_file, "r", encoding="utf-8") as f:
                    self.stock_list = json.load(f)
            else:
                self._refresh_stock_list()
        except Exception as e:
            logger.warning(f"加载股票列表失败: {e}")
            self.stock_list = {}
    
    def _refresh_stock_list(self):
        """刷新A股股票列表"""
        for source in self.DATA_SOURCES:
            try:
                if source == "akshare_em":
                    df = ak.stock_zh_a_spot_em()
                elif source == "akshare_sina":
                    df = ak.stock_zh_a_spot()
                else:
                    continue
                
                self.stock_list = {}
                for _, row in df.iterrows():
                    code = row["代码"] if "代码" in row else row["code"]
                    name = row["名称"] if "名称" in row else row["name"]
                    self.stock_list[code] = name
                    self.stock_list[name] = code
                
                cache_file = self.cache_dir / "stock_list.json"
                with open(cache_file, "w", encoding="utf-8") as f:
                    json.dump(self.stock_list, f, ensure_ascii=False, indent=2)
                logger.info(f"股票列表已更新，共 {len(self.stock_list)//2} 只股票")
                return
            except Exception as e:
                logger.warning(f"使用 {source} 刷新股票列表失败: {e}")
                continue
        
        logger.error("所有数据源都无法刷新股票列表")
    
    def search_stock(self, keyword: str) -> List[Dict[str, str]]:
        """搜索股票
        
        Args:
            keyword: 股票代码或名称关键词
            
        Returns:
            匹配的股票列表
        """
        if not self.stock_list:
            self._refresh_stock_list()
        
        results = []
        seen = set()
        keyword = keyword.upper()
        
        for key, value in self.stock_list.items():
            if keyword in key.upper() or keyword in str(value).upper():
                if len(key) == 6 and key.isdigit():
                    code = key
                    name = value
                else:
                    code = value
                    name = key
                
                if code not in seen:
                    seen.add(code)
                    results.append({"code": code, "name": name})
        
        return results[:20]
    
    def normalize_code(self, code_or_name: str) -> Optional[str]:
        """标准化股票代码
        
        Args:
            code_or_name: 股票代码或名称
            
        Returns:
            6位股票代码
        """
        code_or_name = code_or_name.strip().upper()
        
        if len(code_or_name) == 6 and code_or_name.isdigit():
            return code_or_name
        
        if code_or_name in self.stock_list:
            result = self.stock_list[code_or_name]
            if len(result) == 6 and result.isdigit():
                return result
        
        results = self.search_stock(code_or_name)
        if results:
            return results[0]["code"]
        
        return None
    
    def _get_cache_path(self, code: str, start_date: str, end_date: str) -> Path:
        """获取缓存文件路径"""
        return self.cache_dir / f"{code}_{start_date}_{end_date}.csv"
    
    def _is_cache_valid(self, cache_path: Path) -> bool:
        """检查缓存是否有效"""
        if not cache_path.exists():
            return False
        
        file_time = datetime.fromtimestamp(cache_path.stat().st_mtime)
        expire_hours = DATA_CONFIG["cache_expire_hours"]
        return datetime.now() - file_time < timedelta(hours=expire_hours)
    
    def _fetch_from_akshare_em(self, code: str, start_date: str, end_date: str, adjust: str) -> Optional[pd.DataFrame]:
        """从akshare东方财富接口获取数据"""
        try:
            if code.startswith(('600', '601', '603', '688')):
                ak_code = f"sh{code}"
            else:
                ak_code = f"sz{code}"
            
            df = ak.stock_zh_a_hist(
                symbol=ak_code,
                period="daily",
                start_date=start_date,
                end_date=end_date,
                adjust=adjust
            )
            
            if df is not None and not df.empty:
                logger.info(f"akshare_em获取数据成功: {code}")
                return df
        except Exception as e:
            logger.warning(f"akshare_em获取失败: {e}")
            self.source_failures["akshare_em"] += 1
        return None
    
    def _fetch_from_akshare_sina(self, code: str, start_date: str, end_date: str, adjust: str) -> Optional[pd.DataFrame]:
        """从akshare新浪接口获取数据"""
        try:
            if hasattr(ak, 'stock_zh_a_hist_sina'):
                df = ak.stock_zh_a_hist_sina(symbol=code)
            else:
                return None
            
            if df is not None and not df.empty:
                df = df.rename(columns={
                    "date": "日期",
                    "open": "开盘",
                    "close": "收盘",
                    "high": "最高",
                    "low": "最低",
                    "volume": "成交量"
                })
                df["日期"] = pd.to_datetime(df["日期"])
                start_dt = pd.to_datetime(start_date)
                end_dt = pd.to_datetime(end_date)
                df = df[(df["日期"] >= start_dt) & (df["日期"] <= end_dt)]
                logger.info(f"akshare_sina获取数据成功: {code}")
                return df
        except Exception as e:
            logger.warning(f"akshare_sina获取失败: {e}")
            self.source_failures["akshare_sina"] += 1
        return None
    
    def _fetch_from_eastmoney(self, code: str, start_date: str, end_date: str, adjust: str) -> Optional[pd.DataFrame]:
        """从东方财富API获取数据"""
        try:
            if code.startswith(('600', '601', '603', '688')):
                secid = f"1.{code}"
            else:
                secid = f"0.{code}"
            
            url = "http://push2his.eastmoney.com/api/qt/stock/kline/get"
            params = {
                "secid": secid,
                "fields1": "f1,f2,f3,f4,f5,f6",
                "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
                "klt": "101",
                "fqt": "1" if adjust == "qfq" else "0",
                "beg": start_date,
                "end": end_date,
                "ut": "fa5fd1943c7b386f172d6893dbfba10b"
            }
            
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            }
            
            response = requests.get(url, params=params, headers=headers, timeout=10)
            data = response.json()
            
            if data and "data" in data and "klines" in data["data"]:
                klines = data["data"]["klines"]
                rows = []
                for kline in klines:
                    parts = kline.split(",")
                    rows.append({
                        "日期": parts[0],
                        "开盘": float(parts[1]),
                        "收盘": float(parts[2]),
                        "最高": float(parts[3]),
                        "最低": float(parts[4]),
                        "成交量": float(parts[5]),
                        "成交额": float(parts[6]),
                        "振幅": float(parts[7]),
                        "涨跌幅": float(parts[8]),
                        "涨跌额": float(parts[9]),
                        "换手率": float(parts[10])
                    })
                df = pd.DataFrame(rows)
                logger.info(f"eastmoney获取数据成功: {code}")
                return df
        except Exception as e:
            logger.warning(f"eastmoney获取失败: {e}")
            self.source_failures["eastmoney"] += 1
        return None
    
    def _fetch_from_sina(self, code: str, start_date: str, end_date: str, adjust: str) -> Optional[pd.DataFrame]:
        """从新浪财经API获取数据"""
        try:
            if code.startswith(('600', '601', '603', '688')):
                symbol = f"sh{code}"
            else:
                symbol = f"sz{code}"
            
            url = f"http://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
            params = {
                "symbol": symbol,
                "scale": "240",
                "ma": "no",
                "datalen": "1000"
            }
            
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            }
            
            response = requests.get(url, params=params, headers=headers, timeout=10)
            
            if response.text and response.text != "null":
                import json as json_module
                data = json_module.loads(response.text)
                
                if isinstance(data, list):
                    rows = []
                    for item in data:
                        rows.append({
                            "日期": item.get("day", ""),
                            "开盘": float(item.get("open", 0)),
                            "收盘": float(item.get("close", 0)),
                            "最高": float(item.get("high", 0)),
                            "最低": float(item.get("low", 0)),
                            "成交量": float(item.get("volume", 0))
                        })
                    df = pd.DataFrame(rows)
                    df["日期"] = pd.to_datetime(df["日期"])
                    start_dt = pd.to_datetime(start_date)
                    end_dt = pd.to_datetime(end_date)
                    df = df[(df["日期"] >= start_dt) & (df["日期"] <= end_dt)]
                    logger.info(f"sina获取数据成功: {code}")
                    return df
        except Exception as e:
            logger.warning(f"sina获取失败: {e}")
            self.source_failures["sina"] += 1
        return None
    
    def get_daily_data(
        self,
        code_or_name: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        adjust: str = "qfq"
    ) -> Optional[pd.DataFrame]:
        """获取日线数据
        
        Args:
            code_or_name: 股票代码或名称
            start_date: 开始日期 (YYYYMMDD)
            end_date: 结束日期 (YYYYMMDD)
            adjust: 复权类型 (qfq-前复权, hfq-后复权, 空-不复权)
            
        Returns:
            日线数据DataFrame
        """
        code = self.normalize_code(code_or_name)
        if not code:
            logger.error(f"无法识别股票: {code_or_name}")
            return None
        
        if not start_date:
            start_date = DATA_CONFIG["default_start_date"]
        if not end_date:
            end_date = datetime.now().strftime("%Y%m%d")
        
        if self.use_cache:
            cache_path = self._get_cache_path(code, start_date, end_date)
            if self._is_cache_valid(cache_path):
                try:
                    df = pd.read_csv(cache_path)
                    df["date"] = pd.to_datetime(df["date"])
                    logger.info(f"从缓存加载数据: {code}")
                    return df
                except Exception as e:
                    logger.warning(f"读取缓存失败: {e}")
        
        fetch_methods = {
            "akshare_em": self._fetch_from_akshare_em,
            "akshare_sina": self._fetch_from_akshare_sina,
            "eastmoney": self._fetch_from_eastmoney,
            "sina": self._fetch_from_sina
        }
        
        for source in self.DATA_SOURCES:
            if self.source_failures[source] >= 3:
                logger.info(f"跳过数据源 {source}（失败次数过多）")
                continue
            
            for retry in range(DATA_CONFIG["max_retries"]):
                try:
                    df = fetch_methods[source](code, start_date, end_date, adjust)
                    
                    if df is not None and not df.empty:
                        df = self._process_data(df)
                        
                        self.last_data_source = source
                        
                        if self.use_cache:
                            cache_path = self._get_cache_path(code, start_date, end_date)
                            df.to_csv(cache_path, index=False)
                            logger.info(f"数据已缓存: {cache_path}")
                        
                        logger.info(f"获取数据成功: {code}, 共 {len(df)} 条记录, 数据源: {source}")
                        return df
                    
                except Exception as e:
                    logger.warning(f"数据源 {source} 获取失败 (重试 {retry+1}/{DATA_CONFIG['max_retries']}): {e}")
                    if retry < DATA_CONFIG["max_retries"] - 1:
                        time.sleep(DATA_CONFIG["retry_delay"])
            
            logger.info(f"数据源 {source} 失败，尝试下一个数据源...")
        
        if self.use_cache:
            try:
                cache_files = list(self.cache_dir.glob(f"{code}_*.csv"))
                if cache_files:
                    cache_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
                    
                    for cache_file in cache_files:
                        try:
                            logger.info(f"尝试从缓存文件加载: {cache_file.name}")
                            df = pd.read_csv(cache_file)
                            df["date"] = pd.to_datetime(df["date"])
                            if not df.empty:
                                self.last_data_source = "cache"
                                logger.info(f"从缓存加载成功: {code}, 共 {len(df)} 条记录")
                                return df
                        except Exception as e:
                            logger.warning(f"读取缓存文件失败 {cache_file.name}: {e}")
                            continue
            except Exception as e:
                logger.warning(f"查找缓存文件失败: {e}")
        
        logger.error(f"无法获取数据: {code}，所有数据源失败且无可用缓存")
        return None
    
    def _process_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """处理原始数据"""
        column_mapping = {
            "日期": "date",
            "开盘": "open",
            "收盘": "close",
            "最高": "high",
            "最低": "low",
            "成交量": "volume",
            "成交额": "amount",
            "振幅": "amplitude",
            "涨跌幅": "pct_change",
            "涨跌额": "change",
            "换手率": "turnover"
        }
        
        df = df.rename(columns=column_mapping)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
        
        for col in ["open", "close", "high", "low", "volume", "amount"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        
        return df
    
    def get_realtime_quote(self, code_or_name: str) -> Optional[Dict[str, Any]]:
        """获取实时行情
        
        Args:
            code_or_name: 股票代码或名称
            
        Returns:
            实时行情字典
        """
        code = self.normalize_code(code_or_name)
        if not code:
            return None
        
        for source in ["akshare_em", "eastmoney"]:
            try:
                if source == "akshare_em":
                    df = ak.stock_zh_a_spot_em()
                    stock_data = df[df["代码"] == code]
                    
                    if not stock_data.empty:
                        row = stock_data.iloc[0]
                        return {
                            "code": code,
                            "name": row["名称"],
                            "price": float(row["最新价"]),
                            "change": float(row["涨跌额"]),
                            "pct_change": float(row["涨跌幅"]),
                            "high": float(row["最高"]),
                            "low": float(row["最低"]),
                            "open": float(row["今开"]),
                            "pre_close": float(row["昨收"]),
                            "volume": float(row["成交量"]),
                            "amount": float(row["成交额"]),
                        }
                else:
                    if code.startswith(('600', '601', '603', '688')):
                        secid = f"1.{code}"
                    else:
                        secid = f"0.{code}"
                    
                    url = f"http://push2.eastmoney.com/api/qt/stock/get"
                    params = {
                        "secid": secid,
                        "fields": "f43,f44,f45,f46,f47,f48,f50,f51,f52,f58,f60,f170,f171"
                    }
                    headers = {
                        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
                    }
                    
                    response = requests.get(url, params=params, headers=headers, timeout=10)
                    data = response.json()
                    
                    if data and "data" in data:
                        d = data["data"]
                        return {
                            "code": code,
                            "name": "",
                            "price": d.get("f43", 0) / 100,
                            "change": d.get("f50", 0) / 100,
                            "pct_change": d.get("f170", 0) / 100,
                            "high": d.get("f44", 0) / 100,
                            "low": d.get("f45", 0) / 100,
                            "open": d.get("f46", 0) / 100,
                            "pre_close": d.get("f60", 0) / 100,
                            "volume": d.get("f47", 0),
                            "amount": d.get("f48", 0),
                        }
            except Exception as e:
                logger.warning(f"使用 {source} 获取实时行情失败: {e}")
                continue
        
        logger.error(f"获取实时行情失败: {code}")
        return None
    
    def get_multiple_stocks(
        self,
        codes: List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> Dict[str, pd.DataFrame]:
        """批量获取多只股票数据
        
        Args:
            codes: 股票代码列表
            start_date: 开始日期
            end_date: 结束日期
            
        Returns:
            股票数据字典
        """
        result = {}
        for code in codes:
            df = self.get_daily_data(code, start_date, end_date)
            if df is not None:
                result[code] = df
        return result
