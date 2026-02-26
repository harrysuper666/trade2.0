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
import hashlib

from config.config import DATA_DIR, CACHE_DIR, DATA_CONFIG
from .tushare_source import TushareDataSource

try:
    import baostock as bs
    BAOSTOCK_AVAILABLE = True
except ImportError:
    BAOSTOCK_AVAILABLE = False

try:
    import tushare as ts
    TUSHARE_OLD_AVAILABLE = True
except ImportError:
    TUSHARE_OLD_AVAILABLE = False


class DataFetcher:
    """A股数据获取类，支持多种数据源"""
    
    DATA_SOURCES = ["sina", "akshare_sina", "tencent", "eastmoney_rt", "tushare_old", "baostock", "tushare", "akshare_em", "eastmoney"]
    REQUEST_DELAY = 1.5
    MAX_RETRIES = 3
    CACHE_EXPIRE_HOURS = 24
    
    def __init__(self, use_cache: bool = True):
        self.use_cache = use_cache
        self.cache_dir = CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.stock_list = None
        self._load_stock_list()
        self.current_source = 0
        self.source_failures = {source: 0 for source in self.DATA_SOURCES}
        self.last_data_source = None
        self.last_request_time = 0
        self.tushare = TushareDataSource()
        self._init_baostock()
    
    def _rate_limit(self):
        """频率控制，确保请求间隔"""
        elapsed = time.time() - self.last_request_time
        if elapsed < self.REQUEST_DELAY:
            time.sleep(self.REQUEST_DELAY - elapsed)
        self.last_request_time = time.time()
    
    def _get_exchange_prefix(self, code: str, format_type: str = "api") -> str:
        """获取交易所前缀
        
        Args:
            code: 股票/ETF代码
            format_type: "api" 返回 sh/sz 格式，"ts" 返回 .SH/.SZ/.BJ 格式，"bs" 返回 sh./sz. 格式
            
        Returns:
            带前缀的代码
            
        交易所规则：
            - 上海证券交易所(SSE): .SH (600/601/603/688股票, 000001指数, 51/58 ETF)
            - 深圳证券交易所(SZSE): .SZ (000001股票, 399指数, 15/16 ETF)
            - 北京证券交易所(BSE): .BJ (9开头股票)
        """
        code = code.replace(".SH", "").replace(".SZ", "").replace(".BJ", "").strip()
        
        if code.startswith(('600', '601', '603', '688')):
            exchange = "SH"
        elif code.startswith(('51', '58')):
            exchange = "SH"
        elif code.startswith(('000', '001', '002', '003')):
            exchange = "SZ"
        elif code.startswith(('300', '301')):
            exchange = "SZ"
        elif code.startswith(('15', '16')):
            exchange = "SZ"
        elif code.startswith('399'):
            exchange = "SZ"
        elif code.startswith('9'):
            exchange = "BJ"
        else:
            exchange = "SZ"
        
        if format_type == "api":
            prefix = "sh" if exchange == "SH" else ("bj" if exchange == "BJ" else "sz")
            return f"{prefix}{code}"
        elif format_type == "bs":
            prefix = "sh." if exchange == "SH" else ("bj." if exchange == "BJ" else "sz.")
            return f"{prefix}{code}"
        else:
            return f"{code}.{exchange}"
    
    def _get_cache_key(self, code: str, start_date: str, end_date: str, adjust: str) -> str:
        """生成缓存键"""
        key_str = f"{code}_{start_date}_{end_date}_{adjust}"
        return hashlib.md5(key_str.encode()).hexdigest()
    
    def _save_to_cache(self, cache_key: str, df: pd.DataFrame):
        """保存数据到缓存"""
        try:
            cache_file = self.cache_dir / f"{cache_key}.parquet"
            df.to_parquet(cache_file, index=False)
            logger.debug(f"数据已缓存: {cache_key}")
        except Exception as e:
            logger.warning(f"缓存保存失败: {e}")
    
    def _load_from_cache(self, cache_key: str) -> Optional[pd.DataFrame]:
        """从缓存加载数据"""
        try:
            cache_file = self.cache_dir / f"{cache_key}.parquet"
            if cache_file.exists():
                file_time = datetime.fromtimestamp(cache_file.stat().st_mtime)
                if datetime.now() - file_time < timedelta(hours=self.CACHE_EXPIRE_HOURS):
                    df = pd.read_parquet(cache_file)
                    logger.info(f"从缓存加载数据: {cache_key}")
                    return df
        except Exception as e:
            logger.warning(f"缓存读取失败: {e}")
        return None
    
    def _init_baostock(self):
        """初始化Baostock"""
        if BAOSTOCK_AVAILABLE:
            try:
                bs.login()
                logger.info("Baostock登录成功")
            except Exception as e:
                logger.warning(f"Baostock登录失败: {e}")
    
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
        """搜索股票/ETF/美股
        
        Args:
            keyword: 股票代码或名称关键词
            
        Returns:
            匹配的股票列表
        """
        results = []
        seen = set()
        keyword = keyword.upper()
        
        if keyword.startswith(('51', '15', '16', '58')) and len(keyword) == 6:
            etf_name = self._get_etf_name(keyword)
            return [{"code": keyword, "name": etf_name, "type": "ETF"}]
        
        if not self.stock_list:
            self._refresh_stock_list()
        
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
                    results.append({"code": code, "name": name, "type": "A股"})
        
        return results[:20]
    
    def _get_etf_name(self, code: str) -> str:
        """获取ETF名称"""
        etf_map = {
            '510300': '沪深300ETF华泰柏瑞',
            '510500': '中证500ETF华夏',
            '510050': '上证50ETF华夏',
            '510880': '红利ETF华泰柏瑞',
            '510900': 'H股ETF易方达',
            '511010': '国债ETF国泰',
            '511880': '银华日利货币ETF',
            '512000': '券商ETF华宝',
            '512010': '医药ETF国泰',
            '512100': '中证1000ETF南方',
            '512480': '半导体ETF国泰',
            '512660': '军工ETF国泰',
            '512690': '酒ETF鹏华',
            '512760': '芯片ETF华夏',
            '512800': '银行ETF华宝',
            '512880': '证券ETF国泰',
            '512980': '传媒ETF国泰',
            '513050': '港股科技ETF',
            '513100': '纳指ETF国泰',
            '515030': '新能源车ETF华夏',
            '515050': '5GETF华夏',
            '515060': '国联安半导体ETF',
            '515070': '人工智能ETF华富',
            '515080': '新能车ETF平安',
            '515170': '食品饮料ETF华宝',
            '515180': '银行ETF华安',
            '515220': '煤炭ETF国泰',
            '515260': '新能源ETF汇添富',
            '515450': '红利低波ETF华泰柏瑞',
            '515790': '光伏ETF华泰柏瑞',
            '516160': '新能源车ETF富国',
            '516850': '储能ETF华泰柏瑞',
            '518880': '黄金ETF华安',
            '159915': '创业板ETF易方达',
            '159919': '沪深300ETF嘉实',
            '159922': '中证500ETF嘉实',
            '159933': '深证100ETF易方达',
            '159938': '医药卫生ETF广发',
            '159941': '纳指ETF国泰',
            '159944': '消费ETF广发',
            '159949': '创业板50ETF华安',
            '159952': '创业板ETF广发',
            '159966': '创成长ETF华夏',
            '159967': '创蓝筹ETF华夏',
            '159968': '创新药ETF易方达',
            '159975': '电池ETF国泰',
            '159976': '新能源车ETF国泰',
            '159992': '创新药ETF广发',
            '159995': '芯片ETF国联安',
            '159996': '消费电子ETF天弘',
            '159998': '半导体ETF鹏华',
        }
        return etf_map.get(code, f'ETF{code}')
    
    def normalize_code(self, code_or_name: str) -> Optional[str]:
        """标准化股票代码
        
        Args:
            code_or_name: 股票代码或名称
            
        Returns:
            6位股票代码
        """
        code_or_name = code_or_name.strip().upper()
        
        if code_or_name.endswith('.SH') or code_or_name.endswith('.SZ'):
            return code_or_name.split('.')[0]
        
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
    
    def _fetch_from_tushare(self, code: str, start_date: str, end_date: str, adjust: str) -> Optional[pd.DataFrame]:
        """从Tushare获取数据"""
        try:
            if not self.tushare.is_available():
                return None
            
            ts_code = self._get_exchange_prefix(code, "ts")
            
            start_fmt = start_date if len(start_date) == 8 else start_date.replace("-", "")
            end_fmt = end_date if len(end_date) == 8 else end_date.replace("-", "")
            
            if code.startswith(('51', '15', '16', '58')):
                df = self.tushare.get_fund_daily(ts_code, start_fmt, end_fmt)
            else:
                df = self.tushare.get_stock_daily(ts_code, start_fmt, end_fmt, adjust)
            
            if df is not None and len(df) > 0:
                logger.info(f"tushare获取数据成功: {code}")
                return df
            return None
        except Exception as e:
            logger.warning(f"tushare获取失败: {e}")
            return None
    
    def _fetch_from_tencent(self, code: str, start_date: str, end_date: str, adjust: str) -> Optional[pd.DataFrame]:
        """从腾讯财经获取ETF/股票历史数据"""
        try:
            symbol = self._get_exchange_prefix(code, "api")
            
            url = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
            params = {
                "param": f"{symbol},day,,,qfq,640",
                "r": str(int(time.time() * 1000))
            }
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Referer": "https://gu.qq.com/"
            }
            
            response = requests.get(url, params=params, headers=headers, timeout=10)
            if response.status_code == 200:
                text = response.text
                if "=" in text:
                    text = text.split("=", 1)[1]
                
                import json as json_module
                data = json_module.loads(text)
                
                if data and "data" in data:
                    data_content = data["data"]
                    if symbol in data_content:
                        klines = data_content[symbol].get("day", [])
                        if not klines and "qfq" in data_content:
                            klines = data_content["qfq"].get("day", [])
                        
                        if klines:
                            rows = []
                            for kline in klines:
                                parts = kline.split(" ")
                                if len(parts) >= 6:
                                    rows.append({
                                        "日期": parts[0],
                                        "开盘": float(parts[1]),
                                        "收盘": float(parts[2]),
                                        "最高": float(parts[3]),
                                        "最低": float(parts[4]),
                                        "成交量": float(parts[5]) if len(parts) > 5 else 0
                                    })
                            
                            if rows:
                                df = pd.DataFrame(rows)
                                df["日期"] = pd.to_datetime(df["日期"])
                                start_dt = pd.to_datetime(start_date)
                                end_dt = pd.to_datetime(end_date)
                                df = df[(df["日期"] >= start_dt) & (df["日期"] <= end_dt)]
                                if len(df) > 0:
                                    logger.info(f"tencent获取数据成功: {code}")
                                    return df
        except Exception as e:
            logger.warning(f"tencent获取失败: {e}")
        return None
    
    def _fetch_from_eastmoney_rt(self, code: str, start_date: str, end_date: str, adjust: str) -> Optional[pd.DataFrame]:
        """从东方财富获取ETF/股票历史K线数据"""
        try:
            code_clean = code.replace(".SH", "").replace(".SZ", "")
            
            if code_clean.startswith(('51', '58', '600', '601', '603', '688')):
                secid = f"1.{code_clean}"
            else:
                secid = f"0.{code_clean}"
            
            url = "http://push2his.eastmoney.com/api/qt/stock/kline/get"
            params = {
                "secid": secid,
                "fields1": "f1,f2,f3,f4,f5,f6",
                "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
                "klt": "101",
                "fqt": "1" if adjust == "qfq" else "0",
                "beg": start_date.replace("-", ""),
                "end": end_date.replace("-", ""),
                "ut": "fa5fd1943c7b386f172d6893dbfba10b"
            }
            headers = {"User-Agent": "Mozilla/5.0"}
            
            response = requests.get(url, params=params, headers=headers, timeout=10)
            if response.status_code == 200:
                data = response.json()
                
                if data and "data" in data and "klines" in data["data"]:
                    klines = data["data"]["klines"]
                    rows = []
                    for kline in klines:
                        parts = kline.split(",")
                        if len(parts) >= 6:
                            rows.append({
                                "日期": parts[0],
                                "开盘": float(parts[1]),
                                "收盘": float(parts[2]),
                                "最高": float(parts[3]),
                                "最低": float(parts[4]),
                                "成交量": float(parts[5]),
                                "成交额": float(parts[6]) if len(parts) > 6 else 0,
                                "振幅": float(parts[7]) if len(parts) > 7 else 0,
                                "涨跌幅": float(parts[8]) if len(parts) > 8 else 0
                            })
                    
                    if rows:
                        df = pd.DataFrame(rows)
                        df["日期"] = pd.to_datetime(df["日期"])
                        logger.info(f"eastmoney_rt获取数据成功: {code}")
                        return df
        except Exception as e:
            logger.warning(f"eastmoney_rt获取失败: {e}")
        return None
    
    def _fetch_from_tushare_old(self, code: str, start_date: str, end_date: str, adjust: str) -> Optional[pd.DataFrame]:
        """从Tushare旧版免费接口获取数据"""
        if not TUSHARE_OLD_AVAILABLE:
            return None
        try:
            start_fmt = start_date if len(start_date) == 8 else start_date.replace("-", "")
            end_fmt = end_date if len(end_date) == 8 else end_date.replace("-", "")
            
            try:
                df = ts.get_k_data(code, start=start_fmt, end=end_fmt, ktype='D', autype=adjust if adjust else None)
                if df is not None and not df.empty:
                    df = df.rename(columns={
                        'date': '日期',
                        'open': '开盘',
                        'close': '收盘',
                        'high': '最高',
                        'low': '最低',
                        'volume': '成交量'
                    })
                    if '日期' in df.columns:
                        df['日期'] = pd.to_datetime(df['日期'])
                    logger.info(f"tushare_old获取数据成功: {code}")
                    return df
            except Exception as e:
                logger.warning(f"tushare_old获取失败: {e}")
        except Exception as e:
            logger.warning(f"tushare_old获取失败: {e}")
        return None
    
    def _fetch_from_baostock(self, code: str, start_date: str, end_date: str, adjust: str) -> Optional[pd.DataFrame]:
        """从Baostock获取数据"""
        if not BAOSTOCK_AVAILABLE:
            return None
        try:
            start_fmt = start_date if len(start_date) == 8 else start_date.replace("-", "")
            end_fmt = end_date if len(end_date) == 8 else end_date.replace("-", "")
            
            adjust_map = {'qfq': '2', 'hfq': '1', '': '3'}
            adjust_type = adjust_map.get(adjust, '3')
            
            code_clean = code.replace(".SH", "").replace(".SZ", "")
            bs_code = self._get_exchange_prefix(code_clean, "bs")
            
            rs = bs.query_history_k_data_plus(
                bs_code,
                "date,code,open,high,low,close,volume,amount",
                start_date=start_fmt,
                end_date=end_fmt,
                frequency="d",
                adjustflag=adjust_type
            )
            
            if rs is None:
                logger.warning(f"baostock返回None: {bs_code}")
                return None
            
            data_list = []
            while (rs.error_code == '0') & rs.next():
                data_list.append(rs.get_row_data())
            
            if len(data_list) > 0:
                df = pd.DataFrame(data_list, columns=rs.fields)
                df = df.rename(columns={
                    'date': '日期',
                    'open': '开盘',
                    'close': '收盘',
                    'high': '最高',
                    'low': '最低',
                    'volume': '成交量',
                    'amount': '成交额'
                })
                for col in ['开盘', '收盘', '最高', '最低', '成交量', '成交额']:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors='coerce')
                if '日期' in df.columns:
                    df['日期'] = pd.to_datetime(df['日期'])
                logger.info(f"baostock获取数据成功: {code}")
                return df
        except Exception as e:
            logger.warning(f"baostock获取失败: {e}")
        return None
    
    def _fetch_from_akshare_em(self, code: str, start_date: str, end_date: str, adjust: str) -> Optional[pd.DataFrame]:
        """从akshare东方财富接口获取数据"""
        try:
            if code.startswith(('51', '15', '16', '58')):
                try:
                    df = ak.fund_etf_hist_em(
                        symbol=code,
                        period="daily",
                        start_date=start_date,
                        end_date=end_date,
                        adjust=adjust
                    )
                    if df is not None and not df.empty:
                        logger.info(f"akshare_em获取ETF数据成功: {code}")
                        return df
                except Exception as e:
                    logger.warning(f"akshare_em获取ETF失败: {e}")
            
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
            code_clean = code.replace(".SH", "").replace(".SZ", "")
            
            if code_clean.startswith(('51', '15', '16', '58')):
                try:
                    df = ak.fund_etf_hist_sina(symbol=code_clean)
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
                        if len(df) > 0:
                            logger.info(f"akshare_sina获取ETF数据成功: {code}")
                            return df
                except Exception as e:
                    logger.warning(f"akshare_sina获取ETF失败: {e}")
            
            if code_clean.startswith(('000', '399', '930')):
                try:
                    prefix = "sh" if code_clean.startswith(('000', '930')) else "sz"
                    df = ak.stock_zh_index_daily(symbol=f"{prefix}{code_clean}")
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
                        if len(df) > 0:
                            logger.info(f"akshare_sina获取指数数据成功: {code}")
                            return df
                except Exception as e:
                    logger.warning(f"akshare_sina获取指数失败: {e}")
            
            try:
                df = ak.stock_zh_a_hist(symbol=code_clean, period='daily', 
                                        start_date=start_date.replace("-", ""),
                                        end_date=end_date.replace("-", ""),
                                        adjust=adjust if adjust else 'qfq')
                if df is not None and not df.empty:
                    df = df.rename(columns={
                        "日期": "日期",
                        "开盘": "开盘",
                        "收盘": "收盘",
                        "最高": "最高",
                        "最低": "最低",
                        "成交量": "成交量"
                    })
                    df["日期"] = pd.to_datetime(df["日期"])
                    logger.info(f"akshare_sina获取股票数据成功: {code}")
                    return df
            except Exception as e:
                logger.warning(f"akshare_sina获取股票失败: {e}")
        except Exception as e:
            logger.warning(f"akshare_sina获取失败: {e}")
            self.source_failures["akshare_sina"] += 1
        return None
    
    def _fetch_from_eastmoney(self, code: str, start_date: str, end_date: str, adjust: str) -> Optional[pd.DataFrame]:
        """从东方财富API获取数据"""
        try:
            if code.startswith(('51', '58')):
                secid = f"1.{code}"
            elif code.startswith(('15', '16')):
                secid = f"0.{code}"
            elif code.startswith(('600', '601', '603', '688')):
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
            code_clean = code.replace(".SH", "").replace(".SZ", "")
            
            if code_clean.startswith(('600', '601', '603', '688', '51', '58')):
                symbol = f"sh{code_clean}"
            else:
                symbol = f"sz{code_clean}"
            
            url = "http://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
            params = {
                "symbol": symbol,
                "scale": "240",
                "ma": "no",
                "datalen": "1000"
            }
            
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Referer": "https://finance.sina.com.cn/"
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
                    if len(df) > 0:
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
        
        cache_key = self._get_cache_key(code, start_date, end_date, adjust)
        
        if self.use_cache:
            cached_df = self._load_from_cache(cache_key)
            if cached_df is not None:
                self.last_data_source = "cache"
                return cached_df
        
        fetch_methods = {
            "tencent": self._fetch_from_tencent,
            "eastmoney_rt": self._fetch_from_eastmoney_rt,
            "tushare": self._fetch_from_tushare,
            "tushare_old": self._fetch_from_tushare_old,
            "baostock": self._fetch_from_baostock,
            "akshare_em": self._fetch_from_akshare_em,
            "akshare_sina": self._fetch_from_akshare_sina,
            "eastmoney": self._fetch_from_eastmoney,
            "sina": self._fetch_from_sina
        }
        
        for source in self.DATA_SOURCES:
            if self.source_failures[source] >= self.MAX_RETRIES:
                logger.info(f"跳过数据源 {source}（失败次数过多）")
                continue
            
            for retry in range(self.MAX_RETRIES):
                try:
                    self._rate_limit()
                    
                    df = fetch_methods[source](code, start_date, end_date, adjust)
                    
                    if df is not None and not df.empty:
                        df = self._process_data(df)
                        
                        self.last_data_source = source
                        
                        if self.use_cache:
                            self._save_to_cache(cache_key, df)
                        
                        logger.info(f"获取数据成功: {code}, 共 {len(df)} 条记录, 数据源: {source}")
                        return df
                    
                except Exception as e:
                    logger.warning(f"数据源 {source} 获取失败 (重试 {retry+1}/{self.MAX_RETRIES}): {e}")
                    self.source_failures[source] += 1
                    if retry < self.MAX_RETRIES - 1:
                        time.sleep(self.REQUEST_DELAY)
            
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
