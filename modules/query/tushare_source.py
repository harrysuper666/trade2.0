import pandas as pd
import tushare as ts
from typing import Optional, List, Dict, Any
from datetime import datetime, timedelta
from loguru import logger
import time


class TushareDataSource:
    """Tushare数据源"""
    
    def __init__(self, token: str = "0dc005f1fea6e51d12becb872bc7e121af402b9428e4b03df8bd00ad"):
        self.token = token
        self.pro = None
        self._init_connection()
    
    def _init_connection(self):
        try:
            ts.set_token(self.token)
            self.pro = ts.pro_api()
            logger.info("Tushare连接成功")
        except Exception as e:
            logger.error(f"Tushare连接失败: {e}")
            self.pro = None
    
    def is_available(self) -> bool:
        return self.pro is not None
    
    def get_stock_daily(self, ts_code: str, start_date: str, end_date: str, 
                        adj: str = "qfq") -> Optional[pd.DataFrame]:
        if not self.is_available():
            return None
        
        try:
            df = self.pro.daily(ts_code=ts_code, start_date=start_date.replace("-", ""),
                               end_date=end_date.replace("-", ""))
            
            if df is None or len(df) == 0:
                return None
            
            df = df.sort_values('trade_date')
            df['trade_date'] = pd.to_datetime(df['trade_date'])
            df = df.rename(columns={
                'trade_date': 'date',
                'open': 'open',
                'high': 'high',
                'low': 'low',
                'close': 'close',
                'vol': 'volume',
                'amount': 'amount',
                'pct_chg': 'pct_change'
            })
            
            if adj == "qfq":
                adj_factor = self.pro.adj_factor(ts_code=ts_code, 
                                                 start_date=start_date.replace("-", ""),
                                                 end_date=end_date.replace("-", ""))
                if adj_factor is not None and len(adj_factor) > 0:
                    adj_factor = adj_factor.sort_values('trade_date')
                    df['adj_factor'] = adj_factor['adj_factor'].values
                    df['open'] = df['open'] * df['adj_factor'] / df['adj_factor'].iloc[-1]
                    df['high'] = df['high'] * df['adj_factor'] / df['adj_factor'].iloc[-1]
                    df['low'] = df['low'] * df['adj_factor'] / df['adj_factor'].iloc[-1]
                    df['close'] = df['close'] * df['adj_factor'] / df['adj_factor'].iloc[-1]
            
            df['code'] = ts_code.split('.')[0]
            return df[['date', 'code', 'open', 'high', 'low', 'close', 'volume', 'amount', 'pct_change']]
            
        except Exception as e:
            logger.error(f"Tushare获取股票日线失败 {ts_code}: {e}")
            return None
    
    def get_index_daily(self, ts_code: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        if not self.is_available():
            return None
        
        try:
            df = self.pro.index_daily(ts_code=ts_code, 
                                      start_date=start_date.replace("-", ""),
                                      end_date=end_date.replace("-", ""))
            
            if df is None or len(df) == 0:
                return None
            
            df = df.sort_values('trade_date')
            df['trade_date'] = pd.to_datetime(df['trade_date'])
            df = df.rename(columns={
                'trade_date': 'date',
                'open': 'open',
                'high': 'high',
                'low': 'low',
                'close': 'close',
                'vol': 'volume',
                'amount': 'amount',
                'pct_chg': 'pct_change'
            })
            
            df['code'] = ts_code.split('.')[0]
            return df[['date', 'code', 'open', 'high', 'low', 'close', 'volume', 'amount', 'pct_change']]
            
        except Exception as e:
            logger.error(f"Tushare获取指数日线失败 {ts_code}: {e}")
            return None
    
    def get_fund_daily(self, ts_code: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        if not self.is_available():
            return None
        
        try:
            df = self.pro.fund_daily(ts_code=ts_code, 
                                     start_date=start_date.replace("-", ""),
                                     end_date=end_date.replace("-", ""))
            
            if df is None or len(df) == 0:
                return None
            
            df = df.sort_values('trade_date')
            df['trade_date'] = pd.to_datetime(df['trade_date'])
            df = df.rename(columns={
                'trade_date': 'date',
                'open': 'open',
                'high': 'high',
                'low': 'low',
                'close': 'close',
                'vol': 'volume',
                'amount': 'amount'
            })
            
            df['code'] = ts_code.split('.')[0]
            df['pct_change'] = df['close'].pct_change() * 100
            return df[['date', 'code', 'open', 'high', 'low', 'close', 'volume', 'amount', 'pct_change']]
            
        except Exception as e:
            logger.error(f"Tushare获取ETF日线失败 {ts_code}: {e}")
            return None
    
    def get_stock_basic(self, market: str = "主板") -> Optional[pd.DataFrame]:
        if not self.is_available():
            return None
        
        try:
            df = self.pro.stock_basic(exchange='', list_status='L', fields='ts_code,symbol,name,area,industry,market,list_date')
            if market:
                df = df[df['market'] == market]
            return df
        except Exception as e:
            logger.error(f"Tushare获取股票列表失败: {e}")
            return None
    
    def get_index_basic(self) -> Optional[pd.DataFrame]:
        if not self.is_available():
            return None
        
        try:
            df = self.pro.index_basic(market='SSE')
            df2 = self.pro.index_basic(market='SZSE')
            return pd.concat([df, df2], ignore_index=True)
        except Exception as e:
            logger.error(f"Tushare获取指数列表失败: {e}")
            return None
    
    def get_fund_basic(self) -> Optional[pd.DataFrame]:
        if not self.is_available():
            return None
        
        try:
            df = self.pro.fund_basic(market='E')
            return df
        except Exception as e:
            logger.error(f"Tushare获取ETF列表失败: {e}")
            return None
    
    def get_daily_basic(self, ts_code: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        if not self.is_available():
            return None
        
        try:
            df = self.pro.daily_basic(ts_code=ts_code, 
                                      start_date=start_date.replace("-", ""),
                                      end_date=end_date.replace("-", ""),
                                      fields='ts_code,trade_date,close,pe,pe_ttm,pb,ps,ps_ttm,dv_ratio,dv_ttm,total_mv,circ_mv')
            
            if df is None or len(df) == 0:
                return None
            
            df = df.sort_values('trade_date')
            df['trade_date'] = pd.to_datetime(df['trade_date'])
            df = df.rename(columns={'trade_date': 'date'})
            
            return df
            
        except Exception as e:
            logger.error(f"Tushare获取估值数据失败 {ts_code}: {e}")
            return None
    
    def get_us_stock_daily(self, ts_code: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        if not self.is_available():
            return None
        
        try:
            df = self.pro.us_daily(ts_code=ts_code, 
                                   start_date=start_date.replace("-", ""),
                                   end_date=end_date.replace("-", ""))
            
            if df is None or len(df) == 0:
                return None
            
            df = df.sort_values('trade_date')
            df['trade_date'] = pd.to_datetime(df['trade_date'])
            df = df.rename(columns={
                'trade_date': 'date',
                'open': 'open',
                'high': 'high',
                'low': 'low',
                'close': 'close',
                'vol': 'volume',
                'amount': 'amount'
            })
            
            df['code'] = ts_code
            df['pct_change'] = df['close'].pct_change() * 100
            return df[['date', 'code', 'open', 'high', 'low', 'close', 'volume', 'amount', 'pct_change']]
            
        except Exception as e:
            logger.error(f"Tushare获取美股日线失败 {ts_code}: {e}")
            return None
    
    def search_stock(self, keyword: str) -> List[Dict[str, str]]:
        if not self.is_available():
            return []
        
        try:
            df = self.get_stock_basic()
            if df is None:
                return []
            
            result = df[df['name'].str.contains(keyword) | df['symbol'].str.contains(keyword)]
            return [{'code': row['ts_code'], 'name': row['name'], 'market': row['market']} 
                    for _, row in result.head(20).iterrows()]
        except Exception as e:
            logger.error(f"Tushare搜索股票失败: {e}")
            return []
