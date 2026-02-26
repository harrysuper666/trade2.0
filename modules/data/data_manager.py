import json
import os
from typing import List, Dict, Any
from datetime import datetime
from loguru import logger


class DataManager:
    """数据持久化管理器"""
    
    def __init__(self, data_dir: str = None):
        if data_dir is None:
            data_dir = os.path.join(os.path.dirname(__file__), "..", "..", "data")
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        
        self.history_file = os.path.join(data_dir, "search_history.json")
        self.favorites_file = os.path.join(data_dir, "favorites.json")
        self.sector_leaders_file = os.path.join(data_dir, "sector_leaders.json")
        
        self._init_files()
    
    def _init_files(self):
        if not os.path.exists(self.history_file):
            self._save_json(self.history_file, [])
        if not os.path.exists(self.favorites_file):
            self._save_json(self.favorites_file, [])
        if not os.path.exists(self.sector_leaders_file):
            self._init_sector_leaders()
    
    def _init_sector_leaders(self):
        leaders = [
            {
                "sector": "AI算力与光通信",
                "description": "AI大模型推理需求爆发，1.6T光模块、液冷、国产AI芯片进入规模化放量",
                "stocks": [
                    {"code": "300308", "name": "中际旭创", "advantage": "全球光模块龙头，800G/1.6T市占率领先，CPO技术布局早"},
                    {"code": "300394", "name": "天孚通信", "advantage": "光器件/光引擎龙头，深度绑定海外云厂商，业绩高增确定性强"},
                    {"code": "688041", "name": "海光信息", "advantage": "国产AI芯片龙头，算力芯片国产替代核心标的"}
                ]
            },
            {
                "sector": "人形机器人",
                "description": "特斯拉Optimus、优必选等进入万台级量产，减速器、伺服、传感器订单爆发",
                "stocks": [
                    {"code": "688007", "name": "绿的谐波", "advantage": "谐波减速器全球龙头，人形机器人核心部件，市占率第一"},
                    {"code": "300124", "name": "汇川技术", "advantage": "伺服系统+控制器龙头，工业+机器人双轮驱动"},
                    {"code": "603728", "name": "鸣志电器", "advantage": "空心杯电机+力矩传感器龙头，机器人精密执行器核心供应商"}
                ]
            },
            {
                "sector": "新型储能+固态电池",
                "description": "风光消纳+AI高能耗双轮驱动，储能招标放量；固态电池进入中试量产",
                "stocks": [
                    {"code": "300750", "name": "宁德时代", "advantage": "全球储能+动力电池龙头，固态电池技术领先"},
                    {"code": "300274", "name": "阳光电源", "advantage": "储能逆变器+系统集成龙头，海外户储/工商业储市占率高"},
                    {"code": "600406", "name": "国电南瑞", "advantage": "电网+储能一体化龙头，现金流稳定，业绩确定性强"}
                ]
            },
            {
                "sector": "高端制造出海",
                "description": "中国制造业全球份额提升，新能源车、光伏、工程机械出海加速",
                "stocks": [
                    {"code": "002594", "name": "比亚迪", "advantage": "新能源车全球龙头，海外渗透率快速提升"},
                    {"code": "600660", "name": "福耀玻璃", "advantage": "汽车玻璃全球龙头，绑定全球车企，出海确定性强"},
                    {"code": "600031", "name": "三一重工", "advantage": "工程机械全球龙头，海外基建需求拉动业绩增长"}
                ]
            },
            {
                "sector": "半导体设备与材料",
                "description": "海外技术封锁倒逼国产替代，存储芯片涨价周期启动",
                "stocks": [
                    {"code": "002371", "name": "北方华创", "advantage": "半导体设备龙头，刻蚀/沉积/清洗设备全面突破"},
                    {"code": "688981", "name": "中芯国际", "advantage": "晶圆代工龙头，先进制程国产替代核心载体"},
                    {"code": "603986", "name": "兆易创新", "advantage": "存储芯片+MCU龙头，受益存储涨价周期"}
                ]
            }
        ]
        self._save_json(self.sector_leaders_file, leaders)
    
    def _save_json(self, filepath: str, data: Any):
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"保存文件失败 {filepath}: {e}")
    
    def _load_json(self, filepath: str) -> Any:
        try:
            if os.path.exists(filepath):
                with open(filepath, 'r', encoding='utf-8') as f:
                    return json.load(f)
        except Exception as e:
            logger.error(f"加载文件失败 {filepath}: {e}")
        return None
    
    def add_search_history(self, code: str, name: str, max_history: int = 20):
        history = self.get_search_history()
        
        for item in history:
            if item.get("code") == code:
                history.remove(item)
                break
        
        history.insert(0, {
            "code": code,
            "name": name,
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })
        
        if len(history) > max_history:
            history = history[:max_history]
        
        self._save_json(self.history_file, history)
        logger.info(f"添加搜索历史: {code} {name}")
    
    def get_search_history(self) -> List[Dict]:
        return self._load_json(self.history_file) or []
    
    def clear_search_history(self):
        self._save_json(self.history_file, [])
        logger.info("清空搜索历史")
    
    def add_favorite(self, code: str, name: str):
        favorites = self.get_favorites()
        
        for item in favorites:
            if item.get("code") == code:
                return False
        
        favorites.append({
            "code": code,
            "name": name,
            "add_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })
        
        self._save_json(self.favorites_file, favorites)
        logger.info(f"添加收藏: {code} {name}")
        return True
    
    def remove_favorite(self, code: str):
        favorites = self.get_favorites()
        
        for i, item in enumerate(favorites):
            if item.get("code") == code:
                favorites.pop(i)
                self._save_json(self.favorites_file, favorites)
                logger.info(f"移除收藏: {code}")
                return True
        return False
    
    def get_favorites(self) -> List[Dict]:
        return self._load_json(self.favorites_file) or []
    
    def is_favorite(self, code: str) -> bool:
        favorites = self.get_favorites()
        for item in favorites:
            if item.get("code") == code:
                return True
        return False
    
    def save_signal_history(self, code: str, signal: str, ai_score: float, price: float = 0):
        """保存信号历史记录"""
        history_file = os.path.join(self.data_dir, f"signal_history_{code}.json")
        history = self._load_json(history_file) or []
        
        today = datetime.now().strftime("%Y-%m-%d")
        
        for item in history:
            if item.get("date") == today:
                item["signal"] = signal
                item["ai_score"] = ai_score
                item["price"] = price
                item["update_time"] = datetime.now().strftime("%H:%M:%S")
                self._save_json(history_file, history)
                return
        
        history.append({
            "date": today,
            "signal": signal,
            "ai_score": ai_score,
            "price": price,
            "update_time": datetime.now().strftime("%H:%M:%S")
        })
        
        history = sorted(history, key=lambda x: x["date"])
        
        if len(history) > 365:
            history = history[-365:]
        
        self._save_json(history_file, history)
        logger.debug(f"保存信号历史: {code} {today} {signal} {ai_score}")
    
    def get_signal_history(self, code: str, days: int = 60) -> List[Dict]:
        """获取信号历史记录"""
        history_file = os.path.join(self.data_dir, f"signal_history_{code}.json")
        history = self._load_json(history_file) or []
        
        if len(history) > days:
            return history[-days:]
        return history
    
    def get_sector_leaders(self) -> List[Dict]:
        return self._load_json(self.sector_leaders_file) or []
    
    def add_sector_leader(self, sector: str, description: str, code: str, name: str, advantage: str):
        leaders = self.get_sector_leaders()
        
        for s in leaders:
            if s.get("sector") == sector:
                for stock in s.get("stocks", []):
                    if stock.get("code") == code:
                        return False
                s["stocks"].append({
                    "code": code,
                    "name": name,
                    "advantage": advantage
                })
                self._save_json(self.sector_leaders_file, leaders)
                return True
        
        leaders.append({
            "sector": sector,
            "description": description,
            "stocks": [{
                "code": code,
                "name": name,
                "advantage": advantage
            }]
        })
        self._save_json(self.sector_leaders_file, leaders)
        return True
