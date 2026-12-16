import json
import os
import re
import threading
import time
from datetime import datetime, timedelta
from html.parser import HTMLParser

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

# 嘗試載入永豐 Shioaji 套件
try:
    import shioaji as sj
    HAS_SHIOAJI = True
except ImportError:
    HAS_SHIOAJI = False

# ==========================================
# 基本設定與常數
# ==========================================
st.set_page_config(
    page_title="台股與台指期日夜盤・智慧看盤與AI自動代操",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAPER_FILE = "paper_trading_data.json"
KEY_CONFIG_FILE = "shioaji_local_key.json"

# 期貨合約規格定義（大台指 / 小台指 日盤與夜盤）
FUTURES_SPECS = {
    "TXF": {
        "name": "台指期(日盤 08:45~13:45)",
        "market": "fut",
        "root": "TXF",
        "session": "day",
        "multiplier": 200,
        "margin": 322000,
        "fee_per_lot": 50,
    },
    "TXF_NIGHT": {
        "name": "台指期夜盤(15:00~05:00)",
        "market": "fut",
        "root": "TXF",
        "session": "night",
        "multiplier": 200,
        "margin": 322000,
        "fee_per_lot": 50,
    },
    "MXF": {
        "name": "小型台指(日盤 08:45~13:45)",
        "market": "fut",
        "root": "MXF",
        "session": "day",
        "multiplier": 50,
        "margin": 80500,
        "fee_per_lot": 25,
    },
    "MXF_NIGHT": {
        "name": "小型台指夜盤(15:00~05:00)",
        "market": "fut",
        "root": "MXF",
        "session": "night",
        "multiplier": 50,
        "margin": 80500,
        "fee_per_lot": 25,
    },
}

FALLBACK_STOCKS = {
    **FUTURES_SPECS,
    "2330": {"name": "台積電", "market": "tse"},
    "2344": {"name": "華邦電", "market": "tse"},
    "2317": {"name": "鴻海", "market": "tse"},
    "2454": {"name": "聯發科", "market": "tse"},
    "2303": {"name": "聯電", "market": "tse"},
    "2308": {"name": "台達電", "market": "tse"},
    "2382": {"name": "廣達", "market": "tse"},
    "3231": {"name": "緯創", "market": "tse"},
    "2603": {"name": "長榮", "market": "tse"},
    "2609": {"name": "陽明", "market": "tse"},
    "2615": {"name": "萬海", "market": "tse"},
    "2408": {"name": "南亞科", "market": "tse"},
    "2337": {"name": "旺宏", "market": "tse"},
    "2356": {"name": "英業達", "market": "tse"},
    "2376": {"name": "技嘉", "market": "tse"},
    "3017": {"name": "奇鋐", "market": "tse"},
    "2881": {"name": "富邦金", "market": "tse"},
    "2882": {"name": "國泰金", "market": "tse"},
    "2891": {"name": "中信金", "market": "tse"},
    "0050": {"name": "元大台灣50", "market": "tse"},
    "0056": {"name": "元大高股息", "market": "tse"},
    "00878": {"name": "國泰永續高股息", "market": "tse"},
    "00919": {"name": "群益台灣精選高息", "market": "tse"},
    "00686R": {"name": "群益臺灣加權反1", "market": "tse"},
    "6488": {"name": "環球晶", "market": "otc"},
    "8069": {"name": "元太", "market": "otc"},
    "5347": {"name": "世界", "market": "otc"},
    "3293": {"name": "鈊象", "market": "otc"},
    "8299": {"name": "群聯", "market": "otc"},
}

PLOTLY_CONFIG = {
    "scrollZoom": True,
    "displayModeBar": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}

TAIFEX_MONTH_MAP = {
    "A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6,
    "G": 7, "H": 8, "I": 9, "J": 10, "K": 11, "L": 12,
}


def is_futures_code(code: str) -> bool:
    return code in FUTURES_SPECS


def get_unit_label(code: str) -> str:
    return "口" if is_futures_code(code) else "張"


def get_contract_multiplier(code: str) -> int:
    if is_futures_code(code):
        return int(FUTURES_SPECS[code]["multiplier"])
    return 1000


def get_unit_required_capital(code: str, price: float) -> int:
    if is_futures_code(code):
        return int(FUTURES_SPECS[code]["margin"])
    return max(1, int(price * 1000))


def is_taifex_night_hours() -> bool:
    now_hm = datetime.now().hour * 100 + datetime.now().minute
    return now_hm >= 1455 or now_hm <= 505


def is_valid_quote_change(price: float, prev_close: float, max_pct: float = 0.105) -> bool:
    """驗證報價與參考價之漲跌幅是否在台股/期交所 ±10% 漲跌停合理範圍內，避免跨合約錯置"""
    if price is None or price <= 0:
        return False
    if prev_close is None or prev_close <= 0:
        return True
    return abs(price - prev_close) / prev_close <= max_pct


def taifex_contract_sort_key(item: dict) -> int:
    """精準解析期交所合約年月，確保近月排第一、次月排第二，絕不因成交量波動而跳合約"""
    cm = str(item.get("ContractMonth", "")).strip()
    if cm.isdigit() and len(cm) == 6:
        return int(cm)
    sym = str(item.get("SymbolID", "")).strip()
    m_digits = re.search(r"(\d{6})", sym)
    if m_digits:
        return int(m_digits.group(1))
    if len(sym) >= 5 and sym[-2] in TAIFEX_MONTH_MAP and sym[-1].isdigit():
        now_y = datetime.now().year
        y_diff = (int(sym[-1]) - (now_y % 10)) % 10
        return (now_y + y_diff) * 100 + TAIFEX_MONTH_MAP[sym[-2]]
    return 999999


# ==========================================
# 零相依 HTML 表格解析器（供券商分點網頁解析）
# ==========================================
class SimpleHTMLTableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_tr = False
        self.in_cell = False
        self.rows = []
        self.cur_row = []
        self.cur_cell = []

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        if t == "tr":
            self.in_tr = True
            self.cur_row = []
        elif t in ("td", "th") and self.in_tr:
            self.in_cell = True
            self.cur_cell = []

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in ("td", "th") and self.in_cell:
            self.in_cell = False
            txt = "".join(self.cur_cell).replace("\xa0", " ").strip()
            txt = re.sub(r"\s+", " ", txt)
            self.cur_row.append(txt)
        elif t == "tr" and self.in_tr:
            self.in_tr = False
            if any(c != "" for c in self.cur_row):
                self.rows.append(self.cur_row)

    def handle_data(self, data):
        if self.in_cell:
            self.cur_cell.append(data)


# ==========================================
# 本機金鑰儲存
# ==========================================
def load_saved_keys() -> dict:
    if os.path.exists(KEY_CONFIG_FILE):
        try:
            with open(KEY_CONFIG_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"api_key": "", "secret_key": "", "simulation": False}


def save_local_keys(api_key: str, secret_key: str, simulation: bool):
    with open(KEY_CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(
            {"api_key": api_key.strip(), "secret_key": secret_key.strip(), "simulation": simulation},
            f,
            ensure_ascii=False,
            indent=2,
        )


# ==========================================
# 台股與台指期跳動檔位 (Tick Size) 精確加減函式
# ==========================================
def get_tw_tick_size(price: float, is_futures: bool = False) -> float:
    if is_futures:
        return 1.0
    if price < 10:
        return 0.01
    elif price < 50:
        return 0.05
    elif price < 100:
        return 0.1
    elif price < 500:
        return 0.5
    elif price < 1000:
        return 1.0
    else:
        return 5.0


def round_tw_tick(price: float, is_futures: bool = False) -> float:
    if price <= 0 or np.isnan(price):
        return 0.0
    if is_futures:
        return float(round(price))
    tick = get_tw_tick_size(price, is_futures=False)
    return round(round(price / tick) * tick, 2)


def add_tw_ticks(base_price: float, num_ticks: int, is_futures: bool = False) -> float:
    p = round_tw_tick(base_price, is_futures=is_futures)
    if p <= 0:
        return 0.0
    if is_futures:
        return float(max(1.0, round(p + num_ticks)))
    step_dir = 1 if num_ticks >= 0 else -1
    for _ in range(abs(num_ticks)):
        if step_dir > 0:
            tick = get_tw_tick_size(p, is_futures=False)
            p = round(p + tick, 2)
        else:
            tick = get_tw_tick_size(max(0.01, p - 0.001), is_futures=False)
            p = round(max(0.01, p - tick), 2)
    return p


# ==========================================
# 1A. 背景獨立執行緒即時行情輪詢器（Keep-Alive 長連線，UI 零阻塞）
# ==========================================
class BackgroundQuotePoller:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            }
        )
        self.cache = {}
        self.last_fetch_ts = {}
        self.watch_targets = {}
        self.lock = threading.Lock()
        self._started = False

    def ensure_started(self):
        if not self._started:
            self._started = True
            t = threading.Thread(target=self._worker_loop, daemon=True)
            t.start()

    def register(self, code: str, market: str, contract_pref: str = "front"):
        self.ensure_started()
        with self.lock:
            self.watch_targets[(code, contract_pref)] = market

    def get(self, code: str, market: str, contract_pref: str = "front") -> dict:
        self.register(code, market, contract_pref)
        with self.lock:
            cached = self.cache.get((code, contract_pref))
            if cached:
                return dict(cached)

        fresh = self._fetch_one(code, market, contract_pref)
        if fresh:
            with self.lock:
                self.cache[(code, contract_pref)] = fresh
                self.last_fetch_ts[(code, contract_pref)] = time.time()
        return fresh

    def _worker_loop(self):
        while True:
            try:
                with self.lock:
                    targets = list(self.watch_targets.items())

                now = time.time()
                for (code, contract_pref), market in targets:
                    last_t = self.last_fetch_ts.get((code, contract_pref), 0)
                    if now - last_t < 0.9:
                        continue
                    fresh = self._fetch_one(code, market, contract_pref)
                    with self.lock:
                        self.last_fetch_ts[(code, contract_pref)] = time.time()
                        if fresh and fresh.get("price"):
                            self.cache[(code, contract_pref)] = fresh
            except Exception:
                pass
            time.sleep(0.35)

    def _fetch_one(self, code: str, market: str, contract_pref: str = "front") -> dict:
        if code == "TAIEX":
            return self._fetch_taiex_spot()
        if is_futures_code(code):
            return self._fetch_taifex_live(code, contract_pref)
        return self._fetch_twse_live(code, market)

    def _fetch_taiex_spot(self) -> dict:
        try:
            r = self.session.get(
                "https://mis.twse.com.tw/stock/api/getStockInfo.jsp?ex_ch=tse_t00.tw&json=1&delay=0",
                headers={"Referer": "https://mis.twse.com.tw/stock/fibest.jsp"},
                timeout=2.5,
            )
            js = r.json()
            if js.get("msgArray"):
                info = js["msgArray"][0]
                p = float(info["z"]) if info.get("z") not in (None, "-", "") else float(info.get("y", 0))
                prev_c = float(info.get("y", p))
                if p > 0:
                    return {"price": p, "prev_close": prev_c, "time": info.get("t", "")}
        except Exception:
            pass
        return {}

    def _fetch_taifex_live(self, code: str, contract_pref: str = "front") -> dict:
        spec = FUTURES_SPECS.get(code, FUTURES_SPECS["TXF"])
        cid = spec["root"]
        market_type = "1" if spec["session"] == "night" else "0"
        session_label = "夜盤" if spec["session"] == "night" else "日盤"

        def to_f(v):
            try:
                val = float(str(v).replace(",", "").strip())
                return val if val > 0 else None
            except Exception:
                return None

        def to_f_signed(v):
            try:
                s = str(v).replace(",", "").strip()
                if s in ("", "-", "--"):
                    return None
                return float(s)
            except Exception:
                return None

        def to_i(v):
            try:
                return int(float(str(v).replace(",", "").strip()))
            except Exception:
                return 0

        try:
            url = "https://mis.taifex.com.tw/futures/api/getQuoteList"
            payload = {
                "MarketType": market_type,
                "SymbolType": "F",
                "KindID": "1",
                "CID": cid,
                "ExpireMonth": "",
                "RowSize": "全部",
                "PageNo": "",
                "SortColumn": "",
                "AscDesc": "A",
            }
            r = self.session.post(
                url,
                json=payload,
                headers={"Content-Type": "application/json", "Referer": "https://mis.taifex.com.tw/futures/"},
                timeout=3.0,
            )
            if r.status_code == 200:
                js = r.json()
                q_list = js.get("RtData", {}).get("QuoteList", [])
                valid_contracts = [
                    item
                    for item in q_list
                    if "/" not in str(item.get("SymbolID", ""))
                    and not str(item.get("SymbolID", "")).endswith("-S")
                    and (to_f(item.get("CLastPrice")) is not None or to_f(item.get("CRefPrice")) is not None)
                ]
                if valid_contracts:
                    # 依合約月份由近到遠排序（近月第一、次月第二），避免不同月份合約互跳
                    valid_contracts.sort(key=taifex_contract_sort_key)
                    pick_idx = 1 if (contract_pref == "next" and len(valid_contracts) >= 2) else 0
                    best = valid_contracts[pick_idx]

                    last_p = to_f(best.get("CLastPrice"))
                    ref_p = to_f(best.get("CRefPrice"))
                    open_p = to_f(best.get("COpenPrice"))
                    high_p = to_f(best.get("CHighPrice"))
                    low_p = to_f(best.get("CLowPrice"))
                    vol = to_i(best.get("CTotalVolume"))
                    official_diff = to_f_signed(best.get("CDiff"))

                    bids, asks = [], []
                    for idx_lvl in range(1, 6):
                        bp = to_f(best.get(f"CBidPrice{idx_lvl}"))
                        bv = to_i(best.get(f"CBidSize{idx_lvl}"))
                        if bp is not None:
                            bids.append((bp, bv))
                        ap = to_f(best.get(f"CAskPrice{idx_lvl}"))
                        av = to_i(best.get(f"CAskSize{idx_lvl}"))
                        if ap is not None:
                            asks.append((ap, av))

                    if last_p is None:
                        last_p = bids[0][0] if bids else (asks[0][0] if asks else ref_p)

                    if last_p is not None:
                        # 優先使用期交所官方 CDiff 反推基準昨收，確保漲跌點數與期交所官網 100% 一致
                        if official_diff is not None and abs(official_diff) < last_p * 0.105:
                            ref_p = round(last_p - official_diff, 0)
                        elif not ref_p or not is_valid_quote_change(last_p, ref_p):
                            ref_p = open_p or last_p

                        if not is_valid_quote_change(last_p, ref_p):
                            return {}

                        raw_t = str(best.get("CTime", ""))
                        fmt_t = f"{raw_t[:2]}:{raw_t[2:4]}:{raw_t[4:6]}" if len(raw_t) == 6 else raw_t
                        disp_c = best.get("DispCName") or best.get("SymbolID") or cid

                        return {
                            "source": f"期交所{session_label}({disp_c})",
                            "contract": disp_c,
                            "price": last_p,
                            "prev_close": ref_p,
                            "open": open_p or last_p,
                            "high": high_p or last_p,
                            "low": low_p or last_p,
                            "volume": vol,
                            "date": datetime.now().strftime("%Y%m%d"),
                            "time": fmt_t,
                            "bids": bids,
                            "asks": asks,
                        }
        except Exception:
            pass

        return {}

    def _fetch_twse_live(self, code: str, market: str) -> dict:
        url = f"https://mis.twse.com.tw/stock/api/getStockInfo.jsp?ex_ch={market}_{code}.tw&json=1&delay=0"
        try:
            r = self.session.get(
                url,
                headers={"Referer": "https://mis.twse.com.tw/stock/fibest.jsp"},
                timeout=2.5,
            )
            data = r.json()
            if not data.get("msgArray"):
                return {}
            info = data["msgArray"][0]

            def to_float(val):
                try:
                    return float(val)
                except (ValueError, TypeError):
                    return None

            prev_close = to_float(info.get("y"))
            last_price = to_float(info.get("z"))
            open_p = to_float(info.get("o"))
            high_p = to_float(info.get("h"))
            low_p = to_float(info.get("l"))
            volume = int(float(info.get("v", 0))) if info.get("v") not in (None, "-", "") else 0

            def parse_5_levels(p_str, v_str):
                prices = [to_float(x) for x in str(p_str).split("_") if x not in ("", "-")]
                vols = [int(float(x)) for x in str(v_str).split("_") if x not in ("", "-")]
                return list(zip(prices, vols))

            bids = parse_5_levels(info.get("b", ""), info.get("g", ""))
            asks = parse_5_levels(info.get("a", ""), info.get("f", ""))

            if last_price is None:
                if bids:
                    last_price = bids[0][0]
                elif asks:
                    last_price = asks[0][0]
                else:
                    last_price = prev_close

            if not last_price or not is_valid_quote_change(last_price, prev_close):
                return {}

            return {
                "source": "TWSE 即時",
                "price": last_price,
                "prev_close": prev_close,
                "open": open_p,
                "high": high_p,
                "low": low_p,
                "volume": volume,
                "date": info.get("d", ""),
                "time": info.get("t", ""),
                "bids": bids,
                "asks": asks,
            }
        except Exception:
            return {}


@st.cache_resource
def get_quote_poller() -> BackgroundQuotePoller:
    poller = BackgroundQuotePoller()
    poller.ensure_started()
    return poller


# ==========================================
# 1B. 永豐金證券 Shioaji 毫秒級行情串流管理器（純看盤無下單）
# ==========================================
class ShioajiLiveManager:
    def __init__(self):
        self.api = None
        self.connected = False
        self.mode_label = ""
        self.error_msg = ""
        self.subscribed_keys = set()
        self.quotes = {}
        self.fop_code_map = {}
        self.lock = threading.Lock()

    def _bind_callbacks(self):
        @self.api.on_tick_stk_v1()
        def on_tick(exchange, tick):
            p = float(tick.close)
            if p <= 0:
                return
            with self.lock:
                q = self.quotes.setdefault((tick.code, "front"), {})
                prev_c = q.get("prev_close")
                if not is_valid_quote_change(p, prev_c):
                    return
                q["source"] = f"永豐 {self.mode_label}"
                q["price"] = p
                q["open"] = float(tick.open)
                q["high"] = float(tick.high)
                q["low"] = float(tick.low)
                q["volume"] = int(tick.total_volume)
                q["date"] = str(tick.date).replace("-", "").replace("/", "")
                q["time"] = str(tick.time)[:8]

        @self.api.on_bidask_stk_v1()
        def on_bidask(exchange, bidask):
            b_prices = [float(p) for p in bidask.bid_price if float(p) > 0]
            b_vols = [int(v) for v in bidask.bid_volume[: len(b_prices)]]
            a_prices = [float(p) for p in bidask.ask_price if float(p) > 0]
            a_vols = [int(v) for v in bidask.ask_volume[: len(a_prices)]]
            with self.lock:
                q = self.quotes.setdefault((bidask.code, "front"), {})
                q["source"] = f"永豐 {self.mode_label}"
                q["bids"] = list(zip(b_prices, b_vols))
                q["asks"] = list(zip(a_prices, a_vols))
                if "price" not in q and b_prices:
                    q["price"] = b_prices[0]

        @self.api.on_tick_fop_v1()
        def on_tick_fop(exchange, tick):
            raw_code = str(tick.code)
            p = float(tick.close)
            if p <= 0:
                return
            mapped_keys = self.fop_code_map.get(raw_code, [])
            with self.lock:
                for mk in mapped_keys:
                    q = self.quotes.setdefault(mk, {})
                    prev_c = q.get("prev_close")
                    if not is_valid_quote_change(p, prev_c):
                        continue
                    q["source"] = f"永豐期貨 {self.mode_label}"
                    q["price"] = p
                    q["open"] = float(tick.open)
                    q["high"] = float(tick.high)
                    q["low"] = float(tick.low)
                    q["volume"] = int(tick.total_volume)
                    q["date"] = str(tick.date).replace("-", "").replace("/", "")
                    q["time"] = str(tick.time)[:8]

        @self.api.on_bidask_fop_v1()
        def on_bidask_fop(exchange, bidask):
            raw_code = str(bidask.code)
            mapped_keys = self.fop_code_map.get(raw_code, [])
            b_prices = [float(p) for p in bidask.bid_price if float(p) > 0]
            b_vols = [int(v) for v in bidask.bid_volume[: len(b_prices)]]
            a_prices = [float(p) for p in bidask.ask_price if float(p) > 0]
            a_vols = [int(v) for v in bidask.ask_volume[: len(a_prices)]]
            with self.lock:
                for mk in mapped_keys:
                    q = self.quotes.setdefault(mk, {})
                    q["source"] = f"永豐期貨 {self.mode_label}"
                    q["bids"] = list(zip(b_prices, b_vols))
                    q["asks"] = list(zip(a_prices, a_vols))
                    if "price" not in q and b_prices:
                        q["price"] = b_prices[0]

    def connect(self, api_key: str, secret_key: str, prefer_simulation: bool = False) -> bool:
        if not HAS_SHIOAJI:
            self.error_msg = "尚未安裝 shioaji 套件，請先執行 pip install shioaji"
            return False
        if not api_key or not secret_key:
            self.error_msg = "請輸入 API Key 與 Secret Key"
            return False

        if self.api is not None:
            try:
                self.api.logout()
            except Exception:
                pass
            self.subscribed_keys.clear()
            self.quotes.clear()
            self.fop_code_map.clear()

        try_order = [prefer_simulation, not prefer_simulation]
        last_err = ""
        for sim_flag in try_order:
            try:
                api = sj.Shioaji(simulation=sim_flag)
                api.login(api_key=api_key.strip(), secret_key=secret_key.strip())
                self.api = api
                self.connected = True
                self.mode_label = "模擬行情" if sim_flag else "正式即時"
                self.error_msg = ""
                self._bind_callbacks()
                return True
            except Exception as e:
                last_err = str(e)

        self.connected = False
        self.error_msg = f"Shioaji 連線失敗：{last_err}"
        return False

    def _resolve_futures_contract(self, root: str, contract_pref: str = "front"):
        try:
            prod = getattr(self.api.Contracts.Futures, root, None)
            if prod is not None:
                today_str = datetime.now().strftime("%Y/%m/%d")
                contracts = [
                    c
                    for c in prod
                    if getattr(c, "code", "").startswith(root)
                    and "R" not in getattr(c, "code", "")
                    and "/" not in getattr(c, "code", "")
                    and getattr(c, "delivery_date", "9999/99/99") >= today_str
                ]
                if contracts:
                    contracts.sort(key=lambda c: getattr(c, "delivery_date", "9999/99/99"))
                    pick_idx = 1 if (contract_pref == "next" and len(contracts) >= 2) else 0
                    return contracts[pick_idx]
                r1_code = f"{root}R2" if contract_pref == "next" else f"{root}R1"
                if r1_code in prod:
                    return prod[r1_code]
        except Exception:
            pass
        return None

    def ensure_subscribed(self, code: str, contract_pref: str = "front"):
        sub_key = (code, contract_pref if is_futures_code(code) else "front")
        if not self.connected or self.api is None or sub_key in self.subscribed_keys:
            return
        try:
            if is_futures_code(code):
                spec = FUTURES_SPECS[code]
                if spec["session"] == "night" and not is_taifex_night_hours():
                    return
                if spec["session"] == "day" and is_taifex_night_hours():
                    return

                contract = self._resolve_futures_contract(spec["root"], contract_pref)
                if contract is None:
                    return
                actual_code = str(getattr(contract, "code", f"{spec['root']}R1"))
                self.fop_code_map.setdefault(actual_code, [])
                if sub_key not in self.fop_code_map[actual_code]:
                    self.fop_code_map[actual_code].append(sub_key)

                snaps = self.api.snapshots([contract])
                if snaps:
                    s = snaps[0]
                    p_snap = float(s.close)
                    ref_snap = float(s.reference)
                    if p_snap > 0 and is_valid_quote_change(p_snap, ref_snap):
                        with self.lock:
                            q = self.quotes.setdefault(sub_key, {})
                            q["source"] = f"永豐期貨 {self.mode_label}({actual_code})"
                            q["contract"] = actual_code
                            q["price"] = p_snap
                            q["prev_close"] = ref_snap
                            q["open"] = float(s.open)
                            q["high"] = float(s.high)
                            q["low"] = float(s.low)
                            q["volume"] = int(s.total_volume)
                            q["time"] = datetime.now().strftime("%H:%M:%S")
                            if getattr(s, "buy_price", 0):
                                q.setdefault("bids", [(float(s.buy_price), int(getattr(s, "buy_volume", 0)))])
                            if getattr(s, "sell_price", 0):
                                q.setdefault("asks", [(float(s.sell_price), int(getattr(s, "sell_volume", 0)))])

                self.api.subscribe(contract, quote_type=sj.constant.QuoteType.Tick)
                self.api.subscribe(contract, quote_type=sj.constant.QuoteType.BidAsk)
                self.subscribed_keys.add(sub_key)
            else:
                contract = self.api.Contracts.Stocks[code]
                if contract is None:
                    return
                snaps = self.api.snapshots([contract])
                if snaps:
                    s = snaps[0]
                    p_snap = float(s.close)
                    ref_snap = float(s.reference)
                    if p_snap > 0 and is_valid_quote_change(p_snap, ref_snap):
                        with self.lock:
                            q = self.quotes.setdefault(sub_key, {})
                            q["source"] = f"永豐 {self.mode_label}"
                            q["price"] = p_snap
                            q["prev_close"] = ref_snap
                            q["open"] = float(s.open)
                            q["high"] = float(s.high)
                            q["low"] = float(s.low)
                            q["volume"] = int(s.total_volume)
                            q["time"] = datetime.now().strftime("%H:%M:%S")
                            if getattr(s, "buy_price", 0):
                                q.setdefault("bids", [(float(s.buy_price), int(getattr(s, "buy_volume", 0)))])
                            if getattr(s, "sell_price", 0):
                                q.setdefault("asks", [(float(s.sell_price), int(getattr(s, "sell_volume", 0)))])

                self.api.subscribe(contract, quote_type=sj.constant.QuoteType.Tick)
                self.api.subscribe(contract, quote_type=sj.constant.QuoteType.BidAsk)
                self.subscribed_keys.add(sub_key)
        except Exception:
            pass

    def get_quote(self, code: str, contract_pref: str = "front") -> dict:
        if not self.connected:
            return {}
        sub_key = (code, contract_pref if is_futures_code(code) else "front")
        self.ensure_subscribed(code, contract_pref)
        with self.lock:
            return dict(self.quotes.get(sub_key, {}))


@st.cache_resource
def get_shioaji_manager() -> ShioajiLiveManager:
    return ShioajiLiveManager()


def get_unified_realtime(code: str, market: str, use_shioaji: bool, contract_pref: str = "front") -> dict:
    """從背景記憶體快取或 Shioaji 即時串流讀取報價（零網路阻塞）"""
    poller = get_quote_poller()
    c_pref = contract_pref if is_futures_code(code) else "front"

    if use_shioaji:
        mgr = get_shioaji_manager()
        if mgr.connected:
            sj_q = mgr.get_quote(code, c_pref)
            if sj_q and sj_q.get("price"):
                if len(sj_q.get("bids", [])) < 2 or len(sj_q.get("asks", [])) < 2:
                    pub_q = poller.get(code, market, c_pref)
                    if pub_q.get("bids"):
                        sj_q["bids"] = pub_q["bids"]
                    if pub_q.get("asks"):
                        sj_q["asks"] = pub_q["asks"]
                    if not sj_q.get("prev_close") and pub_q.get("prev_close"):
                        sj_q["prev_close"] = pub_q["prev_close"]
                return sj_q

    return poller.get(code, market, c_pref)


# ==========================================
# 1C. 免費證交所・期交所與公開籌碼資料擷取模組
# ==========================================
@st.cache_data(ttl=86400)
def load_tw_stock_list() -> dict:
    stocks = dict(FALLBACK_STOCKS)
    headers = {"User-Agent": "Mozilla/5.0"}

    try:
        r = requests.get(
            "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL",
            headers=headers,
            timeout=5,
        )
        if r.status_code == 200:
            for item in r.json():
                code = str(item.get("Code", "")).strip()
                name = str(item.get("Name", "")).strip()
                if code and name:
                    stocks[code] = {"name": name, "market": "tse"}
    except Exception:
        pass

    try:
        r = requests.get(
            "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_quotes",
            headers=headers,
            timeout=5,
        )
        if r.status_code == 200:
            for item in r.json():
                code = str(item.get("SecuritiesCompanyCode", "")).strip()
                name = str(item.get("CompanyName", "")).strip()
                if code and name:
                    stocks[code] = {"name": name, "market": "otc"}
    except Exception:
        pass

    return stocks


@st.cache_data(ttl=60)
def fetch_kline_data(code: str, market: str, period: str, interval: str, contract_pref: str = "front") -> pd.DataFrame:
    if is_futures_code(code):
        spec = FUTURES_SPECS[code]
        fm_id = "MTX" if spec["root"] == "MXF" else "TX"
        target_sess = "after_market" if spec["session"] == "night" else "position"

        if interval == "1d":
            days_back = 220 if period == "6mo" else 45
            start_d = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")
            try:
                r = requests.get(
                    "https://api.finmindtrade.com/api/v4/data",
                    params={"dataset": "TaiwanFuturesDaily", "data_id": fm_id, "start_date": start_d},
                    timeout=6,
                )
                if r.status_code == 200:
                    payload = r.json()
                    if payload.get("status") == 200 and payload.get("data"):
                        df_f = pd.DataFrame(payload["data"])
                        df_f = df_f[~df_f["contract_date"].astype(str).str.contains("/")]
                        if "trading_session" in df_f.columns:
                            df_s = df_f[df_f["trading_session"] == target_sess]
                            if not df_s.empty:
                                df_f = df_s
                        if not df_f.empty:
                            df_f = df_f.sort_values(["date", "contract_date"], ascending=[True, True])
                            df_daily_f = df_f.drop_duplicates(subset=["date"], keep="first").copy()
                            df_daily_f.index = pd.to_datetime(df_daily_f["date"])
                            out = pd.DataFrame(
                                {
                                    "Open": df_daily_f["open"].astype(float),
                                    "High": df_daily_f["max"].astype(float),
                                    "Low": df_daily_f["min"].astype(float),
                                    "Close": df_daily_f["close"].astype(float),
                                    "Volume": df_daily_f["volume"].astype(float) * 1000.0,
                                },
                                index=df_daily_f.index,
                            ).dropna()
                            if len(out) >= 10:
                                return out
            except Exception:
                pass

        df_idx = yf.Ticker("^TWII").history(period=period, interval=interval)
        if df_idx is not None and not df_idx.empty:
            if df_idx.index.tz is not None:
                df_idx.index = df_idx.index.tz_convert("Asia/Taipei").tz_localize(None)
            df_idx = df_idx[["Open", "High", "Low", "Close", "Volume"]].dropna()
            rt_f = get_quote_poller().get(code, "fut", contract_pref)
            if rt_f.get("price") and len(df_idx) > 0:
                offset = float(rt_f["price"]) - float(df_idx["Close"].iloc[-1])
                for col in ["Open", "High", "Low", "Close"]:
                    df_idx[col] = (df_idx[col] + offset).round(0)
            df_idx["Volume"] = df_idx["Volume"].replace(0, 1500)
            return df_idx
        return pd.DataFrame()

    suffix = ".TW" if market == "tse" else ".TWO"
    df = yf.Ticker(f"{code}{suffix}").history(period=period, interval=interval)
    if df is None or df.empty:
        alt_suffix = ".TWO" if suffix == ".TW" else ".TW"
        df = yf.Ticker(f"{code}{alt_suffix}").history(period=period, interval=interval)
    if df is not None and not df.empty:
        if df.index.tz is not None:
            df.index = df.index.tz_convert("Asia/Taipei").tz_localize(None)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    return df


def sync_daily_with_realtime(df_daily: pd.DataFrame, rt: dict) -> pd.DataFrame:
    if df_daily is None or df_daily.empty or not rt or not rt.get("price"):
        return df_daily

    df = df_daily.copy()
    rt_date_str = str(rt.get("date", ""))
    if len(rt_date_str) == 8:
        rt_date = datetime.strptime(rt_date_str, "%Y%m%d").date()
    else:
        rt_date = datetime.now().date()

    o = rt.get("open") or rt["price"]
    h = rt.get("high") or rt["price"]
    l = rt.get("low") or rt["price"]
    c = rt["price"]
    v = (rt.get("volume") or 0) * 1000

    last_idx_date = df.index[-1].date()
    if last_idx_date == rt_date:
        df.iloc[-1, df.columns.get_loc("Open")] = o
        df.iloc[-1, df.columns.get_loc("High")] = max(h, o, c)
        df.iloc[-1, df.columns.get_loc("Low")] = min(l, o, c)
        df.iloc[-1, df.columns.get_loc("Close")] = c
        if v > 0:
            df.iloc[-1, df.columns.get_loc("Volume")] = v
    elif rt_date > last_idx_date:
        new_row = pd.DataFrame(
            {"Open": [o], "High": [max(h, o, c)], "Low": [min(l, o, c)], "Close": [c], "Volume": [v]},
            index=[pd.Timestamp(rt_date)],
        )
        df = pd.concat([df, new_row])
    return df


# ==========================================
# 1D. 盤後籌碼資料擷取（個股籌碼／維持率／券商分點 ＋ 台指期三大法人未平倉）
# ==========================================
@st.cache_data(ttl=600)
def fetch_futures_inst_oi() -> dict:
    try:
        r = requests.get(
            "https://openapi.taifex.com.tw/v1/MarketDataOfMajorInstitutionalTradersDetailsOfFuturesContractsBytheDate",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=5,
        )
        if r.status_code == 200:
            rows = r.json()
            tx_rows = [x for x in rows if "臺股期貨" in str(x.get("ContractName", ""))]
            if tx_rows:
                res = {"date": tx_rows[0].get("Date", ""), "外資": 0, "投信": 0, "自營商": 0}
                for item in tx_rows:
                    ident = str(item.get("Item", ""))
                    net_oi = int(float(str(item.get("OpenInterestNetVolume", 0)).replace(",", "") or 0))
                    if "外資" in ident:
                        res["外資"] = net_oi
                    elif "投信" in ident:
                        res["投信"] = net_oi
                    elif "自營商" in ident:
                        res["自營商"] = net_oi
                res["三大法人合計"] = res["外資"] + res["投信"] + res["自營商"]
                return res
    except Exception:
        pass

    try:
        start_d = (datetime.now() - timedelta(days=10)).strftime("%Y-%m-%d")
        r = requests.get(
            "https://api.finmindtrade.com/api/v4/data",
            params={"dataset": "TaiwanFuturesInstitutionalInvestors", "data_id": "TX", "start_date": start_d},
            timeout=5,
        )
        if r.status_code == 200:
            payload = r.json()
            if payload.get("status") == 200 and payload.get("data"):
                df = pd.DataFrame(payload["data"])
                latest_d = df["date"].max()
                sub = df[df["date"] == latest_d]
                res = {"date": latest_d, "外資": 0, "投信": 0, "自營商": 0}
                for _, row in sub.iterrows():
                    nm = str(row.get("institutional_investors", ""))
                    net_v = int(row.get("long_open_interest_balance_volume", 0)) - int(
                        row.get("short_open_interest_balance_volume", 0)
                    )
                    if "外資" in nm:
                        res["外資"] = net_v
                    elif "投信" in nm:
                        res["投信"] = net_v
                    elif "自營商" in nm:
                        res["自營商"] = net_v
                res["三大法人合計"] = res["外資"] + res["投信"] + res["自營商"]
                return res
    except Exception:
        pass

    return {}


@st.cache_data(ttl=600)
def fetch_post_market_chips(code: str) -> dict:
    if is_futures_code(code):
        return {"inst": pd.DataFrame(), "margin": pd.DataFrame(), "fut_oi": fetch_futures_inst_oi()}

    start_date = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
    inst_df = pd.DataFrame()
    margin_df = pd.DataFrame()

    try:
        r = requests.get(
            "https://api.finmindtrade.com/api/v4/data",
            params={
                "dataset": "TaiwanStockInstitutionalInvestorsBuySell",
                "data_id": code,
                "start_date": start_date,
            },
            timeout=5,
        )
        if r.status_code == 200:
            payload = r.json()
            if payload.get("status") == 200 and payload.get("data"):
                raw = pd.DataFrame(payload["data"])
                raw["net_lots"] = ((raw["buy"] - raw["sell"]) / 1000.0).round(0)
                piv = raw.pivot_table(index="date", columns="name", values="net_lots", aggfunc="sum").fillna(0)
                out = pd.DataFrame(index=piv.index)
                out["外資"] = piv.get("Foreign_Investor", 0) + piv.get("Foreign_Dealer_Self", 0)
                out["投信"] = piv.get("Investment_Trust", 0)
                out["自營商"] = piv.get("Dealer_self", 0) + piv.get("Dealer_Hedging", 0)
                out["三大法人合計"] = out["外資"] + out["投信"] + out["自營商"]
                inst_df = out.tail(12)
    except Exception:
        pass

    if inst_df.empty:
        for back_days in range(0, 6):
            d_str = (datetime.now() - timedelta(days=back_days)).strftime("%Y%m%d")
            try:
                r = requests.get(
                    "https://www.twse.com.tw/rwd/zh/fund/T86",
                    params={"date": d_str, "selectType": "ALL", "response": "json"},
                    headers={"User-Agent": "Mozilla/5.0"},
                    timeout=4,
                )
                js = r.json()
                if js.get("stat") == "OK" and js.get("data"):
                    fields = js["fields"]
                    for row in js["data"]:
                        if str(row[0]).strip() == code:
                            def p_lots(idx):
                                try:
                                    return round(float(str(row[idx]).replace(",", "")) / 1000.0, 0)
                                except Exception:
                                    return 0.0
                            f_net = p_lots(4) + p_lots(7)
                            t_net = p_lots(10)
                            d_net = p_lots(12) + p_lots(13)
                            tot_net = p_lots(len(fields) - 1)
                            inst_df = pd.DataFrame(
                                [{"外資": f_net, "投信": t_net, "自營商": d_net, "三大法人合計": tot_net}],
                                index=[f"{d_str[:4]}-{d_str[4:6]}-{d_str[6:]}"],
                            )
                            break
                if not inst_df.empty:
                    break
            except Exception:
                continue

    try:
        r = requests.get(
            "https://api.finmindtrade.com/api/v4/data",
            params={
                "dataset": "TaiwanStockMarginPurchaseShortSale",
                "data_id": code,
                "start_date": start_date,
            },
            timeout=5,
        )
        if r.status_code == 200:
            payload = r.json()
            if payload.get("status") == 200 and payload.get("data"):
                m_raw = pd.DataFrame(payload["data"]).set_index("date")
                m_out = pd.DataFrame(index=m_raw.index)
                m_out["融資買進"] = m_raw["MarginPurchaseBuy"]
                m_out["融資賣出"] = m_raw["MarginPurchaseSell"]
                m_out["融資增減"] = m_raw["MarginPurchaseTodayBalance"] - m_raw["MarginPurchaseYesterdayBalance"]
                m_out["融資餘額"] = m_raw["MarginPurchaseTodayBalance"]
                m_out["融券增減"] = m_raw["ShortSaleTodayBalance"] - m_raw["ShortSaleYesterdayBalance"]
                m_out["融券餘額"] = m_raw["ShortSaleTodayBalance"]
                m_out["資券互抵"] = m_raw.get("OffsetLoanAndShort", 0)
                margin_df = m_out.tail(15)
    except Exception:
        pass

    return {"inst": inst_df, "margin": margin_df, "fut_oi": {}}


def estimate_stock_margin_maintenance(
    df_daily: pd.DataFrame,
    margin_df: pd.DataFrame,
    market: str,
    live_price: float,
) -> dict:
    margin_ratio = 0.60 if market == "tse" else 0.50
    ratio_label = "上市6成" if market == "tse" else "上櫃5成"

    price_by_date = {}
    for idx_dt, row in df_daily.iterrows():
        d_key = idx_dt.strftime("%Y-%m-%d")
        price_by_date[d_key] = float((row["High"] + row["Low"] + row["Close"]) / 3.0)

    if not margin_df.empty:
        latest_bal = float(margin_df["融資餘額"].iloc[-1])
        if latest_bal <= 0:
            return {
                "available": False,
                "ratio_pct": None,
                "est_cost": None,
                "call_price_120": None,
                "status_tag": "無融資餘額",
                "detail": "目前該股融資餘額為 0 張，無融資斷頭或追繳壓力。",
            }

        init_bal = float(margin_df["融資餘額"].iloc[0] - margin_df["融資增減"].iloc[0])
        if init_bal < 0:
            init_bal = 0.0
        init_cost = float(df_daily["Close"].tail(20).mean()) if len(df_daily) >= 5 else live_price
        loan_amt = init_bal * init_cost * margin_ratio
        cur_bal = init_bal

        for d_str, m_row in margin_df.iterrows():
            buy_lots = max(0.0, float(m_row.get("融資買進", 0)))
            today_bal = max(0.0, float(m_row.get("融資餘額", cur_bal)))
            day_p = price_by_date.get(str(d_str), live_price)

            loan_amt += buy_lots * day_p * margin_ratio
            denom_bal = cur_bal + buy_lots
            if denom_bal > 0:
                loan_amt = loan_amt * (today_bal / denom_bal)
            cur_bal = today_bal

        if cur_bal > 0 and loan_amt > 0:
            est_cost = loan_amt / (cur_bal * margin_ratio)
            maint_ratio = (live_price / (est_cost * margin_ratio)) * 100.0
            call_120 = round_tw_tick(est_cost * margin_ratio * 1.20)
            if maint_ratio < 120.0:
                status_tag = "🚨 跌破 120% 追繳線"
            elif maint_ratio < 138.0:
                status_tag = "⚠️ 逼近追繳警戒區"
            elif maint_ratio > 185.0:
                status_tag = "🔥 融資高檔獲利豐厚"
            else:
                status_tag = "✅ 融資水位安全"

            return {
                "available": True,
                "ratio_pct": round(maint_ratio, 2),
                "est_cost": round(est_cost, 2),
                "call_price_120": call_120,
                "margin_bal": int(cur_bal),
                "ratio_label": ratio_label,
                "status_tag": status_tag,
                "detail": (
                    f"推估融資維持率 **`{maint_ratio:.2f}%`**（{ratio_label}｜融資餘額 `{int(cur_bal):,}` 張，"
                    f"推估融資均價 `{est_cost:.2f}` 元，120% 追繳警戒價約 `{call_120:.2f}` 元）— **{status_tag}**"
                ),
            }

    est_cost = float(df_daily["Close"].tail(20).mean()) if len(df_daily) >= 5 else live_price
    maint_ratio = (live_price / (est_cost * margin_ratio)) * 100.0 if est_cost > 0 else 166.67
    call_120 = round_tw_tick(est_cost * margin_ratio * 1.20)
    status_tag = "✅ 參考水位安全" if maint_ratio >= 138.0 else "⚠️ 參考水位偏低"
    return {
        "available": True,
        "ratio_pct": round(maint_ratio, 2),
        "est_cost": round(est_cost, 2),
        "call_price_120": call_120,
        "margin_bal": 0,
        "ratio_label": ratio_label,
        "status_tag": status_tag,
        "detail": (
            f"參考融資維持率 **`{maint_ratio:.2f}%`**（以近20日均價 `{est_cost:.2f}` 元與{ratio_label}推算，"
            f"120% 追繳警戒價約 `{call_120:.2f}` 元）— **{status_tag}**"
        ),
    }


@st.cache_data(ttl=3600)
def fetch_tdcc_retail_ratio(code: str) -> dict:
    if is_futures_code(code):
        return {}
    try:
        r = requests.get(
            "https://openapi.tdcc.com.tw/v1/opendata/1-5",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=6,
        )
        if r.status_code == 200:
            rows = [x for x in r.json() if str(x.get("證券代號", "")).strip() == code]
            if rows:
                retail_pct = 0.0
                big_pct = 0.0
                data_date = rows[0].get("資料日期", "")
                for item in rows:
                    try:
                        lvl = int(item.get("持股分級", 0))
                        pct = float(item.get("占集保庫存數比例%", 0))
                        if 1 <= lvl <= 8:
                            retail_pct += pct
                        elif 14 <= lvl <= 15:
                            big_pct += pct
                    except Exception:
                        continue
                return {
                    "date": data_date,
                    "retail_pct": round(retail_pct, 2),
                    "big_pct": round(big_pct, 2),
                }
    except Exception:
        pass
    return {}


@st.cache_data(ttl=600)
def fetch_broker_branches(code: str, days_back: int = 1) -> dict:
    if is_futures_code(code):
        return {"ok": False, "buy_df": pd.DataFrame(), "sell_df": pd.DataFrame(), "summary": {}}

    end_dt = datetime.now()
    if days_back <= 1:
        urls = [
            f"https://fubon-ebrokerdj.fbs.com.tw/z/zc/zco/zco.djhtm?a={code}",
            f"https://djinfo.cathaysec.com.tw/z/zc/zco/zco.djhtm?a={code}",
            f"http://5850web.moneydj.com/z/zc/zco/zco.djhtm?a={code}",
        ]
    else:
        cal_days = int(days_back * 1.55) + 2
        start_str = (end_dt - timedelta(days=cal_days)).strftime("%Y-%m-%d")
        end_str = end_dt.strftime("%Y-%m-%d")
        urls = [
            f"https://fubon-ebrokerdj.fbs.com.tw/z/zc/zco/zco.djhtm?a={code}&e={start_str}&f={end_str}",
            f"https://djinfo.cathaysec.com.tw/z/zc/zco/zco.djhtm?a={code}&e={start_str}&f={end_str}",
            f"http://5850web.moneydj.com/z/zc/zco/zco.djhtm?a={code}&e={start_str}&f={end_str}",
        ]

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept-Language": "zh-TW,zh;q=0.9",
    }

    def parse_int(s: str) -> int:
        try:
            return int(float(str(s).replace(",", "").strip()))
        except Exception:
            return 0

    for url in urls:
        try:
            r = requests.get(url, headers=headers, timeout=6)
            if r.status_code != 200 or not r.content:
                continue
            html_text = r.content.decode("cp950", errors="ignore")
            if "買超券商" not in html_text:
                html_text = r.content.decode("utf-8", errors="ignore")
            if "買超券商" not in html_text:
                continue

            parser = SimpleHTMLTableParser()
            parser.feed(html_text)

            date_label = ""
            for row in parser.rows:
                joined = " ".join(row)
                m = re.search(r"資料日期[：:]\s*([0-9/~ -]+)", joined)
                if m:
                    date_label = m.group(1).strip()
                    break

            header_idx = -1
            for idx, row in enumerate(parser.rows):
                if len(row) >= 10 and "買超券商" in row[0] and "賣超券商" in row[5]:
                    header_idx = idx
                    break

            if header_idx == -1:
                continue

            buy_rows = []
            sell_rows = []
            summary_info = {
                "total_buy_net": 0,
                "avg_buy_cost": "-",
                "total_sell_net": 0,
                "avg_sell_cost": "-",
            }

            for row in parser.rows[header_idx + 1 :]:
                joined = " ".join(row)
                if "合計買超張數" in joined:
                    nums = re.findall(r"[\d,]+", joined)
                    if nums:
                        summary_info["total_buy_net"] = parse_int(nums[0])
                    if len(nums) >= 2:
                        summary_info["total_sell_net"] = parse_int(nums[1])
                    continue
                if "平均買超成本" in joined:
                    costs = re.findall(r"[\d.]+", joined)
                    if costs:
                        summary_info["avg_buy_cost"] = costs[0]
                    if len(costs) >= 2:
                        summary_info["avg_sell_cost"] = costs[1]
                    continue

                if len(row) >= 10:
                    b_name = row[0].strip()
                    if b_name and b_name not in ("買超券商", "合計買超張數", "平均買超成本") and not b_name.startswith("查無"):
                        b_net = parse_int(row[3])
                        if b_net > 0 or parse_int(row[1]) > 0:
                            buy_rows.append(
                                {
                                    "排名": f"#{len(buy_rows)+1}",
                                    "買超券商分點": b_name,
                                    "買進(張)": parse_int(row[1]),
                                    "賣出(張)": parse_int(row[2]),
                                    "買超(張)": b_net,
                                    "佔成交比重": row[4].strip(),
                                }
                            )
                    s_name = row[5].strip()
                    if s_name and s_name not in ("賣超券商", "合計賣超張數", "平均賣超成本") and not s_name.startswith("查無"):
                        s_net = parse_int(row[8])
                        if s_net > 0 or parse_int(row[7]) > 0:
                            sell_rows.append(
                                {
                                    "排名": f"#{len(sell_rows)+1}",
                                    "賣超券商分點": s_name,
                                    "買進(張)": parse_int(row[6]),
                                    "賣出(張)": parse_int(row[7]),
                                    "賣超(張)": s_net,
                                    "佔成交比重": row[9].strip(),
                                }
                            )

            if buy_rows or sell_rows:
                buy_df = pd.DataFrame(buy_rows[:15])
                sell_df = pd.DataFrame(sell_rows[:15])
                if summary_info["total_buy_net"] == 0 and not buy_df.empty:
                    summary_info["total_buy_net"] = int(buy_df["買超(張)"].sum())
                if summary_info["total_sell_net"] == 0 and not sell_df.empty:
                    summary_info["total_sell_net"] = int(sell_df["賣超(張)"].sum())

                return {
                    "ok": True,
                    "date_label": date_label,
                    "buy_df": buy_df,
                    "sell_df": sell_df,
                    "summary": summary_info,
                }
        except Exception:
            continue

    return {"ok": False, "buy_df": pd.DataFrame(), "sell_df": pd.DataFrame(), "summary": {}}


def format_broker_table_with_retail_tag(df: pd.DataFrame, broker_col: str):
    """若券商分點排行出現「國泰-敦南 / 國泰敦南」，加上 (散戶分點) 並以紅色粗體字顯示"""
    if df is None or df.empty or broker_col not in df.columns:
        return df

    df_disp = df.copy()

    def tag_name(val):
        s = str(val)
        if "國泰" in s and "敦南" in s and "(散戶分點)" not in s:
            return f"{s} (散戶分點)"
        return s

    df_disp[broker_col] = df_disp[broker_col].apply(tag_name)

    def highlight_cathay_dunnan(val):
        s = str(val)
        if "國泰" in s and "敦南" in s:
            return "color: #FF4B4B; font-weight: bold;"
        return ""

    styler = df_disp.style
    if hasattr(styler, "map"):
        return styler.map(highlight_cathay_dunnan, subset=[broker_col])
    return styler.applymap(highlight_cathay_dunnan, subset=[broker_col])


def classify_broker_forces(buy_df: pd.DataFrame, sell_df: pd.DataFrame) -> dict:
    foreign_kw = ("摩根", "高盛", "瑞銀", "美林", "花旗", "匯豐", "野村", "麥格理", "法興", "大和", "里昂", "德意志", "巴克萊")
    gov_kw = ("臺銀", "台銀", "合庫", "土銀", "一銀", "第一金", "華南", "彰銀", "兆豐", "臺企銀", "台企銀")
    hot_kw = ("凱基-台北", "凱基-市政", "富邦-建國", "元大-土城", "統一-城中", "群益金鼎-大安", "永豐金-敦南", "國票-敦北")

    def sum_by_kw(df: pd.DataFrame, name_col: str, val_col: str, kws: tuple) -> int:
        if df.empty:
            return 0
        mask = df[name_col].apply(lambda x: any(k in str(x) for k in kws))
        return int(df.loc[mask, val_col].sum())

    f_buy = sum_by_kw(buy_df, "買超券商分點", "買超(張)", foreign_kw)
    f_sell = sum_by_kw(sell_df, "賣超券商分點", "賣超(張)", foreign_kw)
    g_buy = sum_by_kw(buy_df, "買超券商分點", "買超(張)", gov_kw)
    g_sell = sum_by_kw(sell_df, "賣超券商分點", "賣超(張)", gov_kw)
    h_buy = sum_by_kw(buy_df, "買超券商分點", "買超(張)", hot_kw)
    h_sell = sum_by_kw(sell_df, "賣超券商分點", "賣超(張)", hot_kw)

    return {
        "foreign_net": f_buy - f_sell,
        "gov_net": g_buy - g_sell,
        "hot_net": h_buy - h_sell,
    }


# ==========================================
# 2. 技術指標與跳空缺口偵測模組
# ==========================================
def add_daily_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for ma in [5, 10, 20, 60]:
        df[f"MA{ma}"] = df["Close"].rolling(ma).mean()

    low_9 = df["Low"].rolling(9).min()
    high_9 = df["High"].rolling(9).max()
    denom = (high_9 - low_9).replace(0, np.nan)
    rsv = ((df["Close"] - low_9) / denom * 100).fillna(50)

    k_list, d_list = [], []
    k_val, d_val = 50.0, 50.0
    for r in rsv:
        k_val = (2 / 3) * k_val + (1 / 3) * r
        d_val = (2 / 3) * d_val + (1 / 3) * k_val
        k_list.append(k_val)
        d_list.append(d_val)
    df["K"] = k_list
    df["D"] = d_list

    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["DIF"] = ema12 - ema26
    df["DEA"] = df["DIF"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["DIF"] - df["DEA"]

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    df["RSI14"] = (100 - (100 / (1 + gain / loss))).fillna(50)

    prev_c = df["Close"].shift(1)
    tr = pd.concat(
        [df["High"] - df["Low"], (df["High"] - prev_c).abs(), (df["Low"] - prev_c).abs()],
        axis=1,
    ).max(axis=1)
    df["ATR14"] = tr.rolling(14).mean()
    df["Vol_MA5"] = df["Volume"].rolling(5).mean()
    return df


def detect_price_gaps(df_plot: pd.DataFrame, is_futures: bool = False) -> list:
    gaps = []
    n = len(df_plot)
    if n < 2:
        return gaps

    dates = df_plot.index.strftime("%Y-%m-%d").tolist()
    highs = df_plot["High"].values
    lows = df_plot["Low"].values

    for i in range(1, n):
        tick = get_tw_tick_size(lows[i], is_futures=is_futures)
        min_gap = 15.0 if is_futures else tick * 0.5
        if lows[i] > highs[i - 1] + min_gap:
            gap_low = round(float(highs[i - 1]), 2)
            gap_high = round(float(lows[i]), 2)
            min_after = float(np.min(lows[i + 1 :])) if i + 1 < n else gap_high
            gaps.append(
                {
                    "type": "bull",
                    "date": dates[i],
                    "low": gap_low,
                    "high": gap_high,
                    "filled": min_after <= gap_low,
                }
            )
        elif highs[i] < lows[i - 1] - min_gap:
            gap_low = round(float(highs[i]), 2)
            gap_high = round(float(lows[i - 1]), 2)
            max_after = float(np.max(highs[i + 1 :])) if i + 1 < n else gap_low
            gaps.append(
                {
                    "type": "bear",
                    "date": dates[i],
                    "low": gap_low,
                    "high": gap_high,
                    "filled": max_after >= gap_high,
                }
            )
    return gaps


def analyze_daily_signals(df: pd.DataFrame, gaps: list, live_price: float = None, is_futures: bool = False) -> list:
    alerts = []
    unit_str = "點" if is_futures else "元"
    if len(df) < 60:
        return [("info", "歷史資料不足 60 日，部分長週期指標略過")]

    curr = df.iloc[-1]
    prev = df.iloc[-2]
    price = live_price if live_price else curr["Close"]

    mas = {"5日線": curr["MA5"], "10日線": curr["MA10"], "20日線(月線)": curr["MA20"], "60日線(季線)": curr["MA60"]}
    below_mas = [name for name, val in mas.items() if pd.notna(val) and price < val]
    above_mas = [name for name, val in mas.items() if pd.notna(val) and price > val]

    if len(below_mas) >= 3:
        alerts.append(("bear", f"🚨 跌破多條均線：現價 ({price:.2f}) 低於 {', '.join(below_mas)}，短中期偏弱"))
    elif len(above_mas) == 4:
        alerts.append(("bull", f"🔥 站上所有均線：現價 ({price:.2f}) 位於 5/10/20/60 日線之上，多頭強勢"))

    if curr["MA5"] > curr["MA10"] > curr["MA20"]:
        alerts.append(("bull", "📈 短中期均線呈「多頭排列」(MA5 > MA10 > MA20)"))
    elif curr["MA5"] < curr["MA10"] < curr["MA20"]:
        alerts.append(("bear", "📉 短中期均線呈「空頭排列」(MA5 < MA10 < MA20)"))

    if prev["Close"] >= prev["MA20"] and price < curr["MA20"]:
        alerts.append(("bear", f"⚠️ 關鍵破線：剛跌破 20 日月線 ({curr['MA20']:.2f})"))
    elif prev["Close"] <= prev["MA20"] and price > curr["MA20"]:
        alerts.append(("bull", f"✅ 關鍵轉強：剛站上 20 日月線 ({curr['MA20']:.2f})"))

    unfilled_gaps = [g for g in gaps if not g["filled"]]
    for g in reversed(unfilled_gaps[-3:]):
        if g["type"] == "bear":
            alerts.append(("bear", f"🕳️ 未回補空方缺口 ({g['date']})：{g['low']:.2f} ~ {g['high']:.2f} {unit_str}（上方壓力區）"))
        else:
            alerts.append(("bull", f"🕳️ 未回補多方缺口 ({g['date']})：{g['low']:.2f} ~ {g['high']:.2f} {unit_str}（下方支撐區）"))

    if prev["K"] <= prev["D"] and curr["K"] > curr["D"]:
        tag = "低檔" if curr["K"] < 30 else ("高檔" if curr["K"] > 70 else "中段")
        alerts.append(("bull", f"✨ KD 黃金交叉（{tag}）：K({curr['K']:.1f}) 突破 D({curr['D']:.1f})"))
    elif prev["K"] >= prev["D"] and curr["K"] < curr["D"]:
        tag = "高檔" if curr["K"] > 70 else ("低檔" if curr["K"] < 30 else "中段")
        alerts.append(("bear", f"🔻 KD 死亡交叉（{tag}）：K({curr['K']:.1f}) 跌破 D({curr['D']:.1f})"))

    if prev["MACD_Hist"] <= 0 and curr["MACD_Hist"] > 0:
        alerts.append(("bull", "🚀 MACD 柱狀體由綠翻紅，多方動能轉強"))
    elif prev["MACD_Hist"] >= 0 and curr["MACD_Hist"] < 0:
        alerts.append(("bear", "🧊 MACD 柱狀體由紅翻綠，空方動能增強"))

    if pd.notna(curr["Vol_MA5"]) and curr["Vol_MA5"] > 0 and curr["Volume"] > curr["Vol_MA5"] * 1.8:
        ratio = curr["Volume"] / curr["Vol_MA5"]
        direction = "爆量上攻" if curr["Close"] >= curr["Open"] else "爆量收黑"
        kind = "bull" if curr["Close"] >= curr["Open"] else "bear"
        alerts.append((kind, f"📊 {direction}：成交量為 5 日均量的 {ratio:.1f} 倍"))

    if not alerts:
        alerts.append(("info", "目前日線各指標處於中性區間，無極端突破或轉折訊號。"))
    return alerts


# ==========================================
# 2B. 盤後籌碼綜合分析與 5日/10日/20日/30日/3個月目標價推論引擎
# ==========================================
def build_post_market_forecast(
    df_daily: pd.DataFrame,
    chips: dict,
    tdcc_info: dict,
    broker_data: dict,
    gaps: list,
    live_price: float,
    is_futures: bool = False,
) -> dict:
    curr = df_daily.iloc[-1]
    atr14 = float(curr["ATR14"]) if pd.notna(curr.get("ATR14")) and curr["ATR14"] > 0 else live_price * 0.015

    inst_df = chips.get("inst", pd.DataFrame())
    margin_df = chips.get("margin", pd.DataFrame())
    fut_oi = chips.get("fut_oi", {})

    inst_score = 0
    inst_5d_net = 0.0
    inst_1d_net = 0.0
    inst_summary_txt = "暫無當日三大法人公開資料（盤後約 16:30~20:00 陸續更新）"

    if is_futures:
        if fut_oi:
            f_oi = fut_oi.get("外資", 0)
            t_oi = fut_oi.get("投信", 0)
            d_oi = fut_oi.get("自營商", 0)
            tot_oi = fut_oi.get("三大法人合計", 0)
            inst_1d_net = float(tot_oi)
            inst_5d_net = float(f_oi)
            if f_oi > 3000:
                inst_score = 26
            elif f_oi > 0:
                inst_score = 12
            elif f_oi < -15000:
                inst_score = -26
            elif f_oi < 0:
                inst_score = -12
            inst_summary_txt = (
                f"期貨三大法人未平倉淨額（{fut_oi.get('date', '最新')}）：外資 **`{f_oi:+,}` 口**、"
                f"投信 **`{t_oi:+,}` 口**、自營商 **`{d_oi:+,}` 口**（合計 `{tot_oi:+,}` 口）"
            )
        else:
            inst_summary_txt = "暫無期貨三大法人未平倉資料（可於盤後 16:30 後刷新）"
    elif not inst_df.empty:
        inst_1d_net = float(inst_df["三大法人合計"].iloc[-1])
        inst_5d_net = float(inst_df["三大法人合計"].tail(5).sum())
        f_5d = float(inst_df["外資"].tail(5).sum())
        t_5d = float(inst_df["投信"].tail(5).sum())
        if inst_5d_net > 0 and inst_1d_net > 0:
            inst_score = 28
            inst_summary_txt = f"法人連續買超（今日 {inst_1d_net:+,.0f} 張｜近5日累計 {inst_5d_net:+,.0f} 張，外資 {f_5d:+,.0f}、投信 {t_5d:+,.0f}）"
        elif inst_5d_net > 0:
            inst_score = 12
            inst_summary_txt = f"近5日法人累計偏多 ({inst_5d_net:+,.0f} 張)，但今日短線調節 ({inst_1d_net:+,.0f} 張)"
        elif inst_5d_net < 0 and inst_1d_net < 0:
            inst_score = -28
            inst_summary_txt = f"法人連續賣超（今日 {inst_1d_net:+,.0f} 張｜近5日累計 {inst_5d_net:+,.0f} 張，外資 {f_5d:+,.0f}、投信 {t_5d:+,.0f}）"
        else:
            inst_score = -10
            inst_summary_txt = f"近5日法人累計偏空 ({inst_5d_net:+,.0f} 張)，今日小幅回補 ({inst_1d_net:+,.0f} 張)"

    retail_score = 0
    margin_1d = 0.0
    margin_5d = 0.0
    retail_status = "期貨籌碼中性" if is_futures else "散戶觀望中性"
    retail_detail = "期貨採保證金多空雙向交易，無融資融券餘額。" if is_futures else "尚無最新融資融券明細"
    if not is_futures and not margin_df.empty:
        margin_1d = float(margin_df["融資增減"].iloc[-1])
        margin_5d = float(margin_df["融資增減"].tail(5).sum())
        short_1d = float(margin_df["融券增減"].iloc[-1])
        if margin_5d > 0 and inst_5d_net < 0:
            retail_score = -22
            retail_status = "⚠️ 散戶逆勢接刀（融資增＋法人賣）"
            retail_detail = f"今日融資 {margin_1d:+,.0f} 張（近5日 {margin_5d:+,.0f} 張），法人倒貨、散戶融資承接，籌碼趨於凌亂。"
        elif margin_5d < 0 and inst_5d_net > 0:
            retail_score = 22
            retail_status = "🔥 籌碼由散戶流向大戶（融資減＋法人買）"
            retail_detail = f"今日融資 {margin_1d:+,.0f} 張（近5日 {margin_5d:+,.0f} 張），散戶退場、法人低接，籌碼高度安定。"
        elif margin_5d > 0 and inst_5d_net >= 0:
            retail_score = 8
            retail_status = "📈 資券與法人同步偏多"
            retail_detail = f"今日融資 {margin_1d:+,.0f} 張、融券 {short_1d:+,.0f} 張，市場買氣熱絡，留意乖離過大。"
        else:
            retail_score = -8
            retail_status = "📉 融資退場、買盤保守"
            retail_detail = f"今日融資 {margin_1d:+,.0f} 張（近5日 {margin_5d:+,.0f} 張），短線追價意願不高。"

    if tdcc_info:
        retail_detail += f"（集保最新 {tdcc_info['date']}：50張以下散戶佔 **{tdcc_info['retail_pct']}%**｜800張以上大戶佔 **{tdcc_info['big_pct']}%**）"

    vol_lots = max(1.0, float(curr["Volume"]) / 1000.0)
    if broker_data and broker_data.get("ok"):
        b_sum = broker_data["summary"]
        top15_buy_net = b_sum.get("total_buy_net", 0)
        top15_sell_net = b_sum.get("total_sell_net", 0)
        main_net_lots = top15_buy_net - top15_sell_net
        conc_pct = round(max(-60.0, min(60.0, (main_net_lots / vol_lots) * 100)), 2)

        top_buyer = broker_data["buy_df"].iloc[0]["買超券商分點"] if not broker_data["buy_df"].empty else "-"
        top_buyer_vol = int(broker_data["buy_df"].iloc[0]["買超(張)"]) if not broker_data["buy_df"].empty else 0
        top_seller = broker_data["sell_df"].iloc[0]["賣超券商分點"] if not broker_data["sell_df"].empty else "-"
        top_seller_vol = int(broker_data["sell_df"].iloc[0]["賣超(張)"]) if not broker_data["sell_df"].empty else 0

        forces = classify_broker_forces(broker_data["buy_df"], broker_data["sell_df"])
        broker_verdict = (
            f"前15大分點淨差額 **{main_net_lots:+,} 張**（主力集中度 **{conc_pct:+.2f}%**）｜"
            f"買超第一：**{top_buyer}** (`+{top_buyer_vol:,}` 張) vs 賣超第一：**{top_seller}** (`-{top_seller_vol:,}` 張)"
        )
        broker_note = (
            f"前15大買超合計 `{top15_buy_net:,}` 張（均價 `{b_sum.get('avg_buy_cost', '-')}` 元），"
            f"前15大賣超合計 `{top15_sell_net:,}` 張（均價 `{b_sum.get('avg_sell_cost', '-')}` 元）。"
            f"分點屬性淨額：外資分點 `{forces['foreign_net']:+,}` 張、隔日沖主力分點 `{forces['hot_net']:+,}` 張、官股行庫分點 `{forces['gov_net']:+,}` 張。"
        )
    else:
        vol_5d_lots = max(1.0, float(df_daily["Volume"].tail(5).sum()) / 1000.0)
        main_net_lots = int(inst_5d_net - margin_5d)
        conc_pct = round(max(-50.0, min(50.0, (main_net_lots / vol_5d_lots) * 100)), 2)
        broker_verdict = f"期貨法人未平倉淨額 **{main_net_lots:+,} 口**" if is_futures else f"主力籌碼推估淨差額 **{main_net_lots:+,} 張**（集中度 **{conc_pct:+.2f}%**）"
        broker_note = "台指期走勢主要受外資期貨未平倉水位、美股費半／那斯達克夜盤連動影響。" if is_futures else "目前未能連上分點日報表伺服器，暫以法人與融資差額推估主力集中度。"

    tech_score = 0
    if pd.notna(curr["MA20"]):
        tech_score += 15 if live_price > curr["MA20"] else -15
    if pd.notna(curr["MA60"]):
        tech_score += 10 if live_price > curr["MA60"] else -10
    if curr["MACD_Hist"] > 0:
        tech_score += 8
    else:
        tech_score -= 8
    if curr["K"] > curr["D"]:
        tech_score += 7
    else:
        tech_score -= 7

    total_bias = max(-100, min(100, inst_score + retail_score + tech_score))

    if total_bias >= 30:
        direction_title = "📈 方向推論：多頭趨勢明確（技術與籌碼雙重偏多）"
        direction_color = "bull"
    elif total_bias >= 10:
        direction_title = "🌤️ 方向推論：震盪盤堅偏多（逢回支撐有守）"
        direction_color = "bull"
    elif total_bias <= -30:
        direction_title = "📉 方向推論：空頭修正格局（法人調節＋均線反壓）"
        direction_color = "bear"
    elif total_bias <= -10:
        direction_title = "🌧️ 方向推論：弱勢整理偏空（反彈遇壓宜保守）"
        direction_color = "bear"
    else:
        direction_title = "⚖️ 方向推論：多空均衡箱型整理（等待突破表態）"
        direction_color = "info"

    ma20_slope = 0.0
    if len(df_daily) >= 25 and pd.notna(df_daily["MA20"].iloc[-1]) and pd.notna(df_daily["MA20"].iloc[-6]):
        ma20_slope = float(df_daily["MA20"].iloc[-1] - df_daily["MA20"].iloc[-6]) / 5.0

    bias_drift_per_day = (total_bias / 100.0) * (atr14 * 0.14) + ma20_slope * 0.35

    unfilled_bear_gaps = sorted([g["low"] for g in gaps if not g["filled"] and g["type"] == "bear" and g["low"] > live_price])
    unfilled_bull_gaps = sorted([g["high"] for g in gaps if not g["filled"] and g["type"] == "bull" and g["high"] < live_price], reverse=True)

    horizons = [
        ("5 日（1週短線）", 5, "短線動能與 5日/10日均線乖離收斂"),
        ("10 日（2週波段）", 10, "雙週波段慣性與籌碼連續性推演"),
        ("20 日（1個月月線）", 20, "月線趨勢斜率與未回補缺口壓力/支撐"),
        ("30 日（1.5個月）", 30, "中期波段通道與法人波段目標推估"),
        ("3 個月（60日季線）", 60, "季線大趨勢動能與波動率擴張區間"),
    ]

    forecast_rows = []
    for label, days, basis_desc in horizons:
        sqrt_t = np.sqrt(days)
        tick_min = get_tw_tick_size(live_price, is_futures=is_futures)
        base_target = round_tw_tick(max(tick_min, live_price + bias_drift_per_day * days * 0.65), is_futures=is_futures)
        bull_target = round_tw_tick(
            max(base_target + tick_min, live_price + max(0, bias_drift_per_day * days * 0.5) + atr14 * sqrt_t * 0.85),
            is_futures=is_futures,
        )
        bear_target = round_tw_tick(
            max(tick_min, live_price + min(0, bias_drift_per_day * days * 0.5) - atr14 * sqrt_t * 0.85),
            is_futures=is_futures,
        )

        extra_note = basis_desc
        if unfilled_bear_gaps and bull_target >= unfilled_bear_gaps[0]:
            extra_note += f"（留意上方空方缺口 {unfilled_bear_gaps[0]:.0f} 壓力）"
        elif unfilled_bull_gaps and bear_target <= unfilled_bull_gaps[0]:
            extra_note += f"（下方多方缺口 {unfilled_bull_gaps[0]:.0f} 具支撐）"

        chg_pct = ((base_target - live_price) / live_price * 100) if live_price > 0 else 0.0
        forecast_rows.append(
            {
                "推論週期": label,
                "交易日數": days,
                "目前現價": round(live_price, 2),
                "基準推論目標價": base_target,
                "預估漲跌幅": f"{chg_pct:+.2f}%",
                "樂觀多頭目標價": bull_target,
                "保守防守支撐價": bear_target,
                "推論技術與籌碼依據": extra_note,
            }
        )

    return {
        "total_bias": total_bias,
        "direction_title": direction_title,
        "direction_color": direction_color,
        "inst_summary_txt": inst_summary_txt,
        "inst_1d_net": inst_1d_net,
        "inst_5d_net": inst_5d_net,
        "retail_status": retail_status,
        "retail_detail": retail_detail,
        "margin_1d": margin_1d,
        "margin_5d": margin_5d,
        "broker_verdict": broker_verdict,
        "broker_note": broker_note,
        "main_net_lots": main_net_lots,
        "conc_pct": conc_pct,
        "forecast_df": pd.DataFrame(forecast_rows),
    }


# ==========================================
# 3. 當沖輔助指標與五檔賺錢點／停損停利引擎
# ==========================================
def add_intraday_indicators(df_5m: pd.DataFrame) -> pd.DataFrame:
    df = df_5m.copy()
    df["EMA9"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["EMA21"] = df["Close"].ewm(span=21, adjust=False).mean()

    df["BB_Mid"] = df["Close"].rolling(20).mean()
    std = df["Close"].rolling(20).std()
    df["BB_Up"] = df["BB_Mid"] + 2 * std
    df["BB_Low"] = df["BB_Mid"] - 2 * std

    low_9 = df["Low"].rolling(9).min()
    high_9 = df["High"].rolling(9).max()
    rsv = ((df["Close"] - low_9) / (high_9 - low_9).replace(0, np.nan) * 100).fillna(50)
    k_val, d_val = 50.0, 50.0
    ks, ds = [], []
    for r in rsv:
        k_val = (2 / 3) * k_val + (1 / 3) * r
        d_val = (2 / 3) * d_val + (1 / 3) * k_val
        ks.append(k_val)
        ds.append(d_val)
    df["K"] = ks
    df["D"] = ds

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    df["RSI"] = (100 - (100 / (1 + gain / loss))).fillna(50)

    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD_Hist"] = (ema12 - ema26) - (ema12 - ema26).ewm(span=9, adjust=False).mean()

    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["ATR"] = tr.rolling(14).mean()

    df["Date"] = df.index.date
    df["Typical"] = (df["High"] + df["Low"] + df["Close"]) / 3
    df["TP_Vol"] = df["Typical"] * df["Volume"]
    df["VWAP"] = df.groupby("Date")["TP_Vol"].cumsum() / df.groupby("Date")["Volume"].cumsum().replace(0, np.nan)
    df["VWAP"] = df["VWAP"].ffill()

    return df


def compute_cdp(df_daily: pd.DataFrame, latest_intraday_date, is_futures: bool = False) -> dict:
    if df_daily is None or len(df_daily) < 2:
        return {}
    if df_daily.index[-1].date() == latest_intraday_date:
        prev_day = df_daily.iloc[-2]
    else:
        prev_day = df_daily.iloc[-1]

    H, L, C = float(prev_day["High"]), float(prev_day["Low"]), float(prev_day["Close"])
    cdp = (H + L + 2 * C) / 4
    return {
        "AH": round_tw_tick(cdp + (H - L), is_futures=is_futures),
        "NH": round_tw_tick(2 * cdp - L, is_futures=is_futures),
        "CDP": round_tw_tick(cdp, is_futures=is_futures),
        "NL": round_tw_tick(2 * cdp - H, is_futures=is_futures),
        "AL": round_tw_tick(cdp - (H - L), is_futures=is_futures),
    }


def evaluate_daytrade_strategy(
    df_5m: pd.DataFrame, cdp: dict, rt_info: dict, current_price: float, is_futures: bool = False
) -> dict:
    curr = df_5m.iloc[-1]
    prev = df_5m.iloc[-2] if len(df_5m) > 1 else curr
    vwap = round_tw_tick(float(curr["VWAP"]), is_futures=is_futures) if pd.notna(curr["VWAP"]) else current_price
    ema9 = round_tw_tick(float(curr["EMA9"]), is_futures=is_futures) if pd.notna(curr["EMA9"]) else current_price
    atr = float(curr["ATR"]) if pd.notna(curr["ATR"]) and curr["ATR"] > 0 else (35.0 if is_futures else current_price * 0.005)
    tick = get_tw_tick_size(current_price, is_futures=is_futures)

    today_low = rt_info.get("low") or float(df_5m[df_5m.index.date == df_5m.index.date[-1]]["Low"].min())
    today_high = rt_info.get("high") or float(df_5m[df_5m.index.date == df_5m.index.date[-1]]["High"].max())

    bids = rt_info.get("bids", [])
    asks = rt_info.get("asks", [])
    ask1 = float(asks[0][0]) if asks else current_price
    bid1 = float(bids[0][0]) if bids else current_price

    score = 0
    reasons = []

    if current_price > vwap * (1.0004 if is_futures else 1.001):
        score += 25
        reasons.append(f"🟢 **VWAP 多方優勢**：現價 ({current_price:.2f}) 站上當日均價線 ({vwap:.2f})，今日買方平均獲利 (+25)")
    elif current_price < vwap * (0.9996 if is_futures else 0.999):
        score -= 25
        reasons.append(f"🔴 **VWAP 空方壓制**：現價 ({current_price:.2f}) 跌破當日均價線 ({vwap:.2f})，上方套牢賣壓重 (-25)")
    else:
        reasons.append(f"⚪ **VWAP 均價貼近**：現價貼近均價線 ({vwap:.2f})，等待方向突破 (0)")

    if curr["EMA9"] > curr["EMA21"]:
        score += 20
        reasons.append(f"🟢 **5分K 均線多頭**：EMA9 ({curr['EMA9']:.2f}) > EMA21 ({curr['EMA21']:.2f}) (+20)")
    else:
        score -= 20
        reasons.append(f"🔴 **5分K 均線空頭**：EMA9 ({curr['EMA9']:.2f}) < EMA21 ({curr['EMA21']:.2f}) (-20)")

    if curr["MACD_Hist"] > 0 and curr["MACD_Hist"] >= prev["MACD_Hist"]:
        score += 15
        reasons.append("🟢 **5分K MACD 紅柱擴大**：短線買盤動能加速 (+15)")
    elif curr["MACD_Hist"] < 0 and curr["MACD_Hist"] <= prev["MACD_Hist"]:
        score -= 15
        reasons.append("🔴 **5分K MACD 綠柱擴大**：短線賣壓動能加速 (-15)")
    else:
        reasons.append("⚪ **5分K MACD 動能收斂**：短線動能放緩 (0)")

    if curr["K"] > curr["D"] and 50 < curr["RSI"] < 78:
        score += 15
        reasons.append(f"🟢 **短線動能偏多**：5分K KD 金叉且 RSI={curr['RSI']:.1f} (+15)")
    elif curr["K"] < curr["D"] and 22 < curr["RSI"] < 50:
        score -= 15
        reasons.append(f"🔴 **短線動能偏空**：5分K KD 死叉且 RSI={curr['RSI']:.1f} (-15)")
    elif curr["RSI"] >= 78:
        score -= 10
        reasons.append(f"⚠️ **短線過熱警示**：RSI={curr['RSI']:.1f}，勿盲目追高 (-10)")
    elif curr["RSI"] <= 22:
        score += 10
        reasons.append(f"⚠️ **短線超賣警示**：RSI={curr['RSI']:.1f}，慎防急彈軋空 (+10)")

    if cdp:
        if current_price >= cdp["AH"]:
            score += 10
            reasons.append(f"🚀 **突破 CDP 最高值 AH ({cdp['AH']:.2f})**：強勢追價區 (+10)")
        elif current_price <= cdp["AL"]:
            score -= 10
            reasons.append(f"💥 **跌破 CDP 最低值 AL ({cdp['AL']:.2f})**：弱勢殺盤區 (-10)")
        elif current_price > cdp["CDP"]:
            score += 5
            reasons.append(f"🟢 **位於 CDP 中軸 ({cdp['CDP']:.2f}) 之上**：區間偏多 (+5)")
        else:
            score -= 5
            reasons.append(f"🔴 **位於 CDP 中軸 ({cdp['CDP']:.2f}) 之下**：區間偏空 (-5)")

    bid_vol = sum(v for _, v in bids)
    ask_vol = sum(v for _, v in asks)
    unit_w = "口" if is_futures else "張"
    if bid_vol + ask_vol > 0:
        ratio = bid_vol / (bid_vol + ask_vol)
        if ratio >= 0.62:
            score += 10
            reasons.append(f"🟢 **五檔委買強勁**：委買 {bid_vol} {unit_w} vs 委賣 {ask_vol} {unit_w}（買盤 {ratio*100:.0f}%）(+10)")
        elif ratio <= 0.38:
            score -= 10
            reasons.append(f"🔴 **五檔委賣沉重**：委買 {bid_vol} {unit_w} vs 委賣 {ask_vol} {unit_w}（賣盤 {(1-ratio)*100:.0f}%）(-10)")
        else:
            reasons.append(f"⚪ **五檔掛單均衡**：委買 {bid_vol} {unit_w} vs 委賣 {ask_vol} {unit_w} (0)")

    if is_futures:
        risk_unit = max(round_tw_tick(atr * 1.4, is_futures=True), 35.0)
        reward_unit = max(round_tw_tick(atr * 2.3, is_futures=True), 55.0)
    else:
        min_fee_cover = 0.06 if current_price < 15 else 0.0
        risk_unit = max(round_tw_tick(atr * 1.6), round_tw_tick(current_price * 0.008), tick * 4)
        reward_unit = max(round_tw_tick(atr * 2.6), round_tw_tick(risk_unit * 1.6), round_tw_tick(min_fee_cover))

    short_now_entry = round_tw_tick(bid1, is_futures=is_futures)
    short_profit_3tick = add_tw_ticks(short_now_entry, -3, is_futures=is_futures)

    vwap_sl_candidate = round_tw_tick(vwap + tick * 2, is_futures=is_futures) if vwap > short_now_entry else 0
    if vwap_sl_candidate > short_now_entry and (vwap_sl_candidate - short_now_entry) <= current_price * 0.015:
        short_now_sl = vwap_sl_candidate
        short_sl_reason = f"站回當日均價線 VWAP ({vwap:.2f}) 之上即認賠出場"
    else:
        short_now_sl = round_tw_tick(short_now_entry + risk_unit, is_futures=is_futures)
        short_sl_reason = "依 5分K 波動率設防守停損，控制單筆風險"

    if cdp and cdp["NL"] < short_now_entry - reward_unit * 0.85:
        short_now_tp = round_tw_tick(cdp["NL"], is_futures=is_futures)
        short_tp_reason = f"回測 CDP 短線支撐位 NL ({cdp['NL']:.2f}) 獲利了結"
    else:
        short_now_tp = round_tw_tick(max(tick, short_now_entry - reward_unit), is_futures=is_futures)
        short_tp_reason = f"達 1.6 倍風險報酬目標（或觀察今日低點 {today_low:.2f} 破底續抱）"

    bounce_target = round_tw_tick(max(ema9, (current_price + vwap) / 2), is_futures=is_futures)
    if bounce_target <= current_price:
        bounce_target = add_tw_ticks(current_price, 3, is_futures=is_futures)
    short_limit_entry = bounce_target
    short_limit_sl = round_tw_tick(max(short_limit_entry + risk_unit * 0.8, vwap + tick * 2), is_futures=is_futures)
    short_limit_tp = round_tw_tick(max(tick, short_limit_entry - reward_unit), is_futures=is_futures)

    long_now_entry = round_tw_tick(ask1, is_futures=is_futures)
    long_profit_3tick = add_tw_ticks(long_now_entry, 3, is_futures=is_futures)

    if today_low < long_now_entry and tick * 3 <= (long_now_entry - today_low) <= current_price * 0.015:
        long_now_sl = round_tw_tick(today_low - tick, is_futures=is_futures)
        long_sl_reason = f"跌破今日盤中最低點 ({today_low:.2f}) 代表支撐失守，立即停損"
    else:
        long_now_sl = round_tw_tick(max(tick, long_now_entry - risk_unit), is_futures=is_futures)
        long_sl_reason = "依 5分K 波動率設下方防守停損"

    if vwap > long_now_entry + reward_unit * 0.85:
        long_now_tp = round_tw_tick(vwap, is_futures=is_futures)
        long_tp_reason = f"反彈測試當日均價線 VWAP ({vwap:.2f}) 壓力區先獲利平倉"
    elif cdp and cdp["NH"] > long_now_entry + reward_unit * 0.85:
        long_now_tp = round_tw_tick(cdp["NH"], is_futures=is_futures)
        long_tp_reason = f"上攻測試 CDP 短線壓力位 NH ({cdp['NH']:.2f}) 獲利了結"
    else:
        long_now_tp = round_tw_tick(long_now_entry + reward_unit, is_futures=is_futures)
        long_tp_reason = f"達 1.6 倍風險報酬目標（或突破今日高點 {today_high:.2f}）"

    if current_price < vwap:
        long_limit_label = "突破轉強追多限價"
        long_limit_entry = round_tw_tick(vwap + tick, is_futures=is_futures)
        long_limit_sl = round_tw_tick(max(tick, long_limit_entry - risk_unit), is_futures=is_futures)
        long_limit_tp = round_tw_tick(long_limit_entry + reward_unit, is_futures=is_futures)
        long_limit_desc = f"目前在均價線 ({vwap:.2f}) 下方偏弱，等帶量站穩 {long_limit_entry:.2f} 確認轉強再進場"
    else:
        long_limit_label = "回測支撐低接限價"
        pullback_target = round_tw_tick(max(vwap, (current_price + vwap) / 2), is_futures=is_futures)
        if pullback_target >= current_price:
            pullback_target = add_tw_ticks(current_price, -3, is_futures=is_futures)
        long_limit_entry = pullback_target
        long_limit_sl = round_tw_tick(max(tick, long_limit_entry - risk_unit * 0.8), is_futures=is_futures)
        long_limit_tp = round_tw_tick(long_limit_entry + reward_unit, is_futures=is_futures)
        long_limit_desc = f"不追高，掛限價 {long_limit_entry:.2f} 等拉回靠近均價線有守再低接"

    if score <= -15 or (current_price < vwap and score < 10):
        primary_side = "SHORT"
        headline = "空方佔優｜優先「順勢做空」或「等反彈空」"
    elif score >= 15 or (current_price > vwap and score > -10):
        primary_side = "LONG"
        headline = "多方佔優｜優先「順勢做多」或「回測低接」"
    else:
        primary_side = "NEUTRAL"
        headline = "多空拉鋸｜掛限價單等邊界，勿追高殺低"

    return {
        "score": max(-100, min(100, score)),
        "primary_side": primary_side,
        "headline": headline,
        "vwap": vwap,
        "ema9": ema9,
        "ema21": round_tw_tick(float(curr["EMA21"]), is_futures=is_futures) if pd.notna(curr["EMA21"]) else ema9,
        "rsi": round(float(curr["RSI"]), 1),
        "k": round(float(curr["K"]), 1),
        "d": round(float(curr["D"]), 1),
        "atr": round(atr, 2),
        "tick": tick,
        "reasons": reasons,
        "short": {
            "now_entry": short_now_entry,
            "profit_3tick": short_profit_3tick,
            "now_sl": short_now_sl,
            "now_tp": short_now_tp,
            "sl_reason": short_sl_reason,
            "tp_reason": short_tp_reason,
            "limit_entry": short_limit_entry,
            "limit_sl": short_limit_sl,
            "limit_tp": short_limit_tp,
            "limit_desc": f"不追低，掛限價 {short_limit_entry:.2f}（靠近 EMA9 / 均價壓力）等反彈沒過再空",
        },
        "long": {
            "now_entry": long_now_entry,
            "profit_3tick": long_profit_3tick,
            "now_sl": long_now_sl,
            "now_tp": long_now_tp,
            "sl_reason": long_sl_reason,
            "tp_reason": long_tp_reason,
            "limit_label": long_limit_label,
            "limit_entry": long_limit_entry,
            "limit_sl": long_limit_sl,
            "limit_tp": long_limit_tp,
            "limit_desc": long_limit_desc,
        },
    }


# ==========================================
# 4. 虛擬下單倉・資金精算與 AI 自動代操引擎
# ==========================================
def get_tier_max_lots(price: float, code: str = "") -> tuple:
    if is_futures_code(code):
        if code.startswith("TXF"):
            return 2, "大台指期貨級距（單次最高上限 2 口）"
        return 4, "小型台指期貨級距（單次最高上限 4 口）"
    if price < 100:
        return 5, "股價 < 100 元級距（單次最高上限 5 張）"
    elif price < 1000:
        return 3, "100 ≤ 股價 < 1,000 元級距（單次最高上限 3 張）"
    else:
        return 1, "股價 ≥ 1,000 元級距（單次最高上限 1 張）"


def compute_optimal_auto_lots(
    price: float,
    score: int,
    available_cash: int,
    initial_cash: int,
    watchlist_count: int,
    open_pos_count: int,
    rr_ratio: float,
    code: str = "",
) -> dict:
    unit_w = get_unit_label(code)
    tier_max, tier_desc = get_tier_max_lots(price, code)
    cost_per_unit = get_unit_required_capital(code, price)

    usable_cash = int(available_cash * 0.90)
    cash_max_lots = usable_cash // cost_per_unit
    if cash_max_lots < 1:
        return {
            "lots": 0,
            "tier_max": tier_max,
            "tier_desc": tier_desc,
            "reason": f"可用資金 {available_cash:,} 元（保留10%緩衝後 {usable_cash:,} 元）不足支付 1 {unit_w}所需 {cost_per_unit:,} 元，故本次跳過不進場。",
        }

    remaining_slots = max(1, watchlist_count - open_pos_count)
    slot_budget = int(usable_cash / (remaining_slots * 0.72))
    budget_max_lots = max(1, slot_budget // cost_per_unit)

    abs_s = abs(score)
    if abs_s >= 65 and rr_ratio >= 1.6:
        conviction = 1.0
        conv_label = "極強訊號＋高盈虧比（啟動 100% 收入最大化配置）"
    elif abs_s >= 45:
        conviction = 0.70
        conv_label = "中強趨勢訊號（配置 70% 額度，兼顧獲利與資金彈性）"
    else:
        conviction = 0.45
        conv_label = "初轉折試單訊號（配置 45% 額度，保留資金給更強標的）"

    raw_target = int(np.ceil(min(tier_max, budget_max_lots) * conviction))
    final_lots = max(1, min(tier_max, cash_max_lots, raw_target))
    est_capital = final_lots * cost_per_unit
    cap_pct = (est_capital / max(1, initial_cash)) * 100

    reason = (
        f"• **合約／股價級距上限**：現價 `{price:.2f}` ➔ {tier_desc}\n"
        f"• **資金總量與分散考量**：目前可用資金 `{available_cash:,}` 元，自選池共監控 `{watchlist_count}` 檔（尚有 `{remaining_slots}` 檔潛在機會），單檔預算上限 `{budget_max_lots}` {unit_w}\n"
        f"• **收入最大化動態調整**：訊號力道 `{score:+d}` 分、預估風險報酬比 `{rr_ratio:.2f}` ➔ {conv_label}\n"
        f"• **最終決策數量**：決定執行 **`{final_lots}` {unit_w}**（預計佔用 `{est_capital:,}` 元，佔初始總本金 `{cap_pct:.1f}%`）"
    )
    return {
        "lots": final_lots,
        "tier_max": tier_max,
        "tier_desc": tier_desc,
        "est_capital": est_capital,
        "reason": reason,
    }


def load_paper_account() -> dict:
    default_data = {
        "initial_cash": 1_000_000,
        "fee_discount": 0.6,
        "positions": [],
        "history": [],
        "auto_logs": [],
        "auto_config": {
            "enabled": False,
            "watchlist": ["TXF", "TXF_NIGHT", "2330", "2344"],
            "entry_threshold": 30,
            "allow_long": True,
            "allow_short": True,
        },
    }
    if os.path.exists(PAPER_FILE):
        try:
            with open(PAPER_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                for k, v in default_data.items():
                    if k not in data:
                        data[k] = v
                    elif isinstance(v, dict):
                        for sk, sv in v.items():
                            data[k].setdefault(sk, sv)
                return data
        except Exception:
            return default_data
    return default_data


def save_paper_account(data: dict):
    with open(PAPER_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def calc_tw_fee(amount: float, discount: float) -> int:
    return max(20, int(amount * 0.001425 * discount))


def calc_tw_tax(amount: float, is_daytrade: bool) -> int:
    rate = 0.0015 if is_daytrade else 0.003
    return int(amount * rate)


def calc_position_pnl(pos: dict, close_price: float, fee_discount: float) -> dict:
    code = pos.get("code", "")
    qty = int(pos["qty"])
    entry_p = float(pos["entry_price"])

    if is_futures_code(code):
        spec = FUTURES_SPECS[code]
        mult = int(spec["multiplier"])
        margin_val = int(spec["margin"]) * qty
        fee_total = int(spec["fee_per_lot"]) * qty * 2
        tax = int((entry_p + close_price) * mult * qty * 0.00002)
        if pos["side"] == "做多":
            gross = (close_price - entry_p) * mult * qty
        else:
            gross = (entry_p - close_price) * mult * qty
        net_pnl = int(gross - fee_total - tax)
        roi = (net_pnl / margin_val * 100) if margin_val > 0 else 0.0
        return {
            "entry_val": margin_val,
            "gross": int(gross),
            "fees": fee_total,
            "tax": tax,
            "net_pnl": net_pnl,
            "roi": round(roi, 2),
        }

    qty_shares = qty * 1000
    entry_val = entry_p * qty_shares
    exit_val = close_price * qty_shares

    entry_fee = calc_tw_fee(entry_val, fee_discount)
    exit_fee = calc_tw_fee(exit_val, fee_discount)

    if pos["side"] == "做多":
        gross = exit_val - entry_val
        tax = calc_tw_tax(exit_val, pos["is_daytrade"])
    else:
        gross = entry_val - exit_val
        tax = calc_tw_tax(entry_val, pos["is_daytrade"])

    total_cost = entry_fee + exit_fee + tax
    net_pnl = int(gross - total_cost)
    roi = (net_pnl / entry_val * 100) if entry_val > 0 else 0.0
    return {
        "entry_val": int(entry_val),
        "gross": int(gross),
        "fees": entry_fee + exit_fee,
        "tax": tax,
        "net_pnl": net_pnl,
        "roi": round(roi, 2),
    }


def compute_account_summary(
    paper: dict, current_code: str, current_price: float, use_shioaji: bool, contract_pref: str = "front"
) -> dict:
    initial_cash = int(paper["initial_cash"])
    fee_disc = float(paper["fee_discount"])
    realized_pnl = sum(int(h["net_pnl"]) for h in paper["history"])

    occupied_capital = 0
    unrealized_pnl = 0
    pos_details = []

    for pos in paper["positions"]:
        if pos["code"] == current_code:
            cur_p = current_price
        else:
            rt_p = get_unified_realtime(pos["code"], pos["market"], use_shioaji, contract_pref)
            cur_p = rt_p.get("price") or pos["entry_price"]

        pnl_info = calc_position_pnl(pos, cur_p, fee_disc)
        occupied_capital += pnl_info["entry_val"]
        unrealized_pnl += pnl_info["net_pnl"]
        pos_details.append((pos, cur_p, pnl_info))

    available_cash = initial_cash + realized_pnl - occupied_capital
    total_equity = available_cash + occupied_capital + unrealized_pnl
    total_pnl = realized_pnl + unrealized_pnl
    total_pnl_pct = (total_pnl / initial_cash * 100) if initial_cash > 0 else 0.0
    unrealized_pct = (unrealized_pnl / occupied_capital * 100) if occupied_capital > 0 else 0.0

    return {
        "initial_cash": initial_cash,
        "available_cash": available_cash,
        "occupied_capital": occupied_capital,
        "total_equity": total_equity,
        "realized_pnl": realized_pnl,
        "unrealized_pnl": unrealized_pnl,
        "unrealized_pct": round(unrealized_pct, 2),
        "total_pnl": total_pnl,
        "total_pnl_pct": round(total_pnl_pct, 2),
        "pos_details": pos_details,
    }


def close_position_now(paper: dict, idx: int, cur_p: float, exit_reason_title: str = "手動平倉結算"):
    pos = paper["positions"][idx]
    pnl_info = calc_position_pnl(pos, cur_p, float(paper["fee_discount"]))
    closed = dict(pos)
    closed["exit_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    closed["exit_price"] = float(cur_p)
    closed["exit_reason"] = exit_reason_title
    closed.update(pnl_info)
    paper["history"].append(closed)
    paper["positions"].pop(idx)
    save_paper_account(paper)
    return closed, pnl_info


def run_auto_trader_cycle(paper: dict, stocks_dict: dict, use_shioaji: bool, contract_pref: str = "front") -> list:
    cfg = paper.get("auto_config", {})
    watchlist = cfg.get("watchlist", [])
    threshold = int(cfg.get("entry_threshold", 30))
    allow_long = bool(cfg.get("allow_long", True))
    allow_short = bool(cfg.get("allow_short", True))

    actions_taken = []
    if not watchlist:
        return actions_taken

    eval_cache = {}
    for code in watchlist:
        if code not in stocks_dict:
            continue
        info = stocks_dict[code]
        is_fut = is_futures_code(code)
        rt = get_unified_realtime(code, info["market"], use_shioaji, contract_pref)
        df_5m_w = fetch_kline_data(code, info["market"], period="5d", interval="5m", contract_pref=contract_pref)
        df_d_w = fetch_kline_data(code, info["market"], period="1mo", interval="1d", contract_pref=contract_pref)
        if df_5m_w is None or df_5m_w.empty:
            continue
        cur_p = rt.get("price") or float(df_5m_w["Close"].iloc[-1])
        df_5m_ind = add_intraday_indicators(df_5m_w)
        cdp_w = compute_cdp(df_d_w, df_5m_ind.index.date[-1], is_futures=is_fut) if df_d_w is not None else {}
        dt_res = evaluate_daytrade_strategy(df_5m_ind, cdp_w, rt, cur_p, is_futures=is_fut)
        eval_cache[code] = {
            "name": info["name"],
            "market": info["market"],
            "price": float(cur_p),
            "rt": rt,
            "dt": dt_res,
        }

    for idx in range(len(paper["positions"]) - 1, -1, -1):
        pos = paper["positions"][idx]
        code = pos["code"]
        unit_p_str = "點" if is_futures_code(code) else "元"
        if code not in eval_cache:
            rt_p = get_unified_realtime(code, pos["market"], use_shioaji, contract_pref)
            cur_p = rt_p.get("price") or pos["entry_price"]
            dt_res = None
        else:
            cur_p = eval_cache[code]["price"]
            dt_res = eval_cache[code]["dt"]

        pnl_now = calc_position_pnl(pos, cur_p, float(paper["fee_discount"]))
        best_roi = max(float(pos.get("best_roi", pnl_now["roi"])), pnl_now["roi"])
        pos["best_roi"] = best_roi

        exit_action = None
        exit_why = ""
        exit_evidence = []

        if pos["side"] == "做多":
            if pos["sl"] > 0 and cur_p <= pos["sl"]:
                exit_action = "🛑 自動停損平倉（多單賣出）"
                exit_why = f"即時成交價 `{cur_p:.2f}` {unit_p_str}跌破預設停損價 `{pos['sl']:.2f}` {unit_p_str}，為防止虧損擴大，系統自動執行風險控管賣出。"
                exit_evidence.append(f"進場價 `{pos['entry_price']:.2f}` ➔ 停損觸發價 `{cur_p:.2f}`（停損線 `{pos['sl']:.2f}`）")
            elif pos["tp"] > 0 and cur_p >= pos["tp"]:
                exit_action = "🎯 自動停利平倉（多單賣出）"
                exit_why = f"即時成交價 `{cur_p:.2f}` {unit_p_str}觸及預設停利目標 `{pos['tp']:.2f}` {unit_p_str}，成功達成波段目標，自動賣出鎖定獲利。"
                exit_evidence.append(f"進場價 `{pos['entry_price']:.2f}` ➔ 停利達標價 `{cur_p:.2f}`（目標線 `{pos['tp']:.2f}`）")
            elif best_roi >= 1.2 and pnl_now["roi"] <= best_roi - 0.55:
                exit_action = "💰 自動移動停利平倉（多單賣出）"
                exit_why = f"持倉最高獲利曾達 `{best_roi:+.2f}%`，目前回吐至 `{pnl_now['roi']:+.2f}%`，觸發移動鎖利保護機制自動獲利了結。"
                exit_evidence.append(f"峰值報酬 `{best_roi:+.2f}%` ➔ 回檔超過 0.55% 觸發鎖利")
            elif dt_res and dt_res["score"] <= -25 and pos.get("source") == "AI自動代操":
                exit_action = "🔄 訊號反轉自動平倉（多單賣出）"
                exit_why = f"5分K多空評分反轉降至 `{dt_res['score']:+d}` 分且跌破均價線 VWAP (`{dt_res['vwap']:.2f}`)，趨勢轉弱提前離場。"
                exit_evidence.extend(dt_res["reasons"][:3])
        else:
            if pos["sl"] > 0 and cur_p >= pos["sl"]:
                exit_action = "🛑 自動停損平倉（空單買回）"
                exit_why = f"即時成交價 `{cur_p:.2f}` {unit_p_str}漲破預設停損價 `{pos['sl']:.2f}` {unit_p_str}，為避免軋空風險，系統自動買回平倉。"
                exit_evidence.append(f"放空價 `{pos['entry_price']:.2f}` ➔ 停損觸發價 `{cur_p:.2f}`（停損線 `{pos['sl']:.2f}`）")
            elif pos["tp"] > 0 and cur_p <= pos["tp"]:
                exit_action = "🎯 自動停利平倉（空單買回）"
                exit_why = f"即時成交價 `{cur_p:.2f}` {unit_p_str}跌破預設停利目標 `{pos['tp']:.2f}` {unit_p_str}，成功達成獲利目標，自動買回平倉。"
                exit_evidence.append(f"放空價 `{pos['entry_price']:.2f}` ➔ 停利達標價 `{cur_p:.2f}`（目標線 `{pos['tp']:.2f}`）")
            elif best_roi >= 1.2 and pnl_now["roi"] <= best_roi - 0.55:
                exit_action = "💰 自動移動停利平倉（空單買回）"
                exit_why = f"空單最高獲利曾達 `{best_roi:+.2f}%`，目前反彈回吐至 `{pnl_now['roi']:+.2f}%`，觸發移動鎖利自動回補。"
                exit_evidence.append(f"峰值報酬 `{best_roi:+.2f}%` ➔ 反彈超過 0.55% 觸發鎖利")
            elif dt_res and dt_res["score"] >= 25 and pos.get("source") == "AI自動代操":
                exit_action = "🔄 訊號反轉自動平倉（空單買回）"
                exit_why = f"5分K多空評分反轉升至 `{dt_res['score']:+d}` 分並站上均價線 VWAP (`{dt_res['vwap']:.2f}`)，空方優勢消失提前回補。"
                exit_evidence.extend(dt_res["reasons"][:3])

        if exit_action:
            closed_pos, final_pnl = close_position_now(paper, idx, cur_p, exit_action)
            log_entry = {
                "log_id": datetime.now().strftime("%Y%m%d%H%M%S%f"),
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "code": code,
                "name": pos["name"],
                "action_type": "平倉賣出/買回",
                "action_title": exit_action,
                "side": pos["side"],
                "price": float(cur_p),
                "qty": int(pos["qty"]),
                "net_pnl": int(final_pnl["net_pnl"]),
                "roi": float(final_pnl["roi"]),
                "why": exit_why,
                "capital_reason": f"平倉釋放本金/保證金 `{final_pnl['entry_val']:,}` 元回可用資金池，本筆扣除手續費 `{final_pnl['fees']}` 元與交易稅 `{final_pnl['tax']}` 元後，實際淨損益 **`{final_pnl['net_pnl']:+,}` 元 ({final_pnl['roi']:+.2f}%)**。",
                "indicator_snapshot": {
                    "進場均價": f"{pos['entry_price']:.2f} {unit_p_str}",
                    "平倉成交價": f"{cur_p:.2f} {unit_p_str}",
                    "原設停損/停利": f"SL {pos['sl']} / TP {pos['tp']}",
                    "VWAP 均價線": f"{dt_res['vwap']:.2f} {unit_p_str}" if dt_res else "N/A",
                    "當下多空評分": f"{dt_res['score']:+d} 分" if dt_res else "N/A",
                },
                "evidence_bullets": exit_evidence,
            }
            paper["auto_logs"].insert(0, log_entry)
            actions_taken.append(log_entry)

    held_codes = {p["code"] for p in paper["positions"]}
    sorted_candidates = sorted(eval_cache.items(), key=lambda kv: abs(kv[1]["dt"]["score"]), reverse=True)

    for code, item in sorted_candidates:
        if code in held_codes:
            continue
        dt_res = item["dt"]
        score = dt_res["score"]
        cur_p = item["price"]
        unit_w = get_unit_label(code)
        unit_p_str = "點" if is_futures_code(code) else "元"

        target_side = None
        if allow_long and score >= threshold:
            target_side = "做多"
        elif allow_short and score <= -threshold:
            target_side = "做空"

        if not target_side:
            continue

        acc_now = compute_account_summary(paper, code, cur_p, use_shioaji, contract_pref)
        plan = dt_res["long"] if target_side == "做多" else dt_res["short"]
        entry_p = float(plan["now_entry"])
        sl_p = float(plan["now_sl"])
        tp_p = float(plan["now_tp"])
        p3t = float(plan["profit_3tick"])

        risk_diff = max(0.01, abs(entry_p - sl_p))
        reward_diff = abs(tp_p - entry_p)
        rr_ratio = round(reward_diff / risk_diff, 2)

        sizing = compute_optimal_auto_lots(
            price=entry_p,
            score=score,
            available_cash=acc_now["available_cash"],
            initial_cash=acc_now["initial_cash"],
            watchlist_count=len(watchlist),
            open_pos_count=len(paper["positions"]),
            rr_ratio=rr_ratio,
            code=code,
        )
        if sizing["lots"] < 1:
            continue

        lots = sizing["lots"]
        action_title = f"🟢 自動買進做多 {lots} {unit_w}" if target_side == "做多" else f"🔴 自動賣出做空 {lots} {unit_w}"
        why_txt = (
            f"系統掃描監控標的 **{code} {item['name']}**，5分K多空綜合評分達 **`{score:+d}` 分**（超過設定門檻 `{threshold}` 分），"
            f"且現價 `{cur_p:.2f}` {'站穩' if target_side=='做多' else '受壓於'}當日均價線 VWAP (`{dt_res['vwap']:.2f}`)，"
            f"風險報酬比達 `{rr_ratio:.2f}`，自動執行{'買進做多' if target_side=='做多' else '先賣後買當沖做空'}。"
        )

        new_pos = {
            "id": datetime.now().strftime("%Y%m%d%H%M%S%f"),
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "code": code,
            "name": item["name"],
            "market": item["market"],
            "side": target_side,
            "qty": int(lots),
            "entry_price": entry_p,
            "sl": sl_p,
            "tp": tp_p,
            "is_daytrade": True,
            "source": "AI自動代操",
            "note": f"AI自動代操({score:+d}分)",
        }
        paper["positions"].append(new_pos)
        held_codes.add(code)

        log_entry = {
            "log_id": datetime.now().strftime("%Y%m%d%H%M%S%f"),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "code": code,
            "name": item["name"],
            "action_type": "買進做多" if target_side == "做多" else "賣出做空",
            "action_title": action_title,
            "side": target_side,
            "price": entry_p,
            "qty": int(lots),
            "net_pnl": None,
            "roi": None,
            "why": why_txt,
            "capital_reason": sizing["reason"],
            "indicator_snapshot": {
                "進場成交價": f"{entry_p:.2f} {unit_p_str}",
                "跳3Tick賺錢點": f"{p3t:.2f} {unit_p_str}",
                "停損價 (SL)": f"{sl_p:.2f} {unit_p_str} ({plan['sl_reason']})",
                "停利價 (TP)": f"{tp_p:.2f} {unit_p_str} ({plan['tp_reason']})",
                "VWAP / EMA9 / EMA21": f"{dt_res['vwap']:.2f} / {dt_res['ema9']:.2f} / {dt_res['ema21']:.2f}",
                "RSI / KD": f"RSI={dt_res['rsi']} | K={dt_res['k']}, D={dt_res['d']}",
            },
            "evidence_bullets": dt_res["reasons"],
        }
        paper["auto_logs"].insert(0, log_entry)
        actions_taken.append(log_entry)

    paper["auto_logs"] = paper["auto_logs"][:200]
    save_paper_account(paper)
    return actions_taken


# ==========================================
# 5. 五檔報價與賺錢點／停損／停利標籤生成
# ==========================================
def build_annotated_orderbook(bids: list, asks: list, dt_res: dict, is_futures: bool = False) -> pd.DataFrame:
    unit_w = "口" if is_futures else "張"
    tags_map = {}
    if dt_res:
        lg = dt_res["long"]
        sh = dt_res["short"]
        candidates = [
            (lg["now_entry"], "🔴多進場(賣一)"),
            (lg["profit_3tick"], "💰多賺錢點(+3T)"),
            (lg["now_tp"], "🎯多停利"),
            (lg["now_sl"], "🛑多停損"),
            (sh["now_entry"], "🟢空進場(買一)"),
            (sh["profit_3tick"], "💰空賺錢點(-3T)"),
            (sh["now_tp"], "🎯空停利"),
            (sh["now_sl"], "🛑空停損"),
        ]
        for price_val, label in candidates:
            key = round(float(price_val), 2)
            tags_map.setdefault(key, [])
            if label not in tags_map[key]:
                tags_map[key].append(label)

    rows = []
    max_len = max(len(bids), len(asks), 5)
    for i in range(max_len):
        b_p, b_v = bids[i] if i < len(bids) else (None, None)
        a_p, a_v = asks[i] if i < len(asks) else (None, None)

        row_tags = []
        if b_p is not None and round(float(b_p), 2) in tags_map:
            row_tags.extend(tags_map[round(float(b_p), 2)])
        if a_p is not None and round(float(a_p), 2) in tags_map:
            for t in tags_map[round(float(a_p), 2)]:
                if t not in row_tags:
                    row_tags.append(t)

        rows.append(
            {
                "檔次": f"第 {i+1} 檔",
                f"委買{unit_w}數": int(b_v) if b_v is not None else "-",
                "委買價(內盤)": f"{b_p:.2f}" if b_p is not None else "-",
                "委賣價(外盤)": f"{a_p:.2f}" if a_p is not None else "-",
                f"委賣{unit_w}數": int(a_v) if a_v is not None else "-",
                "關鍵點位標記": " / ".join(row_tags) if row_tags else "",
            }
        )
    return pd.DataFrame(rows)


# ==========================================
# 6. Plotly 互動 K 線圖、分點對比圖與目標價預測圖
# ==========================================
def plot_daily_chart(df: pd.DataFrame, gaps: list, title: str):
    df_plot = df.tail(90).copy()
    x_dates = df_plot.index.strftime("%Y-%m-%d").tolist()

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.58, 0.20, 0.22],
        subplot_titles=(
            f"{title} 日K線・均線與多空缺口（滾輪直接縮放／雙擊還原）",
            "成交量",
            "KD (9,3,3)",
        ),
    )

    fig.add_trace(
        go.Candlestick(
            x=x_dates,
            open=df_plot["Open"],
            high=df_plot["High"],
            low=df_plot["Low"],
            close=df_plot["Close"],
            increasing_line_color="#ef5350",
            decreasing_line_color="#26a69a",
            name="日K",
        ),
        row=1,
        col=1,
    )

    ma_colors = {"MA5": "#FFA726", "MA10": "#42A5F5", "MA20": "#AB47BC", "MA60": "#66BB6A"}
    for ma, color in ma_colors.items():
        fig.add_trace(
            go.Scatter(x=x_dates, y=df_plot[ma].round(2), name=ma, line=dict(color=color, width=1.3)),
            row=1,
            col=1,
        )

    for g in gaps:
        if g["filled"]:
            continue
        if g["type"] == "bull":
            fill_color = "rgba(239, 83, 80, 0.20)"
            border_color = "rgba(239, 83, 80, 0.75)"
            tag_text = f"多方缺口 {g['low']}~{g['high']}"
        else:
            fill_color = "rgba(38, 166, 154, 0.22)"
            border_color = "rgba(38, 166, 154, 0.85)"
            tag_text = f"空方缺口 {g['low']}~{g['high']}"

        fig.add_shape(
            type="rect",
            xref="x",
            yref="y",
            x0=g["date"],
            x1=x_dates[-1],
            y0=g["low"],
            y1=g["high"],
            fillcolor=fill_color,
            line=dict(color=border_color, width=1, dash="dot"),
            row=1,
            col=1,
        )
        fig.add_annotation(
            x=x_dates[-1],
            y=(g["low"] + g["high"]) / 2,
            text=tag_text,
            showarrow=False,
            xanchor="right",
            font=dict(size=10, color="#FFFFFF"),
            bgcolor=border_color,
            row=1,
            col=1,
        )

    vol_colors = ["#ef5350" if c >= o else "#26a69a" for c, o in zip(df_plot["Close"], df_plot["Open"])]
    fig.add_trace(
        go.Bar(x=x_dates, y=df_plot["Volume"], marker_color=vol_colors, name="成交量", showlegend=False),
        row=2,
        col=1,
    )

    fig.add_trace(go.Scatter(x=x_dates, y=df_plot["K"].round(1), name="K值", line=dict(color="#FFA726", width=1.5)), row=3, col=1)
    fig.add_trace(go.Scatter(x=x_dates, y=df_plot["D"].round(1), name="D值", line=dict(color="#42A5F5", width=1.5)), row=3, col=1)
    fig.add_hline(y=80, line_dash="dot", line_color="red", row=3, col=1)
    fig.add_hline(y=20, line_dash="dot", line_color="green", row=3, col=1)

    fig.update_layout(
        height=640,
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
        hovermode="x unified",
        dragmode="zoom",
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(type="category", nticks=10)
    fig.update_yaxes(fixedrange=False)
    return fig


def plot_intraday_chart(df_5m: pd.DataFrame, cdp: dict, title: str):
    latest_date = df_5m.index.date[-1]
    df_day = df_5m[df_5m.index.date == latest_date].copy()
    x_labels = df_day.index.strftime("%H:%M").tolist()

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.72, 0.28],
        subplot_titles=(f"{title} 當沖 5分K（{latest_date}）+ VWAP + 布林（滾輪可縮放）", "成交量"),
    )

    fig.add_trace(
        go.Candlestick(
            x=x_labels,
            open=df_day["Open"],
            high=df_day["High"],
            low=df_day["Low"],
            close=df_day["Close"],
            increasing_line_color="#ef5350",
            decreasing_line_color="#26a69a",
            name="5分K",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(go.Scatter(x=x_labels, y=df_day["VWAP"].round(2), name="VWAP 均價線", line=dict(color="#FFD54F", width=2.2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=x_labels, y=df_day["EMA9"].round(2), name="EMA9", line=dict(color="#29B6F6", width=1.3)), row=1, col=1)
    fig.add_trace(go.Scatter(x=x_labels, y=df_day["BB_Up"].round(2), name="布林上軌", line=dict(color="rgba(255,255,255,0.35)", dash="dot")), row=1, col=1)
    fig.add_trace(go.Scatter(x=x_labels, y=df_day["BB_Low"].round(2), name="布林下軌", line=dict(color="rgba(255,255,255,0.35)", dash="dot")), row=1, col=1)

    day_min, day_max = float(df_day["Low"].min()), float(df_day["High"].max())
    if cdp:
        for label, color in [("NH", "#FF8A65"), ("CDP", "#BDBDBD"), ("NL", "#81C784")]:
            val = cdp[label]
            if day_min * 0.94 <= val <= day_max * 1.06:
                fig.add_hline(
                    y=val,
                    line_dash="dash",
                    line_color=color,
                    annotation_text=f"{label} {val}",
                    annotation_position="top right",
                    row=1,
                    col=1,
                )

    vol_colors = ["#ef5350" if c >= o else "#26a69a" for c, o in zip(df_day["Close"], df_day["Open"])]
    fig.add_trace(go.Bar(x=x_labels, y=df_day["Volume"], marker_color=vol_colors, name="量能", showlegend=False), row=2, col=1)

    fig.update_layout(
        height=480,
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
        hovermode="x unified",
        dragmode="zoom",
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(fixedrange=False)
    return fig


def plot_target_price_fan(forecast_df: pd.DataFrame, current_price: float, title: str):
    x_labels = ["今日現價"] + forecast_df["推論週期"].tolist()
    y_base = [current_price] + forecast_df["基準推論目標價"].tolist()
    y_bull = [current_price] + forecast_df["樂觀多頭目標價"].tolist()
    y_bear = [current_price] + forecast_df["保守防守支撐價"].tolist()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_labels,
            y=y_bull,
            mode="lines+markers+text",
            text=[f"{v:.2f}" for v in y_bull],
            textposition="top center",
            name="樂觀多頭目標價",
            line=dict(color="#ef5350", width=2, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_labels,
            y=y_base,
            mode="lines+markers+text",
            text=[f"{v:.2f}" for v in y_base],
            textposition="middle right",
            name="基準推論目標價（最可能）",
            line=dict(color="#FFD54F", width=3),
            fill="tonexty",
            fillcolor="rgba(239, 83, 80, 0.12)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_labels,
            y=y_bear,
            mode="lines+markers+text",
            text=[f"{v:.2f}" for v in y_bear],
            textposition="bottom center",
            name="保守防守支撐價",
            line=dict(color="#26a69a", width=2, dash="dot"),
            fill="tonexty",
            fillcolor="rgba(38, 166, 154, 0.12)",
        )
    )
    fig.update_layout(
        title=f"{title} 5日 / 10日 / 20日 / 30日 / 3個月推論目標區間",
        height=380,
        template="plotly_dark",
        hovermode="x unified",
        margin=dict(l=10, r=10, t=45, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_broker_top10_chart(buy_df: pd.DataFrame, sell_df: pd.DataFrame, title: str):
    b10 = buy_df.head(10).iloc[::-1]
    s10 = sell_df.head(10).iloc[::-1]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("🔴 買超前 10 大券商分點 (張)", "🟢 賣超前 10 大券商分點 (張)"),
        horizontal_spacing=0.18,
    )
    if not b10.empty:
        fig.add_trace(
            go.Bar(
                y=b10["買超券商分點"],
                x=b10["買超(張)"],
                orientation="h",
                marker_color="#ef5350",
                text=b10["買超(張)"].apply(lambda x: f"+{x:,}"),
                textposition="auto",
                name="買超分點",
            ),
            row=1,
            col=1,
        )
    if not s10.empty:
        fig.add_trace(
            go.Bar(
                y=s10["賣超券商分點"],
                x=s10["賣超(張)"],
                orientation="h",
                marker_color="#26a69a",
                text=s10["賣超(張)"].apply(lambda x: f"-{x:,}"),
                textposition="auto",
                name="賣超分點",
            ),
            row=1,
            col=2,
        )
    fig.update_layout(
        title=f"{title} 主力券商分點進出排行視覺化",
        height=360,
        template="plotly_dark",
        showlegend=False,
        margin=dict(l=10, r=10, t=55, b=10),
    )
    return fig


# ==========================================
# 7. 主介面 (Streamlit UI)
# ==========================================
if "paper" not in st.session_state:
    st.session_state.paper = load_paper_account()

saved_keys = load_saved_keys()
stocks_dict = load_tw_stock_list()

fut_codes_order = ["TXF", "TXF_NIGHT", "MXF", "MXF_NIGHT"]
stock_options = []
for fc in fut_codes_order:
    if fc in stocks_dict:
        stock_options.append(f"{fc} {stocks_dict[fc]['name']} (期貨)")
for code, info in sorted(stocks_dict.items()):
    if code not in fut_codes_order:
        stock_options.append(f"{code} {info['name']} ({'上市' if info['market']=='tse' else '上櫃'})")

code_to_label = {opt.split(" ")[0]: opt for opt in stock_options}

with st.sidebar:
    st.title("📈 台股＆台指期看盤系統")

    default_idx = next((i for i, opt in enumerate(stock_options) if opt.startswith("TXF_NIGHT ")), 0)
    selected_label = st.selectbox(
        "🔍 搜尋台指期(日/夜盤)或股票代號",
        options=stock_options,
        index=default_idx,
    )
    selected_code = selected_label.split(" ")[0]
    selected_info = stocks_dict[selected_code]
    selected_name = selected_info["name"]
    selected_market = selected_info["market"]
    selected_is_fut = is_futures_code(selected_code)

    contract_choice = st.radio(
        "📅 期貨合約月份（結算轉倉可切次月）",
        ["近月主力合約", "次月合約（轉倉用）"],
        horizontal=True,
    )
    contract_pref = "next" if contract_choice.startswith("次月") else "front"

    sidebar_account_slot = st.container()

    st.divider()
    st.subheader("⚡ 即時報價來源與刷新")
    default_source_idx = 1 if saved_keys.get("api_key") else 0
    quote_source_mode = st.radio(
        "報價資料源",
        ["免費證交所/期交所 API", "永豐 Shioaji 毫秒級串流"],
        index=default_source_idx,
    )
    use_shioaji = quote_source_mode.startswith("永豐")

    if use_shioaji:
        sj_mgr = get_shioaji_manager()
        if not HAS_SHIOAJI:
            st.error("尚未安裝 `shioaji`，請先執行 `pip install shioaji`")
        else:
            sj_api_key = st.text_input("永豐 API Key", value=saved_keys.get("api_key", ""), type="password")
            sj_secret_key = st.text_input("永豐 Secret Key", value=saved_keys.get("secret_key", ""), type="password")
            remember_key = st.checkbox("記住金鑰於本機", value=True)

            if not sj_mgr.connected and sj_api_key and sj_secret_key and "auto_tried" not in st.session_state:
                st.session_state.auto_tried = True
                sj_mgr.connect(sj_api_key, sj_secret_key, prefer_simulation=False)

            if st.button("🔌 連線永豐 Shioaji 行情", use_container_width=True, type="primary"):
                if sj_mgr.connect(sj_api_key, sj_secret_key, prefer_simulation=False):
                    if remember_key:
                        save_local_keys(sj_api_key, sj_secret_key, False)
                    st.success(f"Shioaji 已連線（{sj_mgr.mode_label}）！")
                else:
                    st.error(sj_mgr.error_msg)

            if sj_mgr.connected:
                st.caption(f"🟢 Shioaji 連線中（{sj_mgr.mode_label}｜現股+期貨）")

    col_r1, col_r2 = st.columns(2)
    live_stream_on = col_r1.toggle("⚡ 即時流暢刷新", value=True)
    if col_r2.button("🔄 重抓K線", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.subheader("⚙️ 模擬倉資金與手續費")
    new_init_cash = st.number_input(
        "初始模擬本金 (元)",
        min_value=10_000,
        max_value=100_000_000,
        value=int(st.session_state.paper["initial_cash"]),
        step=100_000,
    )
    if new_init_cash != st.session_state.paper["initial_cash"]:
        st.session_state.paper["initial_cash"] = int(new_init_cash)
        save_paper_account(st.session_state.paper)

    fee_disc = st.slider("券商手續費折數", 0.1, 1.0, float(st.session_state.paper["fee_discount"]), 0.05)
    if fee_disc != st.session_state.paper["fee_discount"]:
        st.session_state.paper["fee_discount"] = fee_disc
        save_paper_account(st.session_state.paper)

# --- 預先註冊背景輪詢目標，確保首次讀取即有資料 ---
poller = get_quote_poller()
poller.register("TAIEX", "idx", "front")
poller.register("TXF", "fut", contract_pref)
poller.register("TXF_NIGHT", "fut", contract_pref)
poller.register(selected_code, selected_market, contract_pref)

# --- 抓取歷史 K 線 ---
df_daily_raw = fetch_kline_data(selected_code, selected_market, period="6mo", interval="1d", contract_pref=contract_pref)
df_5m_raw = fetch_kline_data(selected_code, selected_market, period="5d", interval="5m", contract_pref=contract_pref)

if df_daily_raw is None or df_daily_raw.empty:
    st.error(f"無法取得 {selected_code} {selected_name} 的歷史行情資料，請稍後再試或切換標的。")
    st.stop()

run_every_sec = 1 if live_stream_on else None

# ==========================================
# 【左側邊欄隨身面板】
# ==========================================
with sidebar_account_slot:
    @st.fragment(run_every=run_every_sec)
    def render_sidebar_sticky_account():
        if st.session_state.paper.get("auto_config", {}).get("enabled", False):
            run_auto_trader_cycle(st.session_state.paper, stocks_dict, use_shioaji, contract_pref)

        rt_sb = get_unified_realtime(selected_code, selected_market, use_shioaji, contract_pref)
        cur_p_sb = rt_sb.get("price") or float(df_daily_raw["Close"].iloc[-1])
        acc_sb = compute_account_summary(st.session_state.paper, selected_code, cur_p_sb, use_shioaji, contract_pref)

        with st.container(border=True):
            auto_on = st.session_state.paper.get("auto_config", {}).get("enabled", False)
            st.markdown(f"#### 💼 隨身資金與損益 {'🤖代操中' if auto_on else ''}")
            s1, s2 = st.columns(2)
            s1.metric("💵 可用資金", f"{acc_sb['available_cash']:,}")
            s2.metric(
                "🏆 累計總損益",
                f"{acc_sb['total_pnl']:+,} 元",
                f"{acc_sb['total_pnl_pct']:+.2f}%",
                delta_color="inverse" if acc_sb["total_pnl"] != 0 else "off",
            )
            st.metric(
                "📈 當前持倉浮動損益",
                f"{acc_sb['unrealized_pnl']:+,} 元 ({acc_sb['unrealized_pct']:+.2f}%)",
                delta_color="inverse" if acc_sb["unrealized_pnl"] != 0 else "off",
            )

            if acc_sb["pos_details"]:
                st.markdown("**📌 持倉中（點按鈕直接平倉）**")
                for idx, (pos, cur_p, pnl_info) in enumerate(acc_sb["pos_details"]):
                    c_info, c_btn = st.columns([1.6, 1])
                    color = "red" if pnl_info["net_pnl"] > 0 else ("green" if pnl_info["net_pnl"] < 0 else "gray")
                    src_tag = "🤖" if pos.get("source") == "AI自動代操" else "👤"
                    u_lbl = get_unit_label(pos["code"])
                    c_info.markdown(
                        f"{src_tag} **{pos['code']} {pos['name']}** ({pos['side']}{pos['qty']}{u_lbl})<br>"
                        f"均 `{pos['entry_price']:.2f}` ➔ 現 `{cur_p:.2f}`<br>"
                        f":{color}[**{pnl_info['net_pnl']:+,} 元 ({pnl_info['roi']:+.2f}%)**]",
                        unsafe_allow_html=True,
                    )
                    if c_btn.button("平倉", key=f"sb_close_{pos['id']}_{idx}", type="primary", use_container_width=True):
                        close_position_now(st.session_state.paper, idx, cur_p, "手動一鍵平倉")
                        st.rerun(scope="app")
            else:
                st.caption("目前無未平倉部位")

    render_sidebar_sticky_account()


# ==========================================
# 【頂部常駐看板】加權指數・台指期日盤・台指期夜盤・正逆價差 ＋ 當前標的報價（純記憶體讀取，零卡頓）
# ==========================================
@st.fragment(run_every=run_every_sec)
def render_live_stock_header():
    taiex_q = poller.get("TAIEX", "idx", "front")
    tx_day_q = get_unified_realtime("TXF", "fut", use_shioaji, contract_pref)
    tx_night_q = get_unified_realtime("TXF_NIGHT", "fut", use_shioaji, contract_pref)

    with st.container(border=True):
        f1, f2, f3, f4 = st.columns(4)
        if taiex_q.get("price"):
            t_p = taiex_q["price"]
            t_chg = t_p - taiex_q.get("prev_close", t_p)
            t_pct = (t_chg / taiex_q["prev_close"] * 100) if taiex_q.get("prev_close") else 0.0
            f1.metric("🇹🇼 加權指數 (TAIEX)", f"{t_p:,.2f}", f"{t_chg:+.2f} ({t_pct:+.2f}%)", delta_color="inverse")
        else:
            f1.metric("🇹🇼 加權指數 (TAIEX)", "讀取中...")

        if tx_day_q.get("price"):
            d_p = tx_day_q["price"]
            d_chg = d_p - tx_day_q.get("prev_close", d_p)
            d_pct = (d_chg / tx_day_q["prev_close"] * 100) if tx_day_q.get("prev_close") else 0.0
            d_tag = tx_day_q.get("contract") or tx_day_q.get("time", "08:45~13:45")
            f2.metric(
                f"☀️ 台指期日盤 ({d_tag})",
                f"{d_p:,.0f} 點",
                f"{d_chg:+.0f} ({d_pct:+.2f}%)",
                delta_color="inverse",
            )
        else:
            f2.metric("☀️ 台指期日盤 (TXF)", "暫無報價")

        if tx_night_q.get("price"):
            n_p = tx_night_q["price"]
            n_chg = n_p - tx_night_q.get("prev_close", n_p)
            n_pct = (n_chg / tx_night_q["prev_close"] * 100) if tx_night_q.get("prev_close") else 0.0
            n_tag = tx_night_q.get("contract") or tx_night_q.get("time", "15:00~05:00")
            f3.metric(
                f"🌙 台指期夜盤 ({n_tag})",
                f"{n_p:,.0f} 點",
                f"{n_chg:+.0f} ({n_pct:+.2f}%)",
                delta_color="inverse",
            )
        else:
            f3.metric("🌙 台指期夜盤 (TXF夜)", "暫無報價")

        active_fut_p = tx_night_q.get("price") if is_taifex_night_hours() else tx_day_q.get("price")
        if not active_fut_p:
            active_fut_p = tx_day_q.get("price") or tx_night_q.get("price")
        if active_fut_p and taiex_q.get("price"):
            basis = active_fut_p - taiex_q["price"]
            basis_label = "正價差 (期貨強於現貨)" if basis > 0 else ("逆價差 (期貨弱於現貨)" if basis < 0 else "平價差")
            f4.metric("⚖️ 期現貨正逆價差", f"{basis:+.0f} 點", basis_label, delta_color="inverse" if basis != 0 else "off")
        else:
            f4.metric("⚖️ 期現貨正逆價差", "-")

    rt = get_unified_realtime(selected_code, selected_market, use_shioaji, contract_pref)
    last_close_fallback = float(df_daily_raw["Close"].iloc[-1])
    prev_close_fallback = float(df_daily_raw["Close"].iloc[-2]) if len(df_daily_raw) > 1 else last_close_fallback

    live_p = rt.get("price") or last_close_fallback
    prev_c = rt.get("prev_close") or prev_close_fallback
    chg = live_p - prev_c
    chg_pct = (chg / prev_c * 100) if prev_c else 0.0
    unit_w = get_unit_label(selected_code)
    price_fmt = f"{live_p:,.0f} 點" if selected_is_fut else f"{live_p:.2f}"

    st.header(f"{selected_code} {selected_name}")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("即時成交價", price_fmt, f"{chg:+.2f} ({chg_pct:+.2f}%)", delta_color="inverse")
    c2.metric("開盤 / 昨收", f"{rt.get('open') or df_daily_raw['Open'].iloc[-1]:.2f} / {prev_c:.2f}")
    c3.metric("今日最高 / 最低", f"{rt.get('high') or df_daily_raw['High'].iloc[-1]:.2f} / {rt.get('low') or df_daily_raw['Low'].iloc[-1]:.2f}")
    c4.metric(f"累計成交量 ({unit_w})", f"{rt.get('volume') or int(df_daily_raw['Volume'].iloc[-1] / 1000):,}")
    c5.metric("報價狀態", f"{rt.get('source', '歷史行情')} {rt.get('time', '')}")


render_live_stock_header()

rt_snapshot = get_unified_realtime(selected_code, selected_market, use_shioaji, contract_pref)
df_daily_synced = sync_daily_with_realtime(df_daily_raw, rt_snapshot)
df_daily = add_daily_indicators(df_daily_synced)
daily_gaps = detect_price_gaps(df_daily.tail(90), is_futures=selected_is_fut)

live_price = rt_snapshot.get("price") or float(df_daily["Close"].iloc[-1])
prev_close = rt_snapshot.get("prev_close") or (float(df_daily["Close"].iloc[-2]) if len(df_daily) > 1 else live_price)

dt_result = None
cdp_levels = {}
df_5m = None
if df_5m_raw is not None and not df_5m_raw.empty:
    df_5m = add_intraday_indicators(df_5m_raw)
    cdp_levels = compute_cdp(df_daily, df_5m.index.date[-1], is_futures=selected_is_fut)
    dt_result = evaluate_daytrade_strategy(df_5m, cdp_levels, rt_snapshot, live_price, is_futures=selected_is_fut)

tab_dt, tab_daily, tab_after, tab_auto, tab_audit, tab_paper = st.tabs(
    [
        "⚡ 當沖輔助版（五檔賺錢點・操作與平倉）",
        "📊 即時盤勢與日線指標",
        "🔮 盤後觀察（方向・法人・融資維持率・散戶・分點・目標價）",
        "🤖 AI 自動代操控制台",
        "📋 自動代操買賣依據（獨立日誌頁）",
        "💰 虛擬下單倉（完整帳務與績效）",
    ]
)

# ==========================================
# 分頁 1：⚡ 當沖輔助版
# ==========================================
with tab_dt:
    if dt_result is None:
        st.warning("目前無法取得 5 分 K 盤中資料，請稍後再試。")
    else:
        unit_w = get_unit_label(selected_code)
        unit_p_str = "點" if selected_is_fut else "元"

        def place_quick_order(side: str, entry_p: float, sl_p: float, tp_p: float, note_txt: str):
            req_cap = get_unit_required_capital(selected_code, entry_p)
            acc_chk = compute_account_summary(st.session_state.paper, selected_code, live_price, use_shioaji, contract_pref)
            if req_cap > acc_chk["available_cash"]:
                st.error(f"可用資金不足（目前可用 {acc_chk['available_cash']:,} 元，需 {req_cap:,} 元）")
                return
            new_pos = {
                "id": datetime.now().strftime("%Y%m%d%H%M%S%f"),
                "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "code": selected_code,
                "name": selected_name,
                "market": selected_market,
                "side": side,
                "qty": 1,
                "entry_price": float(entry_p),
                "sl": float(sl_p),
                "tp": float(tp_p),
                "is_daytrade": True,
                "source": "手動",
                "note": note_txt,
            }
            st.session_state.paper["positions"].append(new_pos)
            save_paper_account(st.session_state.paper)
            st.rerun()

        @st.fragment(run_every=run_every_sec)
        def render_daytrade_live_orderbook_and_positions():
            rt_dt = get_unified_realtime(selected_code, selected_market, use_shioaji, contract_pref)
            cur_p_dt = rt_dt.get("price") or live_price
            dt_live = (
                evaluate_daytrade_strategy(df_5m, cdp_levels, rt_dt, cur_p_dt, is_futures=selected_is_fut)
                if df_5m is not None
                else dt_result
            )
            acc_dt = compute_account_summary(st.session_state.paper, selected_code, cur_p_dt, use_shioaji, contract_pref)

            if acc_dt["pos_details"]:
                with st.container(border=True):
                    st.markdown("#### 🔔 當前持倉即時損益（可在此直接平倉）")
                    for idx, (pos, cur_p, pnl_info) in enumerate(acc_dt["pos_details"]):
                        status_txt = "監控中"
                        if pos["side"] == "做多":
                            if pos["sl"] > 0 and cur_p <= pos["sl"]:
                                status_txt = "🚨 觸及停損！"
                            elif pos["tp"] > 0 and cur_p >= pos["tp"]:
                                status_txt = "🎯 觸及停利！"
                        else:
                            if pos["sl"] > 0 and cur_p >= pos["sl"]:
                                status_txt = "🚨 觸及停損！"
                            elif pos["tp"] > 0 and cur_p <= pos["tp"]:
                                status_txt = "🎯 觸及停利！"

                        u_pos = get_unit_label(pos["code"])
                        cols = st.columns([1.8, 0.7, 1.0, 1.0, 1.4, 1.6, 1.0, 1.0])
                        cols[0].write(f"**{pos['code']} {pos['name']}** ({pos['side']})")
                        cols[1].write(f"{pos['qty']} {u_pos}")
                        cols[2].write(f"進場 `{pos['entry_price']:.2f}`")
                        cols[3].write(f"現價 `{cur_p:.2f}`")
                        cols[4].write(f"SL `{pos['sl']}` / TP `{pos['tp']}`")
                        color = "red" if pnl_info["net_pnl"] > 0 else ("green" if pnl_info["net_pnl"] < 0 else "gray")
                        cols[5].markdown(f":{color}[**{pnl_info['net_pnl']:+,} 元 ({pnl_info['roi']:+.2f}%)**]")
                        cols[6].write(status_txt)
                        if cols[7].button("立即平倉", key=f"dt_close_{pos['id']}_{idx}", type="primary", use_container_width=True):
                            close_position_now(st.session_state.paper, idx, cur_p, "手動一鍵平倉")
                            st.rerun(scope="app")

            m1, m2, m3, m4 = st.columns([1.1, 2.2, 1, 1])
            m1.metric("即時成交現價", f"{cur_p_dt:.2f} {unit_p_str}", f"{cur_p_dt - prev_close:+.2f}", delta_color="inverse")
            m2.metric("當下操作總結論", dt_live["headline"])
            m3.metric("多空力道評分", f"{dt_live['score']:+d} 分")
            m4.metric("當日均價線 (VWAP)", f"{dt_live['vwap']:.2f} {unit_p_str}")

            ob_col, lvl_col = st.columns([1.35, 1.15])

            with ob_col:
                st.markdown("#### 📋 即時最佳五檔報價（含賺錢點／停損／停利標記）")
                bids_dt = rt_dt.get("bids", [])
                asks_dt = rt_dt.get("asks", [])
                if bids_dt or asks_dt:
                    df_ob = build_annotated_orderbook(bids_dt, asks_dt, dt_live, is_futures=selected_is_fut)
                    st.dataframe(df_ob, hide_index=True, use_container_width=True)
                else:
                    st.info("目前無五檔委託資料（非盤中時段），下方點位仍可依現價計算。")

            with lvl_col:
                st.markdown(f"#### 🎯 五檔關鍵點位速查（1 Tick = `{dt_live['tick']}` {unit_p_str}）")
                lg_live = dt_live["long"]
                sh_live = dt_live["short"]

                pnl_3t_long = calc_position_pnl(
                    {"code": selected_code, "side": "做多", "entry_price": lg_live["now_entry"], "qty": 1, "is_daytrade": True},
                    lg_live["profit_3tick"],
                    fee_disc,
                )["net_pnl"]
                pnl_3t_short = calc_position_pnl(
                    {"code": selected_code, "side": "做空", "entry_price": sh_live["now_entry"], "qty": 1, "is_daytrade": True},
                    sh_live["profit_3tick"],
                    fee_disc,
                )["net_pnl"]

                with st.container(border=True):
                    st.markdown(
                        f"""
                        **🔴 做多（吃外盤賣一進場）**
                        - **進場價**：`{lg_live['now_entry']:.2f} {unit_p_str}`
                        - **💰 賺錢點（跳 3 Tick）**：**`{lg_live['profit_3tick']:.2f} {unit_p_str}`**（扣稅費後單{unit_w}約 **`{pnl_3t_long:+,} 元`**）
                        - **🛑 停損點 (SL)**：`{lg_live['now_sl']:.2f} {unit_p_str}` ｜ **🎯 停利點 (TP)**：`{lg_live['now_tp']:.2f} {unit_p_str}`
                        """
                    )
                with st.container(border=True):
                    st.markdown(
                        f"""
                        **🟢 做空（敲內盤買一進場）**
                        - **進場價**：`{sh_live['now_entry']:.2f} {unit_p_str}`
                        - **💰 賺錢點（跌 3 Tick）**：**`{sh_live['profit_3tick']:.2f} {unit_p_str}`**（扣稅費後單{unit_w}約 **`{pnl_3t_short:+,} 元`**）
                        - **🛑 停損點 (SL)**：`{sh_live['now_sl']:.2f} {unit_p_str}` ｜ **🎯 停利點 (TP)**：`{sh_live['now_tp']:.2f} {unit_p_str}`
                        """
                    )

        render_daytrade_live_orderbook_and_positions()

        st.divider()

        col_short, col_long = st.columns(2)
        with col_short:
            sh = dt_result["short"]
            badge_s = "⭐ 【系統優先推薦】" if dt_result["primary_side"] == "SHORT" else "🔄 【反彈轉弱備案】"
            st.markdown(f"### 🟢 做空操作指南（當沖先賣後買） {badge_s}")

            win_s = calc_position_pnl({"code": selected_code, "side": "做空", "entry_price": sh["now_entry"], "qty": 1, "is_daytrade": True}, sh["now_tp"], fee_disc)["net_pnl"]
            loss_s = calc_position_pnl({"code": selected_code, "side": "做空", "entry_price": sh["now_entry"], "qty": 1, "is_daytrade": True}, sh["now_sl"], fee_disc)["net_pnl"]

            with st.container(border=True):
                st.markdown(f"#### 方案 A：依買一價直接放空（進場 `{sh['now_entry']:.2f}`）")
                st.markdown(
                    f"""
                    - **進場限價**：**`{sh['now_entry']:.2f} {unit_p_str}`** ｜ **💰 賺錢點(-3T)**：**`{sh['profit_3tick']:.2f} {unit_p_str}`**
                    - **停損價 (SL)**：**`{sh['now_sl']:.2f} {unit_p_str}`**（虧損 `{(sh['now_sl']-sh['now_entry'])/sh['now_entry']*100:+.2f}%` ｜ 單{unit_w}約 `{loss_s:+,} 元`）
                    - **停利價 (TP)**：**`{sh['now_tp']:.2f} {unit_p_str}`**（獲利 `{(sh['now_entry']-sh['now_tp'])/sh['now_entry']*100:+.2f}%` ｜ 單{unit_w}約 `{win_s:+,} 元`）
                    """
                )
                st.caption(f"📌 **停損標準**：{sh['sl_reason']}")
                st.caption(f"🎯 **停利標準**：{sh['tp_reason']}")
                if st.button(f"⚡ 一鍵按方案 A 模擬做空 1 {unit_w}", key="btn_short_now", use_container_width=True):
                    place_quick_order("做空", sh["now_entry"], sh["now_sl"], sh["now_tp"], "當沖助手-買一順勢空")

            with st.container(border=True):
                st.markdown("#### 方案 B：掛限價單等反彈再空（較安全、不追低）")
                st.markdown(
                    f"""
                    - **掛單限價**：**`{sh['limit_entry']:.2f} {unit_p_str}`**（預掛空單等待反彈成交）
                    - **停損價 (SL)**：**`{sh['limit_sl']:.2f} {unit_p_str}`** ｜ **停利價 (TP)**：**`{sh['limit_tp']:.2f} {unit_p_str}`**
                    """
                )
                st.caption(f"📌 **操作標準**：{sh['limit_desc']}")
                if st.button(f"📝 一鍵按方案 B 限價模擬做空 1 {unit_w}", key="btn_short_lim", use_container_width=True):
                    place_quick_order("做空", sh["limit_entry"], sh["limit_sl"], sh["limit_tp"], "當沖助手-反彈限價空")

        with col_long:
            lg = dt_result["long"]
            badge_l = "⭐ 【系統優先推薦】" if dt_result["primary_side"] == "LONG" else "🔄 【止跌反彈備案】"
            st.markdown(f"### 🔴 做多操作指南（低買高賣） {badge_l}")

            win_l = calc_position_pnl({"code": selected_code, "side": "做多", "entry_price": lg["now_entry"], "qty": 1, "is_daytrade": True}, lg["now_tp"], fee_disc)["net_pnl"]
            loss_l = calc_position_pnl({"code": selected_code, "side": "做多", "entry_price": lg["now_entry"], "qty": 1, "is_daytrade": True}, lg["now_sl"], fee_disc)["net_pnl"]

            with st.container(border=True):
                st.markdown(f"#### 方案 A：依賣一價直接做多（進場 `{lg['now_entry']:.2f}`）")
                st.markdown(
                    f"""
                    - **進場限價**：**`{lg['now_entry']:.2f} {unit_p_str}`** ｜ **💰 賺錢點(+3T)**：**`{lg['profit_3tick']:.2f} {unit_p_str}`**
                    - **停損價 (SL)**：**`{lg['now_sl']:.2f} {unit_p_str}`**（虧損 `{(lg['now_sl']-lg['now_entry'])/lg['now_entry']*100:+.2f}%` ｜ 單{unit_w}約 `{loss_l:+,} 元`）
                    - **停利價 (TP)**：**`{lg['now_tp']:.2f} {unit_p_str}`**（獲利 `{(lg['now_tp']-lg['now_entry'])/lg['now_entry']*100:+.2f}%` ｜ 單{unit_w}約 `{win_l:+,} 元`）
                    """
                )
                st.caption(f"📌 **停損標準**：{lg['sl_reason']}")
                st.caption(f"🎯 **停利標準**：{lg['tp_reason']}")
                if st.button(f"⚡ 一鍵按方案 A 模擬做多 1 {unit_w}", key="btn_long_now", use_container_width=True):
                    place_quick_order("做多", lg["now_entry"], lg["now_sl"], lg["now_tp"], "當沖助手-賣一做多")

            with st.container(border=True):
                st.markdown(f"#### 方案 B：{lg['limit_label']}（等條件觸發再進場）")
                st.markdown(
                    f"""
                    - **掛單限價**：**`{lg['limit_entry']:.2f} {unit_p_str}`**（條件到位再進場）
                    - **停損價 (SL)**：**`{lg['limit_sl']:.2f} {unit_p_str}`** ｜ **停利價 (TP)**：**`{lg['limit_tp']:.2f} {unit_p_str}`**
                    """
                )
                st.caption(f"📌 **操作標準**：{lg['limit_desc']}")
                if st.button(f"📝 一鍵按方案 B 限價模擬做多 1 {unit_w}", key="btn_long_lim", use_container_width=True):
                    place_quick_order("做多", lg["limit_entry"], lg["limit_sl"], lg["limit_tp"], f"當沖助手-{lg['limit_label']}")

        st.plotly_chart(
            plot_intraday_chart(df_5m, cdp_levels, f"{selected_code} {selected_name}"),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )

# ==========================================
# 分頁 2：📊 即時盤勢與日線指標
# ==========================================
with tab_daily:
    col_chart, col_side = st.columns([3, 1.25])

    with col_chart:
        st.plotly_chart(
            plot_daily_chart(df_daily, daily_gaps, f"{selected_code} {selected_name}"),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )

    with col_side:
        st.subheader("🔔 日線指標與缺口提示")
        alerts = analyze_daily_signals(df_daily, daily_gaps, live_price, is_futures=selected_is_fut)
        for kind, msg in alerts:
            if kind == "bull":
                st.error(msg)
            elif kind == "bear":
                st.success(msg)
            elif kind == "warn":
                st.warning(msg)
            else:
                st.info(msg)

        @st.fragment(run_every=run_every_sec)
        def render_live_orderbook_tab2():
            st.subheader("📋 即時最佳五檔")
            rt_ob = get_unified_realtime(selected_code, selected_market, use_shioaji, contract_pref)
            bids = rt_ob.get("bids", [])
            asks = rt_ob.get("asks", [])
            if bids or asks:
                rows = []
                for i in range(max(len(bids), len(asks))):
                    b_p, b_v = bids[i] if i < len(bids) else ("", "")
                    a_p, a_v = asks[i] if i < len(asks) else ("", "")
                    rows.append({"委買量": b_v, "委買價": b_p, "委賣價": a_p, "委賣量": a_v})
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            else:
                st.caption("目前非盤中時段或暫無五檔委託資料。")

        render_live_orderbook_tab2()

# ==========================================
# 分頁 3：🔮 盤後觀察（方向推論・三大法人・融資維持率・融資散戶・券商分點前15大明細・目標價）
# ==========================================
with tab_after:
    st.subheader(f"🔮 {selected_code} {selected_name} 盤後籌碼觀察與多週期目標推論")

    chips_data = fetch_post_market_chips(selected_code)
    tdcc_data = fetch_tdcc_retail_ratio(selected_code)
    broker_1d = fetch_broker_branches(selected_code, days_back=1)
    pm_res = build_post_market_forecast(
        df_daily, chips_data, tdcc_data, broker_1d, daily_gaps, live_price, is_futures=selected_is_fut
    )

    if pm_res["direction_color"] == "bull":
        st.error(f"### {pm_res['direction_title']}（綜合籌碼技術評分：{pm_res['total_bias']:+d} 分）")
    elif pm_res["direction_color"] == "bear":
        st.success(f"### {pm_res['direction_title']}（綜合籌碼技術評分：{pm_res['total_bias']:+d} 分）")
    else:
        st.info(f"### {pm_res['direction_title']}（綜合籌碼技術評分：{pm_res['total_bias']:+d} 分）")

    if selected_is_fut:
        fut_oi = chips_data.get("fut_oi", {})
        fc1, fc2, fc3, fc4 = st.columns(4)
        fc1.metric("🌐 外資台指期未平倉", f"{fut_oi.get('外資', 0):+,} 口" if fut_oi else "盤後更新中")
        fc2.metric("🏦 投信台指期未平倉", f"{fut_oi.get('投信', 0):+,} 口" if fut_oi else "盤後更新中")
        fc3.metric("⚡ 自營商台指期未平倉", f"{fut_oi.get('自營商', 0):+,} 口" if fut_oi else "盤後更新中")
        fc4.metric("🏛️ 三大法人期貨淨口數", f"{fut_oi.get('三大法人合計', 0):+,} 口" if fut_oi else "盤後更新中")
        with st.container(border=True):
            st.markdown("#### 📌 台指期籌碼明細解讀")
            st.markdown(f"- **🏛️ 期貨未平倉水位**：{pm_res['inst_summary_txt']}")
            st.caption(f"💡 {pm_res['broker_note']}")
    else:
        margin_maint_info = estimate_stock_margin_maintenance(
            df_daily, chips_data.get("margin", pd.DataFrame()), selected_market, live_price
        )
        c_inst, c_marg, c_maint, c_ret, c_brk = st.columns(5)
        c_inst.metric(
            "🏛️ 三大法人今日買賣超",
            f"{pm_res['inst_1d_net']:+,.0f} 張",
            f"近5日累計：{pm_res['inst_5d_net']:+,.0f} 張",
            delta_color="inverse" if pm_res["inst_1d_net"] != 0 else "off",
        )
        c_marg.metric(
            "💳 今日融資增減",
            f"{pm_res['margin_1d']:+,.0f} 張",
            f"近5日融資：{pm_res['margin_5d']:+,.0f} 張",
            delta_color="inverse" if pm_res["margin_1d"] != 0 else "off",
        )
        if margin_maint_info["available"]:
            c_maint.metric(
                "🛡️ 推估融資維持率",
                f"{margin_maint_info['ratio_pct']:.2f}%",
                f"120%追繳線：{margin_maint_info['call_price_120']:.2f} 元",
                delta_color="off",
            )
        else:
            c_maint.metric("🛡️ 推估融資維持率", "無融資餘額", "無追繳壓力", delta_color="off")

        c_ret.metric(
            "👥 散戶籌碼動向",
            f"{tdcc_data.get('retail_pct', 'N/A')}% 散戶持股" if tdcc_data else ("融資追價中" if pm_res["margin_5d"] > 0 else "融資退場中"),
            f"大戶持股：{tdcc_data.get('big_pct', 'N/A')}%" if tdcc_data else "集保週更數據",
            delta_color="off",
        )
        c_brk.metric(
            "🏢 前15大分點主力集中度",
            f"{pm_res['conc_pct']:+.2f}%",
            f"前15大分點淨差額：{pm_res['main_net_lots']:+,} 張",
            delta_color="inverse" if pm_res["conc_pct"] != 0 else "off",
        )

        with st.container(border=True):
            st.markdown("#### 📌 盤後籌碼明細解讀")
            st.markdown(f"- **🏛️ 三大法人買賣**：{pm_res['inst_summary_txt']}")
            st.markdown(f"- **🛡️ 個股融資維持率**：{margin_maint_info['detail']}")
            st.markdown(f"- **💳 融資增減與散戶動向**：**{pm_res['retail_status']}** — {pm_res['retail_detail']}")
            st.markdown(f"- **🏢 券商分點與主力動向**：{pm_res['broker_verdict']}")
            st.caption(f"💡 {pm_res['broker_note']}")

        st.divider()

        st.markdown(f"### 🏢 {selected_code} {selected_name} 券商分點買賣超明細（前 15 大主力分點）")
        brk_period_label = st.radio(
            "選擇券商分點統計區間",
            ["最新交易日 (1日)", "近 5 個交易日", "近 10 個交易日", "近 20 個交易日"],
            horizontal=True,
            key="broker_period_radio",
        )
        days_map = {"最新交易日 (1日)": 1, "近 5 個交易日": 5, "近 10 個交易日": 10, "近 20 個交易日": 20}
        sel_days = days_map[brk_period_label]
        brk_view = broker_1d if sel_days == 1 else fetch_broker_branches(selected_code, days_back=sel_days)

        if brk_view and brk_view.get("ok"):
            b_sum = brk_view["summary"]
            forces = classify_broker_forces(brk_view["buy_df"], brk_view["sell_df"])
            if brk_view.get("date_label"):
                st.caption(f"📅 資料統計日期：`{brk_view['date_label']}`")

            bm1, bm2, bm3, bm4, bm5 = st.columns(5)
            bm1.metric("🔴 前15大買超合計", f"{b_sum['total_buy_net']:,} 張", f"均買成本：{b_sum['avg_buy_cost']} 元")
            bm2.metric("🟢 前15大賣超合計", f"{b_sum['total_sell_net']:,} 張", f"均賣成本：{b_sum['avg_sell_cost']} 元")
            bm3.metric("🌐 外資券商分點淨額", f"{forces['foreign_net']:+,} 張", delta_color="inverse" if forces["foreign_net"] != 0 else "off")
            bm4.metric("⚡ 隔日沖/主力分點淨額", f"{forces['hot_net']:+,} 張", delta_color="inverse" if forces["hot_net"] != 0 else "off")
            bm5.metric("🏦 官股行庫分點淨額", f"{forces['gov_net']:+,} 張", delta_color="inverse" if forces["gov_net"] != 0 else "off")

            tbl_b_col, tbl_s_col = st.columns(2)
            with tbl_b_col:
                st.markdown("#### 🔴 買超前 15 大券商分點")
                styled_buy = format_broker_table_with_retail_tag(brk_view["buy_df"], "買超券商分點")
                st.dataframe(styled_buy, use_container_width=True, hide_index=True, height=460)
            with tbl_s_col:
                st.markdown("#### 🟢 賣超前 15 大券商分點")
                styled_sell = format_broker_table_with_retail_tag(brk_view["sell_df"], "賣超券商分點")
                st.dataframe(styled_sell, use_container_width=True, hide_index=True, height=460)

            st.plotly_chart(
                plot_broker_top10_chart(brk_view["buy_df"], brk_view["sell_df"], f"{selected_code} {selected_name} ({brk_period_label})"),
                use_container_width=True,
                config=PLOTLY_CONFIG,
            )
        else:
            st.warning(
                f"暫時無法從分點日報表伺服器取得 `{selected_code}` 的分點明細（可能為盤中尚未結算或網路連線限制），"
                f"可先點擊外部查詢：[玩股網主力分點](https://www.wantgoo.com/stock/{selected_code}/major-investors/main-trend) ｜ "
                f"[嗨投資券商分點](https://histock.tw/stock/broker.aspx?no={selected_code})"
            )

    st.divider()

    st.markdown("### 🎯 5 日 / 10 日 / 20 日 / 30 日 / 3 個月推論目標價表")
    col_tbl, col_fan = st.columns([1.3, 1.1])

    with col_tbl:
        show_f_cols = ["推論週期", "目前現價", "基準推論目標價", "預估漲跌幅", "樂觀多頭目標價", "保守防守支撐價", "推論技術與籌碼依據"]
        st.dataframe(pm_res["forecast_df"][show_f_cols], use_container_width=True, hide_index=True)
        st.caption("註：目標區間係依據近 14 日 ATR 波動率、20 日均線趨勢斜率、三大法人動向與未回補缺口壓力支撐推算，供波段規劃參考。")

    with col_fan:
        st.plotly_chart(
            plot_target_price_fan(pm_res["forecast_df"], live_price, f"{selected_code} {selected_name}"),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )

    inst_df = chips_data.get("inst", pd.DataFrame())
    margin_df = chips_data.get("margin", pd.DataFrame())
    if not selected_is_fut and (not inst_df.empty or not margin_df.empty):
        st.divider()
        st.markdown("### 📊 近期三大法人買賣超與融資增減走勢（單位：張）")
        ch_c1, ch_c2 = st.columns(2)
        with ch_c1:
            if not inst_df.empty:
                fig_inst = go.Figure()
                for col_name, clr in [("外資", "#42A5F5"), ("投信", "#ef5350"), ("自營商", "#FFA726")]:
                    fig_inst.add_trace(go.Bar(x=inst_df.index.tolist(), y=inst_df[col_name], name=col_name, marker_color=clr))
                fig_inst.update_layout(
                    title="三大法人每日買賣超（張）",
                    barmode="group",
                    height=320,
                    template="plotly_dark",
                    margin=dict(l=10, r=10, t=40, b=10),
                )
                st.plotly_chart(fig_inst, use_container_width=True)
        with ch_c2:
            if not margin_df.empty:
                fig_mg = go.Figure()
                mg_colors = ["#ef5350" if v >= 0 else "#26a69a" for v in margin_df["融資增減"]]
                fig_mg.add_trace(go.Bar(x=margin_df.index.tolist(), y=margin_df["融資增減"], name="融資增減(張)", marker_color=mg_colors))
                fig_mg.update_layout(
                    title="每日融資增減變化（張）",
                    height=320,
                    template="plotly_dark",
                    margin=dict(l=10, r=10, t=40, b=10),
                )
                st.plotly_chart(fig_mg, use_container_width=True)

# ==========================================
# 分頁 4：🤖 AI 自動代操控制台
# ==========================================
with tab_auto:
    st.subheader("🤖 AI 自動化代操控制台（支援台指期日夜盤＋個股・純模擬倉零風險）")
    st.info(
        "🛡️ **安全聲明**：本自動代操引擎僅操作你的**本機虛擬模擬倉**，絕不會向永豐證券送出任何真實委託單。\n"
        "📏 **內建級距硬性風控**：大台指最高 **2 口** ｜ 小台指最高 **4 口** ｜ 股價 `< 100` 元最高 **5 張** ｜ `100~999` 元最高 **3 張** ｜ `≥ 1,000` 元最高 **1 張**。"
    )

    auto_cfg = st.session_state.paper["auto_config"]
    default_watch_labels = [code_to_label[c] for c in auto_cfg.get("watchlist", []) if c in code_to_label]

    with st.container(border=True):
        ac1, ac2 = st.columns([2, 1])
        selected_watch_labels = ac1.multiselect(
            "📌 選擇交給 AI 自動代操監控的期貨／股票池（可複選多檔）",
            options=stock_options,
            default=default_watch_labels,
        )
        new_watchlist = [lbl.split(" ")[0] for lbl in selected_watch_labels]

        new_threshold = ac2.slider(
            "觸發自動進場訊號門檻（評分絕對值）",
            min_value=15,
            max_value=75,
            value=int(auto_cfg.get("entry_threshold", 30)),
            step=5,
        )

        ac3, ac4, ac5, ac6 = st.columns([1, 1, 1.2, 1.2])
        new_allow_long = ac3.checkbox("允許自動做多", value=bool(auto_cfg.get("allow_long", True)))
        new_allow_short = ac4.checkbox("允許自動做空", value=bool(auto_cfg.get("allow_short", True)))
        new_enabled = ac5.toggle("🚀 啟動即時自動代操", value=bool(auto_cfg.get("enabled", False)))

        if (
            new_watchlist != auto_cfg.get("watchlist")
            or new_threshold != auto_cfg.get("entry_threshold")
            or new_allow_long != auto_cfg.get("allow_long")
            or new_allow_short != auto_cfg.get("allow_short")
            or new_enabled != auto_cfg.get("enabled")
        ):
            auto_cfg["watchlist"] = new_watchlist
            auto_cfg["entry_threshold"] = new_threshold
            auto_cfg["allow_long"] = new_allow_long
            auto_cfg["allow_short"] = new_allow_short
            auto_cfg["enabled"] = new_enabled
            save_paper_account(st.session_state.paper)

        if ac6.button("⚡ 立即執行一輪掃描測試", use_container_width=True, type="primary"):
            triggered = run_auto_trader_cycle(st.session_state.paper, stocks_dict, use_shioaji, contract_pref)
            if triggered:
                st.success(f"本輪掃描完成，已自動執行 {len(triggered)} 筆交易！請至右側「📋 自動代操買賣依據」分頁查看完整原因與依據。")
            else:
                st.warning("本輪掃描完成：自選池目前訊號未達門檻（或已持有部位／可用資金不足），暫無新動作。可調低「訊號門檻」測試自動進場。")

    st.markdown("### 📡 監控池即時評分與資金配置預覽")
    if not new_watchlist:
        st.warning("請先在上方選擇至少 1 檔標的加入監控池。")
    else:
        acc_preview = compute_account_summary(st.session_state.paper, selected_code, live_price, use_shioaji, contract_pref)
        held_map = {p["code"]: p for p in st.session_state.paper["positions"]}
        preview_rows = []
        for w_code in new_watchlist:
            w_info = stocks_dict.get(w_code)
            if not w_info:
                continue
            w_is_fut = is_futures_code(w_code)
            w_unit = get_unit_label(w_code)
            rt_w = get_unified_realtime(w_code, w_info["market"], use_shioaji, contract_pref)
            df_5m_w = fetch_kline_data(w_code, w_info["market"], period="5d", interval="5m", contract_pref=contract_pref)
            p_w = rt_w.get("price") or (float(df_5m_w["Close"].iloc[-1]) if df_5m_w is not None and not df_5m_w.empty else 0.0)
            if p_w <= 0:
                continue
            tier_max, _ = get_tier_max_lots(p_w, w_code)
            score_w = 0
            state_txt = "觀察中"
            rec_lots_txt = "-"
            if df_5m_w is not None and not df_5m_w.empty:
                dt_w = evaluate_daytrade_strategy(add_intraday_indicators(df_5m_w), {}, rt_w, p_w, is_futures=w_is_fut)
                score_w = dt_w["score"]
                sz = compute_optimal_auto_lots(
                    p_w,
                    score_w if score_w != 0 else new_threshold,
                    acc_preview["available_cash"],
                    acc_preview["initial_cash"],
                    len(new_watchlist),
                    len(st.session_state.paper["positions"]),
                    1.6,
                    code=w_code,
                )
                rec_lots_txt = f"{sz['lots']} {w_unit}（預計 {sz.get('est_capital', 0):,} 元）" if sz["lots"] > 0 else "資金不足"

            if w_code in held_map:
                hp = held_map[w_code]
                state_txt = f"持倉中（{hp['side']} {hp['qty']} {w_unit} @ {hp['entry_price']:.2f}）"
            elif score_w >= new_threshold and new_allow_long:
                state_txt = "🟢 達標：準備自動做多"
            elif score_w <= -new_threshold and new_allow_short:
                state_txt = "🔴 達標：準備自動做空"

            preview_rows.append(
                {
                    "標的": f"{w_code} {w_info['name']}",
                    "即時現價": f"{p_w:,.0f} 點" if w_is_fut else f"{p_w:.2f} 元",
                    "級距最高上限": f"{tier_max} {w_unit}",
                    "多空評分": f"{score_w:+d} 分",
                    "資金最佳化建議": rec_lots_txt,
                    "AI 監控狀態": state_txt,
                }
            )
        if preview_rows:
            st.dataframe(pd.DataFrame(preview_rows), use_container_width=True, hide_index=True)

# ==========================================
# 分頁 5：📋 自動代操買賣依據（獨立日誌頁面）
# ==========================================
with tab_audit:
    st.subheader("📋 自動代操買入／賣出行動與決策依據（獨立審計日誌頁）")
    st.caption("每一筆由 AI 自動代操執行的買進做多、賣出做空、停利、停損或訊號反轉平倉，皆完整記錄當時的技術指標與資金配置依據。")

    logs = st.session_state.paper.get("auto_logs", [])
    f_col1, f_col2, f_col3 = st.columns([1.2, 1.2, 1])
    filter_action = f_col1.selectbox("篩選行動類型", ["全部行動", "買進做多", "賣出做空", "平倉賣出/買回"])
    all_log_codes = ["全部標的"] + sorted(list({f"{lg['code']} {lg['name']}" for lg in logs}))
    filter_stock = f_col2.selectbox("篩選標的", all_log_codes)
    if f_col3.button("🗑️ 清空歷史決策日誌", use_container_width=True):
        st.session_state.paper["auto_logs"] = []
        save_paper_account(st.session_state.paper)
        st.rerun()

    filtered_logs = []
    for lg in logs:
        if filter_action != "全部行動" and lg.get("action_type") != filter_action:
            continue
        if filter_stock != "全部標的" and f"{lg['code']} {lg['name']}" != filter_stock:
            continue
        filtered_logs.append(lg)

    if not filtered_logs:
        st.info("目前尚無符合條件的自動代操行動紀錄。請至「🤖 AI 自動代操控制台」啟動自動代操或點擊「立即執行一輪掃描測試」。")
    else:
        for lg in filtered_logs:
            u_lg = get_unit_label(lg["code"])
            with st.container(border=True):
                h1, h2, h3 = st.columns([2.2, 1.2, 1.2])
                h1.markdown(f"### {lg['action_title']} ｜ **{lg['code']} {lg['name']}**")
                h2.markdown(f"🕒 **執行時間**：`{lg['timestamp']}`")
                if lg.get("net_pnl") is not None:
                    pnl_c = "red" if lg["net_pnl"] > 0 else ("green" if lg["net_pnl"] < 0 else "gray")
                    h3.markdown(f"💵 **結算淨損益**：:{pnl_c}[**{lg['net_pnl']:+,} 元 ({lg['roi']:+.2f}%)**]")
                else:
                    h3.markdown(f"🏷️ **成交價／數量**：`{lg['price']:.2f}` × `{lg['qty']}` {u_lg}")

                st.markdown(f"#### 💡 1. 為何有這次行動（決策結論）\n{lg['why']}")
                st.markdown(f"#### 💰 2. 數量與資金總量配置依據（收入最大化風控）\n{lg['capital_reason']}")

                snap = lg.get("indicator_snapshot", {})
                if snap:
                    st.markdown("#### 📊 3. 執行當下技術面與風控參數快照")
                    snap_cols = st.columns(min(4, max(1, len(snap))))
                    for idx_s, (k_s, v_s) in enumerate(snap.items()):
                        snap_cols[idx_s % len(snap_cols)].markdown(f"- **{k_s}**：`{v_s}`")

                bullets = lg.get("evidence_bullets", [])
                if bullets:
                    with st.expander("🔍 展開觸發當下完整技術指標明細依據", expanded=False):
                        for b in bullets:
                            st.markdown(f"- {b}")

# ==========================================
# 分頁 6：💰 虛擬下單倉（完整帳務與歷史績效曲線）
# ==========================================
with tab_paper:
    paper = st.session_state.paper
    unit_w = get_unit_label(selected_code)
    st.subheader("💰 虛擬下單與指標實測模擬倉（支援台指期日夜盤口數＋個股張數）")

    with st.expander(f"📝 手動自訂{unit_w}數／價格下單：{selected_code} {selected_name}（現價 {live_price:.2f}）", expanded=False):
        default_side = 1 if (dt_result and dt_result["primary_side"] == "SHORT") else 0
        oc1, oc2, oc3, oc4 = st.columns(4)
        order_side = oc1.selectbox("交易方向", ["做多", "做空"], index=default_side)
        is_dt = oc2.checkbox("當沖交易（證交稅減半／期貨當沖）", value=True)
        tier_cap_now, _ = get_tier_max_lots(live_price, selected_code)
        order_qty = oc3.number_input(f"{unit_w}數（建議上限 {tier_cap_now} {unit_w}）", min_value=1, max_value=100, value=1, step=1)
        order_price = oc4.number_input(
            "成交價格",
            min_value=1.0 if selected_is_fut else 0.01,
            value=float(live_price),
            step=get_tw_tick_size(live_price, is_futures=selected_is_fut),
        )

        if dt_result:
            plan = dt_result["long"] if order_side == "做多" else dt_result["short"]
            default_sl, default_tp = float(plan["now_sl"]), float(plan["now_tp"])
        else:
            default_sl = round_tw_tick(order_price * (0.985 if order_side == "做多" else 1.015), is_futures=selected_is_fut)
            default_tp = round_tw_tick(order_price * (1.025 if order_side == "做多" else 0.975), is_futures=selected_is_fut)

        oc5, oc6, oc7 = st.columns([1, 1, 1.5])
        sl_price = oc5.number_input("設定停損價 (SL)", min_value=0.0, value=default_sl, step=get_tw_tick_size(order_price, is_futures=selected_is_fut))
        tp_price = oc6.number_input("設定停利價 (TP)", min_value=0.0, value=default_tp, step=get_tw_tick_size(order_price, is_futures=selected_is_fut))
        note = oc7.text_input("進場依據備註", value=dt_result["headline"] if dt_result else "")

        req_capital = get_unit_required_capital(selected_code, order_price) * int(order_qty)
        acc_now = compute_account_summary(paper, selected_code, live_price, use_shioaji, contract_pref)
        cap_label = "保證金" if selected_is_fut else "資金"
        st.caption(f"本筆預計佔用{cap_label}：**{req_capital:,} 元** ｜ 下單後預估剩餘可用資金：**{acc_now['available_cash'] - req_capital:,} 元**")

        if st.button("✅ 送出模擬委託單（立即成交）", type="primary"):
            if req_capital > acc_now["available_cash"]:
                st.error(f"可用資金不足！目前可用資金為 {acc_now['available_cash']:,} 元，本筆需要 {req_capital:,} 元。")
            else:
                new_pos = {
                    "id": datetime.now().strftime("%Y%m%d%H%M%S%f"),
                    "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "code": selected_code,
                    "name": selected_name,
                    "market": selected_market,
                    "side": order_side,
                    "qty": int(order_qty),
                    "entry_price": float(order_price),
                    "sl": float(sl_price),
                    "tp": float(tp_price),
                    "is_daytrade": bool(is_dt),
                    "source": "手動",
                    "note": note,
                }
                paper["positions"].append(new_pos)
                save_paper_account(paper)
                st.rerun()

    hist = paper["history"]
    wins = [h["net_pnl"] for h in hist if h["net_pnl"] > 0]
    losses = [h["net_pnl"] for h in hist if h["net_pnl"] <= 0]
    win_rate = (len(wins) / len(hist) * 100) if hist else 0.0
    profit_factor = (sum(wins) / abs(sum(losses))) if losses and sum(losses) != 0 else (float("inf") if wins else 0.0)

    st.markdown("### 📊 歷史已平倉績效統計（含手動與 AI 自動代操）")
    k1, k2, k3 = st.columns(3)
    k1.metric("總交易筆數", f"{len(hist)} 筆")
    k2.metric("交易勝率", f"{win_rate:.1f}% ({len(wins)}勝/{len(losses)}敗)")
    k3.metric("獲利因子 (PF)", f"{profit_factor:.2f}" if profit_factor != float("inf") else "∞")

    if hist:
        df_hist = pd.DataFrame(hist)
        df_hist["累計損益"] = df_hist["net_pnl"].cumsum()
        if "source" not in df_hist.columns:
            df_hist["source"] = "手動"

        fig_eq = go.Figure()
        fig_eq.add_trace(
            go.Scatter(
                x=list(range(1, len(df_hist) + 1)),
                y=df_hist["累計損益"],
                mode="lines+markers",
                name="累計淨損益",
                line=dict(color="#FFA726", width=2.5),
            )
        )
        fig_eq.update_layout(
            title="模擬倉累計損益曲線（單位：新台幣）",
            xaxis_title="交易筆數",
            yaxis_title="累計淨損益 (元)",
            height=300,
            template="plotly_dark",
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig_eq, use_container_width=True)

        show_cols = [c for c in ["exit_time", "source", "code", "name", "side", "qty", "entry_price", "exit_price", "fees", "tax", "net_pnl", "roi", "note"] if c in df_hist.columns]
        st.dataframe(df_hist[show_cols], use_container_width=True, hide_index=True)

        dl_col, rst_col = st.columns([1, 1])
        dl_col.download_button(
            "📥 匯出交易紀錄 (CSV)",
            data=df_hist.to_csv(index=False).encode("utf-8-sig"),
            file_name="tw_paper_trading_log.csv",
            mime="text/csv",
        )
        if rst_col.button("🗑️ 重置模擬倉帳戶"):
            if os.path.exists(PAPER_FILE):
                os.remove(PAPER_FILE)
            st.session_state.paper = load_paper_account()
            st.rerun()