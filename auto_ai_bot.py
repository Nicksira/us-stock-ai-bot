import html
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf
from dotenv import load_dotenv
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import precision_score
from sklearn.model_selection import TimeSeriesSplit

from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import (
    OrderClass,
    OrderSide,
    OrderStatus,
    OrderType,
    QueryOrderStatus,
    TimeInForce,
)
from alpaca.trading.requests import (
    GetOrdersRequest,
    MarketOrderRequest,
    ReplaceOrderRequest,
    StopLossRequest,
    TakeProfitRequest,
)

warnings.filterwarnings("ignore")

# ==============================================================================
# ค่ามาตรฐานระดับโปรดักชัน V4.0 (AI News Filter + Safe-Haven Rotation + Self-Learning)
# ==============================================================================
_UNIVERSE: Dict[str, str] = {
    "NVDA": "Tech", "MSFT": "Tech", "AAPL": "Tech", "AVGO": "Tech",
    "META": "Consumer", "AMZN": "Consumer", "COST": "Consumer", "WMT": "Consumer",
    "JPM": "Finance", "V": "Finance", "GS": "Finance",
    "LLY": "Health", "UNH": "Health",
    "GE": "Industrial", "CAT": "Industrial", "XOM": "Energy",
}
_SAFE_HAVENS: Dict[str, str] = {
    "GLD": "ทองคำ (Gold ETF)",
    "TLT": "พันธบัตรสหรัฐฯ 20Y+ (TLT)",
    "SGOV": "พันธบัตรระยะสั้น 0-3M (พักเงินปลอดภัย)",
}
_BENCHMARK = "SPY"

# พารามิเตอร์ AI & Triple Barrier (ถูกอัปเดตอัตโนมัติได้จาก data/learned_config.json)
_HORIZON_DAYS = 10
_SL_ATR = 1.5
_TP_ATR = 3.0
_TRAIL_TRIGGER_ATR = 1.5
_TRAIL_DIST_ATR = 1.2
_MIN_AI_PROB = 0.58
_MIN_PAST_ACC = 0.48
_MIN_PAST_SIGNALS = 5
_RECENCY_DECAY = 1.5

_CHAMPION_NAME = "Balanced_V32"
_SYMBOL_ADJ: Dict[str, float] = {}
_MODEL_PARAMS: Dict[str, object] = {
    "max_iter": 120,
    "max_depth": 3,
    "learning_rate": 0.04,
    "min_samples_leaf": 20,
    "l2_regularization": 1.5,
}

# พารามิเตอร์เกราะป้องกัน (Anti-Whipsaw & Gap Guard)
_VIX_CAUTION = 20.0
_VIX_BLOCK = 25.0
_VIX_SPIKE_CAUTION = 12.0
_VIX_SPIKE_BLOCK = 20.0
_MAX_OVERNIGHT_GAP = 0.03
_MAX_ATR_PCT = 0.055
_LOSS_STREAK_LIMIT = 3
_COOLDOWN_DAYS = 3

# พารามิเตอร์ข่าวร้าย (ขั้นที่ 4) และโหมดหลบภัย (ขั้นที่ 5)
_NEWS_BLOCK_SCORE = -0.45      # คะแนนข่าว <= -0.45 ให้บล็อกการซื้อทันที
_SAFE_HAVEN_ALLOC = 0.50       # สัดส่วนพอร์ตจำลอง Alpaca ที่โยกเข้าสินทรัพย์หลบภัยช่วง RISK_OFF

# พารามิเตอร์บริหารความเสี่ยงพอร์ต
_RISK_PER_TRADE = 0.01
_MAX_PER_STOCK = 0.15
_MAX_POSITIONS = 4
_MAX_PER_SECTOR = 2
_MAX_CORRELATION = 0.75
_EARNINGS_BLACKOUT_DAYS = 5
_DAILY_KILL_SWITCH = -0.02
_DRIFT_WINDOW = 10
_DRIFT_MIN_WINRATE = 0.25

# ค่าตั้งต้นสำหรับโพยซื้อเศษหุ้นในแอปไทย
_DEFAULT_CAPITAL_THB = 5000.0
_DEFAULT_MY_MAX_SLOTS = 2
_FALLBACK_USD_THB = 34.0
_THAI_MIN_TP_PCT = 4.0
_THAI_FEE_FX_DRAG = 0.008
_THAI_MAX_CHASE_PCT = 0.015

_DATA_DIR = Path("data")
_STATE_FILE = _DATA_DIR / "bot_state.json"
_PORTFOLIO_CSV = _DATA_DIR / "portfolio_history.csv"
_TRADES_CSV = _DATA_DIR / "closed_trades.csv"
_LEARNED_CONFIG_FILE = _DATA_DIR / "learned_config.json"
_PRED_LOG_CSV = _DATA_DIR / "prediction_log.csv"

_FEATURES = [
    "ret_1d", "ret_5d", "ret_20d",
    "dist_ema20", "dist_ema50", "dist_ema200",
    "ema_spread", "rsi14", "adx14",
    "atr_pct", "bb_pos", "rvol20",
    "body_ratio", "rs_spy_20d", "spy_trend",
]

# คำสำคัญข่าวลบแรงสำหรับระบบสำรอง (ทำงานทันทีแม้ยังไม่ได้ใส่ GEMINI_API_KEY)
_SEVERE_NEG_KEYWORDS = [
    "sec probe", "sec investigation", "doj investigation", "antitrust", "lawsuit",
    "class action", "fraud", "accounting probe", "subpoena", "indicted",
    "guidance cut", "slashes guidance", "cuts forecast", "lowers outlook",
    "earnings miss", "revenue miss", "misses estimates", "profit warning",
    "ceo resigns", "ceo steps down", "cfo resigns", "product recall",
    "fda rejects", "clinical trial fails", "ban", "export restriction",
    "downgraded to sell", "downgrades to underperform", "bankruptcy",
    "plunges", "plummets", "tumbles", "slumps", "crashes",
]


# ==============================================================================
# 1. ENV, SELF-LEARNING CONFIG, TELEGRAM & STATE
# ==============================================================================
def load_learned_config() -> None:
    global _SL_ATR, _TP_ATR, _MIN_AI_PROB, _RECENCY_DECAY, _MODEL_PARAMS, _SYMBOL_ADJ, _CHAMPION_NAME
    if not _LEARNED_CONFIG_FILE.exists():
        return
    try:
        cfg = json.loads(_LEARNED_CONFIG_FILE.read_text(encoding="utf-8"))
        _CHAMPION_NAME = str(cfg.get("champion_name") or _CHAMPION_NAME)
        _SL_ATR = float(cfg.get("sl_atr") or _SL_ATR)
        _TP_ATR = float(cfg.get("tp_atr") or _TP_ATR)
        _MIN_AI_PROB = float(cfg.get("min_ai_prob") or _MIN_AI_PROB)
        _RECENCY_DECAY = float(cfg.get("recency_decay") or _RECENCY_DECAY)
        if isinstance(cfg.get("model_params"), dict):
            _MODEL_PARAMS.update(cfg["model_params"])
        if isinstance(cfg.get("symbol_adjustments"), dict):
            _SYMBOL_ADJ = {str(k): float(v) for k, v in cfg["symbol_adjustments"].items()}
        print(f"[Brain] โหลดสมองแชมป์ล่าสุด: {_CHAMPION_NAME} (TP {_TP_ATR}x / SL {_SL_ATR}x | ปรับรายตัว {len(_SYMBOL_ADJ)} หุ้น)")
    except Exception as exc:
        print(f"[Brain] โหลด learned_config.json ไม่สำเร็จ (ใช้ค่ามาตรฐาน): {exc}")


def append_prediction_log(rows: List[dict]) -> None:
    if not rows:
        return
    cols = ["date", "symbol", "price", "atr", "live_prob", "tp_px", "sl_px", "regime", "ai_passed"]
    new_df = pd.DataFrame(rows, columns=cols)
    if _PRED_LOG_CSV.exists():
        try:
            old_df = pd.read_csv(_PRED_LOG_CSV)
            combined = pd.concat([old_df, new_df], ignore_index=True)
            combined = combined.drop_duplicates(subset=["date", "symbol"], keep="last")
            combined.to_csv(_PRED_LOG_CSV, index=False, encoding="utf-8-sig")
            return
        except Exception:
            pass
    new_df.to_csv(_PRED_LOG_CSV, index=False, encoding="utf-8-sig")


def get_float_env(name: str, default: float) -> float:
    raw = (os.getenv(name) or "").strip().replace(",", "")
    if not raw:
        return default
    try:
        val = float(raw)
        return val if val > 0 else default
    except ValueError:
        return default


def get_int_env(name: str, default: int) -> int:
    raw = (os.getenv(name) or "").strip().replace(",", "")
    if not raw:
        return default
    try:
        val = int(float(raw))
        return max(1, val)
    except ValueError:
        return default


def sync_capital_settings(state: dict, env_cap: float, env_slots: int) -> Tuple[float, int]:
    """ซิงก์ยอดทุนและจำนวนไม้ทั้งจาก GitHub Variables (แอป iPhone) และคำสั่ง /ทุน ใน Telegram"""
    last_env_cap = state.get("last_env_capital_thb")
    last_env_slots = state.get("last_env_max_slots")

    # ถ้าค่าจากแอป iPhone (GitHub Variables) มีการเปลี่ยนใหม่ ให้ยึดค่าใหม่จากแอปทันที
    if last_env_cap is None or float(last_env_cap) != env_cap:
        state["user_capital_thb"] = env_cap
        state["last_env_capital_thb"] = env_cap
    if last_env_slots is None or int(last_env_slots) != env_slots:
        state["user_max_slots"] = env_slots
        state["last_env_max_slots"] = env_slots

    cap = float(state.get("user_capital_thb") or env_cap)
    slots = int(state.get("user_max_slots") or env_slots)

    token = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (os.getenv("TELEGRAM_CHAT_ID") or "").strip()
    if not token or not chat_id:
        return cap, slots

    last_id = int(state.get("last_tg_update_id") or 0)
    url = f"https://api.telegram.org/bot{token}/getUpdates?timeout=2"
    if last_id > 0:
        url += f"&offset={last_id + 1}"

    changed = False
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for upd in data.get("result", []):
            uid = int(upd.get("update_id", 0))
            if uid > last_id:
                last_id = uid
            msg = upd.get("message") or {}
            if str(msg.get("chat", {}).get("id", "")) != chat_id:
                continue
            txt = (msg.get("text") or "").strip()
            m_cap = re.match(r"^/(?:ทุน|capital|cap|set)\s+([\d,]+(?:\.\d+)?)(?:\s+(\d+))?$", txt, re.I)
            m_slot = re.match(r"^/(?:ไม้|slots?)\s+(\d+)$", txt, re.I)
            if m_cap:
                val = float(m_cap.group(1).replace(",", ""))
                if 500 <= val <= 100_000_000:
                    cap, changed = val, True
                if m_cap.group(2) and 1 <= int(m_cap.group(2)) <= 10:
                    slots, changed = int(m_cap.group(2)), True
            elif m_slot and 1 <= int(m_slot.group(1)) <= 10:
                slots, changed = int(m_slot.group(1)), True
        state["last_tg_update_id"] = last_id
        if changed:
            state["user_capital_thb"] = cap
            state["user_max_slots"] = slots
            print(f"[Telegram Cmd] อัปเดตทุนใหม่จากแชท: ฿{cap:,.0f} | {slots} ไม้")
    except Exception as exc:
        print(f"[Telegram Cmd] เช็กคำสั่งไม่สำเร็จ: {exc}")
    return cap, slots


def fetch_usd_thb_rate() -> float:
    try:
        fx = yf.Ticker("THB=X").history(period="5d", interval="1d")
        if not fx.empty and "Close" in fx.columns:
            rate = float(fx["Close"].dropna().iloc[-1])
            if 25.0 <= rate <= 45.0:
                return round(rate, 2)
    except Exception:
        pass
    return _FALLBACK_USD_THB


def fetch_vix_metrics() -> Tuple[float, float]:
    try:
        vix = yf.Ticker("^VIX").history(period="1mo", interval="1d")
        closes = vix["Close"].dropna()
        if len(closes) >= 2:
            cur, prev = float(closes.iloc[-1]), float(closes.iloc[-2])
            chg_pct = ((cur / prev) - 1.0) * 100.0 if prev > 0 else 0.0
            return round(cur, 2), round(chg_pct, 2)
        if len(closes) == 1:
            return round(float(closes.iloc[-1]), 2), 0.0
    except Exception as exc:
        print(f"[VIX] ดึงข้อมูล ^VIX ไม่สำเร็จ (ใช้ค่ากลาง 18.0): {exc}")
    return 18.0, 0.0


def evaluate_market_regime(
    spy_df: pd.DataFrame, vix_level: float, vix_chg_pct: float
) -> Tuple[str, float, str]:
    close, high, low = spy_df["close"], spy_df["high"], spy_df["low"]
    spy_close = float(close.iloc[-1])
    ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
    ema200 = float(close.ewm(span=200, adjust=False).mean().iloc[-1])

    prev_c = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
    atr14 = tr.ewm(alpha=1 / 14, adjust=False).mean()
    up_m, dn_m = high.diff(), -low.diff()
    p_dm = pd.Series(np.where((up_m > dn_m) & (up_m > 0), up_m, 0.0), index=spy_df.index)
    m_dm = pd.Series(np.where((dn_m > up_m) & (dn_m > 0), dn_m, 0.0), index=spy_df.index)
    p_di = 100.0 * (p_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr14.replace(0, np.nan))
    m_di = 100.0 * (m_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr14.replace(0, np.nan))
    dx = 100.0 * (p_di - m_di).abs() / (p_di + m_di).replace(0, np.nan)
    spy_adx = float(dx.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1])
    dist_ema50 = (spy_close / ema50) - 1.0 if ema50 > 0 else 0.0

    if spy_close < ema200:
        return "RISK_OFF", 0.0, "ตลาดใหญ่ SPY ต่ำกว่า EMA200 (ขาลงระยะยาว)"
    if spy_close < ema50:
        return "RISK_OFF", 0.0, "SPY ต่ำกว่าเส้นแนวโน้ม EMA50"
    if vix_level >= _VIX_BLOCK:
        return "RISK_OFF", 0.0, f"ดัชนีความกลัว VIX สูงเกินเกณฑ์ ({vix_level:.1f})"
    if vix_chg_pct >= _VIX_SPIKE_BLOCK:
        return "RISK_OFF", 0.0, f"VIX พุ่งกระชากในวันเดียว {vix_chg_pct:+.1f}% (เสี่ยงช็อก)"

    caution_reasons = []
    if vix_level >= _VIX_CAUTION:
        caution_reasons.append(f"VIX โซนผันผวน ({vix_level:.1f})")
    if vix_chg_pct >= _VIX_SPIKE_CAUTION:
        caution_reasons.append(f"VIX ดีดแรง ({vix_chg_pct:+.1f}%)")
    if ema20 < ema50:
        caution_reasons.append("SPY ระยะสั้นยังไม่พ้นฐาน (EMA20 < EMA50)")
    if dist_ema50 < 0.012 and spy_adx < 18.0:
        caution_reasons.append(f"SPY ไซด์เวย์ปริ่ม EMA50 (ADX {spy_adx:.1f})")

    if caution_reasons:
        return "CAUTION", 0.5, " | ".join(caution_reasons)
    return "BULL", 1.0, f"ขาขึ้นชัดเจน (VIX {vix_level:.1f} | ADX {spy_adx:.1f})"


def send_telegram_message(html_message: str) -> None:
    token = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (os.getenv("TELEGRAM_CHAT_ID") or "").strip()
    if not token or not chat_id:
        print("[Telegram] ข้ามการส่งแจ้งเตือน (ยังไม่ได้ตั้งค่า Token/Chat ID)")
        return

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    max_len = 4000
    chunks = [html_message[i : i + max_len] for i in range(0, len(html_message), max_len)]

    for idx, chunk in enumerate(chunks, start=1):
        payload = json.dumps({
            "chat_id": chat_id, "text": chunk,
            "parse_mode": "HTML", "disable_web_page_preview": True,
        }).encode("utf-8")
        req = urllib.request.Request(
            url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                if resp.status == 200 and idx == len(chunks):
                    print("[Telegram] ส่งรายงานสรุปเข้า Telegram สำเร็จ")
        except Exception as exc:
            print(f"[Telegram] ส่งไม่สำเร็จ: {exc}")
            break


def load_state() -> dict:
    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    if _STATE_FILE.exists():
        try:
            return json.loads(_STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"open_meta": {}, "recorded_order_ids": []}


def save_state(state: dict) -> None:
    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    state["recorded_order_ids"] = state.get("recorded_order_ids", [])[-500:]
    _STATE_FILE.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def append_csv_rows(path: Path, rows: List[dict], columns: List[str]) -> None:
    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    new_df = pd.DataFrame(rows, columns=columns)
    if path.exists():
        new_df.to_csv(path, mode="a", header=False, index=False, encoding="utf-8-sig")
    else:
        new_df.to_csv(path, mode="w", header=True, index=False, encoding="utf-8-sig")


def load_or_ask_keys() -> Tuple[str, str]:
    env_path = Path(".env")
    load_dotenv(env_path)
    api_key = (os.getenv("ALPACA_API_KEY") or "").strip()
    secret_key = (os.getenv("ALPACA_SECRET_KEY") or "").strip()
    if api_key and secret_key:
        return api_key, secret_key

    if not sys.stdin.isatty():
        msg = "ไม่พบ ALPACA_API_KEY หรือ ALPACA_SECRET_KEY ใน GitHub Secrets"
        print(f"[ผิดพลาด] {msg}")
        send_telegram_message(f"🚨 <b>บอท AI V4.0 ขัดข้อง</b>\n{html.escape(msg)}")
        sys.exit(1)

    api_key = input("วาง ALPACA API KEY    : ").strip()
    secret_key = input("วาง ALPACA SECRET KEY : ").strip()
    if not api_key or not secret_key:
        sys.exit(1)
    env_path.write_text(f"ALPACA_API_KEY={api_key}\nALPACA_SECRET_KEY={secret_key}\n", encoding="utf-8")
    return api_key, secret_key


# ==============================================================================
# 2. ขั้นที่ 4: AI NEWS & SENTIMENT FILTER (Yahoo + Google News RSS + Gemini)
# ==============================================================================
def fetch_recent_headlines(symbol: str, max_items: int = 6) -> List[str]:
    headlines: List[str] = []
    seen = set()

    # แหล่งที่ 1: Yahoo Finance News
    try:
        raw_news = yf.Ticker(symbol).news or []
        for item in raw_news:
            title = ""
            if isinstance(item, dict):
                title = (item.get("title") or "").strip()
                if not title and isinstance(item.get("content"), dict):
                    title = (item["content"].get("title") or "").strip()
            if title and title.lower() not in seen:
                seen.add(title.lower())
                headlines.append(title)
            if len(headlines) >= max_items:
                break
    except Exception:
        pass

    # แหล่งที่ 2: Google News RSS (ข่าวล่าสุด 48 ชั่วโมง)
    if len(headlines) < max_items:
        try:
            q = urllib.parse.quote(f"{symbol} stock when:2d")
            rss_url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
            req = urllib.request.Request(rss_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                xml_bytes = resp.read()
            root = ET.fromstring(xml_bytes)
            for item in root.findall(".//item"):
                title = (item.findtext("title") or "").strip()
                if title and title.lower() not in seen:
                    seen.add(title.lower())
                    headlines.append(title)
                if len(headlines) >= max_items:
                    break
        except Exception:
            pass

    return headlines[:max_items]


def evaluate_news_sentiment(symbol: str) -> dict:
    """
    คัดกรองข่าวร้ายก่อนออกโพยซื้อ:
    - ถ้ามี GEMINI_API_KEY: ส่งหัวข้อข่าวล่าสุดให้ Gemini 2.5 Flash วิเคราะห์เชิงลึก
    - ถ้ายังไม่มีคีย์: ใช้ระบบ Keyword Risk Scanner สำรองทำงานได้ทันที
    """
    headlines = fetch_recent_headlines(symbol)
    if not headlines:
        return {"block": False, "score": 0.0, "engine": "None", "reason_th": "ไม่พบข่าวผิดปกติใน 48 ชม.", "headlines": []}

    gemini_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if gemini_key:
        prompt = (
            f"You are a strict US stock risk manager screening {symbol} before a 3-10 day swing trade.\n"
            f"Recent headlines (last 48h):\n"
            + "\n".join(f"- {h}" for h in headlines)
            + "\n\nRespond ONLY with valid JSON: "
            '{"score": float between -1.0 (severe negative shock) and 1.0 (very positive), '
            '"block": boolean (true ONLY if there is severe negative risk like SEC/DOJ probe, '
            "earnings/guidance cut, major lawsuit, CEO resignation, product recall, downgrade to sell, "
            "or major supply shock; false for normal market chatter or neutral/positive news), "
            '"reason_th": "สรุปข่าวสำคัญสั้นๆ ภาษาไทยไม่เกิน 14 คำ"}'
        )
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-2.5-flash:generateContent?key={urllib.parse.quote(gemini_key)}"
        )
        payload = json.dumps({
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
        }).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            txt = body["candidates"][0]["content"]["parts"][0]["text"].strip()
            txt = re.sub(r"^```(?:json)?|```$", "", txt, flags=re.M).strip()
            parsed = json.loads(txt)
            score = float(parsed.get("score", 0.0))
            block = bool(parsed.get("block", False)) or (score <= _NEWS_BLOCK_SCORE)
            reason_th = str(parsed.get("reason_th") or "ข่าวปกติ").strip()
            return {
                "block": block,
                "score": round(score, 2),
                "engine": "Gemini",
                "reason_th": reason_th,
                "headlines": headlines,
            }
        except Exception as exc:
            print(f"[News-AI] Gemini ขัดข้องสำหรับ {symbol} (สลับใช้ระบบคำสำคัญสำรอง): {exc}")

    # ระบบสำรอง: Financial Keyword Risk Scanner (ฟรี ไม่ต้องใช้ API Key)
    hits: List[str] = []
    for h in headlines:
        low_h = h.lower()
        for kw in _SEVERE_NEG_KEYWORDS:
            if kw in low_h:
                hits.append(kw)
    if hits:
        uniq = list(dict.fromkeys(hits))[:3]
        score = max(-0.95, -0.35 * len(uniq))
        block = len(hits) >= 2 or any(
            k in uniq for k in ("sec probe", "fraud", "guidance cut", "ceo resigns", "bankruptcy", "earnings miss")
        )
        return {
            "block": block,
            "score": round(score, 2),
            "engine": "Keyword",
            "reason_th": f"พบคำเตือนข่าวลบ ({', '.join(uniq)})",
            "headlines": headlines,
        }

    return {
        "block": False,
        "score": 0.15,
        "engine": "Keyword",
        "reason_th": f"ตรวจ {len(headlines)} ข่าวล่าสุดไม่พบข่าวร้ายแรง",
        "headlines": headlines,
    }


# ==============================================================================
# 3. ขั้นที่ 5: MULTI-ASSET SAFE-HAVEN ROTATION (GLD / TLT / SGOV)
# ==============================================================================
def evaluate_safe_haven_rotation(
    market_data: Dict[str, pd.DataFrame], my_capital_thb: float, usd_thb: float
) -> Optional[dict]:
    """
    เมื่อตลาดเข้าโหมด RISK_OFF: คัดเลือกสินทรัพย์หลบภัยที่แข็งแรงที่สุด
    1. เช็ก GLD (ทองคำ) และ TLT (พันธบัตรยาว) — ต้องอยู่เหนือ EMA50 และผลตอบแทน 20 วัน > 0
    2. ถ้าไม่มีตัวไหนเป็นขาขึ้น ให้พักเงินใน SGOV (พันธบัตรสหรัฐฯ 0-3 เดือน ความเสี่ยงต่ำมาก)
    """
    candidates: List[dict] = []

    for sym in ("GLD", "TLT"):
        if sym not in market_data or len(market_data[sym]) < 60:
            continue
        df = market_data[sym]
        close, high, low = df["close"], df["high"], df["low"]
        price = float(close.iloc[-1])
        ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
        ret_20d = float((price / close.iloc[-21]) - 1.0)
        prev_c = close.shift(1)
        tr = pd.concat([(high - low), (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
        atr14 = float(tr.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1])
        atr_pct = atr14 / price if price > 0 else 0.02

        if price > ema50 and ret_20d > 0.0:
            mom_score = ret_20d / max(atr_pct, 0.005)
            candidates.append({
                "symbol": sym,
                "label": _SAFE_HAVENS[sym],
                "price": price,
                "ret_20d_pct": ret_20d * 100.0,
                "stop_loss": round(max(0.01, price - 2.0 * atr14), 2),
                "alloc_pct": 0.60,
                "score": mom_score,
                "mode": "TREND_HEDGE",
                "reason": f"เป็นขาขึ้นเหนือ EMA50 (20 วัน {ret_20d*100:+.1f}%)",
            })

    if candidates:
        best = max(candidates, key=lambda x: x["score"])
    elif "SGOV" in market_data and len(market_data["SGOV"]) >= 20:
        sgov_px = float(market_data["SGOV"]["close"].iloc[-1])
        best = {
            "symbol": "SGOV",
            "label": _SAFE_HAVENS["SGOV"],
            "price": sgov_px,
            "ret_20d_pct": 0.35,
            "stop_loss": None,
            "alloc_pct": 1.00,
            "score": 0.0,
            "mode": "CASH_YIELD",
            "reason": "GLD/TLT ยังไม่เป็นขาขึ้น จึงสลับพักเงินรับดอกเบี้ยพันธบัตรระยะสั้น",
        }
    else:
        return None

    alloc_thb = my_capital_thb * best["alloc_pct"]
    best["thb_amount"] = alloc_thb
    best["usd_amount"] = alloc_thb / usd_thb
    return best


def execute_safe_haven_rotation(
    trading: TradingClient,
    positions: list,
    open_orders: list,
    regime_code: str,
    safe_pick: Optional[dict],
    equity: float,
    buying_power: float,
    market_open: bool,
) -> List[str]:
    """สลับสินทรัพย์หลบภัยอัตโนมัติใน Alpaca Paper: เข้าเมื่อ RISK_OFF และขายกลับเข้าหุ้นเมื่อ BULL"""
    actions: List[str] = []
    held_havens = [p for p in positions if p.symbol in _SAFE_HAVENS]

    # กรณีที่ 1: ตลาดกลับเป็นขาขึ้นปกติ (BULL) -> ขายสินทรัพย์หลบภัยทั้งหมดกลับเป็นเงินสดพร้อมซื้อหุ้น
    if regime_code == "BULL":
        for p in held_havens:
            if not market_open:
                actions.append(f"🔄 [ROTATION OUT] ตลาดกลับเป็น BULL (รอขาย {p.symbol} ตอนตลาดเปิด)")
                continue
            try:
                for o in [x for x in open_orders if x.symbol == p.symbol]:
                    trading.cancel_order_by_id(o.id)
                trading.close_position(p.symbol)
                actions.append(
                    f"🔄 [ROTATION OUT] ตลาดกลับเป็น BULL -> ขาย {p.symbol} กลับเข้าโหมดหุ้นปกติ "
                    f"(P&L ${float(p.unrealized_pl):+,.2f}) -> ขาย {p.symbol} ในแอปไทยตามด้วย!"
                )
            except Exception as exc:
                actions.append(f"⚠️ ขายสลับออกจาก {p.symbol} ไม่สำเร็จ: {exc}")
        return actions

    # กรณีที่ 2: ตลาดเข้าโหมด RISK_OFF -> สลับเงินเข้าสินทรัพย์หลบภัยอันดับ 1 (safe_pick)
    if regime_code == "RISK_OFF" and safe_pick:
        target_sym = safe_pick["symbol"]
        if not market_open:
            return actions

        # ถ้าถือหลบภัยตัวเก่าที่ไม่ใช่ตัวที่ดีที่สุดตอนนี้ ให้สลับออกก่อน
        for p in held_havens:
            if p.symbol != target_sym:
                try:
                    for o in [x for x in open_orders if x.symbol == p.symbol]:
                        trading.cancel_order_by_id(o.id)
                    trading.close_position(p.symbol)
                    actions.append(f"🔄 [ROTATION SWITCH] ขาย {p.symbol} เพื่อสลับไปหลบภัยใน {target_sym}")
                except Exception as exc:
                    actions.append(f"⚠️ สลับออกจาก {p.symbol} ไม่สำเร็จ: {exc}")

        # ถ้ายังไม่ได้ถือตัวหลบภัยเป้าหมาย และไม่มีออเดอร์ค้าง ให้เข้าซื้อ
        active_syms = {p.symbol for p in positions} | {o.symbol for o in open_orders}
        if target_sym not in active_syms:
            alloc_usd = min(equity * _SAFE_HAVEN_ALLOC, buying_power * 0.90)
            qty = int(alloc_usd // safe_pick["price"])
            if qty >= 1:
                try:
                    req = MarketOrderRequest(
                        symbol=target_sym,
                        qty=qty,
                        side=OrderSide.BUY,
                        time_in_force=TimeInForce.DAY,
                    )
                    trading.submit_order(order_data=req)
                    actions.append(
                        f"🛡️ [ROTATION IN] โหมด RISK_OFF -> โยกเงินหลบภัยเข้า {target_sym} "
                        f"{qty} หุ้น (~${safe_pick['price']:,.2f})"
                    )
                except Exception as exc:
                    actions.append(f"⚠️ เข้าสินทรัพย์หลบภัย {target_sym} ไม่สำเร็จ: {exc}")

    return actions


# ==============================================================================
# 4. DATA PIPELINE & EARNINGS BLACKOUT
# ==============================================================================
def fetch_consolidated_bars(
    symbols: List[str], data_client: StockHistoricalDataClient
) -> Dict[str, pd.DataFrame]:
    result: Dict[str, pd.DataFrame] = {}

    try:
        raw = yf.download(
            tickers=symbols, period="4y", interval="1d",
            auto_adjust=True, group_by="ticker", progress=False, threads=True,
        )
        if not raw.empty:
            is_multi = isinstance(raw.columns, pd.MultiIndex)
            lvl0 = set(raw.columns.get_level_values(0)) if is_multi else set()
            for sym in symbols:
                try:
                    sub = raw[sym].copy() if (is_multi and sym in lvl0) else (raw.copy() if not is_multi else None)
                    if sub is None:
                        continue
                    sub = sub.rename(columns=str.lower)
                    cols = [c for c in ["open", "high", "low", "close", "volume"] if c in sub.columns]
                    if len(cols) < 5:
                        continue
                    sub = sub[cols].dropna()
                    sub.index = pd.to_datetime(sub.index, utc=True).normalize()
                    sub = sub[~sub.index.duplicated(keep="last")].sort_index()
                    min_bars = 60 if sym in _SAFE_HAVENS else 250
                    if len(sub) >= min_bars:
                        result[sym] = sub
                except Exception:
                    continue
    except Exception as exc:
        print(f"[Data] ดึงข้อมูลชุดหลักผ่าน yfinance ขัดข้อง: {exc}")

    missing = [s for s in symbols if s not in result]
    if missing:
        try:
            start_dt = datetime.now(timezone.utc) - timedelta(days=1100)
            req = StockBarsRequest(
                symbol_or_symbols=missing, timeframe=TimeFrame.Day,
                start=start_dt, feed=DataFeed.IEX, adjustment=Adjustment.ALL,
            )
            bars = data_client.get_stock_bars(req)
            if not bars.df.empty:
                avail = set(bars.df.index.get_level_values(0))
                for sym in missing:
                    if sym in avail:
                        df = bars.df.xs(sym, level="symbol")[["open", "high", "low", "close", "volume"]].copy()
                        df.index = pd.to_datetime(df.index, utc=True).normalize()
                        df = df[~df.index.duplicated(keep="last")].sort_index()
                        min_bars = 60 if sym in _SAFE_HAVENS else 240
                        if len(df) >= min_bars:
                            result[sym] = df
        except Exception as exc:
            print(f"[Data] Fallback Alpaca ไม่สำเร็จสำหรับ {missing}: {exc}")

    return result


def check_earnings_blackout(symbol: str, blackout_days: int = _EARNINGS_BLACKOUT_DAYS) -> Tuple[bool, str]:
    today_d = datetime.now(timezone.utc).date()
    upcoming_dates: List[date] = []
    try:
        cal = yf.Ticker(symbol).calendar
        if isinstance(cal, dict):
            raw_dates = cal.get("Earnings Date") or []
            if not isinstance(raw_dates, (list, tuple)):
                raw_dates = [raw_dates]
            for item in raw_dates:
                if isinstance(item, datetime):
                    upcoming_dates.append(item.date())
                elif isinstance(item, date):
                    upcoming_dates.append(item)
                elif isinstance(item, pd.Timestamp):
                    upcoming_dates.append(item.date())
        elif isinstance(cal, pd.DataFrame) and not cal.empty and "Earnings Date" in cal.index:
            for val in cal.loc["Earnings Date"].values:
                if pd.notna(val):
                    upcoming_dates.append(pd.to_datetime(val).date())
    except Exception:
        return False, ""

    for ed in upcoming_dates:
        if 0 <= (ed - today_d).days <= blackout_days:
            return True, ed.strftime("%Y-%m-%d")
    return False, ""


# ==============================================================================
# 5. FEATURE ENGINEERING & AI ENGINE (Recency-Weighted + Self-Learning Brain)
# ==============================================================================
def build_features(df: pd.DataFrame, spy_df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    close, high, low, open_, vol = d["close"], d["high"], d["low"], d["open"], d["volume"]
    d["ret_1d"] = np.log(close / close.shift(1))
    d["ret_5d"] = np.log(close / close.shift(5))
    d["ret_20d"] = np.log(close / close.shift(20))

    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    ema200 = close.ewm(span=200, adjust=False).mean()
    d["ema50"] = ema50
    d["dist_ema20"] = (close / ema20) - 1.0
    d["dist_ema50"] = (close / ema50) - 1.0
    d["dist_ema200"] = (close / ema200) - 1.0
    d["ema_spread"] = (ema20 / ema50) - 1.0

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    d["rsi14"] = 100.0 - (100.0 / (1.0 + (gain / loss.replace(0, np.nan))))

    prev_c = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
    atr14 = tr.ewm(alpha=1 / 14, adjust=False).mean()
    d["atr14"] = atr14
    d["atr_pct"] = atr14 / close

    up_m, dn_m = high.diff(), -low.diff()
    p_dm = pd.Series(np.where((up_m > dn_m) & (up_m > 0), up_m, 0.0), index=d.index)
    m_dm = pd.Series(np.where((dn_m > up_m) & (dn_m > 0), dn_m, 0.0), index=d.index)
    p_di = 100.0 * (p_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr14.replace(0, np.nan))
    m_di = 100.0 * (m_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr14.replace(0, np.nan))
    dx = 100.0 * (p_di - m_di).abs() / (p_di + m_di).replace(0, np.nan)
    d["adx14"] = dx.ewm(alpha=1 / 14, adjust=False).mean()

    sma20, std20 = close.rolling(20).mean(), close.rolling(20).std()
    d["bb_pos"] = (close - (sma20 - 2 * std20)) / (4 * std20).replace(0, np.nan)
    d["rvol20"] = vol / vol.rolling(20).mean().replace(0, np.nan)
    d["body_ratio"] = (close - open_) / (high - low).replace(0, np.nan)

    spy_c = spy_df["close"].reindex(d.index, method="ffill")
    d["rs_spy_20d"] = d["ret_20d"] - np.log(spy_c / spy_c.shift(20))
    d["spy_trend"] = (spy_c / spy_c.ewm(span=50, adjust=False).mean()) - 1.0
    return d


def analyze_with_ai(df: pd.DataFrame) -> Optional[dict]:
    closes, highs, lows, atrs = df["close"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["atr14"].to_numpy()
    n = len(df)
    targets = np.full(n, np.nan, dtype=float)

    for i in range(n - _HORIZON_DAYS):
        if np.isnan(atrs[i]) or atrs[i] <= 0:
            continue
        tp_px = closes[i] + (_TP_ATR * atrs[i])
        sl_px = closes[i] - (_SL_ATR * atrs[i])
        outcome = 0.0
        for j in range(i + 1, i + _HORIZON_DAYS + 1):
            if lows[j] <= sl_px:
                outcome = 0.0
                break
            if highs[j] >= tp_px:
                outcome = 1.0
                break
        targets[i] = outcome

    work = df.copy()
    work["target"] = targets
    live_row = work.iloc[[-1]][_FEATURES]
    if live_row.isna().any().any():
        return None

    train = work.dropna(subset=_FEATURES + ["target"])
    if len(train) < 240:
        return None

    X, y = train[_FEATURES].to_numpy(), train["target"].astype(int).to_numpy()
    if len(np.unique(y)) < 2:
        return None

    sample_weights = np.exp(np.linspace(-_RECENCY_DECAY, 0.0, len(y)))

    def make_model():
        return HistGradientBoostingClassifier(**_MODEL_PARAMS, random_state=42)

    tscv = TimeSeriesSplit(n_splits=4, gap=_HORIZON_DAYS)
    oos_probs, oos_true = [], []
    for tr_idx, val_idx in tscv.split(X):
        if len(np.unique(y[tr_idx])) < 2:
            continue
        m = make_model()
        m.fit(X[tr_idx], y[tr_idx], sample_weight=sample_weights[tr_idx])
        oos_probs.extend(m.predict_proba(X[val_idx])[:, 1].tolist())
        oos_true.extend(y[val_idx].tolist())

    if not oos_probs:
        return None

    preds = (np.array(oos_probs) >= _MIN_AI_PROB).astype(int)
    past_signals = int(preds.sum())
    past_acc = float(precision_score(oos_true, preds, zero_division=0)) if past_signals > 0 else 0.0

    final_model = make_model()
    final_model.fit(X, y, sample_weight=sample_weights)
    live_prob = float(final_model.predict_proba(live_row.to_numpy())[0, 1])

    latest = work.iloc[-1]
    prev_close = float(work["close"].iloc[-2]) if len(work) >= 2 else float(latest["close"])
    price, open_px = float(latest["close"]), float(latest["open"])
    atr, atr_pct = float(latest["atr14"]), float(latest["atr_pct"])

    overnight_gap_pct = abs((open_px / prev_close) - 1.0) if prev_close > 0 else 0.0
    return {
        "price": price,
        "atr": atr,
        "atr_pct": atr_pct,
        "overnight_gap_pct": overnight_gap_pct,
        "gap_safe": overnight_gap_pct < _MAX_OVERNIGHT_GAP,
        "vol_safe": atr_pct <= _MAX_ATR_PCT,
        "live_prob": live_prob,
        "past_acc": past_acc,
        "past_signals": past_signals,
        "trend_ok": bool(price > latest["ema50"] and latest["adx14"] >= 18.0 and latest["rsi14"] < 72.0),
        "stop_loss": max(0.01, min(round(price - _SL_ATR * atr, 2), round(price - 0.05, 2))),
        "take_profit": max(round(price + _TP_ATR * atr, 2), round(price + 0.05, 2)),
    }


# ==============================================================================
# 6. POSITION MANAGER, RECONCILIATION & THAI APP CHEAT-SHEET
# ==============================================================================
def manage_existing_positions(
    trading: TradingClient,
    positions: list,
    open_orders: list,
    market_data: Dict[str, pd.DataFrame],
    spy_dates: pd.DatetimeIndex,
    state: dict,
    market_open: bool,
) -> Tuple[List[str], set]:
    actions: List[str] = []
    closed_symbols: set = set()
    open_meta: dict = state.setdefault("open_meta", {})

    # จัดการเฉพาะหุ้นปกติ (ไม่บังคับ Time-Stop 10 วันกับสินทรัพย์หลบภัย GLD/TLT/SGOV)
    equity_positions = [p for p in positions if p.symbol not in _SAFE_HAVENS]

    for pos in equity_positions:
        sym = pos.symbol
        if sym not in open_meta:
            entry_dt_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            try:
                hist_orders = trading.get_orders(
                    filter=GetOrdersRequest(status=QueryOrderStatus.CLOSED, symbols=[sym], limit=20)
                )
                filled_buys = [
                    o for o in hist_orders
                    if o.side == OrderSide.BUY and o.status == OrderStatus.FILLED and o.filled_at
                ]
                if filled_buys:
                    latest_buy = max(filled_buys, key=lambda o: o.filled_at)
                    entry_dt_str = latest_buy.filled_at.astimezone(timezone.utc).strftime("%Y-%m-%d")
            except Exception:
                pass

            est_atr = 0.0
            if sym in market_data:
                df = market_data[sym]
                prev_c = df["close"].shift(1)
                tr = pd.concat([(df["high"] - df["low"]), (df["high"] - prev_c).abs(), (df["low"] - prev_c).abs()], axis=1).max(axis=1)
                est_atr = float(tr.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1])

            open_meta[sym] = {
                "entry_date": entry_dt_str,
                "entry_price": float(pos.avg_entry_price),
                "entry_atr": est_atr if est_atr > 0 else float(pos.avg_entry_price) * 0.02,
            }

    latest_market_day = spy_dates[-1]

    for pos in equity_positions:
        sym = pos.symbol
        meta = open_meta[sym]
        entry_ts = pd.Timestamp(meta["entry_date"], tz="UTC").normalize()
        trading_days_held = int(((spy_dates > entry_ts) & (spy_dates <= latest_market_day)).sum())

        sym_orders = [o for o in open_orders if o.symbol == sym]
        cur_px, entry_px = float(pos.current_price), float(pos.avg_entry_price)
        atr = float(meta.get("entry_atr") or (entry_px * 0.02))

        if trading_days_held >= _HORIZON_DAYS:
            if not market_open:
                actions.append(f"⏳ {sym}: ถือครบ {trading_days_held} วันทำการ (รอปิด Time-Stop ตอนตลาดเปิด)")
                continue
            try:
                for o in sym_orders:
                    trading.cancel_order_by_id(o.id)
                if sym_orders:
                    time.sleep(1.5)
                trading.close_position(sym)
                closed_symbols.add(sym)
                actions.append(
                    f"⏱️ [TIME-STOP] ปิด {sym} ครบ {trading_days_held} วัน (~${cur_px:,.2f} | "
                    f"P&L ${float(pos.unrealized_pl):+,.2f}) -> กดขายปิดไม้ในแอปไทยตามด้วย!"
                )
            except Exception as exc:
                actions.append(f"⚠️ ปิด Time-Stop {sym} ไม่สำเร็จ: {exc}")
            continue

        if cur_px >= entry_px + (_TRAIL_TRIGGER_ATR * atr):
            stop_orders = [
                o for o in sym_orders
                if o.side == OrderSide.SELL
                and (getattr(o, "order_type", None) or getattr(o, "type", None)) == OrderType.STOP
            ]
            if stop_orders:
                sl_order = stop_orders[0]
                cur_sl = float(sl_order.stop_price) if sl_order.stop_price else 0.0
                target_sl = round(max(entry_px + 0.05, cur_px - (_TRAIL_DIST_ATR * atr)), 2)
                if target_sl >= cur_sl + 0.05 and target_sl <= cur_px - 0.05:
                    try:
                        trading.replace_order_by_id(
                            order_id=sl_order.id, order_data=ReplaceOrderRequest(stop_price=target_sl)
                        )
                        actions.append(
                            f"🔒 [TRAIL SL] เลื่อน SL ของ {sym} ขึ้นเป็น ${target_sl:,.2f} "
                            f"(ล็อกกำไรเหนือทุน ${entry_px:,.2f}) -> ปรับ Alert SL ในแอปไทยตาม!"
                        )
                    except Exception as exc:
                        actions.append(f"⚠️ เลื่อน Trailing SL {sym} ไม่สำเร็จ: {exc}")

    return actions, closed_symbols


def reconcile_closed_trades_and_guards(
    trading: TradingClient, state: dict, active_pos_syms: set, now_th_dt: datetime
) -> Tuple[List[dict], Optional[float], int, bool, bool, str]:
    recorded_ids = set(state.get("recorded_order_ids", []))
    open_meta = state.get("open_meta", {})
    newly_closed: List[dict] = []

    try:
        since_dt = datetime.now(timezone.utc) - timedelta(days=5)
        closed_orders = trading.get_orders(
            filter=GetOrdersRequest(status=QueryOrderStatus.CLOSED, after=since_dt, limit=100)
        )
        sell_fills = [
            o for o in closed_orders
            if o.side == OrderSide.SELL and o.status == OrderStatus.FILLED
            and str(o.id) not in recorded_ids and o.filled_avg_price and o.filled_qty
        ]
        buy_fills_by_sym: Dict[str, float] = {}
        for o in sorted(
            [x for x in closed_orders if x.side == OrderSide.BUY and x.status == OrderStatus.FILLED and x.filled_avg_price],
            key=lambda x: x.filled_at or datetime.min.replace(tzinfo=timezone.utc),
        ):
            buy_fills_by_sym[o.symbol] = float(o.filled_avg_price)

        for o in sell_fills:
            sym = o.symbol
            exit_px, qty = float(o.filled_avg_price), float(o.filled_qty)
            entry_px = (
                float(open_meta[sym]["entry_price"])
                if sym in open_meta and open_meta[sym].get("entry_price")
                else buy_fills_by_sym.get(sym, 0.0)
            )
            pnl = (exit_px - entry_px) * qty if entry_px > 0 else 0.0
            pnl_pct = ((exit_px / entry_px) - 1.0) * 100.0 if entry_px > 0 else 0.0
            otype = getattr(o, "order_type", None) or getattr(o, "type", None)
            if sym in _SAFE_HAVENS:
                reason = "SAFE_HAVEN_ROTATION"
            elif otype == OrderType.LIMIT:
                reason = "TAKE_PROFIT"
            elif otype == OrderType.STOP:
                reason = "STOP_LOSS_OR_TRAIL"
            else:
                reason = "TIME_STOP_OR_MANUAL"

            closed_at = (
                o.filled_at.astimezone(timezone(timedelta(hours=7))).strftime("%Y-%m-%d %H:%M")
                if o.filled_at else now_th_dt.strftime("%Y-%m-%d %H:%M")
            )
            newly_closed.append({
                "order_id": str(o.id), "closed_at": closed_at, "symbol": sym, "qty": qty,
                "entry_price": round(entry_px, 2), "exit_price": round(exit_px, 2),
                "pnl": round(pnl, 2), "pnl_pct": round(pnl_pct, 2), "reason": reason,
            })
            state.setdefault("recorded_order_ids", []).append(str(o.id))
    except Exception as exc:
        print(f"[Reconcile] ดึงออเดอร์ที่ปิดแล้วไม่สำเร็จ: {exc}")

    for sym in list(open_meta.keys()):
        if sym not in active_pos_syms:
            del open_meta[sym]

    if newly_closed:
        append_csv_rows(
            _TRADES_CSV, newly_closed,
            ["order_id", "closed_at", "symbol", "qty", "entry_price", "exit_price", "pnl", "pnl_pct", "reason"],
        )

    live_winrate, total_closed, drift_paused, cooldown_active, cooldown_note = None, 0, False, False, ""
    if _TRADES_CSV.exists():
        try:
            hist_df = pd.read_csv(_TRADES_CSV)
            valid_df = hist_df[(hist_df["entry_price"] > 0) & (~hist_df["symbol"].isin(list(_SAFE_HAVENS.keys())))]
            total_closed = len(valid_df)
            if total_closed > 0:
                recent = valid_df.tail(_DRIFT_WINDOW)
                live_winrate = float((recent["pnl"] > 0).mean())
                if len(recent) >= _DRIFT_WINDOW and live_winrate < _DRIFT_MIN_WINRATE:
                    drift_paused = True

                if len(valid_df) >= _LOSS_STREAK_LIMIT:
                    last_k = valid_df.tail(_LOSS_STREAK_LIMIT)
                    if (last_k["pnl"] < 0).all():
                        last_closed_str = str(last_k.iloc[-1]["closed_at"])
                        try:
                            last_dt = datetime.strptime(last_closed_str[:16], "%Y-%m-%d %H:%M").replace(
                                tzinfo=timezone(timedelta(hours=7))
                            )
                            days_since = (now_th_dt - last_dt).days
                            if days_since < _COOLDOWN_DAYS:
                                cooldown_active = True
                                cooldown_note = f"แพ้ติดกัน {_LOSS_STREAK_LIMIT} ไม้ -> พักระบบกัน Whipsaw อีก {_COOLDOWN_DAYS - days_since} วัน"
                        except Exception:
                            pass
        except Exception:
            pass

    return newly_closed, live_winrate, total_closed, drift_paused, cooldown_active, cooldown_note


def max_correlation_with_held(cand_sym: str, held_syms: set, market_data: Dict[str, pd.DataFrame]) -> float:
    if not held_syms or cand_sym not in market_data:
        return 0.0
    cand_ret = market_data[cand_sym]["close"].pct_change().tail(60)
    max_corr = 0.0
    for h_sym in held_syms:
        if h_sym not in market_data or h_sym == cand_sym or h_sym in _SAFE_HAVENS:
            continue
        aligned = pd.concat([cand_ret, market_data[h_sym]["close"].pct_change().tail(60)], axis=1).dropna()
        if len(aligned) >= 30:
            corr = float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))
            if not np.isnan(corr):
                max_corr = max(max_corr, corr)
    return max_corr


def build_thai_app_picks(
    buy_candidates: List[dict],
    held_symbols: set,
    market_data: Dict[str, pd.DataFrame],
    my_capital_thb: float,
    my_max_slots: int,
    usd_thb: float,
    size_mult: float,
) -> Tuple[List[dict], List[str]]:
    if not buy_candidates or size_mult <= 0:
        return [], []

    thb_per_trade = (my_capital_thb / my_max_slots) * size_mult
    usd_per_trade = thb_per_trade / usd_thb
    picks: List[dict] = []
    filtered_notes: List[str] = []
    check_set = set(held_symbols)

    for cand in sorted(buy_candidates, key=lambda x: x["live_prob"], reverse=True):
        if len(picks) >= my_max_slots:
            break
        sym = cand["symbol"]
        if max_correlation_with_held(sym, check_set, market_data) >= _MAX_CORRELATION:
            continue

        entry_px, tp_px, sl_px = cand["price"], cand["take_profit"], cand["stop_loss"]
        tp_pct = ((tp_px / entry_px) - 1.0) * 100.0
        sl_pct = ((sl_px / entry_px) - 1.0) * 100.0
        if tp_pct < _THAI_MIN_TP_PCT:
            filtered_notes.append(f"{sym}: ตัดออกจากโพยแอปไทย เพราะเป้า TP ({tp_pct:.1f}%) แคบเกินไม่คุ้มค่าแลกเงิน")
            continue

        net_tp_pct = tp_pct - (_THAI_FEE_FX_DRAG * 100.0)
        net_sl_pct = sl_pct - (_THAI_FEE_FX_DRAG * 100.0)
        picks.append({
            "symbol": sym, "sector": cand["sector"], "prob": cand["live_prob"] * 100.0,
            "thb_amount": thb_per_trade, "usd_amount": usd_per_trade,
            "entry_px": entry_px, "max_chase_px": round(entry_px * (1.0 + _THAI_MAX_CHASE_PCT), 2),
            "tp_px": tp_px, "sl_px": sl_px, "tp_pct": tp_pct, "sl_pct": sl_pct,
            "est_net_tp_thb": thb_per_trade * (net_tp_pct / 100.0),
            "est_net_sl_thb": thb_per_trade * (net_sl_pct / 100.0),
            "news_note": cand.get("news_reason", "ไม่พบข่าวร้าย"),
            "news_engine": cand.get("news_engine", "Keyword"),
        })
        check_set.add(sym)

    return picks, filtered_notes


# ==============================================================================
# 7. TELEGRAM REPORT BUILDER V4.0
# ==============================================================================
def build_telegram_report(
    now_th: str, equity: float, daily_pnl: float, daily_pnl_pct: float,
    positions: list, market_open: bool, regime_code: str, size_mult: float,
    regime_reason: str, vix_level: float, vix_chg_pct: float,
    kill_switch: bool, drift_paused: bool, cooldown_active: bool, cooldown_note: str,
    live_winrate: Optional[float], total_closed: int,
    mgmt_actions: List[str], rotation_actions: List[str], newly_closed: List[dict],
    scan_rows: List[dict], executed_orders: List[str], skipped_notes: List[str],
    news_blocked_notes: List[str], safe_pick: Optional[dict],
    thai_picks: List[dict], my_capital_thb: float, my_max_slots: int, usd_thb: float,
) -> str:
    pnl_emoji = "🟢" if daily_pnl >= 0 else "🔴"
    market_txt = "🟢 เปิดทำการ" if market_open else "⏸️ ปิดอยู่ (โพยเตรียมล่วงหน้า)"
    news_mode = "Gemini AI" if (os.getenv("GEMINI_API_KEY") or "").strip() else "Keyword Guard"

    if regime_code == "BULL":
        regime_txt = f"🟢 ขาขึ้น 100% ({regime_reason})"
    elif regime_code == "CAUTION":
        regime_txt = f"🟡 ระวัง Whipsaw ลดไม้ 50% ({regime_reason})"
    else:
        regime_txt = f"🔴 RISK_OFF สลับหลบภัย ({regime_reason})"

    if kill_switch:
        safety_txt = "🚨 ล็อกหยุดซื้อ (พอร์ตวันนี้ลบเกิน 2%)"
    elif drift_paused:
        safety_txt = "🚨 พักระบบ (AI Drift ต่ำกว่าเกณฑ์)"
    elif cooldown_active:
        safety_txt = f"🧊 คูลดาวน์ ({cooldown_note})"
    else:
        safety_txt = f"🟢 ปกติทุกด่าน | ตรวจข่าว: {news_mode}"

    wr_txt = f"{live_winrate * 100:.1f}% (จาก {total_closed} ไม้)" if live_winrate is not None else "กำลังสะสมสถิติ"
    eff_thb_per_slot = (my_capital_thb / my_max_slots) * max(size_mult, 0.0)
    buying_blocked = kill_switch or drift_paused or cooldown_active or (regime_code == "RISK_OFF")

    lines = [
        f"🤖 <b>รายงานบอท AI V4.0</b> [🧠 {html.escape(_CHAMPION_NAME)}]",
        f"🕒 {html.escape(now_th)}",
        "",
        f"📱 <b>โพยซื้อเศษหุ้นในแอปไทย (ทุน ฿{my_capital_thb:,.0f} | สูงสุด {my_max_slots} ไม้)</b>",
    ]

    if regime_code == "RISK_OFF" and safe_pick:
        lines.extend([
            f"• ⛔ <b>งดซื้อหุ้นรายตัว</b> ({html.escape(regime_reason)})",
            "",
            "🛡️ <b>โหมดหลบภัยอัตโนมัติ (Multi-Asset Rotation)</b>",
            f"• สินทรัพย์แนะนำ: <b>{html.escape(safe_pick['symbol'])}</b> — {html.escape(safe_pick['label'])}",
            f"• เหตุผล: {html.escape(safe_pick['reason'])}",
            f"• งบสลับหลบภัย ({int(safe_pick['alloc_pct']*100)}% ของทุน): <b>฿{safe_pick['thb_amount']:,.0f}</b> (~${safe_pick['usd_amount']:,.2f})",
            f"• ราคาอ้างอิง: <b>${safe_pick['price']:,.2f}</b>"
            + (f" | 🔴 จุดออกหลบภัย (SL): <b>${safe_pick['stop_loss']:,.2f}</b>" if safe_pick.get("stop_loss") else " | พักเงินรับดอกเบี้ยรอตลาดฟื้น"),
        ])
    elif buying_blocked:
        reason_stop = (
            "เบรกฉุกเฉิน Daily Loss Limit" if kill_switch
            else ("AI Drift ต่ำกว่าเกณฑ์" if drift_paused else (cooldown_note if cooldown_active else regime_reason))
        )
        lines.append(f"• ⛔ <b>วันนี้งดซื้อใหม่</b> ({html.escape(reason_stop)}) แนะนำถือเงินสดรอ")
    else:
        size_label = "ขนาดไม้ปกติ 100%" if size_mult >= 1.0 else "โหมดระวัง Whipsaw ลดไม้ 50%"
        lines.append(
            f"• งบต่อไม้รอบนี้: <b>฿{eff_thb_per_slot:,.0f}</b> (~${eff_thb_per_slot / usd_thb:,.2f} @ {usd_thb:.2f} บ./$) [{size_label}]"
        )
        if thai_picks:
            mode_note = "พร้อมกดซื้อตามได้ทันที" if market_open else "ตลาดยังไม่เปิด (เตรียมโพยไว้รอคืนนี้)"
            lines.append(f"• สถานะโพย: <b>{mode_note}</b>")
            for idx, p in enumerate(thai_picks, start=1):
                lines.extend([
                    "",
                    f"<b>{idx}. {html.escape(p['symbol'])}</b> [{html.escape(p['sector'])}] • AI มั่นใจ <b>{p['prob']:.1f}%</b>",
                    f"   📰 ข่าว ({html.escape(p['news_engine'])}): <i>{html.escape(p['news_note'])}</i>",
                    f"   💵 กดซื้อเศษหุ้น: <b>฿{p['thb_amount']:,.0f}</b> (~${p['usd_amount']:,.2f})",
                    f"   🎯 ราคาอ้างอิง: <b>${p['entry_px']:,.2f}</b> (⛔ ห้ามไล่เกิน <b>${p['max_chase_px']:,.2f}</b>)",
                    f"   🟢 เป้า TP: <b>${p['tp_px']:,.2f}</b> ({p['tp_pct']:+.1f}% | สุทธิ ~฿{p['est_net_tp_thb']:+,.0f})",
                    f"   🔴 จุด SL: <b>${p['sl_px']:,.2f}</b> ({p['sl_pct']:+.1f}% | สุทธิ ~฿{p['est_net_sl_thb']:+,.0f})",
                ])
            lines.append("<i>* หักเผื่อค่าแลกเงิน ~0.8% แล้ว | ถือครบจำนวนไม้ให้ข้ามโพยใหม่</i>")
        else:
            lines.append("• ⏳ ยังไม่มีหุ้นผ่านเกณฑ์ครบทุกด่าน (รวมด่านข่าว, Gap และความคุ้มค่าแลกเงิน) ถือเงินสดรอ")

    if news_blocked_notes:
        lines.append("")
        lines.append("📰 <b>หุ้นที่ถูกด่านข่าว AI สั่งเบรกไม่ให้ซื้อ</b>")
        for n in news_blocked_notes:
            lines.append(f"• 🚫 {html.escape(n)}")

    all_actions = mgmt_actions + rotation_actions
    if all_actions:
        lines.append("")
        lines.append("🛠️ <b>แจ้งเตือนจัดการไม้เดิม / สลับสินทรัพย์</b>")
        for act in all_actions:
            lines.append(f"• {html.escape(act)}")

    if newly_closed:
        lines.append("")
        lines.append("🏁 <b>ไม้ที่เพิ่งปิดสถานะในพอร์ตจำลอง</b>")
        for t in newly_closed:
            icon = "🟢" if t["pnl"] >= 0 else "🔴"
            lines.append(
                f"• {icon} <b>{html.escape(t['symbol'])}</b> {t['pnl']:+,.2f}$ ({t['pnl_pct']:+.1f}%) [{html.escape(t['reason'])}]"
            )

    lines.extend([
        "",
        "💼 <b>พอร์ตจำลองอ้างอิง (Alpaca Paper)</b>",
        f"• มูลค่าพอร์ต: <b>${equity:,.2f}</b> | วันนี้: {pnl_emoji} ${daily_pnl:+,.2f} ({daily_pnl_pct * 100:+.2f}%)",
        f"• ถือครอง: {len(positions)} ตัว | Live Win Rate: {wr_txt}",
    ])
    for p in positions:
        pl = float(p.unrealized_pl)
        tag = " [หลบภัย]" if p.symbol in _SAFE_HAVENS else ""
        lines.append(
            f"  - <b>{html.escape(p.symbol)}</b>{tag} (${float(p.current_price):,.2f}) {'🟢' if pl >= 0 else '🔴'} {float(p.unrealized_plpc)*100:+.1f}%"
        )

    lines.extend([
        "",
        "🛡️ <b>เกราะป้องกันตลาด & Top ผลสแกน AI</b>",
        f"• ตลาด: {market_txt} | VIX: <b>{vix_level:.1f}</b> ({vix_chg_pct:+.1f}%)",
        f"• ภาวะ SPY: {html.escape(regime_txt)}",
        f"• ระบบความปลอดภัย: {html.escape(safety_txt)}",
    ])

    top_rows = sorted(scan_rows, key=lambda r: r["prob"], reverse=True)[:8]
    table_lines = ["หุ้น  | กลุ่ม |   ราคา  | AI%  | สถานะ", "-" * 39]
    for r in top_rows:
        table_lines.append(
            f"{r['symbol']:<4} | {r['sector'][:4]:<4} | ${r['price']:>6,.0f} | {r['prob']:>4.1f}% | {r['short_status']}"
        )
    lines.append(f"<pre>{html.escape(chr(10).join(table_lines))}</pre>")

    if executed_orders:
        lines.append("")
        lines.append("⚡ <b>ออเดอร์ที่ส่งเข้า Alpaca Paper รอบนี้</b>")
        for order_txt in executed_orders:
            lines.append(f"✅ {html.escape(order_txt)}")

    for note in skipped_notes:
        lines.append(f"ℹ️ {html.escape(note)}")

    return "\n".join(lines)


# ==============================================================================
# 8. MAIN ORCHESTRATOR V4.0
# ==============================================================================
def run_flagship_bot() -> None:
    load_learned_config()
    api_key, secret_key = load_or_ask_keys()
    env_capital_thb = get_float_env("MY_CAPITAL_THB", _DEFAULT_CAPITAL_THB)
    env_max_slots = get_int_env("MY_MAX_SLOTS", _DEFAULT_MY_MAX_SLOTS)
    usd_thb = fetch_usd_thb_rate()
    vix_level, vix_chg_pct = fetch_vix_metrics()

    now_th_dt = datetime.now(timezone(timedelta(hours=7)))
    now_th = now_th_dt.strftime("%d/%m/%Y %H:%M น.")
    today_str = now_th_dt.strftime("%Y-%m-%d")

    state = load_state()
    my_capital_thb, my_max_slots = sync_capital_settings(state, env_capital_thb, env_max_slots)

    print(
        f"\n=== Auto AI US Stock Bot V4.0 ({now_th}) | Brain: {_CHAMPION_NAME} | "
        f"ทุน: ฿{my_capital_thb:,.0f} ({my_max_slots} ไม้) | VIX: {vix_level:.1f} ==="
    )
    try:
        trading = TradingClient(api_key, secret_key, paper=True)
        data_client = StockHistoricalDataClient(api_key, secret_key)
        account = trading.get_account()
        clock = trading.get_clock()
    except Exception as exc:
        err_msg = f"เชื่อมต่อ Alpaca ไม่สำเร็จ: {exc}"
        print(f"[ผิดพลาด] {err_msg}")
        send_telegram_message(f"🚨 <b>บอท AI V4.0 ขัดข้อง</b> ({html.escape(now_th)})\n{html.escape(err_msg)}")
        return

    equity = float(account.equity)
    last_equity = float(account.last_equity)
    buying_power = float(account.buying_power)
    daily_pnl = equity - last_equity
    daily_pnl_pct = (daily_pnl / last_equity) if last_equity > 0 else 0.0
    kill_switch = daily_pnl_pct <= _DAILY_KILL_SWITCH

    positions = trading.get_all_positions()
    open_orders = trading.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN))

    all_symbols = [_BENCHMARK, *list(_UNIVERSE.keys()), *list(_SAFE_HAVENS.keys())]
    market_data = fetch_consolidated_bars(all_symbols, data_client)
    if _BENCHMARK not in market_data:
        send_telegram_message("🚨 <b>บอท AI V4.0 ขัดข้อง</b>\nไม่สามารถดึงข้อมูลดัชนี SPY ได้")
        return

    spy_df = market_data[_BENCHMARK]
    regime_code, size_mult, regime_reason = evaluate_market_regime(spy_df, vix_level, vix_chg_pct)
    market_allow_buy = regime_code in ("BULL", "CAUTION") and size_mult > 0

    # ด่าน A1: จัดการหุ้นเดิม (Time-Stop + Trailing SL)
    mgmt_actions, closed_now = manage_existing_positions(
        trading=trading, positions=positions, open_orders=open_orders,
        market_data=market_data, spy_dates=spy_df.index, state=state, market_open=bool(clock.is_open),
    )

    # ด่าน A2 (ขั้นที่ 5): ประเมินและสลับสินทรัพย์หลบภัย (GLD / TLT / SGOV)
    safe_pick = (
        evaluate_safe_haven_rotation(market_data, my_capital_thb, usd_thb)
        if regime_code == "RISK_OFF" else None
    )
    rotation_actions = execute_safe_haven_rotation(
        trading=trading, positions=positions, open_orders=open_orders,
        regime_code=regime_code, safe_pick=safe_pick,
        equity=equity, buying_power=buying_power, market_open=bool(clock.is_open),
    )

    if closed_now or rotation_actions:
        time.sleep(1.5)
        account = trading.get_account()
        equity = float(account.equity)
        buying_power = float(account.buying_power)
        positions = trading.get_all_positions()
        open_orders = trading.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN))

    active_pos_syms = {p.symbol for p in positions}
    active_equity_syms = {p.symbol for p in positions if p.symbol not in _SAFE_HAVENS} | {
        o.symbol for o in open_orders if o.symbol not in _SAFE_HAVENS
    }

    # ด่าน B: บันทึกไม้ที่ปิดแล้ว + เช็ก AI Drift + เช็ก Loss-Streak Cooldown
    (
        newly_closed, live_winrate, total_closed,
        drift_paused, cooldown_active, cooldown_note,
    ) = reconcile_closed_trades_and_guards(
        trading=trading, state=state, active_pos_syms=active_pos_syms, now_th_dt=now_th_dt,
    )

    sector_counts: Dict[str, int] = {}
    for sym in active_equity_syms:
        sec = _UNIVERSE.get(sym, "Other")
        sector_counts[sec] = sector_counts.get(sec, 0) + 1

    # ด่าน C: สแกนหุ้น 16 ตัว + ด่านข่าว AI (ขั้นที่ 4)
    scan_rows: List[dict] = []
    pred_rows: List[dict] = []
    buy_candidates: List[dict] = []
    news_blocked_notes: List[str] = []
    can_buy_overall = market_allow_buy and not kill_switch and not drift_paused and not cooldown_active

    for sym, sector in _UNIVERSE.items():
        if sym not in market_data or len(market_data[sym]) < 240:
            continue
        feat_df = build_features(market_data[sym], spy_df)
        res = analyze_with_ai(feat_df)
        if not res:
            continue

        sym_req_prob = min(0.80, max(0.54, _MIN_AI_PROB + _SYMBOL_ADJ.get(sym, 0.0)))
        ai_passed = (
            res["trend_ok"]
            and res["past_signals"] >= _MIN_PAST_SIGNALS
            and res["past_acc"] >= _MIN_PAST_ACC
            and res["live_prob"] >= sym_req_prob
        )
        pred_rows.append({
            "date": today_str, "symbol": sym, "price": round(res["price"], 2),
            "atr": round(res["atr"], 4), "live_prob": round(res["live_prob"], 4),
            "tp_px": res["take_profit"], "sl_px": res["stop_loss"],
            "regime": regime_code, "ai_passed": ai_passed,
        })

        near_earnings, earn_date_str = (False, "")
        news_res = None
        if ai_passed and res["gap_safe"] and res["vol_safe"] and sym not in active_equity_syms:
            near_earnings, earn_date_str = check_earnings_blackout(sym)
            if not near_earnings and can_buy_overall:
                news_res = evaluate_news_sentiment(sym)
                print(f"[News] {sym} ({news_res['engine']}) score={news_res['score']} block={news_res['block']} | {news_res['reason_th']}")

        if sym in active_equity_syms:
            short_status = "ถืออยู่"
        elif ai_passed and not res["gap_safe"]:
            short_status = f"Gap({res['overnight_gap_pct']*100:.1f}%)"
        elif ai_passed and not res["vol_safe"]:
            short_status = "เหวี่ยงแรง"
        elif near_earnings:
            short_status = f"ใกล้งบ({earn_date_str[5:]})"
        elif news_res and news_res["block"]:
            short_status = "ข่าวลบ!"
            news_blocked_notes.append(f"{sym} ({news_res['engine']}): {news_res['reason_th']}")
        elif ai_passed and can_buy_overall:
            short_status = "ผ่านเกณฑ์"
            buy_candidates.append({
                "symbol": sym, "sector": sector, **res,
                "news_reason": news_res["reason_th"] if news_res else "ไม่พบข่าวร้าย",
                "news_engine": news_res["engine"] if news_res else "Keyword",
            })
        elif ai_passed and not market_allow_buy:
            short_status = "ตลาดเสี่ยง"
        elif ai_passed and cooldown_active:
            short_status = "คูลดาวน์"
        else:
            short_status = "รอดู"

        scan_rows.append({
            "symbol": sym, "sector": sector, "price": res["price"],
            "prob": res["live_prob"] * 100, "past_acc": res["past_acc"] * 100,
            "short_status": short_status,
        })

    thai_picks, thai_filter_notes = build_thai_app_picks(
        buy_candidates=buy_candidates, held_symbols=active_equity_syms, market_data=market_data,
        my_capital_thb=my_capital_thb, my_max_slots=my_max_slots,
        usd_thb=usd_thb, size_mult=size_mult if can_buy_overall else 0.0,
    )

    # ด่าน D: ส่งคำสั่งซื้อหุ้นเข้า Alpaca Paper Trading
    executed_orders: List[str] = []
    skipped_notes: List[str] = list(thai_filter_notes)

    if clock.is_open and can_buy_overall and buy_candidates:
        buy_candidates.sort(key=lambda x: x["live_prob"], reverse=True)
        slots = _MAX_POSITIONS - len(active_equity_syms)

        for cand in buy_candidates:
            sym, sec = cand["symbol"], cand["sector"]
            if slots <= 0:
                skipped_notes.append(f"{sym}: พอร์ตจำลองถือครบ {_MAX_POSITIONS} ตัวแล้ว")
                break
            if sector_counts.get(sec, 0) >= _MAX_PER_SECTOR:
                skipped_notes.append(f"{sym}: ข้ามเพราะถือกลุ่ม {sec} ครบ {_MAX_PER_SECTOR} ตัวแล้ว")
                continue
            corr = max_correlation_with_held(sym, active_equity_syms, market_data)
            if corr >= _MAX_CORRELATION:
                skipped_notes.append(f"{sym}: ข้ามเพราะวิ่งคล้ายหุ้นที่ถืออยู่ (Corr {corr:.2f})")
                continue

            stop_dist = _SL_ATR * cand["atr"]
            qty_risk = int((equity * _RISK_PER_TRADE * size_mult) // stop_dist) if stop_dist > 0 else 0
            qty_cap = int(min(equity * _MAX_PER_STOCK * size_mult, buying_power * 0.95) // cand["price"])
            qty = max(0, min(qty_risk, qty_cap))
            if qty < 1:
                skipped_notes.append(f"{sym}: กำลังซื้อหรือโควตาความเสี่ยงไม่พอซื้อครบ 1 หุ้นเต็ม")
                continue

            try:
                req = MarketOrderRequest(
                    symbol=sym, qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.GTC,
                    order_class=OrderClass.BRACKET,
                    take_profit=TakeProfitRequest(limit_price=cand["take_profit"]),
                    stop_loss=StopLossRequest(stop_price=cand["stop_loss"]),
                )
                trading.submit_order(order_data=req)
                buying_power -= qty * cand["price"]
                slots -= 1
                active_equity_syms.add(sym)
                sector_counts[sec] = sector_counts.get(sec, 0) + 1
                state.setdefault("open_meta", {})[sym] = {
                    "entry_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                    "entry_price": cand["price"],
                    "entry_atr": cand["atr"],
                }
                size_tag = " [50% Caution]" if size_mult < 1.0 else ""
                executed_orders.append(
                    f"ซื้อ {sym} [{sec}]{size_tag} {qty} หุ้น (~${cand['price']:,.2f}) | "
                    f"TP ${cand['take_profit']:,.2f} | SL ${cand['stop_loss']:,.2f}"
                )
            except Exception as exc:
                skipped_notes.append(f"{sym}: ส่งคำสั่งไม่สำเร็จ ({exc})")

    # ด่าน E: บันทึกคำทำนาย, State และประวัติพอร์ตลง CSV
    state["active_safe_havens"] = [p.symbol for p in positions if p.symbol in _SAFE_HAVENS]
    state["recommended_safe_haven"] = safe_pick["symbol"] if safe_pick else ""
    append_prediction_log(pred_rows)
    save_state(state)
    append_csv_rows(
        _PORTFOLIO_CSV,
        [{
            "date": today_str, "equity": round(equity, 2),
            "daily_pnl": round(daily_pnl, 2), "daily_pnl_pct": round(daily_pnl_pct * 100.0, 2),
            "buying_power": round(buying_power, 2), "open_positions": len(positions),
            "market_regime": regime_code,
            "live_winrate_pct": round(live_winrate * 100.0, 1) if live_winrate is not None else "",
        }],
        ["date", "equity", "daily_pnl", "daily_pnl_pct", "buying_power", "open_positions", "market_regime", "live_winrate_pct"],
    )

    tg_msg = build_telegram_report(
        now_th=now_th, equity=equity, daily_pnl=daily_pnl, daily_pnl_pct=daily_pnl_pct,
        positions=positions, market_open=bool(clock.is_open),
        regime_code=regime_code, size_mult=size_mult, regime_reason=regime_reason,
        vix_level=vix_level, vix_chg_pct=vix_chg_pct,
        kill_switch=kill_switch, drift_paused=drift_paused,
        cooldown_active=cooldown_active, cooldown_note=cooldown_note,
        live_winrate=live_winrate, total_closed=total_closed,
        mgmt_actions=mgmt_actions, rotation_actions=rotation_actions, newly_closed=newly_closed,
        scan_rows=scan_rows, executed_orders=executed_orders, skipped_notes=skipped_notes,
        news_blocked_notes=news_blocked_notes, safe_pick=safe_pick,
        thai_picks=thai_picks, my_capital_thb=my_capital_thb,
        my_max_slots=my_max_slots, usd_thb=usd_thb,
    )
    send_telegram_message(tg_msg)


if __name__ == "__main__":
    run_flagship_bot()