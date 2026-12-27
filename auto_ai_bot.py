import html
import json
import os
import sys
import time
import urllib.error
import urllib.request
import warnings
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
# ค่ามาตรฐานระดับโปรดักชัน V3.2 (Anti-Fragile Edition)
# ==============================================================================
_UNIVERSE: Dict[str, str] = {
    "NVDA": "Tech", "MSFT": "Tech", "AAPL": "Tech", "AVGO": "Tech",
    "META": "Consumer", "AMZN": "Consumer", "COST": "Consumer", "WMT": "Consumer",
    "JPM": "Finance", "V": "Finance", "GS": "Finance",
    "LLY": "Health", "UNH": "Health",
    "GE": "Industrial", "CAT": "Industrial", "XOM": "Energy",
}
_BENCHMARK = "SPY"

# พารามิเตอร์ AI & Triple Barrier
_HORIZON_DAYS = 10
_SL_ATR = 1.5
_TP_ATR = 3.0
_TRAIL_TRIGGER_ATR = 1.5
_TRAIL_DIST_ATR = 1.2
_MIN_AI_PROB = 0.58
_MIN_PAST_ACC = 0.48
_MIN_PAST_SIGNALS = 5
_RECENCY_DECAY = 1.5          # ถ่วงน้ำหนักข้อมูลล่าสุดมากกว่าอดีต 4 ปีก่อน ~4.5 เท่า (กัน Regime Shift)

# พารามิเตอร์เกราะป้องกัน V3.2 (Anti-Whipsaw & Gap Guard)
_VIX_CAUTION = 20.0           # VIX >= 20 ลดขนาดไม้เหลือ 50%
_VIX_BLOCK = 25.0             # VIX >= 25 หยุดซื้อทันที
_VIX_SPIKE_CAUTION = 12.0     # VIX วันเดียวพุ่ง >= 12% ลดขนาดไม้เหลือ 50%
_VIX_SPIKE_BLOCK = 20.0       # VIX วันเดียวพุ่ง >= 20% หยุดซื้อทันที
_MAX_OVERNIGHT_GAP = 0.03     # ห้ามซื้อหุ้นที่เปิดกระโดดเกิน ±3% จากราคาปิดก่อนหน้า
_MAX_ATR_PCT = 0.055          # ห้ามซื้อหุ้นที่ผันผวนรายวันเกิน 5.5% (เสี่ยง Gap ทะลุ SL)
_LOSS_STREAK_LIMIT = 3        # แพ้ติดกัน 3 ไม้รวด -> พักซื้อชั่วคราว
_COOLDOWN_DAYS = 3            # พักซื้อ 3 วันเมื่อชน Loss Streak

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
_THAI_MIN_TP_PCT = 4.0        # หุ้นต้องมีเป้ากำไรอย่างน้อย 4% ถึงคุ้มค่าแลกเงิน/ค่าธรรมเนียม
_THAI_FEE_FX_DRAG = 0.008     # เผื่อส่วนต่างค่าแลกเงิน+ค่าธรรมเนียมไปกลับ ~0.8%
_THAI_MAX_CHASE_PCT = 0.015   # ห้ามไล่ซื้อถ้าราคาวิ่งหนีราคาอ้างอิงเกิน +1.5%

_DATA_DIR = Path("data")
_STATE_FILE = _DATA_DIR / "bot_state.json"
_PORTFOLIO_CSV = _DATA_DIR / "portfolio_history.csv"
_TRADES_CSV = _DATA_DIR / "closed_trades.csv"
_LEARNED_CONFIG_FILE = _DATA_DIR / "learned_config.json"
_PRED_LOG_CSV = _DATA_DIR / "prediction_log.csv"
_CHAMPION_NAME = "Balanced_V32"
_SYMBOL_ADJ: Dict[str, float] = {}
_MODEL_PARAMS: Dict[str, object] = {
    "max_iter": 120,
    "max_depth": 3,
    "learning_rate": 0.04,
    "min_samples_leaf": 20,
    "l2_regularization": 1.5,
}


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

_FEATURES = [
    "ret_1d", "ret_5d", "ret_20d",
    "dist_ema20", "dist_ema50", "dist_ema200",
    "ema_spread", "rsi14", "adx14",
    "atr_pct", "bb_pos", "rvol20",
    "body_ratio", "rs_spy_20d", "spy_trend",
]


# ==============================================================================
# 1. ENV HELPERS, FX, VIX, TELEGRAM & STATE
# ==============================================================================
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
    """ดึงระดับดัชนีความกลัว ^VIX ล่าสุด และ % เปลี่ยนแปลง 1 วัน"""
    try:
        vix = yf.Ticker("^VIX").history(period="1mo", interval="1d")
        closes = vix["Close"].dropna()
        if len(closes) >= 2:
            cur = float(closes.iloc[-1])
            prev = float(closes.iloc[-2])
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
    """
    วิเคราะห์ภาวะตลาดแบบ Anti-Whipsaw + Regime Shift:
    คืนค่า (regime_code, size_multiplier, reason_th)
      - "BULL"     -> size 1.0 (ปกติ เทรนด์ชัด VIX สงบ)
      - "CAUTION"  -> size 0.5 (ตลาดไซด์เวย์/ปริ่ม EMA50 หรือ VIX เริ่มสูง ลดขนาดไม้ครึ่งหนึ่ง)
      - "RISK_OFF" -> size 0.0 (ขาลง หรือ VIX พุ่งแรง หยุดซื้อ 100%)
    """
    close = spy_df["close"]
    high = spy_df["high"]
    low = spy_df["low"]

    spy_close = float(close.iloc[-1])
    ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
    ema200 = float(close.ewm(span=200, adjust=False).mean().iloc[-1])

    # คำนวณ SPY ADX(14) เพื่อตรวจจับตลาดไร้เทรนด์ (Whipsaw)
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

    # ด่าน 1: RISK_OFF (หยุดซื้อ 100%)
    if spy_close < ema200:
        return "RISK_OFF", 0.0, "ตลาดใหญ่ SPY ต่ำกว่า EMA200 (ขาลงระยะยาว)"
    if spy_close < ema50:
        return "RISK_OFF", 0.0, "SPY ต่ำกว่าเส้นแนวโน้ม EMA50"
    if vix_level >= _VIX_BLOCK:
        return "RISK_OFF", 0.0, f"ดัชนีความกลัว VIX สูงเกินเกณฑ์ ({vix_level:.1f})"
    if vix_chg_pct >= _VIX_SPIKE_BLOCK:
        return "RISK_OFF", 0.0, f"VIX พุ่งกระชากในวันเดียว {vix_chg_pct:+.1f}% (เสี่ยงช็อก)"

    # ด่าน 2: CAUTION (ลดขนาดไม้เหลือ 50% กัน Whipsaw)
    caution_reasons = []
    if vix_level >= _VIX_CAUTION:
        caution_reasons.append(f"VIX อยู่ในโซนผันผวน ({vix_level:.1f})")
    if vix_chg_pct >= _VIX_SPIKE_CAUTION:
        caution_reasons.append(f"VIX ดีดตัวแรง ({vix_chg_pct:+.1f}%)")
    if ema20 < ema50:
        caution_reasons.append("SPY ระยะสั้นยังไม่พ้นฐาน (EMA20 < EMA50)")
    if dist_ema50 < 0.012 and spy_adx < 18.0:
        caution_reasons.append(f"SPY ไซด์เวย์ปริ่ม EMA50 (ADX {spy_adx:.1f})")

    if caution_reasons:
        return "CAUTION", 0.5, " | ".join(caution_reasons)

    # ด่าน 3: BULL (ปกติ เต็มกำลัง)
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
            "chat_id": chat_id,
            "text": chunk,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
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
        send_telegram_message(f"🚨 <b>บอท AI หุ้นสหรัฐฯ ขัดข้อง</b>\n{html.escape(msg)}")
        sys.exit(1)

    print("=" * 66)
    print("  ตั้งค่าเริ่มต้น (ทำครั้งเดียว) — เชื่อมต่อ Alpaca Paper Trading")
    print("=" * 66)
    api_key = input("วาง ALPACA API KEY    : ").strip()
    secret_key = input("วาง ALPACA SECRET KEY : ").strip()
    if not api_key or not secret_key:
        print("[ยกเลิก] กรุณากรอก API Key ให้ครบถ้วน")
        sys.exit(1)

    env_path.write_text(
        f"ALPACA_API_KEY={api_key}\nALPACA_SECRET_KEY={secret_key}\n",
        encoding="utf-8",
    )
    return api_key, secret_key


# ==============================================================================
# 2. DATA PIPELINE & EARNINGS BLACKOUT
# ==============================================================================
def fetch_consolidated_bars(
    symbols: List[str], data_client: StockHistoricalDataClient
) -> Dict[str, pd.DataFrame]:
    result: Dict[str, pd.DataFrame] = {}

    try:
        raw = yf.download(
            tickers=symbols,
            period="4y",
            interval="1d",
            auto_adjust=True,
            group_by="ticker",
            progress=False,
            threads=True,
        )
        if not raw.empty:
            is_multi = isinstance(raw.columns, pd.MultiIndex)
            lvl0 = set(raw.columns.get_level_values(0)) if is_multi else set()
            for sym in symbols:
                try:
                    if is_multi:
                        if sym not in lvl0:
                            continue
                        sub = raw[sym].copy()
                    else:
                        sub = raw.copy()
                    sub = sub.rename(columns=str.lower)
                    cols = [c for c in ["open", "high", "low", "close", "volume"] if c in sub.columns]
                    if len(cols) < 5:
                        continue
                    sub = sub[cols].dropna()
                    sub.index = pd.to_datetime(sub.index, utc=True).normalize()
                    sub = sub[~sub.index.duplicated(keep="last")].sort_index()
                    if len(sub) >= 250:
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
                symbol_or_symbols=missing,
                timeframe=TimeFrame.Day,
                start=start_dt,
                feed=DataFeed.IEX,
                adjustment=Adjustment.ALL,
            )
            bars = data_client.get_stock_bars(req)
            if not bars.df.empty:
                avail = set(bars.df.index.get_level_values(0))
                for sym in missing:
                    if sym in avail:
                        df = bars.df.xs(sym, level="symbol")[["open", "high", "low", "close", "volume"]].copy()
                        df.index = pd.to_datetime(df.index, utc=True).normalize()
                        df = df[~df.index.duplicated(keep="last")].sort_index()
                        if len(df) >= 240:
                            result[sym] = df
        except Exception as exc:
            print(f"[Data] Fallback Alpaca ไม่สำเร็จสำหรับ {missing}: {exc}")

    return result


def check_earnings_blackout(symbol: str, blackout_days: int = _EARNINGS_BLACKOUT_DAYS) -> Tuple[bool, str]:
    today_d = datetime.now(timezone.utc).date()
    upcoming_dates: List[date] = []

    try:
        ticker = yf.Ticker(symbol)
        cal = ticker.calendar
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
        elif isinstance(cal, pd.DataFrame) and not cal.empty:
            if "Earnings Date" in cal.index:
                for val in cal.loc["Earnings Date"].values:
                    if pd.notna(val):
                        upcoming_dates.append(pd.to_datetime(val).date())
    except Exception:
        return False, ""

    for ed in upcoming_dates:
        delta = (ed - today_d).days
        if 0 <= delta <= blackout_days:
            return True, ed.strftime("%Y-%m-%d")

    return False, ""


# ==============================================================================
# 3. FEATURE ENGINEERING & RECENCY-WEIGHTED AI ENGINE (กัน Regime Shift)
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
    closes = df["close"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    atrs = df["atr14"].to_numpy()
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

    X = train[_FEATURES].to_numpy()
    y = train["target"].astype(int).to_numpy()
    if len(np.unique(y)) < 2:
        return None

    # Time-Decay Weighting: ให้โมเดลปรับตัวเข้ากับภาวะตลาดล่าสุดเร็วขึ้นเมื่อเกิด Regime Shift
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
    price = float(latest["close"])
    open_px = float(latest["open"])
    atr = float(latest["atr14"])
    atr_pct = float(latest["atr_pct"])

    # Overnight Gap Guard & High Volatility Cap
    overnight_gap_pct = abs((open_px / prev_close) - 1.0) if prev_close > 0 else 0.0
    gap_safe = overnight_gap_pct < _MAX_OVERNIGHT_GAP
    vol_safe = atr_pct <= _MAX_ATR_PCT
    trend_ok = bool(price > latest["ema50"] and latest["adx14"] >= 18.0 and latest["rsi14"] < 72.0)

    return {
        "price": price,
        "atr": atr,
        "atr_pct": atr_pct,
        "overnight_gap_pct": overnight_gap_pct,
        "gap_safe": gap_safe,
        "vol_safe": vol_safe,
        "live_prob": live_prob,
        "past_acc": past_acc,
        "past_signals": past_signals,
        "trend_ok": trend_ok,
        "stop_loss": max(0.01, min(round(price - _SL_ATR * atr, 2), round(price - 0.05, 2))),
        "take_profit": max(round(price + _TP_ATR * atr, 2), round(price + 0.05, 2)),
    }


# ==============================================================================
# 4. ACTIVE POSITION MANAGER (TIME-STOP + TRAILING STOP)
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

    for pos in positions:
        sym = pos.symbol
        if sym not in open_meta:
            entry_dt_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            try:
                hist_orders = trading.get_orders(
                    filter=GetOrdersRequest(
                        status=QueryOrderStatus.CLOSED, symbols=[sym], limit=20
                    )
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
                tr = pd.concat(
                    [(df["high"] - df["low"]), (df["high"] - prev_c).abs(), (df["low"] - prev_c).abs()],
                    axis=1,
                ).max(axis=1)
                est_atr = float(tr.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1])

            open_meta[sym] = {
                "entry_date": entry_dt_str,
                "entry_price": float(pos.avg_entry_price),
                "entry_atr": est_atr if est_atr > 0 else float(pos.avg_entry_price) * 0.02,
            }

    latest_market_day = spy_dates[-1]

    for pos in positions:
        sym = pos.symbol
        meta = open_meta[sym]
        entry_ts = pd.Timestamp(meta["entry_date"], tz="UTC").normalize()
        trading_days_held = int(((spy_dates > entry_ts) & (spy_dates <= latest_market_day)).sum())

        sym_orders = [o for o in open_orders if o.symbol == sym]
        cur_px = float(pos.current_price)
        entry_px = float(pos.avg_entry_price)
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
                pl = float(pos.unrealized_pl)
                actions.append(
                    f"⏱️ [TIME-STOP] ปิด {sym} หลังถือครบ {trading_days_held} วันทำการ "
                    f"(~${cur_px:,.2f} | P&L ${pl:+,.2f}) -> กดขายปิดไม้ในแอปไทยตามด้วย!"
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
                target_sl = round(
                    max(entry_px + 0.05, cur_px - (_TRAIL_DIST_ATR * atr)), 2
                )
                if target_sl >= cur_sl + 0.05 and target_sl <= cur_px - 0.05:
                    try:
                        trading.replace_order_by_id(
                            order_id=sl_order.id,
                            order_data=ReplaceOrderRequest(stop_price=target_sl),
                        )
                        actions.append(
                            f"🔒 [TRAIL SL] เลื่อน SL ของ {sym} ขึ้นเป็น ${target_sl:,.2f} "
                            f"(ล็อกกำไรเหนือทุน ${entry_px:,.2f}) -> ปรับ Price Alert SL ในแอปไทยตาม!"
                        )
                    except Exception as exc:
                        actions.append(f"⚠️ เลื่อน Trailing SL {sym} ไม่สำเร็จ: {exc}")

    return actions, closed_symbols


# ==============================================================================
# 5. CLOSED TRADES RECONCILIATION, DRIFT & LOSS-STREAK COOLDOWN
# ==============================================================================
def reconcile_closed_trades_and_guards(
    trading: TradingClient,
    state: dict,
    active_pos_syms: set,
    now_th_dt: datetime,
) -> Tuple[List[dict], Optional[float], int, bool, bool, str]:
    recorded_ids = set(state.get("recorded_order_ids", []))
    open_meta = state.get("open_meta", {})
    newly_closed: List[dict] = []

    try:
        since_dt = datetime.now(timezone.utc) - timedelta(days=5)
        closed_orders = trading.get_orders(
            filter=GetOrdersRequest(
                status=QueryOrderStatus.CLOSED, after=since_dt, limit=100
            )
        )
        sell_fills = [
            o for o in closed_orders
            if o.side == OrderSide.SELL
            and o.status == OrderStatus.FILLED
            and str(o.id) not in recorded_ids
            and o.filled_avg_price
            and o.filled_qty
        ]
        buy_fills_by_sym: Dict[str, float] = {}
        for o in sorted(
            [x for x in closed_orders if x.side == OrderSide.BUY and x.status == OrderStatus.FILLED and x.filled_avg_price],
            key=lambda x: x.filled_at or datetime.min.replace(tzinfo=timezone.utc),
        ):
            buy_fills_by_sym[o.symbol] = float(o.filled_avg_price)

        for o in sell_fills:
            sym = o.symbol
            exit_px = float(o.filled_avg_price)
            qty = float(o.filled_qty)
            entry_px = (
                float(open_meta[sym]["entry_price"])
                if sym in open_meta and open_meta[sym].get("entry_price")
                else buy_fills_by_sym.get(sym, 0.0)
            )
            pnl = (exit_px - entry_px) * qty if entry_px > 0 else 0.0
            pnl_pct = ((exit_px / entry_px) - 1.0) * 100.0 if entry_px > 0 else 0.0

            otype = getattr(o, "order_type", None) or getattr(o, "type", None)
            if otype == OrderType.LIMIT:
                reason = "TAKE_PROFIT"
            elif otype == OrderType.STOP:
                reason = "STOP_LOSS_OR_TRAIL"
            else:
                reason = "TIME_STOP_OR_MANUAL"

            closed_at = (
                o.filled_at.astimezone(timezone(timedelta(hours=7))).strftime("%Y-%m-%d %H:%M")
                if o.filled_at
                else now_th_dt.strftime("%Y-%m-%d %H:%M")
            )

            newly_closed.append({
                "order_id": str(o.id),
                "closed_at": closed_at,
                "symbol": sym,
                "qty": qty,
                "entry_price": round(entry_px, 2),
                "exit_price": round(exit_px, 2),
                "pnl": round(pnl, 2),
                "pnl_pct": round(pnl_pct, 2),
                "reason": reason,
            })
            state.setdefault("recorded_order_ids", []).append(str(o.id))
    except Exception as exc:
        print(f"[Reconcile] ดึงออเดอร์ที่ปิดแล้วไม่สำเร็จ: {exc}")

    for sym in list(open_meta.keys()):
        if sym not in active_pos_syms:
            del open_meta[sym]

    if newly_closed:
        append_csv_rows(
            _TRADES_CSV,
            newly_closed,
            ["order_id", "closed_at", "symbol", "qty", "entry_price", "exit_price", "pnl", "pnl_pct", "reason"],
        )

    live_winrate: Optional[float] = None
    total_closed = 0
    drift_paused = False
    cooldown_active = False
    cooldown_note = ""

    if _TRADES_CSV.exists():
        try:
            hist_df = pd.read_csv(_TRADES_CSV)
            valid_df = hist_df[hist_df["entry_price"] > 0]
            total_closed = len(valid_df)
            if total_closed > 0:
                recent = valid_df.tail(_DRIFT_WINDOW)
                live_winrate = float((recent["pnl"] > 0).mean())
                if len(recent) >= _DRIFT_WINDOW and live_winrate < _DRIFT_MIN_WINRATE:
                    drift_paused = True

                # ตรวจจับ Loss Streak Cooldown (แพ้ติดกัน 3 ไม้รวด -> พักซื้อ 3 วันกัน Whipsaw)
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
                                remain = _COOLDOWN_DAYS - days_since
                                cooldown_note = f"แพ้ติดกัน {_LOSS_STREAK_LIMIT} ไม้ -> พักระบบกัน Whipsaw อีก {remain} วัน"
                        except Exception:
                            pass
        except Exception:
            pass

    return newly_closed, live_winrate, total_closed, drift_paused, cooldown_active, cooldown_note


# ==============================================================================
# 6. CORRELATION GUARD & THAI APP CHEAT-SHEET BUILDER (สุทธิหลังค่าแลกเงิน)
# ==============================================================================
def max_correlation_with_held(
    cand_sym: str, held_syms: set, market_data: Dict[str, pd.DataFrame]
) -> float:
    if not held_syms or cand_sym not in market_data:
        return 0.0
    cand_ret = market_data[cand_sym]["close"].pct_change().tail(60)
    max_corr = 0.0
    for h_sym in held_syms:
        if h_sym not in market_data or h_sym == cand_sym:
            continue
        h_ret = market_data[h_sym]["close"].pct_change().tail(60)
        aligned = pd.concat([cand_ret, h_ret], axis=1).dropna()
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

        entry_px = cand["price"]
        tp_px = cand["take_profit"]
        sl_px = cand["stop_loss"]
        tp_pct = ((tp_px / entry_px) - 1.0) * 100.0
        sl_pct = ((sl_px / entry_px) - 1.0) * 100.0

        # ด่านกันค่าแลกเงินกินกำไร: เป้ากำไรต้อง >= 4% เท่านั้นถึงจะส่งโพยให้แอปไทย
        if tp_pct < _THAI_MIN_TP_PCT:
            filtered_notes.append(f"{sym}: ตัดออกจากโพยแอปไทย เพราะเป้า TP ({tp_pct:.1f}%) แคบเกินไม่คุ้มค่าแลกเงิน")
            continue

        # หักส่วนต่างค่าแลกเงิน/ค่าธรรมเนียม ~0.8% เพื่อให้เห็นตัวเลขบาทสุทธิจริง
        net_tp_pct = tp_pct - (_THAI_FEE_FX_DRAG * 100.0)
        net_sl_pct = sl_pct - (_THAI_FEE_FX_DRAG * 100.0)
        max_chase_px = round(entry_px * (1.0 + _THAI_MAX_CHASE_PCT), 2)

        picks.append({
            "symbol": sym,
            "sector": cand["sector"],
            "prob": cand["live_prob"] * 100.0,
            "thb_amount": thb_per_trade,
            "usd_amount": usd_per_trade,
            "entry_px": entry_px,
            "max_chase_px": max_chase_px,
            "tp_px": tp_px,
            "sl_px": sl_px,
            "tp_pct": tp_pct,
            "sl_pct": sl_pct,
            "est_net_tp_thb": thb_per_trade * (net_tp_pct / 100.0),
            "est_net_sl_thb": thb_per_trade * (net_sl_pct / 100.0),
        })
        check_set.add(sym)

    return picks, filtered_notes


# ==============================================================================
# 7. TELEGRAM REPORT BUILDER
# ==============================================================================
def build_telegram_report(
    now_th: str,
    equity: float,
    daily_pnl: float,
    daily_pnl_pct: float,
    positions: list,
    market_open: bool,
    regime_code: str,
    size_mult: float,
    regime_reason: str,
    vix_level: float,
    vix_chg_pct: float,
    kill_switch: bool,
    drift_paused: bool,
    cooldown_active: bool,
    cooldown_note: str,
    live_winrate: Optional[float],
    total_closed: int,
    mgmt_actions: List[str],
    newly_closed: List[dict],
    scan_rows: List[dict],
    executed_orders: List[str],
    skipped_notes: List[str],
    thai_picks: List[dict],
    my_capital_thb: float,
    my_max_slots: int,
    usd_thb: float,
) -> str:
    pnl_emoji = "🟢" if daily_pnl >= 0 else "🔴"
    market_txt = "🟢 เปิดทำการ" if market_open else "⏸️ ปิดอยู่ (โพยเตรียมล่วงหน้า)"

    if regime_code == "BULL":
        regime_txt = f"🟢 ปกติเต็มกำลัง 100% ({regime_reason})"
    elif regime_code == "CAUTION":
        regime_txt = f"🟡 ระวัง Whipsaw ลดไม้เหลือ 50% ({regime_reason})"
    else:
        regime_txt = f"🔴 งดซื้อ 0% ({regime_reason})"

    if kill_switch:
        safety_txt = "🚨 ล็อกหยุดซื้อ (พอร์ตวันนี้ลบเกิน 2%)"
    elif drift_paused:
        safety_txt = "🚨 พักระบบ (AI Drift ต่ำกว่าเกณฑ์)"
    elif cooldown_active:
        safety_txt = f"🧊 คูลดาวน์ ({cooldown_note})"
    else:
        safety_txt = "🟢 ทำงานปกติทุกด่าน"

    wr_txt = (
        f"{live_winrate * 100:.1f}% (จาก {total_closed} ไม้)"
        if live_winrate is not None
        else "กำลังสะสมสถิติ"
    )

    eff_thb_per_slot = (my_capital_thb / my_max_slots) * max(size_mult, 0.0)
    buying_blocked = kill_switch or drift_paused or cooldown_active or (regime_code == "RISK_OFF")

    lines = [
        f"🤖 <b>รายงานบอท AI V3.3 Self-Learning</b> [🧠 {html.escape(_CHAMPION_NAME)}]",
        f"🕒 {html.escape(now_th)}",
        "",
        f"📱 <b>โพยซื้อเศษหุ้นในแอปไทย (ทุน ฿{my_capital_thb:,.0f} | สูงสุด {my_max_slots} ไม้)</b>",
    ]

    if buying_blocked:
        reason_stop = (
            "เบรกฉุกเฉิน Daily Loss Limit" if kill_switch
            else ("AI Drift ต่ำกว่าเกณฑ์" if drift_paused
            else (cooldown_note if cooldown_active else regime_reason))
        )
        lines.append(f"• ⛔ <b>วันนี้งดซื้อใหม่</b> ({html.escape(reason_stop)}) แนะนำถือเงินสดรอ")
    else:
        size_label = "ขนาดไม้ปกติ 100%" if size_mult >= 1.0 else "โหมดระวัง Whipsaw ลดขนาดไม้เหลือ 50%"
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
                    f"   💵 กดซื้อเศษหุ้น: <b>฿{p['thb_amount']:,.0f}</b> (~${p['usd_amount']:,.2f})",
                    f"   🎯 ราคาอ้างอิง: <b>${p['entry_px']:,.2f}</b> (⛔ ห้ามไล่ซื้อเกิน <b>${p['max_chase_px']:,.2f}</b>)",
                    f"   🟢 ตั้ง Limit Sell / Alert TP: <b>${p['tp_px']:,.2f}</b> ({p['tp_pct']:+.1f}% | สุทธิ ~฿{p['est_net_tp_thb']:+,.0f})",
                    f"   🔴 ตั้ง Alert SL: <b>${p['sl_px']:,.2f}</b> ({p['sl_pct']:+.1f}% | สุทธิ ~฿{p['est_net_sl_thb']:+,.0f})",
                ])
            lines.append("<i>* ตัวเลขบาทหักเผื่อค่าแลกเงิน/ค่าธรรมเนียม ~0.8% แล้ว | ถือครบ 2 ตัวให้ข้ามโพยใหม่</i>")
        else:
            lines.append("• ⏳ วันนี้ยังไม่มีหุ้นผ่านเกณฑ์ครบทุกด่าน (รวมด่าน Gap และความคุ้มค่าแลกเงิน) ถือเงินสดรอ")

    if mgmt_actions:
        lines.append("")
        lines.append("🛠️ <b>แจ้งเตือนจัดการไม้เดิม (Time-Stop / Trailing SL)</b>")
        for act in mgmt_actions:
            lines.append(f"• {html.escape(act)}")

    if newly_closed:
        lines.append("")
        lines.append("🏁 <b>ไม้ที่เพิ่งปิดสถานะในพอร์ตจำลอง (เช็กขายตามวินัย!)</b>")
        for t in newly_closed:
            icon = "🟢" if t["pnl"] >= 0 else "🔴"
            lines.append(
                f"• {icon} <b>{html.escape(t['symbol'])}</b> {t['pnl']:+,.2f}$ ({t['pnl_pct']:+.1f}%) "
                f"[{html.escape(t['reason'])}]"
            )
        lines.append("<i>👉 หากยังมีหุ้นด้านบนค้างอยู่ในแอปไทย ให้กดขายปิดไม้ตามแผนเพื่อรักษาวินัย 2:1</i>")

    lines.extend([
        "",
        "💼 <b>พอร์ตจำลองอ้างอิง (Alpaca Paper)</b>",
        f"• มูลค่าพอร์ต: <b>${equity:,.2f}</b> | วันนี้: {pnl_emoji} ${daily_pnl:+,.2f} ({daily_pnl_pct * 100:+.2f}%)",
        f"• ถือครอง: {len(positions)}/{_MAX_POSITIONS} ตัว | Live Win Rate: {wr_txt}",
    ])

    if positions:
        for p in positions:
            pl = float(p.unrealized_pl)
            pl_pct = float(p.unrealized_plpc) * 100
            icon = "🟢" if pl >= 0 else "🔴"
            lines.append(
                f"  - <b>{html.escape(p.symbol)}</b> (${float(p.current_price):,.2f}) {icon} {pl_pct:+.1f}%"
            )

    lines.extend([
        "",
        "🛡️ <b>เกราะป้องกันตลาด & Top ผลสแกน AI</b>",
        f"• ตลาด: {market_txt} | VIX: <b>{vix_level:.1f}</b> ({vix_chg_pct:+.1f}%)",
        f"• ภาวะ SPY: {html.escape(regime_txt)}",
        f"• ระบบความปลอดภัย: {html.escape(safety_txt)}",
    ])

    top_rows = sorted(scan_rows, key=lambda r: r["prob"], reverse=True)[:8]
    table_lines = ["หุ้น  | กลุ่ม |   ราคา  | AI%  | สถานะ"]
    table_lines.append("-" * 39)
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
# 8. MAIN ORCHESTRATOR
# ==============================================================================
def run_flagship_bot() -> None:
    load_learned_config()
    api_key, secret_key = load_or_ask_keys()
    my_capital_thb = get_float_env("MY_CAPITAL_THB", _DEFAULT_CAPITAL_THB)
    my_max_slots = get_int_env("MY_MAX_SLOTS", _DEFAULT_MY_MAX_SLOTS)
    usd_thb = fetch_usd_thb_rate()
    vix_level, vix_chg_pct = fetch_vix_metrics()

    now_th_dt = datetime.now(timezone(timedelta(hours=7)))
    now_th = now_th_dt.strftime("%d/%m/%Y %H:%M น.")
    today_str = now_th_dt.strftime("%Y-%m-%d")
    state = load_state()

    print(
        f"\n=== Auto AI US Stock Bot V3.2 Anti-Fragile ({now_th}) | "
        f"ทุน: ฿{my_capital_thb:,.0f} | VIX: {vix_level:.1f} ({vix_chg_pct:+.1f}%) ==="
    )
    try:
        trading = TradingClient(api_key, secret_key, paper=True)
        data_client = StockHistoricalDataClient(api_key, secret_key)
        account = trading.get_account()
        clock = trading.get_clock()
    except Exception as exc:
        err_msg = f"เชื่อมต่อ Alpaca ไม่สำเร็จ: {exc}"
        print(f"[ผิดพลาด] {err_msg}")
        send_telegram_message(
            f"🚨 <b>บอท AI V3.2 ขัดข้อง</b> ({html.escape(now_th)})\n{html.escape(err_msg)}"
        )
        return

    equity = float(account.equity)
    last_equity = float(account.last_equity)
    buying_power = float(account.buying_power)
    daily_pnl = equity - last_equity
    daily_pnl_pct = (daily_pnl / last_equity) if last_equity > 0 else 0.0
    kill_switch = daily_pnl_pct <= _DAILY_KILL_SWITCH

    positions = trading.get_all_positions()
    open_orders = trading.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN))

    all_symbols = [_BENCHMARK, *list(_UNIVERSE.keys())]
    market_data = fetch_consolidated_bars(all_symbols, data_client)
    if _BENCHMARK not in market_data:
        err_msg = "ไม่สามารถดึงข้อมูลดัชนีอ้างอิง SPY ได้"
        print(f"[ผิดพลาด] {err_msg}")
        send_telegram_message(f"🚨 <b>บอท AI V3.2 ขัดข้อง</b>\n{html.escape(err_msg)}")
        return

    spy_df = market_data[_BENCHMARK]
    regime_code, size_mult, regime_reason = evaluate_market_regime(spy_df, vix_level, vix_chg_pct)
    market_allow_buy = regime_code in ("BULL", "CAUTION") and size_mult > 0

    # ด่าน A: จัดการหุ้นเดิม (Time-Stop 10 วัน + Trailing Stop)
    mgmt_actions, closed_now = manage_existing_positions(
        trading=trading,
        positions=positions,
        open_orders=open_orders,
        market_data=market_data,
        spy_dates=spy_df.index,
        state=state,
        market_open=bool(clock.is_open),
    )

    if closed_now:
        time.sleep(1.5)
        account = trading.get_account()
        equity = float(account.equity)
        buying_power = float(account.buying_power)
        positions = trading.get_all_positions()
        open_orders = trading.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN))

    active_pos_syms = {p.symbol for p in positions}
    active_symbols = active_pos_syms | {o.symbol for o in open_orders}

    # ด่าน B: บันทึกไม้ที่ปิดแล้ว + เช็ก AI Drift + เช็ก Loss-Streak Cooldown
    (
        newly_closed,
        live_winrate,
        total_closed,
        drift_paused,
        cooldown_active,
        cooldown_note,
    ) = reconcile_closed_trades_and_guards(
        trading=trading,
        state=state,
        active_pos_syms=active_pos_syms,
        now_th_dt=now_th_dt,
    )

    sector_counts: Dict[str, int] = {}
    for sym in active_symbols:
        sec = _UNIVERSE.get(sym, "Other")
        sector_counts[sec] = sector_counts.get(sec, 0) + 1

    # ด่าน C: สแกนหุ้น 16 ตัวด้วย Recency-Weighted AI + Gap Guard + Earnings Filter
    scan_rows: List[dict] = []
    pred_rows: List[dict] = []
    buy_candidates: List[dict] = []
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
            "date": today_str,
            "symbol": sym,
            "price": round(res["price"], 2),
            "atr": round(res["atr"], 4),
            "live_prob": round(res["live_prob"], 4),
            "tp_px": res["take_profit"],
            "sl_px": res["stop_loss"],
            "regime": regime_code,
            "ai_passed": ai_passed,
        })

        near_earnings, earn_date_str = (False, "")
        if ai_passed and res["gap_safe"] and res["vol_safe"] and sym not in active_symbols:
            near_earnings, earn_date_str = check_earnings_blackout(sym)

        if sym in active_symbols:
            short_status = "ถืออยู่"
        elif ai_passed and not res["gap_safe"]:
            short_status = f"Gap({res['overnight_gap_pct']*100:.1f}%)"
        elif ai_passed and not res["vol_safe"]:
            short_status = "เหวี่ยงแรง"
        elif near_earnings:
            short_status = f"ใกล้งบ({earn_date_str[5:]})"
        elif ai_passed and can_buy_overall:
            short_status = "ผ่านเกณฑ์"
            buy_candidates.append({"symbol": sym, "sector": sector, **res})
        elif ai_passed and not market_allow_buy:
            short_status = "ตลาดเสี่ยง"
        elif ai_passed and cooldown_active:
            short_status = "คูลดาวน์"
        else:
            short_status = "รอดู"

        scan_rows.append({
            "symbol": sym,
            "sector": sector,
            "price": res["price"],
            "prob": res["live_prob"] * 100,
            "past_acc": res["past_acc"] * 100,
            "short_status": short_status,
        })

    # สร้างโพยซื้อเศษหุ้นในแอปไทย (ปรับขนาดไม้ตามโหมด BULL/CAUTION และตัดตัวไม่คุ้มค่าแลกเงิน)
    thai_picks, thai_filter_notes = build_thai_app_picks(
        buy_candidates=buy_candidates,
        held_symbols=active_symbols,
        market_data=market_data,
        my_capital_thb=my_capital_thb,
        my_max_slots=my_max_slots,
        usd_thb=usd_thb,
        size_mult=size_mult if can_buy_overall else 0.0,
    )

    # ด่าน D: ส่งคำสั่งซื้อเข้า Alpaca Paper Trading (ปรับขนาดไม้ตาม size_mult)
    executed_orders: List[str] = []
    skipped_notes: List[str] = list(thai_filter_notes)

    if clock.is_open and can_buy_overall and buy_candidates:
        buy_candidates.sort(key=lambda x: x["live_prob"], reverse=True)
        slots = _MAX_POSITIONS - len(active_symbols)

        for cand in buy_candidates:
            sym, sec = cand["symbol"], cand["sector"]
            if slots <= 0:
                skipped_notes.append(f"{sym}: พอร์ตจำลองถือครบ {_MAX_POSITIONS} ตัวแล้ว")
                break

            if sector_counts.get(sec, 0) >= _MAX_PER_SECTOR:
                skipped_notes.append(f"{sym}: ข้ามเพราะถือกลุ่ม {sec} ครบ {_MAX_PER_SECTOR} ตัวแล้ว")
                continue

            corr = max_correlation_with_held(sym, active_symbols, market_data)
            if corr >= _MAX_CORRELATION:
                skipped_notes.append(f"{sym}: ข้ามเพราะวิ่งคล้ายหุ้นที่ถืออยู่ (Corr {corr:.2f})")
                continue

            stop_dist = _SL_ATR * cand["atr"]
            adj_risk = _RISK_PER_TRADE * size_mult
            adj_cap = _MAX_PER_STOCK * size_mult
            qty_risk = int((equity * adj_risk) // stop_dist) if stop_dist > 0 else 0
            qty_cap = int(min(equity * adj_cap, buying_power * 0.95) // cand["price"])
            qty = max(0, min(qty_risk, qty_cap))

            if qty < 1:
                skipped_notes.append(f"{sym}: กำลังซื้อหรือโควตาความเสี่ยงไม่พอซื้อครบ 1 หุ้นเต็ม")
                continue

            try:
                req = MarketOrderRequest(
                    symbol=sym,
                    qty=qty,
                    side=OrderSide.BUY,
                    time_in_force=TimeInForce.GTC,
                    order_class=OrderClass.BRACKET,
                    take_profit=TakeProfitRequest(limit_price=cand["take_profit"]),
                    stop_loss=StopLossRequest(stop_price=cand["stop_loss"]),
                )
                trading.submit_order(order_data=req)

                buying_power -= qty * cand["price"]
                slots -= 1
                active_symbols.add(sym)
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

    # ด่าน E: บันทึก State และประวัติมูลค่าพอร์ตรายวันลง CSV
    append_prediction_log(pred_rows)
    save_state(state)
    append_csv_rows(
        _PORTFOLIO_CSV,
        [{
            "date": today_str,
            "equity": round(equity, 2),
            "daily_pnl": round(daily_pnl, 2),
            "daily_pnl_pct": round(daily_pnl_pct * 100.0, 2),
            "buying_power": round(buying_power, 2),
            "open_positions": len(positions),
            "market_regime": regime_code,
            "live_winrate_pct": round(live_winrate * 100.0, 1) if live_winrate is not None else "",
        }],
        ["date", "equity", "daily_pnl", "daily_pnl_pct", "buying_power", "open_positions", "market_regime", "live_winrate_pct"],
    )

    print(
        f"ภาวะตลาด: {regime_code} (ขนาดไม้ {int(size_mult*100)}%) | "
        f"พอร์ต Paper: ${equity:,.2f} | โพยแอปไทย: {[p['symbol'] for p in thai_picks] or 'ไม่มี'}"
    )

    tg_msg = build_telegram_report(
        now_th=now_th,
        equity=equity,
        daily_pnl=daily_pnl,
        daily_pnl_pct=daily_pnl_pct,
        positions=positions,
        market_open=bool(clock.is_open),
        regime_code=regime_code,
        size_mult=size_mult,
        regime_reason=regime_reason,
        vix_level=vix_level,
        vix_chg_pct=vix_chg_pct,
        kill_switch=kill_switch,
        drift_paused=drift_paused,
        cooldown_active=cooldown_active,
        cooldown_note=cooldown_note,
        live_winrate=live_winrate,
        total_closed=total_closed,
        mgmt_actions=mgmt_actions,
        newly_closed=newly_closed,
        scan_rows=scan_rows,
        executed_orders=executed_orders,
        skipped_notes=skipped_notes,
        thai_picks=thai_picks,
        my_capital_thb=my_capital_thb,
        my_max_slots=my_max_slots,
        usd_thb=usd_thb,
    )
    send_telegram_message(tg_msg)


if __name__ == "__main__":
    run_flagship_bot()