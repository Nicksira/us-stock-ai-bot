import html
import json
import os
import urllib.request
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yfinance as yf
from dotenv import load_dotenv
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import precision_score
from sklearn.model_selection import TimeSeriesSplit

warnings.filterwarnings("ignore")

_UNIVERSE: Dict[str, str] = {
    "NVDA": "Tech", "MSFT": "Tech", "AAPL": "Tech", "AVGO": "Tech",
    "META": "Consumer", "AMZN": "Consumer", "COST": "Consumer", "WMT": "Consumer",
    "JPM": "Finance", "V": "Finance", "GS": "Finance",
    "LLY": "Health", "UNH": "Health",
    "GE": "Industrial", "CAT": "Industrial", "XOM": "Energy",
}
_BENCHMARK = "SPY"
_HORIZON_DAYS = 10
_MIN_PROMOTE_MARGIN_R = 0.05   # สูตรใหม่ต้องชนะสูตรเดิมอย่างน้อย +0.05R ถึงจะยอมเปลี่ยนสมอง
_MIN_TOTAL_OOS_SIGNALS = 40    # ต้องมีสัญญาณทดสอบย้อนหลังอย่างน้อย 40 ครั้งกันฟลุค

_DATA_DIR = Path("data")
_LEARNED_CONFIG = _DATA_DIR / "learned_config.json"
_PRED_LOG_CSV = _DATA_DIR / "prediction_log.csv"
_TRADES_CSV = _DATA_DIR / "closed_trades.csv"
_TRAIN_HIST_CSV = _DATA_DIR / "training_history.csv"

_FEATURES = [
    "ret_1d", "ret_5d", "ret_20d",
    "dist_ema20", "dist_ema50", "dist_ema200",
    "ema_spread", "rsi14", "adx14",
    "atr_pct", "bb_pos", "rvol20",
    "body_ratio", "rs_spy_20d", "spy_trend",
]

# ชุดสมองผู้ท้าชิง 5 สไตล์ (ครอบคลุมตลาดขาขึ้นแรง, ไซด์เวย์, และปรับตัวเร็ว)
_CANDIDATES: List[dict] = [
    {
        "name": "Balanced_V32",
        "sl_atr": 1.5, "tp_atr": 3.0, "min_ai_prob": 0.58, "recency_decay": 1.5,
        "model_params": {"max_iter": 120, "max_depth": 3, "learning_rate": 0.04, "min_samples_leaf": 20, "l2_regularization": 1.5},
    },
    {
        "name": "Fast_Adaptive",
        "sl_atr": 1.5, "tp_atr": 3.0, "min_ai_prob": 0.60, "recency_decay": 2.4,
        "model_params": {"max_iter": 100, "max_depth": 3, "learning_rate": 0.05, "min_samples_leaf": 18, "l2_regularization": 1.8},
    },
    {
        "name": "Conservative_Sniper",
        "sl_atr": 1.4, "tp_atr": 3.2, "min_ai_prob": 0.62, "recency_decay": 1.2,
        "model_params": {"max_iter": 140, "max_depth": 3, "learning_rate": 0.03, "min_samples_leaf": 25, "l2_regularization": 2.5},
    },
    {
        "name": "Trend_Runner_3.5R",
        "sl_atr": 1.6, "tp_atr": 3.6, "min_ai_prob": 0.56, "recency_decay": 1.6,
        "model_params": {"max_iter": 130, "max_depth": 4, "learning_rate": 0.035, "min_samples_leaf": 24, "l2_regularization": 2.0},
    },
    {
        "name": "Tight_Swing_2.4R",
        "sl_atr": 1.3, "tp_atr": 2.4, "min_ai_prob": 0.60, "recency_decay": 2.0,
        "model_params": {"max_iter": 110, "max_depth": 3, "learning_rate": 0.04, "min_samples_leaf": 20, "l2_regularization": 1.5},
    },
]


def send_telegram(html_msg: str) -> None:
    load_dotenv(Path(".env"))
    token = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (os.getenv("TELEGRAM_CHAT_ID") or "").strip()
    if not token or not chat_id:
        print("[Telegram] ข้ามการส่งแจ้งเตือน (ไม่มี Token/Chat ID)")
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = json.dumps({
        "chat_id": chat_id, "text": html_msg[:4000],
        "parse_mode": "HTML", "disable_web_page_preview": True,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            if resp.status == 200:
                print("[Telegram] ส่งรายงานวิวัฒนาการรายสัปดาห์สำเร็จ")
    except Exception as exc:
        print(f"[Telegram] ส่งไม่สำเร็จ: {exc}")


def fetch_bars(symbols: List[str]) -> Dict[str, pd.DataFrame]:
    result: Dict[str, pd.DataFrame] = {}
    raw = yf.download(
        tickers=symbols, period="4y", interval="1d",
        auto_adjust=True, group_by="ticker", progress=False, threads=True,
    )
    if raw.empty:
        return result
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
            if len(sub) >= 250:
                result[sym] = sub
        except Exception:
            continue
    return result


def build_features(df: pd.DataFrame, spy_df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    close, high, low, open_, vol = d["close"], d["high"], d["low"], d["open"], d["volume"]
    d["ret_1d"] = np.log(close / close.shift(1))
    d["ret_5d"] = np.log(close / close.shift(5))
    d["ret_20d"] = np.log(close / close.shift(20))

    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    ema200 = close.ewm(span=200, adjust=False).mean()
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


def evaluate_candidate(cand: dict, feat_map: Dict[str, pd.DataFrame]) -> dict:
    """ประเมินสูตรโมเดลแบบ Purged Walk-Forward ข้ามทั้ง 16 หุ้น"""
    sl_atr = float(cand["sl_atr"])
    tp_atr = float(cand["tp_atr"])
    min_prob = float(cand["min_ai_prob"])
    decay = float(cand["recency_decay"])
    m_params = dict(cand["model_params"])

    all_preds: List[int] = []
    all_true: List[int] = []

    for sym, df in feat_map.items():
        closes = df["close"].to_numpy()
        highs = df["high"].to_numpy()
        lows = df["low"].to_numpy()
        atrs = df["atr14"].to_numpy()
        n = len(df)
        targets = np.full(n, np.nan, dtype=float)

        for i in range(n - _HORIZON_DAYS):
            if np.isnan(atrs[i]) or atrs[i] <= 0:
                continue
            tp_px = closes[i] + tp_atr * atrs[i]
            sl_px = closes[i] - sl_atr * atrs[i]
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
        train = work.dropna(subset=_FEATURES + ["target"])
        if len(train) < 240:
            continue

        X = train[_FEATURES].to_numpy()
        y = train["target"].astype(int).to_numpy()
        if len(np.unique(y)) < 2:
            continue

        weights = np.exp(np.linspace(-decay, 0.0, len(y)))
        tscv = TimeSeriesSplit(n_splits=4, gap=_HORIZON_DAYS)
        for tr_idx, val_idx in tscv.split(X):
            if len(np.unique(y[tr_idx])) < 2:
                continue
            m = HistGradientBoostingClassifier(**m_params, random_state=42)
            m.fit(X[tr_idx], y[tr_idx], sample_weight=weights[tr_idx])
            probs = m.predict_proba(X[val_idx])[:, 1]
            preds = (probs >= min_prob).astype(int)
            sel = preds == 1
            if sel.any():
                all_preds.extend(preds[sel].tolist())
                all_true.extend(y[val_idx][sel].tolist())

    total_signals = len(all_preds)
    if total_signals == 0:
        return {"signals": 0, "precision": 0.0, "expectancy_r": -9.9}

    prec = float(precision_score(all_true, all_preds, zero_division=0))
    rr = tp_atr / sl_atr
    # หักค่าเสียดทานตลาด (Slippage + Fee) 0.05R เพื่อให้ประเมินแบบอนุรักษ์นิยม
    exp_r = (prec * rr) - ((1.0 - prec) * 1.0) - 0.05
    return {
        "signals": total_signals,
        "precision": round(prec, 4),
        "expectancy_r": round(exp_r, 4),
    }


def grade_self_feedback(bars_map: Dict[str, pd.DataFrame]) -> Tuple[Dict[str, float], dict]:
    """ตรวจข้อสอบคำทำนายย้อนหลัง + ผลเทรดจริง เพื่อปรับเกณฑ์ความเข้มงวดรายตัว"""
    sym_outcomes: Dict[str, List[int]] = {}
    graded_preds = 0
    pred_wins = 0

    # 1. ตรวจคำทำนายที่บอทจดไว้เมื่อ >= 10 วันทำการก่อน
    if _PRED_LOG_CSV.exists():
        try:
            pdf = pd.read_csv(_PRED_LOG_CSV)
            passed_df = pdf[pdf["ai_passed"].astype(str).str.lower() == "true"]
            for _, row in passed_df.iterrows():
                sym = str(row["symbol"])
                if sym not in bars_map:
                    continue
                df = bars_map[sym]
                pred_ts = pd.Timestamp(str(row["date"]), tz="UTC").normalize()
                future = df[df.index > pred_ts].head(_HORIZON_DAYS)
                if len(future) < _HORIZON_DAYS:
                    continue
                tp_px, sl_px = float(row["tp_px"]), float(row["sl_px"])
                win = 0
                for _, bar in future.iterrows():
                    if float(bar["low"]) <= sl_px:
                        win = 0
                        break
                    if float(bar["high"]) >= tp_px:
                        win = 1
                        break
                sym_outcomes.setdefault(sym, []).append(win)
                graded_preds += 1
                pred_wins += win
        except Exception as exc:
            print(f"[Self-Grade] อ่าน prediction_log ไม่สำเร็จ: {exc}")

    # 2. รวมผลไม้ที่ปิดจริงใน Alpaca Paper (ให้น้ำหนัก x2 เพราะเป็นผลการเทรดจริง)
    live_trades_cnt = 0
    if _TRADES_CSV.exists():
        try:
            tdf = pd.read_csv(_TRADES_CSV)
            tdf = tdf[tdf["entry_price"] > 0]
            for _, row in tdf.tail(60).iterrows():
                sym = str(row["symbol"])
                win = 1 if float(row["pnl"]) > 0 else 0
                sym_outcomes.setdefault(sym, []).extend([win, win])
                live_trades_cnt += 1
        except Exception as exc:
            print(f"[Self-Grade] อ่าน closed_trades ไม่สำเร็จ: {exc}")

    # 3. คำนวณค่าปรับเกณฑ์ AI รายตัว (Penalty เมื่อแพ้บ่อย / Boost เล็กน้อยเมื่อแม่นต่อเนื่อง)
    symbol_adj: Dict[str, float] = {}
    for sym, results in sym_outcomes.items():
        recent = results[-8:]
        if len(recent) < 2:
            continue
        wr = sum(recent) / len(recent)
        if wr < 0.35:
            symbol_adj[sym] = 0.06      # ลงโทษ: ต้องมั่นใจสูงขึ้น +6% ถึงจะยอมซื้อ
        elif wr < 0.45:
            symbol_adj[sym] = 0.03      # เฝ้าระวัง: ต้องมั่นใจสูงขึ้น +3%
        elif wr >= 0.65 and len(recent) >= 3:
            symbol_adj[sym] = -0.02     # หุ้นเข้ามือ: ผ่อนเกณฑ์ลงได้ 2%

    summary = {
        "graded_predictions": graded_preds,
        "prediction_winrate_pct": round((pred_wins / graded_preds) * 100.0, 1) if graded_preds else None,
        "live_trades_analyzed": live_trades_cnt,
    }
    return symbol_adj, summary


def run_weekly_evolution() -> None:
    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    now_th = datetime.now(timezone(timedelta(hours=7))).strftime("%d/%m/%Y %H:%M น.")
    today_str = datetime.now(timezone(timedelta(hours=7))).strftime("%Y-%m-%d")

    print(f"\n=== Weekly AI Self-Evolution Trainer ({now_th}) ===")
    bars = fetch_bars([_BENCHMARK, *list(_UNIVERSE.keys())])
    if _BENCHMARK not in bars:
        print("[Error] ดึงข้อมูล SPY ไม่สำเร็จ")
        return

    spy_df = bars[_BENCHMARK]
    feat_map = {sym: build_features(bars[sym], spy_df) for sym in _UNIVERSE if sym in bars}
    print(f"เตรียมข้อมูลสำเร็จ {len(feat_map)} หุ้น — เริ่มประลองสมอง AI {len(_CANDIDATES)} สูตร...")

    # โหลดแชมป์เก่า (ถ้ามี)
    prev_cfg = None
    if _LEARNED_CONFIG.exists():
        try:
            prev_cfg = json.loads(_LEARNED_CONFIG.read_text(encoding="utf-8"))
        except Exception:
            prev_cfg = None

    scoreboard: List[Tuple[dict, dict]] = []
    for cand in _CANDIDATES:
        metrics = evaluate_candidate(cand, feat_map)
        scoreboard.append((cand, metrics))
        print(
            f"  - {cand['name']:<20} | Signals: {metrics['signals']:>4} | "
            f"OOS WinRate: {metrics['precision']*100:>5.1f}% | Exp: {metrics['expectancy_r']:+.3f}R"
        )

    valid_board = [x for x in scoreboard if x[1]["signals"] >= _MIN_TOTAL_OOS_SIGNALS]
    if not valid_board:
        valid_board = scoreboard

    best_cand, best_metrics = max(valid_board, key=lambda x: x[1]["expectancy_r"])

    # ตรวจสอบ Promotion Guardrail เทียบกับแชมป์เดิมบนข้อมูลชุดเดียวกัน
    evolved = False
    chosen_cand, chosen_metrics = best_cand, best_metrics
    decision_note = "ตั้งค่าสมองแชมป์เริ่มต้นครั้งแรก"

    if prev_cfg and prev_cfg.get("champion_name"):
        prev_name = prev_cfg["champion_name"]
        prev_match = next((x for x in scoreboard if x[0]["name"] == prev_name), None)
        if prev_match:
            cur_cand, cur_metrics = prev_match
            diff_r = best_metrics["expectancy_r"] - cur_metrics["expectancy_r"]
            if best_cand["name"] != prev_name and diff_r >= _MIN_PROMOTE_MARGIN_R:
                evolved = True
                decision_note = f"อัปเกรดสมองใหม่! {prev_name} -> {best_cand['name']} (ชนะขาด {diff_r:+.3f}R)"
            else:
                chosen_cand, chosen_metrics = cur_cand, cur_metrics
                decision_note = f"คงสมองเดิม {prev_name} (ผู้ท้าชิงชนะไม่ถึงเกณฑ์ +{_MIN_PROMOTE_MARGIN_R:.2f}R)"
        else:
            evolved = True
            decision_note = f"เปลี่ยนเป็นสมองแชมป์ {best_cand['name']}"
    else:
        evolved = True

    # ตรวจข้อสอบคำทำนายและผลเทรดจริงรายตัว
    symbol_adj, grade_summary = grade_self_feedback(bars)

    new_cfg = {
        "updated_at": now_th,
        "updated_date": today_str,
        "champion_name": chosen_cand["name"],
        "sl_atr": chosen_cand["sl_atr"],
        "tp_atr": chosen_cand["tp_atr"],
        "min_ai_prob": chosen_cand["min_ai_prob"],
        "recency_decay": chosen_cand["recency_decay"],
        "model_params": chosen_cand["model_params"],
        "oos_metrics": chosen_metrics,
        "symbol_adjustments": symbol_adj,
        "self_grade": grade_summary,
    }
    _LEARNED_CONFIG.write_text(json.dumps(new_cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    # บันทึกประวัติวิวัฒนาการลง CSV
    hist_row = pd.DataFrame([{
        "date": today_str,
        "champion": chosen_cand["name"],
        "evolved": evolved,
        "oos_signals": chosen_metrics["signals"],
        "oos_winrate_pct": round(chosen_metrics["precision"] * 100.0, 2),
        "oos_expectancy_r": chosen_metrics["expectancy_r"],
        "penalized_symbols": len([v for v in symbol_adj.values() if v > 0]),
        "boosted_symbols": len([v for v in symbol_adj.values() if v < 0]),
    }])
    if _TRAIN_HIST_CSV.exists():
        hist_row.to_csv(_TRAIN_HIST_CSV, mode="a", header=False, index=False, encoding="utf-8-sig")
    else:
        hist_row.to_csv(_TRAIN_HIST_CSV, mode="w", header=True, index=False, encoding="utf-8-sig")

    # ส่งรายงานสรุปเข้า Telegram
    penalized = [f"{k} (+{int(v*100)}%)" for k, v in symbol_adj.items() if v > 0]
    boosted = [f"{k} ({int(v*100)}%)" for k, v in symbol_adj.items() if v < 0]
    grade_txt = (
        f"{grade_summary['prediction_winrate_pct']}% (จาก {grade_summary['graded_predictions']} คำทำนาย)"
        if grade_summary["prediction_winrate_pct"] is not None
        else "กำลังสะสมครบ 10 วันทำการ"
    )

    board_lines = ["สูตรโมเดล           | Win%  | Exp(R)"]
    board_lines.append("-" * 37)
    for c, m in sorted(scoreboard, key=lambda x: x[1]["expectancy_r"], reverse=True):
        mark = "*" if c["name"] == chosen_cand["name"] else " "
        board_lines.append(f"{mark}{c['name']:<18} | {m['precision']*100:>4.1f}% | {m['expectancy_r']:+.3f}")

    msg = "\n".join([
        "🧠 <b>รายงานเทรนบอทอัตโนมัติรายสัปดาห์ (V3.3 Self-Learning)</b>",
        f"🕒 {html.escape(now_th)}",
        "",
        f"🏆 <b>สมองแชมป์ปัจจุบัน:</b> <code>{html.escape(chosen_cand['name'])}</code>",
        f"• ผลการตัดสิน: {html.escape(decision_note)}",
        f"• สูตรที่ใช้งาน: TP <b>{chosen_cand['tp_atr']}x</b> / SL <b>{chosen_cand['sl_atr']}x</b> ATR | ขั้นต่ำ AI <b>{int(chosen_cand['min_ai_prob']*100)}%</b>",
        f"• ความแม่นยำ Walk-Forward: <b>{chosen_metrics['precision']*100:.1f}%</b> ({chosen_metrics['signals']} สัญญาณ) | แต้มต่อ <b>{chosen_metrics['expectancy_r']:+.3f}R</b>",
        "",
        "📝 <b>การเรียนรู้จากแผลจริง (Self-Feedback)</b>",
        f"• ตรวจข้อสอบคำทำนายย้อนหลัง: {grade_txt}",
        f"• หุ้นที่ถูกเพิ่มความเข้มงวด: {', '.join(penalized) if penalized else 'ไม่มี'}",
        f"• หุ้นที่แม่นยำต่อเนื่อง: {', '.join(boosted) if boosted else 'กำลังสะสมสถิติ'}",
        "",
        "📊 <b>ตารางคะแนนลานประลองสัปดาห์นี้</b>",
        f"<pre>{html.escape(chr(10).join(board_lines))}</pre>",
    ])
    print(f"\n[สรุป] {decision_note}")
    send_telegram(msg)


if __name__ == "__main__":
    run_weekly_evolution()