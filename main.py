#!/usr/bin/env python3
"""
main.py

Daily Technical Report Generator.

Dependencies:
    pip install yfinance ta pandas numpy matplotlib python-dateutil
"""

import json
import logging
import os
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import time

import numpy as np
import pandas as pd
import yfinance as yf
import ta
import matplotlib.pyplot as plt

# -------------------------
# Configuration
# -------------------------
DEFAULT_EMA_SHORT = 20
DEFAULT_EMA_LONG = 50
DEFAULT_RSI_WINDOW = 14
DEFAULT_RSI_OVERBOUGHT = 70
DEFAULT_RSI_OVERSOLD = 30
DEFAULT_ATR_WINDOW = 14
DEFAULT_ATR_MULTIPLIER_SL = 1.5
DEFAULT_ATR_MULTIPLIER_TGT = 2.5

DEFAULT_SYMBOLS = ["IOC.NS", "BAJAJELEC.NS"]
DEFAULT_PERIOD = "6mo"
DEFAULT_INTERVAL = "1d"
DEFAULT_OUTPUT_JSON = "reports.json"
DEFAULT_OUTPUT_CSV = "reports.csv"
DEFAULT_PLOT_DIR = "plots"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger("tech_reporter")

# -------------------------
# Data class
# -------------------------
@dataclass
class Signal:
    symbol: str
    latest_close: float
    action: str
    reasoning: Dict[str, str]
    rsi: float
    ema_short: float
    ema_long: float
    macd: float
    macd_signal: float
    atr: float
    stoploss: float
    target: float
    timestamp: str

# -------------------------
# Safe download
# -------------------------
def safe_download(symbol: str, period: str, interval: str, max_retries: int = 3) -> pd.DataFrame:
    attempt = 0
    while attempt < max_retries:
        try:
            df = yf.download(symbol, period=period, interval=interval, progress=False, threads=False)
            if df is None or df.empty:
                raise ValueError("Empty data returned by yfinance")

            # Ensure OHLC columns are 1D numeric Series
            for col in ["Open", "High", "Low", "Close"]:
                if col in df.columns:
                    df[col] = pd.Series(df[col].values.squeeze(), index=df.index)
                    df[col] = pd.to_numeric(df[col], errors="coerce")

            df.index = pd.to_datetime(df.index)
            return df
        except Exception as e:
            wait = 1.5 ** attempt
            logger.warning(f"Failed to download {symbol}: {e}, retrying in {wait:.1f}s...")
            time.sleep(wait)
            attempt += 1
    logger.error(f"Giving up on {symbol}")
    return pd.DataFrame()

# -------------------------
# Compute indicators
# -------------------------
def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["Close", "High", "Low"]:
        if col in df.columns:
            df[col] = pd.Series(df[col].values.squeeze(), index=df.index)
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df[f"EMA{DEFAULT_EMA_SHORT}"] = ta.trend.EMAIndicator(close=df["Close"], window=DEFAULT_EMA_SHORT, fillna=False).ema_indicator()
    df[f"EMA{DEFAULT_EMA_LONG}"] = ta.trend.EMAIndicator(close=df["Close"], window=DEFAULT_EMA_LONG, fillna=False).ema_indicator()
    df["RSI"] = ta.momentum.RSIIndicator(close=df["Close"], window=DEFAULT_RSI_WINDOW, fillna=False).rsi()
    macd = ta.trend.MACD(close=df["Close"])
    df["MACD"] = macd.macd()
    df["MACD_SIGNAL"] = macd.macd_signal()
    atr = ta.volatility.AverageTrueRange(high=df["High"], low=df["Low"], close=df["Close"], window=DEFAULT_ATR_WINDOW, fillna=False)
    df["ATR"] = atr.average_true_range()
    return df

# -------------------------
# Signal logic
# -------------------------
def derive_signals(latest_row: pd.Series) -> Tuple[str, Dict[str,str]]:
    reasoning = {}
    ema_s = float(latest_row.get(f"EMA{DEFAULT_EMA_SHORT}", np.nan))
    ema_l = float(latest_row.get(f"EMA{DEFAULT_EMA_LONG}", np.nan))
    if np.isnan(ema_s) or np.isnan(ema_l):
        ema_signal = "Neutral"
        reasoning["ema"] = "Insufficient EMA data"
    else:
        ema_signal = "Bullish" if ema_s > ema_l else "Bearish"
        reasoning["ema"] = f"EMA{DEFAULT_EMA_SHORT} {ema_s:.2f} vs EMA{DEFAULT_EMA_LONG} {ema_l:.2f}"

    macd = float(latest_row.get("MACD", np.nan))
    macd_signal = float(latest_row.get("MACD_SIGNAL", np.nan))
    if np.isnan(macd) or np.isnan(macd_signal):
        macd_sig = "Neutral"
        reasoning["macd"] = "Insufficient MACD data"
    else:
        macd_sig = "Bullish" if macd > macd_signal else "Bearish"
        reasoning["macd"] = f"MACD {macd:.4f} vs Signal {macd_signal:.4f}"

    rsi = float(latest_row.get("RSI", np.nan))
    if np.isnan(rsi):
        rsi_sig = "Neutral"
        reasoning["rsi"] = "Insufficient RSI"
    else:
        if rsi >= DEFAULT_RSI_OVERBOUGHT:
            rsi_sig = "Overbought"
            reasoning["rsi"] = f"RSI {rsi:.2f} >= {DEFAULT_RSI_OVERBOUGHT}"
        elif rsi <= DEFAULT_RSI_OVERSOLD:
            rsi_sig = "Oversold"
            reasoning["rsi"] = f"RSI {rsi:.2f} <= {DEFAULT_RSI_OVERSOLD}"
        else:
            rsi_sig = "Neutral"
            reasoning["rsi"] = f"RSI {rsi:.2f} neutral"

    votes = {"Bullish": 0, "Bearish": 0}
    for s in (ema_signal, macd_sig):
        if s == "Bullish":
            votes["Bullish"] += 1
        elif s == "Bearish":
            votes["Bearish"] += 1
    if rsi_sig == "Oversold":
        votes["Bullish"] += 0.5
    elif rsi_sig == "Overbought":
        votes["Bearish"] += 0.5

    if votes["Bullish"] > votes["Bearish"]:
        action = "BUY"
    elif votes["Bearish"] > votes["Bullish"]:
        action = "SELL"
    else:
        action = "HOLD"

    return action, reasoning

# -------------------------
# Stop/Target
# -------------------------
def compute_stop_target(latest_close: float, atr: float, action: str) -> Tuple[float,float]:
    if np.isnan(atr) or atr <= 0:
        fallback_sl = 0.03
        fallback_tgt = 0.05
        if action=="BUY":
            sl = latest_close*(1-fallback_sl)
            tgt = latest_close*(1+fallback_tgt)
        elif action=="SELL":
            sl = latest_close*(1+fallback_sl)
            tgt = latest_close*(1-fallback_tgt)
        else:
            sl = latest_close*(1-fallback_sl)
            tgt = latest_close*(1+fallback_tgt)
    else:
        if action=="BUY":
            sl = latest_close - atr*DEFAULT_ATR_MULTIPLIER_SL
            tgt = latest_close + atr*DEFAULT_ATR_MULTIPLIER_TGT
        elif action=="SELL":
            sl = latest_close + atr*DEFAULT_ATR_MULTIPLIER_SL
            tgt = latest_close - atr*DEFAULT_ATR_MULTIPLIER_TGT
        else:
            sl = latest_close - atr*DEFAULT_ATR_MULTIPLIER_SL
            tgt = latest_close + atr*DEFAULT_ATR_MULTIPLIER_SL

    return round(sl,2), round(tgt,2)

# -------------------------
# Plotting
# -------------------------
def plot_symbol(df: pd.DataFrame, signal: Signal, save_dir: str = DEFAULT_PLOT_DIR):
    os.makedirs(save_dir, exist_ok=True)
    plt.style.use('seaborn-darkgrid')
    fig, (ax1, ax2) = plt.subplots(2,1,figsize=(12,8), gridspec_kw={"height_ratios":[3,1]}, sharex=True)
    ax1.plot(df.index, df["Close"], label="Close")
    ax1.plot(df.index, df.get(f"EMA{DEFAULT_EMA_SHORT}"), label=f"EMA{DEFAULT_EMA_SHORT}")
    ax1.plot(df.index, df.get(f"EMA{DEFAULT_EMA_LONG}"), label=f"EMA{DEFAULT_EMA_LONG}")
    ax1.axhline(signal.stoploss, color="red", linestyle="--", label="Stoploss")
    ax1.axhline(signal.target, color="green", linestyle="--", label="Target")
    ax1.legend()
    ax1.set_title(f"{signal.symbol} | Action={signal.action} | Close={signal.latest_close}")

    ax2.plot(df.index, df["RSI"], label="RSI")
    ax2.axhline(DEFAULT_RSI_OVERBOUGHT, linestyle="--", color="red")
    ax2.axhline(DEFAULT_RSI_OVERSOLD, linestyle="--", color="green")
    ax2.set_ylabel("RSI")
    ax2.legend()
    plt.tight_layout()
    filename = f"{signal.symbol.replace('.','_')}_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}.png"
    path = os.path.join(save_dir, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info(f"Saved plot for {signal.symbol} at {path}")

# -------------------------
# Analyze symbol
# -------------------------
def analyze_symbol(symbol: str) -> Optional[Signal]:
    df = safe_download(symbol, DEFAULT_PERIOD, DEFAULT_INTERVAL)
    if df.empty:
        logger.warning(f"No data for {symbol}")
        return None

    df_ind = compute_indicators(df)
    df_valid = df_ind.dropna()
    if df_valid.empty:
        logger.warning(f"No valid indicators for {symbol}")
        return None

    latest = df_valid.iloc[-1]
    latest_close = float(latest["Close"])
    action, reasoning = derive_signals(latest)
    atr_val = float(latest.get("ATR", np.nan))
    sl, tgt = compute_stop_target(latest_close, atr_val, action)

    signal = Signal(
        symbol=symbol,
        latest_close=round(latest_close,2),
        action=action,
        reasoning=reasoning,
        rsi=round(float(latest.get("RSI", np.nan)),2),
        ema_short=round(float(latest.get(f"EMA{DEFAULT_EMA_SHORT}", np.nan)),2),
        ema_long=round(float(latest.get(f"EMA{DEFAULT_EMA_LONG}", np.nan)),2),
        macd=round(float(latest.get("MACD", np.nan)),6),
        macd_signal=round(float(latest.get("MACD_SIGNAL", np.nan)),6),
        atr=round(atr_val,4) if not np.isnan(atr_val) else float("nan"),
        stoploss=sl,
        target=tgt,
        timestamp=datetime.utcnow().isoformat()+"Z"
    )

    plot_symbol(df_valid, signal)
    return signal

# -------------------------
# Main
# -------------------------
def main():
    logger.info("Starting technical report run")
    results: List[Dict] = []
    for sym in DEFAULT_SYMBOLS:
        try:
            sig = analyze_symbol(sym)
            if sig:
                results.append(asdict(sig))
                logger.info(f"{sym} -> {sig.action} | Close={sig.latest_close} | SL={sig.stoploss} | TGT={sig.target}")
        except Exception as e:
            logger.exception(f"Error processing {sym}: {e}")

    if results:
        with open(DEFAULT_OUTPUT_JSON,"w") as f:
            json.dump(results,f,indent=2)
        pd.DataFrame(results).to_csv(DEFAULT_OUTPUT_CSV,index=False)
        logger.info(f"Reports saved to {DEFAULT_OUTPUT_JSON} and {DEFAULT_OUTPUT_CSV}")

    logger.info("Run complete.")

if __name__=="__main__":
    main()
