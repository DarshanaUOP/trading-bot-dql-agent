"""
=============================================================================
  DQN Trading System - Comprehensive Backtesting & Performance Evaluation
=============================================================================
  Author      : System Evaluation Module
  Description : Full quantitative backtesting framework for DQN trading agents
                covering profitability, risk, statistical, and robustness metrics
  Output Dir  : ../system-evaluation-matrics/
=============================================================================
"""

import os
import sys
import json
import logging
import warnings
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import scipy.stats as stats
from scipy.stats import wilcoxon, shapiro, ttest_1samp

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

TRADE_ASSETS   = ['AVAX', 'BNB', 'BTC', 'ETH']
MODELS_DIR     = '../dqn-network/models/model_best.h5'
DATA_FILE_TPL  = '../dataset/calculated-data/set2/{asset}-USD-calculated.csv'
OUTPUT_BASE    = '../system-evaluation-matrics'

# Backtesting hyper-parameters
INITIAL_CAPITAL      = 10_000.0   # USD
TRANSACTION_FEE_RATE = 0.001      # 0.1 % per trade
RISK_FREE_RATE       = 0.02       # 2 % annual, for Sharpe / Sortino
N_RANDOM_TRIALS      = 30         # robustness: randomised trials
ROLLING_WINDOW_DAYS  = 30         # rolling-window analysis window
INVESTMENT_HORIZONS  = [7, 14, 30, 60, 90, 180]   # days – horizon sensitivity

# State / action space (must match training configuration)
LOOKBACK_WINDOW  = 20
N_FEATURES       = 10             # number of columns used as model input
ACTION_SPACE     = 3              # 0=Hold, 1=Buy, 2=Sell

# ─────────────────────────────────────────────────────────────────────────────
# DIRECTORY STRUCTURE
# ─────────────────────────────────────────────────────────────────────────────

DIRS = {
    "root"         : OUTPUT_BASE,
    "results"      : f"{OUTPUT_BASE}/results",
    "reports"      : f"{OUTPUT_BASE}/results/reports",
    "metrics_json" : f"{OUTPUT_BASE}/results/metrics_json",
    "metrics_csv"  : f"{OUTPUT_BASE}/results/metrics_csv",
    "robustness"   : f"{OUTPUT_BASE}/results/robustness",
    "benchmarks"   : f"{OUTPUT_BASE}/results/benchmarks",
    "statistical"  : f"{OUTPUT_BASE}/results/statistical_tests",
    "logs"         : f"{OUTPUT_BASE}/logs",
}

for path in DIRS.values():
    Path(path).mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# LOGGING SETUP
# ─────────────────────────────────────────────────────────────────────────────

def setup_logger(asset: str) -> logging.Logger:
    """Create a per-asset logger that mirrors the training-log style."""
    ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path(DIRS["logs"]) / asset
    log_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / f"backtest_{asset}_{ts}.log"
    logger   = logging.getLogger(f"backtest_{asset}_{ts}")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    fmt = logging.Formatter(
        fmt   ="[%(asctime)s] [%(levelname)-8s] [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)

    logger.info("=" * 70)
    logger.info(f"  Backtest session started  |  Asset: {asset}")
    logger.info("=" * 70)
    logger.info(f"  Log file   : {log_file}")
    logger.info(f"  Model      : {MODELS_DIR}")
    logger.info(f"  Capital    : ${INITIAL_CAPITAL:,.2f}")
    logger.info(f"  Fee rate   : {TRANSACTION_FEE_RATE*100:.2f}%")
    logger.info("=" * 70)
    return logger


def setup_master_logger() -> logging.Logger:
    """Top-level logger for the overall backtesting run."""
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = Path(DIRS["logs"]) / f"backtest_master_{ts}.log"

    logger = logging.getLogger(f"backtest_master_{ts}")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    fmt = logging.Formatter(
        fmt   ="[%(asctime)s] [%(levelname)-8s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_data(asset: str, logger: logging.Logger) -> Optional[pd.DataFrame]:
    path = DATA_FILE_TPL.format(asset=asset)
    logger.info(f"Loading data from: {path}")
    if not Path(path).exists():
        logger.error(f"Data file not found: {path}")
        return None
    df = pd.read_csv(path)
    logger.info(f"Loaded {len(df):,} rows, {df.shape[1]} columns")
    # ensure datetime index if column present
    for col in ["datetime", "date", "timestamp", "time", "Date", "Datetime"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])
            df.set_index(col, inplace=True)
            break
    df.sort_index(inplace=True)
    df.dropna(inplace=True)
    logger.info(f"After cleaning: {len(df):,} rows  |  date range: {df.index[0]} → {df.index[-1]}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# MODEL LOADING  (graceful fallback to random policy)
# ─────────────────────────────────────────────────────────────────────────────

# Populated by load_model(); used by build_state() and get_action()
MODEL_INPUT_SHAPE: Optional[Tuple] = None   # e.g. (5,) or (20, 10)


def load_model(logger: logging.Logger):
    """
    Load the trained DQN model and auto-detect its expected input shape.
    Falls back to a random-action policy if the file is missing or broken.
    """
    global MODEL_INPUT_SHAPE
    try:
        import tensorflow as tf
        if not Path(MODELS_DIR).exists():
            raise FileNotFoundError(f"Model not found at: {MODELS_DIR}")
        model = tf.keras.models.load_model(MODELS_DIR)

        # ── Detect input shape ───────────────────────────────────────────
        raw_shape = model.input_shape          # e.g. (None, 5) or (None, 20, 10)
        # Strip the leading batch dimension (None)
        MODEL_INPUT_SHAPE = tuple(d for d in raw_shape if d is not None)
        input_size        = int(np.prod(MODEL_INPUT_SHAPE))

        logger.info(f"Loaded DQN model      : {MODELS_DIR}")
        logger.info(f"Model raw input shape : {raw_shape}")
        logger.info(f"Detected input shape  : {MODEL_INPUT_SHAPE}  →  flat size = {input_size}")
        return model, "dqn"

    except Exception as exc:
        logger.warning(f"Could not load model ({exc}). Using random-action fallback.")
        MODEL_INPUT_SHAPE = None
        return None, "random"


# ─────────────────────────────────────────────────────────────────────────────
# ACTION SELECTION
# ─────────────────────────────────────────────────────────────────────────────

def get_action(model, model_type: str, state: np.ndarray, rng: np.random.Generator) -> int:
    if model_type == "random" or model is None:
        return int(rng.integers(0, ACTION_SPACE))
    import tensorflow as tf
    # Reshape flat state vector to exactly match the model's expected input shape.
    # MODEL_INPUT_SHAPE is set by load_model() after reading model.input_shape.
    # Examples: flat (5,) model → target (5,); flat (200,) vs (5,) model → truncate/pad to (5,)
    target_shape = MODEL_INPUT_SHAPE if MODEL_INPUT_SHAPE else state.shape
    target_size  = int(np.prod(target_shape))
    flat         = state.flatten()
    if flat.size != target_size:
        if flat.size < target_size:
            flat = np.pad(flat, (0, target_size - flat.size))
        else:
            flat = flat[:target_size]
    state_reshaped = flat.reshape(target_shape)
    state_t  = np.expand_dims(state_reshaped, axis=0).astype(np.float32)
    # Use direct model call instead of model.predict() – avoids re-tracing overhead
    q_values = model(state_t, training=False).numpy()[0]
    return int(np.argmax(q_values))


# ─────────────────────────────────────────────────────────────────────────────
# CORE BACKTEST ENGINE
# ─────────────────────────────────────────────────────────────────────────────

def build_state(df: pd.DataFrame, idx: int) -> Optional[np.ndarray]:
    """
    Build a state vector whose flat size matches MODEL_INPUT_SHAPE (auto-detected
    from the loaded model).  Falls back to LOOKBACK_WINDOW × N_FEATURES when
    the model shape is unknown (random policy / not yet loaded).

    Strategy
    --------
    1. Determine the flat target_size from MODEL_INPUT_SHAPE.
    2. If target_size <= N_FEATURES  →  single-step state (no lookback window),
       just use the most-recent row of data.
    3. Otherwise                     →  rolling-window state, as before.
    4. Pad or truncate to hit target_size exactly before returning.
    """
    # ── Determine required flat size ────────────────────────────────────
    if MODEL_INPUT_SHAPE is not None:
        target_size = int(np.prod(MODEL_INPUT_SHAPE))
    else:
        target_size = LOOKBACK_WINDOW * N_FEATURES

    numeric_df = df.select_dtypes(include=[np.number])
    n_cols     = len(numeric_df.columns)

    # ── Single-step state (model input size ≤ available columns) ────────
    if target_size <= n_cols:
        row  = numeric_df.iloc[idx].values[:target_size].astype(float)
        # replace NaN / inf
        row  = np.nan_to_num(row, nan=0.0, posinf=0.0, neginf=0.0)
        return row.flatten()

    # ── Rolling-window state ─────────────────────────────────────────────
    lookback = max(1, target_size // max(n_cols, 1))
    start    = max(0, idx - lookback)
    if idx < 1:
        return None

    window  = numeric_df.iloc[start:idx].values.astype(float)
    # normalise per feature
    col_mean = window.mean(axis=0)
    col_std  = window.std(axis=0)
    col_std[col_std == 0] = 1.0
    window   = (window - col_mean) / col_std
    window   = np.nan_to_num(window, nan=0.0, posinf=0.0, neginf=0.0)

    flat = window.flatten()
    if flat.size < target_size:
        flat = np.pad(flat, (0, target_size - flat.size))
    else:
        flat = flat[:target_size]
    return flat


def run_backtest(
    df: pd.DataFrame,
    model,
    model_type: str,
    logger: logging.Logger,
    seed: int = 42,
    start_idx: int = 0,
    end_idx: Optional[int] = None,
) -> Dict:
    """
    Execute one backtest pass over the data slice [start_idx, end_idx].
    Returns a dict with portfolio_values, trade_log, actions, returns, prices.
    """
    rng      = np.random.default_rng(seed)
    close_col = None
    for cname in ["close", "Close", "CLOSE", "price", "Price"]:
        if cname in df.columns:
            close_col = cname
            break
    if close_col is None:
        close_col = df.select_dtypes(include=[np.number]).columns[0]
        logger.warning(f"No 'close' column found; using '{close_col}' as price.")

    prices = df[close_col].values
    end_idx = end_idx or len(df)

    cash        = INITIAL_CAPITAL
    holdings    = 0.0
    position    = 0          # 0=out, 1=in
    entry_price = 0.0

    portfolio_values : List[float] = []
    trade_log        : List[Dict]  = []
    action_log       : List[int]   = []
    daily_returns    : List[float] = []
    prev_value       = INITIAL_CAPITAL
    trades_won       = 0
    trades_total     = 0

    logger.info(f"  Backtest range: idx {start_idx} → {end_idx}  ({end_idx - start_idx} steps)")

    for idx in range(start_idx, end_idx):
        price = prices[idx]
        state = build_state(df, idx)
        if state is None or len(state) == 0:
            portfolio_values.append(cash + holdings * price)
            action_log.append(0)
            daily_returns.append(0.0)
            continue

        action = get_action(model, model_type, state, rng)
        action_log.append(action)

        # ── Execute trade ──────────────────────────────────────────────
        if action == 1 and position == 0 and cash > 0:          # BUY
            fee       = cash * TRANSACTION_FEE_RATE
            holdings  = (cash - fee) / price
            entry_price = price
            cash      = 0.0
            position  = 1
            trade_log.append({
                "step": idx, "action": "BUY", "price": price,
                "holdings": holdings, "fee": fee,
                "portfolio_value": holdings * price,
            })
            logger.debug(f"    BUY  @ {price:.4f}  | holdings={holdings:.6f}  fee=${fee:.4f}")

        elif action == 2 and position == 1 and holdings > 0:    # SELL
            fee       = holdings * price * TRANSACTION_FEE_RATE
            cash      = holdings * price - fee
            pnl       = cash - INITIAL_CAPITAL   # simplified PnL from entry
            trades_total += 1
            if price > entry_price:
                trades_won += 1
            trade_log.append({
                "step": idx, "action": "SELL", "price": price,
                "cash": cash, "fee": fee,
                "pnl": price - entry_price,
                "portfolio_value": cash,
            })
            logger.debug(f"    SELL @ {price:.4f}  | cash=${cash:.2f}  fee=${fee:.4f}  pnl={price-entry_price:.4f}")
            holdings = 0.0
            position = 0

        # Mark-to-market portfolio value
        port_value = cash + holdings * price
        portfolio_values.append(port_value)

        # Daily return
        daily_ret = (port_value - prev_value) / prev_value if prev_value != 0 else 0.0
        daily_returns.append(daily_ret)
        prev_value = port_value

    final_value = portfolio_values[-1] if portfolio_values else INITIAL_CAPITAL

    logger.info(f"  Final portfolio value : ${final_value:,.2f}")
    logger.info(f"  Total trades executed : {trades_total}")
    logger.info(f"  Trades won            : {trades_won}")

    return {
        "portfolio_values" : portfolio_values,
        "trade_log"        : trade_log,
        "actions"          : action_log,
        "daily_returns"    : daily_returns,
        "prices"           : prices[start_idx:end_idx],
        "trades_total"     : trades_total,
        "trades_won"       : trades_won,
        "final_value"      : final_value,
    }


# ─────────────────────────────────────────────────────────────────────────────
# ① PROFITABILITY METRICS
# ─────────────────────────────────────────────────────────────────────────────

def calc_profitability(bt: Dict, logger: logging.Logger) -> Dict:
    pv      = np.array(bt["portfolio_values"])
    initial = INITIAL_CAPITAL
    final   = bt["final_value"]

    cumulative_return = (final - initial) / initial * 100          # %
    roi               = (final - initial) / initial * 100          # same as cum. return here
    hit_ratio = (bt["trades_won"] / bt["trades_total"] * 100
                 if bt["trades_total"] > 0 else 0.0)

    result = {
        "Cumulative_Return_pct": round(cumulative_return, 4),
        "ROI_pct"              : round(roi, 4),
        "Hit_Ratio_pct"        : round(hit_ratio, 4),
        "Total_Trades"         : bt["trades_total"],
        "Trades_Won"           : bt["trades_won"],
        "Initial_Capital_USD"  : round(initial, 2),
        "Final_Value_USD"      : round(final, 2),
    }
    logger.info(f"  [Profitability]  CumReturn={cumulative_return:.2f}%  ROI={roi:.2f}%  HitRatio={hit_ratio:.2f}%")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# ② RISK-ADJUSTED RATIOS
# ─────────────────────────────────────────────────────────────────────────────

def calc_max_drawdown(portfolio_values: np.ndarray) -> Tuple[float, float, float]:
    """Returns (max_drawdown_pct, peak_value, trough_value)."""
    pv      = np.array(portfolio_values)
    peak    = np.maximum.accumulate(pv)
    dd      = (pv - peak) / np.where(peak == 0, 1, peak)
    max_dd  = float(dd.min())
    peak_v  = float(pv[np.argmin(dd)])
    trough_v= float(pv[np.argmin(dd)])
    return max_dd * 100, peak_v, trough_v   # return as %


def annualised_return(daily_returns: np.ndarray) -> float:
    mean_daily = np.mean(daily_returns)
    return (1 + mean_daily) ** 252 - 1


def calc_risk_adjusted(bt: Dict, logger: logging.Logger) -> Dict:
    dr   = np.array(bt["daily_returns"])
    pv   = np.array(bt["portfolio_values"])

    ann_ret  = annualised_return(dr)
    std_daily = np.std(dr, ddof=1)
    ann_std   = std_daily * np.sqrt(252)

    # Sharpe
    rf_daily = RISK_FREE_RATE / 252
    excess   = dr - rf_daily
    sharpe   = float(np.mean(excess) / np.std(excess, ddof=1) * np.sqrt(252)) if np.std(excess) != 0 else 0.0

    # Max Drawdown (needed for Sterling / Calmar)
    mdd_pct, _, _ = calc_max_drawdown(pv)

    # Sortino (downside deviation)
    neg_returns  = dr[dr < rf_daily]
    down_dev     = float(np.std(neg_returns, ddof=1) * np.sqrt(252)) if len(neg_returns) > 1 else 1e-9
    sortino      = float(ann_ret / down_dev) if down_dev != 0 else 0.0

    # Calmar  = annualised return / |max drawdown|
    calmar       = float(ann_ret / abs(mdd_pct / 100)) if mdd_pct != 0 else 0.0

    # Sterling = annualised return / (avg of top-N drawdowns)
    #            simplified: use |mdd| as denominator
    sterling = calmar   # when using single max-DD it equals Calmar

    result = {
        "Sharpe_Ratio"  : round(sharpe,   4),
        "Sortino_Ratio" : round(sortino,  4),
        "Calmar_Ratio"  : round(calmar,   4),
        "Sterling_Ratio": round(sterling, 4),
        "Ann_Return_pct": round(ann_ret * 100, 4),
        "Ann_Volatility_pct": round(ann_std * 100, 4),
    }
    logger.info(f"  [Risk-Adjusted]  Sharpe={sharpe:.4f}  Sortino={sortino:.4f}  Calmar={calmar:.4f}")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# ③ RISK METRICS
# ─────────────────────────────────────────────────────────────────────────────

def calc_risk_metrics(bt: Dict, logger: logging.Logger) -> Dict:
    pv          = np.array(bt["portfolio_values"])
    mdd, pk, tr = calc_max_drawdown(pv)

    dr          = np.array(bt["daily_returns"])
    var_95      = float(np.percentile(dr, 5) * 100)   # 95 % VaR (daily, %)
    cvar_95     = float(dr[dr <= np.percentile(dr, 5)].mean() * 100)

    result = {
        "Max_Drawdown_pct"  : round(mdd,    4),
        "VaR_95_daily_pct"  : round(var_95, 4),
        "CVaR_95_daily_pct" : round(cvar_95,4),
    }
    logger.info(f"  [Risk Metrics]  MaxDD={mdd:.2f}%  VaR95={var_95:.4f}%  CVaR95={cvar_95:.4f}%")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# ④ ERROR METRICS
# ─────────────────────────────────────────────────────────────────────────────

def calc_error_metrics(bt: Dict, logger: logging.Logger) -> Dict:
    """
    Compare predicted price direction (implied by action) against actual
    price movement to compute MAE / MSE / RMSE.
    """
    prices  = np.array(bt["prices"], dtype=float)
    actions = np.array(bt["actions"])

    if len(prices) < 2:
        return {"MAE": 0.0, "MSE": 0.0, "RMSE": 0.0}

    actual_moves    = np.diff(prices)                     # actual Δprice
    # action→direction: 1→Buy(+1), 2→Sell(−1), 0→Hold(0)
    action_dir      = np.where(actions[1:] == 1, 1,
                      np.where(actions[1:] == 2, -1, 0)).astype(float)
    # scale direction by mean absolute move so units match
    mean_move       = np.mean(np.abs(actual_moves)) or 1.0
    predicted_moves = action_dir * mean_move

    mae  = float(np.mean(np.abs(actual_moves - predicted_moves)))
    mse  = float(np.mean((actual_moves - predicted_moves) ** 2))
    rmse = float(np.sqrt(mse))

    result = {"MAE": round(mae, 6), "MSE": round(mse, 6), "RMSE": round(rmse, 6)}
    logger.info(f"  [Error Metrics]  MAE={mae:.6f}  MSE={mse:.6f}  RMSE={rmse:.6f}")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# ⑤ STATISTICAL SIGNIFICANCE TESTS
# ─────────────────────────────────────────────────────────────────────────────

def calc_statistical_tests(bt: Dict, logger: logging.Logger) -> Dict:
    dr = np.array(bt["daily_returns"])
    dr_clean = dr[np.isfinite(dr)]

    # Student's t-test: H0: mean daily return == 0
    if len(dr_clean) > 1:
        t_stat, t_pval = ttest_1samp(dr_clean, popmean=0.0)
    else:
        t_stat, t_pval = 0.0, 1.0

    # Wilcoxon signed-rank: H0: median daily return == 0
    if len(dr_clean) > 10:
        try:
            w_stat, w_pval = wilcoxon(dr_clean)
        except Exception:
            w_stat, w_pval = 0.0, 1.0
    else:
        w_stat, w_pval = 0.0, 1.0

    # Shapiro-Wilk: H0: returns are normally distributed
    if 3 <= len(dr_clean) <= 5000:
        sw_stat, sw_pval = shapiro(dr_clean[:5000])
    else:
        sw_stat, sw_pval = 0.0, 1.0

    result = {
        "T_Test_Statistic"      : round(float(t_stat),  6),
        "T_Test_PValue"         : round(float(t_pval),  6),
        "T_Test_Significant_5pct": bool(t_pval < 0.05),
        "Wilcoxon_Statistic"    : round(float(w_stat),  6),
        "Wilcoxon_PValue"       : round(float(w_pval),  6),
        "Wilcoxon_Significant_5pct": bool(w_pval < 0.05),
        "ShapiroWilk_Statistic" : round(float(sw_stat), 6),
        "ShapiroWilk_PValue"    : round(float(sw_pval), 6),
        "Returns_Normal_5pct"   : bool(sw_pval > 0.05),
    }
    logger.info(
        f"  [Statistical Tests]  T-test p={t_pval:.4f}  "
        f"Wilcoxon p={w_pval:.4f}  Shapiro p={sw_pval:.4f}"
    )
    return result


# ─────────────────────────────────────────────────────────────────────────────
# ⑥ ROBUSTNESS & SENSITIVITY ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

def _summarise_returns(bt: Dict) -> Dict:
    dr   = np.array(bt["daily_returns"])
    pv   = np.array(bt["portfolio_values"])
    mdd, _, _ = calc_max_drawdown(pv)
    return {
        "final_value"  : bt["final_value"],
        "cum_return"   : (bt["final_value"] - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100,
        "mean_daily_ret": float(np.mean(dr)),
        "std_daily_ret" : float(np.std(dr, ddof=1)),
        "max_drawdown"  : mdd,
    }


def calc_robustness(
    df: pd.DataFrame,
    model,
    model_type: str,
    logger: logging.Logger,
) -> Dict:

    logger.info("  [Robustness] Multiple Randomised Trials …")
    trial_results = []
    for i in range(N_RANDOM_TRIALS):
        seed = 1000 + i
        bt_i = run_backtest(df, model, model_type, logger, seed=seed)
        trial_results.append(_summarise_returns(bt_i))
        if (i + 1) % 5 == 0:
            logger.info(f"    … completed {i+1}/{N_RANDOM_TRIALS} trials")

    cum_rets = [r["cum_return"] for r in trial_results]
    mdds     = [r["max_drawdown"] for r in trial_results]

    random_trials = {
        "N_Trials"             : N_RANDOM_TRIALS,
        "Mean_CumReturn_pct"   : round(float(np.mean(cum_rets)),  4),
        "Std_CumReturn_pct"    : round(float(np.std(cum_rets)),   4),
        "Min_CumReturn_pct"    : round(float(np.min(cum_rets)),   4),
        "Max_CumReturn_pct"    : round(float(np.max(cum_rets)),   4),
        "Mean_MaxDrawdown_pct" : round(float(np.mean(mdds)),      4),
    }

    # ── Rolling-window analysis ─────────────────────────────────────────
    logger.info(f"  [Robustness] Rolling-Window Analysis (window={ROLLING_WINDOW_DAYS} days) …")
    rolling_results = []
    step = max(1, ROLLING_WINDOW_DAYS // 2)
    total_len = len(df)
    for start in range(LOOKBACK_WINDOW, total_len - ROLLING_WINDOW_DAYS, step):
        end = start + ROLLING_WINDOW_DAYS
        if end > total_len:
            break
        bt_w = run_backtest(df, model, model_type, logger, seed=42,
                            start_idx=start, end_idx=end)
        rolling_results.append(_summarise_returns(bt_w))

    rr_cum  = [r["cum_return"]   for r in rolling_results]
    rr_mdd  = [r["max_drawdown"] for r in rolling_results]
    rolling_window = {
        "Window_Days"              : ROLLING_WINDOW_DAYS,
        "N_Windows"                : len(rolling_results),
        "Mean_CumReturn_pct"       : round(float(np.mean(rr_cum)),  4) if rr_cum else 0,
        "Std_CumReturn_pct"        : round(float(np.std(rr_cum)),   4) if rr_cum else 0,
        "Profitable_Windows_pct"   : round(float(np.mean(np.array(rr_cum) > 0) * 100), 2) if rr_cum else 0,
        "Mean_MaxDrawdown_pct"     : round(float(np.mean(rr_mdd)),  4) if rr_mdd else 0,
    }

    # ── Investment horizon sensitivity ──────────────────────────────────
    logger.info("  [Robustness] Investment Horizon Sensitivity …")
    horizon_results = {}
    for h in INVESTMENT_HORIZONS:
        if h + LOOKBACK_WINDOW >= len(df):
            continue
        bt_h  = run_backtest(df, model, model_type, logger, seed=42,
                             start_idx=LOOKBACK_WINDOW,
                             end_idx=LOOKBACK_WINDOW + h)
        s     = _summarise_returns(bt_h)
        horizon_results[f"{h}d"] = {
            "Horizon_Days"    : h,
            "CumReturn_pct"   : round(s["cum_return"],   4),
            "MaxDrawdown_pct" : round(s["max_drawdown"],  4),
            "FinalValue_USD"  : round(s["final_value"],   2),
        }
        logger.info(f"    Horizon {h:3d}d  → CumReturn={s['cum_return']:.2f}%  MaxDD={s['max_drawdown']:.2f}%")

    return {
        "randomised_trials"           : random_trials,
        "rolling_window_analysis"     : rolling_window,
        "investment_horizon_sensitivity": horizon_results,
    }


# ─────────────────────────────────────────────────────────────────────────────
# ⑦ BENCHMARKS
# ─────────────────────────────────────────────────────────────────────────────

def calc_benchmarks(df: pd.DataFrame, bt: Dict, logger: logging.Logger) -> Dict:
    close_col = None
    for cname in ["close", "Close", "CLOSE", "price", "Price"]:
        if cname in df.columns:
            close_col = cname
            break
    if close_col is None:
        close_col = df.select_dtypes(include=[np.number]).columns[0]

    prices = df[close_col].values

    # ── Buy & Hold ──────────────────────────────────────────────────────
    bh_initial   = INITIAL_CAPITAL
    bh_fee       = bh_initial * TRANSACTION_FEE_RATE
    bh_units     = (bh_initial - bh_fee) / prices[LOOKBACK_WINDOW]
    bh_final     = bh_units * prices[-1] - bh_units * prices[-1] * TRANSACTION_FEE_RATE
    bh_return    = (bh_final - bh_initial) / bh_initial * 100

    bh_values    = bh_units * prices[LOOKBACK_WINDOW:]
    bh_mdd, _, _ = calc_max_drawdown(bh_values)

    # ── Expert / Heuristic: Simple MA Cross (20/50) ─────────────────────
    numeric_df = df.select_dtypes(include=[np.number])
    if close_col in numeric_df.columns:
        price_series = numeric_df[close_col]
    else:
        price_series = numeric_df.iloc[:, 0]

    ma_fast  = price_series.rolling(20).mean()
    ma_slow  = price_series.rolling(50).mean()

    exp_cash     = INITIAL_CAPITAL
    exp_holdings = 0.0
    exp_position = 0
    exp_values   : List[float] = []

    for i in range(len(df)):
        p = prices[i]
        if i < 50:
            exp_values.append(exp_cash + exp_holdings * p)
            continue

        signal = 1 if ma_fast.iloc[i] > ma_slow.iloc[i] else -1

        if signal == 1 and exp_position == 0 and exp_cash > 0:
            fee           = exp_cash * TRANSACTION_FEE_RATE
            exp_holdings  = (exp_cash - fee) / p
            exp_cash      = 0.0
            exp_position  = 1
        elif signal == -1 and exp_position == 1 and exp_holdings > 0:
            fee           = exp_holdings * p * TRANSACTION_FEE_RATE
            exp_cash      = exp_holdings * p - fee
            exp_holdings  = 0.0
            exp_position  = 0

        exp_values.append(exp_cash + exp_holdings * p)

    exp_final    = exp_values[-1]
    exp_return   = (exp_final - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100
    exp_mdd, _, _ = calc_max_drawdown(np.array(exp_values))

    dqn_return = (bt["final_value"] - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100

    result = {
        "Buy_And_Hold": {
            "Initial_Capital_USD"  : round(INITIAL_CAPITAL, 2),
            "Final_Value_USD"      : round(bh_final, 2),
            "Cumulative_Return_pct": round(bh_return, 4),
            "Max_Drawdown_pct"     : round(bh_mdd, 4),
        },
        "MA_Cross_Heuristic": {
            "Initial_Capital_USD"  : round(INITIAL_CAPITAL, 2),
            "Final_Value_USD"      : round(exp_final, 2),
            "Cumulative_Return_pct": round(exp_return, 4),
            "Max_Drawdown_pct"     : round(exp_mdd, 4),
        },
        "DQN_vs_BuyHold_delta_pct"   : round(dqn_return - bh_return,  4),
        "DQN_vs_Heuristic_delta_pct" : round(dqn_return - exp_return, 4),
    }

    logger.info(
        f"  [Benchmarks]  BuyHold={bh_return:.2f}%  MACross={exp_return:.2f}%  "
        f"DQN={dqn_return:.2f}%"
    )
    return result


# ─────────────────────────────────────────────────────────────────────────────
# RESULTS PERSISTENCE
# ─────────────────────────────────────────────────────────────────────────────

def save_results(asset: str, all_metrics: Dict, bt: Dict, logger: logging.Logger):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # ── JSON summary ────────────────────────────────────────────────────
    json_path = Path(DIRS["metrics_json"]) / f"{asset}_metrics_{ts}.json"
    with open(json_path, "w") as f:
        json.dump(all_metrics, f, indent=2, default=str)
    logger.info(f"  Saved JSON metrics  → {json_path}")

    # ── Flat CSV summary ────────────────────────────────────────────────
    flat: Dict = {}
    for section, vals in all_metrics.items():
        if isinstance(vals, dict):
            for k, v in vals.items():
                if not isinstance(v, dict):
                    flat[f"{section}__{k}"] = v
    csv_df   = pd.DataFrame([flat])
    csv_path = Path(DIRS["metrics_csv"]) / f"{asset}_metrics_{ts}.csv"
    csv_df.to_csv(csv_path, index=False)
    logger.info(f"  Saved CSV  metrics  → {csv_path}")

    # ── Trade log CSV ────────────────────────────────────────────────────
    if bt["trade_log"]:
        tl_df   = pd.DataFrame(bt["trade_log"])
        tl_path = Path(DIRS["metrics_csv"]) / f"{asset}_trade_log_{ts}.csv"
        tl_df.to_csv(tl_path, index=False)
        logger.info(f"  Saved trade log     → {tl_path}")

    # ── Portfolio equity curve ────────────────────────────────────────────
    eq_df   = pd.DataFrame({
        "step"            : range(len(bt["portfolio_values"])),
        "portfolio_value" : bt["portfolio_values"],
        "daily_return"    : bt["daily_returns"],
        "action"          : bt["actions"],
    })
    eq_path = Path(DIRS["metrics_csv"]) / f"{asset}_equity_curve_{ts}.csv"
    eq_df.to_csv(eq_path, index=False)
    logger.info(f"  Saved equity curve  → {eq_path}")

    # ── Robustness CSVs ──────────────────────────────────────────────────
    rob = all_metrics.get("robustness", {})

    rw = rob.get("rolling_window_analysis", {})
    if rw:
        rw_df   = pd.DataFrame([rw])
        rw_path = Path(DIRS["robustness"]) / f"{asset}_rolling_window_{ts}.csv"
        rw_df.to_csv(rw_path, index=False)

    horizon = rob.get("investment_horizon_sensitivity", {})
    if horizon:
        hz_df   = pd.DataFrame(list(horizon.values()))
        hz_path = Path(DIRS["robustness"]) / f"{asset}_horizon_sensitivity_{ts}.csv"
        hz_df.to_csv(hz_path, index=False)
        logger.info(f"  Saved horizon sens. → {hz_path}")

    # ── Benchmark CSV ────────────────────────────────────────────────────
    bench = all_metrics.get("benchmarks", {})
    if bench:
        bm_df   = pd.DataFrame([{
            "asset"                      : asset,
            "DQN_CumReturn_pct"          : all_metrics["profitability"]["Cumulative_Return_pct"],
            "BuyHold_CumReturn_pct"      : bench["Buy_And_Hold"]["Cumulative_Return_pct"],
            "MACross_CumReturn_pct"      : bench["MA_Cross_Heuristic"]["Cumulative_Return_pct"],
            "DQN_vs_BuyHold_delta_pct"   : bench["DQN_vs_BuyHold_delta_pct"],
            "DQN_vs_Heuristic_delta_pct" : bench["DQN_vs_Heuristic_delta_pct"],
        }])
        bm_path = Path(DIRS["benchmarks"]) / f"{asset}_benchmarks_{ts}.csv"
        bm_df.to_csv(bm_path, index=False)
        logger.info(f"  Saved benchmarks    → {bm_path}")


def save_cross_asset_summary(summary: List[Dict], logger: logging.Logger):
    """Persist a side-by-side summary table for all assets."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if not summary:
        return
    df_sum  = pd.DataFrame(summary)
    sum_csv = Path(DIRS["reports"]) / f"all_assets_summary_{ts}.csv"
    df_sum.to_csv(sum_csv, index=False)
    logger.info(f"Cross-asset summary → {sum_csv}")

    sum_json = Path(DIRS["reports"]) / f"all_assets_summary_{ts}.json"
    with open(sum_json, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info(f"Cross-asset JSON    → {sum_json}")


# ─────────────────────────────────────────────────────────────────────────────
# PER-ASSET PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_asset(asset: str, master_log: logging.Logger) -> Optional[Dict]:
    logger = setup_logger(asset)
    logger.info(f"Starting evaluation for asset: {asset}")

    # 1. Load data
    df = load_data(asset, logger)
    if df is None:
        logger.error("Skipping asset – data unavailable.")
        master_log.warning(f"[{asset}] Skipped – data not found.")
        return None

    # 2. Load model
    model, model_type = load_model(logger)

    # 3. Core backtest
    logger.info("Running core backtest …")
    bt = run_backtest(df, model, model_type, logger)

    # 4. Compute all metrics
    profitability    = calc_profitability(bt, logger)
    risk_adjusted    = calc_risk_adjusted(bt, logger)
    risk_metrics     = calc_risk_metrics(bt, logger)
    error_metrics    = calc_error_metrics(bt, logger)
    stat_tests       = calc_statistical_tests(bt, logger)
    benchmarks       = calc_benchmarks(df, bt, logger)

    logger.info("Running robustness / sensitivity analysis …")
    robustness       = calc_robustness(df, model, model_type, logger)

    all_metrics = {
        "asset"          : asset,
        "timestamp"      : datetime.now().isoformat(),
        "model_type"     : model_type,
        "model_path"     : MODELS_DIR,
        "data_rows"      : len(df),
        "profitability"  : profitability,
        "risk_adjusted"  : risk_adjusted,
        "risk_metrics"   : risk_metrics,
        "error_metrics"  : error_metrics,
        "statistical_tests": stat_tests,
        "robustness"     : robustness,
        "benchmarks"     : benchmarks,
    }

    save_results(asset, all_metrics, bt, logger)

    logger.info("=" * 70)
    logger.info(f"  Evaluation complete for {asset}")
    logger.info("=" * 70)

    # Compact summary row for cross-asset table
    return {
        "Asset"                 : asset,
        "CumReturn_pct"         : profitability["Cumulative_Return_pct"],
        "ROI_pct"               : profitability["ROI_pct"],
        "HitRatio_pct"          : profitability["Hit_Ratio_pct"],
        "Sharpe"                : risk_adjusted["Sharpe_Ratio"],
        "Sortino"               : risk_adjusted["Sortino_Ratio"],
        "Calmar"                : risk_adjusted["Calmar_Ratio"],
        "Sterling"              : risk_adjusted["Sterling_Ratio"],
        "MaxDrawdown_pct"       : risk_metrics["Max_Drawdown_pct"],
        "MAE"                   : error_metrics["MAE"],
        "RMSE"                  : error_metrics["RMSE"],
        "Ttest_pval"            : stat_tests["T_Test_PValue"],
        "Wilcoxon_pval"         : stat_tests["Wilcoxon_PValue"],
        "Shapiro_pval"          : stat_tests["ShapiroWilk_PValue"],
        "RobustMeanReturn_pct"  : robustness["randomised_trials"]["Mean_CumReturn_pct"],
        "BuyHold_pct"           : benchmarks["Buy_And_Hold"]["Cumulative_Return_pct"],
        "MACross_pct"           : benchmarks["MA_Cross_Heuristic"]["Cumulative_Return_pct"],
        "DQN_vs_BuyHold_delta"  : benchmarks["DQN_vs_BuyHold_delta_pct"],
    }


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    master_log = setup_master_logger()
    master_log.info("=" * 70)
    master_log.info("  DQN Trading System – Backtesting & Evaluation Framework")
    master_log.info("=" * 70)
    master_log.info(f"  Assets     : {TRADE_ASSETS}")
    master_log.info(f"  Model      : {MODELS_DIR}")
    master_log.info(f"  Output dir : {OUTPUT_BASE}")
    master_log.info(f"  Rand trials: {N_RANDOM_TRIALS}")
    master_log.info(f"  Horizons   : {INVESTMENT_HORIZONS}")
    master_log.info("=" * 70)

    cross_summary: List[Dict] = []

    for asset in TRADE_ASSETS:
        master_log.info(f"\n{'─'*70}")
        master_log.info(f"  Processing asset: {asset}")
        master_log.info(f"{'─'*70}")
        try:
            row = evaluate_asset(asset, master_log)
            if row:
                cross_summary.append(row)
                master_log.info(
                    f"  [{asset}] ✓  CumReturn={row['CumReturn_pct']:.2f}%  "
                    f"Sharpe={row['Sharpe']:.4f}  MaxDD={row['MaxDrawdown_pct']:.2f}%"
                )
        except Exception as exc:
            master_log.error(f"  [{asset}] FAILED – {exc}", exc_info=True)

    save_cross_asset_summary(cross_summary, master_log)

    master_log.info("\n" + "=" * 70)
    master_log.info("  All evaluations complete.")
    master_log.info(f"  Results in: {Path(OUTPUT_BASE).resolve()}")
    master_log.info("=" * 70)

    # Print final table to console
    if cross_summary:
        df_display = pd.DataFrame(cross_summary).set_index("Asset")
        pd.set_option("display.float_format", "{:.4f}".format)
        pd.set_option("display.max_columns", None)
        pd.set_option("display.width", 200)
        print("\n" + "=" * 70)
        print("  CROSS-ASSET PERFORMANCE SUMMARY")
        print("=" * 70)
        print(df_display.to_string())
        print("=" * 70)


if __name__ == "__main__":
    main()