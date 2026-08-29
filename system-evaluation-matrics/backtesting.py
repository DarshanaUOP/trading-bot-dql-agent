"""
backtesting.py
==============
Quantitative back-testing framework for the DQN trading agent.

Output directory layout (created automatically):
    ../system-evaluation-metrics/results
    ├── logs/
    │   └── <ASSET>_<timestamp>_trade-log.csv      # per-step trade logs
    ├── trials/
    │   └── <ASSET>_<timestamp>_trial-results.csv  # per-trial summary
    ├── rolling/
    │   └── <ASSET>_<timestamp>_rolling.csv        # rolling-window metrics
    └── results/
        ├── <ASSET>_<timestamp>_metrics.json        # full metric report (JSON)
        └── summary_<timestamp>.csv                 # cross-asset summary table

Usage:
    python backtesting.py
"""

import os
import sys
import csv
import json
import random
import warnings
import numpy as np
import pandas as pd
from datetime import datetime
from scipy import stats

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Make sure the sibling source packages are importable
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR    = os.path.join(SCRIPT_DIR, "..", "dqn-network")
sys.path.insert(0, SRC_DIR)

from data_loader        import load_data
from trade_environment  import TradingEnvironment
from agent              import DQNAgent
from constant           import Constants
from utills             import Utills

# ===========================================================================
# Configuration
# ===========================================================================
# TRADE_ASSETS = [ 'BNB' , 'BTC', 'AVAX', 'ETH'] # uncomment if no need all assets
TRADE_ASSETS = [ 'ADA' , 'AVAX' , 'BNB' , 'BTC' , 'DOGE' , 'ETH' , 'SOL', 'TRX' , 'XRP']

MODELS_DIR   = '../dqn-network/models/model_best.h5'
DATA_FILE    = '../dataset/calculated-data/set2/{ASSET}-USD-calculated.csv'

OUTPUT_ROOT  = '../system-evaluation-matrics/results'

# Robustness / sensitivity settings
N_RANDOM_TRIALS     = 10     # number of randomised start-index trials
ROLLING_WINDOW_DAYS = 30     # rows per rolling window slice
HORIZON_SPLITS      = [0.25, 0.50, 0.75, 1.00]   # fraction of dataset used

RISK_FREE_RATE      = 0.01    # annualised, used for Sharpe / Sortino
TRADING_DAYS_YEAR   = 365    # crypto trades 24/7

# ===========================================================================
# Directory helpers
# ===========================================================================

def make_dirs():
    dirs = {}
    for sub in ("logs", "trials", "rolling", "results"):
        path = os.path.join(OUTPUT_ROOT, sub)
        os.makedirs(path, exist_ok=True)
        dirs[sub] = path
    return dirs


def ts():
    return datetime.now().strftime("%Y%m%d-%H%M%S")


# ===========================================================================
# Trade-log CSV writer
# ===========================================================================

LOG_HEADERS = [
    'date', 'trial', 'step', 'side', 'price', 'cost',
    'trade_asset', 'trade_profit', 'trade_effective_cost',
    'session_id', 'is_new_session',
    'session_asset', 'session_market_value', 'session_dca',
    'usd_balance', 'cumulative_profit', 'portfolio_value'
]


def open_trade_log(dirs, asset):
    path = os.path.join(dirs['logs'], f"{asset}_{ts()}_trade-log.csv")
    fh   = open(path, 'w', newline='', encoding='utf-8')
    writer = csv.DictWriter(fh, fieldnames=LOG_HEADERS)
    writer.writeheader()
    return fh, writer


def log_step(writer, trial, step, env, order, usd_balance, cumulative_profit, price):
    ss = env.trade_session_status
    asset_val = env.wallet.get_balance(order.symbol) * price
    writer.writerow({
        'date':                   order.date,
        'trial':                  trial,
        'step':                   step,
        'side':                   order.side,
        'price':                  price,
        'cost':                   order.cost,
        'trade_asset':            ss.trade_asset,
        'trade_profit':           ss.trade_profit,
        'trade_effective_cost':   ss.trade_effective_cost,
        'session_id':             ss.session_id,
        'is_new_session':         ss.is_new_session,
        'session_asset':          ss.session_asset,
        'session_market_value':   ss.session_market_value,
        'session_dca':            ss.session_dca,
        'usd_balance':            usd_balance,
        'cumulative_profit':      cumulative_profit,
        'portfolio_value':        usd_balance + asset_val,
    })


# ===========================================================================
# Single back-test run
# ===========================================================================

def run_episode(env, agent, data, asset, trial, trade_log_writer):
    """
    Run one complete episode from start_index=0 (full dataset).
    Returns a dict with step-level series and aggregate scalars.
    """
    state      = env.reset(start_index=0)
    done       = False
    step       = 0
    profits    = []          # per-step realised profit (SELL trades only)
    portfolio_values = []    # portfolio value at each step
    daily_returns   = []     # step-to-step portfolio return
    prev_portfolio  = Constants.INITIAL_BALANCE_USD

    buy_count = sell_count = hold_count = winning_trades = 0

    # add asset to wallet only if it is not already present
    try:
        env.wallet.get_balance(asset)
    except KeyError:
        env.add_asset(asset, 0)

    while not done:
        action = agent.act(state)

        # Guard rails identical to trainer
        if (action == 0 or action == 2) and env.wallet.get_balance(asset) == 0:
            action = 1
        elif action == 1 and env.wallet.get_balance(Constants.USD) == 0:
            action = 0

        # Step — use episode=trial so CSV aligns
        next_state, profit, done = env.step(action, trial)
        step += 1

        price       = env.data.iloc[env.step_index - 1]['Open']
        usd_bal     = env.wallet.get_balance(Constants.USD)
        asset_units = env.wallet.get_balance(asset)
        port_val    = usd_bal + asset_units * price
        step_return = (port_val - prev_portfolio) / prev_portfolio if prev_portfolio != 0 else 0.0

        portfolio_values.append(port_val)
        daily_returns.append(step_return)

        side = Utills.get_action(action)
        if side == Constants.BUY:
            buy_count += 1
        elif side == Constants.SELL:
            sell_count += 1
            profits.append(profit)
            if profit > 0:
                winning_trades += 1
        else:
            hold_count += 1

        # write to trade log
        if trade_log_writer:
            ss = env.trade_session_status
            from order import Order
            fake_order = Order(
                order_id=step,
                date=env.data.iloc[env.step_index - 1]['Date'],
                symbol=asset,
                price=price,
                cost=ss.trade_effective_cost,
                side=side,
            )
            log_step(trade_log_writer, trial, step, env, fake_order,
                     usd_bal, env.total_profit, price)
        
        # update the state
        state = next_state

        # update partfolio values
        prev_portfolio = port_val

    return {
        'portfolio_values': portfolio_values,
        'daily_returns':    daily_returns,
        'profits':          profits,
        'buy_count':        buy_count,
        'sell_count':       sell_count,
        'hold_count':       hold_count,
        'winning_trades':   winning_trades,
        'final_portfolio':  portfolio_values[-1] if portfolio_values else Constants.INITIAL_BALANCE_USD,
        'total_profit':     env.total_profit,
    }


# ===========================================================================
# Metric calculators
# ===========================================================================

def cumulative_return(final_value, initial=Constants.INITIAL_BALANCE_USD):
    return (final_value - initial) / initial * 100


def roi(profit, initial=Constants.INITIAL_BALANCE_USD):
    return profit / initial * 100


def hit_ratio(winning_trades, total_sell_trades):
    return winning_trades / total_sell_trades * 100 if total_sell_trades > 0 else 0.0


def max_drawdown(portfolio_values):
    pv   = np.array(portfolio_values)
    peak = np.maximum.accumulate(pv)
    dd   = (pv - peak) / np.where(peak == 0, 1e-9, peak)
    return float(dd.min() * 100)   # percentage, negative


def sharpe_ratio(returns, rf=RISK_FREE_RATE, periods=TRADING_DAYS_YEAR):
    r = np.array(returns)
    excess = r - rf / periods
    std    = np.std(excess, ddof=1)
    return float(np.mean(excess) / std * np.sqrt(periods)) if std != 0 else 0.0


def sortino_ratio(returns, rf=RISK_FREE_RATE, periods=TRADING_DAYS_YEAR):
    r        = np.array(returns)
    excess   = r - rf / periods
    neg      = excess[excess < 0]
    downside = np.std(neg, ddof=1) if len(neg) > 1 else 1e-9
    return float(np.mean(excess) / downside * np.sqrt(periods))


def calmar_ratio(ann_return_pct, mdd_pct):
    """Annualised return / |max drawdown|."""
    if abs(mdd_pct) < 1e-9:
        return 0.0
    return float(ann_return_pct / abs(mdd_pct))


def sterling_ratio(ann_return_pct, portfolio_values, top_n=3):
    """
    Sterling Ratio = Ann.Return / Avg of N largest drawdowns.
    Uses a simple approximation: average of N largest period-to-peak drops.
    """
    pv   = np.array(portfolio_values)
    peak = np.maximum.accumulate(pv)
    dds  = (pv - peak) / np.where(peak == 0, 1e-9, peak) * 100
    # pick the N largest (most negative) drawdowns
    worst = np.sort(dds)[:top_n]
    avg_dd = np.mean(np.abs(worst)) if len(worst) > 0 else 1e-9
    return float(ann_return_pct / avg_dd) if avg_dd != 0 else 0.0


def annualised_return(cum_return_pct, n_steps, periods=TRADING_DAYS_YEAR):
    n_years = n_steps / periods
    if n_years <= 0:
        return 0.0
    return float(((1 + cum_return_pct / 100) ** (1 / n_years) - 1) * 100)


def error_metrics(profits):
    """MAE, MSE, RMSE treating each realised profit as the 'prediction error'."""
    if not profits:
        return 0.0, 0.0, 0.0
    p   = np.array(profits)
    mae = float(np.mean(np.abs(p)))
    mse = float(np.mean(p ** 2))
    return mae, mse, float(np.sqrt(mse))


# ===========================================================================
# Statistical significance tests
# ===========================================================================

def stat_tests(profits):
    p = np.array(profits) if profits else np.array([0.0])
    results = {}

    # Student's t-test vs zero mean
    if len(p) > 1:
        t_stat, t_p = stats.ttest_1samp(p, 0)
        results['t_stat']   = float(t_stat)
        results['t_pvalue'] = float(t_p)
    else:
        results['t_stat'] = results['t_pvalue'] = None

    # Wilcoxon signed-rank test (vs zero median)
    try:
        if len(p) >= 10:
            w_stat, w_p = stats.wilcoxon(p)
            results['wilcoxon_stat']   = float(w_stat)
            results['wilcoxon_pvalue'] = float(w_p)
        else:
            results['wilcoxon_stat'] = results['wilcoxon_pvalue'] = None
    except Exception:
        results['wilcoxon_stat'] = results['wilcoxon_pvalue'] = None

    # Shapiro-Wilk normality test
    try:
        if 3 <= len(p) <= 5000:
            sw_stat, sw_p = stats.shapiro(p)
            results['shapiro_stat']   = float(sw_stat)
            results['shapiro_pvalue'] = float(sw_p)
        else:
            results['shapiro_stat'] = results['shapiro_pvalue'] = None
    except Exception:
        results['shapiro_stat'] = results['shapiro_pvalue'] = None

    return results


# ===========================================================================
# Benchmarks
# ===========================================================================

def buy_and_hold(data, initial=Constants.INITIAL_BALANCE_USD):
    """Simulate buying all USD at the first bar, selling at the last."""
    p0 = data.iloc[0]['Open']
    pT = data.iloc[-1]['Open']
    units = initial / p0
    final = units * pT
    return {
        'final_value':       round(final, 4),
        'cumulative_return': round(cumulative_return(final, initial), 4),
        'total_profit':      round(final - initial, 4),
    }


def heuristic_strategy(data, initial=Constants.INITIAL_BALANCE_USD,
                        buy_threshold=-0.02, sell_threshold=0.02):
    """
    Simple RSI/MACD heuristic:
      • Buy  when norm_rsi < buy_threshold  (oversold)
      • Sell when norm_rsi > sell_threshold (overbought)
    Trades fixed $10 lots.
    """
    usd   = initial
    asset = 0.0
    profits = []
    port_vals = [initial]
    dca = 0.0
    cost_basis = 0.0
    units_held = 0.0

    for _, row in data.iterrows():
        price = row['Open']
        rsi   = row.get('norm_rsi', 0)

        if rsi < buy_threshold and usd >= Constants.FIXED_TRADE_COST:
            spend  = Constants.FIXED_TRADE_COST
            bought = spend / price
            asset       += bought
            usd         -= spend
            cost_basis  += spend
            units_held  += bought
            dca = cost_basis / units_held if units_held else 0.0

        elif rsi > sell_threshold and asset > 0:
            sell_cost  = min(Constants.FIXED_TRADE_COST, asset * price)
            sell_units = sell_cost / price
            profit     = (price - dca) * sell_units
            asset      -= sell_units
            usd        += sell_cost + profit
            profits.append(profit)
            units_held -= sell_units
            if units_held <= 0:
                cost_basis = 0.0
                units_held = 0.0
                dca = 0.0
            else:
                dca = cost_basis / units_held

        port_vals.append(usd + asset * price)

    final = usd + asset * data.iloc[-1]['Open']
    return {
        'final_value':       round(final, 4),
        'cumulative_return': round(cumulative_return(final, initial), 4),
        'total_profit':      round(sum(profits), 4),
        'hit_ratio':         round(hit_ratio(sum(1 for p in profits if p > 0), len(profits)), 4),
        'max_drawdown_pct':  round(max_drawdown(port_vals), 4),
    }


# ===========================================================================
# Rolling-window analysis
# ===========================================================================

def rolling_window_analysis(portfolio_values, daily_returns, window=ROLLING_WINDOW_DAYS):
    rows = []
    n = len(portfolio_values)
    for start in range(0, n - window + 1, window):
        end  = start + window
        pv   = portfolio_values[start:end]
        dr   = daily_returns[start:end]
        rows.append({
            'window_start': start,
            'window_end':   end - 1,
            'sharpe':       round(sharpe_ratio(dr), 4),
            'sortino':      round(sortino_ratio(dr), 4),
            'max_drawdown': round(max_drawdown(pv), 4),
            'cum_return':   round(cumulative_return(pv[-1], pv[0]), 4) if pv[0] != 0 else 0.0,
        })
    return rows


def save_rolling(rows, dirs, asset):
    path = os.path.join(dirs['rolling'], f"{asset}_{ts()}_rolling.csv")
    if not rows:
        return
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"  Rolling window  → {path}")


# ===========================================================================
# Horizon sensitivity
# ===========================================================================

def horizon_sensitivity(data, agent, asset, dirs, env_class):
    results = []
    full_len = len(data)
    for frac in HORIZON_SPLITS:
        n    = max(2, int(full_len * frac))
        sub  = data.iloc[:n].reset_index(drop=True)
        sub_env = env_class(sub,asset)
        ep = run_episode(sub_env, agent, sub, asset, trial=0,
                         trade_log_writer=None)
        pv   = ep['portfolio_values']
        dr   = ep['daily_returns']
        final = pv[-1] if pv else Constants.INITIAL_BALANCE_USD
        cr   = cumulative_return(final)
        mdd  = max_drawdown(pv) if pv else 0.0
        ann  = annualised_return(cr, len(pv))
        results.append({
            'horizon_fraction':   frac,
            'n_steps':            n,
            'final_portfolio':    round(final, 4),
            'cumulative_return':  round(cr, 4),
            'max_drawdown_pct':   round(mdd, 4),
            'annualised_return':  round(ann, 4),
            'sharpe':             round(sharpe_ratio(dr), 4),
        })
    return results


# ===========================================================================
# Multiple Randomised Trials
# ===========================================================================

def randomised_trials(data, agent, asset, dirs, env_class, n=N_RANDOM_TRIALS):
    trial_rows = []
    all_profits = []

    log_fh, log_writer = open_trade_log(dirs, f"{asset}_trials")

    for t in range(1, n + 1):
        max_start = max(0, len(data) // 4)
        start_idx = random.randint(0, max_start)
        sub  = data.iloc[start_idx:].reset_index(drop=True)
        env  = env_class(sub,asset)
        ep   = run_episode(env, agent, sub, asset, trial=t,
                           trade_log_writer=log_writer)

        pv   = ep['portfolio_values']
        dr   = ep['daily_returns']
        final= ep['final_portfolio']
        cr   = cumulative_return(final)
        mdd  = max_drawdown(pv) if pv else 0.0
        ann  = annualised_return(cr, len(pv))
        sh   = sharpe_ratio(dr)
        so   = sortino_ratio(dr)

        all_profits.extend(ep['profits'])

        trial_rows.append({
            'trial':              t,
            'start_idx':          start_idx,
            'n_steps':            len(pv),
            'final_portfolio':    round(final, 4),
            'cumulative_return':  round(cr, 4),
            'total_profit':       round(ep['total_profit'], 4),
            'max_drawdown_pct':   round(mdd, 4),
            'annualised_return':  round(ann, 4),
            'sharpe':             round(sh, 4),
            'sortino':            round(so, 4),
            'buy_count':          ep['buy_count'],
            'sell_count':         ep['sell_count'],
            'hold_count':         ep['hold_count'],
            'hit_ratio':          round(hit_ratio(ep['winning_trades'], ep['sell_count']), 4),
        })

    log_fh.close()

    # Save trial CSV
    path = os.path.join(dirs['trials'], f"{asset}_{ts()}_trial-results.csv")
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(trial_rows[0].keys()))
        w.writeheader()
        w.writerows(trial_rows)
    print(f"  Trial results   → {path}")

    return trial_rows, all_profits


# ===========================================================================
# Full evaluation for one asset
# ===========================================================================

def evaluate_asset(asset, dirs):
    print(f"\n{'='*60}")
    print(f"  Asset : {asset}")
    print(f"{'='*60}")

    # ---- Load data ----
    data_path = DATA_FILE.format(ASSET=asset)
    if not os.path.exists(data_path):
        print(f"  [SKIP] Data file not found: {data_path}")
        return None

    data = load_data(data_path)
    print(f"  Loaded {len(data)} rows from {data_path}")

    # ---- Load model ----
    env        = TradingEnvironment(data,asset)
    state_size = env.get_state().shape[0]
    action_size = 3
    agent = DQNAgent(state_size, action_size)
    agent.epsilon = 0.0   # greedy evaluation — no random actions

    if not os.path.exists(MODELS_DIR):
        print(f"  [SKIP] Model file not found: {MODELS_DIR}")
        return None

    agent.model.load_weights(MODELS_DIR)
    agent.update_target_network()
    print(f"  Model loaded from {MODELS_DIR}")

    # ==================================================================
    # 1. Full single-run episode (for rolling window + detailed metrics)
    # ==================================================================
    log_fh, log_writer = open_trade_log(dirs, asset)
    full_env = TradingEnvironment(data, asset)
    ep = run_episode(full_env, agent, data, asset, trial=1,
                     trade_log_writer=log_writer)
    log_fh.close()

    pv     = ep['portfolio_values']
    dr     = ep['daily_returns']
    final  = ep['final_portfolio']
    cr     = cumulative_return(final)
    mdd    = max_drawdown(pv) if pv else 0.0
    ann    = annualised_return(cr, len(pv))
    sh     = sharpe_ratio(dr)
    so     = sortino_ratio(dr)
    cal    = calmar_ratio(ann, mdd)
    ster   = sterling_ratio(ann, pv)
    mae, mse, rmse = error_metrics(ep['profits'])
    hr     = hit_ratio(ep['winning_trades'], ep['sell_count'])
    roi_v  = roi(ep['total_profit'])

    # ==================================================================
    # 2. Rolling window
    # ==================================================================
    rolling_rows = rolling_window_analysis(pv, dr)
    save_rolling(rolling_rows, dirs, asset)

    # ==================================================================
    # 3. Randomised trials
    # ==================================================================
    trial_rows, all_trial_profits = randomised_trials(
        data, agent, asset, dirs, TradingEnvironment)

    trial_cr    = [r['cumulative_return']  for r in trial_rows]
    trial_sh    = [r['sharpe']             for r in trial_rows]
    trial_mdd   = [r['max_drawdown_pct']   for r in trial_rows]

    # ==================================================================
    # 4. Horizon sensitivity
    # ==================================================================
    horizon_rows = horizon_sensitivity(data, agent, asset, dirs, TradingEnvironment)

    # ==================================================================
    # 5. Statistical significance
    # ==================================================================
    stat = stat_tests(ep['profits'])

    # ==================================================================
    # 6. Benchmarks
    # ==================================================================
    bah  = buy_and_hold(data)
    heur = heuristic_strategy(data)

    # ==================================================================
    # 7. Assemble full report
    # ==================================================================
    report = {
        "asset":     asset,
        "timestamp": datetime.now().isoformat(),
        "n_steps":   len(pv),

        "profitability": {
            "cumulative_return_pct": round(cr, 4),
            "roi_pct":               round(roi_v, 4),
            "hit_ratio_pct":         round(hr, 4),
            "total_profit":          round(ep['total_profit'], 4),
            "final_portfolio_value": round(final, 4),
        },

        "risk_adjusted_ratios": {
            "sharpe_ratio":   round(sh, 4),
            "sortino_ratio":  round(so, 4),
            "calmar_ratio":   round(cal, 4),
            "sterling_ratio": round(ster, 4),
        },

        "risk_metrics": {
            "max_drawdown_pct":    round(mdd, 4),
            "annualised_return_pct": round(ann, 4),
        },

        "error_metrics": {
            "mae":  round(mae, 6),
            "mse":  round(mse, 6),
            "rmse": round(rmse, 6),
        },

        "statistical_significance": stat,

        "trade_counts": {
            "buy":  ep['buy_count'],
            "sell": ep['sell_count'],
            "hold": ep['hold_count'],
        },

        "robustness": {
            "n_trials":            len(trial_rows),
            "mean_cum_return_pct": round(float(np.mean(trial_cr)), 4),
            "std_cum_return_pct":  round(float(np.std(trial_cr)),  4),
            "mean_sharpe":         round(float(np.mean(trial_sh)),  4),
            "std_sharpe":          round(float(np.std(trial_sh)),   4),
            "mean_max_drawdown":   round(float(np.mean(trial_mdd)), 4),
            "std_max_drawdown":    round(float(np.std(trial_mdd)),  4),
        },

        "horizon_sensitivity": horizon_rows,

        "benchmarks": {
            "buy_and_hold":          bah,
            "heuristic_rsi_macd":    heur,
            "dqn_agent": {
                "cumulative_return": round(cr, 4),
                "total_profit":      round(ep['total_profit'], 4),
                "final_value":       round(final, 4),
            },
        },
    }

    # Save JSON report
    json_path = os.path.join(dirs['results'], f"{asset}_{ts()}_metrics.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    print(f"  Metrics report  → {json_path}")

    # Print compact summary to console
    _print_summary(asset, report)

    return report


# ===========================================================================
# Console summary
# ===========================================================================

def _print_summary(asset, r):
    p  = r["profitability"]
    ra = r["risk_adjusted_ratios"]
    rm = r["risk_metrics"]
    em = r["error_metrics"]
    ss = r["statistical_significance"]
    rb = r["robustness"]
    bm = r["benchmarks"]

    print(f"\n  ── Profitability ─────────────────────────────")
    print(f"     Cumulative Return : {p['cumulative_return_pct']:>10.2f} %")
    print(f"     ROI               : {p['roi_pct']:>10.2f} %")
    print(f"     Hit Ratio         : {p['hit_ratio_pct']:>10.2f} %")
    print(f"     Total Profit      : {p['total_profit']:>10.4f} USD")
    print(f"     Final Portfolio   : {p['final_portfolio_value']:>10.4f} USD")

    print(f"\n  ── Risk-Adjusted Ratios ──────────────────────")
    print(f"     Sharpe Ratio      : {ra['sharpe_ratio']:>10.4f}")
    print(f"     Sortino Ratio     : {ra['sortino_ratio']:>10.4f}")
    print(f"     Calmar Ratio      : {ra['calmar_ratio']:>10.4f}")
    print(f"     Sterling Ratio    : {ra['sterling_ratio']:>10.4f}")

    print(f"\n  ── Risk Metrics ──────────────────────────────")
    print(f"     Max Drawdown      : {rm['max_drawdown_pct']:>10.2f} %")
    print(f"     Annualised Return : {rm['annualised_return_pct']:>10.2f} %")

    print(f"\n  ── Error Metrics ─────────────────────────────")
    print(f"     MAE  : {em['mae']:>12.6f}")
    print(f"     MSE  : {em['mse']:>12.6f}")
    print(f"     RMSE : {em['rmse']:>12.6f}")

    print(f"\n  ── Statistical Significance ──────────────────")
    print(f"     T-stat / p-value       : {ss.get('t_stat')}  /  {ss.get('t_pvalue')}")
    print(f"     Wilcoxon stat / p      : {ss.get('wilcoxon_stat')}  /  {ss.get('wilcoxon_pvalue')}")
    print(f"     Shapiro-Wilk stat / p  : {ss.get('shapiro_stat')}  /  {ss.get('shapiro_pvalue')}")

    print(f"\n  ── Robustness ({rb['n_trials']} random trials) ─────────")
    print(f"     Mean Cum. Return  : {rb['mean_cum_return_pct']:>8.2f} ± {rb['std_cum_return_pct']:.2f} %")
    print(f"     Mean Sharpe       : {rb['mean_sharpe']:>8.4f} ± {rb['std_sharpe']:.4f}")
    print(f"     Mean Max Drawdown : {rb['mean_max_drawdown']:>8.2f} ± {rb['std_max_drawdown']:.2f} %")

    print(f"\n  ── Benchmarks ────────────────────────────────")
    print(f"     Buy-and-Hold  cumRet : {bm['buy_and_hold']['cumulative_return']:>8.2f} %")
    print(f"     Heuristic RSI cumRet : {bm['heuristic_rsi_macd']['cumulative_return']:>8.2f} %")
    print(f"     DQN Agent     cumRet : {bm['dqn_agent']['cumulative_return']:>8.2f} %")


# ===========================================================================
# Cross-asset summary CSV
# ===========================================================================

SUMMARY_FIELDS = [
    'asset',
    'cumulative_return_pct', 'roi_pct', 'hit_ratio_pct', 'total_profit',
    'sharpe_ratio', 'sortino_ratio', 'calmar_ratio', 'sterling_ratio',
    'max_drawdown_pct', 'annualised_return_pct',
    'mae', 'mse', 'rmse',
    'mean_cum_return_trials', 'std_cum_return_trials',
    'bah_cum_return', 'heuristic_cum_return',
]


def save_summary(reports, dirs):
    rows = []
    for r in reports:
        if r is None:
            continue
        p  = r["profitability"]
        ra = r["risk_adjusted_ratios"]
        rm = r["risk_metrics"]
        em = r["error_metrics"]
        rb = r["robustness"]
        bm = r["benchmarks"]
        rows.append({
            'asset':                  r['asset'],
            'cumulative_return_pct':  p['cumulative_return_pct'],
            'roi_pct':                p['roi_pct'],
            'hit_ratio_pct':          p['hit_ratio_pct'],
            'total_profit':           p['total_profit'],
            'sharpe_ratio':           ra['sharpe_ratio'],
            'sortino_ratio':          ra['sortino_ratio'],
            'calmar_ratio':           ra['calmar_ratio'],
            'sterling_ratio':         ra['sterling_ratio'],
            'max_drawdown_pct':       rm['max_drawdown_pct'],
            'annualised_return_pct':  rm['annualised_return_pct'],
            'mae':                    em['mae'],
            'mse':                    em['mse'],
            'rmse':                   em['rmse'],
            'mean_cum_return_trials': rb['mean_cum_return_pct'],
            'std_cum_return_trials':  rb['std_cum_return_pct'],
            'bah_cum_return':         bm['buy_and_hold']['cumulative_return'],
            'heuristic_cum_return':   bm['heuristic_rsi_macd']['cumulative_return'],
        })

    path = os.path.join(dirs['results'], f"summary_{ts()}.csv")
    if rows:
        with open(path, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
            w.writeheader()
            w.writerows(rows)
    print(f"\n  Cross-asset summary → {path}")


# ===========================================================================
# Entry point
# ===========================================================================

def main():
    print("\n" + "="*60)
    print("  DQN Trading System — Back-testing & Evaluation")
    print("="*60)

    dirs    = make_dirs()
    reports = []

    for asset in TRADE_ASSETS:
        try:
            report = evaluate_asset(asset, dirs)
            reports.append(report)
        except Exception as exc:
            print(f"\n  [ERROR] {asset}: {exc}")
            import traceback; traceback.print_exc()

    save_summary(reports, dirs)

    print("\n" + "="*60)
    print("  Back-testing complete.")
    print("="*60)


if __name__ == "__main__":
    main()