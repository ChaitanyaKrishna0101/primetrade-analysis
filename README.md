# PrimeTrade.ai — Trader Sentiment Analysis
### Bitcoin Fear & Greed Index × Hyperliquid Historical Trader Data

---

## Project Overview

This project explores the relationship between **Bitcoin market sentiment** (Fear/Greed Index) and **real trader performance** on Hyperliquid — a decentralized perpetuals exchange.

The analysis goes beyond surface-level correlation. It builds original metrics, uncovers hidden behavioral patterns, and delivers strategy recommendations grounded in 211,218 real trades across 2 years.

---

## Dataset

| Dataset | Rows | Description |
|---------|------|-------------|
| Fear & Greed Index | ~2,600 days | Daily Bitcoin sentiment score + classification |
| Hyperliquid Trades | 211,218 | Every trade: account, coin, price, size, side, PnL, timestamp |

- **Date Range:** May 2023 – May 2025
- **Traders:** 32 unique accounts
- **Coins:** 246 unique assets

---

## Project Structure

```
primetrade_analysis/
├── analysis_notebook.ipynb     <- Full analysis with narrative (START HERE)
├── analysis_engine.py          <- Python script version of full analysis
├── outputs/
│   ├── executive_summary.pdf   <- 1-page brief for hiring managers
│   ├── strategy_card.md        <- 3-rule trading bot spec
│   ├── sentiment_metrics.csv
│   ├── trader_stats.csv
│   ├── blowup_risk.csv
│   ├── risk_adjusted.csv
│   ├── sci_summary.csv
│   ├── trader_fingerprints.csv
│   ├── transition_alpha.csv
│   └── momentum_performance.csv
├── charts/
│   ├── chart01_pnl_winrate_by_sentiment.png
│   ├── chart02_volume_size_by_sentiment.png
│   ├── chart03_buy_sell_bias.png
│   ├── chart04_tier_sentiment_heatmap.png
│   ├── chart05_contrarian_buy_sell_pnl.png
│   ├── chart06_risk_adjusted_returns.png
│   ├── chart07_sentiment_momentum.png
│   ├── chart08_behavioral_fingerprinting.png
│   ├── chart09_blowup_risk.png
│   ├── chart10_sci_original_metric.png
│   ├── chart11_regime_transition_alpha.png
│   └── chart12_executive_dashboard.png
└── data/
    ├── fear_greed_index.csv
    └── historical_data.csv
```

---

## Analysis Layers

### Standard Layers (7)

| Layer | Question Answered |
|-------|-------------------|
| 1 — Data Cleaning | How to merge two datasets with different date formats? |
| 2 — Sentiment Baseline | What does avg PnL, win rate, trade volume look like per regime? |
| 3 — Performance Paradox | Why isn't the Fear->Greed->PnL relationship linear? |
| 4 — Trader Segmentation | How do Elite vs Losing traders behave across regimes? |
| 5 — Contrarian Signal | Do winning traders go WITH or AGAINST sentiment? |
| 6 — Risk-Adjusted Performance | Which regime is actually best after adjusting for volatility? |
| 7 — Strategy Recommendations | What concrete rules does all this data support? |

### Novel Features (5)

| Feature | What It Is |
|---------|-----------|
| Sentiment Momentum | 3-day rolling direction of FG Index — IMPROVING vs DETERIORATING |
| Behavioral Fingerprinting | K-Means clustering of trader win rates into behavioral archetypes |
| Blowup Risk Score | Loss concentration + blowup rate per regime — identifies danger zones |
| Sentiment Contrarian Index (SCI) | **Original metric**: Win Rate in Fear / Win Rate in Greed |
| Regime Transition Alpha | Performance on days the sentiment CATEGORY changes |

---

## Key Findings

### 1. Fear is the Alpha Zone
- Win rate: **87.3%** (highest among all regimes)
- Avg position size: **$8,041** (traders deploy most capital here)
- Sharpe proxy: **0.31** (best risk-adjusted returns)

### 2. Smart Money Sells Into Greed
- Extreme Greed has the **lowest buy% (44.9%)** — sophisticated traders distribute
- Crowd expects buying during greed. The data shows the opposite.

### 3. Contrarians Earn 4.6x More (SCI Finding)
- Contrarian traders (SCI > 1.2): **$748,272 avg total PnL**
- Momentum traders (SCI < 0.8): **$163,839 avg total PnL**
- This is the single most actionable finding in the entire analysis

### 4. Elite Traders Anticipate Regime Transitions
- Elite traders earn **+13% more on transition days** ($163 vs $144)
- Losing traders flip to **-$25 on transition days** from +$29 on normal days
- A regime-transition alert system is a viable alpha source

### 5. Anomaly: 6 Traders Have >98% Win Rate
- Statistically impossible for directional trading at this volume
- Accounts flagged: likely market makers, arbitrageurs, or wash traders
- These should be **excluded** from any strategy modeling

### 6. Extreme Fear is the Most Dangerous Regime
- Blowup rate: **21.4%** (highest of all regimes)
- Loss concentration: 74.5% of all losses from just 10% of worst trades
- High avg PnL elsewhere does not offset catastrophic tail risk here

---

## The Strategy Card (3 Rules for a Trading Bot)

```
Rule 1: POSITION SIZING
  IF sentiment == "Fear" OR "Extreme Fear" -> size = LARGE (1.5x base)
  IF sentiment == "Greed"                  -> size = NORMAL (1x base)
  IF sentiment == "Extreme Greed"          -> size = SMALL (0.5x base)

Rule 2: DIRECTIONAL BIAS
  IF sentiment in ["Extreme Greed"] AND fg_momentum == "Rising"
    -> BIAS SHORT (fade the crowd)
  IF sentiment in ["Fear", "Extreme Fear"] AND fg_momentum == "Falling"
    -> BIAS LONG (buy panic bottom)
  ELSE -> NEUTRAL (trade signal as-is)

Rule 3: REGIME TRANSITION ALERT
  IF today_classification != yesterday_classification
    -> FLAG = TRANSITION_DAY
    -> INCREASE win-rate expectation by 8-13% for Elite-style setups
    -> REDUCE position size for Losing-pattern setups (stop-loss tighter)
```

---

## Charts Preview

| Chart | Description |
|-------|-------------|
| chart01 | Avg PnL & Win Rate by Sentiment (dual axis) |
| chart02 | Trade Volume & Avg Position Size |
| chart03 | Buy vs Sell Bias across Regimes |
| chart04 | Win Rate Heatmap: Trader Tier x Sentiment |
| chart05 | Contrarian Signal: Buy vs Sell PnL |
| chart06 | Risk-Adjusted Returns (Sharpe Proxy) |
| chart07 | Sentiment Momentum Performance |
| chart08 | Behavioral Fingerprinting Clusters |
| chart09 | Blowup Risk Score Dashboard |
| chart10 | Sentiment Contrarian Index (SCI) |
| chart11 | Regime Transition Alpha |
| chart12 | Executive Summary Dashboard (all findings) |

---

## How to Run

```bash
# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn fpdf2 nbformat jupyter

# Run full analysis (generates all charts + outputs)
python analysis_engine.py

# Open notebook
jupyter notebook analysis_notebook.ipynb
```

---

## The One-Sentence Strategy

> **Buy during Fear, sell during Greed, size down during Extreme Fear, and watch for regime transitions — the data across 211,218 trades is unambiguous.**

---

*Assignment submitted for PrimeTrade.ai Data Science Internship*
