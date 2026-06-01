# Strategy Card — PrimeTrade.ai Sentiment-Driven Trading Bot
### 3 Rules Derived From 211,218 Real Trades | May 2023 – May 2025

---

## The Core Insight
Most traders REACT to sentiment. Elite traders EXPLOIT it.
The data shows a clear, repeatable edge: sentiment is a contrarian signal, not a momentum signal.

---

## Rule 1 — Position Sizing by Regime

| Sentiment | Sizing Multiplier | Reasoning |
|-----------|------------------|-----------|
| Extreme Fear | 0.75x (cautious) | 21.4% blowup rate. High win rate but catastrophic tail risk. |
| Fear | **1.5x (aggressive)** | 87.3% win rate + best Sharpe (0.31). Deploy capital here. |
| Neutral | 1.0x (baseline) | No edge in either direction. Trade normal size. |
| Greed | 1.0x (baseline) | Decent win rate but high loss concentration. Stay disciplined. |
| Extreme Greed | 0.5x (defensive) | Smart money is selling. Reduce exposure. Take profits. |

**Evidence:** Fear regime traders average $8,041 position size vs $2,780 in Extreme Greed.
The best traders already do this instinctively. Now it's quantified.

---

## Rule 2 — Directional Bias by Sentiment + Momentum

```
sentiment_momentum = today_fg_score - avg(last_3_days_fg_score)

IF sentiment == "Extreme Greed" AND momentum > 0 (still rising):
    BIAS = SHORT / Sell
    Reason: Crowd is buying less (44.9% buy). SELL trades outperform. Classic distribution.

IF sentiment in ["Fear", "Extreme Fear"] AND momentum < 0 (still falling):
    BIAS = LONG / Buy
    Reason: Maximum panic = maximum opportunity. Rising momentum after fear = recovery.

IF momentum is Stable (|change| < 2):
    BIAS = NEUTRAL — best win rate regime (86.2%)
    Reason: Stable sentiment = lowest noise, most predictable outcomes.
```

**Evidence:** Rising sentiment momentum = $117 avg PnL. Falling = $77 avg PnL.
Direction of change matters more than the absolute sentiment level.

---

## Rule 3 — Regime Transition Alert System

```
Every day, check:
  IF today_classification != yesterday_classification:
      TRIGGER: TRANSITION_ALERT

On TRANSITION days:
  - Elite-pattern setups: INCREASE confidence (these traders earn +13% more)
  - Losing-pattern setups: TIGHTEN stop-loss (these traders flip to -$25 from +$29)
  - Watch for: Fear -> Neutral (relief rally signal)
  - Watch for: Greed -> Extreme Greed (blowup risk spike incoming)
```

**Evidence:**
- Elite traders: $163 avg PnL on transition days vs $144 on normal days (+13%)
- Losing traders: -$25 avg PnL on transition days vs +$29 on normal days (-186%)
- The divergence is stark. Transition days separate the prepared from the reactive.

---

## Anomaly Flag — Exclude These From Modeling

6 traders with >98% win rate (up to 100%) across hundreds of trades.
These are NOT directional traders. Exclude from any performance benchmark.
Likely profiles: market makers, fee arbitrageurs, or wash traders.

```
Suspicious accounts (win_rate > 0.98):
  0x430f... — 100% win rate, 599 trades, $416K PnL
  0x420a... — 100% win rate,  90 trades, $199K PnL
  0xbaa...  — 99.1% win rate, 9997 trades, $940K PnL  <- most suspicious
```

---

## Summary

| Rule | Signal | Action |
|------|--------|--------|
| 1 — Sizing | Fear/Greed regime | Scale position size up in Fear, down in Extreme Greed |
| 2 — Direction | Sentiment + momentum | Fade Extreme Greed, buy Fear panic with momentum confirmation |
| 3 — Transitions | Daily regime change | Alert system — transition days amplify both wins and losses |

---

> **Bottom line:** The Fear/Greed Index is not just a sentiment gauge.
> Used correctly, it is a position-sizing guide, a directional bias filter,
> and a regime-transition alert system — all in one.
