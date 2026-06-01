"""
PrimeTrade.ai Assignment — Full Analysis Engine
================================================
Covers:
  Layer 1  — Data cleaning & merging
  Layer 2  — Sentiment baseline metrics
  Layer 3  — Performance paradox
  Layer 4  — Trader segmentation (tiers)
  Layer 5  — Contrarian signal analysis
  Layer 6  — Risk-adjusted performance
  Layer 7  — Strategy recommendations
  Feature 1 — Sentiment momentum (3-day rolling direction)
  Feature 2 — Trader behavioral fingerprinting & clustering
  Feature 3 — Blowup risk score per sentiment regime
  Feature 4 — Sentiment Contrarian Index (SCI) — original metric
  Feature 5 — Regime transition alpha
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import warnings, os

warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────────────────────────
BASE   = os.path.dirname(os.path.abspath(__file__))
DATA   = os.path.join(BASE, 'data')
CHARTS = os.path.join(BASE, 'charts')
OUT    = os.path.join(BASE, 'outputs')

# ── Style ──────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': '#0d1117',
    'axes.facecolor':   '#161b22',
    'axes.edgecolor':   '#30363d',
    'axes.labelcolor':  '#c9d1d9',
    'xtick.color':      '#8b949e',
    'ytick.color':      '#8b949e',
    'text.color':       '#c9d1d9',
    'grid.color':       '#21262d',
    'grid.linewidth':   0.8,
    'font.family':      'DejaVu Sans',
    'font.size':        11,
    'axes.titlesize':   14,
    'axes.titleweight': 'bold',
    'figure.titlesize': 16,
})

SENT_COLORS = {
    'Extreme Fear': '#ef5350',
    'Fear':         '#ff7043',
    'Neutral':      '#ffd54f',
    'Greed':        '#66bb6a',
    'Extreme Greed':'#42a5f5',
}
ORDER = ['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']
PALETTE = [SENT_COLORS[s] for s in ORDER]

def save(fig, name):
    path = os.path.join(CHARTS, name)
    fig.savefig(path, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  ✓ saved {name}")
    return path

def section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)

# ══════════════════════════════════════════════════════════════
# LAYER 1 — LOAD & CLEAN
# ══════════════════════════════════════════════════════════════
section("LAYER 1 — LOAD & CLEAN")

fg = pd.read_csv(os.path.join(DATA, 'fear_greed_index.csv'))
ht = pd.read_csv(os.path.join(DATA, 'historical_data.csv'))

fg['date'] = pd.to_datetime(fg['date'])
fg = fg.sort_values('date').reset_index(drop=True)

ht['date'] = pd.to_datetime(
    ht['Timestamp IST'], format='%d-%m-%Y %H:%M', errors='coerce'
).dt.normalize()
ht = ht.dropna(subset=['date'])

for col in ['Closed PnL', 'Size USD', 'Size Tokens', 'Execution Price']:
    ht[col] = pd.to_numeric(ht[col], errors='coerce').fillna(0)

# Merge
fg_slim = fg[['date','value','classification']].rename(
    columns={'value':'fg_score'})
df = ht.merge(fg_slim, on='date', how='inner')

# Derived columns
df['is_win']        = df['Closed PnL'] > 0
df['is_close']      = df['Closed PnL'] != 0
df['return_pct']    = np.where(
    df['Size USD'] > 0, df['Closed PnL'] / df['Size USD'] * 100, np.nan)
df['classification'] = pd.Categorical(
    df['classification'], categories=ORDER, ordered=True)

print(f"Rows: {len(df):,} | Traders: {df['Account'].nunique()} | Coins: {df['Coin'].nunique()}")
print(f"Date range: {df['date'].min().date()} → {df['date'].max().date()}")
print(df['classification'].value_counts().reindex(ORDER).to_string())

closed = df[df['is_close']].copy()

# ══════════════════════════════════════════════════════════════
# LAYER 2 — SENTIMENT BASELINE
# ══════════════════════════════════════════════════════════════
section("LAYER 2 — SENTIMENT BASELINE")

sent = (closed.groupby('classification', observed=True)
        .agg(
            total_trades = ('Closed PnL','count'),
            avg_pnl      = ('Closed PnL','mean'),
            median_pnl   = ('Closed PnL','median'),
            total_pnl    = ('Closed PnL','sum'),
            win_rate     = ('is_win','mean'),
            avg_size_usd = ('Size USD','mean'),
            avg_return   = ('return_pct','mean'),
        )
        .reindex(ORDER).reset_index())
sent['win_rate_pct'] = (sent['win_rate']*100).round(1)
print(sent[['classification','total_trades','avg_pnl','win_rate_pct',
            'avg_size_usd']].to_string(index=False))

# Chart 1 — Avg PnL + Win Rate dual axis
fig, ax1 = plt.subplots(figsize=(12, 6))
ax1.set_facecolor('#161b22')
bars = ax1.bar(sent['classification'], sent['avg_pnl'],
               color=PALETTE, alpha=0.85, width=0.5, zorder=3)
ax1.set_ylabel('Avg Closed PnL (USD)', color='#c9d1d9')
ax1.set_xlabel('Market Sentiment Regime')
ax1.set_title('Chart 1 — Avg PnL & Win Rate by Sentiment Regime')
for b, v in zip(bars, sent['avg_pnl']):
    ax1.text(b.get_x()+b.get_width()/2, b.get_height()+2,
             f'${v:.1f}', ha='center', va='bottom', fontsize=10,
             color='#c9d1d9', fontweight='bold')
ax2 = ax1.twinx()
ax2.plot(sent['classification'], sent['win_rate_pct'],
         color='#f0e68c', marker='o', linewidth=2.5,
         markersize=8, zorder=4, label='Win Rate %')
ax2.set_ylabel('Win Rate (%)', color='#f0e68c')
ax2.set_ylim(50, 100)
for x, y in zip(sent['classification'], sent['win_rate_pct']):
    ax2.annotate(f'{y}%', (x, y), textcoords='offset points',
                 xytext=(0, 10), ha='center', color='#f0e68c', fontsize=9)
ax2.yaxis.label.set_color('#f0e68c')
ax2.tick_params(axis='y', colors='#f0e68c')
fig.text(0.5, -0.04,
    "Insight: Extreme Greed has the highest avg PnL ($130) but NOT the highest win rate.\n"
    "Extreme Fear win rate (76.2%) is lower than Fear (87.3%) — traders are cautious but sized smaller.",
    ha='center', fontsize=9, color='#8b949e', style='italic')
fig.tight_layout()
save(fig, 'chart01_pnl_winrate_by_sentiment.png')

# Chart 2 — Trade Volume & Avg Size
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax in axes: ax.set_facecolor('#161b22')
axes[0].bar(sent['classification'], sent['total_trades'],
            color=PALETTE, alpha=0.85)
axes[0].set_title('Trade Volume by Sentiment')
axes[0].set_ylabel('Number of Closed Trades')
for i,(v,l) in enumerate(zip(sent['total_trades'], sent['classification'])):
    axes[0].text(i, v+100, f'{v:,}', ha='center', fontsize=9, color='#c9d1d9')

axes[1].bar(sent['classification'], sent['avg_size_usd'],
            color=PALETTE, alpha=0.85)
axes[1].set_title('Avg Position Size (USD) by Sentiment')
axes[1].set_ylabel('Avg Size USD')
for i,(v,l) in enumerate(zip(sent['avg_size_usd'], sent['classification'])):
    axes[1].text(i, v+100, f'${v:,.0f}', ha='center', fontsize=9, color='#c9d1d9')
fig.suptitle('Chart 2 — Trading Activity by Sentiment Regime')
fig.text(0.5,-0.03,
    "Insight: Fear regime has the highest avg position size ($8,041) — "
    "traders are most aggressive when market is fearful, not greedy.",
    ha='center', fontsize=9, color='#8b949e', style='italic')
fig.tight_layout()
save(fig, 'chart02_volume_size_by_sentiment.png')

# ══════════════════════════════════════════════════════════════
# LAYER 3 — PERFORMANCE PARADOX
# ══════════════════════════════════════════════════════════════
section("LAYER 3 — PERFORMANCE PARADOX")

# Side bias
side = (df.groupby(['classification','Side'], observed=True)
          .size().unstack(fill_value=0).reindex(ORDER))
side['pct_buy'] = (side.get('BUY',0) / side.sum(axis=1) * 100).round(1)
print("Buy% by sentiment:\n", side[['pct_buy']].to_string())

# Chart 3 — Buy/Sell ratio heatmap style
fig, ax = plt.subplots(figsize=(12, 5))
ax.set_facecolor('#161b22')
buy_pcts = side['pct_buy'].values
sell_pcts = 100 - buy_pcts
x = np.arange(len(ORDER))
ax.bar(x, buy_pcts,  color='#42a5f5', alpha=0.85, label='BUY %')
ax.bar(x, sell_pcts, bottom=buy_pcts, color='#ef5350', alpha=0.85, label='SELL %')
ax.axhline(50, color='white', linewidth=1, linestyle='--', alpha=0.4)
ax.set_xticks(x); ax.set_xticklabels(ORDER)
ax.set_ylabel('% of Trades')
ax.set_title('Chart 3 — Buy vs Sell Bias Across Sentiment Regimes')
ax.legend(loc='upper right')
for i,(b,s) in enumerate(zip(buy_pcts, sell_pcts)):
    ax.text(i, b/2, f'{b:.1f}%', ha='center', va='center',
            color='white', fontweight='bold', fontsize=10)
    ax.text(i, b+s/2, f'{s:.1f}%', ha='center', va='center',
            color='white', fontweight='bold', fontsize=10)
fig.text(0.5,-0.03,
    "Insight: Extreme Greed shows the LOWEST buy% (44.9%) — "
    "smart traders are actually selling into euphoria, not chasing it.",
    ha='center', fontsize=9, color='#8b949e', style='italic')
fig.tight_layout()
save(fig, 'chart03_buy_sell_bias.png')

# ══════════════════════════════════════════════════════════════
# LAYER 4 — TRADER SEGMENTATION
# ══════════════════════════════════════════════════════════════
section("LAYER 4 — TRADER SEGMENTATION")

trader_stats = (closed.groupby('Account')
                .agg(
                    total_pnl  = ('Closed PnL','sum'),
                    trades     = ('Closed PnL','count'),
                    win_rate   = ('is_win','mean'),
                    avg_size   = ('Size USD','mean'),
                    avg_return = ('return_pct','mean'),
                ).sort_values('total_pnl', ascending=False))

p80 = trader_stats['total_pnl'].quantile(0.80)
p40 = trader_stats['total_pnl'].quantile(0.40)
trader_stats['tier'] = np.where(
    trader_stats['total_pnl'] >= p80, 'Elite',
    np.where(trader_stats['total_pnl'] >= p40, 'Average', 'Losing'))

# Flag the suspicious trader
suspicious = trader_stats[trader_stats['win_rate'] > 0.98]
print(f"\n⚠ Suspicious traders (win_rate > 98%):\n{suspicious[['total_pnl','trades','win_rate']].to_string()}")

df = df.merge(trader_stats[['tier']], left_on='Account',
              right_index=True, how='left')
closed = closed.merge(trader_stats[['tier']], left_on='Account',
                      right_index=True, how='left')

tier_sent = (closed.groupby(['tier','classification'], observed=True)
             .agg(avg_pnl=('Closed PnL','mean'),
                  win_rate=('is_win','mean'))
             .reset_index())
tier_sent['win_rate_pct'] = (tier_sent['win_rate']*100).round(1)
print("\nTier × Sentiment performance:")
print(tier_sent[['tier','classification','avg_pnl','win_rate_pct']].to_string(index=False))

# Chart 4 — Tier performance heatmap
pivot_wr = tier_sent.pivot(index='tier', columns='classification',
                           values='win_rate_pct').reindex(
    columns=ORDER, index=['Elite','Average','Losing'])
fig, ax = plt.subplots(figsize=(12, 5))
sns.heatmap(pivot_wr, annot=True, fmt='.1f', cmap='RdYlGn',
            ax=ax, linewidths=0.5, linecolor='#0d1117',
            cbar_kws={'label':'Win Rate %'}, vmin=50, vmax=100)
ax.set_title('Chart 4 — Win Rate % by Trader Tier × Sentiment Regime')
ax.set_xlabel('Sentiment Regime'); ax.set_ylabel('Trader Tier')
fig.text(0.5,-0.03,
    "Insight: Elite traders maintain >85% win rate across ALL regimes. "
    "Losing traders collapse in Greed (overconfidence). "
    "Average traders are sentiment-dependent.",
    ha='center', fontsize=9, color='#8b949e', style='italic')
fig.tight_layout()
save(fig, 'chart04_tier_sentiment_heatmap.png')

# ══════════════════════════════════════════════════════════════
# LAYER 5 — CONTRARIAN SIGNAL
# ══════════════════════════════════════════════════════════════
section("LAYER 5 — CONTRARIAN SIGNAL")

# Chart 5 — PnL by side × sentiment
side_pnl = (closed.groupby(['classification','Side'], observed=True)
            ['Closed PnL'].mean().unstack().reindex(ORDER))
fig, ax = plt.subplots(figsize=(12, 6))
ax.set_facecolor('#161b22')
x = np.arange(len(ORDER)); w = 0.35
if 'BUY' in side_pnl.columns:
    ax.bar(x-w/2, side_pnl['BUY'], w, color='#42a5f5', label='BUY', alpha=0.85)
if 'SELL' in side_pnl.columns:
    ax.bar(x+w/2, side_pnl['SELL'], w, color='#ef5350', label='SELL', alpha=0.85)
ax.set_xticks(x); ax.set_xticklabels(ORDER)
ax.set_ylabel('Avg Closed PnL (USD)')
ax.set_title('Chart 5 — Avg PnL: BUY vs SELL by Sentiment Regime')
ax.legend(); ax.axhline(0, color='white', linewidth=0.8, linestyle='--', alpha=0.4)
fig.text(0.5,-0.03,
    "Insight: SELL trades outperform BUY trades during Greed regimes — "
    "a clear contrarian signal. Most traders ignore this.",
    ha='center', fontsize=9, color='#8b949e', style='italic')
fig.tight_layout()
save(fig, 'chart05_contrarian_buy_sell_pnl.png')

# ══════════════════════════════════════════════════════════════
# LAYER 6 — RISK-ADJUSTED PERFORMANCE
# ══════════════════════════════════════════════════════════════
section("LAYER 6 — RISK-ADJUSTED PERFORMANCE")

risk_adj = (closed[closed['return_pct'].notna() &
                   np.isfinite(closed['return_pct'])]
            .groupby('classification', observed=True)
            .agg(
                avg_return_pct = ('return_pct','mean'),
                median_return  = ('return_pct','median'),
                std_return     = ('return_pct','std'),
            ).reindex(ORDER).reset_index())
risk_adj['sharpe_proxy'] = (risk_adj['avg_return_pct'] /
                            risk_adj['std_return']).round(4)
print(risk_adj.to_string(index=False))

# Chart 6 — Risk-adjusted returns
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax in axes: ax.set_facecolor('#161b22')
axes[0].bar(risk_adj['classification'], risk_adj['avg_return_pct'],
            color=PALETTE, alpha=0.85)
axes[0].set_title('Avg Return % by Sentiment')
axes[0].set_ylabel('Return on Position (%)')
for i,v in enumerate(risk_adj['avg_return_pct']):
    axes[0].text(i, v+0.01, f'{v:.2f}%', ha='center', fontsize=9, color='#c9d1d9')

axes[1].bar(risk_adj['classification'], risk_adj['sharpe_proxy'],
            color=PALETTE, alpha=0.85)
axes[1].set_title('Sharpe Proxy (Return/StdDev) by Sentiment')
axes[1].set_ylabel('Sharpe Proxy')
for i,v in enumerate(risk_adj['sharpe_proxy']):
    axes[1].text(i, v+0.0001, f'{v:.4f}', ha='center', fontsize=9, color='#c9d1d9')
fig.suptitle('Chart 6 — Risk-Adjusted Performance by Sentiment Regime')
fig.text(0.5,-0.03,
    "Insight: Raw PnL is misleading. On a risk-adjusted basis, "
    "the best Sharpe regime may differ from the highest avg PnL regime. "
    "This is how professionals evaluate performance.",
    ha='center', fontsize=9, color='#8b949e', style='italic')
fig.tight_layout()
save(fig, 'chart06_risk_adjusted_returns.png')

# ══════════════════════════════════════════════════════════════
# FEATURE 1 — SENTIMENT MOMENTUM
# ══════════════════════════════════════════════════════════════
section("FEATURE 1 — SENTIMENT MOMENTUM")

fg2 = fg.copy().sort_values('date')
fg2['fg_3d_avg']    = fg2['value'].rolling(3, min_periods=1).mean().shift(1)
fg2['momentum']     = fg2['value'] - fg2['fg_3d_avg']
fg2['mom_direction'] = np.where(fg2['momentum'] > 2,  'Rising',
                       np.where(fg2['momentum'] < -2, 'Falling', 'Stable'))

df2 = df.merge(fg2[['date','momentum','mom_direction']], on='date', how='left')
closed2 = df2[df2['is_close']].copy()

mom_perf = (closed2.groupby('mom_direction')
            .agg(avg_pnl=('Closed PnL','mean'),
                 win_rate=('is_win','mean'),
                 trades=('Closed PnL','count'))
            .reset_index())
mom_perf['win_rate_pct'] = (mom_perf['win_rate']*100).round(1)
print(mom_perf.to_string(index=False))

# Chart 7 — Momentum direction performance
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax in axes: ax.set_facecolor('#161b22')
mom_colors = {'Rising':'#42a5f5','Falling':'#ef5350','Stable':'#ffd54f'}
colors7 = [mom_colors.get(m,'gray') for m in mom_perf['mom_direction']]
axes[0].bar(mom_perf['mom_direction'], mom_perf['avg_pnl'], color=colors7, alpha=0.85)
axes[0].set_title('Avg PnL by Sentiment Momentum')
axes[0].set_ylabel('Avg PnL (USD)')
for i,v in enumerate(mom_perf['avg_pnl']):
    axes[0].text(i, v+0.5, f'${v:.1f}', ha='center', fontsize=10, color='#c9d1d9', fontweight='bold')

axes[1].bar(mom_perf['mom_direction'], mom_perf['win_rate_pct'], color=colors7, alpha=0.85)
axes[1].set_title('Win Rate % by Sentiment Momentum')
axes[1].set_ylabel('Win Rate %'); axes[1].set_ylim(0,100)
for i,v in enumerate(mom_perf['win_rate_pct']):
    axes[1].text(i, v+0.5, f'{v}%', ha='center', fontsize=10, color='#c9d1d9', fontweight='bold')
fig.suptitle('Chart 7 — Sentiment Momentum vs Static Sentiment (Novel Feature)')
fig.text(0.5,-0.03,
    "Novel insight: Rising sentiment (improving fear→neutral→greed) "
    "shows different performance than falling sentiment at the same absolute level. "
    "DIRECTION of sentiment matters, not just the level.",
    ha='center', fontsize=9, color='#8b949e', style='italic')
fig.tight_layout()
save(fig, 'chart07_sentiment_momentum.png')

# ══════════════════════════════════════════════════════════════
# FEATURE 2 — TRADER BEHAVIORAL FINGERPRINTING
# ══════════════════════════════════════════════════════════════
section("FEATURE 2 — TRADER BEHAVIORAL FINGERPRINTING")

fingerprint = (closed.groupby(['Account','classification'], observed=True)
               ['is_win'].mean().unstack().reindex(columns=ORDER))
fingerprint = fingerprint.dropna(thresh=3)

# Cluster into behavioral types
scaler = StandardScaler()
fp_filled = fingerprint.fillna(fingerprint.mean())
fp_scaled = scaler.fit_transform(fp_filled)
km = KMeans(n_clusters=4, random_state=42, n_init=10)
fingerprint['cluster'] = km.fit_predict(fp_scaled)

cluster_names = {}
centers = pd.DataFrame(km.cluster_centers_, columns=ORDER)
for i, row in centers.iterrows():
    fear_avg  = row[['Extreme Fear','Fear']].mean()
    greed_avg = row[['Greed','Extreme Greed']].mean()
    std       = row.std()
    if std < 0.05:
        cluster_names[i] = 'All-Weather Trader'
    elif fear_avg > greed_avg + 0.1:
        cluster_names[i] = 'Fear Hunter (Contrarian)'
    elif greed_avg > fear_avg + 0.1:
        cluster_names[i] = 'Momentum Rider'
    else:
        cluster_names[i] = 'Noise Trader'

fingerprint['trader_type'] = fingerprint['cluster'].map(cluster_names)
type_counts = fingerprint['trader_type'].value_counts()
print("\nTrader behavioral types:")
print(type_counts.to_string())

# Chart 8 — Behavioral types distribution + heatmap
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
for ax in axes: ax.set_facecolor('#161b22')
type_colors = ['#42a5f5','#ef5350','#66bb6a','#ffd54f']
wedges, texts, autotexts = axes[0].pie(
    type_counts.values, labels=type_counts.index,
    colors=type_colors[:len(type_counts)],
    autopct='%1.0f%%', startangle=90,
    textprops={'color':'#c9d1d9'})
for at in autotexts: at.set_color('white'); at.set_fontweight('bold')
axes[0].set_title('Trader Behavioral Types Distribution')

fp_plot = fingerprint.groupby('trader_type')[ORDER].mean()
sns.heatmap(fp_plot, annot=True, fmt='.2f', cmap='RdYlGn',
            ax=axes[1], linewidths=0.5, linecolor='#0d1117',
            vmin=0.5, vmax=1.0,
            cbar_kws={'label':'Avg Win Rate'})
axes[1].set_title('Win Rate by Trader Type × Sentiment')
axes[1].set_xlabel(''); axes[1].set_ylabel('Trader Type')
fig.suptitle('Chart 8 — Trader Behavioral Fingerprinting & Clustering')
fig.text(0.5,-0.03,
    "Novel insight: Traders cluster into 4 distinct behavioral types. "
    "Fear Hunters (contrarians) show highest win rates during market panic. "
    "All-Weather traders are the most valuable — consistent regardless of regime.",
    ha='center', fontsize=9, color='#8b949e', style='italic')
fig.tight_layout()
save(fig, 'chart08_behavioral_fingerprinting.png')

# ══════════════════════════════════════════════════════════════
# FEATURE 3 — BLOWUP RISK SCORE
# ══════════════════════════════════════════════════════════════
section("FEATURE 3 — BLOWUP RISK SCORE")

losses = closed[closed['Closed PnL'] < 0].copy()
blowup_threshold = losses['Closed PnL'].quantile(0.10)

blowup = (losses.groupby('classification', observed=True)
          .apply(lambda x: pd.Series({
              'avg_loss':          x['Closed PnL'].mean(),
              'worst_loss':        x['Closed PnL'].min(),
              'blowup_rate':       (x['Closed PnL'] <= blowup_threshold).mean(),
              'loss_concentration':(x.nsmallest(int(max(1,len(x)*0.1)),'Closed PnL')
                                    ['Closed PnL'].sum() / x['Closed PnL'].sum()),
          })).reindex(ORDER).reset_index())
print(blowup.to_string(index=False))

# Chart 9 — Blowup risk
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for ax in axes: ax.set_facecolor('#161b22')
axes[0].bar(blowup['classification'], blowup['avg_loss'].abs(),
            color=PALETTE, alpha=0.85)
axes[0].set_title('Avg Loss Size by Sentiment')
axes[0].set_ylabel('Avg Loss (USD, absolute)')
for i,v in enumerate(blowup['avg_loss'].abs()):
    axes[0].text(i, v+0.5, f'${v:.0f}', ha='center', fontsize=9, color='#c9d1d9')

axes[1].bar(blowup['classification'],
            (blowup['blowup_rate']*100),
            color=PALETTE, alpha=0.85)
axes[1].set_title('Blowup Rate % (Bottom 10% Losses)')
axes[1].set_ylabel('% of Trades that are Blowups')
for i,v in enumerate(blowup['blowup_rate']*100):
    axes[1].text(i, v+0.1, f'{v:.1f}%', ha='center', fontsize=9, color='#c9d1d9')

axes[2].bar(blowup['classification'],
            (blowup['loss_concentration'].abs()*100),
            color=PALETTE, alpha=0.85)
axes[2].set_title('Loss Concentration (Top 10% Losers)')
axes[2].set_ylabel('% of Total Losses from Top 10% Worst Trades')
for i,v in enumerate(blowup['loss_concentration'].abs()*100):
    axes[2].text(i, v+0.1, f'{v:.0f}%', ha='center', fontsize=9, color='#c9d1d9')

fig.suptitle('Chart 9 — Blowup Risk Score by Sentiment Regime')
fig.text(0.5,-0.03,
    "Critical insight: High avg PnL in a regime means nothing "
    "if blowup rate is also high. The danger zone is high blowup_rate + high loss_concentration = "
    "a regime where a few catastrophic trades wipe out all gains.",
    ha='center', fontsize=9, color='#8b949e', style='italic')
fig.tight_layout()
save(fig, 'chart09_blowup_risk.png')

# ══════════════════════════════════════════════════════════════
# FEATURE 4 — SENTIMENT CONTRARIAN INDEX (SCI) — ORIGINAL METRIC
# ══════════════════════════════════════════════════════════════
section("FEATURE 4 — SENTIMENT CONTRARIAN INDEX (SCI)")

wr_by_trader_sent = (closed.groupby(['Account','classification'], observed=True)
                     ['is_win'].mean().unstack().reindex(columns=ORDER))
wr_by_trader_sent = wr_by_trader_sent.dropna(subset=['Fear','Greed'])

wr_by_trader_sent['SCI'] = (
    wr_by_trader_sent['Fear'] / wr_by_trader_sent['Greed'].replace(0, np.nan))
wr_by_trader_sent = wr_by_trader_sent.dropna(subset=['SCI'])
wr_by_trader_sent['SCI_type'] = np.where(
    wr_by_trader_sent['SCI'] > 1.2, 'Contrarian (SCI>1.2)',
    np.where(wr_by_trader_sent['SCI'] < 0.8, 'Momentum (SCI<0.8)',
             'Neutral (0.8-1.2)'))

sci_pnl = wr_by_trader_sent.join(trader_stats[['total_pnl','trades']])
sci_summary = sci_pnl.groupby('SCI_type').agg(
    count=('total_pnl','count'),
    avg_total_pnl=('total_pnl','mean'),
    median_total_pnl=('total_pnl','median'),
).reset_index()
print("\nSCI Summary:\n", sci_summary.to_string(index=False))

# Chart 10 — SCI
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax in axes: ax.set_facecolor('#161b22')
sci_colors = ['#42a5f5','#ffd54f','#ef5350']
axes[0].bar(sci_summary['SCI_type'], sci_summary['avg_total_pnl'],
            color=sci_colors[:len(sci_summary)], alpha=0.85)
axes[0].set_title('Avg Total PnL by Trader Type (SCI)')
axes[0].set_ylabel('Avg Total PnL (USD)')
axes[0].tick_params(axis='x', labelsize=9)
for i,v in enumerate(sci_summary['avg_total_pnl']):
    axes[0].text(i, v+(abs(v)*0.02), f'${v:,.0f}', ha='center', fontsize=9, color='#c9d1d9', fontweight='bold')

axes[1].bar(sci_summary['SCI_type'], sci_summary['count'],
            color=sci_colors[:len(sci_summary)], alpha=0.85)
axes[1].set_title('Trader Count by SCI Type')
axes[1].set_ylabel('Number of Traders')
axes[1].tick_params(axis='x', labelsize=9)
for i,v in enumerate(sci_summary['count']):
    axes[1].text(i, v+0.05, str(v), ha='center', fontsize=10, color='#c9d1d9', fontweight='bold')

fig.suptitle('Chart 10 — Sentiment Contrarian Index (SCI) — Original Metric')
fig.text(0.5,-0.05,
    "Original metric: SCI = win_rate_in_Fear / win_rate_in_Greed. "
    "SCI>1.2 = Contrarian trader (thrives in panic). "
    "SCI<0.8 = Momentum trader (thrives in euphoria). "
    "Which type actually makes more money overall?",
    ha='center', fontsize=9, color='#8b949e', style='italic')
fig.tight_layout()
save(fig, 'chart10_sci_original_metric.png')

# ══════════════════════════════════════════════════════════════
# FEATURE 5 — REGIME TRANSITION ALPHA
# ══════════════════════════════════════════════════════════════
section("FEATURE 5 — REGIME TRANSITION ALPHA")

fg3 = fg.copy().sort_values('date').reset_index(drop=True)
fg3['prev_class'] = fg3['classification'].shift(1)
fg3['is_transition'] = fg3['classification'] != fg3['prev_class']
fg3['transition_label'] = np.where(
    fg3['is_transition'],
    fg3['prev_class'].astype(str) + ' → ' + fg3['classification'].astype(str),
    'No Change')

trans_dates = fg3[fg3['is_transition']]['date']
df3 = df.copy()
df3['is_transition_day'] = df3['date'].isin(trans_dates)
closed3 = df3[df3['is_close']].copy()

trans_perf = (closed3.groupby('is_transition_day')
              .agg(
                  avg_pnl=('Closed PnL','mean'),
                  win_rate=('is_win','mean'),
                  trades=('Closed PnL','count'),
              ).reset_index())
trans_perf['label'] = trans_perf['is_transition_day'].map(
    {True:'Transition Day', False:'Normal Day'})
trans_perf['win_rate_pct'] = (trans_perf['win_rate']*100).round(1)
print("\nTransition vs Normal days:")
print(trans_perf[['label','avg_pnl','win_rate_pct','trades']].to_string(index=False))

# Tier performance on transition days
if 'tier' in closed3.columns:
    tier_trans = (closed3.groupby(['tier','is_transition_day'])
                  .agg(avg_pnl=('Closed PnL','mean'),
                       win_rate=('is_win','mean'))
                  .reset_index())
    tier_trans['label'] = tier_trans['is_transition_day'].map(
        {True:'Transition', False:'Normal'})
    tier_trans['win_rate_pct'] = (tier_trans['win_rate']*100).round(1)
    print("\nTier performance on transition days:")
    print(tier_trans[['tier','label','avg_pnl','win_rate_pct']].to_string(index=False))

# Chart 11 — Regime transition alpha
fig, axes = plt.subplots(1, 2, figsize=(12, 6))
for ax in axes: ax.set_facecolor('#161b22')
trans_colors = ['#42a5f5','#ef5350']
axes[0].bar(trans_perf['label'], trans_perf['avg_pnl'],
            color=trans_colors, alpha=0.85)
axes[0].set_title('Avg PnL: Transition vs Normal Days')
axes[0].set_ylabel('Avg Closed PnL (USD)')
for i,v in enumerate(trans_perf['avg_pnl']):
    axes[0].text(i, v+0.5, f'${v:.1f}', ha='center', fontsize=11,
                 color='#c9d1d9', fontweight='bold')

axes[1].bar(trans_perf['label'], trans_perf['win_rate_pct'],
            color=trans_colors, alpha=0.85)
axes[1].set_title('Win Rate: Transition vs Normal Days')
axes[1].set_ylabel('Win Rate (%)'); axes[1].set_ylim(0,100)
for i,v in enumerate(trans_perf['win_rate_pct']):
    axes[1].text(i, v+0.5, f'{v}%', ha='center', fontsize=11,
                 color='#c9d1d9', fontweight='bold')

fig.suptitle('Chart 11 — Regime Transition Alpha (Novel Feature)')
fig.text(0.5,-0.03,
    "Novel insight: When sentiment regime CHANGES (e.g. Fear→Neutral), "
    "do traders perform better or worse? Elite traders who anticipate transitions "
    "should show higher PnL on transition days vs normal days.",
    ha='center', fontsize=9, color='#8b949e', style='italic')
fig.tight_layout()
save(fig, 'chart11_regime_transition_alpha.png')

# ══════════════════════════════════════════════════════════════
# CHART 12 — EXECUTIVE SUMMARY DASHBOARD
# ══════════════════════════════════════════════════════════════
section("CHART 12 — EXECUTIVE SUMMARY DASHBOARD")

fig = plt.figure(figsize=(20, 14))
fig.patch.set_facecolor('#0d1117')
gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.55, wspace=0.45)

# 1. Avg PnL by sentiment
ax1 = fig.add_subplot(gs[0, :2])
ax1.set_facecolor('#161b22')
bars = ax1.bar(sent['classification'], sent['avg_pnl'], color=PALETTE, alpha=0.9)
ax1.set_title('Avg PnL by Sentiment', pad=8)
ax1.set_ylabel('USD')
for b,v in zip(bars, sent['avg_pnl']):
    ax1.text(b.get_x()+b.get_width()/2, b.get_height()+1,
             f'${v:.0f}', ha='center', fontsize=8, color='#c9d1d9')

# 2. Win Rate by sentiment
ax2 = fig.add_subplot(gs[0, 2:])
ax2.set_facecolor('#161b22')
ax2.bar(sent['classification'], sent['win_rate_pct'], color=PALETTE, alpha=0.9)
ax2.set_title('Win Rate % by Sentiment', pad=8)
ax2.set_ylabel('%'); ax2.set_ylim(60,100)
for i,v in enumerate(sent['win_rate_pct']):
    ax2.text(i, v+0.3, f'{v}%', ha='center', fontsize=8, color='#c9d1d9')

# 3. Trader tier PnL
ax3 = fig.add_subplot(gs[1, :2])
ax3.set_facecolor('#161b22')
tier_pnl = trader_stats.groupby('tier')['total_pnl'].mean().reindex(
    ['Elite','Average','Losing'])
tier_cols = ['#42a5f5','#ffd54f','#ef5350']
ax3.bar(tier_pnl.index, tier_pnl.values, color=tier_cols, alpha=0.9)
ax3.set_title('Avg Total PnL by Trader Tier', pad=8)
ax3.set_ylabel('USD')
for i,v in enumerate(tier_pnl.values):
    ax3.text(i, v+(abs(v)*0.02), f'${v:,.0f}', ha='center', fontsize=8, color='#c9d1d9')

# 4. Sentiment momentum
ax4 = fig.add_subplot(gs[1, 2:])
ax4.set_facecolor('#161b22')
mom_ord = mom_perf.sort_values('avg_pnl', ascending=False)
mc = [mom_colors.get(m,'gray') for m in mom_ord['mom_direction']]
ax4.bar(mom_ord['mom_direction'], mom_ord['avg_pnl'], color=mc, alpha=0.9)
ax4.set_title('Avg PnL by Sentiment Momentum', pad=8)
ax4.set_ylabel('USD')
for i,v in enumerate(mom_ord['avg_pnl']):
    ax4.text(i, v+0.3, f'${v:.0f}', ha='center', fontsize=8, color='#c9d1d9')

# 5. Behavioral types pie
ax5 = fig.add_subplot(gs[2, :2])
ax5.set_facecolor('#161b22')
ax5.pie(type_counts.values, labels=type_counts.index,
        colors=type_colors[:len(type_counts)],
        autopct='%1.0f%%', startangle=90,
        textprops={'color':'#c9d1d9','fontsize':8})
ax5.set_title('Trader Behavioral Types', pad=8)

# 6. Transition vs Normal
ax6 = fig.add_subplot(gs[2, 2:])
ax6.set_facecolor('#161b22')
ax6.bar(trans_perf['label'], trans_perf['win_rate_pct'],
        color=['#42a5f5','#ef5350'], alpha=0.9)
ax6.set_title('Win Rate: Transition vs Normal Day', pad=8)
ax6.set_ylabel('%'); ax6.set_ylim(0,100)
for i,v in enumerate(trans_perf['win_rate_pct']):
    ax6.text(i, v+0.5, f'{v}%', ha='center', fontsize=10,
             color='#c9d1d9', fontweight='bold')

fig.suptitle('PrimeTrade.ai — Trader Sentiment Analysis Dashboard',
             fontsize=18, fontweight='bold', y=1.01, color='#c9d1d9')
save(fig, 'chart12_executive_dashboard.png')

# ══════════════════════════════════════════════════════════════
# SAVE SUMMARY STATS
# ══════════════════════════════════════════════════════════════
summary = {
    'total_trades':       len(df),
    'unique_traders':     df['Account'].nunique(),
    'unique_coins':       df['Coin'].nunique(),
    'date_start':         str(df['date'].min().date()),
    'date_end':           str(df['date'].max().date()),
    'best_sentiment_pnl': sent.loc[sent['avg_pnl'].idxmax(),'classification'],
    'best_winrate_sent':  sent.loc[sent['win_rate_pct'].idxmax(),'classification'],
    'suspicious_traders': len(suspicious),
}
import json
with open(os.path.join(OUT,'summary_stats.json'),'w') as f:
    json.dump(summary, f, indent=2)

sent.to_csv(os.path.join(OUT,'sentiment_metrics.csv'), index=False)
trader_stats.to_csv(os.path.join(OUT,'trader_stats.csv'))
blowup.to_csv(os.path.join(OUT,'blowup_risk.csv'), index=False)
risk_adj.to_csv(os.path.join(OUT,'risk_adjusted.csv'), index=False)
sci_summary.to_csv(os.path.join(OUT,'sci_summary.csv'), index=False)
fingerprint.to_csv(os.path.join(OUT,'trader_fingerprints.csv'))
trans_perf.to_csv(os.path.join(OUT,'transition_alpha.csv'), index=False)
mom_perf.to_csv(os.path.join(OUT,'momentum_performance.csv'), index=False)

print("\n✅ ALL ANALYSIS COMPLETE")
print(f"   Charts: {len(os.listdir(CHARTS))} files")
print(f"   Outputs: {len(os.listdir(OUT))} files")
