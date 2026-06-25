import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import yfinance as yf
from datetime import date, datetime, timedelta

from return_distribution import ReturnDistribution
from put_option import PutOption

# ── CONFIG ───────────────────────────────────────────────────────────────────
TICKER    = "NVDA"
MONTHS   = 6
N_PATHS   = 1000        # total simulated paths
N_PLOT    = 50          # paths plotted
N_DAYS    = 58          # simulation days (until put expiry)
SEED      = 42

# Put JU29L7
S0        = 199.00
K         = 176.00
EXPIRY    = date(2026, 8, 21)
R         = 0.005
P_MARKET  = (0.32 + 0.33) / 2
BEZUG     = 0.10
# ─────────────────────────────────────────────────────────────────────────────

# ── 1. DATA AND DISTRIBUTION ─────────────────────────────────────────────────
print("\n[1/3] Loading data and fitting distribution...")
end   = datetime.today()
start = end - timedelta(days=int(MONTHS * 30.5))
df    = yf.download(TICKER, start=start, end=end, progress=False)
close = df["Close"].squeeze()
returns = np.log(close / close.shift(1)).dropna().values * 100

dist = ReturnDistribution(n_min=2, n_max=8)
dist.fit(returns)

# ── 2. MONTE CARLO ───────────────────────────────────────────────────────────
print("\n[2/3] Simulating paths...")
samples = dist.sample(n_days=N_DAYS, n_paths=N_PATHS, seed=SEED)
# samples: (N_PATHS, N_DAYS) — log daily returns in %

# price paths: S_t = S0 * exp(cumsum returns / 100)
log_ret   = samples / 100
S_paths   = S0 * np.exp(np.cumsum(log_ret, axis=1))         # (N_PATHS, N_DAYS)
S_paths   = np.hstack([np.full((N_PATHS, 1), S0), S_paths]) # include day 0

# ── 3. PUT PRICING ───────────────────────────────────────────────────────────
print("\n[3/3] Pricing put across the paths...")
put = PutOption(S=S0, K=K, expiry=EXPIRY, r=R, P_market=P_MARKET, bezug=BEZUG)
P0  = put.price(S0, put.T0)

# matrix of put prices: (N_PATHS, N_DAYS+1)
n_steps   = N_DAYS + 1
P_paths   = np.zeros((N_PATHS, n_steps))
T_vec     = np.array([put.T0 - t / 365 for t in range(n_steps)])
T_vec     = np.clip(T_vec, 0, None)

for t in range(n_steps):
    T_t = T_vec[t]
    for i in range(N_PATHS):
        P_paths[i, t] = put.price(S_paths[i, t], T_t)

# number of warrants required to hedge 1 share
N_WARRANTS = 1 / BEZUG   # e.g. bezug=0.10 → 10 warrants

# absolute portfolio value = S_t + n_warrants × P_warrant_t
PORT_paths = S_paths + N_WARRANTS * P_paths

print(f"\n  P0 (initial put) : {P0:.4f}")
print(f"  Warrants per share: {N_WARRANTS:.0f}")
print(f"  Hedge cost       : {N_WARRANTS * P0:.4f} USD")
print(f"  Initial portfolio: {S0 + N_WARRANTS * P0:.4f}")

# ── PLOT ─────────────────────────────────────────────────────────────────────
BG       = "#0F0F1A"
PANEL    = "#1A1A2E"
AZUL     = "#4C9BE8"
VERDE    = "#50E3A4"
BLUE     = "#4C9BE8"
GREEN    = "#50E3A4"
YELLOW   = "#F5A623"
WHITE    = "#FFFFFF"
AMARELO  = YELLOW

days_index = np.arange(n_steps)
idx  = np.random.default_rng(SEED).choice(N_PATHS, size=N_PLOT, replace=False)

PORT0    = S0 + N_WARRANTS * P0
S_pct    = (S_paths    / S0    - 1) * 100
PORT_pct = (PORT_paths / PORT0 - 1) * 100

SUPTITLE = f"{TICKER} — Monte Carlo Simulation  |  {N_PLOT} paths  |  {N_DAYS} days  |  Put K={K} exp {EXPIRY}"

def style_axis(ax):
    ax.set_facecolor(PANEL)
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")
    ax.tick_params(colors="#AAAAAA", labelsize=8)
    ax.xaxis.label.set_color("#AAAAAA")
    ax.yaxis.label.set_color("#AAAAAA")


def set_transparent_background(fig):
    fig.patch.set_alpha(0)
    for ax in fig.axes:
        ax.patch.set_alpha(0)


# ── FIGURE 1: absolute values ─────────────────────────────────────────────────
fig1 = plt.figure(figsize=(14, 9), facecolor=BG)
gs1  = gridspec.GridSpec(3, 1, figure=fig1, hspace=0.08)

abs_data = [
    ("Stock (NVDA)",          S_paths,    AZUL,    S0,    "USD"),
    ("Put (warrant)",         P_paths,    AMARELO, P0,    "USD"),
    ("Portfolio (Stock + Put)",PORT_paths, VERDE,   PORT0, "USD"),
]

for idx_row, (title, mat, cor, ref, ylabel) in enumerate(abs_data):
    ax = fig1.add_subplot(gs1[idx_row])
    style_axis(ax)
    for i in idx:
        ax.plot(days_index, mat[i], color=cor, linewidth=0.5, alpha=0.35)
    ax.axhline(ref, color="white", linewidth=0.8, linestyle="--", alpha=0.4)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, color="white", fontsize=10, pad=6)
    if idx_row < 2:
        ax.tick_params(labelbottom=False)

fig1.axes[-1].set_xlabel("Days", fontsize=10)
fig1.suptitle(SUPTITLE, color="white", fontsize=12, y=0.98)
set_transparent_background(fig1)
fig1.savefig("simulation_abs.png", dpi=150, bbox_inches="tight", facecolor="none", transparent=True)
print("Saved: simulation_abs.png")

# ── FIGURE 2: gains in % ─────────────────────────────────────────────────────
fig2 = plt.figure(figsize=(14, 9), facecolor=BG)
gs2  = gridspec.GridSpec(3, 1, figure=fig2, hspace=0.08)

pct_data = [
    ("Stock % vs start",    S_pct,    AZUL,    0),
    ("Put % vs start",     (P_paths / P0 - 1) * 100, AMARELO, 0),
    ("Portfolio % vs start",PORT_pct, VERDE,   0),
]

for idx_row, (title, mat, cor, ref) in enumerate(pct_data):
    ax = fig2.add_subplot(gs2[idx_row])
    style_axis(ax)
    for i in idx:
        ax.plot(days_index, mat[i], color=cor, linewidth=0.5, alpha=0.35)
    ax.axhline(ref, color="white", linewidth=0.8, linestyle="--", alpha=0.4)
    ax.set_ylabel("%", fontsize=9)
    ax.set_title(title, color="white", fontsize=10, pad=6)
    if idx_row < 2:
        ax.tick_params(labelbottom=False)

fig2.axes[-1].set_xlabel("Days", fontsize=10)
fig2.suptitle(SUPTITLE, color="white", fontsize=12, y=0.98)
set_transparent_background(fig2)
fig2.savefig("simulation_pct.png", dpi=150, bbox_inches="tight", facecolor="none", transparent=True)
print("Saved: simulation_pct.png")

plt.show()
print("\nDone.")