import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import norm
from sklearn.mixture import GaussianMixture


class ReturnDistribution:
    """
    Fits a GMM to log daily returns (in %) and allows sampling via rejection sampling using a uniform envelope.
    """

    def __init__(self, n_min=2, n_max=8, n_init=10, random_state=42):
        self.n_min        = n_min
        self.n_max        = n_max
        self.n_init       = n_init
        self.random_state = random_state

        # filled after fit()
        self.returns   = None
        self.gmm        = None
        self.n_best     = None
        self.results    = []
        self._pdf_max   = None
        self._x_min     = None
        self._x_max     = None

    # ── FIT ──────────────────────────────────────────────────────────────────

    def fit(self, returns: np.ndarray):
        """
        Accepts an array of log daily returns (%).
        Tests GMM models from n_min to n_max components.
        Selects by minimum KS and also computes AIC and BIC.
        """
        self.returns = np.asarray(returns, dtype=float)
        X = self.returns.reshape(-1, 1)

        self.results = []

        for n in range(self.n_min, self.n_max + 1):
            gmm = GaussianMixture(
                n_components=n,
                covariance_type="full",
                random_state=self.random_state,
                max_iter=500,
                n_init=self.n_init,
            )
            gmm.fit(X)

            aic = gmm.aic(X)
            bic = gmm.bic(X)
            ks  = self._ks_stat(gmm, n, self.returns)

            self.results.append({"n": n, "gmm": gmm, "ks": ks, "aic": aic, "bic": bic})
            print(f"  n={n}  KS={ks:.4f}  AIC={aic:.1f}  BIC={bic:.1f}")

        # select the model with minimum KS
        best        = min(self.results, key=lambda r: r["ks"])
        self.n_best  = best["n"]
        self.gmm     = best["gmm"]

        # precompute bounds and pdf_max for the rejection sampler
        margin      = 3 * self.returns.std()
        self._x_min = self.returns.min() - margin
        self._x_max = self.returns.max() + margin
        grid        = np.linspace(self._x_min, self._x_max, 2000)
        self._pdf_max = self._gmm_pdf(grid).max()

        print(f"\n  ✔ Selected: {self.n_best} components (minimum KS = {best['ks']:.4f})")
        return self

    # ── REJECTION SAMPLING ──────────────────────────────────────────────────

    def sample(self, n_days: int, n_paths: int, seed=None) -> np.ndarray:
        """
        Samples daily returns via rejection sampling with a uniform envelope.

        Returns an array (n_paths, n_days) with log daily returns (%).
        """
        if self.gmm is None:
            raise RuntimeError("Call fit() before sample().")

        rng      = np.random.default_rng(seed)
        total    = n_days * n_paths
        accepted = []
        attempts = 0

        while len(accepted) < total:
            # batch of candidates
            batch    = total * 5
            x_cand   = rng.uniform(self._x_min, self._x_max, batch)
            u_cand   = rng.uniform(0, self._pdf_max, batch)
            mask     = u_cand < self._gmm_pdf(x_cand)
            accepted.extend(x_cand[mask].tolist())
            attempts += batch

        samples        = np.array(accepted[:total])
        acceptance_rate = total / attempts
        print(f"  Rejection sampling: {total} samples | acceptance rate = {acceptance_rate:.2%}")

        return samples.reshape(n_paths, n_days)

    # ── PLOT ─────────────────────────────────────────────────────────────────

    def plot(self, ticker="", months=6, bins=60):
        if self.gmm is None:
            raise RuntimeError("Call fit() before plot().")

        returns = self.returns
        mean    = returns.mean()
        std     = returns.std()

        x_plot  = np.linspace(self._x_min, self._x_max, 500)
        pdf_gmm = self._gmm_pdf(x_plot)
        pdf_nor = norm.pdf(x_plot, mean, std)

        # colors
        BG       = "#0F0F1A"
        PANEL    = "#1A1A2E"
        AZUL     = "#4C9BE8"
        VERDE    = "#50E3A4"
        VERMELHO = "#E84C4C"
        AMARELO  = "#F5A623"

        fig = plt.figure(figsize=(12, 8), facecolor=BG)
        gs  = gridspec.GridSpec(3, 1, figure=fig, height_ratios=[4, 0.15, 1.6], hspace=0.08)

        ax_hist = fig.add_subplot(gs[0])
        ax_crit = fig.add_subplot(gs[2])

        for ax in [ax_hist, ax_crit]:
            ax.set_facecolor(PANEL)
            for spine in ax.spines.values():
                spine.set_edgecolor("#333")
            ax.tick_params(colors="#AAAAAA", labelsize=9)
            ax.xaxis.label.set_color("#AAAAAA")
            ax.yaxis.label.set_color("#AAAAAA")

        # histogram
        ax_hist.hist(self.returns, bins=bins, density=True,
                     color=AZUL, edgecolor=BG, linewidth=0.3, alpha=0.75,
                     label="Daily returns")
        ax_hist.plot(x_plot, pdf_gmm, color=VERDE,    linewidth=2.2,
                     label=f"GMM ({self.n_best} components — KS winner)")
        ax_hist.plot(x_plot, pdf_nor, color=VERMELHO, linewidth=1.5, linestyle="--",
                     label="Reference normal")
        ax_hist.axvline(mean,       color="white",  linewidth=0.9, linestyle="-",  alpha=0.6)
        ax_hist.axvline(mean + std, color=AMARELO,  linewidth=0.8, linestyle=":",  alpha=0.7)
        ax_hist.axvline(mean - std, color=AMARELO,  linewidth=0.8, linestyle=":",  alpha=0.7)

        best_ks  = min(self.results, key=lambda r: r["ks"])
        best_aic = min(self.results, key=lambda r: r["aic"])
        best_bic = min(self.results, key=lambda r: r["bic"])

        comp_stats = []
        for k in range(self.n_best if self.n_best else self.gmm.n_components):
            mu  = self.gmm.means_[k, 0]
            sig = np.sqrt(self.gmm.covariances_[k, 0, 0])
            comp_stats.append(f"k={k+1}: μ={mu:.3f}%  σ={sig:.3f}%")

        txt = (f"KS winner : {best_ks['n']}  components\n"
               f"AIC winner: {best_aic['n']} components\n"
               f"BIC winner: {best_bic['n']} components\n\n"
               f"Component stats:\n"
               + "\n".join(comp_stats))
        ax_hist.text(0.98, 0.97, txt, transform=ax_hist.transAxes,
                     fontsize=8, color="#CCCCCC", va="top", ha="right",
                     bbox=dict(facecolor="#22223A", edgecolor="#444", boxstyle="round,pad=0.4"))

        title = f"{ticker} — Daily returns ({months} months)" if ticker else "Daily returns"
        ax_hist.set_title(f"{title}   |   n={len(returns)} obs",
                          color="white", fontsize=12, pad=12)
        ax_hist.set_ylabel("Density", fontsize=11)
        ax_hist.tick_params(labelbottom=False)
        ax_hist.legend(facecolor="#22223A", edgecolor="#444", labelcolor="white",
                       fontsize=9, loc="upper left")

        # normalized criteria
        ns = [r["n"] for r in self.results]

        def norm01(vals):
            v = np.array(vals, dtype=float)
            return (v - v.min()) / (v.max() - v.min() + 1e-12)

        ax_crit.plot(ns, norm01([r["ks"]  for r in self.results]),
                     color=VERDE,    linewidth=1.8, marker="o", markersize=5, label="KS")
        ax_crit.plot(ns, norm01([r["aic"] for r in self.results]),
                     color=AMARELO,  linewidth=1.8, marker="s", markersize=5, label="AIC")
        ax_crit.plot(ns, norm01([r["bic"] for r in self.results]),
                     color=VERMELHO, linewidth=1.8, marker="^", markersize=5, label="BIC")
        ax_crit.axvline(self.n_best, color=VERDE, linewidth=1, linestyle="--", alpha=0.5)
        ax_crit.set_xlabel("Number of components", fontsize=10)
        ax_crit.set_ylabel("Score\n(lower better)", fontsize=8)
        ax_crit.set_xticks(ns)
        ax_crit.set_title("Selection criteria", color="#AAAAAA", fontsize=9, pad=6)
        ax_crit.legend(facecolor="#22223A", edgecolor="#444", labelcolor="white",
                       fontsize=8, loc="upper right", ncol=3)

        fig = plt.gcf()
        fig.patch.set_alpha(0)
        plt.savefig("histogram_gmm.png", dpi=150, bbox_inches="tight", facecolor="none", transparent=True)
        plt.show()

    # ── HELPERS ──────────────────────────────────────────────────────────────

    def _gmm_pdf(self, x: np.ndarray) -> np.ndarray:
        """Evaluate the GMM PDF on an array of points."""
        x   = np.asarray(x)
        pdf = np.zeros(len(x))
        for k in range(self.n_best if self.n_best else self.gmm.n_components):
            mu  = self.gmm.means_[k, 0]
            sig = np.sqrt(self.gmm.covariances_[k, 0, 0])
            w   = self.gmm.weights_[k]
            pdf += w * norm.pdf(x, mu, sig)
        return pdf

    def _ks_stat(self, gmm, n, returns) -> float:
        """Compute the KS statistic between empirical CDF and GMM CDF."""
        x_eval  = np.linspace(returns.min() - 1, returns.max() + 1, 1000)
        cdf_gmm = np.zeros(len(x_eval))
        for k in range(n):
            mu  = gmm.means_[k, 0]
            sig = np.sqrt(gmm.covariances_[k, 0, 0])
            w   = gmm.weights_[k]
            cdf_gmm += w * norm.cdf(x_eval, mu, sig)
        cdf_emp = np.array([np.mean(returns <= v) for v in x_eval])
        return float(np.max(np.abs(cdf_emp - cdf_gmm)))


# ── EXAMPLE USAGE ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    import yfinance as yf
    from datetime import datetime, timedelta

    TICKER = "NVDA"
    MONTHS = 6

    end   = datetime.today()
    start = end - timedelta(days=int(MONTHS * 30.5))
    df    = yf.download(TICKER, start=start, end=end, progress=False)
    close = df["Close"].squeeze()
    returns = np.log(close / close.shift(1)).dropna().values * 100

    # fit
    dist = ReturnDistribution(n_min=2, n_max=8)
    dist.fit(returns)

    # plot
    dist.plot(ticker=TICKER, months=MONTHS)

    # sample: 1000 paths of 30 days
    paths = dist.sample(n_days=30, n_paths=1000, seed=42)
    print(f"\n  Path shape   : {paths.shape}")
    print(f"  Sampled mean: {paths.mean():.4f}%")
    print(f"  Sampled std : {paths.std():.4f}%")
