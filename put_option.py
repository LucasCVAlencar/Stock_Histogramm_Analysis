import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
from datetime import date


class PutOption:
    """
    American put priced with the Barone-Adesi Whaley (BAW) model.
    Supports Bezugsverhältnis (fraction of a share per warrant).

    Parameters
    ----------
    S         : current share price
    K         : strike price (Basispreis)
    expiry    : expiration date
    r         : annual risk-free rate (decimal)
    P_market  : market price of the warrant (midpoint bid/ask)
    bezug     : Bezugsverhältnis (e.g. 0.10 → 1 warrant = 0.10 shares)
    """

    def __init__(
        self,
        S: float,
        K: float,
        expiry: date,
        r: float,
        P_market: float,
        bezug: float = 1.0,
    ):
        self.S        = S
        self.K        = K
        self.expiry   = expiry
        self.r        = r
        self.P_market = P_market
        self.bezug    = bezug

        # T in years (calendar days / 365)
        self.T0 = (expiry - date.today()).days / 365.0

        # market price adjusted to a full share equivalent
        self._adjusted_price = P_market / bezug

        # extract implied volatility via inverse BAW
        self.iv = self._extract_iv()

        print(f"\n{'='*45}")
        print(f"  PutOption — strike {self.K:.2f}  |  BAW")
        print(f"  S={self.S}  T={self.T0:.4f}a ({int(self.T0*365)}d)  r={self.r*100:.2f}%")
        print(f"  Bezugsverhältnis : {self.bezug}")
        print(f"  Market price (warrant): {self.P_market:.4f}")
        print(f"  Adjusted price (1 share): {self._adjusted_price:.4f}")
        print(f"  Implied IV (our model): {self.iv*100:.4f}%")
        print(f"{'='*45}\n")

    # ── BLACK-SCHOLES (base) ─────────────────────────────────────────────────

    def _bs_put(self, S: float, T: float, iv: float) -> float:
        """European BS put price — the BAW base model."""
        if T <= 0:
            return max(self.K - S, 0.0)
        d1 = (np.log(S / self.K) + (self.r + 0.5 * iv**2) * T) / (iv * np.sqrt(T))
        d2 = d1 - iv * np.sqrt(T)
        return self.K * np.exp(-self.r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

    # ── BARONE-ADESI WHALEY ──────────────────────────────────────────────────

    def _baw_put(self, S: float, T: float, iv: float) -> float:
        """
        American pricing using Barone-Adesi Whaley.
        Returns value for one full share equivalent (without bezug).
        """
        if T <= 0:
            return max(self.K - S, 0.0)

        intrinsic = max(self.K - S, 0.0)
        r, K      = self.r, self.K

        # q2 parameter (negative for put)
        M  = 2 * r / iv**2
        q2 = (-(M - 1) - np.sqrt((M - 1)**2 + 4 * M / (1 - np.exp(-r * T)))) / 2

        # critical price S* solved via Brent
        def equation(Sstar):
            p_bs = self._bs_put(Sstar, T, iv)
            d1   = (np.log(Sstar / K) + (r + 0.5 * iv**2) * T) / (iv * np.sqrt(T))
            return (K - Sstar) - (p_bs - (1 + 1 / q2) * Sstar * (-norm.cdf(-d1)))

        try:
            Sstar = brentq(equation, 1e-4, K * 0.9999, xtol=1e-6, maxiter=500)
        except ValueError:
            # fallback: no critical solution found, use BS + intrinsic value
            return max(self._bs_put(S, T, iv), intrinsic)

        # coeficiente A2
        d1_star = (np.log(Sstar / K) + (r + 0.5 * iv**2) * T) / (iv * np.sqrt(T))
        A2 = -(Sstar / q2) * (1 - (-norm.cdf(-d1_star)))

        # valor final
        if S <= Sstar:
            return intrinsic
        else:
            eep = A2 * (S / Sstar) ** q2
            return self._bs_put(S, T, iv) + eep

    # ── IMPLIED VOLATILITY ──────────────────────────────────────────────────

    def _extract_iv(self) -> float:
        """
        Inverse BS via Brent for the BAW model.
        Finds IV such that BAW(IV) * bezug = P_market.
        """
        target = self._adjusted_price

        def objective(iv):
            return self._baw_put(self.S, self.T0, iv) - target

        try:
            iv = brentq(objective, 1e-4, 10.0, xtol=1e-8, maxiter=500)
        except ValueError as e:
            # useful diagnostic
            p_low  = self._baw_put(self.S, self.T0, 1e-4)
            p_high = self._baw_put(self.S, self.T0, 10.0)
            raise ValueError(
                f"IV does not converge. Target={target:.4f} | "
                f"BAW(iv=0.01%)={p_low:.4f} | BAW(iv=1000%)={p_high:.4f}\n"
                f"Check whether the put is OTM or slightly ITM. Deep ITM may not converge."
            ) from e
        return iv

    # ── PRICING ──────────────────────────────────────────────────────────────

    def price(self, S: float, T: float) -> float:
        """
        Theoretical warrant price for a given simulation day.
        S : share price on that day
        T : time remaining to expiration in years
        Returns price adjusted by the Bezugsverhältnis.
        """
        return self._baw_put(S, T, self.iv) * self.bezug

    # ── GREEKS (via BS — standard local approximation) ──────────────────────

    def greeks(self, S: float, T: float) -> dict:
        """
        Greeks computed via BS as a local approximation.
        Delta/Gamma: per share.
        Vega: per 1% change in IV.
        Theta: per calendar day.
        """
        if T <= 0:
            return {"delta": -1.0 if S < self.K else 0.0,
                    "gamma": 0.0, "vega": 0.0, "theta": 0.0}

        iv, r, K = self.iv, self.r, self.K
        d1 = (np.log(S / K) + (r + 0.5 * iv**2) * T) / (iv * np.sqrt(T))
        d2 = d1 - iv * np.sqrt(T)

        delta = -norm.cdf(-d1)
        gamma = norm.pdf(d1) / (S * iv * np.sqrt(T))
        vega  = S * norm.pdf(d1) * np.sqrt(T) / 100
        theta = (
            -(S * norm.pdf(d1) * iv) / (2 * np.sqrt(T))
            - r * K * np.exp(-r * T) * norm.cdf(-d2)
        ) / 365

        return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta}

    # ── SUMMARY ──────────────────────────────────────────────────────────────

    def summary(self, S: float = None, T: float = None):
        S = S if S is not None else self.S
        T = T if T is not None else self.T0
        g = self.greeks(S, T)
        p = self.price(S, T)
        print(f"  Warrant price : {p:.4f}")
        print(f"  Delta         : {g['delta']:.4f}")
        print(f"  Gamma         : {g['gamma']:.6f}")
        print(f"  Vega (per 1%) : {g['vega']:.4f}")
        print(f"  Theta (day)   : {g['theta']:.4f}")


# ── TEST ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # JU29L7 — NVDA OTM put, JPMorgan, exp 21.08.2026
    put = PutOption(
        S         = 199.00,
        K         = 176.00,
        expiry    = date(2026, 8, 21),
        r         = 0.005,
        P_market  = (0.32 + 0.33) / 2,
        bezug     = 0.10,
    )

    print("  Current greeks:")
    put.summary()

    # check: theoretical price vs market price
    p_teo = put.price(put.S, put.T0)
    print(f"\n  Round-trip check:")
    print(f"  Market price : {put.P_market:.4f}")
    print(f"  Theoretical  : {p_teo:.4f}")
    print(f"  Error        : {abs(p_teo - put.P_market):.6f}")

    # IV comparison
    print(f"\n  Our IV      : {put.iv*100:.4f}%")
    print(f"  Their IV    : 39.46%")
    print(f"  Diff        : {abs(put.iv*100 - 39.46):.4f}pp")
