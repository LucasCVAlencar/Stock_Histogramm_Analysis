import datetime
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf


def load_earnings_data(ticker: str, start_date_X: str, days_back: int) -> pd.DataFrame:
    X_dt = pd.to_datetime(start_date_X)
    past_start_dt = X_dt - datetime.timedelta(days=days_back)

    data = yf.download(
        ticker,
        start=past_start_dt.strftime('%Y-%m-%d'),
        end=X_dt.strftime('%Y-%m-%d'),
        interval='1d',
        progress=False,
    )

    if data.empty:
        raise ValueError(
            f"No historical data found for {ticker} between {past_start_dt.strftime('%Y-%m-%d')} and {start_date_X}"
        )

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    if 'Open' not in data.columns or 'Close' not in data.columns:
        raise ValueError("Downloaded data does not contain the required Open and Close columns.")

    data = data.loc[:, ['Open', 'Close']].copy()
    data['Daily Earnings'] = data['Close'] - data['Open']
    data['Daily Return (%)'] = (data['Close'] / data['Open'] - 1) * 100
    return data


def earnings_histogram(
    ticker: str,
    start_date_X: str,
    days_back: int,
    show_plot: bool = True,
    save_path: Optional[str] = None,
) -> pd.DataFrame:
    data = load_earnings_data(ticker, start_date_X, days_back=days_back)

    fig, (ax_time, ax_hist) = plt.subplots(2, 1, figsize=(11, 8), constrained_layout=True)
    ax_time.bar(data.index, data['Daily Return (%)'], color='#4c72b0', alpha=0.85)
    ax_time.set_title(f'Training: {days_back} days of historical data BEFORE {start_date_X}')
    ax_time.set_ylabel('Daily return (%)')
    ax_time.grid(axis='y', alpha=0.25)

    ax_hist.hist(data['Daily Return (%)'], bins=12, color='#55a868', edgecolor='black', alpha=0.9)
    ax_hist.set_title('Return histogram (training data)')
    ax_hist.set_xlabel('Daily return (%)')
    ax_hist.grid(axis='y', alpha=0.25)

    if save_path:
        fig.savefig(save_path, dpi=150)

    if show_plot:
        plt.show()

    plt.close('all')
    return data


def _gaussian_pdf(x: np.ndarray, mean: float, var: float) -> np.ndarray:
    return np.exp(-0.5 * ((x - mean) ** 2) / var) / np.sqrt(2 * np.pi * var)


def _compute_ks_distance(x: np.ndarray, x_plot: np.ndarray, mixture_curve: np.ndarray) -> float:
    sorted_x = np.sort(x)
    empirical_cdf = np.arange(1, x.shape[0] + 1) / x.shape[0]
    mixture_cdf_interp = np.interp(sorted_x, x_plot, np.cumsum(mixture_curve) * (x_plot[1] - x_plot[0]))
    return float(np.max(np.abs(empirical_cdf - mixture_cdf_interp)))


def _earnings_gmm_em_single(
    ticker: str,
    start_date_X: str,
    days_back: int,
    n_components: int,
    init_means: Optional[tuple[float, ...]] = None,
    init_std: float = 1.0,
    init_weights: Optional[tuple[float, ...]] = None,
    max_iter: int = 100,
    tol: float = 1e-6,
    show_plot: bool = True,
    save_path: Optional[str] = None,
) -> tuple[pd.DataFrame, dict]:
    data = load_earnings_data(ticker, start_date_X, days_back=days_back)
    x = data['Daily Return (%)'].to_numpy()
    n = x.shape[0]

    if init_means is None:
        means = np.arange(n_components, dtype=float) - (n_components - 1) / 2
    else:
        means = np.array(init_means, dtype=float)
        n_components = len(means)

    num_components = len(means)
    variances = np.full(num_components, init_std * init_std, dtype=float)
    weights = (
        np.full(num_components, 1.0 / num_components)
        if init_weights is None
        else np.array(init_weights, dtype=float)
    )

    weights = weights / weights.sum()
    prev_ll = None

    for iteration in range(1, max_iter + 1):
        pdfs = np.stack(
            [weights[k] * _gaussian_pdf(x, means[k], variances[k]) for k in range(num_components)],
            axis=1,
        )
        denom = pdfs.sum(axis=1, keepdims=True)
        denom = np.maximum(denom, 1e-12)

        gamma = pdfs / denom
        Nk = gamma.sum(axis=0)

        weights = Nk / n
        means = (gamma * x[:, None]).sum(axis=0) / Nk
        variances = (gamma * (x[:, None] - means) ** 2).sum(axis=0) / Nk
        variances = np.maximum(variances, 1e-6)

        log_likelihood = np.log(denom).sum()
        if prev_ll is not None and abs(log_likelihood - prev_ll) < tol:
            break
        prev_ll = log_likelihood

    fitted = {
        'weights': weights,
        'means': means,
        'variances': variances,
        'log_likelihood': log_likelihood,
        'iterations': iteration,
        'initial_means': np.array(init_means, dtype=float) if init_means is not None else None,
        'initial_std': init_std,
        'n_components': num_components,
    }

    x_plot = np.linspace(x.min() - 1, x.max() + 1, 400)
    mixture_curve = np.zeros_like(x_plot)
    for k in range(num_components):
        mixture_curve += weights[k] * _gaussian_pdf(x_plot, means[k], variances[k])

    D = _compute_ks_distance(x, x_plot, mixture_curve)
    fitted['D'] = D

    if show_plot:
        fig, (ax_counts, ax_cdf) = plt.subplots(2, 1, figsize=(11, 10), constrained_layout=True)
        counts, bins, patches = ax_counts.hist(x, bins=12, color='#55a868', edgecolor='black', alpha=0.6)
        ax_counts.set_title(f'EM GMM for {ticker.upper()} based on past training data before X')

        ax_density = ax_counts.twinx()
        for k in range(num_components):
            ax_density.plot(x_plot, weights[k] * _gaussian_pdf(x_plot, means[k], variances[k]), linewidth=2.2)
        ax_density.plot(x_plot, mixture_curve, color='black', linewidth=2.5, label='Total mixture')

        sorted_x = np.sort(x)
        empirical_cdf = np.arange(1, n + 1) / n
        mixture_cdf = np.cumsum(mixture_curve) * (x_plot[1] - x_plot[0])

        ax_cdf.step(sorted_x, empirical_cdf, where='post', color='#1b9e77', linewidth=2.0)
        ax_cdf.plot(x_plot, mixture_cdf, color='black', linewidth=2.5)

        ax_cdf.set_title('Empirical CDF vs Mixture CDF')
        ax_cdf.set_xlabel('Daily return (%)')
        ax_cdf.set_ylabel('Cumulative probability')

        if save_path:
            fig.savefig(save_path, dpi=150)
        plt.show()
    else:
        fitted.update({
            'x_plot': x_plot,
            'mixture_density': mixture_curve,
            'mixture_cdf': np.cumsum(mixture_curve) * (x_plot[1] - x_plot[0]),
            'empirical_cdf': np.arange(1, n + 1) / n,
            'x_sorted': np.sort(x),
            'counts': None,
            'bins': None,
        })

    plt.close('all')
    return data, fitted


def earnings_gmm_em(
    ticker: str,
    start_date_X: str,
    days_back: int,
    n_components: int = 5,
    n_components_range: Optional[tuple[int, int]] = None,
    init_means: Optional[tuple[float, ...]] = None,
    init_std: float = 1.0,
    init_weights: Optional[tuple[float, ...]] = None,
    max_iter: int = 100,
    tol: float = 1e-6,
    show_plot: bool = True,
    save_path: Optional[str] = None,
) -> tuple[pd.DataFrame, dict]:
    if n_components_range is not None:
        best_fit = None
        best_D = float('inf')
        for k in range(n_components_range[0], n_components_range[1] + 1):
            _, candidate = _earnings_gmm_em_single(
                ticker,
                start_date_X,
                days_back,
                k,
                init_means,
                init_std,
                init_weights,
                max_iter,
                tol,
                show_plot=False,
                save_path=None,
            )
            if candidate['D'] < best_D:
                best_D = candidate['D']
                best_fit = (k, candidate)

        selected_n = best_fit[0]
        data, fitted = _earnings_gmm_em_single(
            ticker,
            start_date_X,
            days_back,
            selected_n,
            init_means,
            init_std,
            init_weights,
            max_iter,
            tol,
            show_plot=show_plot,
            save_path=save_path,
        )
        fitted['selected_n_components'] = selected_n
        fitted['best_D'] = best_D
        return data, fitted

    return _earnings_gmm_em_single(
        ticker,
        start_date_X,
        days_back,
        n_components,
        init_means,
        init_std,
        init_weights,
        max_iter,
        tol,
        show_plot,
        save_path,
    )
