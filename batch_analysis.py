from pathlib import Path
import sys
from typing import Optional

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from historical_data import earnings_histogram, earnings_gmm_em

TICKERS = [
    'AAPL',
    'MSFT',
    'GOOGL',
    'PUM.DE',
    'NVDA',
    'TSLA',
    '2KQ.MU',
]


def run_ticker_analysis(
    ticker: str,
    start_date: str,
    days: int = 30,
    n_components: int = 5,
    init_std: float = 1.0,
    show_plot: bool = False,
    save_path: Optional[str] = None,
) -> pd.DataFrame:
    print(f'\n===== {ticker} =====')

    df = earnings_histogram(
        ticker,
        start_date,
        days_back=days,
        show_plot=show_plot,
        save_path=save_path,
    )

    if df.empty:
        print(f'⚠️  No historical data for {ticker}. Skipping...')
        return pd.DataFrame()

    _, params = earnings_gmm_em(
        ticker,
        start_date,
        days_back=days,
        n_components_range=(2, 6),
        init_std=init_std,
        show_plot=show_plot,
        save_path=save_path,
    )

    print('Selected n_components:', params.get('selected_n_components', params.get('n_components')))
    print('EM iterations:', params['iterations'])
    print('D statistic:', params.get('D', params.get('best_D')))
    print('Weights:', params['weights'])
    print('Means:', params['means'])
    print('Variances:', params['variances'])

    return df


if __name__ == '__main__':
    start_date = '2026-03-30'
    days = 30
    n_components = 5
    init_std = 1.0
    show_plot = True
    save_path = None

    for ticker in TICKERS:
        try:
            run_ticker_analysis(
                ticker,
                start_date=start_date,
                days=days,
                n_components=n_components,
                init_std=init_std,
                show_plot=show_plot,
                save_path=save_path,
            )
        except Exception as exc:
            print(f'❌ Failed to process {ticker}: {exc}')
