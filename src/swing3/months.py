"""Calendar helpers. Every model file and the ERA5 SST file is monthly from January 1979."""

import numpy as np
import pandas as pd

from swing3.config import FIRST_YEAR, SEASON_MONTHS


def monthly_dates(n_months: int) -> pd.DatetimeIndex:
    """Month-start dates of a monthly series of length n_months starting January 1979."""
    return pd.date_range(f"{FIRST_YEAR}-01-01", periods=n_months, freq="MS")


def season_positions(n_months: int) -> np.ndarray:
    """Positions of the January-April months in a monthly series starting January 1979."""
    return np.where(monthly_dates(n_months).month.isin(SEASON_MONTHS))[0]
