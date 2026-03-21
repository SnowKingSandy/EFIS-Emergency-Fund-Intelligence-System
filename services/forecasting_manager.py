import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from typing import List
import warnings

# Suppress statsmodels warnings for cleaner logs
warnings.filterwarnings("ignore")

class ExpenseForecaster:
    """
    Handles time-series forecasting for monthly expenses using SARIMAX.
    Falls back to Holt-Winters or Simple Moving Average if data is insufficient.
    """

    def __init__(self):
        pass

    def forecast_expenses(self, transactions_df: pd.DataFrame, months_to_predict: int = 60) -> dict:
        """
        Predicts future monthly expenses.

        Args:
            transactions_df (pd.DataFrame): Must contain 'date', 'amount', 'type', and 'is_essential'.
            months_to_predict (int): Number of future months to forecast.

        Returns:
            dict: {
                'essential_forecast': List[float],
                'total_forecast': List[float],
                'method_used': str (e.g., 'SARIMAX', 'Holt-Winters', 'Average')
            }
        """
        # 1. Prepare Data
        # Filter for expenses
        df = transactions_df[transactions_df['type'].str.lower() == 'expense'].copy()
        df['amount'] = df['amount'].abs()
        
        # Ensure date is datetime
        df['date'] = pd.to_datetime(df['date'])
        
        # Group by Month start (MS)
        monthly_series = df.groupby(pd.Grouper(key='date', freq='MS'))['amount'].sum()
        
        # Handle Essential Expenses specifically
        # Check if 'is_essential' exists (it might be boolean or string)
        if 'is_essential' in df.columns:
            essential_df = df[df['is_essential'] == True]
            monthly_essential = essential_df.groupby(pd.Grouper(key='date', freq='MS'))['amount'].sum()
        else:
            monthly_essential = pd.Series(dtype=float)
        
        # Fill missing months with 0
        monthly_series = monthly_series.asfreq('MS').fillna(0)
        monthly_essential = monthly_essential.asfreq('MS').fillna(0)
        
        # Check Data Length
        n_months = len(monthly_series)
        
        # 2. Forecasting Logic
        
        # Strategy:
        # If N >= 24 months: Try SARIMAX (Seasonal)
        # If N >= 6 months: Try Holt-Winters (Trend but maybe no Seasonality)
        # Else: Simple Moving Average (Baseline)
        
        method = "Average"
        essential_forecast = []
        total_forecast = []
        
        try:
            if n_months >= 24:
                method = "SARIMAX"
                total_forecast = self._run_sarimax(monthly_series, months_to_predict)
                essential_forecast = self._run_sarimax(monthly_essential, months_to_predict)
                
            elif n_months >= 6:
                method = "Holt-Winters"
                total_forecast = self._run_holt_winters(monthly_series, months_to_predict)
                essential_forecast = self._run_holt_winters(monthly_essential, months_to_predict)
                
            else:
                method = "Average"
                total_forecast = self._run_average(monthly_series, months_to_predict)
                essential_forecast = self._run_average(monthly_essential, months_to_predict)
                
        except Exception as e:
            print(f"Forecasting Error ({method}): {e}. Falling back to Average.")
            method = "Average (Fallback)"
            total_forecast = self._run_average(monthly_series, months_to_predict)
            essential_forecast = self._run_average(monthly_essential, months_to_predict)

        return {
            'essential_forecast': essential_forecast,
            'total_forecast': total_forecast,
            'method_used': method,
            'historical_dates': monthly_series.index.strftime('%Y-%m-%d').tolist(),
            'historical_values': monthly_series.values.tolist()
        }

    def _run_sarimax(self, series: pd.Series, steps: int) -> List[float]:
        # SARIMAX(1, 1, 1) x (1, 1, 1, 12) is a standard starting point for monthly financial data
        # It handles Trend (Integrated d=1) and Seasonality (s=12)
        
        if len(series) == 0:
            return [0.0] * steps

        # Handle zeros to avoid math errors (replace 0 with small epsilon)
        series = series.replace(0, 0.01)
        
        try:
            model = SARIMAX(series, 
                            order=(1, 1, 1), 
                            seasonal_order=(1, 1, 1, 12),
                            enforce_stationarity=False,
                            enforce_invertibility=False)
            
            model_fit = model.fit(disp=False)
            forecast = model_fit.forecast(steps=steps)
            return forecast.tolist()
        except:
            # Fallback to simpler order if complex one fails
            try:
                model = SARIMAX(series, order=(1, 1, 0))
                model_fit = model.fit(disp=False)
                return model_fit.forecast(steps=steps).tolist()
            except:
                 return self._run_average(series, steps)

    def _run_holt_winters(self, series: pd.Series, steps: int) -> List[float]:
        if len(series) == 0:
            return [0.0] * steps

        # Exponential Smoothing handles trend well for shorter datasets
        series = series.replace(0, 0.01)
        try:
            model = ExponentialSmoothing(series, trend="add", seasonal=None)
            model_fit = model.fit()
            return model_fit.forecast(steps).tolist()
        except:
             return self._run_average(series, steps)

    def _run_average(self, series: pd.Series, steps: int) -> List[float]:
        if len(series) == 0:
            return [0.0] * steps

        # Simple mean of the last 12 months (or all if < 12)
        # This is more robust than "all time average" for trends
        last_n = min(len(series), 12)
        avg = series.tail(last_n).mean()
        return [float(avg)] * steps
