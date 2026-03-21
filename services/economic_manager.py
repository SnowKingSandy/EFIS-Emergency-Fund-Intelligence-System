from dataclasses import dataclass
import pandas as pd

@dataclass
class EconomicContext:
    """
    Step 4: Economic Context Modeling
    
    Encapsulates economic conditions that affect the simulation.
    """
    inflation_rate_annual: float = 6.0  # Percentage (e.g., 6.0 for 6%)
    risk_free_yield_rate_annual: float = 0.0 # Interest earned on savings (e.g., 4.0%)
    debt_interest_rate_annual: float = 20.0 # New: Interest rate on debt when funds run out (e.g. Credit Card 24%)
    market_status: str = "Normal"       # Normal, Recession, Boom
    
    # Market Impact Factors (Percentage change in asset value)
    # Recession: Stocks/MFs drop. Boom: They rise (though for safety sim, we usually ignore boom).
    MARKET_IMPACTS = {
        "Normal": 0.0,
        "Recession": -0.20, # 20% drop in volatile assets
        "Boom": 0.10        # 10% gain
    }
    
    # Volatile Asset Types affected by market conditions
    VOLATILE_ASSETS = {'stock', 'mutual_fund', 'crypto', 'equity'}

    @property
    def monthly_inflation_multiplier(self) -> float:
        """Converts annual inflation percentage to a monthly multiplier (e.g., 1.0048)."""
        return (1 + self.inflation_rate_annual / 100) ** (1/12)

    @property
    def monthly_yield_multiplier(self) -> float:
        """Converts annual risk-free yield to a monthly multiplier."""
        return (1 + self.risk_free_yield_rate_annual / 100) ** (1/12)

    @property
    def monthly_debt_multiplier(self) -> float:
        """New: Converts annual debt interest rate to a monthly multiplier."""
        return (1 + self.debt_interest_rate_annual / 100) ** (1/12)

    def apply_market_shock(self, assets_df: pd.DataFrame) -> pd.DataFrame:
        """
        Adjusts asset values based on the market status.
        Essential for simulating 'Job Loss + Market Crash' double whammy.
        """
        df = assets_df.copy()
        impact = self.MARKET_IMPACTS.get(self.market_status, 0.0)
        
        if impact == 0.0:
            return df
            
        def adjust_value(row):
            # Check if asset type is volatile
            # Normalize key
            key = str(row.get('asset_type', '')).lower().strip()
            # Singularize
            if key.endswith('s'): key = key[:-1]
            
            if key in self.VOLATILE_ASSETS:
                return float(row['value']) * (1 + impact)
            return float(row['value'])

        df['value'] = df.apply(adjust_value, axis=1)
        
        # Recalculate derived columns (liquid value will automatically adjust because 'value' changed)
        # However, weight remains the same.
        if 'weight' in df.columns:
             df['liquid_value'] = df['value'] * df['weight']
             df['illiquid_value'] = df['value'] - df['liquid_value']
             
        return df
