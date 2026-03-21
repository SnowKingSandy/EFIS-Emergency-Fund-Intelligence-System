import pandas as pd

class AssetManager:
    """
    Step 3: Asset Liquidity Modeling (Rule-Based)
    
    Centralizes the logic for determining usable emergency funds based on asset liquidity.
    """
    
    # Centralized Default Weights
    DEFAULT_LIQUIDITY_WEIGHTS = {
        "cash": 1.0,
        "savings": 1.0,
        "fd": 0.8,
        "mutual_fund": 0.7,
        "stock": 0.7,
        "real_estate": 0.2,
        "gold": 0.6,
        "crypto": 0.4
    }
    
    # Fallback for unknown assets
    DEFAULT_UNKNOWN_WEIGHT = 0.5

    @staticmethod
    def calculate_liquidity(assets_df: pd.DataFrame, custom_weights: dict = None) -> pd.DataFrame:
        """
        Calculates the effective liquid value for each asset.
        
        Args:
            assets_df (pd.DataFrame): Must contain 'asset_type' and 'value'.
            custom_weights (dict, optional): Overrides for default weights.
            
        Returns:
            pd.DataFrame: Input dataframe with added columns:
                          - 'asset_type_normalized'
                          - 'weight'
                          - 'effective_liquid_value'
                          - 'illiquid_value'
        """
        df = assets_df.copy()
        
        # Merge defaults with custom weights if provided
        weights = AssetManager.DEFAULT_LIQUIDITY_WEIGHTS.copy()
        if custom_weights:
            # Normalize custom keys to match defaults
            clean_custom = {k.lower().strip(): v for k, v in custom_weights.items()}
            weights.update(clean_custom)
            
        # Normalize asset types in the dataframe
        df['asset_type_normalized'] = df['asset_type'].str.lower().str.strip()
        
        # Map weights
        # We try exact match, then singularized match (stocks -> stock)
        def get_weight(asset_type):
            if asset_type in weights:
                return weights[asset_type]
            # Try removing 's' (simple singularization)
            if asset_type.endswith('s') and asset_type[:-1] in weights:
                return weights[asset_type[:-1]]
            return AssetManager.DEFAULT_UNKNOWN_WEIGHT

        df['weight'] = df['asset_type_normalized'].apply(get_weight)
        
        # Calculate Values
        df['effective_liquid_value'] = df['value'] * df['weight']
        df['illiquid_value'] = df['value'] - df['effective_liquid_value']
        
        return df

    @staticmethod
    def get_total_liquid_value(assets_df: pd.DataFrame, custom_weights: dict = None) -> float:
        """Helper to get just the final number."""
        processed_df = AssetManager.calculate_liquidity(assets_df, custom_weights)
        return processed_df['effective_liquid_value'].sum()
