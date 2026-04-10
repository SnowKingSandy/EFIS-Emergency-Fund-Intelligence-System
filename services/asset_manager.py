import pandas as pd

class AssetManager:
    """
    Step 3: Asset Liquidity Modeling (Rule-Based)
    
    Centralizes the logic for determining usable emergency funds based on asset liquidity.
    """
    
    # Fallback for unknown assets
    DEFAULT_UNKNOWN_WEIGHT = 0.5

    @staticmethod
    def calculate_liquidity(assets_df: pd.DataFrame, custom_weights: dict = None) -> pd.DataFrame:
        """
        Calculates the effective liquid value for each asset.
        
        Args:
            assets_df (pd.DataFrame): Must contain 'asset_type', 'value', and optionally 'weight'.
            custom_weights (dict, optional): Overrides for weights (user profile weights).
            
        Returns:
            pd.DataFrame: Input dataframe with added columns:
                          - 'asset_type_normalized'
                          - 'weight'
                          - 'effective_liquid_value'
                          - 'illiquid_value'
        """
        df = assets_df.copy()
        
        # Normalize asset types in the dataframe
        df['asset_type_normalized'] = df['asset_type'].astype(str).str.lower().str.strip()
        
        # Determine weight for each row
        def get_weight(row):
            asset_type = row['asset_type_normalized']
            
            # 1. Check custom weights (user-defined in profile)
            if custom_weights:
                clean_custom = {str(k).lower().strip(): v for k, v in custom_weights.items()}
                if asset_type in clean_custom:
                    return float(clean_custom[asset_type])
                # Try singularized match (stocks -> stock)
                if asset_type.endswith('s') and asset_type[:-1] in clean_custom:
                    return float(clean_custom[asset_type[:-1]])

            # 2. Check if 'weight' was provided in the row (e.g. from DB or upload)
            if 'weight' in row and not pd.isna(row['weight']) and row['weight'] is not None:
                try:
                    return float(row['weight'])
                except (ValueError, TypeError):
                    pass

            # 3. Fallback
            return AssetManager.DEFAULT_UNKNOWN_WEIGHT

        df['weight'] = df.apply(get_weight, axis=1)
        
        # Calculate Values
        df['value'] = pd.to_numeric(df['value'], errors='coerce').fillna(0.0)
        df['effective_liquid_value'] = df['value'] * df['weight']
        df['illiquid_value'] = df['value'] - df['effective_liquid_value']
        
        return df

    @staticmethod
    def get_total_liquid_value(assets_df: pd.DataFrame, custom_weights: dict = None) -> float:
        """Helper to get just the final number."""
        processed_df = AssetManager.calculate_liquidity(assets_df, custom_weights)
        return float(processed_df['effective_liquid_value'].sum())
