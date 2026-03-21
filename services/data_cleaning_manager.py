import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

class DataCleaner:
    """
    Step 1.5: Anomaly Detection
    
    Uses Isolation Forest to detect and flag one-time outliers in transaction data
    (e.g., weddings, car purchases) so they don't skew the baseline expense analysis.
    """
    
    def __init__(self, contamination=0.05):
        """
        Args:
            contamination (float): The expected proportion of outliers in the dataset.
                                   0.05 means we expect ~5% of transactions to be anomalies.
        """
        self.model = IsolationForest(contamination=contamination, random_state=42)
        self.scaler = StandardScaler()

    def detect_anomalies(self, transactions_df: pd.DataFrame) -> dict:
        """
        Detects anomalies in the expense data.
        
        Args:
            transactions_df (pd.DataFrame): Raw transactions.
            
        Returns:
            dict: {
                'cleaned_df': DataFrame with outliers flagged (column 'is_anomaly'),
                'num_anomalies': int,
                'total_anomaly_amount': float,
                'anomaly_indices': List[int]
            }
        """
        df = transactions_df.copy()
        
        if df.empty:
             df['is_anomaly'] = False
             return {
                'cleaned_df': df,
                'num_anomalies': 0,
                'total_anomaly_amount': 0.0,
                'anomaly_indices': []
            }

        # We only look for anomalies in Expenses
        expense_mask = df['type'].str.lower() == 'expense'
        expenses = df[expense_mask].copy()
        
        if len(expenses) < 10:
            # Not enough data for reliable anomaly detection
            df['is_anomaly'] = False
            return {
                'cleaned_df': df,
                'num_anomalies': 0,
                'total_anomaly_amount': 0.0,
                'anomaly_indices': []
            }
            
        # Prepare features: Amount is the primary driver for "financial anomalies"
        X = expenses[['amount']].abs().values
        
        # Fit model
        # Isolation Forest works by isolating observations. 
        # Outliers are easier to isolate (fewer splits needed).
        self.model.fit(X)
        
        # Predict: 1 for inliers, -1 for outliers
        preds = self.model.predict(X)
        
        # Map back to original indices
        expenses['anomaly_score'] = preds
        expenses['is_anomaly'] = expenses['anomaly_score'] == -1
        
        # Merge back into main DF (default False for Income)
        df['is_anomaly'] = False
        df.loc[expenses.index, 'is_anomaly'] = expenses['is_anomaly']
        
        # Calculate stats
        anomalies = df[df['is_anomaly'] == True]
        
        return {
            'cleaned_df': df,
            'num_anomalies': len(anomalies),
            'total_anomaly_amount': anomalies['amount'].abs().sum(),
            'anomaly_indices': anomalies.index.tolist()
        }

    @staticmethod
    def get_clean_baseline_data(df_with_flags: pd.DataFrame) -> pd.DataFrame:
        """
        Helper to return a dataframe with anomalies REMOVED for calculation purposes.
        """
        if 'is_anomaly' not in df_with_flags.columns:
            return df_with_flags.copy()
        return df_with_flags[df_with_flags['is_anomaly'] == False].copy()
