import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack

class ExpenseClassifier:
    """
    Step 2: Expense Rigidity Modeling (ML) - NLP Enhanced
    
    Uses Machine Learning (Logistic Regression) on both behavioral features
    (Frequency, Variance) AND text features (TF-IDF of category names)
    to classify expenses as 'Essential' or 'Flexible'.
    """
    def __init__(self):
        self.model = LogisticRegression(random_state=42, max_iter=1000)
        self.scaler = StandardScaler()
        self.vectorizer = TfidfVectorizer(max_features=50, stop_words='english')
        
        # Domain Knowledge (Training Labels)
        # 1 = Essential, 0 = Flexible
        self.training_labels = {
            'rent': 1,
            'food': 1,
            'fuel': 1,
            'utilities': 1,
            'groceries': 1,
            'emi': 1,
            'insurance': 1,
            'medical': 1,
            'school_fees': 1,
            'debt_repayment': 1,
            'books': 0,
            'entertainment': 0,
            'travel': 0,
            'shopping': 0,
            'dining': 0,
            'subscriptions': 0,
            'misc': 0
        }

    def extract_features(self, transactions_df: pd.DataFrame) -> pd.DataFrame:
        """
        Feature Engineering:
        Converts raw transactions into category-level features.
        """
        df = transactions_df[transactions_df['type'].str.lower() == 'expense'].copy()
        df['category_normalized'] = df['category'].str.lower().str.strip()
        df['amount'] = df['amount'].abs()
        
        # Group by category to extract behavioral stats
        grouped = df.groupby('category_normalized')['amount'].agg(
            count='count',
            mean_amount='mean',
            std_amount='std',
            total_amount='sum'
        ).reset_index()
        
        grouped['std_amount'] = grouped['std_amount'].fillna(0)
        
        # Feature 1: Coefficient of Variation (Volatility)
        grouped['cv'] = grouped['std_amount'] / grouped['mean_amount']
        grouped['cv'] = grouped['cv'].fillna(0)

        # Feature 2: Frequency per month
        if not df.empty:
            date_range_days = (pd.to_datetime(df['date']).max() - pd.to_datetime(df['date']).min()).days
        else:
            date_range_days = 0
            
        if date_range_days < 30: date_range_days = 30
        months = date_range_days / 30.0
        grouped['freq_per_month'] = grouped['count'] / months
        
        return grouped

    def train_and_predict(self, transactions_df: pd.DataFrame) -> pd.DataFrame:
        """
        Trains the hybrid model (NLP + Behavior) and predicts Rigidity Scores.
        """
        if transactions_df.empty:
             return pd.DataFrame(columns=['category_normalized', 'rigidity_score', 'is_essential', 'mean_amount', 'freq_per_month', 'cv'])

        features_df = self.extract_features(transactions_df)
        
        if features_df.empty:
            return pd.DataFrame(columns=['category_normalized', 'rigidity_score', 'is_essential', 'mean_amount', 'freq_per_month', 'cv'])

        # Map known labels
        features_df['label'] = features_df['category_normalized'].map(self.training_labels)
        
        # Split into Train (Known) and Predict (All)
        train_df = features_df.dropna(subset=['label'])
        
        # Fallback if insufficient data
        unique_labels = train_df['label'].unique()
        if len(train_df) < 2 or len(unique_labels) < 2:
            # print("Not enough labeled data for hybrid ML. Using fallback.")
            features_df['rigidity_score'] = features_df['category_normalized'].map(self.training_labels).fillna(0.5)
            features_df['is_essential'] = features_df['rigidity_score'] > 0.5
            return features_df[['category_normalized', 'rigidity_score', 'is_essential', 'mean_amount', 'freq_per_month', 'cv']]
            
        # --- Prepare Features ---
        
        # 1. Numerical Features
        num_cols = ['mean_amount', 'freq_per_month', 'cv']
        X_num_train = self.scaler.fit_transform(train_df[num_cols])
        X_num_all = self.scaler.transform(features_df[num_cols])
        
        # 2. Text Features (TF-IDF)
        # We use the category name itself as the text document
        text_train = train_df['category_normalized'].tolist()
        text_all = features_df['category_normalized'].tolist()
        
        X_text_train = self.vectorizer.fit_transform(text_train)
        X_text_all = self.vectorizer.transform(text_all)
        
        # 3. Combine Features (Stack columns)
        X_train_combined = hstack([X_num_train, X_text_train])
        X_all_combined = hstack([X_num_all, X_text_all])
        
        y_train = train_df['label']
        
        # --- Train & Predict ---
        self.model.fit(X_train_combined, y_train)
        
        # Predict probabilities for ALL categories
        probs = self.model.predict_proba(X_all_combined)[:, 1]
        
        features_df['rigidity_score'] = probs
        features_df['is_essential'] = features_df['rigidity_score'] >= 0.5
        
        return features_df[['category_normalized', 'rigidity_score', 'is_essential', 'mean_amount', 'freq_per_month', 'cv']]
