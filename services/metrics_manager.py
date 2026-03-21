class MetricsManager:
    """
    Step 8: Metrics and Insights
    
    Centralizes logic for calculating high-level financial health scores 
    and generating actionable advice.
    """

    @staticmethod
    def calculate_sufficiency_score(survival_months: float, target_months: int = 6) -> float:
        """
        Calculates a 0-100 score based on how many months the user can survive
        vs. their target (default 6 months).
        """
        if target_months <= 0: return 100.0
        
        # Cap at 100 (if you have 12 months for a 6 month goal, it's still just 100% sufficient)
        score = (survival_months / target_months) * 100.0
        return min(score, 100.0)

    @staticmethod
    def calculate_savings_gap(avg_monthly_expense: float, target_months: int, current_liquid_assets: float) -> float:
        """
        Calculates how much more money is needed to fully fund the emergency goal.
        """
        target_amount = avg_monthly_expense * target_months
        gap = target_amount - current_liquid_assets
        return max(0.0, gap) # Gap cannot be negative

    @staticmethod
    def generate_insights(
        rigidity_score: float, 
        liquidity_score: float, 
        survival_months: float,
        is_recovering: bool,
        avg_monthly_income: float, # Added for data reality check
        avg_monthly_total_expense: float # Added for data reality check
    ) -> list:
        """
        Generates a list of textual insights based on financial metrics.
        """
        insights = []

        # 1. Survival Analysis
        if survival_months < 3:
            insights.append("🔴 **Critical Vulnerability:** Your emergency fund covers less than 3 months. Immediate action needed to increase savings.")
        elif survival_months < 6:
            insights.append("🟡 **Moderate Risk:** You have a basic buffer, but extending it to 6+ months is recommended.")
        else:
            insights.append("🟢 **Strong Buffer:** You have a solid survival timeline of over 6 months.")

        # 2. Rigidity Analysis (High rigidity = hard to cut costs)
        if rigidity_score > 75:
            insights.append("⚠️ **High Expense Rigidity:** Over 75% of your spending is 'Essential'. This makes it hard to adapt during a crisis. Consider reducing fixed costs (rent, EMI).")
        elif rigidity_score < 40:
            insights.append("✅ **Flexible Spending:** You have low fixed costs, which gives you great adaptability in an emergency.")

        # 3. Liquidity Analysis
        if liquidity_score < 30:
            insights.append("⚠️ **Asset Illiquidity:** Most of your wealth is locked in illiquid assets (Real Estate/Gold). Consider moving some funds to Savings/FDs for quicker access.")
        
        # 4. Recovery Trajectory
        if not is_recovering and survival_months > 12:
            insights.append("📉 **Slow Bleed:** You survive for a long time, but your wealth is slowly draining. Ensure your long-term income strategy covers inflation.")

        # 5. Data Reality Check (New Insight)
        # This checks for scenarios where survival is very high but expenses seem unrealistically low.
        # Thresholds are illustrative and can be fine-tuned based on expected currency/data scale.
        SUSPICIOUSLY_LOW_EXPENSE_THRESHOLD = 5000 # e.g., 5000 INR/USD per month
        HIGH_SURVIVAL_MONTHS_THRESHOLD = 24 # More than 2 years of survival

        if survival_months >= HIGH_SURVIVAL_MONTHS_THRESHOLD and avg_monthly_total_expense < SUSPICIOUSLY_LOW_EXPENSE_THRESHOLD:
            insights.append(f"🧐 **Data Reality Check:** Your projected survival is very long ({survival_months:.1f} months) but your average monthly expenses ({avg_monthly_total_expense:,.0f}) seem unusually low. Please ensure your transaction data is complete and accurately reflects all your monthly spending. Incomplete expense data can lead to over-optimistic survival estimates.")
        elif survival_months >= HIGH_SURVIVAL_MONTHS_THRESHOLD and avg_monthly_total_expense < (avg_monthly_income * 0.1): # If expenses are less than 10% of income for long survival
             insights.append(f"🧐 **Data Reality Check:** Your projected survival is very long ({survival_months:.1f} months) and your average monthly expenses ({avg_monthly_total_expense:,.0f}) are a very small fraction of your income. Please ensure your transaction data is complete and accurately reflects all your monthly spending. Incomplete expense data can lead to over-optimistic survival estimates.")


        return insights
