import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import List, Optional
from .economic_manager import EconomicContext
from .scenario_manager import EmergencyScenario
from .ml_manager import ExpenseClassifier
from .forecasting_manager import ExpenseForecaster
from .data_cleaning_manager import DataCleaner
from .asset_manager import AssetManager

@dataclass
class SimulationResult:
    """
    Encapsulates the output of a deterministic simulation.
    """
    survival_months: float
    is_fully_funded: bool # True if assets > 0 at end
    is_recovering: bool   # True if net cashflow is positive at the end
    final_assets: float
    asset_timeline: List[float]
    cashflow_timeline: List[float]
    panic_months: int = 0

@dataclass
class MonteCarloResult:
    """
    Encapsulates the output of the probabilistic simulation.
    """
    prob_survival: float
    median_survival: float
    worst_case_survival: float
    
    # New: Percentile Timelines for visualization
    # Each list is max_months long
    p10_asset_timeline: List[float] # Worst case path
    p50_asset_timeline: List[float] # Median path
    p90_asset_timeline: List[float] # Best case path

@dataclass
class ComprehensivePrediction:
    """
    The master output object containing all analysis.
    """
    # Baseline Data
    total_liquid_assets: float
    avg_monthly_income: float
    avg_monthly_essential_expense: float
    avg_monthly_flexible_expense: float
    avg_monthly_total_expense: float
    rigidity_score: float
    
    # Anomaly Info
    num_anomalies: int
    total_anomaly_amount: float
    
    # Forecasting Info
    forecast_method: str
    essential_forecast_curve: List[float]
    
    # Simulation Results
    deterministic: SimulationResult
    monte_carlo: MonteCarloResult # Updated Type
    
    # Scenario Info
    scenario_cost_estimate: float

def simulate_scenario(
    initial_liquid_assets: float,
    avg_monthly_income: float,
    avg_monthly_essential_expense: float,
    avg_monthly_flexible_expense: float,
    scenario: EmergencyScenario,
    economic_context: EconomicContext,
    max_simulation_months: int = 60,
    forecast_curve: Optional[List[float]] = None
) -> SimulationResult:
    """
    Simulates month-by-month financial survival (Deterministic).
    Implements Dynamic Lifestyle Deflation (Panic Mode).
    """
    current_liquid_assets = initial_liquid_assets
    monthly_liquid_assets_timeline = [initial_liquid_assets]
    monthly_net_cashflow_timeline = []

    survival_months = float('inf')
    panic_months_count = 0
    
    monthly_inflation_factor = economic_context.monthly_inflation_multiplier
    monthly_yield_factor = economic_context.monthly_yield_multiplier
    monthly_debt_factor = economic_context.monthly_debt_multiplier
    
    accumulated_inflation = 1.0

    for month in range(1, max_simulation_months + 1):
        # 1. Apply Interest (Yield or Debt)
        if current_liquid_assets > 0:
            current_liquid_assets *= monthly_yield_factor
        elif current_liquid_assets < 0:
            current_liquid_assets *= monthly_debt_factor

        accumulated_inflation *= monthly_inflation_factor
        
        # 2. Determine Baseline Essential Expense
        if forecast_curve and (month - 1) < len(forecast_curve):
            current_essential_val = forecast_curve[month-1] * accumulated_inflation
        else:
            current_essential_val = avg_monthly_essential_expense * accumulated_inflation

        # 3. Dynamic Lifestyle Deflation (Panic Logic)
        estimated_burn_rate = current_essential_val + avg_monthly_flexible_expense
        runway = current_liquid_assets / estimated_burn_rate if estimated_burn_rate > 0 else 0
        
        current_flexible_val = avg_monthly_flexible_expense * accumulated_inflation
        
        if runway < 3 or current_liquid_assets < 0:
            current_flexible_val *= 0.2
            panic_months_count += 1
        
        # 4. Calculate Income
        current_income = avg_monthly_income
        if scenario.duration_months is None or month <= scenario.duration_months:
            current_income *= scenario.income_impact_factor

        # 5. Calculate Final Expenses
        current_expenses = current_essential_val + current_flexible_val + scenario.recurring_cost_per_month
        if month == scenario.one_time_cost_month:
            current_expenses += scenario.one_time_cost_amount

        # 6. Net Cashflow
        net_cashflow = current_income - current_expenses
        monthly_net_cashflow_timeline.append(net_cashflow)

        # 7. Asset Update
        current_liquid_assets += net_cashflow
        monthly_liquid_assets_timeline.append(current_liquid_assets)

        # 8. Check Survival
        if current_liquid_assets <= 0 and survival_months == float('inf'):
            survival_months = float(month)

    if survival_months == float('inf'):
        survival_months = float(max_simulation_months)
        
    scenario_duration_threshold = scenario.duration_months if scenario.duration_months else max_simulation_months
    survived_shock = survival_months >= scenario_duration_threshold
    positive_cashflow_at_end = monthly_net_cashflow_timeline[-1] > 0 if monthly_net_cashflow_timeline else False
    is_recovering = survived_shock and positive_cashflow_at_end

    return SimulationResult(
        survival_months=survival_months,
        is_fully_funded=(current_liquid_assets > 0),
        is_recovering=is_recovering,
        final_assets=current_liquid_assets,
        asset_timeline=monthly_liquid_assets_timeline,
        cashflow_timeline=monthly_net_cashflow_timeline,
        panic_months=panic_months_count
    )

def simulate_monte_carlo(
    initial_liquid_assets: float,
    avg_monthly_income: float,
    avg_monthly_essential_expense: float,
    scenario: EmergencyScenario,
    economic_context: EconomicContext,
    num_simulations: int = 1000,
    inflation_rate_std: float = 1.5,
    expense_volatility: float = 0.10,
    duration_std_dev: float = 2.0,
    max_simulation_months: int = 60,
    forecast_curve: Optional[List[float]] = None
) -> MonteCarloResult:
    """
    Runs probabilistic simulations. Returns percentiles for visualization.
    """
    survival_months_list = []
    
    # Store timelines for all simulations to calculate percentiles later
    # Dimensions: [num_simulations, max_simulation_months + 1]
    all_asset_timelines = np.zeros((num_simulations, max_simulation_months + 1))

    for i in range(num_simulations):
        current_assets = initial_liquid_assets
        all_asset_timelines[i, 0] = current_assets # Start
        
        monthly_yield_factor = economic_context.monthly_yield_multiplier
        monthly_debt_factor = economic_context.monthly_debt_multiplier

        sim_inflation = np.random.normal(economic_context.inflation_rate_annual, inflation_rate_std)
        monthly_inflation_factor = (1 + sim_inflation / 100) ** (1/12)

        sim_duration = None
        if scenario.duration_months is not None:
            sim_duration = int(np.random.normal(scenario.duration_months, duration_std_dev))
            sim_duration = max(1, sim_duration)

        accumulated_inflation = 1.0
        months_survived = max_simulation_months

        for month in range(1, max_simulation_months + 1):
            if current_assets > 0:
                current_assets *= monthly_yield_factor
            elif current_assets < 0:
                current_assets *= monthly_debt_factor
                
            accumulated_inflation *= monthly_inflation_factor
            
            if forecast_curve and (month - 1) < len(forecast_curve):
                base_expense = forecast_curve[month-1]
            else:
                base_expense = avg_monthly_essential_expense
            
            current_expense_val = base_expense * accumulated_inflation

            current_income = avg_monthly_income
            if sim_duration is None or month <= sim_duration:
                current_income *= scenario.income_impact_factor

            monthly_expense_shock = np.random.normal(1.0, expense_volatility)
            current_expenses = (current_expense_val * monthly_expense_shock) + scenario.recurring_cost_per_month

            if month == scenario.one_time_cost_month:
                current_expenses += scenario.one_time_cost_amount

            current_assets += (current_income - current_expenses)
            
            # Store in timeline
            all_asset_timelines[i, month] = current_assets

            if current_assets <= 0 and months_survived == max_simulation_months:
                months_survived = month
                # Note: We continue loop to fill the timeline, but we could break if we assume bankruptcy ends sim
                # For visualization, it's better to show the debt trajectory.

        survival_months_list.append(months_survived)

    # --- Calculate Percentiles for Visualization ---
    # We want the 10th, 50th, and 90th percentile value for EACH month across all sims
    p10_timeline = np.percentile(all_asset_timelines, 10, axis=0).tolist()
    p50_timeline = np.percentile(all_asset_timelines, 50, axis=0).tolist()
    p90_timeline = np.percentile(all_asset_timelines, 90, axis=0).tolist()

    survival_months_list = np.array(survival_months_list)
    prob_survival_full = np.mean(survival_months_list == max_simulation_months)

    return MonteCarloResult(
        prob_survival=prob_survival_full,
        median_survival=np.median(survival_months_list),
        worst_case_survival=np.percentile(survival_months_list, 10),
        p10_asset_timeline=p10_timeline,
        p50_asset_timeline=p50_timeline,
        p90_asset_timeline=p90_timeline
    )


class PredictionSimulator:
    """
    The Unified Engine.
    Orchestrates: Cleaning -> ML -> Aggregation -> Forecasting -> Deterministic Sim -> Monte Carlo.
    """
    
    def __init__(self, economic_context: EconomicContext):
        self.economic_context = economic_context
        self.cleaner = DataCleaner(contamination=0.05)
        self.classifier = ExpenseClassifier()
        self.forecaster = ExpenseForecaster()

    def run_prediction(
        self, 
        transactions_df: pd.DataFrame, 
        total_liquid_assets: float, 
        scenario: EmergencyScenario,
        max_months: int = 60
    ) -> ComprehensivePrediction:
        """
        Runs the complete pipeline from raw data to risk analysis.
        """
        # --- 1. Data Cleaning ---
        clean_results = self.cleaner.detect_anomalies(transactions_df)
        df_clean = self.cleaner.get_clean_baseline_data(clean_results['cleaned_df'])
        
        # --- 2. ML Pattern Recognition ---
        ml_results = self.classifier.train_and_predict(df_clean)
        
        df = df_clean.copy()
        df['category_normalized'] = df['category'].str.lower().str.strip()
        
        if not ml_results.empty:
            df = df.merge(ml_results[['category_normalized', 'is_essential', 'rigidity_score']], 
                          on='category_normalized', how='left')
            df['is_essential'] = df['is_essential'].fillna(False)
        else:
            df['is_essential'] = False

        # --- 3. Baseline Prediction ---
        income_df = df[df['type'].str.lower() == 'income']
        
        # Use period index for monthly grouping to handle gaps or multiple years
        income_df['month'] = pd.to_datetime(income_df['date']).dt.to_period('M')
        monthly_income = income_df.groupby('month')['amount'].sum()
        avg_income = monthly_income.mean() if not monthly_income.empty else 0.0
        
        expense_df = df[df['type'].str.lower() == 'expense'].copy()
        expense_df['amount'] = expense_df['amount'].abs()
        expense_df['month'] = pd.to_datetime(expense_df['date']).dt.to_period('M')

        monthly_spending = expense_df.groupby(['month', 'is_essential'])['amount'].sum().reset_index()
        monthly_pivot = monthly_spending.pivot(index='month', columns='is_essential', values='amount').fillna(0)
        
        if True not in monthly_pivot.columns: monthly_pivot[True] = 0.0
        if False not in monthly_pivot.columns: monthly_pivot[False] = 0.0
        
        avg_essential = monthly_pivot[True].mean()
        avg_flexible = monthly_pivot[False].mean()
        avg_total = avg_essential + avg_flexible
        rigidity = (avg_essential / avg_total * 100) if avg_total > 0 else 0

        # Smart Forecasting
        forecast_results = self.forecaster.forecast_expenses(df, months_to_predict=max_months)
        essential_curve = forecast_results['essential_forecast']
        forecast_method = forecast_results['method_used']

        # --- 4. Deterministic Simulation ---
        det_result = simulate_scenario(
            initial_liquid_assets=total_liquid_assets,
            avg_monthly_income=avg_income,
            avg_monthly_essential_expense=avg_essential,
            avg_monthly_flexible_expense=avg_flexible,
            scenario=scenario,
            economic_context=self.economic_context,
            max_simulation_months=max_months,
            forecast_curve=essential_curve
        )

        # --- 5. Monte Carlo Simulation ---
        mc_result = simulate_monte_carlo(
            initial_liquid_assets=total_liquid_assets,
            avg_monthly_income=avg_income,
            avg_monthly_essential_expense=avg_essential,
            scenario=scenario,
            economic_context=self.economic_context,
            max_simulation_months=max_months,
            forecast_curve=essential_curve
        )
        
        # --- 6. Cost Estimation ---
        scenario_cost = 0.0
        if scenario.duration_months:
            if essential_curve and len(essential_curve) >= scenario.duration_months:
                scenario_cost = sum(essential_curve[:scenario.duration_months]) + scenario.one_time_cost_amount
            else:
                scenario_cost = (avg_essential * scenario.duration_months) + scenario.one_time_cost_amount

        return ComprehensivePrediction(
            total_liquid_assets=total_liquid_assets,
            avg_monthly_income=avg_income,
            avg_monthly_essential_expense=avg_essential,
            avg_monthly_flexible_expense=avg_flexible,
            avg_monthly_total_expense=avg_total,
            rigidity_score=rigidity,
            num_anomalies=clean_results['num_anomalies'],
            total_anomaly_amount=clean_results['total_anomaly_amount'],
            forecast_method=forecast_method,
            essential_forecast_curve=essential_curve,
            deterministic=det_result,
            monte_carlo=mc_result,
            scenario_cost_estimate=scenario_cost
        )
