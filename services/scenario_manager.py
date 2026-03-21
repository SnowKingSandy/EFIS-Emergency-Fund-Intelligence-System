from dataclasses import dataclass
from typing import Optional

@dataclass
class EmergencyScenario:
    """
    Step 5: Emergency Scenario Definition
    
    Defines the parameters of a financial shock.
    """
    name: str
    description: str
    income_impact_factor: float = 1.0  # Multiplier for normal income (0.0 = total loss)
    duration_months: Optional[int] = None # None = Indefinite
    one_time_cost_month: int = 0       # Month when cost occurs
    one_time_cost_amount: float = 0.0
    recurring_cost_per_month: float = 0.0

class ScenarioManager:
    """
    Central repository for standard emergency scenarios.
    """
    
    PRESETS = {
        "Job Loss": {
            "description": "Complete loss of income for a fixed duration.",
            "income_impact_factor": 0.0,
            "duration_months": 6, # Default
            "one_time_cost_amount": 0.0,
            "recurring_cost_per_month": 0.0
        },
        "Medical Emergency": {
            "description": "Significant one-time medical expense.",
            "income_impact_factor": 1.0, # Income usually continues
            "duration_months": None,
            "one_time_cost_month": 1,
            "one_time_cost_amount": 500000.0, # Default 5L
            "recurring_cost_per_month": 0.0
        },
        "Pay Cut": {
            "description": "Permanent reduction in monthly income.",
            "income_impact_factor": 0.7, # 30% cut
            "duration_months": None, # Indefinite
            "one_time_cost_amount": 0.0,
            "recurring_cost_per_month": 0.0
        },
        "Dependency Shock": {
            "description": "New recurring expense (e.g., child, supporting parents).",
            "income_impact_factor": 1.0,
            "duration_months": None,
            "one_time_cost_amount": 50000.0, # Initial setup
            "recurring_cost_per_month": 25000.0 # Monthly support
        }
    }

    @staticmethod
    def get_preset_names() -> list:
        return list(ScenarioManager.PRESETS.keys()) + ["Custom Scenario"]

    @staticmethod
    def create_scenario(name: str, **kwargs) -> EmergencyScenario:
        """
        Factory method to create a scenario object.
        If name matches a preset, it loads defaults and overrides with kwargs.
        """
        if name == "Custom Scenario":
            return EmergencyScenario(name=name, description="User defined scenario.", **kwargs)
            
        defaults = ScenarioManager.PRESETS.get(name, {}).copy()
        
        # Merge defaults with user overrides
        # We only accept kwargs that match the dataclass fields
        valid_keys = EmergencyScenario.__annotations__.keys()
        
        # Filter kwargs and defaults
        params = {k: v for k, v in defaults.items() if k in valid_keys}
        params.update({k: v for k, v in kwargs.items() if k in valid_keys})
        
        # Ensure description is present
        if 'description' not in params:
             params['description'] = defaults.get('description', '')
             
        return EmergencyScenario(name=name, **params)
