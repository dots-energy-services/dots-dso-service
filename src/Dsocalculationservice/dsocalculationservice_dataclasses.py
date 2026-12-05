from dataclasses import dataclass
from typing import List

@dataclass
class DsoValidationOutput:
    new_volume : List | None = None
    new_loading : List | None = None
    new_price : List | None = None
    new_node : List | None = None
    df_mol_up : str | None = None
    df_mol_down : str | None = None
    mol_update : str | None = None
    mol : str | None = None
    loading_near_rt_1 : float | None = None
    loading_near_rt_2 : float | None = None
    congestion_flag : bool | None = None
    dso_step : float | None = None

@dataclass
class PowerFlowCalculationOutput:
    loading_no_coor : float | None = None
    loading : float | None = None

@dataclass
class PowerFlowCalculationDualOutput:
    loading_no_coor_dual : float | None = None
    loading_dual : float | None = None

