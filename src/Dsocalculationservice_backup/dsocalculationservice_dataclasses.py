from dataclasses import dataclass
from typing import List

@dataclass
class DsoValidationOutput:
    new_volume : float | None = None
    new_loading : float | None = None
    new_price : float | None = None
    new_node : float | None = None
    df_mol_up : float | None = None
    df_mol_down : float | None = None
    mol_update : float | None = None
    mol : float | None = None
    loading_near_rt_1 : float | None = None
    loading_near_rt_2 : float | None = None

@dataclass
class PowerFlowCalculationOutput:
    loading_no_coor : float | None = None
    loading : float | None = None

@dataclass
class PowerFlowCalculationDualOutput:
    loading_no_coor_dual : float | None = None
    loading_dual : float | None = None

