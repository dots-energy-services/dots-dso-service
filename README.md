# DSO calculation service

This calculation service includes distribution-network validation and loading calculations. The DSO model remains inside this service and reads the network from MATPOWER file which is not converted into ESDL.

## Calculations

| Calculation | Purpose | Key inputs | Key outputs |
|---|---|---|---|
| `dso_validation` | Validate the merit order and near-RT purchases against the distribution network. | `volume`, `price`, `node`, BRP/BSP DA schedules, BRP near-RT buy, flexibility bounds. | Updated bid lists (updated MOL), `new_loading`, `loading_near_rt_1`, `loading_near_rt_2`, original MOL and required flexibility upward and downward needed to solve the residual congestion. |
| `power_flow_calculation` | Evaluate loading for the single-price RT result. | MOL update, single-price RT buy, DA schedules, required flexibility upward and downward needed to solve the residual congestion. | `loading_no_coor`, `loading` |
| `power_flow_calculation_dual` | Evaluate loading for the new-price RT result, the near-rt loading 1 and 2 is used to update the BRP buy volume from single/dual price  to the corresponding area. | Dual/single RT buys, updated MOL, DA schedules, required flexibility upward and downward needed to solve the residual congestion, loading near RT in area 1 and 2. | `loading_no_coor_dual`, `loading_dual` |

`loading_near_rt_1` and `loading_near_rt_2` are produced by validation and are inputs to the dual power-flow calculation. The service outputs directional merit-order information so TSO can use the validated bid set.

## Data and configuration

The model files and local inputs are under `src/model/`, including the MATPOWER case, load/generation profiles, and congestion price. The model currently selects a fixed day and uses a loading threshold of 1 p.u. as default; configure those values for each simulation case. 

## Convert data from matpower to esdl and vice versa
1. matpower to esdl:
cd .\src\model\input\
python convert_mat2esdl.py case_file_2023_05_01_12_00.m
1.1. matpower to esdl with profile
profile is created from analyse_data.py: python .\analyse_data.py 

python convert_mat2esdl_with_profiles.py case_file_2023_05_01_12_00.m --profiles profile_new.json

2. esdl to matpower:
python esdl_to_matpower.py case_file_2023_05_01_12_00.esdl reconstructed_network.m --base-mva 100



