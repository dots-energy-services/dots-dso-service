from datetime import datetime
from esdl import esdl
import helics as h
from dots_infrastructure.DataClasses import EsdlId, TimeStepInformation
from dots_infrastructure.CalculationServiceHelperFunctions import get_single_param_with_name, get_vector_param_with_name
from dots_infrastructure.Logger import LOGGER
from esdl import EnergySystem
from matplotlib.pyplot import step

from Dsocalculationservice.dsocalculationservice_base import DsocalculationserviceBase
from model.DSO_change_upper_lower_bound import DSO
import time
import psutil
import pandas as pd
import numpy as np
from pathlib import Path
import logging
import json
from esdl.esdl_handler import EnergySystemHandler
from model.input.esdl2mat_with_profiles import profiles_at_timestep, extract_profiles
from model.input.esdl2mat import esdl2mat, save_matpower
from matpower import start_instance

logging.getLogger("oct2py").setLevel(logging.CRITICAL)

data_path = Path(__file__).resolve().parent.parent / "model" / "input" / "data_combine_15p_with_imb_vol_and_new_reg_states.csv"

class Dsocalculationservice(DsocalculationserviceBase):

    def init_calculation_service(self, energy_system: esdl.EnergySystem):
        LOGGER.info("init calculation service")
        self.mol = json.dumps({'node':[12,42,145,146,147,18,15,179,41,183],
                                'price': [25,30,20,40,35,5,10,15,-5,-10],
                                'volume': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]})
        self.buy_nrt_brp = 150
        self.bsp_da_x_buy = [50,0, 0, 10, 20,40,0, 10]
        self.brp_da_x_buy = [200 ,10, 0, 30, 60,20, 30]
        self.x_up_ls_mw = np.arange(0, 1, 0.01)
        self.x_dn_ls_mw = np.arange(-1, 0, 0.01)

        price_data = pd.read_csv(data_path, low_memory=False)
        price_data = price_data[:-96]#.drop(columns=['Unnamed: 0'])
        price_data['Date'] = pd.to_datetime(price_data['Date'])
        price_data['day_in_year'] = price_data['Date'].dt.dayofyear

        day_first = 181
        # Get date, time data and price infor
        date_info = price_data[price_data['day_in_year']==day_first].head(1)
        day_start = list(date_info['day'])[0]
        month = list(date_info['month'])[0]
        year = list(date_info['year'])[0]

        BRP_location = pd.DataFrame({ 'id':[0,1,2,3,4,5, 6,7,8,9],
                            'name':['BRP1','BRP2','BRP3','BRP4','BRP5','BRP6','BRP7','BRP8','BRP9','BRP10'],
                            'node':[18,15,179,41,183,12,42,145,146,147],
                            'location':['Zone2','Zone2','Zone2','Zone2','Zone2','Zone1','Zone1','Zone1','Zone1','Zone1']}) 

        mp = start_instance()
        base_mva = 100
        mpc = esdl2mat(energy_system, base_mva)
        sol_origin = mp.runpf(mpc,verbose=False)
        self.profiles = extract_profiles(energy_system)
        self.start_time = self.profiles["start"]
        print(f"3.0----Run in DSO: run power flow calculation, profiles: {len(self.profiles)}")

        self.step_ls = {}
        self.dso = DSO()
        self.dso.flag_step = True
        self.dso.year = year
        self.dso.month = month
        self.dso.day = day_start
        self.dso.rate_val = 1
        self.dso.line_index = 2
        self.dso.line_index_2 = 3
        
        self.dso.sol_origin = sol_origin #energy_system
        self.dso.brp_location = BRP_location
        self.dso.flexibility_upward = pd.DataFrame({'id':[0,1,2,3,4],
                                                'name':['PV_house_G1','PV_house_G2','PV_house_G3','PV_house_G4','PV_house_G5'],
                                                'node':[12,42,145,146,147], #12,42,145,146,147
                                                'type':['upward','upward','upward','upward','upward'],
                                                'gen_cost':[25,30,20,40,35]})
                
        self.dso.flexibility_downward = pd.DataFrame({'id':[0,1,2,3,4],
                                                    'name':['Bat_house_G1','Bat_house_G2','Bat_house_G3','Bat_house_G4','Bat_house_G5'],
                                                    'node':[18,15,179,41,183], # 113,111,142,176,182
                                                'type':['downward','downward','downward','downward','downward'],
                                                'gen_cost':[5,10,15,-5,-10]})

    

        for esdl_id in self.simulator_configuration.esdl_ids:
            LOGGER.info(f"Example of iterating over esdl ids: {esdl_id}")

        LOGGER.info("DSO initialized from ESDL and initial power flow converged")

    def cal_new_vol(self,MOL_step,brp_rt_vol_1, brp_rt_vol_2, bsp_da_vol):
        '''
        rt - da = afrr (note that TSO can select or not or only use part of this value)
        => rt = afrr + da
        Ex: 
        afrr = -1 (short), da = -1 => rt=-2
        afrr =  1 (sur),   da = -1 => rt= 0
        brp_rt_vol_1: buy_vol from BRP in zone 1 (kWh)
        brp_rt_vol_2: buy_vol from BRP in zone 1 (kWh) 
        bsp_da_vol: selected aFRR from TSO merit order (MW)
        '''
        e2p  = 4
        df_mol_step = pd.DataFrame(MOL_step)
        df_mol_step['da_vol'] = [e2p*bsp_da_vol/1000]*len(df_mol_step)
        bsp_vol_df = df_mol_step[['node','da_vol','volume']] # volume is aFRR value selected by TSO
        bsp_vol_df.loc[:,'volume'] = bsp_vol_df['volume'] + bsp_vol_df['da_vol']
        brp_vol_df = self.dso.brp_location.copy()
        
        brp_vol_df['volume'] = e2p*(np.select(
                        [brp_vol_df['location'] == 'Zone1',
                        brp_vol_df['location'] == 'Zone2'],
                        [brp_rt_vol_1, brp_rt_vol_2], default=0))/1000

        vol_df = pd.merge(
            brp_vol_df, bsp_vol_df,
            on='node',
            how='outer',
            suffixes=('_1', '_2'))
        
        vol_df['volume'] = (vol_df['volume_1'].fillna(0) + vol_df['volume_2'].fillna(0))

        return vol_df    

    def dso_validation(self, param_dict : dict, simulation_time : datetime, time_step_number : TimeStepInformation, esdl_id : EsdlId, energy_system : EnergySystem):
        print('-----time_step_number: ', time_step_number.current_time_step_number, simulation_time, self.start_time)
        list_time = pd.date_range(start=self.start_time, periods=24*366, freq='1h').tolist()
        
        ret_val = {}
        # mol_volume = get_vector_param_with_name(param_dict, "volume")[0] # returns the first value in param dict with "PV_Dispatch" in the key name
        # mol_price = get_vector_param_with_name(param_dict, "price")[0] # returns all the values as a list in param_dict with "PV_Dispatch" in the key name
        # mol_node = get_vector_param_with_name(param_dict, "node")[0]
        mol_ = get_single_param_with_name(param_dict, "mol")
        mol = json.loads(mol_)
        # buy_near_RT_bsp = get_single_param_with_name(param_dict, "buy_nrt_bsp")
        buy_near_RT_brp = get_single_param_with_name(param_dict, "buy_nrt_brp")
        buy_DA_bsp = get_vector_param_with_name(param_dict, "bsp_da_x_buy")[0]
        buy_DA_brp = get_vector_param_with_name(param_dict, "brp_da_x_buy")[0]
        
        self.dso.x_up_ls_MW = get_vector_param_with_name(param_dict, "x_up_ls_mw")[0]
        self.dso.x_dn_ls_MW = get_vector_param_with_name(param_dict, "x_dn_ls_mw")[0]

        select_date_start = pd.Timestamp(f"{self.dso.year}-{self.dso.month}-{self.dso.day} 00:00")
        select_date_end = pd.Timestamp(f"{self.dso.year}-{self.dso.month}-{self.dso.day} 23:45")
        keys_ls = list(self.dso.loaded_dict.keys())
        self.dso.keys_ls_select = [date for date in keys_ls if select_date_start <= date < select_date_end]
        self.dso.timestamp_list_15T = pd.date_range(start=select_date_start, end=select_date_end, freq='15min').tolist()

        type = list(pd.concat([self.dso.flexibility_upward['type'], self.dso.flexibility_downward['type']]))
        # mol = {'volume': mol_volume, 'price': mol_price, 'node': mol_node,'type': type}
        mol['type'] = type
        step = time_step_number.current_time_step_number
        tm = self.dso.timestamp_list_15T[step]
        hour_now = tm.hour
        tm_new =  pd.Timestamp(f"{self.dso.year}-{self.dso.month}-{self.dso.day} {hour_now}:00")
        index_time = [i for i, val in enumerate(list_time) if val == tm_new][0]
        dict_gen_load_tm, load_dict, gen_dict =  profiles_at_timestep(self.profiles, index_time)
        self.dso.dict_gen_load_tm = dict_gen_load_tm
        self.dso.load_dict = load_dict
        self.dso.gen_dict = gen_dict

        buy_DA = buy_DA_bsp[step] + buy_DA_brp[step]
        
        # [e2p*bsp_da_vol/1000]*len(df_mol_step)
        df_mol_step = pd.DataFrame(mol)
        df_vol_near_rt = self.cal_new_vol(mol, buy_near_RT_brp, buy_near_RT_brp ,buy_DA_bsp[step])

        self.dso.MOL_step = mol
        self.dso.step = step
        self.dso.tm = tm

        self.dso.buy_DA = buy_DA
        self.dso.vol_df = df_vol_near_rt
        # self.dso.sol_origin = energy_system

        node = list(self.dso.flexibility_upward['node'])+list(self.dso.flexibility_downward['node'])
        # Get result from DSO validate
        self.dso.rate_val = 1
        dict_res_dso_validate = self.dso.main()
        line_data = dict_res_dso_validate['line_data']
        line_data_2 = dict_res_dso_validate['line_data_2']
        ori_loading = dict_res_dso_validate['ori_loading']
        loading_contracted = dict_res_dso_validate['loading_contracted']
        new_loading = dict_res_dso_validate['new_loading']
        dict_new_bound_step = dict_res_dso_validate['dict_new_bound']
        df_bound_new =  dict_res_dso_validate['df_bound_new']
        df_MOL_up = dict_res_dso_validate['df_mol_up']
        df_MOL_down = dict_res_dso_validate['df_mol_down']
        loading_near_rt_1 = line_data['loading']
        loading_near_rt_2 = line_data_2['loading']
        
        new_MOL = df_bound_new.to_dict(orient='list')
        new_MOL['node'] = node
        
        if df_MOL_up.empty:
            df_MOL_up = {'flex':[0]*5, 
                        'price':[25, 30, 20, 40, 35,], 
                        'node':[12, 42, 145, 146, 147]}
        else:
            df_MOL_up = dict_res_dso_validate['df_mol_up'].to_dict(orient='list')
        if df_MOL_down.empty:
            df_MOL_down = {'flex':[0]*5, 
                            'price':[5, 10, 15, -5, -10], 
                            'node':[18, 15, 179, 41, 183]}
        else:
            df_MOL_down = dict_res_dso_validate['df_mol_down'].to_dict(orient='list')

        if loading_near_rt_1[0]>=1 and loading_near_rt_2[0]>=1:
            congestion_flag = True
        else:
            congestion_flag = False

        if step == 0:
            self.step_ls = [0]
        else:
            self.step_ls = list(range(0, step+1))

        ret_val = {
                #     'new_volume':[df_MOL_up['flex'].extend(df_MOL_down['flex'])],
                #    'new_price':[df_MOL_up['price'].extend(df_MOL_down['price'])],
                #    'new_node':[df_MOL_up['node'].extend(df_MOL_down['node'])],
                   'new_loading':new_loading,
                   'loading_near_rt_1': loading_near_rt_1[0],
                   'loading_near_rt_2': loading_near_rt_2[0],
                   'df_mol_up': json.dumps(df_MOL_up),
                   'df_mol_down':json.dumps(df_MOL_down),
                   'mol_update': json.dumps(new_MOL),
                   'mol': json.dumps(mol),
                   'congestion_flag': congestion_flag,
                   'dso_step': self.step_ls}

        print('------ret_val in dso validation:', step, ret_val)
        if len(new_loading)>0:
            self.influx_connector.set_time_step_data_point(esdl_id, "new_loading", simulation_time, float(new_loading[0]))
        else:
            self.influx_connector.set_time_step_data_point(esdl_id, "new_loading", simulation_time, float(ori_loading[0]))

        return ret_val
    
    # def power_flow_calculation(self, param_dict : dict, simulation_time : datetime, time_step_number : TimeStepInformation, esdl_id : EsdlId, energy_system : EnergySystem):
    #     # Check loading in original case, single pricing, with and without coordination       
    #     select_date_start = pd.Timestamp(f"{self.dso.year}-{self.dso.month}-{self.dso.day} 00:00")
    #     select_date_end = pd.Timestamp(f"{self.dso.year}-{self.dso.month}-{self.dso.day} 23:45")
    #     keys_ls = list(self.dso.loaded_dict.keys())
    #     self.dso.keys_ls_select = [date for date in keys_ls if select_date_start <= date < select_date_end]
    #     self.dso.timestamp_list_15T = pd.date_range(start=select_date_start, end=select_date_end, freq='15min').tolist()

    #     step = time_step_number.current_time_step_number

    #     tm = self.dso.timestamp_list_15T[step]
    #     self.dso.step = step
    #     self.dso.tm = tm
    #     self.dso.rate_val = 1
    #     # self.dso.sol_origin = energy_system

    #     mol_ = get_single_param_with_name(param_dict, "mol")
    #     buy_RT_ori = get_single_param_with_name(param_dict, "rt_single_buy") # buy_near_RT
    #     buy_DA_bsp = get_vector_param_with_name(param_dict, "bsp_da_x_buy")[0]
    #     buy_DA_brp = get_vector_param_with_name(param_dict, "brp_da_x_buy")[0]
    #     buy_DA = buy_DA_bsp[step] + buy_DA_brp[step] # convert from kWh to MW, p = e/delta_t/1000
        
    #     dict_mol_up_ = get_single_param_with_name(param_dict, "df_mol_up")
    #     dict_mol_down_ = get_single_param_with_name(param_dict, "df_mol_down")
    #     new_MOL_ = get_single_param_with_name(param_dict, "mol_update")

    #     if not step <= len(self.step_ls)-1:
    #         raise RuntimeError(f"Single-price state not ready for step {step}")

    #     node = list(self.dso.flexibility_upward['node'])+list(self.dso.flexibility_downward['node'])
    #     mol = json.loads(mol_)
    #     dict_mol_up = json.loads(dict_mol_up_)
    #     dict_mol_down = json.loads(dict_mol_down_)
    #     new_MOL = json.loads(new_MOL_)
    #     print('------new_MOL in dso power flow calculation:', step, new_MOL, node, type(new_MOL))
        
    #     new_MOL['node'] = node


    #     # check congestion with original BRP RT volume (if don't update BRP RT volume with dual price)
    #     self.dso.MOL_step = mol
    #     self.dso.buy_DA = buy_DA
    #     df_vol = self.cal_new_vol(mol, buy_RT_ori, buy_RT_ori ,buy_DA_bsp[step])
    #     self.dso.vol_df = df_vol

    #     print('-----------df_vol:', df_vol)
    #     print('-----------dso sol origin: ', self.dso.sol_origin.bus)

    #     df_mol_up = pd.DataFrame(dict_mol_up)
    #     df_mol_down = pd.DataFrame(dict_mol_down)
    #     dict_res_rt_ori = self.dso.dso_check_loading(new_MOL, df_mol_up, df_mol_down) 

    #     ret_val = {}
    #     ret_val["loading_no_coor"] = dict_res_rt_ori['line_data_no_coor']['loading'][0]
    #     ret_val["loading"] = dict_res_rt_ori['line_data']['loading'][0]
    #     print('------ret_val in dso power flow calculation:', step, ret_val)
    #     return ret_val

    def power_flow_calculation(self, param_dict : dict, simulation_time : datetime, time_step_number : TimeStepInformation, esdl_id : EsdlId, energy_system : EnergySystem):
        # Check loading when congestion occurs, dual pricing apply for congestion area
        select_date_start = pd.Timestamp(f"{self.dso.year}-{self.dso.month}-{self.dso.day} 00:00")
        select_date_end = pd.Timestamp(f"{self.dso.year}-{self.dso.month}-{self.dso.day} 23:45")
        keys_ls = list(self.dso.loaded_dict.keys())
        self.dso.keys_ls_select = [date for date in keys_ls if select_date_start <= date < select_date_end]
        self.dso.timestamp_list_15T = pd.date_range(start=select_date_start, end=select_date_end, freq='15min').tolist()

        step = time_step_number.current_time_step_number

        tm = self.dso.timestamp_list_15T[step]
        self.dso.step = step
        self.dso.tm = tm
        self.dso.rate_val = 1
        # self.dso.sol_origin = energy_system

        mol_ = get_single_param_with_name(param_dict, "mol")
        buy_RT_dual = get_single_param_with_name(param_dict, "rt_dual_buy") # buy_near_RT
        buy_RT_single = get_single_param_with_name(param_dict, "rt_single_buy")
        buy_DA_bsp = get_vector_param_with_name(param_dict, "bsp_da_x_buy")[0]
        buy_DA_brp = get_vector_param_with_name(param_dict, "brp_da_x_buy")[0]
        buy_DA = buy_DA_bsp[step] + buy_DA_brp[step]

        # ret_val_dso_validate = self.dso_validation(param_dict, simulation_time, time_step_number, esdl_id, energy_system)
        dict_mol_up_ = get_single_param_with_name(param_dict, "df_mol_up")
        dict_mol_down_ = get_single_param_with_name(param_dict, "df_mol_down")
        new_MOL_ = get_single_param_with_name(param_dict, "mol_update")
        loading_near_rt_1 = get_single_param_with_name(param_dict, "loading_near_rt_1")
        loading_near_rt_2 = get_single_param_with_name(param_dict, "loading_near_rt_2")

        if not step <= len(self.step_ls)-1:
            raise RuntimeError(f"Single-price state not ready for step {step}")

        node = list(self.dso.flexibility_upward['node'])+list(self.dso.flexibility_downward['node'])
        mol = json.loads(mol_)
        dict_mol_up = json.loads(dict_mol_up_)
        dict_mol_down = json.loads(dict_mol_down_)
        new_MOL = json.loads(new_MOL_)
        new_MOL['node'] = node

        # check congestion with original BRP RT volume (if don't update BRP RT volume with dual price)
        self.dso.MOL_step = mol
        self.dso.buy_DA = buy_DA
        if loading_near_rt_1 >= 1 and loading_near_rt_2 < 1:
            df_vol = self.cal_new_vol(mol, buy_RT_dual, buy_RT_single ,buy_DA_bsp[step])
        elif loading_near_rt_1 < 1 and loading_near_rt_2 >= 1:
            df_vol = self.cal_new_vol(mol, buy_RT_single, buy_RT_dual ,buy_DA)
        elif loading_near_rt_1 >=1 and loading_near_rt_2 >=1:
            df_vol = self.cal_new_vol(mol, buy_RT_dual, buy_RT_dual ,buy_DA)
        else:
            df_vol = self.cal_new_vol(mol, buy_RT_single, buy_RT_single ,buy_DA)

        df_vol_single = self.cal_new_vol(mol, buy_RT_single, buy_RT_single ,buy_DA)
        
        self.dso.vol_df = df_vol_single
        
        df_mol_up = pd.DataFrame(dict_mol_up)
        df_mol_down = pd.DataFrame(dict_mol_down)

        print('-----------buy DA, buy_da_bsp and brp:', buy_DA, buy_DA_bsp, buy_DA_brp)
        print('-----------df_vol:', df_vol)
        print('-----------dso sol origin: ', self.dso.sol_origin.bus)

        dict_res_rt_ori = self.dso.dso_check_loading(new_MOL, df_mol_up, df_mol_down) 

        self.dso.vol_df = df_vol
        dict_res_rt_dual = self.dso.dso_check_loading(new_MOL, df_mol_up, df_mol_down) 

        ret_val = {}
        if loading_near_rt_1 >= 1 or loading_near_rt_2 >= 1:
            # Dual
            ret_val["loading_no_coor_dual"] = dict_res_rt_dual['line_data_no_coor']['loading'][0]
            ret_val["loading_dual"] = dict_res_rt_dual['line_data']['loading'][0]
            # Single
            ret_val["loading_no_coor"] = dict_res_rt_ori['line_data_no_coor']['loading'][0]
            ret_val["loading"] = dict_res_rt_ori['line_data']['loading'][0]
        else:
            # Dual
            ret_val["loading_no_coor_dual"] = dict_res_rt_dual['line_data_no_coor']['loading'][0]
            ret_val["loading_dual"] = dict_res_rt_dual['line_data']['loading'][0]
            # Single
            ret_val["loading_no_coor"] = dict_res_rt_ori['line_data_no_coor']['loading'][0]
            ret_val["loading"] = dict_res_rt_ori['line_data']['loading'][0]

        print('------ret_val in dso power flow calculation:', step, ret_val)
        return ret_val

if __name__ == "__main__":
    start_time = time.time()
    start_memory = psutil.virtual_memory().used
    start_cpu = psutil.cpu_percent(interval=1)

    helics_simulation_executor = Dsocalculationservice()
    LOGGER.info(f"1.0----Run in DSO: start_time: {start_time}")
    helics_simulation_executor.start_simulation()
    LOGGER.info(f"2.0----Run in DSO: start simulation")
    helics_simulation_executor.stop_simulation()

    end_time = time.time()
    end_memory = psutil.virtual_memory().used
    end_cpu = psutil.cpu_percent(interval=1)

    # print('==> Total simulation time in MUSCLE 3: ', end_time-start_time)
    LOGGER.info(f"Runtime in DOTS-HELICS (DSO): {end_time - start_time:.4f} seconds")
    LOGGER.info(f"Memory usage: {(end_memory - start_memory) / (1024 ** 2):.2f} MB")
    LOGGER.info(f"CPU usage during run: {end_cpu:.2f}%")

