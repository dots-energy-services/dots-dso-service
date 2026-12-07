from datetime import datetime
from turtle import pd
import unittest
from dots_infrastructure.DataClasses import SimulatorConfiguration, SimulaitonDataPoint
from esdl.esdl_handler import EnergySystemHandler
import helics as h
import esdl
from collections import Counter

from dots_infrastructure import CalculationServiceHelperFunctions
import numpy as np
from Dsocalculationservice.dsocalculationservice import Dsocalculationservice  
from dots_infrastructure.DataClasses import TimeStepInformation
# import numpy as np
# from collections import defaultdict
# from esdl.esdl_handler import EnergySystemHandler
# from esdl import esdl

from matpower import start_instance
from esdl2mat import esdl2mat, save_matpower
from esdl2mat_with_profiles import extract_profiles, profiles_at_timestep
import json
import xml.etree.ElementTree as ET
from unittest.mock import Mock
from unittest.mock import patch

BROKER_TEST_PORT = 23404
START_DATE_TIME = datetime(2024, 1, 1, 0, 0, 0)
SIMULATION_DURATION_IN_SECONDS = 960
TEST_ID = "test-id"

def simulator_environment_e_connection():
    return SimulatorConfiguration("EConnection", [TEST_ID], "Mock-Econnection", "127.0.0.1", BROKER_TEST_PORT, "test-id", SIMULATION_DURATION_IN_SECONDS, START_DATE_TIME, "test-host", "test-port", "test-username", "test-password", "test-database-name", h.HelicsLogLevel.DEBUG, ["PVInstallation", "EConnection"])

class Test(unittest.TestCase):
    def setUp(self):
        CalculationServiceHelperFunctions.get_simulator_configuration_from_environment = simulator_environment_e_connection
        esh = EnergySystemHandler()
        esdl_path = "mpc_combine_case14_case34sa_connect_bus_4_to_101.esdl" 
        # backup/case_file_2023_05_01_12_00
        # mpc_combine_case14_case34sa_connect_bus_4_to_101
        esh.load_file(esdl_path)

        self.energy_system = esh.get_energy_system()
        # assets = esh.get_all_instances_of_type(esdl.EnergyAsset)

        mp = start_instance()
        base_mva = 100
        mpc = esdl2mat(self.energy_system, base_mva)

        self.sol_origin = mp.runpf(mpc,verbose=False)
        self.profiles = extract_profiles(self.energy_system)
        self.start_time = self.profiles["start"]
        print('--- Test setup completed ---, statr time: ', self.start_time, ' profiles: ', len(self.profiles))

    def test_example(self):
        print('--- Test DSO validation ---')
        service = Dsocalculationservice()
        service.influx_connector = Mock(spec=service.influx_connector)
        line_index = 2
        line_index_2 = 3
        service.init_calculation_service(self.energy_system)
        service.profiles = self.profiles
        service.start_time = self.start_time

        flex_params = {
                       'mol': json.dumps({'node':[12,42,145,146,147,18,15,179,41,183],
                               'price': [25,30,20,40,35,5,10,15,-5,-10],
                               'volume': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}),
                       'buy_nrt_brp': 150,
                       'bsp_da_x_buy': [50,0, 0, 10, 20,40,0, 10],
                       'brp_da_x_buy': [200 ,10, 0, 30, 60,20, 30],
                       'x_up_ls_mw': np.arange(0, 1, 0.01), 
                       'x_dn_ls_mw': np.arange(-1, 0, 0.01), }

        with patch.object(service.influx_connector, "set_time_step_data_point") as write_point:
            for i in range(0,3):
                time_step_info = TimeStepInformation(i, 1)
                
                ret_val = service.dso_validation(flex_params, 
                                            datetime(2024,1,1),
                                            time_step_info, 
                                            TEST_ID, 
                                            self.energy_system)
                
                # new_volume = ret_val["new_volume"]
                # new_price = ret_val["new_price"]
                # new_node = ret_val["new_node"]
                new_loading = ret_val["new_loading"]
                df_mol_up = ret_val["df_mol_up"]
                df_mol_down = ret_val["df_mol_down"]
                mol_update = ret_val["mol_update"]
                loading_nrt_1 = ret_val["loading_near_rt_1"]
                congestion_flag = ret_val["congestion_flag"]
                dso_step = ret_val["dso_step"]

                mol = ret_val["mol"]
                print(i, '--- MOL: ', mol)
                print(i, '----df bound new:\n', mol_update)
                print(i, '--- df mol up: \n',  df_mol_up)
                print(i, '--- df mol dn: \n',  df_mol_down)
                print(i, '--- loading_nrt_1: \n',  loading_nrt_1)
                print(i, '--- new loading: \n',  new_loading)
                print(i, '--- congestion flag: \n',  congestion_flag)
                print(i, '--- DSO step: \n',  dso_step)
            write_point.assert_called_with(
                    TEST_ID, "new_loading", datetime(2024, 1, 1), float(ret_val["new_loading"]))
        self.assertEqual(write_point.call_count, 3)

    def test_power_flow_calculation(self):
        print('--- Test power flow calculation ---')
        service = Dsocalculationservice()
        line_index = 2
        line_index_2 = 3
        service.init_calculation_service(self.energy_system)
        # service.sol_origin = self.sol_origin
        mol =  json.dumps({'volume': [0.0, 0.275, 0.1, 0.0, 0.0, 0.0, -0.275, -0.1, 0.0, 0.0], 
               'price': [25, 30, 20, 40, 35, 5, 10, 15, -5, -10], 
               'node': [12, 42, 145, 146, 147, 18, 15, 179, 41, 183], 
               'type': ['upward', 'upward', 'upward', 'upward', 'upward', 'downward', 'downward', 'downward', 'downward', 'downward']})

        df_mol_up = json.dumps({'flex':[0]*5, 
                     'price':[25, 30, 20, 40, 35, ], 
                     'node':[12, 42, 145, 146, 147]})
        df_mol_down = json.dumps({'flex':[0]*5, 
                       'price':[5, 10, 15, -5, -10], 
                       'node':[18, 15, 179, 41, 183]})
        mol_update = json.dumps({'node': [12,42,145,146,147,18,15,179,41,183],
                            'volume': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                            'price': [25,30,20,40,35,5,10,15,-5,-10],
                            'type': ['upward', 'upward', 'upward', 'upward', 'upward', 'downward', 'downward', 'downward', 'downward', 'downward']})

        flex_params = {
                       'rt_single_buy': 150,
                        'bsp_da_x_buy': [50,0, 0, 10, 20,40,0, 10],
                        'brp_da_x_buy': [200 ,10, 0, 30, 60,20, 30],
                       'df_mol_up': df_mol_up,
                       'df_mol_down': df_mol_down,
                       'mol_update': mol_update,
                       'mol': mol
                       }
        service.profiles = self.profiles
        service.start_time = self.start_time
        for i in range(0,3):
            
            time_step_info = TimeStepInformation(i,1)
            ret_val = service.power_flow_calculation(flex_params, 
                                                    datetime(2024,1,1),
                                                    time_step_info, 
                                                    TEST_ID, 
                                                    self.energy_system)
            loading_no_coor = ret_val["loading_no_coor"]
            loading = ret_val["loading"]
            print('----Loading without coordination: ',i, loading_no_coor)
            print('----Loading with coordination: ',i, loading)

    def test_power_flow_calculation_dual(self):
        print('--- Test power flow calculation dual ---')
        service = Dsocalculationservice()
        line_index = 2
        line_index_2 = 3
        service.init_calculation_service(self.energy_system)
        service.profiles = self.profiles
        service.start_time = self.start_time

        # service.sol_origin = self.sol_origin
        mol = json.dumps({'volume': [0.0, 0.275, 0.1, 0.0, 0.0, 0.0, -0.275, -0.1, 0.0, 0.0], 
                'price': [25, 30, 20, 40, 35, 5, 10, 15, -5, -10], 
                'node': [12, 42, 145, 146, 147, 18, 15, 179, 41, 183], 
                'type': ['upward', 'upward', 'upward', 'upward', 'upward', 'downward', 'downward', 'downward', 'downward', 'downward']})

        df_mol_up = json.dumps({'flex':[0]*5, 
                        'price':[25, 30, 20, 40, 35, ], 
                        'node':[12, 42, 145, 146, 147]})
        df_mol_down = json.dumps({'flex':[0]*5, 
                        'price':[5, 10, 15, -5, -10], 
                        'node':[18, 15, 179, 41, 183]})
        mol_update = json.dumps({'node': [12,42,145,146,147,18,15,179,41,183],
                            'volume': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                            'price': [25,30,20,40,35,5,10,15,-5,-10],
                            'type': ['upward', 'upward', 'upward', 'upward', 'upward', 'downward', 'downward', 'downward', 'downward', 'downward']})

        flex_params = {
                        'rt_single_buy': 150,
                        'rt_dual_buy': 50,
                        'loading_near_rt_1': [1.01], # or get from the validation service
                        'loading_near_rt_2': [0.91], # or get from the validation service
                        'bsp_da_x_buy': [50,0, 0, 10, 20,40,0, 10],
                        'brp_da_x_buy': [200 ,10, 0, 30, 60,20, 30],
                        'df_mol_up': df_mol_up,
                        'df_mol_down': df_mol_down,
                        'mol_update': mol_update,
                        'mol': mol
                        }
        
        for i in range(0,3):
            time_step_info = TimeStepInformation(i,1)
            ret_val = service.power_flow_calculation_dual(flex_params, 
                                                    datetime(2024,1,1),
                                                    time_step_info, 
                                                    TEST_ID, 
                                                    self.energy_system)
            loading_no_coor = ret_val["loading_no_coor_dual"]
            loading = ret_val["loading_dual"]
            print('----Loading without coordination: ',i, loading_no_coor)
            print('----Loading with coordination: ',i, loading)
        

if __name__ == '__main__':
    unittest.main()
