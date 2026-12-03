
# import timeit
from pyomo.environ import *
import pyomo.environ as pyo
import math
import pickle
import numpy as np
import pandas as pd
# import matplotlib.pyplot as plt
from matpowercaseframes import CaseFrames
from matpower import start_instance
from matpowercaseframes.constants import COLUMNS
import copy
import json
# from pypower.api import runpf, ppoption


class DSO:
    def __init__(self):
        """
        Initialize model state and configuration.
        Get gen, load profile from pickle file
        """
        
        # with open('src/model/input/gen_load_dict.pkl', 'rb') as file:
        #     self.loaded_dict = pickle.load(file)
        # with open('src/model/input/gen_dict.pkl', 'rb') as file:
        #     self.gen_dict = pickle.load(file)
        # with open('src/model/input/load_dict.pkl', 'rb') as file:
        #     self.load_dict = pickle.load(file)

        self.load_dict = {}
        self.gen_dict = {}
        self.dict_gen_load_tm = {}
        self.loaded_dict = {}

        # self.path_case = 'src/model/input/case_file_2023_05_01_12_00.m'
        self.pf = 0.98
        self.rate_val = 1 
        self.T_range = []
        self.MOL_step = {}
        self.x_up_ls_MW = [] 
        self.x_dn_ls_MW = [] 
        self.mp = start_instance()
        # self.sol_origin = None #self.mp.loadcase(self.path_case, verbose=False)
        self.keys_ls_select = [] 
        self.timestamp_list_15T = []

        self.flexibility_upward = {} 
        self.flexibility_downward = {}
        self.rt_vol = []
        self.contracted_vol = []
        self.m = start_instance()
        self.brp_location = {}
        self.buy_DA = 0
        self.vol_df = pd.DataFrame()
        self.flag_step = False
        self.line_index = 160
        self.line_index_2 = 164

    def dcopf_flex_update_without_loss_rate(self,step,cf,flex_up, flex_down,pf,rate_val):
        """
        Build and solve the linearized ACOPF optimization model.
        The result are the required upward and downward bid to solve the residual congestion
        The upward and downward bid is limited by the availability of the BSP
        """
        gen,branch_origin, branch, bus = self.create_gen_bus_branch_34(cf)
        DCOPF = ConcreteModel()
        epsilon = 0

        # Define sets
        N = bus['BUS_I'].values.tolist()
        F_up = flex_up['id'].values.tolist()
        F_down = flex_down['id'].values.tolist()

        # Decision variables
        DCOPF.FLEX_UP = Var(F_up, domain=NonNegativeReals)
        DCOPF.FLEX_DOWN = Var(F_down)
        DCOPF.FLOW = Var(N, N)
        DCOPF.THETA = Var(N)
        DCOPF.THETA[1].fix(0)

        # Objective function
        DCOPF.obj = Objective(expr=sum(flex_up.loc[f, 'gen_cost'] * DCOPF.FLEX_UP[f] for f in F_up)-sum(flex_down.loc[f, 'gen_cost'] * DCOPF.FLEX_DOWN[f] for f in F_down), sense=minimize)

        def balance_rule(model, i):
            return (sum(gen.loc[gen['bus'] == i, 'PG'])
                    + sum(model.FLEX_UP[f] for f in flex_up.loc[flex_up['node'] == i, 'id']) # upward
                    + sum(model.FLEX_DOWN[f] for f in flex_down.loc[flex_down['node'] == i, 'id']) # downward
                    - bus.loc[bus['BUS_I'] == i, 'PD'].iloc[0]
                    == sum(model.FLOW[i, j] for j in branch.loc[branch['T_BUS'] == i, 'F_BUS']))

        DCOPF.balance = Constraint(N, rule=balance_rule)
        lim_val = max(self.x_up_ls_MW[step], -self.x_dn_ls_MW[step])
        def max_flex_rule(model, f):
            return model.FLEX_UP[f] <= lim_val 
        DCOPF.max_flex = Constraint(F_up, rule=max_flex_rule)

        def min_flex_rule(model, f):
            return model.FLEX_UP[f] >= 0
        DCOPF.min_flex = Constraint(F_up, rule=min_flex_rule)

        def max_flex_down_rule(model, f):
            return model.FLEX_DOWN[f] >= -lim_val 
        DCOPF.max_flex_down = Constraint(F_down, rule=max_flex_down_rule)

        def min_flex_down_rule(model, f):
            return model.FLEX_DOWN[f] <= 0
        DCOPF.min_flex_down = Constraint(F_down, rule=min_flex_down_rule)

        def flow_limit_rule_old(model, l):
            p = model.FLOW[branch.loc[l, 'F_BUS'], branch.loc[l, 'T_BUS']]
            s= p/pf
            f_bus =  branch.loc[l, 'F_BUS']
            base_kv = bus[bus['BUS_I']==f_bus]['BASE_KV']
            kv_unit = bus[bus['BUS_I']==f_bus]['VM']
            f_bus_v = list(base_kv*kv_unit)[0]
            S_rate =  branch.loc[l, 'RATE_A']
            return s <= S_rate*rate_val - epsilon

        DCOPF.flow_limits = Constraint(branch.index, rule=flow_limit_rule_old)

        # Anti-symmetric flow constraints
        def flow_symmetry_rule(model, i, j):
            return model.FLOW[i, j] == -model.FLOW[j, i]

        DCOPF.flow_symmetry = Constraint(N, N, rule=flow_symmetry_rule)

        # Flow constraints on each branch
        # In DCOPF, line flow is a function of voltage angles
        # @constraint(DCOPF, cLineFlows[l in 1:nrow(branch)],

        baseMVA = 100
        def theta_constraint(model,l):
            return model.FLOW[branch.loc[l, 'F_BUS'], branch.loc[l, 'T_BUS']] == baseMVA*branch.loc[l, 'sus']*(model.THETA[branch.loc[l, 'F_BUS']] - model.THETA[branch.loc[l, 'T_BUS']]) # BR_B for df_combined, b for df_branch

        DCOPF.cons_theta = Constraint(branch.index, rule=theta_constraint)

        options = {
                    "WLSACCESSID": 'df40436a-f4d5-4f1f-91ce-24c28af03452',
                    "WLSSECRET": 'f5bf2af6-91c7-4dfb-8d8f-9a62678e30b7',
                    "LICENSEID": 2583709}
                
        results = pyo.SolverFactory('gurobi_direct', options=options, manage_env=True).solve(DCOPF)
        angles = [value(DCOPF.THETA[n]) for n in N]

        flexibility_up = pd.DataFrame({
            'id': F_up,
            'node': flex_up['node'],
            'price': flex_up['gen_cost'],
            'flex': [value(DCOPF.FLEX_UP[f]) for f in F_up]
        })

        flexibility_down = pd.DataFrame({
            'id': F_down,
            'node': flex_down['node'],
            'price': flex_down['gen_cost'],
            'flex': [value(DCOPF.FLEX_DOWN[f]) for f in F_down]
        })

        flows = {(i, j): value(DCOPF.FLOW[i, j]) for i in N for j in N}

        node = list(flexibility_up['node'])+list(flexibility_down['node'])
        flex_val = list(flexibility_up['flex'])+list(flexibility_down['flex'])
        price_ls = list(flexibility_up['price'])+list(flexibility_down['price'])

        MOL = {}
        MOL['node'] = node
        MOL['flex'] = flex_val
        MOL['price'] = price_ls

        # Return the solution and objective
        output = {
            'flexibility_up': flexibility_up,
            'flexibility_down': flexibility_down,
            'angles': angles,
            'flows': flows,
            'cost': value(DCOPF.obj),
            'status': results.solver.termination_condition,
            'dict_MOL': MOL
        }
        return output, results

    def dcopf_flex_update_without_loss_rate_bf_update_bound(self,step,cf,flex_up, flex_down,pf,rate_val):
        """
        Build and solve the linearized ACOPF optimization model.
        The result are the required upward and downward bid to solve the residual congestion
        The upward and downward bids from the selected BSP has no maximum limit
        """
        
        gen,branch_origin, branch, bus = self.create_gen_bus_branch_34(cf)
        DCOPF = ConcreteModel()
        epsilon = 0 

        # Define sets
        N = bus['BUS_I'].values.tolist()
        F_up = flex_up['id'].values.tolist()
        F_down = flex_down['id'].values.tolist()

        # Decision variables
        DCOPF.FLEX_UP = Var(F_up, domain=NonNegativeReals)
        DCOPF.FLEX_DOWN = Var(F_down)
        DCOPF.FLOW = Var(N, N)
        DCOPF.THETA = Var(N)
        DCOPF.THETA[1].fix(0)

        # Objective function
        DCOPF.obj = Objective(expr=sum(flex_up.loc[f, 'gen_cost'] * DCOPF.FLEX_UP[f] for f in F_up)-sum(flex_down.loc[f, 'gen_cost'] * DCOPF.FLEX_DOWN[f] for f in F_down), sense=minimize)

        def balance_rule(model, i):
            return (sum(gen.loc[gen['bus'] == i, 'PG'])
                    + sum(model.FLEX_UP[f] for f in flex_up.loc[flex_up['node'] == i, 'id']) # upward
                    + sum(model.FLEX_DOWN[f] for f in flex_down.loc[flex_down['node'] == i, 'id']) # downward
                    - bus.loc[bus['BUS_I'] == i, 'PD'].iloc[0]
                    == sum(model.FLOW[i, j] for j in branch.loc[branch['T_BUS'] == i, 'F_BUS']))

        DCOPF.balance = Constraint(N, rule=balance_rule)

        def min_flex_rule(model, f):
            return model.FLEX_UP[f] >= 0
        DCOPF.min_flex = Constraint(F_up, rule=min_flex_rule)

        def min_flex_down_rule(model, f):
            return model.FLEX_DOWN[f] <= 0
        DCOPF.min_flex_down = Constraint(F_down, rule=min_flex_down_rule)

        def flow_limit_rule_old(model, l):
            p = model.FLOW[branch.loc[l, 'F_BUS'], branch.loc[l, 'T_BUS']]
            s= p/pf
            f_bus =  branch.loc[l, 'F_BUS']
            base_kv = bus[bus['BUS_I']==f_bus]['BASE_KV']
            kv_unit = bus[bus['BUS_I']==f_bus]['VM']
            f_bus_v = list(base_kv*kv_unit)[0]
            S_rate =  branch.loc[l, 'RATE_A']
            return s <= S_rate*rate_val - epsilon

        DCOPF.flow_limits = Constraint(branch.index, rule=flow_limit_rule_old)

        # Anti-symmetric flow constraints
        def flow_symmetry_rule(model, i, j):
            return model.FLOW[i, j] == -model.FLOW[j, i]

        DCOPF.flow_symmetry = Constraint(N, N, rule=flow_symmetry_rule)

        # Flow constraints on each branch
        # In DCOPF, line flow is a function of voltage angles
        # @constraint(DCOPF, cLineFlows[l in 1:nrow(branch)],

        baseMVA = 100
        def theta_constraint(model,l):
            return model.FLOW[branch.loc[l, 'F_BUS'], branch.loc[l, 'T_BUS']] == baseMVA*branch.loc[l, 'sus']*(model.THETA[branch.loc[l, 'F_BUS']] - model.THETA[branch.loc[l, 'T_BUS']]) # BR_B for df_combined, b for df_branch

        DCOPF.cons_theta = Constraint(branch.index, rule=theta_constraint)
        
        options = {
            "WLSACCESSID": 'df40436a-f4d5-4f1f-91ce-24c28af03452',
            "WLSSECRET": 'f5bf2af6-91c7-4dfb-8d8f-9a62678e30b7',
            "LICENSEID": 2583709, 
                }        
        results = pyo.SolverFactory('gurobi_direct', options=options, manage_env=True).solve(DCOPF)

        angles = [value(DCOPF.THETA[n]) for n in N]

        flexibility_up = pd.DataFrame({
            'id': F_up,
            'node': flex_up['node'],
            'price': flex_up['gen_cost'],
            'flex': [value(DCOPF.FLEX_UP[f]) for f in F_up]
        })

        flexibility_down = pd.DataFrame({
            'id': F_down,
            'node': flex_down['node'],
            'price': flex_down['gen_cost'],
            'flex': [value(DCOPF.FLEX_DOWN[f]) for f in F_down]
        })

        flows = {(i, j): value(DCOPF.FLOW[i, j]) for i in N for j in N}

        node = list(flexibility_up['node'])+list(flexibility_down['node'])
        flex_val = list(flexibility_up['flex'])+list(flexibility_down['flex'])
        price_ls = list(flexibility_up['price'])+list(flexibility_down['price'])

        MOL = {}
        MOL['node'] = node
        MOL['flex'] = flex_val
        MOL['price'] = price_ls

        # Return the solution and objective
        output = {
            'flexibility_up': flexibility_up,
            'flexibility_down': flexibility_down,
            'angles': angles,
            'flows': flows,
            'cost': value(DCOPF.obj),
            'status': results.solver.termination_condition,
            'dict_MOL': MOL
        }
        return output, results
    
    def dcopf_flex_update_without_loss_rate_bf_update_bound_2(self,step,cf,flex_up, flex_down,pf,rate_val):
        """
        Build and solve the linearized ACOPF optimization model.
        The result are the required upward and downward bid to solve the residual congestion
        The upward and downward bid has no maximum limit and can get from any place in the grid.
        """
        
        gen,branch_origin, branch, bus = self.create_gen_bus_branch_34(cf)
        DCOPF = ConcreteModel()
        epsilon = 1e-5

        # Define sets
        N = bus['BUS_I'].values.tolist()
        DCOPF.FLEX_UP = Var(N, domain=NonNegativeReals)
        DCOPF.FLEX_DOWN = Var(N, domain=NonNegativeReals)
        DCOPF.NET_FLEX = Var(N, domain=Reals)

        DCOPF.FLOW = Var(N, N)
        
        DCOPF.THETA = Var(N)
        DCOPF.THETA[1].fix(0)

        DCOPF.obj = Objective(expr=sum(DCOPF.FLEX_UP[i] + DCOPF.FLEX_DOWN[i] for i in N),sense=minimize)
        DCOPF.net_flex = Constraint(N,rule=lambda m, i: m.NET_FLEX[i] == m.FLEX_UP[i] - m.FLEX_DOWN[i])

        def balance_rule(model, i):
            return (sum(gen.loc[gen['bus'] == i, 'PG']) + model.NET_FLEX[i]
                    - bus.loc[bus['BUS_I'] == i, 'PD'].iloc[0]
                    == sum(model.FLOW[i, j] for j in branch.loc[branch['T_BUS'] == i, 'F_BUS']))

        DCOPF.balance = Constraint(N, rule=balance_rule)

        def flow_limit_rule_old(model, l):
            f_bus =  branch.loc[l, 'F_BUS']
            t_bus = branch.loc[l, 'T_BUS']
            p = model.FLOW[f_bus, t_bus]
            s= p/pf

            base_kv = bus[bus['BUS_I']==f_bus]['BASE_KV']
            kv_unit = bus[bus['BUS_I']==f_bus]['VM']
            f_bus_v = list(base_kv*kv_unit)[0]
            S_rate =  branch.loc[l, 'RATE_A']
            return s <= S_rate*rate_val - epsilon

        DCOPF.flow_limits = Constraint(branch.index, rule=flow_limit_rule_old)

        # Anti-symmetric flow constraints
        def flow_symmetry_rule(model, i, j):
            return model.FLOW[i, j] == -model.FLOW[j, i]

        DCOPF.flow_symmetry = Constraint(N, N, rule=flow_symmetry_rule)

        # Flow constraints on each branch
        # In DCOPF, line flow is a function of voltage angles
        # @constraint(DCOPF, cLineFlows[l in 1:nrow(branch)],

        baseMVA = 100
        def theta_constraint(model,l):
            return model.FLOW[branch.loc[l, 'F_BUS'], branch.loc[l, 'T_BUS']] == baseMVA*branch.loc[l, 'sus']*(model.THETA[branch.loc[l, 'F_BUS']] - model.THETA[branch.loc[l, 'T_BUS']]) # BR_B for df_combined, b for df_branch

        # Relax this constraint to get the amount needed to solve congestion
        DCOPF.cons_theta = Constraint(branch.index, rule=theta_constraint)

        options = {
                            "WLSACCESSID": 'df40436a-f4d5-4f1f-91ce-24c28af03452',
                            "WLSSECRET": 'f5bf2af6-91c7-4dfb-8d8f-9a62678e30b7',
                            "LICENSEID": 2583709, 
                }        
        results = pyo.SolverFactory('gurobi_direct', options=options, manage_env=True).solve(DCOPF)

        angles = [value(DCOPF.THETA[n]) for n in N]

        flexibility_up = pd.DataFrame({
            'node': N,
            'flex': [value(DCOPF.FLEX_UP[f]) for f in N]
        })

        flexibility_down = pd.DataFrame({
            'node': N,
            'flex': [-value(DCOPF.FLEX_DOWN[f]) for f in N]
        })

        flows = {(i, j): value(DCOPF.FLOW[i, j]) for i in N for j in N}

        # Return the solution and objective
        output = {
            'flexibility_up': flexibility_up,
            'flexibility_down': flexibility_down,
            'angles': angles,
            'flows': flows,
            'cost': value(DCOPF.obj),
            'status': results.solver.termination_condition,
        }
        return output, results

    def get_flexibility_use_update(self,cf,step,flexibility_upward,flexibility_downward,pf,rate_val):
        """Return the optimization result and calculate the cost for current step."""
        solution_DCOPF, DCOPF = self.dcopf_flex_update_without_loss_rate(step,cf,flexibility_upward,flexibility_downward,pf,rate_val)
        flow = solution_DCOPF['flows']
        p_3_18 = flow[(3,18)]
        df_MOL_up = solution_DCOPF['flexibility_up']
        df_MOL_down = solution_DCOPF['flexibility_down']
        cost_step =  solution_DCOPF['cost']
        return DCOPF,df_MOL_up,df_MOL_down, p_3_18, cost_step
    
    def get_flexibility_use_update_bf_update_bound(self,cf,step,flexibility_upward,flexibility_downward,pf,rate_val):
        """Return the optimization result (without upper limit) and calculate the cost for current step."""
        solution_DCOPF, DCOPF = self.dcopf_flex_update_without_loss_rate_bf_update_bound(step,cf,flexibility_upward,flexibility_downward,pf,rate_val) #dcopf_flex_update_without_loss_rate_bf_update_bound
        flow = solution_DCOPF['flows']
        p_3_18 = flow[(3,18)]
        df_MOL_up = solution_DCOPF['flexibility_up']
        df_MOL_down = solution_DCOPF['flexibility_down']
        cost_step =  solution_DCOPF['cost']
        return DCOPF,df_MOL_up,df_MOL_down, p_3_18, cost_step

    def get_flexibility_use_update_bf_update_bound_2(self,cf,step,flexibility_upward,flexibility_downward,pf,rate_val):
        """Return the optimization result (without upper and location limit) and calculate the cost for current step."""
        solution_DCOPF, DCOPF = self.dcopf_flex_update_without_loss_rate_bf_update_bound_2(step,cf,flexibility_upward,flexibility_downward,pf,rate_val) #dcopf_flex_update_without_loss_rate_bf_update_bound
        flow = solution_DCOPF['flows']
        p_3_18 = flow[(3,18)]
        df_MOL_up = solution_DCOPF['flexibility_up']
        df_MOL_down = solution_DCOPF['flexibility_down']
        cost_step =  solution_DCOPF['cost']
        return DCOPF,df_MOL_up,df_MOL_down, p_3_18, cost_step

    def get_loading_before_TSO_use(self,step,tm,pf,mp,mpc,cf):
        """Return the loading of the selected line before TSO activate aFRR service."""
        df1 = pd.DataFrame(mpc['bus'], columns=cf.bus.columns)
        loading_ls = []
        # dict_gen_load_tm = loaded_dict[tm]
        sol = self.update_sol(self.sol_origin,self.load_dict,self.gen_dict,self.dict_gen_load_tm)
        result = mp.runpf(sol,verbose=False)
        cf = CaseFrames(result)

        for i in range(len(cf.branch)):
            p_f = cf.branch['PF'][i+1]
            f_bus = cf.branch['F_BUS'][i+1]
            t_bus = cf.branch['T_BUS'][i+1]
            base_kv = cf.bus[cf.bus['BUS_I']==f_bus]['BASE_KV']
            kv_unit = cf.bus[cf.bus['BUS_I']==f_bus]['VM']

            f_bus_v = list(base_kv*kv_unit)[0]
            rate_a = cf.branch['RATE_A'][i+1]

            loading = abs(p_f)/pf/(rate_a)
            if f_bus ==3 and t_bus == 18:
                loading_ls.append(loading)
        return loading_ls,sol

    def power_flow_calculation(self,mp,mpc):
        opt = mp.mpoption('verbose',0, 'out.all',0)
        result = mp.runpf(mpc,opt)
        return result

    def calculate_q(self,p, pf):
        """Calculate reactive power from active power and original power factor."""
        if pf == 0:
            q = 0
        else:
            q = p*np.sqrt(1-pf**2)/pf
        return q

    def check_congestion_update(self,sol,pf, rate_val,flag):
        '''
        Check if congestion occur
        '''
        cf = CaseFrames(sol)
        count = 0
        name_ls = []
        loading_ls = []
        base_MVA_ls = []
        name_ls_2 = []
        loading_ls_2 = []
        base_MVA_ls_2 = []
        ls_vol = []
        base_MVA = 100
        dict_vol = {}
        for i in range(len(cf.branch)):
            f_bus = cf.branch['F_BUS'][i+1]
            bus_name_index = cf.bus[cf.bus['BUS_I']==f_bus].index
            base_kv = cf.bus[cf.bus['BUS_I']==f_bus]['BASE_KV']
            kv_unit = cf.bus[cf.bus['BUS_I']==f_bus]['VM']
            ls_vol.append(kv_unit.iloc[0])
            f_bus_v = list(base_kv*kv_unit)[0]
            t_bus = cf.branch['T_BUS'][i+1]
            rate_a = cf.branch['RATE_A'][i+1]
            p_f = cf.branch['PF'][i+1]
            q_f = cf.branch['QF'][i+1]
            # line_index = sol['branch'][line_index][COLUMNS['branch'].index('RATE_A')]

            I = p_f/pf/f_bus_v

            s = math.sqrt(pow(I.real,2)+pow(I.imag,2))
            loading = abs(p_f)/pf/(rate_a) 

            if loading>rate_val:
                count += 1

            # if f_bus ==3 and t_bus == 18: # line_index = 160, i=line index
            if i == self.line_index:
                name_ls.append(i)
                loading_ls.append(loading)
                base_MVA_ls.append(base_MVA)

            if i == self.line_index_2: # 164 (f_bus == 2 and t_bus == 86) or (f_bus == 86 and t_bus == 2): # line_index = 160
                name_ls_2.append(i)
                loading_ls_2.append(loading)
                base_MVA_ls_2.append(base_MVA) 

        loading_dict_1 = {'line_name':name_ls,'loading':loading_ls,'base_MVA':base_MVA_ls}
        loading_dict_2 = {'line_name':name_ls_2,'loading':loading_ls_2,'base_MVA':base_MVA_ls_2}

        if count >0:
            state = 'Yellow'
        else:
            state = 'Green'
        return state, loading_dict_1, loading_dict_2

    def update_load_new_step_up_and_down(self,df_MOL_up,df_MOL_down,mp,mpc_ori,cf,pf, flag,line_index):
        '''
        Check loading after updated the current load/gen + flex up/down
        '''

        mpc = mpc_ori.copy()
        df1 = pd.DataFrame(mpc['gen'], columns=cf.gen.columns)
        df2 = pd.DataFrame(mpc['bus'], columns=cf.bus.columns)
        
        index_bus_ls_up = []
        index_bus_ls_dn = []
        for node in list(df_MOL_up['node']):
            # index_bus = df1[df1['GEN_BUS']==float(node)].index[0]
            flex_val_up = df_MOL_up.loc[df_MOL_up['node']==node,'flex'].values[0]
            # p = mpc['gen'][index_bus][COLUMNS['gen'].index('PG')]
            # p_new = p + flex_val_up
            # q = self.calculate_q(p_new,pf)
            # mpc['gen'][index_bus][COLUMNS['gen'].index('PG')] = p_new
            # mpc['gen'][index_bus][COLUMNS['gen'].index('QG')] = q
            # index_bus_ls_up.append(index_bus)

            # This code change from the original code
            index_bus = df2[df2['BUS_I']==float(node)].index[0]
            # flex_val_down = df_MOL_down.loc[df_MOL_down['node']==node,'flex'].values[0]
            p = mpc['bus'][index_bus][COLUMNS['bus'].index('PD')]
            p_new = p - flex_val_up
            q = self.calculate_q(p_new,pf)
            mpc['bus'][index_bus][COLUMNS['bus'].index('PD')] = p_new
            mpc['bus'][index_bus][COLUMNS['bus'].index('QD')] = q
            index_bus_ls_up.append(index_bus)
        for node in list(df_MOL_down['node']):
            index_bus = df2[df2['BUS_I']==float(node)].index[0]
            flex_val_down = df_MOL_down.loc[df_MOL_down['node']==node,'flex'].values[0]
            p = mpc['bus'][index_bus][COLUMNS['bus'].index('PD')]
            p_new = p - flex_val_down
            q = self.calculate_q(p_new,pf)
            mpc['bus'][index_bus][COLUMNS['bus'].index('PD')] = p_new
            mpc['bus'][index_bus][COLUMNS['bus'].index('QD')] = q
            index_bus_ls_dn.append(index_bus)

        sol = mp.runpf(mpc, verbose=False)
        cf_check = CaseFrames(sol)
        new_kW = sol['branch'][line_index][COLUMNS['branch'].index('PF')]
        rated = sol['branch'][line_index][COLUMNS['branch'].index('RATE_A')]

        f_bus = cf_check.branch['F_BUS'][line_index]
        t_bus = cf_check.branch['T_BUS'][line_index]
        base_kv = cf_check.bus[cf_check.bus['BUS_I']==f_bus]['BASE_KV']
        kv_unit = cf_check.bus[cf_check.bus['BUS_I']==f_bus]['VM']
        f_bus_v = list(base_kv*kv_unit)[0]
        p_f = new_kW
        s= p_f/pf
        loading_56 =  s/(rated)
        return sol ,loading_56

    def up_date_MOL(self,df1,df2):
        df2['node_adjusted'] = df2['node']
        merged_df = pd.merge(df2, df1, left_on='node_adjusted', right_on='node', how='left')
        merged_df['volume'] = merged_df['volume'] + merged_df['flex'].fillna(0)
        merged_df = merged_df.drop(columns=['node_adjusted', 'node_y', 'flex'])
        merged_df = merged_df.rename(columns={'node_x': 'node'})
        return merged_df


    def create_gen_bus_branch_34(self,cf):
        df_gen_14 = cf.gen.copy()
        df_gen_14.rename(columns={'GEN_BUS':'bus','PMAX':'pmax','PMIN':'pmin'},inplace=True)
        df_gen_14['id'] = df_gen_14.index
        demand = sum(list(cf.bus['PD']))
        gen = sum(list(cf.gen['PG'][1:]))
        gen_slack = demand - gen
        df_gen_14.loc[1,'PG'] = gen_slack
        # Create new df_bus
        df_branch = cf.branch.copy()
        df_branch_ori = cf.branch.copy()
        df_branch['from_bus'] = df_branch_ori['T_BUS']
        df_branch['T_BUS'] = df_branch_ori['F_BUS']
        df_branch['PF'] = df_branch_ori['PT']
        df_branch['PT'] = df_branch_ori['PF']
        df_branch['QF'] = df_branch_ori['QT']
        df_branch['QT'] = df_branch_ori['QF']
        df_branch.drop(columns=['F_BUS'], inplace=True)
        df_branch.rename(columns={'from_bus':'F_BUS'}, inplace=True)
        df_branch = df_branch[['T_BUS', 'F_BUS', 'BR_R', 'BR_X', 'BR_B', 'RATE_A', 'RATE_B', 'RATE_C', 'TAP',
            'SHIFT', 'BR_STATUS', 'ANGMIN', 'ANGMAX','PF', 'QF', 'PT',
            'QT']]
        df_combined = pd.concat([df_branch_ori,df_branch])
        df_combined.index = range(1, len(df_combined)+1)
        df_combined['sus'] = df_combined['BR_X']/(pow(df_combined['BR_X'],2)+pow(df_combined['BR_R'],2))

        df_bus_new = cf.bus
        return df_gen_14,df_branch_ori, df_combined, df_bus_new

    def up_date_load(self,mpc_ori,cf,flexibility):
        mpc = copy.deepcopy(mpc_ori)
        # vì trong buy_vol đã tính đến lượng aFRR rồi, 
        # nên update load với new flex = lượng loading hiện tại trừ lượng giảm so với MOL origin
        df1 = pd.DataFrame(mpc['gen'], columns=cf.gen.columns)
        df2 = pd.DataFrame(mpc['bus'], columns=cf.bus.columns)

        df_gen = cf.gen
        df_load = cf.bus
        for j in list(flexibility['node']):
            # print(j, flexibility[flexibility['node']==j])
            flex_val = flexibility[flexibility['node']==j]['volume'].values[0] # MW
            type_flex = flexibility[flexibility['node']==j]['type'].values[0]
            origin_flexval = self.origin_flexval[self.origin_flexval['node']==j]['volume'].values[0]
            
            if type_flex == 'upward':
                # old_p_gen = df_gen.loc[df_gen['GEN_BUS']==j,'PG'].values[0]
                # p = old_p_gen - (origin_flexval- flex_val)#+  flex_val
                # q = self.calculate_q(p,self.pf)
                # # index_bus = df_gen[df_gen['GEN_BUS']==float(j)].index[0]-1
                # index_bus = df1[df1['GEN_BUS']==float(j)].index[0]
                # # print('-----in update load, upward, node, index_bus:', j, index_bus)
                # mpc['gen'][index_bus][COLUMNS['gen'].index('PG')] = p
                # mpc['gen'][index_bus][COLUMNS['gen'].index('QG')] = q

                # Different from original code
                old_p_load = df_load.loc[df_load['BUS_I']==j,'PD'].values[0]
                p = old_p_load + (origin_flexval - flex_val)
                q = self.calculate_q(p,self.pf)
                index_bus = df2[df2['BUS_I']==float(j)].index[0]
                mpc['bus'][index_bus][COLUMNS['bus'].index('PD')] = p
                mpc['bus'][index_bus][COLUMNS['bus'].index('QD')] = q
            else:
                old_p_load = df_load.loc[df_load['BUS_I']==j,'PD'].values[0]
                p = old_p_load + (origin_flexval - flex_val)#-  flex_val
                q = self.calculate_q(p,self.pf)
                index_bus = df2[df2['BUS_I']==float(j)].index[0]
                mpc['bus'][index_bus][COLUMNS['bus'].index('PD')] = p
                mpc['bus'][index_bus][COLUMNS['bus'].index('QD')] = q

        sol = self.mp.runpf(mpc, verbose=False)
        cf = CaseFrames(sol)
        line_index = self.line_index
        f_b = sol['branch'][line_index][COLUMNS['branch'].index('F_BUS')]
        t_b = sol['branch'][line_index][COLUMNS['branch'].index('T_BUS')]
        new_kW = sol['branch'][line_index][COLUMNS['branch'].index('PF')]
        rated = sol['branch'][line_index][COLUMNS['branch'].index('RATE_A')]
        
        loading_line = abs(new_kW)/self.pf/(rated)
        # print('-----------in update_load, fb, tb, loading_line:', f_b, t_b, loading_line)
        return cf, sol, loading_line, mpc

    # def update_bound_new(self,step,tm,df_MOL_by_node,m, cf,pf, rate_val):
    #     # Gradually reduce boundary
    #     # df_MOL_by_node = df_MOL_by_node.reset_index()
    #     self.origin_flexval = df_MOL_by_node.copy()
    #     line_index = 160

    #     for i in range(2,6):
    #         dict_gen_load_tm = self.loaded_dict[tm]
    #         # get original loading at that step (similar get_loading_before_TSO_use)
    #         sol_T = self.update_sol(self.sol_origin,self.load_dict,self.gen_dict,dict_gen_load_tm)
    #         cf_34_step = CaseFrames(sol_T)
    #         mpc_new = self.update_eprogram_rt(sol_T,cf_34_step,self.buy_rt_1,self.buy_rt_2, self.brp_location)
    #         cf_new = CaseFrames(mpc_new) # sol_T
    #         # update load/gen with MOL from TSO
    #         cf,sol,loading_line,mpc_update = self.up_date_load(mpc_new,cf_new,df_MOL_by_node)
    #         # new_mol, mpc_update = self.update_load_new_step(df_MOL_by_node,mpc_new,cf_new)
            
    #         # mol, mpc_update = self.update_load_new_step(df_MOL_by_node, mpc_new, cf_new)
    #         # sol = self.mp.runpf(mpc_update, verbose=False)
    #         # cf = CaseFrames(sol)

    #         # state, loading, loading_2 = self.check_congestion_update(sol,pf, rate_val,1)
    #         #########################################
    #         try:
    #             # After update load with new value of MOL, check with ACOPF to see how many flexibility is needed to solve the congestion caused by the new MOL
    #             DCOPF, df_MOL_up,df_MOL_down,p_3_18,cost_step = self.get_flexibility_use_update(cf,step,self.flexibility_upward,self.flexibility_downward,pf,rate_val)
    #             # print('0. Loading from DCOPF in update_bound_new: ', p_3_18/pf/6.81995)
    #             # df_MOL_up,df_MOL_down ở đây là lượng DSO cần dùng để solve congestion trên dữ liệu đã update load/gen + lượng flex TSO đã dùng
    #             status = DCOPF.solver.status
    #             termination_condition = DCOPF.solver.termination_condition

    #             if status == SolverStatus.ok and termination_condition == TerminationCondition.optimal:
    #                 # check again in Matpower if using flexibility from ACOPF is effective or not, if yes (green) just break, if no, device MOL vol by i
    #                 sol,loading_56 = self.update_load_new_step_up_and_down(df_MOL_up,df_MOL_down,m,mpc_update,cf,pf,1,line_index)
    #                 # state, loading, loading_2 = self.check_congestion_update(sol,pf, rate_val,0)
    #                 if loading_56 < rate_val:
    #                     state = 'Green'
    #                 else:
    #                     state = 'Yellow'
    #                 print('1. In try: i, state, loading in update_load_up_and_down, loading in check congestion: ',i,state, loading_56, '\n', df_MOL_up['flex'],'\n', df_MOL_down['flex'])
                    
    #                 if state == 'Green': break
    #                 else: df_MOL_by_node['volume'] = df_MOL_by_node['volume']*(1/i)
    #         except: 
    #             # ACOPF is infeasible, unable to find value to solve all the congestion
    #             df_MOL_by_node['volume'] = df_MOL_by_node['volume']*(1/i)
    #             state = 'Yellow'
    #             df_MOL_up = df_MOL_by_node[df_MOL_by_node['type']=='upward'].reset_index()
    #             df_MOL_down = df_MOL_by_node[df_MOL_by_node['type']=='downward'].reset_index()
    #             df_MOL_up['flex'] = df_MOL_up['volume']*(0)
    #             df_MOL_down['flex'] = df_MOL_down['volume']*(0)
    #             df_MOL_up = df_MOL_up.drop(['volume','type'],axis=1) 
    #             df_MOL_down = df_MOL_down.drop(['volume','type'],axis=1) 
    #         ##########################################
    #         if i == 5 and state != 'Green':
    #             # Reset MOL to 0
    #             df_MOL_by_node['volume'] = df_MOL_by_node['volume']*(0)
    #             sol_T = self.update_sol(self.sol_origin,self.load_dict,self.gen_dict,dict_gen_load_tm)
    #             cf_34_step = CaseFrames(sol_T)
    #             mpc_new = self.update_eprogram_rt(sol_T,cf_34_step,self.buy_rt_1,self.buy_rt_2, self.brp_location)
    #             cf_new = CaseFrames(mpc_new) # sol_T
    #             cf,sol,loading_line,mpc_update = self.up_date_load(mpc_new,cf_new,df_MOL_by_node)
                
    #             # mol, mpc_update = self.update_load_new_step(df_MOL_by_node, mpc_new, cf_new)
    #             # sol = self.mp.runpf(mpc_update, verbose=False)
    #             # cf = CaseFrames(sol)

    #             # Cập nhật lại lượng load/gen mới với lượng flex DSO dùng để solve congestion khi MOL bị clear hoàn toàn
    #             sol,loading_56 = self.update_load_new_step_up_and_down(df_MOL_up,df_MOL_down,m,mpc_update,cf,pf,1,line_index)
    #             # print('2. (If green, similar to 1) Loading after update flex, i:',i, loading_56, '\n', df_MOL_up['flex'],'\n', df_MOL_down['flex'])
        
    #             if loading_56 < rate_val:
    #                 state = 'Green'
    #             else:
    #                 state = 'Yellow'
    #             # state, loading, loading_2 = self.check_congestion_update(sol,pf, rate_val,1)
                
    #             cost_step = 0
    #             # sau 5 vòng lặp reset MOL vol về 0, lúc này output của DSO model = 0, chỉ solve congestion do MOL gây ra thôi, nếu MOL ==0 thì k tính nữa.
    #             # df_MOL_up = df_MOL_by_node[df_MOL_by_node['type']=='upward'].reset_index()
    #             # df_MOL_down = df_MOL_by_node[df_MOL_by_node['type']=='downward'].reset_index()
    #             # df_MOL_up['flex'] = df_MOL_up['volume']*(0)
    #             # df_MOL_down['flex'] = df_MOL_down['volume']*(0)
    #             # df_MOL_up = df_MOL_up.drop(['volume','type'],axis=1) #,'name'
    #             # df_MOL_down = df_MOL_down.drop(['volume','type'],axis=1) #,'name'
        
    #     ls_cost_TSO_new = list(df_MOL_by_node['volume']*df_MOL_by_node['price'])
    #     cost_TSO_new = sum([abs(num) for num in ls_cost_TSO_new])
        

    #     # Combine all the volume TSO use and volume DSO use (check again is the new use from DSO+ DSOis satisfy the limit up and down)
    #     merged_df_up = self.up_date_MOL(df_MOL_up,df_MOL_by_node.reset_index())
    #     merged_df_2 = self.up_date_MOL(df_MOL_down,merged_df_up)

        
    #     state, loading, loading_2 = self.check_congestion_update(sol,pf, rate_val,0)
        
    #     print('2.1   Loading after update flex and loading from check_congestion_update: ', loading_56, loading)
    #     # Kiểm tra lại nếu k giới hạn boundary thì lượng RESIDUAL congestion cần bao nhiêu để xử lý
    #     # ==> tính lượng DSO cần dùng khi không giới hạn boundary trên dữ liệu đã update lượng flex DSO dùng trước đó để solve congestion (bị giới hạn boundary) và reduce boundary?
    #     cf_new = CaseFrames(sol)
    #     DCOPF, df_MOL_up_no_coor,df_MOL_down_no_coor,p_3_18,cost_step_no_coor = self.get_flexibility_use_update_bf_update_bound(cf_new,step,self.flexibility_upward,self.flexibility_downward,pf,rate_val)
    #     print('3. In update_bound_new, i, loading, final TSO MOL, df_MOL_up, df_MOL_dn, df_MOL_up_no_coor: ',i, loading, df_MOL_by_node, df_MOL_up, df_MOL_down, df_MOL_up_no_coor)
    #     return state,merged_df_2, loading, cost_step,cost_TSO_new, df_MOL_by_node, df_MOL_up, df_MOL_down, df_MOL_up_no_coor # thêm df_MOL_dn để lấy ra ở combine đưa vào input ở check loading

    def update_bound_new(self,step,mpc_ori,df_MOL_by_node,m, cf_ori,pf, rate_val):
        '''
        Gradually reduce boundary until the acopf feasible
        Before reduce the flexibility bid, check if this reduction improve or worsen the congestion issue.
        If loading after reduce increase, keep the original value, otherwise reduce the bid volume.
        After 5 iterations, the MOL is reset to 0.
        '''
        
        self.origin_flexval = df_MOL_by_node.copy()
        line_index = self.line_index
        for i in range(2,6):
            mpc_new = copy.deepcopy(mpc_ori)
            cf_new = copy.deepcopy(cf_ori) 
            # update load/gen with MOL from TSO
            cf,sol,loading_line,mpc_update = self.up_date_load(mpc_new,cf_new,df_MOL_by_node)
            
            # Check if reduce MOL leading to higher loading, break
            if i==2 : 
                df_MOL_test = copy.deepcopy(df_MOL_by_node)
                df_MOL_test['volume'] = df_MOL_test['volume']/2
                cf_,sol_,loading_line_,mpc_update_ = self.up_date_load(mpc_new,cf_new,df_MOL_test)
                if loading_line_ >= loading_line: 
                    state = 'Yellow'
                    df_MOL_up = df_MOL_by_node[df_MOL_by_node['type']=='upward'].reset_index()
                    df_MOL_down = df_MOL_by_node[df_MOL_by_node['type']=='downward'].reset_index()
                    df_MOL_up['flex'] = df_MOL_up['volume']*(0)
                    df_MOL_down['flex'] = df_MOL_down['volume']*(0)
                    df_MOL_up = df_MOL_up.drop(['volume','type'],axis=1) 
                    df_MOL_down = df_MOL_down.drop(['volume','type'],axis=1)
                    loading_56 = loading_line
                    cost_step = 0
                    break
                else:
                    df_MOL_by_node['volume'] = df_MOL_by_node['volume']*(1/i)
                    cf,sol,loading_line,mpc_update = self.up_date_load(mpc_new,cf_new,df_MOL_by_node)

            try:
                # After update load with new value of MOL, check with ACOPF to see how many flexibility is needed to solve the congestion caused by the new MOL
                DCOPF, df_MOL_up,df_MOL_down,p_3_18,cost_step = self.get_flexibility_use_update(cf,step,self.flexibility_upward,self.flexibility_downward,pf,rate_val)
                status = DCOPF.solver.status
                termination_condition = DCOPF.solver.termination_condition

                if status == SolverStatus.ok and termination_condition == TerminationCondition.optimal:
                    # check again in Matpower if using flexibility from ACOPF is effective or not, if yes (green) just break, if no, device MOL vol by i
                    sol,loading_56 = self.update_load_new_step_up_and_down(df_MOL_up,df_MOL_down,m,mpc_update,cf,pf,1,line_index)
                        
                    if loading_56 < rate_val:
                        state = 'Green'
                    else:
                        state = 'Yellow'
                    print('1. In try: i, state, loading in update_load_up_and_down, loading in check congestion: ',i,state, loading_56, '\n', df_MOL_up['flex'],'\n', df_MOL_down['flex'])
                    
                    if state == 'Green': break
                    else: df_MOL_by_node['volume'] = df_MOL_by_node['volume']*(1/i)
            except: 
                # ACOPF is infeasible, unable to find value to solve all the congestion
                df_MOL_by_node['volume'] = df_MOL_by_node['volume']*(1/i)
                state = 'Yellow'
                df_MOL_up = df_MOL_by_node[df_MOL_by_node['type']=='upward'].reset_index()
                df_MOL_down = df_MOL_by_node[df_MOL_by_node['type']=='downward'].reset_index()
                df_MOL_up['flex'] = df_MOL_up['volume']*(0)
                df_MOL_down['flex'] = df_MOL_down['volume']*(0)
                df_MOL_up = df_MOL_up.drop(['volume','type'],axis=1) 
                df_MOL_down = df_MOL_down.drop(['volume','type'],axis=1) 
            
            if i == 5 and state != 'Green':
                mpc_new = copy.deepcopy(mpc_ori)
                cf_new = copy.deepcopy(cf_ori)
                cf,sol,loading_line,mpc_update = self.up_date_load(mpc_new,cf_new,df_MOL_by_node)
                sol,loading_56 = self.update_load_new_step_up_and_down(df_MOL_up,df_MOL_down,m,mpc_update,cf,pf,1,line_index)

                if loading_56 < rate_val:
                    state = 'Green'
                else:
                    state = 'Yellow'
                cost_step = 0

        ls_cost_TSO_new = list(df_MOL_by_node['volume']*df_MOL_by_node['price'])
        cost_TSO_new = sum([abs(num) for num in ls_cost_TSO_new])

        # Combine all the volume TSO use and volume DSO use (check again is the new use from DSO+ DSOis satisfy the limit up and down)
        merged_df_up = self.up_date_MOL(df_MOL_up,df_MOL_by_node.reset_index())
        merged_df_2 = self.up_date_MOL(df_MOL_down,merged_df_up)
        state, loading, loading_2 = self.check_congestion_update(sol,pf, rate_val,0)

        # Check if without upper limit, how much flexibility needed to solve RESIDUAL congestion 
        cf_new = CaseFrames(sol)
        
        try:
            DCOPF, df_MOL_up_no_coor,df_MOL_down_no_coor,p_3_18,cost_step_no_coor = self.get_flexibility_use_update_bf_update_bound(cf_new,step,self.flexibility_upward,self.flexibility_downward,pf,rate_val)
        except:
            DCOPF, df_MOL_up_no_coor,df_MOL_down_no_coor,p_3_18,cost_step_no_coor = self.get_flexibility_use_update_bf_update_bound_2(cf_new,step,self.flexibility_upward,self.flexibility_downward,pf,rate_val)

        return state,merged_df_2, loading, cost_step,cost_TSO_new, df_MOL_by_node, df_MOL_up, df_MOL_down, df_MOL_up_no_coor 

    def update_eprogram_rt(self,sol_origin,cf,vol_df):
        '''
        Update BRP RT volume
        '''
        mpc = copy.deepcopy(sol_origin) 
        cf = CaseFrames(mpc)
        df_load = cf.bus
        bus_col = COLUMNS['bus'].index('BUS_I')

        for j in list(vol_df['node']):
            buy_vol = vol_df[vol_df['node']==j]['volume'].values[0]
            old_p_load = df_load.loc[df_load['BUS_I']==j,'PD'].values[0]
            p =  - buy_vol + old_p_load 
            q = self.calculate_q(p,self.pf)
  
            # index_bus = j-1
            matches = np.where(mpc['bus'][:, bus_col] == j)[0]
            if len(matches) == 0:
                raise ValueError(f"Bus {j} not found in MATPOWER case")
            index_bus = matches[0]

            mpc['bus'][index_bus][COLUMNS['bus'].index('PD')] = p
            mpc['bus'][index_bus][COLUMNS['bus'].index('QD')] = q
        return mpc
    
    def update_eprogram_separate(self,sol_origin,cf,contracted_vol,brp_dict):
        '''
        Update BRP DA volume
        '''
        brp_dict['volume'] = [contracted_vol]*len(brp_dict['id'])
        df_buy = pd.DataFrame(brp_dict)
        mpc = copy.deepcopy(sol_origin)
        cf = CaseFrames(mpc)
        df_load = cf.bus
        bus_col = COLUMNS['bus'].index('BUS_I')

        for j in list(df_buy['node']):
            buy_vol = df_buy[df_buy['node']==j]['volume'].values[0]
            old_p_load = df_load.loc[df_load['BUS_I']==j,'PD'].values[0]
            p = - buy_vol + old_p_load # -  flex_val
            q = self.calculate_q(p,self.pf)
            
            # index_bus = j-1
            matches = np.where(mpc['bus'][:, bus_col] == j)[0]
            if len(matches) == 0:
                raise ValueError(f"Bus {j} not found in MATPOWER case")
            index_bus = matches[0]

            mpc['bus'][index_bus][COLUMNS['bus'].index('PD')] = p
            mpc['bus'][index_bus][COLUMNS['bus'].index('QD')] = q
        return mpc
    
    def update_load_new_step(self,MOL_step,sol_origin,cf_ori):
        '''
        Update the network model with the MOL from TSO
        '''
        df_MOL = pd.DataFrame(MOL_step)
        df_MOL_by_node = df_MOL
        mpc = sol_origin.copy()
        cf = CaseFrames(mpc)
        df1 = pd.DataFrame(mpc['gen'], columns=cf.gen.columns)
        df2 = pd.DataFrame(mpc['bus'], columns=cf.bus.columns)
        
        for j,node in enumerate(MOL_step['node']): 
            # update new value base on the MOL
            if df_MOL_by_node['volume'].iloc[j]!=0:
                if df_MOL_by_node['type'].iloc[j] == 'upward':
                    index_bus = df1[df1['GEN_BUS']==float(node)].index[0]
                    old_kW = mpc['gen'][index_bus][COLUMNS['gen'].index('PG')]
                    new_kW = old_kW + df_MOL_by_node['volume'].iloc[j] 
                    new_kvar = self.calculate_q(new_kW,self.pf)
                    mpc['gen'][index_bus][COLUMNS['gen'].index('PG')] = new_kW
                    mpc['gen'][index_bus][COLUMNS['gen'].index('QG')] = new_kvar
                else:
                    index_bus = df2[df2['BUS_I']==float(node)].index[0]
                    old_kW = mpc['bus'][index_bus][COLUMNS['bus'].index('PD')]
                    
                    old_kvar = mpc['bus'][index_bus][COLUMNS['bus'].index('QD')]
                    new_kW = old_kW - df_MOL_by_node['volume'].iloc[j] 
                    new_kvar = self.calculate_q(new_kW,self.pf)

                    mpc['bus'][index_bus][COLUMNS['bus'].index('PD')] = new_kW
                    mpc['bus'][index_bus][COLUMNS['bus'].index('QD')] = new_kvar

        return df_MOL_by_node,mpc

    def update_sol(self,sol_origin,load_dict,gen_dict,dict_gen_load_tm):
        '''
        sol_origin is the network case with data from initial time step.
        This function update the generation and demand measurent data for the corresponding time step.
        '''
        for i,bus_i in enumerate(list(sol_origin.bus[:,0])):
            load_names = [key for key, val in load_dict.items() if val == bus_i]
            # print('----load_names: ', load_names)
            p_d = 0
            q_d = 0
            for name in load_names:
                p_d += dict_gen_load_tm[name][0]
                q_d += dict_gen_load_tm[name][1]
            sol_origin.bus[i][2] = p_d
            sol_origin.bus[i][3] = q_d

        for i,bus_i in enumerate(sol_origin.gen[:-1,0]): # neglate gen at bus 1
            gen_names = [key for key, val in gen_dict.items() if val == bus_i]
            # print('----gen_names: ', i,bus_i, gen_names)
            pg = qg = 0
            for name in gen_names:
                pg += dict_gen_load_tm[name][0]
                qg += dict_gen_load_tm[name][1]
            sol_origin.gen[i][1] = pg
            sol_origin.gen[i][2] = qg
        return sol_origin

    def DSO_validate(self,MOL_step,step,tm,pf, rate_val,cf,mpc,state):
        """
        DSO use the MOL that TSO created to updated with the (forcasted) demand for each step
        - Calculate power flow with new demand value
        - Check congestion issue, using linearized acopf to determine flexibility value that DSO need to resolve congestion
        - Update the boundary limit if acopf is not feasible
        """
        # update loading with flexibility from MOL
        df_MOL_by_node = pd.DataFrame(MOL_step)
        mpc_new = copy.deepcopy(mpc) 
        ls_cost_TSO_new = list(df_MOL_by_node['volume']*df_MOL_by_node['price'])
        cost_TSO_step_new = sum([abs(num) for num in ls_cost_TSO_new])

        # calculation power flow
        sol = self.power_flow_calculation(self.mp,mpc_new)
        df_bound_new = df_MOL_by_node
        # check congestion after TSO use
        df_MOL_up = pd.DataFrame()
        df_MOL_down = pd.DataFrame()
        df_MOL_up_no_coor = pd.DataFrame()
        df_MOL_up_res = pd.DataFrame()

        if state == 'Green':
            output = 1
            new_volume = []
            new_loading = []
            dict_MOL_step = MOL_step
            cost_step = 0
        else:
            output = 0
            df_MOL_new = pd.DataFrame(MOL_step) 
            cf_new = CaseFrames(sol) 
            state, df_MOL, loading, cost_step, cost_TSO_step_new, df_bound_new, df_MOL_up, df_MOL_down, df_MOL_up_res = self.update_bound_new(step,sol,df_MOL_new,self.mp,cf_new,pf, rate_val)
            
            try:
                DCOPF, df_MOL_up_no_coor,df_MOL_down_no_coor,p_3_18,cost_step_no_coor = self.get_flexibility_use_update_bf_update_bound(cf_new,step,self.flexibility_upward,self.flexibility_downward,pf,rate_val)
            except:
                DCOPF, df_MOL_up_no_coor,df_MOL_down_no_coor,p_3_18,cost_step_no_coor = self.get_flexibility_use_update_bf_update_bound_2(cf_new,step,self.flexibility_upward,self.flexibility_downward,pf,rate_val)

            vol = list(df_MOL['volume'])
            price = list(df_MOL['price'])
            type = list(df_MOL['type'])
            node = list(df_MOL['node'])
            
            dict_MOL_step = {'volume':vol,'price':price,'node':node,'type':type}

            new_volume = list(df_MOL['volume'])
            new_loading = loading['loading'] 

        return new_loading, dict_MOL_step, cost_step, cost_TSO_step_new, df_bound_new, df_MOL_up,df_MOL_down, df_MOL_up_no_coor, df_MOL_up_res
    
    def main(self):
        print('--------------line index in dso:', self.line_index)
        step = self.step
        tm = self.tm
        year = self.year
        month = self.month
        day = self.day

        mpc = self.sol_origin #self.mp.loadcase(self.path_case, verbose=False)
        # print('-------mpc in dso main:', mpc)
        opt = self.mp.mpoption('verbose',0, 'out.all',0)
        sol_ori = self.mp.runpf(mpc,opt) 
        cf_ori = CaseFrames(sol_ori)
        hour_now = tm.hour
        tm_new =  pd.Timestamp(f"{year}-{month}-{day} {hour_now}:00")

        ori_loading,sol_step = self.get_loading_before_TSO_use(step,tm_new,self.pf,self.mp,mpc,cf_ori)
        sol_step_pf = self.m.runpf(sol_step, verbose=False)
        cf_step = CaseFrames(sol_step_pf)

        # Update gen/load data at selected node with BRP RT volume
        # Loading calculated from contracted amount
        mpc_contracted = self.update_eprogram_separate(sol_step,cf_step,self.buy_DA, self.brp_location)
        sol_contracted = self.m.runpf(mpc_contracted, verbose=False)
        state,line_data_contract, line_data_2_contract = self.check_congestion_update(sol_contracted,self.pf,self.rate_val,0)
        loading_contracted = line_data_contract['loading'][0]
        mpc_update = self.update_eprogram_rt(sol_step,cf_step,self.vol_df) 
        sol_rt = self.m.runpf(mpc_update, verbose=False) # why mpc_contracted ???
        state,line_data_rt, line_data_2_rt = self.check_congestion_update(sol_rt,self.pf,self.rate_val,0)
        loading_before_afrr = line_data_rt['loading'][0]
            
        # mpc_update is output after update loading at current step with BRP volume, then is sent to DSO for validate with MOL from TSO
        new_loading, new_MOL, cost_step, cost_TSO_step_new, df_bound_new, df_MOL_up, df_MOL_down, df_MOL_up_no_coor, df_MOL_up_no_coor_res = self.DSO_validate(self.MOL_step,
                                                                                                                                                                    step,
                                                                                                                                                                    tm_new,
                                                                                                                                                                    self.pf,
                                                                                                                                                                    self.rate_val,
                                                                                                                                                                    cf_ori,
                                                                                                                                                                    mpc_update,
                                                                                                                                                                    state)
        dict_new_bound = list(df_bound_new['volume'])
        dict_MOL = new_MOL

        # new_loading: loading after update MOL and used flexibility from DSO (when DSO flexibility is limited to the same BSP as TSO, residual congestion may persit)
        # df_MOL_up_no_coor: flexibility that DSO need to solve all congestion without upper limit (assume no coordination)
        # df_MOL_up: flexibility that DSO need to solve residual congestion when validation
        # df_MOL_up_res: if after 5 iteration, MOL is reset to 0, residual congestion still occur, this flexibility is used by DSO to solve residual congestion (without upper limit)
        dict_res = {
            'line_data': line_data_rt, 
            'line_data_2': line_data_2_rt, 
            'ori_loading': ori_loading,
            'loading_contracted': loading_contracted,
            'loading_before_afrr': loading_before_afrr,
            'new_loading': new_loading,
            'dict_new_bound': dict_new_bound,
            'dict_mol': dict_MOL,
            'cost_step': cost_step,
            'df_bound_new': df_bound_new,
            'df_mol_up': df_MOL_up,
            'df_mol_down': df_MOL_down,
            'df_mol_up_no_coor': df_MOL_up_no_coor,
            'df_mol_up_no_coor_res': df_MOL_up_no_coor_res
        }
        return dict_res 
    
    def dso_check_loading(self, new_MOL, df_MOL_up, df_MOL_down):
        '''
        Similar to main, but only check loading after update with BRP volume and MOL from TSO, updated MOL and DSO flex from validate
        '''
        step = self.step
        tm = self.tm
        year = self.year
        month = self.month
        day = self.day

        mpc = self.sol_origin #self.mp.loadcase(self.path_case, verbose=False)
        opt = self.mp.mpoption('verbose',0, 'out.all',0)
        sol_ori = self.mp.runpf(mpc,opt) 
        cf_ori = CaseFrames(sol_ori)
        hour_now = tm.hour
        tm_new =  pd.Timestamp(f"{year}-{month}-{day} {hour_now}:00")

        ori_loading,sol_step = self.get_loading_before_TSO_use(step,tm_new,self.pf,self.mp,mpc,cf_ori)
        sol_step_pf = self.m.runpf(sol_step, verbose=False)
        cf_step = CaseFrames(sol_step_pf)
        
        mpc_update = self.update_eprogram_rt(sol_step,cf_step,self.vol_df) 
        # Calculation power flow
        sol_no_coor = self.power_flow_calculation(self.mp,mpc_update)
        state_no_coor, line_data_no_coor, line_data_2_no_coor = self.check_congestion_update(sol_no_coor,self.pf,self.rate_val,0)
        df_MOL_up_no_coor = pd.DataFrame()
        if state_no_coor != 'Green':
            cf_new = CaseFrames(sol_no_coor) 
            
            try:
                DCOPF, df_MOL_up_no_coor,df_MOL_down_no_coor,p_3_18,cost_step_no_coor = self.get_flexibility_use_update_bf_update_bound(cf_new,step,self.flexibility_upward,self.flexibility_downward,self.pf,self.rate_val)  
            except:
                DCOPF, df_MOL_up_no_coor,df_MOL_down_no_coor,p_3_18,cost_step_no_coor = self.get_flexibility_use_update_bf_update_bound_2(cf_new,step,self.flexibility_upward,self.flexibility_downward,self.pf,self.rate_val)  
        # WITH coordination
        ori_loading,sol_step = self.get_loading_before_TSO_use(step,tm_new,self.pf,self.mp,mpc,cf_ori)
        sol_step_pf = self.m.runpf(sol_step, verbose=False)
        cf_step = CaseFrames(sol_step_pf)
        
        # Update data with volume from BRP
        mpc_update = self.update_eprogram_rt(sol_step,cf_step,self.vol_df) 
        cf_new = CaseFrames(mpc_update)

        self.origin_flexval = pd.DataFrame(self.MOL_step)
        df_MOL_new = pd.DataFrame(new_MOL)
        cf,sol,loading_line,mpc_new = self.up_date_load(mpc_update,cf_new,df_MOL_new)
        
        line_index = self.line_index
        if not df_MOL_up.empty:
            sol,loading_56 = self.update_load_new_step_up_and_down(df_MOL_up,df_MOL_down,self.m,mpc_new,cf,self.pf,1,line_index) 
        else: sol 
        state, line_data, line_data_2 = self.check_congestion_update(sol,self.pf, self.rate_val,0)
        
        df_MOL_up_coor = pd.DataFrame()

        if state != 'Green':
            cf_new = CaseFrames(sol) 
            
            try:
                DCOPF, df_MOL_up_coor,df_MOL_down_no_coor,p_3_18,cost_step_no_coor = self.get_flexibility_use_update_bf_update_bound(cf_new,step,self.flexibility_upward,self.flexibility_downward,self.pf,self.rate_val)
            except:
                DCOPF, df_MOL_up_coor,df_MOL_down_no_coor,p_3_18,cost_step_no_coor = self.get_flexibility_use_update_bf_update_bound_2(cf_new,step,self.flexibility_upward,self.flexibility_downward,self.pf,self.rate_val)

        dict_res = {'line_data_no_coor':line_data_no_coor, 
                    'line_data_2_no_coor':line_data_2_no_coor, 
                    'line_data':line_data, 
                    'line_data_2':line_data_2, 
                    'ori_loading':ori_loading, 
                    'df_mol_up_no_coor':df_MOL_up_no_coor,
                    'df_mol_up_coor':df_MOL_up_coor}
        return dict_res
    