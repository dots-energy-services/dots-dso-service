import pickle
import pdb
from matpower import start_instance
from src.model.input.esdl2mat import esdl2mat

# gen_dict_path = './src/model/input/gen_dict.pkl'
# load_dict_path = './src/model/input/load_dict.pkl'
# gen_load_dict_path = './src/model/input/gen_load_dict.pkl'

gen_dict_path = 'src/model/input/gen_dict.pkl'
load_dict_path = 'src/model/input/load_dict.pkl'
gen_load_dict_path = 'src/model/input/gen_load_dict.pkl'

with open(gen_dict_path,'rb') as f:
    gen_dict = pickle.load(f)

with open(load_dict_path,'rb') as f:
    load_dict = pickle.load(f)

with open(gen_load_dict_path,'rb') as f:
    gen_load_dict = pickle.load(f)

mpc_path = 'case_file_2023_05_01_12_00.m'
mp = start_instance()
base_mva = 100
mpc = mp.loadcase(mpc_path, verbose=False) # esdl2mat(esdl_path, base_mva)
# print(mpc['bus'][:,0])
# print(mpc['gen'][:,0])

dict_load_new = {}
for item in mpc['bus'][:,0]:
    if item in load_dict.values():
        val = next((k for k, v in load_dict.items() if v == item), None)
        dict_load_new[val] = item
with open('load_dict_new.pkl','wb') as f:
    pickle.dump(dict_load_new,f)

print('-----dict_load_new: ',dict_load_new)

dict_gen_new = {}
for item in mpc['gen'][:,0]:
    if item in gen_dict.values():
        val = next((k for k, v in gen_dict.items() if v == item), None)
        dict_gen_new[val] = item

print('-----dict_gen_new: ',dict_gen_new)
with open('gen_dict_new.pkl','wb') as f:
    pickle.dump(dict_gen_new,f)

gen_name_ls = list(dict_gen_new.keys())
load_name_ls = list(dict_load_new.keys())
gen_name_ls.extend(load_name_ls)

dict_gen_load_new = {}
for tm in gen_load_dict:
    dict_gen_load_t = {}
    val = gen_load_dict[tm]
    for name in gen_name_ls:
        # print(tm, name, name in val.keys(), val[name])
        if name in val.keys():
            val_n = val[name]
            dict_gen_load_t[name] = val_n
    dict_gen_load_new[tm] = dict_gen_load_t

# print(dict_gen_load_new[tm]) 
with open('gen_load_dict_new.pkl','wb') as f:
    pickle.dump(dict_gen_load_new,f)

combine_dict = {}
load_dict = {}
gen_dict = {}
for load in dict_load_new:
    load_dict[dict_load_new[load]] = {'p': [dict_gen_load_new[tm][load][0] for tm in dict_gen_load_new],
                                  'q': [dict_gen_load_new[tm][load][1] for tm in dict_gen_load_new]
                                  }

for gen in dict_gen_new:
    if gen != 'X-NET(586939491)':
        gen_dict[dict_gen_new[gen]] = {'p': [dict_gen_load_new[tm][gen][0] for tm in dict_gen_load_new],
                                    'q': [dict_gen_load_new[tm][gen][1] for tm in dict_gen_load_new]
                                    }

start_time = str(list(dict_gen_load_new.keys())[0])
print('-----start_time: ', start_time)

combine_dict = { "start": start_time, 
                "time_step_seconds": 900,
                'loads': load_dict,
                'generators': gen_dict}

print(combine_dict['generators'].keys(), len(combine_dict['loads'][101.0]['p']))
import json

# profile = json.dumps(combine_dict)
profiles_output = 'profile_new.json'

with open(profiles_output, 'w') as f:
    json.dump(combine_dict, f)