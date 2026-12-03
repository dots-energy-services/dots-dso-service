# convert_matpower_to_esdl.py

import argparse
import json
import pickle
import re
from pathlib import Path

from esdl import esdl
from esdl.esdl_handler import EnergySystemHandler


def read_matrix(text, name):
    """Read a numerical MATPOWER matrix."""
    match = re.search(
        rf"mpc\.{name}\s*=\s*\[(.*?)\];",
        text,
        flags=re.DOTALL,
    )
    if not match:
        raise ValueError(f"Cannot find mpc.{name}")

    rows = []
    for line in match.group(1).splitlines():
        line = line.split("%")[0].strip()
        line = line.rstrip(";").strip()
        if line:
            rows.append([float(x) for x in line.split()])
    return rows


def read_matpower(filename):
    text = Path(filename).read_text()

    buses = read_matrix(text, "bus")
    generators = read_matrix(text, "gen")
    branches = read_matrix(text, "branch")

    base_match = re.search(r"mpc\.baseMVA\s*=\s*([\d.]+)", text)
    if not base_match:
        raise ValueError("Missing baseMVA")
    base_mva = float(base_match.group(1))

    bus_data = {}
    for row in buses:
        bus_id = int(row[0])
        bus_data[bus_id] = {
            "id": bus_id,
            "type": int(row[1]),
            "Pd": row[2],
            "Qd": row[3],
            "Gs": row[4],
            "Bs": row[5],
            "area": row[6],
            "Vm": row[7],
            "Va": row[8],
            "baseKV": row[9],
            "zone": row[10],
            "Vmax": row[11],
            "Vmin": row[12],
        }

    branch_data = []
    for i, row in enumerate(branches):
        branch_data.append({
            "id": i + 1,
            "fbus": int(row[0]),
            "tbus": int(row[1]),
            "r": row[2],
            "x": row[3],
            "b": row[4],
            "rateA": row[5],
            "rateB": row[6],
            "rateC": row[7],
            "ratio": row[8],
            "angle": row[9],
            "status": int(row[10]),
            "angmin": row[11],
            "angmax": row[12],
        })

    generator_data = []
    for i, row in enumerate(generators):
        generator_data.append({
            "id": i + 1,
            "bus": int(row[0]),
            "Pg": row[1],
            "Qg": row[2],
            "Qmax": row[3],
            "Qmin": row[4],
            "Vg": row[5],
            "mBase": row[6],
            "status": row[7],
            "Pmax": row[8],
            "Pmin": row[9],
            "Pc1": row[10],
            "Pc2": row[11],
            "Qc1min": row[12],
            "Qc1max": row[13],
            "Qc2min": row[14],
            "Qc2max": row[15],
            "ramp_agc": row[16],
            "ramp_10": row[17],
            "ramp_30": row[18],
            "ramp_q": row[19],
            "apf": row[20],
            "MU": row[21],
        })

    return {
        "baseMVA": base_mva,
        "buses": bus_data,
        "branches": branch_data,
        "generators": generator_data,
    }


def _json_safe(value):
    """Recursively convert NumPy/Pandas-like values to JSON-safe Python values."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if hasattr(value, "item") and not isinstance(value, (str, bytes, dict, list, tuple)):
        try:
            value = value.item()
        except Exception:
            pass
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def load_profile_file(profile_file):
    """
    Load profile data from JSON or pickle.

    Recommended structure:

    {
      "time_step_seconds": 900,
      "loads": {
        "145": {"p": [..], "q": [..]},
        "146": {"p": [..], "q": [..]}
      },
      "generators": {
        "1": {"p": [..], "q": [..]},
        "2": {"p": [..], "q": [..]}
      }
    }

    Load keys are MATPOWER bus IDs. Generator keys are preferably MATPOWER
    generator IDs; a generator bus ID is also accepted when there is only one
    generator at that bus.
    """
    if profile_file is None:
        return None

    profile_file = Path(profile_file)
    suffix = profile_file.suffix.lower()

    if suffix in {".pkl", ".pickle"}:
        with profile_file.open("rb") as f:
            data = pickle.load(f)
    elif suffix == ".json":
        data = json.loads(profile_file.read_text())
    else:
        raise ValueError(
            f"Unsupported profile file {profile_file}. Use .json, .pkl or .pickle"
        )

    data = _json_safe(data)
    if not isinstance(data, dict):
        raise TypeError("Profile file must contain a dictionary")
    return data


def _normalise_profile_entry(entry, default_p=None, default_q=None):
    """Return a standard profile dictionary with p and q arrays."""
    if entry is None:
        if default_p is None and default_q is None:
            return None
        return {
            "p": [] if default_p is None else list(default_p),
            "q": [] if default_q is None else list(default_q),
        }

    # Common compact form: [[p0, q0], [p1, q1], ...]
    if isinstance(entry, list):
        if entry and isinstance(entry[0], (list, tuple)) and len(entry[0]) >= 2:
            return {
                "p": [float(v[0]) for v in entry],
                "q": [float(v[1]) for v in entry],
            }
        # If only one vector is supplied, interpret it as active power.
        return {
            "p": [float(v) for v in entry],
            "q": [0.0 for _ in entry],
        }

    if not isinstance(entry, dict):
        raise TypeError(f"Unsupported profile entry type: {type(entry)}")

    # Accept several likely names used by existing profile dictionaries.
    p = entry.get("p", entry.get("P", entry.get("pd", entry.get("Pg"))))
    q = entry.get("q", entry.get("Q", entry.get("qd", entry.get("Qg"))))

    if p is None:
        p = default_p
    if q is None and p is not None:
        q = [0.0] * len(p)

    result = dict(entry)
    result["p"] = [] if p is None else [float(v) for v in p]
    result["q"] = [] if q is None else [float(v) for v in q]

    if result["q"] and len(result["p"]) != len(result["q"]):
        raise ValueError("P and Q profile lengths must be equal")

    return _json_safe(result)


def _lookup_load_profile(profiles, bus_id, asset_id, asset_name):
    
    if not profiles:
        return None
    loads = profiles.get("loads", profiles.get("load", {}))
    if not isinstance(loads, dict):
        return None

    if  str(float(bus_id)) in loads:
        
        return _normalise_profile_entry( loads[str(float(bus_id))])
    
    return None


def _lookup_generator_profile(profiles, gen_id, bus_id, asset_id, asset_name):
    if not profiles:
        return None
    generators = profiles.get("generators", profiles.get("gen", {}))
    if not isinstance(generators, dict):
        return None
    for key in (str(gen_id), str(float(gen_id)), asset_id, asset_name, str(bus_id), str(float(bus_id))):
        if key in generators:
            return _normalise_profile_entry(generators[key])
    return None


def create_esdl(network, output_filename, profiles=None, time_step_seconds=900):
    handler = EnergySystemHandler()

    # Keep system-level MATPOWER metadata in the ESDL description so esdl2mat.py
    # can reconstruct the case without an external baseMVA argument.
    system_metadata = {
        'profile_start_time': profiles['start'] if profiles and 'start' in profiles else None,
        "matpower_type": "system",
        "baseMVA": network["baseMVA"],
        "profile_time_step_seconds": int(
            profiles.get("time_step_seconds", time_step_seconds)
            if profiles else time_step_seconds
        ),
    }

    energy_system = handler.create_empty_energy_system(
        name="Combined_TSO_DSO_Network",
        es_description=json.dumps(system_metadata),
        inst_title="SimulationInstance",
        area_title="CombinedArea",
    )

    # Some ESDL versions expose description as a writable attribute. Ensure the
    # JSON metadata is present even when create_empty_energy_system handles its
    # description argument differently.
    if hasattr(energy_system, "description"):
        energy_system.description = json.dumps(system_metadata)

    area = energy_system.instance[0].area
    nodes = {}

    def add_asset(asset):
        area.asset.append(asset)
        return asset

    def add_port(asset, port_class, port_id):
        port = port_class(id=port_id)
        asset.port.append(port)
        return port

    def connect(out_port, in_port):
        out_port.connectedTo.append(in_port)

    # 1. Create electricity nodes
    for bus_id, bus in network["buses"].items():
        parameters = dict(bus)
        node = esdl.ElectricityNetwork(
            id=f"bus_{bus_id}",
            name=f"Bus {bus_id}",
            description=json.dumps({
                "matpower_type": "bus",
                "row_index": bus_id,
                "matpower_row": parameters,
            }),
        )
        add_asset(node)
        nodes[bus_id] = node

    # 2. Create cables and transformers
    for branch in network["branches"]:
        branch_id = branch["id"]
        from_bus = branch["fbus"]
        to_bus = branch["tbus"]
        from_kv = network["buses"][from_bus]["baseKV"]
        to_kv = network["buses"][to_bus]["baseKV"]
        is_transformer = abs(from_kv - to_kv) > 1e-9 or branch["ratio"] != 0

        parameters = dict(branch)
        metadata = {
            "matpower_type": "branch",
            "row_index": branch_id,
            "matpower_row": parameters,
        }
        if is_transformer:
            asset = esdl.Transformer(
                id=f"branch_{branch_id}",
                name=f"Transformer_{from_bus}_{to_bus}",
                description=json.dumps(metadata),
            )
        else:
            asset = esdl.ElectricityCable(
                id=f"branch_{branch_id}",
                name=f"Cable_{from_bus}_{to_bus}",
                description=json.dumps(metadata),
            )

        add_asset(asset)
        node_out = add_port(nodes[from_bus], esdl.OutPort, f"bus_{from_bus}_to_branch_{branch_id}")
        asset_in = add_port(asset, esdl.InPort, f"branch_{branch_id}_in")
        asset_out = add_port(asset, esdl.OutPort, f"branch_{branch_id}_out")
        node_in = add_port(nodes[to_bus], esdl.InPort, f"bus_{to_bus}_from_branch_{branch_id}")
        connect(node_out, asset_in)
        connect(asset_out, node_in)

    # 3. Create electricity demands and attach load profiles
    for bus_id, bus in network["buses"].items():
        if bus["Pd"] == 0 and bus["Qd"] == 0:
            # If a profile explicitly exists for a zero-initial-load bus, still
            # create the demand asset so the time series has a place in ESDL.
            explicit_profile = _lookup_load_profile(
                profiles, bus_id, f"load_{bus_id}", f"Load_at_bus_{bus_id}"
            )
            if explicit_profile is None:
                continue
        else:
            explicit_profile = _lookup_load_profile(
                profiles, bus_id, f"load_{bus_id}", f"Load_at_bus_{bus_id}"
            )

        # print('----in convert_mat2esdl_with_profiles.py: ', bus, explicit_profile)
        

        metadata = {
            "matpower_type": "load",
            "row_index": bus_id,
            "matpower_row": dict(bus),
            "network_bus": bus_id,
        }
        if explicit_profile is not None:
            metadata["profile"] = explicit_profile
            metadata["profile"]["time_step_seconds"] = int(
                profiles.get("time_step_seconds", time_step_seconds)
                if profiles else time_step_seconds
            )
            metadata["profile"].setdefault("unit", "MW")

        demand = esdl.ElectricityDemand(
            id=f"load_{bus_id}",
            name=f"Load_at_bus_{bus_id}",
            description=json.dumps(metadata),
        )
        add_asset(demand)

        node_out = add_port(nodes[bus_id], esdl.OutPort, f"bus_{bus_id}_load_out")
        demand_in = add_port(demand, esdl.InPort, f"load_{bus_id}_in")
        connect(node_out, demand_in)

    # 4. Create electricity producers and attach generator profiles
    for gen in network["generators"]:
        gen_id = gen["id"]
        bus_id = gen["bus"]
        asset_id = f"generator_{gen_id}"
        asset_name = f"Generator_at_bus_{bus_id}"
        explicit_profile = _lookup_generator_profile(
            profiles, gen_id, bus_id, asset_id, asset_name
        )
        # print('----in convert_mat2esdl_with_profiles.py: ', gen, explicit_profile)

        metadata = {
            "matpower_type": "gen",
            "row_index": gen_id,
            "matpower_row": {key: float(gen[key]) for key in gen},
            "network_bus": bus_id,
        }
        if explicit_profile is not None:
            metadata["profile"] = explicit_profile
            metadata["profile"]["time_step_seconds"] = int(
                profiles.get("time_step_seconds", time_step_seconds)
                if profiles else time_step_seconds
            )
            metadata["profile"].setdefault("unit", "MW")

        producer = esdl.ElectricityProducer(
            id=asset_id,
            name=asset_name,
            description=json.dumps(metadata),
        )
        add_asset(producer)

        gen_out = add_port(producer, esdl.OutPort, f"generator_{gen_id}_out")
        node_in = add_port(nodes[bus_id], esdl.InPort, f"bus_{bus_id}_generator_{gen_id}_in")
        connect(gen_out, node_in)

    handler.save(filename=str(output_filename))
    print("ESDL saved:", output_filename)


def main():
    parser = argparse.ArgumentParser(
        description="Convert MATPOWER case to ESDL and optionally embed load/generator profiles"
    )
    parser.add_argument("matpower_file", type=Path)
    parser.add_argument(
        "--profiles",
        type=Path,
        default=None,
        help="Optional JSON/pickle profile dictionary",
    )
    parser.add_argument(
        "--time-step-seconds",
        type=int,
        default=900,
        help="Profile timestep when not specified in the profile dictionary",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output .esdl path; defaults to MATPOWER filename with .esdl suffix",
    )
    args = parser.parse_args()

    network = read_matpower(args.matpower_file)
    profiles = load_profile_file(args.profiles)

    print("Buses:", len(network["buses"]))
    print("Branches:", len(network["branches"]))
    print("Generators:", len(network["generators"]))

    json_file = args.matpower_file.with_suffix(".json")
    json_file.write_text(json.dumps(network, indent=2))

    output = args.output or args.matpower_file.with_suffix(".esdl")
    create_esdl(
        network,
        output,
        profiles=profiles,
        time_step_seconds=args.time_step_seconds,
    )


if __name__ == "__main__":
    main()
