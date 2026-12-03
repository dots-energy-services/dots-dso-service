
# convert_matpower_to_esdl.py

import json
import re
import sys
from pathlib import Path

from esdl import esdl
from esdl.esdl_handler import EnergySystemHandler


def read_matrix(text, name):
    """Read a numerical MATPOWER matrix."""

    match = re.search(
        rf"mpc\.{name}\s*=\s*\[(.*?)\];",
        text,
        flags=re.DOTALL,)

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
    print(text)

    buses = read_matrix(text, "bus")
    generators = read_matrix(text, "gen")
    branches = read_matrix(text, "branch")

    base_match = re.search(
        r"mpc\.baseMVA\s*=\s*([\d.]+)",
        text,)

    if not base_match:
        raise ValueError("Missing baseMVA")

    base_mva = float(base_match.group(1))

    bus_data = {}

    for row in buses:
        bus_id = int(row[0])
        # bus_i type Pd Qd Gs Bs area Vm Va baseKV zone Vmax Vmin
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
            "Vmin": row[12]}

    branch_data = []

    for i, row in enumerate(branches):
        from_bus = int(row[0])
        to_bus = int(row[1])

        from_kv = bus_data[from_bus]["baseKV"]
        to_kv = bus_data[to_bus]["baseKV"]

        # Classification for the ESDL topology.
        # A voltage difference makes this a transformer
        # candidate, not a verified transformer.
        is_transformer = (
            abs(from_kv - to_kv) > 1e-9
            or row[8] != 0
        )
        # fbus tbus r x b rateA rateB rateC ratio angle status angmin angmax
        branch_data.append({
            "id": i + 1,
            "fbus": from_bus,
            "tbus": to_bus,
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
        # bus Pg Qg Qmax Qmin Vg mBase status Pmax Pmin Pc1 Pc2 Qc1min Qc1max Qc2min Qc2max ramp_agc ramp_10 ramp_30 ramp_q apf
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
            "Pc2": row[11], #        
            "Qc1min": row[12],
            "Qc1max": row[13],
            "Qc2min": row[14],
            "Qc2max": row[15],
            "ramp_agc": row[16],
            "ramp_10": row[17],
            "ramp_30": row[18],
            "ramp_q": row[19],
            "apf": row[20], 
            'MU': row[21]                    
        })

    return {
        "baseMVA": base_mva,
        "buses": bus_data,
        "branches": branch_data,
        "generators": generator_data,
    }


def create_esdl(network, output_filename):
    handler = EnergySystemHandler()

    energy_system = handler.create_empty_energy_system(
        name="Combined_TSO_DSO_Network",
        es_description="MATPOWER 14+34 bus system",
        inst_title="SimulationInstance",
        area_title="CombinedArea",
    )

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
        # ESDL connectedTo is a reference.
        # A single reference is sufficient to establish
        # the physical link.
        out_port.connectedTo.append(in_port)

    # ---------------------------------
    # 1. Create electricity nodes
    # ---------------------------------

    for bus_id, bus in network["buses"].items():

        parameters = {
                        key: bus[key]
                        for key in bus}

        node = esdl.ElectricityNetwork(
            id=f"bus_{bus_id}",
            name=f"Bus {bus_id}",
            description=json.dumps(
                        {"matpower_type": "bus",
                        "row_index": bus_id,
                        "matpower_row": parameters,})
        )

        add_asset(node)
        nodes[bus_id] = node

    # ---------------------------------
    # 2. Create cables and transformers
    # ---------------------------------

    for branch in network["branches"]:

        branch_id = branch["id"]
        from_bus = branch["fbus"]
        to_bus = branch["tbus"]
        from_kv = network['buses'][from_bus]["baseKV"]
        to_kv = network['buses'][to_bus]["baseKV"]
        print(branch['ratio'], branch)
        is_transformer = (
                    abs(from_kv - to_kv) > 1e-9
                    or branch['ratio'] != 0)

        parameters= {
                key: branch[key]
                for key in branch}

        if is_transformer: 
            asset = esdl.Transformer(
                id=f"branch_{branch_id}",
                name=f"Transformer_{from_bus}_{to_bus}",
                description=json.dumps(
                    {"matpower_type": "branch",
                    "row_index": branch_id,
                    "matpower_row": parameters,}))
                
        else:
            asset = esdl.ElectricityCable(
                id=f"branch_{branch_id}",
                name=f"Cable_{from_bus}_{to_bus}",
                description=json.dumps(
                    {"matpower_type": "branch",
                    "row_index": branch_id,
                    "matpower_row": parameters,}))

        add_asset(asset)
        node_from = nodes[from_bus]
        node_to = nodes[to_bus]

        node_out = add_port(
            node_from,
            esdl.OutPort,
            f"bus_{from_bus}_to_branch_{branch_id}",)

        asset_in = add_port(
            asset,
            esdl.InPort,
            f"branch_{branch_id}_in",)

        asset_out = add_port(
            asset,
            esdl.OutPort,
            f"branch_{branch_id}_out",)

        node_in = add_port(
            node_to,
            esdl.InPort,
            f"bus_{to_bus}_from_branch_{branch_id}",
        )

        connect(node_out, asset_in)
        connect(asset_out, node_in)

    # ---------------------------------
    # 3. Create electricity demands
    # ---------------------------------

    for bus_id, bus in network["buses"].items():
        parameters = {
                key: bus[key]
                for key in bus}

        if bus["Pd"] == 0 and bus["Qd"] == 0:
            continue

        demand = esdl.ElectricityDemand(
            id=f"load_{bus_id}",
            name=f"Load_at_bus_{bus_id}",
            description=json.dumps(
                {"matpower_type": "load",
                "row_index": bus_id,
                "matpower_row": parameters,}))

        add_asset(demand)

        node_out = add_port(
            nodes[bus_id],
            esdl.OutPort,
            f"bus_{bus_id}_load_out",)

        demand_in = add_port(
            demand,
            esdl.InPort,
            f"load_{bus_id}_in",)

        connect(node_out, demand_in)

    # ---------------------------------
    # 4. Create electricity producers
    # bus Pg Qg Qmax Qmin Vg mBase status Pmax Pmin Pc1 Pc2 Qc1min Qc1max Qc2min Qc2max ramp_agc ramp_10 ramp_30 ramp_q apf
    # ---------------------------------

    for gen in network["generators"]:
        gen_id = gen["id"]
        bus_id = gen["bus"]

        parameters = {
        key: float(gen[key])
        for key in gen}

        producer = esdl.ElectricityProducer(
            id=f"generator_{gen_id}",
            name=f"Generator_at_bus_{bus_id}",
            description=json.dumps(
                {"matpower_type": "gen",
                "row_index": gen_id,
                "matpower_row": parameters,}
            ))

        add_asset(producer)

        gen_out = add_port(
            producer,
            esdl.OutPort,
            f"generator_{gen_id}_out",)

        node_in = add_port(
            nodes[bus_id],
            esdl.InPort,
            f"bus_{bus_id}_generator_{gen_id}_in",)

        connect(gen_out, node_in)

    # ---------------------------------
    # 5. Save ESDL
    # ---------------------------------

    handler.save(filename=str(output_filename))

    print("ESDL saved:", output_filename)


def main():

    input_file = Path(sys.argv[1])
    network = read_matpower(input_file)

    print("Buses:", len(network["buses"]))
    print("Branches:", len(network["branches"]))
    print("Generators:", len(network["generators"]))

    json_file = input_file.with_suffix(".json")
    json_file.write_text(
        json.dumps(network, indent=2))

    create_esdl(
        network,
        input_file.with_suffix(".esdl"),)


if __name__ == "__main__":
    main()
