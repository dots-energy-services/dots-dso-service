import argparse
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np


GEN_COLUMNS = 22
BUS_COLUMNS = 13
BRANCH_COLUMNS = 13


def read_metadata(element):
    """Read custom MATPOWER metadata from ESDL description."""
    raw = element.get("description", "")
    if not raw: return None

    try: data = json.loads(raw)
    except (ValueError, TypeError):
        return None

    if not isinstance(data, dict):
        return None
    return data


def extract_network(esdl_file, base_mva=None):
    """
    Extract original numerical MATPOWER rows from
    ESDL assets.
    """

    root = ET.parse(esdl_file).getroot()

    # Read optional system-level metadata
    system_info = read_metadata(root) or {}

    if base_mva is None:
        base_mva = system_info.get("baseMVA")

    if base_mva is None:
        raise ValueError(
            "Missing baseMVA. Store it in the "
            "EnergySystem description or pass --base-mva.")

    matrices = {
        "bus": [],
        "gen": [],
        "branch": [],}

    expected_columns = {
        "bus": BUS_COLUMNS,
        "gen": GEN_COLUMNS,
        "branch": BRANCH_COLUMNS,}

    # Read every ESDL object carrying MATPOWER metadata
    i = 0
    for element in root.iter():  
        i +=1 
        data = read_metadata(element)
        if data is None:
            continue

        kind = data.get("matpower_type")
        if kind not in matrices:
            continue

        element_id = element.get("id", "unknown")

        if "matpower_row" not in data:
            raise ValueError(
                f"Missing MATPOWER row on {element_id}")

        if "row_index" not in data:
            raise ValueError(
                f"Missing row_index on {element_id}")

        if (kind == 'branch') | (kind == 'gen'):
            data["matpower_row"].pop('id')
        row = data["matpower_row"]

        if len(row) != expected_columns[kind]:
            raise ValueError(
                f"{element_id}: expected "
                f"{expected_columns[kind]} columns, "
                f"got {len(row)}")

        matrices[kind].append((int(data["row_index"]),row,))

    result = {
        "version": "2",
        "baseMVA": float(base_mva),}

    for kind, entries in matrices.items():
        if not entries:
            raise ValueError(f"No {kind} rows found in ESDL")

        indices = [index for index, _ in entries]

        if len(indices) != len(set(indices)):
            raise ValueError(f"Duplicate row_index in {kind}")

        entries.sort(key=lambda item: item[0])
        for i,row in entries:
            print(i, kind, row.values())
        result[kind] = np.asarray(
            [list(row.values()) for _, row in entries],
            dtype=float,)

    # Cost data is optional for AC power flow
    gencost = system_info.get("gencost")

    if gencost is not None:
        result["gencost"] = np.asarray(
            gencost,
            dtype=float,)

    validate_case(result)
    return result


def validate_case(mpc):
    """Check essential MATPOWER relationships."""
    bus = mpc["bus"]
    gen = mpc["gen"]
    branch = mpc["branch"]

    if not np.isfinite(mpc["baseMVA"]):
        raise ValueError("Invalid baseMVA")

    if mpc["baseMVA"] <= 0:
        raise ValueError("baseMVA must be positive")

    for name in ("bus", "gen", "branch"):
        if not np.isfinite(mpc[name]).all():
            raise ValueError(f"Non-finite values in {name}")

    bus_ids = bus[:, 0].astype(int)
    if len(bus_ids) != len(set(bus_ids)):
        raise ValueError("Duplicate bus IDs")

    valid_buses = set(bus_ids)

    for gen_bus in gen[:, 0].astype(int):
        if gen_bus not in valid_buses:
            raise ValueError(
                f"Generator at unknown bus {gen_bus}")

    for row in branch:
        fbus, tbus = int(row[0]), int(row[1])

        if fbus not in valid_buses:
            raise ValueError(
                f"Unknown branch from bus {fbus}")

        if tbus not in valid_buses:
            raise ValueError(
                f"Unknown branch to bus {tbus}")

    gencost = mpc.get("gencost")

    if gencost is not None:
        if len(gencost) not in (
            len(gen),
            2 * len(gen),):
            raise ValueError(
                "gencost row count does not match "
                "generator count")


def matpower_number(value):
    """Format a numeric value for a MATLAB matrix."""
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(
            "Cannot write NaN or infinity")
    return format(value, ".17g")

def write_matrix(name, matrix):
    """Return a MATLAB matrix definition."""
    lines = [f"mpc.{name} = ["]
    for row in matrix:
        formatted = "\t".join(
            matpower_number(v) for v in row)
        lines.append(f"    {formatted};")
    lines.append("];")
    return "\n".join(lines)


def save_matpower(mpc, output_file):
    """
    Write MATPOWER Case Format Version 2.
    """
    output_file = Path(output_file)

    # MATLAB function name must be a valid identifier
    function_name = output_file.stem
    if not re.fullmatch(
        r"[A-Za-z][A-Za-z0-9_]*",
        function_name,):
        raise ValueError(
            "Output filename is not a valid "
            "MATLAB function name")

    parts = [
        f"function mpc = {function_name}",
        "% Generated locally from private ESDL",
        "",
        "mpc.version = '2';",
        "mpc.baseMVA = "
        + matpower_number(mpc["baseMVA"])
        + ";",
        "",
        "%% Bus data",
        write_matrix("bus", mpc["bus"]),
        "",
        "%% Generator data",
        write_matrix("gen", mpc["gen"]),
        "",
        "%% Branch data",
        write_matrix("branch", mpc["branch"]),]

    if "gencost" in mpc:
        parts.extend([
            "",
            "%% Generator cost data",
            write_matrix(
                "gencost",
                mpc["gencost"],
            ),
        ])

    parts.extend(["", "end", ""])

    # Restrict access to the generated private file.
    # Protect the containing directory separately.
    import os

    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC

    fd = os.open(
        str(output_file),
        flags,
        0o600,)

    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    print("MATPOWER file created:", output_file)


from matpower import start_instance

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_esdl")
    parser.add_argument("output_matpower")

    parser.add_argument(
        "--base-mva",
        type=float,
        default=None,)

    args = parser.parse_args()
    mpc = extract_network(
        args.input_esdl,
        base_mva=args.base_mva,)

    mp = start_instance()
    result = mp.runpf(mpc,verbose=False)
    print(result)

    save_matpower(
        mpc,
        args.output_matpower,)

    print("Buses:", len(mpc["bus"]))
    print("Generators:", len(mpc["gen"]))
    print("Branches:", len(mpc["branch"]))

if __name__ == "__main__":
    main()
