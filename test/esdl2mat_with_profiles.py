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
    """Read JSON metadata stored in an ESDL object's description attribute."""
    raw = element.get("description", "")
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def _asset_name(element):
    return element.get("name", element.get("id", "unknown"))


def extract_profiles(esdl_file):
    """
    Extract embedded load/generator profiles from ESDL.

    Returns a dictionary designed for direct use by a simulation service:

    {
      "time_step_seconds": 900,
      "loads": {
         "load_145": {"bus": 145, "p": [...], "q": [...], ...}
      },
      "generators": {
         "generator_1": {"bus": 1, "p": [...], "q": [...], ...}
      },
      "load_by_bus": {
         145: {"p": [...], "q": [...]}
      },
      "generator_by_bus": {
         1: [{"asset_id": "generator_1", "p": [...], "q": [...]}]
      }
    }

    load_by_bus assumes at most one ElectricityDemand profile per MATPOWER bus.
    generator_by_bus is a list because MATPOWER can contain multiple generators
    on the same bus.
    """
    root = ET.parse(esdl_file).getroot()
    system_info = read_metadata(root) or {}

    result = {
        'start': system_info.get("profile_start_time"),
        "time_step_seconds": system_info.get("profile_time_step_seconds"),
        "loads": {},
        "generators": {},
        "load_by_bus": {},
        "generator_by_bus": {},
    }

    for element in root.iter():
        data = read_metadata(element)
        if not data or "profile" not in data:
            continue

        kind = data.get("matpower_type")
        if kind not in {"load", "gen"}:
            continue

        asset_id = element.get("id", "unknown")
        bus = data.get("network_bus")
        if bus is None:
            row = data.get("matpower_row", {})
            bus = row.get("id") if kind == "load" else row.get("bus")
        if bus is None:
            raise ValueError(f"No network bus stored for profile asset {asset_id}")
        bus = int(bus)

        profile = dict(data["profile"])
        profile["p"] = [float(v) for v in profile.get("p", [])]
        profile["q"] = [float(v) for v in profile.get("q", [])]
        profile["bus"] = bus
        profile["asset_id"] = asset_id
        profile["name"] = _asset_name(element)

        if len(profile["p"]) != len(profile["q"]):
            raise ValueError(f"P/Q profile length mismatch for {asset_id}")

        if result["time_step_seconds"] is None:
            result["time_step_seconds"] = profile.get("time_step_seconds")

        if kind == "load":
            result["loads"][asset_id] = profile
            if bus in result["load_by_bus"]:
                raise ValueError(
                    f"Multiple load profiles found at bus {bus}. "
                    "Use result['loads'] instead of load_by_bus."
                )
            result["load_by_bus"][bus] = {
                "p": profile["p"],
                "q": profile["q"],
                "asset_id": asset_id,
                "name": profile["name"],
                "unit": profile.get("unit"),
                "time_step_seconds": profile.get("time_step_seconds"),
            }
        else:
            result["generators"][asset_id] = profile
            result["generator_by_bus"].setdefault(bus, []).append({
                "p": profile["p"],
                "q": profile["q"],
                "asset_id": asset_id,
                "name": profile["name"],
                "unit": profile.get("unit"),
                "time_step_seconds": profile.get("time_step_seconds"),
            })

    return result


def profiles_at_timestep(profiles, step):
    """
    Convert full ESDL profile dictionary to the current-step structure used by
    many existing network update functions.

    Returns:
      dict_gen_load_tm = {asset_name: [P, Q], ...}
      load_dict = {asset_name: bus_id, ...}
      gen_dict = {asset_name: bus_id, ...}
    """
    dict_gen_load_tm = {}
    load_dict = {}
    gen_dict = {}

    for asset_id, item in profiles.get("loads", {}).items():
        if step >= len(item["p"]):
            raise IndexError(
                f"step {step} outside profile for {asset_id}; length={len(item['p'])}"
            )
        name = item.get("name") or asset_id
        dict_gen_load_tm[name] = [item["p"][step], item["q"][step]]
        load_dict[name] = int(item["bus"])

    for asset_id, item in profiles.get("generators", {}).items():
        if step >= len(item["p"]):
            raise IndexError(
                f"step {step} outside profile for {asset_id}; length={len(item['p'])}"
            )
        name = item.get("name") or asset_id
        dict_gen_load_tm[name] = [item["p"][step], item["q"][step]]
        gen_dict[name] = int(item["bus"])

    return dict_gen_load_tm, load_dict, gen_dict


def esdl2mat(esdl_file, base_mva=None):
    """Extract original numerical MATPOWER rows from ESDL assets."""
    root = ET.parse(esdl_file).getroot()
    system_info = read_metadata(root) or {}

    if base_mva is None:
        base_mva = system_info.get("baseMVA")
    if base_mva is None:
        raise ValueError(
            "Missing baseMVA. Store it in the EnergySystem description or pass --base-mva."
        )

    matrices = {"bus": [], "gen": [], "branch": []}
    expected_columns = {"bus": BUS_COLUMNS, "gen": GEN_COLUMNS, "branch": BRANCH_COLUMNS}

    for element in root.iter():
        data = read_metadata(element)
        if data is None:
            continue

        kind = data.get("matpower_type")
        if kind not in matrices:
            continue

        element_id = element.get("id", "unknown")
        if "matpower_row" not in data:
            raise ValueError(f"Missing MATPOWER row on {element_id}")
        if "row_index" not in data:
            raise ValueError(f"Missing row_index on {element_id}")

        # Do not mutate metadata loaded from the XML; operate on a copy.
        row = dict(data["matpower_row"])
        if kind in {"branch", "gen"}:
            row.pop("id", None)

        if len(row) != expected_columns[kind]:
            raise ValueError(
                f"{element_id}: expected {expected_columns[kind]} columns, got {len(row)}"
            )

        matrices[kind].append((int(data["row_index"]), row))

    result = {"version": "2", "baseMVA": float(base_mva)}

    for kind, entries in matrices.items():
        if not entries:
            raise ValueError(f"No {kind} rows found in ESDL")

        indices = [index for index, _ in entries]
        if len(indices) != len(set(indices)):
            raise ValueError(f"Duplicate row_index in {kind}")

        entries.sort(key=lambda item: item[0])
        result[kind] = np.asarray(
            [list(row.values()) for _, row in entries],
            dtype=float,
        )

    gencost = system_info.get("gencost")
    if gencost is not None:
        result["gencost"] = np.asarray(gencost, dtype=float)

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
            raise ValueError(f"Generator at unknown bus {gen_bus}")

    for row in branch:
        fbus, tbus = int(row[0]), int(row[1])
        if fbus not in valid_buses:
            raise ValueError(f"Unknown branch from bus {fbus}")
        if tbus not in valid_buses:
            raise ValueError(f"Unknown branch to bus {tbus}")

    gencost = mpc.get("gencost")
    if gencost is not None and len(gencost) not in (len(gen), 2 * len(gen)):
        raise ValueError("gencost row count does not match generator count")


def matpower_number(value):
    """Format a numeric value for a MATLAB matrix."""
    value = float(value)
    if not np.isfinite(value):
        raise ValueError("Cannot write NaN or infinity")
    return format(value, ".17g")


def write_matrix(name, matrix):
    """Return a MATLAB matrix definition."""
    lines = [f"mpc.{name} = ["]
    for row in matrix:
        formatted = "\t".join(matpower_number(v) for v in row)
        lines.append(f"    {formatted};")
    lines.append("];")
    return "\n".join(lines)


def save_matpower(mpc, output_file):
    """Write MATPOWER Case Format Version 2."""
    output_file = Path(output_file)
    function_name = output_file.stem
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", function_name):
        raise ValueError("Output filename is not a valid MATLAB function name")

    parts = [
        f"function mpc = {function_name}",
        "% Generated locally from private ESDL",
        "",
        "mpc.version = '2';",
        "mpc.baseMVA = " + matpower_number(mpc["baseMVA"]) + ";",
        "",
        "%% Bus data",
        write_matrix("bus", mpc["bus"]),
        "",
        "%% Generator data",
        write_matrix("gen", mpc["gen"]),
        "",
        "%% Branch data",
        write_matrix("branch", mpc["branch"]),
    ]

    if "gencost" in mpc:
        parts.extend(["", "%% Generator cost data", write_matrix("gencost", mpc["gencost"])])

    parts.extend(["", "end", ""])
    output_file.write_text("\n".join(parts), encoding="utf-8")
    print("MATPOWER file created:", output_file)


def main():
    parser = argparse.ArgumentParser(description="Read MATPOWER network and embedded profiles from ESDL")
    parser.add_argument("esdl_file", type=Path)
    parser.add_argument("--base-mva", type=float, default=None)
    parser.add_argument("--mat-output", type=Path, default=None)
    parser.add_argument("--profiles-output", type=Path, default=None)
    args = parser.parse_args()

    mpc = esdl2mat(args.esdl_file, base_mva=args.base_mva)
    profiles = extract_profiles(args.esdl_file)

    if args.mat_output:
        save_matpower(mpc, args.mat_output)

    if args.profiles_output:
        # Convert integer dict keys to strings naturally through JSON.
        args.profiles_output.write_text(json.dumps(profiles, indent=2), encoding="utf-8")
        print("Profile dictionary created:", args.profiles_output)

    print(
        f"Read {len(profiles['loads'])} load profiles and "
        f"{len(profiles['generators'])} generator profiles"
    )


if __name__ == "__main__":
    main()
