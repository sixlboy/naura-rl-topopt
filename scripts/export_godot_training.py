"""Export verified training snapshots to the Godot training replay."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from naura_topopt.official3d import fixed_electrodes as fe
from naura_topopt.official3d.voxel import VoxelGrid
from naura_topopt.visualization.constraint_status import geometry_hash
from naura_topopt.visualization.render_3d import surface

RUNS = ROOT / "runs" / "official_rl_train"
OUT = ROOT / "godot_training" / "data"
BLOCK = 16
START = ROOT / "data" / "feasible_library" / "v6best_start" / "mask.npy"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_log(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def mask_from(path):
    mask = np.load(path, allow_pickle=False)
    if mask.dtype != bool or mask.shape != (fe.NX, fe.NY, fe.NZ) or np.count_nonzero(mask) != 296400:
        raise ValueError(f"Unexpected design lattice: {path}")
    return mask


def hash_mask(mask):
    return geometry_hash(VoxelGrid(mask, fe.H_DESIGN_M, fe.CANONICAL_ORIGIN_M))


def delta_cells(before, after):
    return {"added": np.argwhere(after & ~before).tolist(),
            "removed": np.argwhere(before & ~after).tolist()}


class MeshBank:
    """Deduplicate the same voxel surface chunks among replay frames."""

    def __init__(self, stream):
        self.stream = stream
        self.blocks = []
        self.by_content = {}
        self.meshes = {}

    def add(self, mask, digest):
        if digest in self.meshes:
            return
        chunks = []
        for i in range(0, mask.shape[0], BLOCK):
            for j in range(0, mask.shape[1], BLOCK):
                for k in range(0, mask.shape[2], BLOCK):
                    pos = np.array([i, j, k])
                    end = np.minimum(pos + BLOCK, mask.shape)
                    core = tuple(slice(a, b) for a, b in zip(pos, end))
                    if not mask[core].any():
                        continue
                    lo, hi = np.maximum(pos - 1, 0), np.minimum(end + 1, mask.shape)
                    halo = mask[tuple(slice(a, b) for a, b in zip(lo, hi))]
                    key = (*pos.tolist(), hashlib.sha256(np.packbits(halo).tobytes()).digest())
                    if key not in self.by_content:
                        self.by_content[key] = self.write_chunk(halo, lo, pos, end)
                    index = self.by_content[key]
                    if index is not None:
                        chunks.append(index)
        self.meshes[digest] = chunks

    def write_chunk(self, halo, lo, pos, end):
        h = fe.H_DESIGN_M
        origin = np.array(fe.CANONICAL_ORIGIN_M) + lo * h
        faces = surface(halo, h, origin)
        cells = faces.cells + lo
        use = ((cells >= pos) & (cells < end)).all(axis=1)
        if not use.any():
            return None
        cells, normals = cells[use], faces.normals[use]
        centers = faces.quads[use].mean(axis=1) * 1000
        # Project x,y,z -> Godot x,z,-y; all scene units are millimetres.
        centers = centers[:, [0, 2, 1]] * [1, 1, -1]
        normals = normals[:, [0, 2, 1]] * [1, 1, -1]
        tangents = np.cross(np.tile([0, 1, 0], (len(normals), 1)), normals)
        vertical = np.abs(normals[:, 1]) > 0
        tangents[vertical] = [1, 0, 0]
        bitangents = np.cross(normals, tangents)
        transforms = np.stack((tangents, bitangents, normals, centers), axis=-1)
        colors = np.ones((len(normals), 4))
        electrode = fe.ELECTRODE_PAD_1MM[tuple(cells.T)]
        colors[electrode & (cells[:, 2] == 0), :3] = [0.35, 0.92, 1.0]
        colors[electrode & (cells[:, 2] != 0), :3] = [1.0, 0.64, 0.33]
        packed = np.column_stack((transforms.reshape(-1, 12), colors)).astype("<f4").tobytes()
        compressed = zlib.compress(packed, 5)
        i = len(self.blocks)
        self.blocks.append([self.stream.tell(), len(compressed), len(normals)])
        self.stream.write(compressed)
        return i


def metrics(row):
    return {"band1": row.get("P_rad_band1_W"), "temp": row.get("T_max_K"),
            "risk": row.get("lifetime_risk", {}).get("cost", {}).get("value"),
            "power": row.get("P_W"), "resistance": row.get("R_Ohm")}


def add_pilot(folder, bank, initial):
    history = load_json(folder / "history.json")
    result = load_json(folder / "result.json")
    provenance = history.get("provenance", {})
    if (history.get("schema") != "naura.history/2" or provenance.get("run_id") != folder.name
            or not provenance.get("optimiser") or history.get("h_mm") != 0.1):
        raise ValueError(f"Invalid history provenance in {folder}")
    records = history["steps"]
    if ([r["step"] for r in records] != sorted({r["step"] for r in records})
            or not records or any(not r.get("solver_status") or not r.get("mask_npy")
                                  or type(r.get("accepted_flag")) is not bool for r in records)):
        raise ValueError(f"Invalid history events in {folder}")
    # One geometry may legitimately occur twice as different evaluation events.
    rows = [{"step": 0, "kind": "initial", "geometry": initial, "status": result["rechecks"][0]["status"],
             **metrics(result["rechecks"][0])}]
    events = load_log(folder / "telemetry.jsonl")
    record_iter = iter(records)
    for e in events:
        if "options" in e:
            expected = e["options"]
            for digest in expected:
                record = next(record_iter)
                if record["geometry_hash"] != digest or record["geometry_before_hash"] != e["parent_hash"]:
                    raise ValueError(f"Candidate history disagrees with telemetry in {folder}")
                mask = mask_from(folder / record["mask_npy"])
                if hash_mask(mask) != digest:
                    raise ValueError(f"Bad history hash in {folder}")
                before = mask_from(folder / record["mask_before_npy"])
                if hash_mask(before) != e["parent_hash"]:
                    raise ValueError(f"Bad parent history hash in {folder}")
                bank.add(mask, digest)
                rows.append({"step": record["step"], "round": e["round"], "move": e["move"] + 1,
                             "kind": "move" if digest == e["choice"] else "candidate",
                             "geometry": digest, "status": record["solver_status"],
                             "cold": record["R_Ohm"],
                             "cells": record.get("action", {}).get("cells_moved"),
                             "changes": delta_cells(before, mask)})
        else:
            document = e["measured"]
            record = next(record_iter)
            digest = document["design_geometry_hash"]
            mask = mask_from(folder / record["mask_npy"])
            if record["geometry_hash"] != digest or hash_mask(mask) != digest:
                raise ValueError(f"Bad coupled history geometry in {folder}")
            before = mask_from(folder / record["mask_before_npy"])
            if hash_mask(before) != record["geometry_before_hash"]:
                raise ValueError(f"Bad coupled parent hash in {folder}")
            bank.add(mask, digest)
            rows.append({"step": record["step"], "round": e["round"], "kind": "recheck",
                         "geometry": digest, "status": document["status"],
                         "promoted": e["accepted_as_incumbent"], "reward": e["training_return"],
                         "changes": delta_cells(before, mask),
                         **metrics(document)})
    if next(record_iter, None) is not None:
        raise ValueError(f"Unexpected extra history events in {folder}")
    return {"id": folder.name, "method": result["method"], "seed": result["seed"],
            "best": result["best_feasible"]["design_geometry_hash"], "rows": rows}


def collect_sac_shapes(folders, bank):
    for d in folders:
        for path in [*sorted((d / "checkpoints").glob("*_design.npy")),
                     d / "best_feasible_mask.npy", d / "best_design.npy"]:
            if path.is_file():
                mask = mask_from(path)
                bank.add(mask, hash_mask(mask))


def add_sac(folder, bank, initial):
    result = load_json(folder / "result.json")
    trace = load_log(folder / "telemetry.jsonl")
    if [x["step"] for x in trace] != list(range(result["steps_executed"])):
        raise ValueError(f"SAC telemetry is incomplete in {folder}")
    rechecks = {r["step"]: r for r in result["official_100v_evaluations"]}
    rows = [{"step": 0, "kind": "initial", "geometry": initial,
             "status": rechecks[0]["status"], **metrics(rechecks[0])}]
    for entry in trace:
        digest = entry.get("next_geometry_hash")
        recheck = rechecks.get(entry["step"])
        if recheck is not None and recheck["design_geometry_hash"] == digest:
            measured = metrics(recheck) if entry["step"] != 0 else {}
            status = recheck["status"]
        else:
            measured, status = {}, entry["action_status"]
            recheck = None
        rows.append({"step": entry["step"] + 1, "kind": "recheck" if recheck else "sac",
                     "geometry": digest if digest in bank.meshes else None, "status": status,
                     "stage": entry["stage"], "accept": entry["action_status"] == "OK",
                     "cells": entry.get("cells_moved"), "updates": entry["n_updates"],
                     "reward": entry["reward"], **measured})
    cfg = result["config"]
    return {"id": folder.name, "method": "sac", "seed": result["seed"],
            "edit_mm": result["resolution"]["edit_voxel_m"] * 1000,
            "weight": cfg["lifetime_reward_weight"], "rows": rows}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "chunks.bin.tmp"
    sac = sorted(p.parent for pattern in ("voxel_lifetime_0[12]_s*/result.json",
                                         "voxel_lifetime_w4_02_s*/result.json")
                 for p in RUNS.glob(pattern))
    with tmp.open("wb") as stream:
        bank = MeshBank(stream)
        start = mask_from(START)
        initial = hash_mask(start)
        bank.add(start, initial)
        runs = [add_pilot(p.parent, bank, initial)
                for p in sorted(RUNS.glob("topology_policy_pilot_*_s*/history.json"))]
        collect_sac_shapes(sac, bank)
        runs.extend(add_sac(d, bank, initial) for d in sac)
    tmp.replace(OUT / "chunks.bin")
    catalog = {"schema": 1, "blocks": bank.blocks, "meshes": bank.meshes, "runs": runs}
    (OUT / "catalog.json").write_text(json.dumps(catalog, ensure_ascii=False,
                                               allow_nan=False, separators=(",", ":")), encoding="utf-8")
    for run in runs:
        print(run["id"], len(run["rows"]), sum(bool(r["geometry"]) for r in run["rows"]), flush=True)
    print(f"Exported {len(runs)} runs, {len(bank.meshes)} shapes and {len(bank.blocks)} shared chunks",
          flush=True)


if __name__ == "__main__":
    main()
