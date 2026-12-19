#!/usr/bin/env python3
"""A1 Torch/MACE-JAX parity harness.

This deliberately loads a Torch checkpoint only after the caller opts in with
``--allow-pickle``.  The official MACE ``.model`` files are PyTorch object
pickles, so a checkpoint must be downloaded from the pinned URL or supplied
with an independently checked SHA-256 digest before it is opened.

The harness uses the same explicit graph for both implementations.  It checks
the directed edge multiset and image shifts, then compares energy, forces and
stress for deterministic perturbed water frames.  It saves the converted JAX
state and a JSON report for later compiler work.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import urllib.request
from pathlib import Path

import numpy as np


MODEL_URL = (
    "https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0/"
    "2023-12-10-mace-128-L0_energy_epoch-249.model"
)
OFFICIAL_SHA256 = "2ddb079cee0e131eaaf6912ba581b394551ead283e95c99cfe78c605d10b5736"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(path: Path) -> None:
    if path.exists():
        raise FileExistsError(
            f"refusing to overwrite existing checkpoint {path}; remove it only after review"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    request = urllib.request.Request(MODEL_URL, headers={"User-Agent": "GMX-JAX-A1/1"})
    with urllib.request.urlopen(request, timeout=120) as source, partial.open("wb") as target:
        while True:
            block = source.read(1 << 20)
            if not block:
                break
            target.write(block)
    partial.replace(path)


def _load_torch_model(checkpoint: Path, *, allow_pickle: bool):
    # This is an intentional, explicit trust boundary.  Do not remove this
    # guard merely to make an arbitrary user-supplied .pt file load.
    if not allow_pickle:
        raise RuntimeError(
            "Refusing to execute a PyTorch pickle. Re-run with "
            "--allow-pickle after checking the checkpoint digest."
        )
    import torch

    try:
        bundle = torch.load(checkpoint, map_location="cpu", weights_only=False)
    except TypeError:
        bundle = torch.load(checkpoint, map_location="cpu")
    model = bundle["model"] if isinstance(bundle, dict) and "model" in bundle else bundle
    if not isinstance(model, torch.nn.Module):
        raise TypeError(f"checkpoint did not contain a torch.nn.Module: {type(model)!r}")
    model.eval()
    return model.double()


def _make_atoms(positions: np.ndarray, *, pbc: bool):
    from ase import Atoms

    return Atoms(
        numbers=[8, 1, 1],
        positions=positions,
        cell=np.eye(3) * 20.0,
        pbc=pbc,
    )


def _torch_graph(model, atoms):
    from mace import data as mace_data
    from mace.tools import torch_geometric
    from mace.tools.utils import AtomicNumberTable

    config = mace_data.config_from_atoms(atoms)
    atomic_numbers_value = model.atomic_numbers
    if hasattr(atomic_numbers_value, "detach"):
        atomic_numbers_value = atomic_numbers_value.detach().cpu().numpy()
    atomic_numbers = np.asarray(atomic_numbers_value).tolist()
    table = AtomicNumberTable(atomic_numbers)
    heads = getattr(model, "heads", None) or ["Default"]
    graph = mace_data.AtomicData.from_config(
        config,
        z_table=table,
        cutoff=float(model.r_max),
        heads=list(heads),
    )
    return torch_geometric.Batch.from_data_list([graph])


def _jax_graph(model_config, positions, *, pbc: bool):
    from mace_jax.data.utils import (
        AtomicNumberTable,
        Configuration,
        graph_from_configuration,
    )
    import jax.numpy as jnp

    atomic_numbers = np.array([8, 1, 1], dtype=np.int32)
    configuration = Configuration(
        atomic_numbers=atomic_numbers,
        positions=np.asarray(positions, dtype=np.float64),
        cell=np.eye(3) * 20.0,
        pbc=(pbc, pbc, pbc),
        charges=np.zeros(3),
        total_charge=0.0,
        total_spin=1.0,
    )
    table = AtomicNumberTable(tuple(int(z) for z in model_config["atomic_numbers"]))
    graph = graph_from_configuration(
        configuration,
        cutoff=float(model_config["r_max"]),
        z_table=table,
    )
    # This is a single unpadded graph. jraph padding masks assume a final
    # padding graph, so applying them here would mask every real atom.
    species = jnp.asarray(graph.nodes.species, dtype=jnp.int32)
    data = dict(positions=jnp.asarray(positions), cell=jnp.asarray(graph.globals.cell),
                pbc=jnp.asarray(graph.globals.pbc).reshape(1,3),
                node_attrs=jnp.eye(len(model_config["atomic_numbers"]))[species],
                node_attrs_index=species, node_mask=jnp.ones(len(positions)),
                head=jnp.zeros(1,dtype=jnp.int32),
                batch=jnp.zeros(len(positions),dtype=jnp.int32),
                ptr=jnp.array([0,len(positions)],dtype=jnp.int32),
                edge_index=jnp.stack([graph.senders,graph.receivers]),
                shifts=jnp.asarray(graph.edges.shifts),
                unit_shifts=jnp.asarray(graph.edges.unit_shifts))
    return graph, data


def _edge_signature_torch(batch):
    edge_index = batch["edge_index"].detach().cpu().numpy()
    shifts = batch["shifts"].detach().cpu().numpy()
    unit_shifts = batch["unit_shifts"].detach().cpu().numpy()
    return sorted(
        (
            int(edge_index[0, i]),
            int(edge_index[1, i]),
            *np.asarray(shifts[i]).tolist(),
            *np.asarray(unit_shifts[i]).tolist(),
        )
        for i in range(edge_index.shape[1])
    )


def _edge_signature_jax(graph):
    return sorted(
        (
            int(graph.senders[i]),
            int(graph.receivers[i]),
            *np.asarray(graph.edges.shifts[i]).tolist(),
            *np.asarray(graph.edges.unit_shifts[i]).tolist(),
        )
        for i in range(graph.senders.shape[0])
    )


def _torch_outputs(model, batch):
    import torch

    data = batch.to_dict()
    data["positions"] = data["positions"].detach().requires_grad_(True)
    dtype = next(model.parameters()).dtype
    for key, value in list(data.items()):
        if torch.is_tensor(value) and torch.is_floating_point(value):
            data[key] = value.to(dtype)
    with torch.enable_grad():
        output = model(data, compute_force=True, compute_stress=True)
    return {
        key: None if output[key] is None else output[key].detach().cpu().numpy()
        for key in ("energy", "forces", "stress", "virials")
    }


KJ = 96.48533212331


def physical_output(y):
    return KJ*np.concatenate((np.ravel(y["energy"]),10*np.ravel(y["forces"]),
                              -np.ravel(y["virials"])))


def export_water(out, graphdef, state, template, rows):
    import jax
    import jax.numpy as jnp
    from jaxlib import xla_client

    @jax.jit
    def evaluate(x, box, src, dst, image, mask):
        b = box*10
        graph = dict(template, positions=x*10, cell=b[None,:,:],
                     edge_index=jnp.stack((dst,src)),
                     unit_shifts=image.astype(x.dtype), shifts=image.astype(x.dtype)@b)
        y = graphdef.apply(state)(graph, compute_force=True, compute_stress=True)[0]
        flat = KJ*jnp.concatenate((y["energy"].ravel(),10*y["forces"].ravel(),
                                   -y["virials"].ravel()))
        # No padded edges in this model specialization. Reject unsupported masks.
        return jnp.where(jnp.all(mask==1), flat, jnp.nan)

    print("Lowering fixed OHH E/F/strain",flush=True)
    lowered = evaluate.lower(*rows[0][:-1])
    text = str(lowered.compiler_ir("stablehlo"))
    calls = [line[:220] for line in text.splitlines() if "stablehlo.custom_call" in line]
    if calls:
        raise RuntimeError(f"unexpected custom calls: {calls[:3]}")
    (out/"efs.mlir").write_text(text)
    options=xla_client.CompileOptions()
    options.num_replicas=options.num_partitions=1
    (out/"options.pb").write_bytes(options.SerializeAsString())
    with (out/"efs.vectors").open("wb") as stream:
        stream.write(struct.pack("<4I",3,6,1,len(rows)))
        for row in rows:
            stream.write(struct.pack("<I",6))
            for arr in (*row[:5],row[-1]):
                stream.write(arr.tobytes(order="C"))
    print("Wrote EFS program and independent Torch vectors",flush=True)


def run(args: argparse.Namespace) -> dict:
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("JAX_ENABLE_X64", "1")
    print("Loading Torch/JAX and MACE", flush=True)
    import torch
    torch.set_default_dtype(torch.float64)
    import jax
    from flax import serialization
    from mace_jax.cli.mace_jax_from_torch import convert_model, _serialize_for_json
    from mace_jax.tools.import_from_torch import extract_config_mace_model
    from mace_jax.nnx_utils import state_to_serializable_dict

    checkpoint = Path(args.checkpoint)
    if args.download:
        _download(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    digest = _sha256(checkpoint)
    if not args.sha256:
        raise RuntimeError("an expected --sha256 is required before loading a checkpoint")
    if digest.lower() != args.sha256.lower():
        raise RuntimeError(f"checkpoint SHA-256 mismatch: {digest}")

    print("Verified checkpoint", digest, flush=True)
    torch_model = _load_torch_model(checkpoint, allow_pickle=args.allow_pickle)
    config = extract_config_mace_model(torch_model)
    if "error" in config:
        raise RuntimeError(config["error"])
    config["torch_model_class"] = type(torch_model).__name__
    print("Converting",type(torch_model).__name__,flush=True)
    graphdef, state, template = convert_model(torch_model, config)
    @jax.jit
    def apply(state, data):
        return graphdef.apply(state)(data, compute_force=True, compute_stress=True)[0]

    rng = np.random.default_rng(args.seed)
    # Two atoms straddle the x boundary.  This forces a non-zero periodic image
    # into the canonical graph while the 20 A cell remains larger than 2*r_max.
    cell = 20.0
    base = np.array([[0.20, 0.0, 0.0], [19.24, 0.0, 0.0], [0.44, 0.93, 0.0]])
    results, rows = [], []
    for frame in range(args.frames):
        positions = base if frame == 0 else (base + rng.normal(0.0, args.jitter, base.shape)) % cell
        torch_batch = _torch_graph(torch_model, _make_atoms(positions, pbc=True))
        jax_graph, jax_data = _jax_graph(config, positions, pbc=True)
        torch_edges = _edge_signature_torch(torch_batch)
        jax_edges = _edge_signature_jax(jax_graph)
        if torch_edges != jax_edges:
            raise RuntimeError(f"edge mismatch in frame {frame}: {len(torch_edges)} vs {len(jax_edges)}")
        nonzero_images = sum(any(abs(value) > 1e-12 for value in edge[2:5]) for edge in torch_edges)
        if frame == 0 and nonzero_images == 0:
            raise RuntimeError("periodic cross-boundary fixture produced no non-zero image")
        # Feed the exact Torch-produced edge_index, shifts and unit_shifts to
        # JAX after checking the independently built graph.  This makes the
        # numerical comparison an explicit same-graph test.
        import jax.numpy as jnp

        torch_dict = torch_batch.to_dict()
        jax_data = dict(jax_data)
        jax_data["edge_index"] = jnp.asarray(torch_dict["edge_index"].detach().cpu().numpy())
        jax_data["shifts"] = jnp.asarray(torch_dict["shifts"].detach().cpu().numpy())
        jax_data["unit_shifts"] = jnp.asarray(torch_dict["unit_shifts"].detach().cpu().numpy())
        np.testing.assert_array_equal(jax_data["node_attrs"],torch_dict["node_attrs"].numpy())
        torch_out = _torch_outputs(torch_model, torch_batch)
        jax_out = apply(state, jax_data)
        frame_report = {
            "frame": frame,
            "edges": len(torch_edges),
            "nonzero_image_edges": nonzero_images,
            "max_abs": {},
        }
        for key in ("energy", "forces", "stress", "virials"):
            left, right = np.asarray(torch_out[key]), np.asarray(jax_out[key])
            if left.shape != right.shape:
                raise RuntimeError(f"{key} shape mismatch in frame {frame}: {left.shape} vs {right.shape}")
            if not np.isfinite(left).all() or not np.isfinite(right).all():
                raise ValueError(f"non-finite {key} in frame {frame}")
            diff = np.abs(left - right)
            frame_report["max_abs"][key] = float(np.max(diff))
        if len(torch_edges) != 6 or len(config.get("heads", ["default"])) != 1:
            raise ValueError("only single-head OHH with six directed edges is supported")
        # MACE uses receiver - sender + image, whereas nnpot_frame uses src - dst + image.
        sender, receiver = np.asarray(jax_data["edge_index"],dtype=np.int32)
        im = np.asarray(jax_data["unit_shifts"])
        np.testing.assert_array_equal(im,np.rint(im))
        rows.append((positions.copy()/10, np.eye(3)*cell/10, receiver, sender, im.astype(np.int32),
                     np.ones(6,np.int32), physical_output(torch_out)))
        results.append(frame_report)
        if frame == 0:
            print(frame_report,flush=True)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    output.joinpath("model_config.json").write_text(json.dumps(_serialize_for_json(config), indent=2, default=str))
    output.joinpath("checkpoint.sha256").write_text(digest + "  " + str(checkpoint) + "\n")
    output.joinpath("jax_state.msgpack").write_bytes(serialization.to_bytes(state_to_serializable_dict(state)))
    report = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": digest,
        "jax": jax.__version__,
        "frames": args.frames,
        "seed": args.seed,
        "jitter_angstrom": args.jitter,
        "torch_model_class": type(torch_model).__name__,
        "r_max_angstrom": float(config["r_max"]),
        "units": {
            "positions": "Angstrom",
            "energy": "eV",
            "forces": "eV/Angstrom",
            "stress": "eV/Angstrom^3",
            "virials": "eV",
        },
        "same_graph": True,
        "periodic_cross_boundary": True,
        "results": results,
        "max_abs": {
            key: max(row["max_abs"][key] for row in results)
            for key in ("energy", "forces", "stress", "virials")
        },
        "status": "diagnostic_pass" if max(
            row["max_abs"][key] for row in results for key in ("energy", "forces", "stress", "virials")
        ) < args.tolerance else "diagnostic_review",
    }
    output.joinpath("parity.json").write_text(json.dumps(report, indent=2))
    if report["status"] == "diagnostic_pass":
        arrays = [np.stack(a) for a in zip(*rows)]
        np.savez(output/"reference_frames.npz", **dict(zip(
            ("x","box","src","dst","image","mask","torch_efs"),arrays)))
        if args.export_aot:
            if digest != OFFICIAL_SHA256:
                raise ValueError("AOT test is specialized to the pinned MP-small model")
            export_water(output, graphdef, state, jax_data, rows)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="mace/checkpoints/mp-small.model")
    parser.add_argument("--download", action="store_true", help="download the pinned official MP-small checkpoint")
    parser.add_argument("--sha256", default=OFFICIAL_SHA256, help="expected checkpoint SHA-256")
    parser.add_argument("--allow-pickle", action="store_true", help="explicitly permit loading the checked Torch pickle")
    parser.add_argument("--output", default="mace/results/mp-small")
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--jitter", type=float, default=0.01)
    parser.add_argument("--tolerance", type=float, default=2e-4)
    parser.add_argument("--export-aot", action="store_true")
    args = parser.parse_args()
    if args.frames < 1 or args.frames > 100:
        parser.error("--frames must be 1..100")
    report = run(args)
    print(json.dumps(report, indent=2))
    if report["status"] != "diagnostic_pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
