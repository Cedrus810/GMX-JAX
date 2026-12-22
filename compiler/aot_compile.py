#!/usr/bin/env python3
"""Compile one CompileRequest into a self-checked AOT package (grompp side).

Usage: aot_compile.py REQUEST.json OUTDIR

Environment:
  GMX_NNPOT_AOT_PLUGIN  absolute path of the trusted PJRT plugin for the target
  GMX_NNPOT_AOT_TOOLS   directory with nnpot_pack, nnpot_replay, nnpot_gpu_replay and
                        libgmx_nnpot_aot_runtime.so from the GMX-JAX build
  (grompp fills in the defaults chosen when GROMACS was configured)

  GMX_NNPOT_AOT_PYTHON  Python with JAX (and mace-jax, Torch for mace) that runs
                        export_gpu.py; only for fp32 programs of general shape

fp32 (GPU) programs are exported here for the atoms and edge capacity of the
request when importer is "analytic_pair", or "mace" with a .model checkpoint.
Otherwise model_path must be an already converted program:
  importer "mace"           model_path is an A1 conversion directory with PASS
                            (e.g. tests/cross_version/prepared), MP-small O-H-H
  importer "analytic_pair"  model_path is a pair fixture directory with shape
                            (e.g. tests/cross_version/fixtures/multi)
Compilation happens here, never in mdrun. The package is cold-loaded and
replayed in a separate process before it is reported as usable.
Standard library only.
"""
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import NamedTuple

REQUIRED = {"schema_version", "host_version", "importer", "model_path", "atomic_numbers", "pbc",
            "cutoff_nm", "edge_capacity", "precision", "requested_outputs", "target", "policy"}


def fail(message):
    print(f"aot_compile: {message}", file=sys.stderr)
    sys.exit(1)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_request(req):
    missing = REQUIRED - set(req)
    if missing:
        fail(f"request misses {sorted(missing)}")
    if req["schema_version"] != "0.1.0" or req["policy"] != "strict" or req["precision"] not in ("fp32", "fp64"):
        fail("need schema_version 0.1.0, policy strict, precision fp32 or fp64")
    if req["host_version"] not in ("gmx2026", "gmx2027"):
        fail("unknown host_version")
    if req["pbc"] != "xyz":
        fail("only pbc xyz is supported")
    target = req["target"]
    if target.get("mode") != "local" or target.get("platform") not in ("cpu", "cuda"):
        fail("target must be local cpu or local cuda")
    if req["precision"] == "fp32" and target["platform"] != "cuda":
        fail("fp32 is the GPU path")
    outputs = set(req["requested_outputs"])
    if not {"energy", "forces"} <= outputs or not outputs <= {"energy", "forces", "strain_deriv"}:
        fail("requested_outputs must contain energy and forces")


class Program(NamedTuple):
    """StableHLO program with its reference vectors; kind is the nnpot_pack flag, "" for the pair fixture."""
    mlir: Path
    options: Path
    vectors: Path
    kind: str


def converted(req):
    """Program of an already converted directory, checked against the request."""
    model = Path(req["model_path"])
    if not model.is_dir():
        fail(f"model_path must be a converted directory: {model}")
    numbers = req["atomic_numbers"]
    cutoff = float(req["cutoff_nm"])
    capacity = int(req["edge_capacity"])
    if req["importer"] == "mace":
        if not (model/"PASS").is_file():
            fail(f"{model} has no PASS marker from a successful A1 conversion")
        if (model/"SHA256SUMS").is_file():
            subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=model, check=True)
        config = json.loads((model/"model_config.json").read_text())
        if numbers != [8, 1, 1]:
            fail(f"MP-small program is specialised to O-H-H, got atomic numbers {numbers}")
        if abs(cutoff - float(config["r_max"])/10) > 1e-6:  # mdp real may be float32
            fail(f"cutoff_nm {cutoff} differs from model r_max {config['r_max']} Angstrom")
        if capacity != 6:
            fail("this converted program needs nnpot-aot-edge-capacity = 6")
        single = req["precision"] == "fp32"
        return Program(model/"efs.mlir", model/"options.pb", model/"efs.vectors",
                       "--mp-small-ohh-f32" if single else "--mp-small-ohh")
    if req["importer"] == "analytic_pair":
        n, c = map(int, (model/"shape").read_text().split())
        if len(numbers) != n or capacity != c:
            fail(f"fixture shape N={n} C={c} differs from request N={len(numbers)} C={capacity}")
        if abs(cutoff - 0.4) > 1e-6:  # mdp real may be float32
            fail("smooth_pair cutoff is 0.4 nm")
        return Program(model/"efs.mlir", model/"options.pb", model/"efs.vectors", "")
    fail(f"importer {req['importer']} is not available")


def exported(req, request_path, out):
    """Program exported now, by export_gpu.py, for the atoms and capacity of the request."""
    python = os.environ.get("GMX_NNPOT_AOT_PYTHON", "")
    if not python.startswith("/"):
        fail("set GMX_NNPOT_AOT_PYTHON to the absolute path of a Python with JAX")
    here = Path(__file__).resolve().parent
    if req["importer"] == "analytic_pair" and abs(float(req["cutoff_nm"]) - 0.4) > 1e-6:
        fail("smooth_pair cutoff is 0.4 nm")
    env = dict(os.environ)
    if req["importer"] == "mace":
        paths = []
        for name in ("mace", "mace-jax"):
            with tarfile.open(here/"mace"/"sources"/f"{name}.tar.gz") as archive:
                archive.extractall(out/"sources", filter="data")
            paths.append(str(out/"sources"/name))
        env["PYTHONPATH"] = os.pathsep.join(paths + [p for p in [env.get("PYTHONPATH")] if p])
        env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"  # e3nn 0.4.4 bundled constants
    subprocess.run([python, str(here/"export_gpu.py"), str(request_path), str(out/"export")], env=env, check=True)
    return Program(out/"export/efs.mlir", out/"export/options.pb", out/"export/efs.vectors", "--f32")


def fp32(mlir, out):
    subprocess.run([sys.executable, str(Path(__file__).resolve().with_name("ir_f32.py")), str(mlir), str(out)],
                   check=True)
    return out


def unpacked(mlir, out):
    """mlir, or its .gz next to it unpacked to out."""
    if mlir.is_file():
        return mlir
    packed = mlir.with_name(mlir.name + ".gz")
    if not packed.is_file():
        fail(f"missing {mlir}")
    with gzip.open(packed, "rb") as src, open(out, "wb") as dst:
        shutil.copyfileobj(src, dst)
    return out


def main():
    if len(sys.argv) != 3:
        fail("usage: aot_compile.py REQUEST.json OUTDIR")
    req = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2]).resolve()
    check_request(req)
    plugin = os.environ.get("GMX_NNPOT_AOT_PLUGIN", "")
    tools = Path(os.environ.get("GMX_NNPOT_AOT_TOOLS", ""))
    if not plugin.startswith("/") or not Path(plugin).is_file():
        fail("set GMX_NNPOT_AOT_PLUGIN to the absolute PJRT plugin path")
    single = req["precision"] == "fp32"
    replay = "nnpot_gpu_replay" if single else "nnpot_replay"
    for tool in ("nnpot_pack", replay):
        if not (tools/tool).is_file():
            fail(f"set GMX_NNPOT_AOT_TOOLS to the directory containing {tool}")
    out.mkdir(parents=True, exist_ok=True)
    if single and (req["importer"] == "analytic_pair" or Path(req["model_path"]).is_file()):
        program = exported(req, Path(sys.argv[1]).resolve(), out)
    else:
        program = converted(req)
    mlir = unpacked(program.mlir, out/"efs.mlir")
    if single:
        mlir = fp32(mlir, out/"efs_f32.mlir")
    n, c = len(req["atomic_numbers"]), int(req["edge_capacity"])
    platform = req["target"]["platform"]
    pending = out/"package.pending"
    t0 = time.monotonic()
    subprocess.run([str(tools/"nnpot_pack"), plugin, platform, str(mlir), str(program.options),
                    str(n), str(c), "1", str(pending), *filter(None, [program.kind])], check=True)
    t1 = time.monotonic()
    # Cold-load self-check in a fresh directory without Python environment variables.
    cold = out/"selfcheck"
    shutil.rmtree(cold, ignore_errors=True)
    cold.mkdir()
    shutil.copy(program.vectors, cold/"vectors")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    env["HOME"] = env["XDG_CACHE_HOME"] = str(cold)
    command = ([str(tools/replay), plugin, str(pending), "vectors"] if single else
               [str(tools/replay), plugin, platform, str(pending), "vectors"])
    check = subprocess.run(command,
                           cwd=cold, env=env, check=True, capture_output=True, text=True)
    t2 = time.monotonic()
    print(check.stdout, end="")
    package = out/"package.bin"
    pending.replace(package)
    report = {
        "request": req,
        "package_sha256": sha256(package),
        "package_bytes": package.stat().st_size,
        "atoms": n, "edge_capacity": c, "strain": 1,
        "plugin_sha256": sha256(plugin),
        "compile_seconds": round(t1-t0, 3),
        "selfcheck_seconds": round(t2-t1, 3),
        "selfcheck": [line for line in check.stdout.splitlines() if line.startswith(("PASS", "frames="))],
    }
    (out/"report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"AOT_PACKAGE {package} sha256={report['package_sha256']} bytes={report['package_bytes']}")


if __name__ == "__main__":
    main()
