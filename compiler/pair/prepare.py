"""Generate static pair-model programs and independent C host replay vectors."""
import argparse
import json
from pathlib import Path
import struct
import os

os.environ["JAX_PLATFORMS"] = "cpu"  # Target-specific compilation happens in bin/pack
import jax
import numpy as np
from jaxlib import xla_client
from pair import frame, graph, reference, kernel, RC


def prepare(request, out):
    fields = {"schema", "model", "atoms", "capacity", "frames", "seed"}
    if set(request) != fields or request["model"] != "smooth_pair" or request["schema"] != 1:
        raise ValueError("require schema 1 smooth_pair and exactly " + str(sorted(fields)))
    n, c, steps, seed = [request[k] for k in ("atoms", "capacity", "frames", "seed")]
    if any(type(i) is not int for i in (n,c,steps,seed)) or not (
            2 <= n <= 128 and 1 <= c <= 65536 and 1 <= steps <= 10000 and seed >= 0):
        raise ValueError("fixture limits N=2..128, C=1..65536, frames=1..10000, seed>=0")
    rng = np.random.default_rng(seed)
    x, box = frame()
    x = np.vstack([x, rng.random((n-2,3)) @ box])
    frac = x @ np.linalg.inv(box)
    out.mkdir(exist_ok=True, parents=True)
    options = xla_client.CompileOptions()
    options.num_replicas = options.num_partitions = 1
    (out/"options.pb").write_bytes(options.SerializeAsString())
    variants = {"ef": kernel(False), "efs": kernel(True)}
    for tag, fn in variants.items():
        strain = tag == "efs"
        rng = np.random.default_rng(seed+1)
        with (out/f"{tag}.vectors").open("wb") as stream:
            stream.write(struct.pack("<4I", n,c,strain,steps))
            for i in range(steps):
                y = x.copy() if not i else ((frac+rng.normal(0,.055,frac.shape)) % 1) @ box
                if i == 1 and n == 2:
                    y[1] = y[0]+[.5,0,0]
                    y = (y @ np.linalg.inv(box) % 1) @ box
                src,dst,image,mask = graph(y,box,c)
                args = y,box,src,dst,image,mask
                if not i:
                    module = str(fn.lower(*args).compiler_ir("stablehlo"))
                    if "custom_call" in module:
                        raise ValueError("unexpected custom call")
                    (out/f"{tag}.mlir").write_text(module)
                ref = reference(y,box)[:1+3*n+9*strain]
                np.testing.assert_allclose(fn(*args),ref,rtol=1e-11,atol=1e-9)
                stream.write(struct.pack("<I",int(mask.sum())))
                for a in (y,box,src,dst,image,ref):
                    stream.write(a.tobytes())
    (out/"request.json").write_text(json.dumps(request,indent=2))
    (out/"shape").write_text(f"{n} {c}\n")
    print(f"Generated {steps} frames, N={n}, C={c}, cutoff={RC} nm, JAX {jax.__version__}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("request",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    prepare(json.loads(args.request.read_text()),args.output)
