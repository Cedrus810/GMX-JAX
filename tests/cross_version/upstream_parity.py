"""Run the pinned GROMACS TorchScript fixtures directly. Does not replace CTest."""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import jax
import jax.numpy as jnp
import numpy as np
import torch

jax.config.update("jax_enable_x64", True)
torch.set_num_threads(1)
SHA = {
    "2026.4/model.pt": "6fbe9a9efc76c60116e24520522d019cf2e90ec62c9a01d99d38644aff38a150",
    "2027-beta/model.pt": "a217184e6620b42e1419191895919a2f7ce0e2108dc1deb6541abacd374a101e",
    "2027-beta/model_pairs.pt": "d30a43ace62bf69fe4f8579be69f5c6379b4efe99ca574bd8b0213cbc471a960",
    "2027-beta/model_virial.pt": "662b45df33d700e9c3a9f3f8cec53aad2a7dd7a0dacb85f5f7633801038f46db",
}


def model(folder, version, name):
    path = folder/name
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA[f"{version}/{name}"]:
        raise ValueError(f"unexpected upstream TorchScript file: {path}")
    return torch.jit.load(str(path), map_location="cpu").eval()


def spc(root, version, folder):
    lines = (root/"src/testutils/simulationdatabase/spc2.gro").read_text().splitlines()
    x = torch.tensor([[float(row[k:k+8]) for k in (20,28,36)] for row in lines[2:8]],
                     dtype=torch.float32, requires_grad=True)
    z = torch.tensor([8,1,1,8,1,1], dtype=torch.int32)
    b = torch.diag(torch.tensor(list(map(float,lines[8].split()))))
    p = torch.ones(3,dtype=torch.bool)
    fn = model(folder,version,"model.pt")
    if version == "2026.4":
        e,f = fn(x,z,b,p)
    else:
        result = fn({"positions":x,"atomic-numbers":z,"box":b,"pbc":p})
        e,f = result["energy"],result["forces"]
    xml = ET.parse(folder/"refdata/NNPotForceProviderTest_CanCalculateForces.xml")
    ref = np.array([float(a.text) for a in xml.findall(".//Real")])
    actual = np.r_[e.item(),f.detach().numpy().ravel()]
    np.testing.assert_allclose(actual,ref,rtol=0,atol=1e-6)
    return dict(schema=str(fn.forward.schema),energy=e.item(),forces=f.detach().tolist(),
                max_abs=float(abs(actual-ref).max()))


def gaussian(x, eps, box):
    # Row coordinates, right strain. The upstream model uses the transpose convention.
    a = jnp.eye(3) + eps
    b = box @ a
    s = (x @ a) @ jnp.linalg.inv(b)
    ds = s[None,:,:] - s[:,None,:]
    d = (ds - jnp.round(ds)) @ b
    return 10*jnp.triu(jnp.exp(-jnp.sum(d*d,axis=-1)/.0225),1).sum()


def weighted(x, z, pairs, shifts):
    a,b = pairs.T
    d = x[a]-x[b]+shifts
    return jnp.sum(z[a]*z[b]*jnp.sum(d*d,axis=-1))


def compare(folder):
    pair = model(folder,"2027-beta","model_pairs.pt")
    virial = model(folder,"2027-beta","model_virial.pt")
    pair_fn = jax.jit(jax.value_and_grad(weighted))
    vir_fn = jax.jit(jax.value_and_grad(gaussian,(0,1)))
    b = np.array([[1.4,0,0],[.32,1.3,0],[-.16,.23,1.2]])
    seed = np.array([[.25,.95,.3],[.3,.08,.36],[.31,.16,.29]])
    rng = np.random.default_rng(20261219)
    errors = []
    for i in range(100):
        x = (seed+rng.uniform(-.02,.02,seed.shape)) @ b
        z = np.array([8,1,1],np.int32)
        if i%2:
            x,z = x[[2,0,1]],z[[2,0,1]]
        pairs = np.array([[0,1],[0,2],[1,2]],np.int32)
        delta = x[pairs[:,0]]-x[pairs[:,1]]
        shifts = -np.rint(delta @ np.linalg.inv(b)) @ b
        tx = torch.tensor(x,requires_grad=True)
        args = {"positions":tx,"box":torch.tensor(b),"atomic-numbers":torch.tensor(z),
                "pairs":torch.tensor(pairs),"shifts":torch.tensor(shifts)}
        pe = pair(args)["energy"]
        pf = -torch.autograd.grad(pe,tx)[0].detach().numpy()
        je,jg = pair_fn(x,z,pairs,shifts)
        result = virial(args)
        ge,(gx,gs) = vir_fn(x,np.zeros((3,3)),b)
        errors.append([abs(pe.item()-float(je)),np.max(abs(pf+np.array(jg))),
                       abs(result["energy"].item()-float(ge)),
                       np.max(abs(result["forces"].detach().numpy()+np.array(gx))),
                       np.max(abs(result["virial"].detach().numpy()-.5*np.array(gs)))])
    maxima = np.max(errors,axis=0)
    np.testing.assert_allclose(maxima,0,atol=1e-9)
    return dict(frames=len(errors),max_abs=dict(zip(
        ["pair_E","pair_F","gaussian_E","gaussian_F","gaussian_virial"],maxima.tolist())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("gmx2026",type=Path)
    parser.add_argument("gmx2027",type=Path,nargs="?")
    parser.add_argument("--output",type=Path,default=Path("baseline.json"))
    args = parser.parse_args()
    report = {"torch":torch.__version__,"jax":jax.__version__}
    for version,root in [("2026.4",args.gmx2026),("2027-beta",args.gmx2027)]:
        if root is None:
            continue
        folder = root/"src/gromacs/applied_forces/nnpot/tests"
        report[version] = spc(root,version,folder)
        print(version, report[version],flush=True)
        if version == "2027-beta":
            report["torch_jax"] = compare(folder)
            print(report["torch_jax"],flush=True)
    args.output.write_text(json.dumps(report,indent=2)+"\n")
