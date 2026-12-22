#!/usr/bin/env python3
"""Export a model for a fixed atom list and a padded edge capacity (GPU path).

Usage: export_gpu.py REQUEST.json OUTDIR [--frames K]

Writes OUTDIR/efs.mlir (f64 StableHLO; ir_f32.py turns it into the fp32
program), options.pb and efs.vectors with reference frames that do not come
from the exported program: brute-force NumPy for analytic_pair, Torch for mace.

Program signature: x[N,3], box[3,3], src[C], dst[C], image[C,3], mask[C]
-> [1+3N+9] = energy, forces, strain derivative; nm and kJ/mol.
The C input edges are candidates that may lie beyond the model cutoff. When
the request has a model_edge_capacity E < C, the program first gathers the
candidates that are inside the cutoff now into E edges, so the cost of the
model follows E. MACE gets them as a table of K neighbors for each atom instead,
with K from max_neighbors_per_atom or from E. More edges than E, for MACE more
than K of one atom, give NaN for all outputs. Padded edges become the image of an atom
one box vector away, which is outside the cutoff in every box that has unique
minimum images. They are spread over all atoms, since sums over many edges of
one atom serialize on the GPU.
"""
import argparse
import json
import os
import struct
import sys
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cuda"
os.environ["JAX_ENABLE_X64"] = "1"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"  # shares the GPU with Torch and running jobs
import numpy as np  # noqa: E402

INTERVALS = 4096  # of the radial table: error of forces below fp32 rounding for MP-small
REFERENCE_EDGES = 80000  # in a MACE reference frame: Torch fp64 ran out of 11 GB with 140000


def test_box(n, reach, spacing):
    """Jittered-lattice geometry: fractional grid sites and a slightly triclinic box in nm."""
    m = int(np.ceil(n ** (1/3) - 1e-9))
    edge = max(m*spacing, 2.4*reach)
    box = edge*np.array([[1., 0, 0], [.1, 1., 0], [-.05, .08, 1.]])
    grid = np.stack(np.meshgrid(*[np.arange(m)]*3, indexing="ij"), -1).reshape(-1, 3)[:n]
    return (grid + .5)/m, box


def graph(x, box, cutoff):
    """Directed edges (src, dst, image) with |x_src - x_dst + image @ box| < cutoff, x wrapped into the box."""
    from scipy.spatial import cKDTree
    inverse = np.linalg.inv(box)
    margin = cutoff*np.linalg.norm(inverse, axis=0)
    fractional = x @ inverse
    tree = cKDTree(x)
    edges = []
    for shift in np.stack(np.meshgrid(*[[-1, 0, 1]]*3, indexing="ij"), -1).reshape(-1, 3):
        moved = fractional + shift
        src = np.flatnonzero(((moved > -margin) & (moved < 1 + margin)).all(1))
        if not len(src):
            continue
        pairs = cKDTree(x[src] + shift @ box).query_ball_tree(tree, cutoff)
        count = np.array([len(p) for p in pairs])
        if not count.sum():
            continue
        s = np.repeat(src, count)
        d = np.concatenate([np.asarray(p, int) for p in pairs if p])
        r = np.linalg.norm(x[s] - x[d] + shift @ box, axis=1)
        keep = (r < cutoff) & ((s != d) | bool(shift.any()))
        edges.append(np.c_[s, d, np.tile(shift, (len(s), 1))][keep])
    return np.concatenate(edges).astype(np.int32)


def model_edges(request):
    """Edges the model sees: the candidates themselves unless the request asks for fewer."""
    return min(int(request.get("model_edge_capacity") or request["edge_capacity"]), int(request["edge_capacity"]))


def inside(x, box, edges, cutoff):
    d = x[edges[:, 0]] - x[edges[:, 1]] + edges[:, 2:] @ box
    return edges[(d**2).sum(1) < cutoff**2]


def frames(request, count, seed=20261222):
    """Yield (x, box, candidate edges); the lattice is widened until both capacities suffice."""
    n, cutoff, capacity = len(request["atomic_numbers"]), request["cutoff_nm"], request["edge_capacity"]
    search = max(float(request.get("list_range_nm") or cutoff), cutoff)
    most = min(model_edges(request), REFERENCE_EDGES if request["importer"] == "mace" else capacity)
    rng = np.random.default_rng(seed)
    spacing = .3
    while count:
        sites, box = test_box(n, search, spacing)
        x = (sites @ box) + rng.normal(0, .02, (n, 3))
        x = (x @ np.linalg.inv(box) % 1) @ box
        edges = graph(x, box, search)
        near = inside(x, box, edges, cutoff)
        if (len(edges) > capacity or len(near) > most
                or 0 < neighbors_per_atom(request) < np.bincount(near[:, 0], minlength=1).max()):
            spacing *= 1.1
            continue
        yield x, box, edges
        count -= 1


def analytic_pair(request):
    sys.path.insert(0, str(Path(__file__).resolve().parent/"pair"))
    import jax
    import jax.numpy as jnp
    import pair

    def program(x, box, src, dst, image, mask):
        (energy, (gx, strain)) = jax.value_and_grad(pair.energy, (0, 1))(
            x, jnp.zeros((3, 3)), box, src, dst, image, mask)
        return energy, -gx, strain

    def reference(x, box, edges):
        d = x[edges[:, 0]] - x[edges[:, 1]] + edges[:, 2:] @ box
        q = 1 - (d**2).sum(1)/pair.RC**2
        grad = -6*pair.K*pair.EV*q[:, None]**2*d/pair.RC**2
        force = np.zeros_like(x)
        np.add.at(force, edges[:, 0], -grad)
        return np.r_[.5*pair.K*pair.EV*(q**3).sum(), force.ravel(), .5*(d.T @ grad).ravel()]

    return program, reference


def neighbors_per_atom(request):
    """Neighbor table width K of the MACE program; analytic_pair keeps a flat edge list (0)."""
    if request["importer"] != "mace":
        return 0
    average = model_edges(request)/len(request["atomic_numbers"])
    return int(request.get("max_neighbors_per_atom") or 8*np.ceil(1.15*average/8))


def convolve_neighbor_table(k, species):
    """Make mace-jax sum messages with batched matrix products over a table of k neighbors per atom.

    Its own path writes all components of every edge message and scatters them to
    the atoms. With the edges of atom i in rows i*k to (i+1)*k, the sum over
    neighbors of Y * (weight * feature) is one matrix product per atom and path,
    and the Clebsch-Gordan coefficients and layout changes act on atoms only.

    The weights are the last, linear layer of a network of the distance. In the
    first interaction the feature of a neighbor depends on its element only, so
    the sum runs over the inputs of that layer, separately for each element, and
    the layer acts on atoms. The layers before it are replaced by a table over the
    distance, cubic in each of its INTERVALS, unless the model transforms distances
    in a way that depends on the elements.

    Layers with weights for every element the model knows are restricted to the
    elements that are present.
    """
    import functools
    import jax
    import jax.numpy as jnp
    from e3nn_jax import Irreps
    from mace_jax.adapters.cuequivariance.fully_connected_tensor_product import FullyConnectedTensorProduct
    from mace_jax.adapters.cuequivariance.utility import ir_mul_to_mul_ir, mul_ir_to_ir_mul
    from mace_jax.adapters.e3nn.nn import FullyConnectedNet
    from mace_jax.modules import blocks

    elements, example, element = np.unique(species, return_index=True, return_inverse=True)
    first = [False]  # whether the first interaction is being traced

    class Weights:
        """Output of a linear layer that is not applied yet."""
        def __init__(self, hidden, matrix):
            self.hidden, self.matrix = hidden, matrix

        def __mul__(self, cutoff):
            return Weights(self.hidden*cutoff, self.matrix)

    class Distances:
        """Radial basis that is not evaluated yet."""
        def __init__(self, length, basis, r_max):
            self.length, self.basis, self.r_max = length, basis, r_max

        def tabulated(self, function):
            """function(basis(length)) from cubic Hermite interpolation; zero slope beyond r_max."""
            width = self.r_max/INTERVALS
            with jax.ensure_compile_time_eval():
                # The basis is singular at 0, where no atom gets to.
                node = jnp.maximum(jnp.arange(INTERVALS + 1)*width, width/2)[:, None]
                value, slope = jax.jvp(lambda r: function(self.basis(r)), (node,), (jnp.ones_like(node),))
                low, high, left, right = value[:-1], value[1:], width*slope[:-1], width*slope[1:]
                table = jnp.stack((low, left, 3*(high - low) - 2*left - right, 2*(low - high) + left + right), 1)
            position = jnp.minimum(self.length/width, INTERVALS)
            row = jnp.minimum(jax.lax.stop_gradient(position).astype(jnp.int32), INTERVALS - 1)
            t, c = position - row, table.astype(position.dtype)[row[:, 0]]
            return c[:, 0] + t*(c[:, 1] + t*(c[:, 2] + t*c[:, 3]))

    apply_network, embed = FullyConnectedNet.__call__, blocks.RadialEmbeddingBlock.__call__

    def embedding(self, lengths, *args, **options):
        if self.distance_transform_module is not None:
            return embed(self, lengths, *args, **options)
        cutoff = None if self.apply_cutoff else self.cutoff_fn(lengths)
        return Distances(lengths, lambda r: embed(self, r, *args, **options)[0], float(self.r_max)), cutoff

    def network(self, x):
        if self.hs[-1] == 1 or self.out_act:  # not the weights of a convolution
            return apply_network(self, x.basis(x.length) if isinstance(x, Distances) else x)
        *layers, last = self.layers

        def hidden(y):
            for layer in layers:
                y = layer(y)
            return y

        x = x.tabulated(hidden) if isinstance(x, Distances) else hidden(x)
        return Weights(x, last(jnp.eye(x.shape[-1], dtype=x.dtype)))

    def tracked(call):
        @functools.wraps(call)
        def interaction(self, *args, first_layer=False, **options):
            first[0] = first_layer
            return call(self, *args, first_layer=first_layer, **options)
        return interaction

    def pieces(array, operand):
        ends = np.cumsum([np.prod(shape) for shape in operand.segments])
        return [array[..., e - np.prod(shape):e].reshape(*array.shape[:-1], *shape)
                for e, shape in zip(ends, operand.segments)]

    apply_elements = FullyConnectedTensorProduct.__call__

    def element_layer(self, x, attributes, weights=None):
        """Product with the one-hot elements of the atoms: a linear layer for each element."""
        (_, product), = self.descriptor.polynomial.operations
        if (weights is not None or str(product.subscripts) != "uvw,iu,jv,kw+ijk" or len(x) != len(species)
                or any(ir.l for _, ir in Irreps(self.irreps_in2_o3))):
            return apply_elements(self, x, attributes, weights)
        weight = pieces(self._weight_param()[0].astype(x.dtype), product.operands[0])                       # [u,v,w]
        feature = pieces(mul_ir_to_ir_mul(x, Irreps(self.irreps_in1_o3)), product.operands[1])               # [n,i,u]
        chosen = jnp.eye(len(elements), dtype=x.dtype)[jnp.asarray(element)]                                # [n,z]
        out = [0]*len(product.operands[3].segments)
        for path in product.paths:
            a, b, _, d = path.indices
            each = jnp.einsum("niu,uzw->nizw", feature[b], weight[a][:, elements])
            out[d] += jnp.einsum("nizw,nz,ik->nkw", each, chosen, jnp.asarray(path.coefficients[:, 0], x.dtype))
        return ir_mul_to_mul_ir(jnp.concatenate([o.reshape(len(x), -1) for o in out], 1), Irreps(self.irreps_out_o3))

    def convolve(self, node_feats, edge_attrs, tp_weights, edge_index):
        tp, n = self.conv_tp, node_feats.shape[0]
        (_, product), = tp.descriptor.polynomial.operations
        if (str(product.subscripts) != "uv,iu,jv,kuv+ijk" or Irreps(tp.descriptor_out_irreps_str) != Irreps(tp.irreps_out_o3)
                or any(v != 1 for _, v in product.operands[2].segments)):
            raise ValueError(f"unsupported message tensor product {tp.descriptor.polynomial}")

        node_feats = mul_ir_to_ir_mul(node_feats, Irreps(tp.irreps_in1_o3))
        sender = edge_index[0].reshape(n, k)
        out = [0]*len(product.operands[3].segments)
        if first[0]:
            hidden = tp_weights.hidden.reshape(n, k, -1)
            chosen = jnp.eye(len(elements), dtype=hidden.dtype)[jnp.asarray(element)[sender]]              # [n,k,z]
            by_element = (chosen[..., None]*edge_attrs.reshape(n, k, 1, -1)).reshape(n, k, -1)
            total = jnp.einsum("nkp,nkq->npq", by_element, hidden).reshape(n, len(elements), -1, hidden.shape[-1])
            harmonic = pieces(jnp.swapaxes(total, 2, 3), product.operands[2])                              # [n,z,q,j,1]
            weight = pieces(tp_weights.matrix, product.operands[0])                                        # [q,u,1]
            feature = pieces(node_feats[example], product.operands[1])                                     # [z,i,u]
        else:
            weight = pieces((tp_weights.hidden @ tp_weights.matrix).reshape(n, k, -1), product.operands[0])  # [n,k,u,1]
            feature = pieces(node_feats[sender], product.operands[1])                                      # [n,k,i,u]
            harmonic = pieces(edge_attrs.reshape(n, k, -1), product.operands[2])                           # [n,k,j,1]
        for path in product.paths:
            a, b, c, d = path.indices
            if first[0]:
                summed = jnp.einsum("nzqj,zqiu->njiu", harmonic[c][..., 0],
                                    weight[a][None, :, None, :, 0]*feature[b][:, None])
            else:
                summed = jnp.einsum("nkj,nkiu->njiu", harmonic[c][..., 0], jnp.swapaxes(weight[a], 2, 3)*feature[b])
            out[d] += jnp.einsum("njiu,ijq->nqu", summed, jnp.asarray(path.coefficients, summed.dtype))
        return ir_mul_to_mul_ir(jnp.concatenate([o.reshape(n, -1) for o in out], 1), Irreps(tp.irreps_out_o3))

    FullyConnectedTensorProduct.__call__ = element_layer
    FullyConnectedNet.__call__ = network
    blocks.RadialEmbeddingBlock.__call__ = embedding
    for block in blocks.InteractionBlock.__subclasses__():
        block.__call__ = tracked(block.__call__)
    blocks.InteractionBlock.conv_fusion = True  # selects _fused_tensor_product
    blocks.InteractionBlock._fused_tensor_product = convolve


def mace(request):
    """MACE .model checkpoint through mace-jax; same conversion as compiler/mace/a1_parity.py."""
    sys.path.insert(0, str(Path(__file__).resolve().parent/"mace"))
    import a1_parity
    import torch
    import torch.utils.checkpoint
    torch.set_default_dtype(torch.float64)
    import jax.numpy as jnp
    from ase import Atoms
    from mace import data as mace_data
    from mace.tools import torch_geometric
    from mace.tools.utils import AtomicNumberTable
    from mace_jax.cli.mace_jax_from_torch import convert_model
    from mace_jax.modules import blocks
    from mace_jax.tools.import_from_torch import extract_config_mace_model

    model = a1_parity._load_torch_model(Path(request["model_path"]), allow_pickle=True)
    config = extract_config_mace_model(model)
    if "error" in config:
        raise RuntimeError(config["error"])
    config["torch_model_class"] = type(model).__name__
    if len(config.get("heads") or ["Default"]) != 1:
        raise ValueError("only single-head models are supported")
    if abs(float(config["r_max"])/10 - request["cutoff_nm"]) > 1e-6:
        raise ValueError(f"cutoff_nm {request['cutoff_nm']} differs from model r_max {config['r_max']} Angstrom")
    table = [int(z) for z in config["atomic_numbers"]]
    numbers = request["atomic_numbers"]
    unknown = sorted(set(numbers) - set(table))
    if unknown:
        raise ValueError(f"model has no parameters for atomic numbers {unknown}")
    species = np.array([table.index(z) for z in numbers], np.int32)
    convolve_neighbor_table(neighbors_per_atom(request), species)
    n = len(numbers)
    # The energies of the isolated atoms are large, adding them up in fp32 loses accuracy.
    isolated = float(model.atomic_energies_fn.atomic_energies.reshape(-1)[species].sum())
    blocks.AtomicEnergiesBlock.__call__ = lambda self, attributes: jnp.zeros((len(attributes), 1), attributes.dtype)
    graphdef, state, _ = convert_model(model, config)

    class Chunked(torch.nn.Module):
        """Acts on some atoms at a time: the layer needs over 1 MB per atom with all elements of MP models."""
        def __init__(self, layer):
            super().__init__()
            self.layer = layer

        def forward(self, *arrays):
            # Stopping a recomputation early raises an exception, which TorchScript layers turn into an error.
            with torch.utils.checkpoint.set_checkpoint_early_stop(False):
                return torch.cat([torch.utils.checkpoint.checkpoint(self.layer, *part, use_reentrant=False)
                                  for part in zip(*(a.split(256) for a in arrays))])

    for block in model.interactions:
        block.skip_tp = Chunked(block.skip_tp)
    model.to("cuda").requires_grad_(False)
    fixed = dict(pbc=jnp.ones((1, 3), bool), node_attrs=jnp.eye(len(table))[species],
                 node_attrs_index=jnp.asarray(species), node_mask=jnp.ones(n),
                 head=jnp.zeros(1, jnp.int32), batch=jnp.zeros(n, jnp.int32),
                 ptr=jnp.array([0, n], jnp.int32))

    def program(x, box, src, dst, image, mask):
        shift = image.astype(x.dtype)
        data = dict(fixed, positions=10*x, cell=10*box[None], edge_index=jnp.stack((dst, src)),
                    unit_shifts=shift, shifts=shift @ (10*box))
        y = graphdef.apply(state)(data, compute_force=True, compute_stress=True)[0]
        # Other energies in y come from a second forward pass, which is removed when nothing uses it.
        return (a1_parity.KJ*(y["energy"].sum() + isolated), 10*a1_parity.KJ*y["forces"],
                -a1_parity.KJ*y["virials"].reshape(3, 3))

    def reference(x, box, edges):
        atoms = Atoms(numbers=numbers, positions=10*x, cell=10*box, pbc=True)
        batch = torch_geometric.Batch.from_data_list([mace_data.AtomicData.from_config(
            mace_data.config_from_atoms(atoms), z_table=AtomicNumberTable(table),
            cutoff=float(model.r_max), heads=list(getattr(model, "heads", None) or ["Default"]))]).to("cuda")
        if batch["edge_index"].shape[1] != len(edges):
            raise RuntimeError(f"edge count {len(edges)} differs from MACE {batch['edge_index'].shape[1]}")
        return a1_parity.physical_output(a1_parity._torch_outputs(model, batch))

    return program, reference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("request", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--frames", type=int, default=2)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    n, c, e = len(request["atomic_numbers"]), int(request["edge_capacity"]), model_edges(request)
    k = neighbors_per_atom(request)
    program, reference = {"analytic_pair": analytic_pair, "mace": mace}[request["importer"]](request)

    import jax
    import jax.numpy as jnp
    from jaxlib import xla_client

    def flat(x, box, src, dst, image, real):
        """Model edges in a list of e, padding spread over the atoms."""
        if e < c:
            # Slot e collects the edges that do not fit; NaN coordinates then give NaN outputs.
            slot = jnp.where(real, jnp.minimum(jnp.cumsum(real, dtype=jnp.int32) - 1, e), e + 1)
            chosen = jnp.full(e + 1, -1, jnp.int32).at[slot].set(jnp.arange(c, dtype=jnp.int32), mode="drop")
            x = jnp.where(chosen[e] >= 0, jnp.nan, x)
            chosen = chosen[:e]
            real = chosen >= 0
            src, dst, image = src[chosen], dst[chosen], image[chosen]
        spread = jnp.arange(len(real), dtype=src.dtype) % n
        return x, jnp.where(real, src, spread), jnp.where(real, dst, spread), image, real

    def table(x, box, src, dst, image, real):
        """Model edges in n rows of k, row i for src = i, padded with atom i itself."""
        _, order = jax.lax.sort_key_val(jnp.where(real, src, n), jnp.arange(c, dtype=jnp.int32))
        count = jax.ops.segment_sum(real.astype(jnp.int32), src, n)
        column, atom = jnp.arange(k, dtype=jnp.int32), jnp.arange(n, dtype=src.dtype)[:, None]
        real = column < count[:, None]
        chosen = order[jnp.minimum((jnp.cumsum(count) - count)[:, None] + column, c - 1)]
        x = jnp.where(jnp.any(count > k), jnp.nan, x)
        return (x, jnp.broadcast_to(atom, (n, k)).ravel(), jnp.where(real, dst[chosen], atom).ravel(),
                image[chosen].reshape(-1, 3), real.ravel())

    @jax.jit
    def evaluate(x, box, src, dst, image, mask):
        real = mask != 0
        if e < c or k:
            d = x[src] - x[dst] + image.astype(x.dtype) @ box
            real &= (d*d).sum(1) < request["cutoff_nm"]**2
        x, src, dst, image, real = (table if k else flat)(x, box, src, dst, image, real)
        energy, force, strain = program(
            x, box, src, dst, jnp.where(real[:, None], image, jnp.array([1, 0, 0], image.dtype)), jnp.where(real, 1, 0))
        # Without the barrier XLA can fuse the energy sum into the concatenation, where a single
        # GPU thread adds all edges.
        energy, force, strain = jax.lax.optimization_barrier((energy, force, strain))
        return jnp.concatenate((energy.reshape(1), force.ravel(), strain.ravel()))

    f64 = lambda *shape: jax.ShapeDtypeStruct(shape, jnp.float64)  # noqa: E731
    i32 = lambda *shape: jax.ShapeDtypeStruct(shape, jnp.int32)  # noqa: E731
    text = str(evaluate.lower(f64(n, 3), f64(3, 3), i32(c), i32(c), i32(c, 3), i32(c)).compiler_ir("stablehlo"))
    if "stablehlo.custom_call" in text:
        raise RuntimeError("program contains custom calls: " + next(
            line.strip()[:200] for line in text.splitlines() if "stablehlo.custom_call" in line))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"efs.mlir").write_text(text)
    options = xla_client.CompileOptions()
    options.num_replicas = options.num_partitions = 1
    (args.out/"options.pb").write_bytes(options.SerializeAsString())
    with (args.out/"efs.vectors").open("wb") as stream:
        stream.write(struct.pack("<4I", n, c, 1, args.frames))
        for x, box, edges in frames(request, args.frames):
            near = inside(x, box, edges, request["cutoff_nm"])
            stream.write(struct.pack("<I", len(edges)))
            for a in (x, box, edges[:, 0], edges[:, 1], edges[:, 2:], reference(x, box, near)):
                stream.write(np.ascontiguousarray(a).tobytes())
            print(f"reference frame: atoms={n} candidates={len(edges)}/{c} model_edges={len(near)}/{e}", flush=True)
    print(f"EXPORTED {request['importer']} atoms={n} capacity={c} "
          f"{f'neighbors={k}' if k else f'model_edges={e}'} JAX {jax.__version__}")


if __name__ == "__main__":
    main()
