"""CPU fixture. Row vectors in nm. src sends to dst, image shifts src."""
from itertools import combinations, product

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
RC = 0.4
K = 0.75  # eV
EV = 96.48533212331  # kJ/mol


def frame():
    box = np.array([[1.4, 0., 0.], [.32, 1.3, 0.], [-.16, .23, 1.2]])
    return np.array([[.25, .95, .3], [.30, .08, .36]]) @ box, box


def graph(x, box, capacity):
    """All-periodic reference search. Face heights > 2rc guarantee uniqueness."""
    if x.ndim != 2 or x.shape[1] != 3 or not len(x) or box.shape != (3, 3):
        raise ValueError("invalid frame shape")
    if not np.isfinite(x).all() or not np.isfinite(box).all() or np.linalg.det(box) <= 0:
        raise ValueError("invalid coordinates or box")
    inv = np.linalg.inv(box)
    if np.any(2 * RC * np.linalg.norm(inv, axis=0) >= 1):
        raise ValueError("box too small for unique images")
    edges = []
    for i, j in combinations(range(len(x)), 2):
        delta = x[j] - x[i]
        shift = -np.rint(delta @ inv)
        if np.any(np.abs(shift) > np.iinfo(np.int32).max):
            raise OverflowError("image out of range")
        d = delta + shift @ box
        if d @ d < RC**2:
            edges.extend([(j, i, shift), (i, j, -shift)])
    if len(edges) > capacity:
        raise OverflowError(f"need {len(edges)} directed edges, capacity {capacity}")
    src, dst, mask = np.zeros((3, capacity), np.int32)
    image = np.zeros((capacity, 3), np.int32)
    for k, (j, i, shift) in enumerate(edges):
        src[k], dst[k], image[k], mask[k] = j, i, shift, 1
    return src, dst, image, mask


def reference(x, box):
    """Independent 27-image enumeration for wrapped test frames, one count per pair."""
    energy, forces, strain = 0., np.zeros_like(x), np.zeros_like(box)
    for i, j in combinations(range(len(x)), 2):
        for shift in product((-1, 0, 1), repeat=3):
            d = x[j] - x[i] + shift @ box
            q = 1 - d.dot(d) / RC**2
            if q <= 0:
                continue
            energy += K * EV * q**3
            grad = -6 * K * EV * q**2 * d / RC**2
            forces[i] += grad
            forces[j] -= grad
            strain += np.outer(d, grad)
    return np.r_[energy, forces.ravel(), strain.ravel()]


def energy(x, eps, box, src, dst, image, mask):
    d = (x[src] - x[dst] + image.astype(x.dtype) @ box) @ (jnp.eye(3) + eps)
    angstrom = 10 * jnp.where(mask[:, None] != 0, d, 1.)
    q = jnp.maximum(0., 1 - (angstrom**2).sum(axis=1) / (10 * RC)**2)
    return .5 * EV * K * jnp.sum(mask * q**3)


def kernel(strain):
    def evaluate(x, box, src, dst, image, mask):
        args = (x, jnp.zeros((3, 3)), box, src, dst, image, mask)
        e, grads = jax.value_and_grad(energy, (0, 1) if strain else (0,))(*args)
        parts = [e.reshape(1), -grads[0].ravel()]
        if strain:
            parts.append(grads[1].ravel())
        return jnp.concatenate(parts)
    return jax.jit(evaluate)
