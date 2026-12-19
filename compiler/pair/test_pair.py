import json
from pathlib import Path
import unittest

import numpy as np
from pair import frame, graph, kernel, reference, RC

evaluate = kernel(True)


class TestPair(unittest.TestCase):
    def setUp(self):
        self.x, self.box = frame()

    def test_images_and_capacity(self):
        with self.assertRaisesRegex(OverflowError, "need 2"):
            graph(self.x, self.box, 1)
        for capacity in (2, 3):
            s, d, im, mask = graph(self.x, self.box, capacity)
            np.testing.assert_array_equal(s[:2], [1, 0])
            np.testing.assert_array_equal(d[:2], [0, 1])
            np.testing.assert_array_equal(im[:2], [[0, 1, 0], [0, -1, 0]])
            np.testing.assert_array_equal(mask, [1, 1] + [0]*(capacity-2))

    def test_bad_frames(self):
        with self.assertRaises(ValueError):
            graph(self.x, np.eye(3)*.7, 4)
        self.x[0, 0] = np.nan
        with self.assertRaises(ValueError):
            graph(self.x, self.box, 4)

    def test_cutoff(self):
        for r in (RC-1e-5, RC, RC+1e-5, .6):
            x = np.array([[0.,0.,0.], [r,0.,0.]])
            edges = graph(x, self.box, 4)
            self.assertEqual(edges[-1].sum(), 2 if r < RC else 0)
            actual = np.asarray(evaluate(x, self.box, *edges))
            self.assertTrue(np.isfinite(actual).all())
            if r >= RC:
                np.testing.assert_array_equal(actual, np.zeros(16))

    def test_symmetry(self):
        x, b = self.x, self.box
        ref = reference(x, b)
        for y in (x+3.4, x+np.array([[2,-1,3],[0,0,0]])@b):
            np.testing.assert_allclose(evaluate(y,b,*graph(y,b,4)), ref, atol=1e-10)
        rot = np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
        y, box = x[::-1]@rot, b@rot
        actual = np.asarray(evaluate(y,box,*graph(y,box,4)))
        expected = np.r_[ref[0], (ref[1:7].reshape(2,3)[::-1]@rot).ravel(),
                         (rot.T@ref[7:].reshape(3,3)@rot).ravel()]
        np.testing.assert_allclose(actual, expected, atol=1e-10)

    def test_parity(self):
        rng = np.random.default_rng(20261219)
        x, b = self.x, self.box
        errors = []
        for _ in range(100):
            frac = (x@np.linalg.inv(b)+rng.normal(0,.045,x.shape)) % 1
            y = frac@b
            actual = np.asarray(evaluate(y,b,*graph(y,b,4)))
            errors.append(abs(actual-reference(y,b)))
        maxima = np.max(errors, axis=0)
        self.assertLess(maxima.max(), 1e-9)
        values = np.asarray(evaluate(x,b,*graph(x,b,4)))
        directions = [*np.eye(9).reshape(9,3,3), np.eye(3)]
        relative = {}
        for h in (1e-4, 1e-5, 1e-6):
            diffs = []
            for i, delta in enumerate(np.eye(6).reshape(6,2,3)):
                fd = (reference(x-h*delta,b)[0]-reference(x+h*delta,b)[0])/(2*h)
                diffs.append(abs(fd / values[1+i]-1))
            for direction in directions:
                def strained(t):
                    a = np.eye(3)+t*direction
                    return reference(x@a,b@a)[0]
                fd = (strained(h)-strained(-h))/(2*h)
                diffs.append(abs(fd / (direction.ravel()@values[7:])-1))
            relative[str(h)] = float(max(diffs))
        self.assertLess(relative["1e-05"], 1e-6)
        report = dict(frames=100, seed=20261219, dtype="float64",
                      max_abs_E=float(maxima[0]), max_abs_F=float(maxima[1:7].max()),
                      max_abs_strain=float(maxima[7:].max()), max_relative_fd=relative)
        print(report)
        Path("build").mkdir(exist_ok=True)
        Path("build/parity.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
