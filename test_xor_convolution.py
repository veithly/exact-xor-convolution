import random
import unittest

from xor_convolution import xor_convolution


def reference(a, b):
    if not a or not b:
        return []
    c = [0] * (1 << (max(len(a), len(b)) - 1).bit_length())
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            c[i ^ j] += x * y
    return c


class XorConvolutionTest(unittest.TestCase):
    def test_empty_and_scalar(self):
        self.assertEqual(xor_convolution([], [1, 2]), [])
        self.assertEqual(xor_convolution([2], []), [])
        self.assertEqual(xor_convolution([-7], [16]), [-112])

    def test_small_and_padding(self):
        self.assertEqual(xor_convolution([1, 2], [3, 4, 5]), [11, 10, 5, 10])
        self.assertEqual(xor_convolution([0] * 10, [1, 2]), [0] * 16)

    def test_iterators_and_integer_protocol(self):
        self.assertEqual(xor_convolution((x for x in [1, 2]), iter([3, 4])), [11, 10])
        with self.assertRaises(TypeError):
            xor_convolution([1.2], [1])

    def test_random_dense_and_sparse(self):
        rng = random.Random(1835)
        for seed in range(3000):
            a, b = [[rng.randrange(-30, 31) if seed % 2 or rng.randrange(4) == 0 else 0
                     for _ in range(rng.randrange(1, 81))] for _ in range(2)]
            self.assertEqual(xor_convolution(a, b), reference(a, b))

    def test_exact_huge_signed_dense(self):
        a = [(-1)**i * (2**(8200 + i) + 3) for i in range(64)]
        b = [(-1)**(i // 3) * (2**(7500 + i) - 5) for i in range(59)]
        self.assertEqual(xor_convolution(a, b), reference(a, b))

    def test_large_impulse_and_total_mass(self):
        n = 1 << 17
        a = [(i % 29) - 14 for i in range(n)]
        delta = [0] * n
        delta[7] = -11
        self.assertEqual(xor_convolution(a, delta), [-11 * a[k ^ 7] for k in range(n)])
        c = xor_convolution(a, a)
        self.assertEqual(sum(c), sum(a)**2)
        self.assertEqual(c[0], sum(v*v for v in a))
        for k in (1, 6, 71, 1801, n-1):
            self.assertEqual(c[k], sum(v*a[i ^ k] for i, v in enumerate(a)))


if __name__ == "__main__":
    unittest.main()
