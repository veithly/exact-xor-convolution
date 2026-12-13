# exact-xor-convolution

Exact Python convolution indexed by bitwise XOR, with no third-party dependencies or floating point.

```python
from xor_convolution import xor_convolution
assert xor_convolution([1, 2], [3, 4, 5]) == [11, 10, 5, 10]
```

The function accepts finite iterables of integers and pads the shorter input with zeros. It returns the smallest power-of-two domain containing both sets of input indices, or an empty list if either input is empty. Index zero of a self-convolution is the sum of squares. The sum over all output indices is the product of the two input sums.

For sparse support it accumulates nonzero pairs directly in `O(ab)` arithmetic operations, where `a` and `b` are the support sizes. Otherwise it uses a Walsh–Hadamard transform in `O(n log n)` arithmetic operations. Each Walsh character multiplies across XOR, so pointwise multiplication of the two transforms becomes convolution. The inverse is the same transform divided by `n`; that division is exact. Arithmetic uses Python integers and supports negative and large coefficients.

Test with `python3 -m unittest -v`.
