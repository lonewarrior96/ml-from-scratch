# A tiny scalar autograd engine

Reverse-mode automatic differentiation on single numbers: each operation records its inputs
and local derivative, and `backward()` applies the chain rule from the output back.

**Maths.** For `out = f(a, b)`: `a.grad += (df/da) * out.grad`. Visit nodes in reverse
topological order so every node's gradient is complete before it is passed on. Examples:
`d(ab)/da = b`, `d tanh(x)/dx = 1 - tanh(x)^2`, `d x^k/dx = k x^(k-1)`.

**Shapes.** Scalars only (`Value`). `MLP([3, 4, 4, 1])` builds a network out of `Value`s; its
call returns a list of output `Value`s.

**Pitfalls.**
- Accumulate with `+=`: a value used twice (`d * d + d`) gets gradient from each use.
- Zero gradients between steps, or they keep adding up.
- Recursive topological sort overflows Python's stack on long chains; this one is iterative.
- `x ** k` here supports a constant exponent only.

Tests: a mixed expression against PyTorch, a hand-worked derivative, every MLP gradient
against an equal PyTorch network, finite differences, training, and a 5,000-node chain.
