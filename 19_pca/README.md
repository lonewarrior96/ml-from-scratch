# PCA via SVD

Finds the orthogonal directions of greatest variance and projects data onto the top few,
using the singular value decomposition of the centred data rather than the covariance matrix.

**Maths.** Centre `X_c = X - mean`, decompose `X_c = U S V^T`. The rows of `V^T` are the
principal axes, variances are `S^2 / (n - 1)`, scores are `X_c V_k`. Reconstruction from `k`
components loses exactly the variance of the discarded ones.

**Shapes.** `X (n, d)`; `components_ (k, d)`; `transform` gives `(n, k)`;
`inverse_transform` maps back to `(n, d)`.

**Pitfalls.**
- Centre the data first, or the first component just points at the mean.
- Signs of singular vectors are arbitrary; fix a convention before comparing runs.
- SVD of `X_c` is more accurate than an eigendecomposition of `X_c^T X_c`, which squares the
  condition number.
- Divide by `n - 1` for the sample variance, as scikit-learn does.

Tests: variances, ratios, singular values, components (up to sign) and scores against
`sklearn.decomposition.PCA`; orthonormality; exact and truncated reconstruction; a line.
