# k-means with k-means++ seeding

Partitions points into `k` clusters by alternating "assign each point to its nearest
centre" and "move each centre to the mean of its points". k-means++ picks well-spread
starting centres.

**Maths.** Minimise inertia `sum_i min_j ||x_i - c_j||^2`. Each Lloyd step cannot increase it.
k-means++: choose `c_1` uniformly, then each next centre with probability `D(x)^2 / sum D^2`,
where `D(x)` is the distance to the nearest chosen centre. This is `O(log k)`-competitive in
expectation.

**Shapes.** `X (n, d)`, `centres (k, d)`, `labels (n,)`.

**Pitfalls.**
- Lloyd finds a local optimum only: use several restarts and keep the lowest inertia.
- Handle empty clusters (here: keep the old centre).
- `||x||^2 - 2 x.c + ||c||^2` can go slightly negative from rounding; clip at 0.
- Scale features first: k-means uses raw Euclidean distance.

Tests: perfect recovery of separated blobs, inertia within 1% of `sklearn.cluster.KMeans`,
monotone inertia, D^2 sampling picks the outlier, and centres equal cluster means.
