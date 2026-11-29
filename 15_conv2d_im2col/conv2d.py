"""2-D convolution as one matrix multiply (im2col), with the backward pass (col2im)."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


@dataclass
class ConvCache:
    cols: Array
    x_shape: tuple[int, ...]
    w: Array
    stride: int
    padding: int
    dilation: int


def _out_size(size: int, k: int, stride: int, padding: int, dilation: int) -> int:
    return (size + 2 * padding - dilation * (k - 1) - 1) // stride + 1


def im2col(x: Array, kh: int, kw: int, stride: int, padding: int, dilation: int) -> Array:
    """(N, C, H, W) -> (N, C * kh * kw, Ho * Wo): every receptive field as a column."""
    n, c, h, w = x.shape
    ho = _out_size(h, kh, stride, padding, dilation)
    wo = _out_size(w, kw, stride, padding, dilation)
    xp = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    cols = np.empty((n, c, kh, kw, ho, wo), dtype=x.dtype)
    for i in range(kh):
        for j in range(kw):
            r, s = i * dilation, j * dilation
            cols[:, :, i, j] = xp[:, :, r : r + stride * ho : stride, s : s + stride * wo : stride]
    return cols.reshape(n, c * kh * kw, ho * wo)


def col2im(
    cols: Array,
    x_shape: tuple[int, ...],
    kh: int,
    kw: int,
    stride: int,
    padding: int,
    dilation: int,
) -> Array:
    """Adjoint of im2col: scatter-add each column back to the pixels it came from."""
    n, c, h, w = x_shape
    ho = _out_size(h, kh, stride, padding, dilation)
    wo = _out_size(w, kw, stride, padding, dilation)
    cols = cols.reshape(n, c, kh, kw, ho, wo)
    xp = np.zeros((n, c, h + 2 * padding, w + 2 * padding), dtype=cols.dtype)
    for i in range(kh):
        for j in range(kw):
            r, s = i * dilation, j * dilation
            xp[:, :, r : r + stride * ho : stride, s : s + stride * wo : stride] += cols[:, :, i, j]
    return xp[:, :, padding : padding + h, padding : padding + w]


def conv2d_forward(
    x: Array,
    w: Array,
    b: Array | None = None,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
) -> tuple[Array, ConvCache]:
    """Cross-correlation like ``torch.nn.functional.conv2d``.

    x (N, C, H, W), w (F, C, kh, kw), b (F,) -> (N, F, Ho, Wo).
    """
    n = x.shape[0]
    f, _, kh, kw = w.shape
    ho = _out_size(x.shape[2], kh, stride, padding, dilation)
    wo = _out_size(x.shape[3], kw, stride, padding, dilation)
    cols = im2col(x, kh, kw, stride, padding, dilation)
    out = w.reshape(f, -1) @ cols  # (F, CKK) @ (N, CKK, HoWo) -> (N, F, HoWo)
    if b is not None:
        out = out + b[None, :, None]
    return out.reshape(n, f, ho, wo), ConvCache(cols, x.shape, w, stride, padding, dilation)


def conv2d_backward(dy: Array, cache: ConvCache) -> tuple[Array, Array, Array]:
    """Return (dx, dw, db) for upstream gradient dy (N, F, Ho, Wo)."""
    f, _, kh, kw = cache.w.shape
    dy_flat = dy.reshape(dy.shape[0], f, -1)  # (N, F, HoWo)
    db = dy_flat.sum(axis=(0, 2))
    dw = np.einsum("nfp,nkp->fk", dy_flat, cache.cols).reshape(cache.w.shape)
    dcols = cache.w.reshape(f, -1).T @ dy_flat  # (N, CKK, HoWo)
    dx = col2im(dcols, cache.x_shape, kh, kw, cache.stride, cache.padding, cache.dilation)
    return dx, dw, db
