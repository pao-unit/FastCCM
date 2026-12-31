"""Shifts that keep float32 distances and correlation sums from cancelling."""
import numpy as np


def column_shift(block, axis):
    """
    What to subtract from `block` so that every column sits near zero: its mean
    along `axis` over the finite entries, in the block's own precision. Constant
    columns get their own value, so that they become exactly zero.
    """
    shift = block.mean(axis=axis, keepdims=True, dtype=np.float64)
    if not np.isfinite(shift).all():
        finite = np.isfinite(block)
        total = np.where(finite, block, 0).sum(axis=axis, keepdims=True, dtype=np.float64)
        shift = total / np.maximum(finite.sum(axis=axis, keepdims=True), 1)
    shift = shift.astype(block.dtype)
    first, last = block.take([0], axis=axis), block.take([-1], axis=axis)
    maybe = np.isfinite(first) & (first == last)
    if maybe.any():
        shift = np.where(maybe & (block == first).all(axis=axis, keepdims=True), first, shift)
    return shift
