"""
k-d trees for `tree.cu`, which finds the same neighbors as a scan of the library.

A tree is stored as an order of the library points. Cutting the points at their
medians, each time along the dimension where they spread most, puts points that
lie close together next to each other. So 32 in a row (a leaf), 32 leaves (a
group) and 32 groups (a top) each lie in a small box, and no pointers are needed.
Queries go through a tree in packets of 32 that lie close together as well.
"""
import torch

LEAF = 32
GROUP = 32 * LEAF  # points


def _cuts(n):
    """In how many equal parts to cut every node, level by level, until `n` points are in leaves."""
    leaves, halves = -(-n // LEAF), 0
    while leaves > 7:
        leaves, halves = -(-leaves // 2), halves + 1
    return [leaves] + [4] * (halves // 2) + [2] * (halves % 2)


def _sorting_bytes(n, width):
    """Memory that sorting `n` points of one source takes, with the result."""
    return (n * 5 // 4 + LEAF) * (12 * width + 64)


def _sort(X):
    """
    The rows of each source in the order of its tree, as [source][n] row numbers.
    Rows with missing values come last.
    """
    n_x, n, width = X.shape
    cuts = _cuts(n)
    size = LEAF
    for parts in cuts:
        size *= parts
    points = X.new_full((n_x, size, width), float("inf"))
    points[:, :n] = X
    points.masked_fill_(~torch.isfinite(points).all(-1, keepdim=True), float("inf"))
    order = torch.arange(size, dtype=torch.int32, device=X.device).expand(n_x, size)
    nodes = 1
    for level, parts in enumerate(cuts):
        points = points.view(n_x * nodes, size // nodes, width)
        some = points[:, ::max(1, size // nodes // 256)]
        missing = some == float("inf")
        spread = some.masked_fill(missing, float("-inf")).amax(1) - some.amin(1)
        widest = spread.nan_to_num(-1.0, neginf=-1.0).argmax(-1)
        by = points.gather(2, widest[:, None, None].expand(-1, points.shape[1], 1))[..., 0].argsort(dim=1, stable=True)
        order = order.reshape(n_x * nodes, -1).gather(1, by).view(n_x, size)
        if level + 1 < len(cuts):
            points = points.gather(1, by[..., None].expand(-1, -1, width))
        nodes *= parts
    return order[:, :n]  # padding was last from the start, and equal values keep their order


class Tree:
    """One tree for every source, over libraries [source][n][width]. Rows with missing values are in no leaf."""

    def __init__(self, library, room):
        n_x, n, width = library.shape
        self.n_groups = -(-n // GROUP)
        self.n_tops = -(-self.n_groups // 32)
        self.n_leaves = 32 * self.n_groups
        self.n_rows = n

        def new(*shape, dtype=torch.float32):
            return torch.empty((n_x, *shape), dtype=dtype, device=library.device)

        self.points = new(self.n_leaves, LEAF // 4, width, 4)
        self.rows = new(self.n_leaves * LEAF, dtype=torch.int32)
        self.boxes = new(self.n_groups, width, 32, 2)
        self.tops = new(self.n_tops, width, 32, 2)
        step = max(1, int(room // self.bytes(n, width)[1]))
        for x0 in range(0, n_x, step):
            self._grow(library[x0:x0 + step], slice(x0, x0 + step))

    @staticmethod
    def bytes(n, width):
        """What a tree of `n` points takes for one source, and what growing it takes on top."""
        groups = -(-n // GROUP)
        return (groups * GROUP * (4 * width + 4) + (groups + -(-groups // 32)) * 256 * width,
                max(_sorting_bytes(n, width), groups * GROUP * (12 * width + 16)))

    def _grow(self, library, at):
        n_x, n, width = library.shape
        order = _sort(library)
        self.rows[at, :n], self.rows[at, n:] = order, 0
        points = library.new_full((n_x, self.n_leaves * LEAF, width), float("nan"))
        points[:, :n] = library.gather(1, order.long()[..., None].expand(-1, -1, width))
        points.masked_fill_(~torch.isfinite(points).all(-1, keepdim=True), float("nan"))
        points = points.view(n_x, self.n_leaves, LEAF, width)
        self.points[at] = points.view(n_x, self.n_leaves, LEAF // 4, 4, width).mT
        # Of leaves without points, the lower side is above the upper one.
        low, high = points.nan_to_num(float("inf")).amin(2), points.nan_to_num(float("-inf")).amax(2)
        boxes = torch.stack([low, high], -1).view(n_x, self.n_groups, 32, width, 2)
        self.boxes[at] = boxes.transpose(2, 3)
        groups = library.new_empty((n_x, 32 * self.n_tops, width, 2))
        groups[..., 0], groups[..., 1] = float("inf"), float("-inf")
        groups[:, :self.n_groups, :, 0] = boxes[..., 0].amin(2)
        groups[:, :self.n_groups, :, 1] = boxes[..., 1].amax(2)
        self.tops[at] = groups.view(n_x, self.n_tops, 32, width, 2).transpose(2, 3)

    def order_of(self, queries, query_of_row, first, room):
        """
        Queries [source][n][width] in an order that suits the tree, as [source][n] numbers.

        If the library holds the queries as well, `query_of_row` has the number of each row's
        query, counted from `first` on, and the order of the tree serves them too. Without it,
        the queries are sorted.
        """
        n_x, n, width = queries.shape
        out = torch.empty((n_x, n), dtype=torch.int32, device=queries.device)
        step = max(1, int(room // (_sorting_bytes(n, width) if query_of_row is None else 56 * self.n_rows)))
        for x0 in range(0, n_x, step):
            at = slice(x0, x0 + step)
            if query_of_row is None:
                out[at] = _sort(queries[at])
            else:
                order = query_of_row[self.rows[at, :self.n_rows].long()] - first
                out[at] = order[(order >= 0) & (order < n)].view(-1, n)
        return out
