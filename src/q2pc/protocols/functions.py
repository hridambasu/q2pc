"""The functions computed with complete fairness.

* ``f_GT`` -- the millionaires' (greater-than) function on indices
  ``1 <= i, j <= N``: ``f_GT(x_i, y_j) = [i > j]`` (Appendix A.5).
* ``f_XOR`` -- the GHKL function with an embedded XOR on
  ``X = {x1, x2, x3}``, ``Y = {y1, y2}``: ``f(x_i, y_j) = [i != j]``
  (Appendix A.6).  Inputs are 0-based here: x in {0, 1, 2}, y in {0, 1}.
"""

from __future__ import annotations


def f_gt(i: int, j: int) -> int:
    """[i > j]."""
    return int(i > j)


XOR_X = (0, 1, 2)
XOR_Y = (0, 1)


def f_xor(x: int, y: int) -> int:
    """The GHKL table: rows x1=(0,1), x2=(1,0), x3=(1,1)."""
    if x not in XOR_X or y not in XOR_Y:
        raise ValueError("input out of domain")
    return int(x != y)


def gt_comparisons(x: int, y: int) -> tuple[int, int]:
    """(g(i,j), g(j,i)) with g = [i > j]; see :func:`or_construction_leaks_order`."""
    return f_gt(x, y), f_gt(y, x)


def or_construction_leaks_order() -> tuple[tuple[int, int], tuple[int, int]]:
    """Remark 5 / Appendix D: computing [i != j] as g(i,j) OR g(j,i) leaks order.

    f_XOR-style inequality is 1 on both (3, 1) and (1, 3), but the pair of
    comparison bits differs, so opening both bits reveals more than the output.
    """
    return gt_comparisons(3, 1), gt_comparisons(1, 3)
