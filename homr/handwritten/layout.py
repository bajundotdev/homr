"""
Puts hand-drawn staves in reading order: blocks of staves (a Freeform board can hold several
side by side), each block a list of systems top to bottom. Two staves joined by a stroke at
their left ends are one system (a grand staff); any other staff is a system of its own.
"""

import numpy as np

from homr.handwritten.staves import _ink
from homr.model import MultiStaff, Staff
from homr.type_definitions import NDArray

_BRACE_COVER = 0.8  # of the gap between two staves, for a stroke to join them
_BLOCK_OVERLAP = 0.5  # of the shorter staff, for two staves to be in one block
_BLOCK_GAP = 6  # units: staves further apart start a new block
_SAME_ROW = 3  # units: blocks whose tops are this close are read left to right


def _unit(staff: Staff) -> float:
    return float(staff.average_unit_size)


def _joined(upper: Staff, lower: Staff, ink: NDArray) -> bool:
    """A stroke at the left ends covering most of the gap between the two staves."""
    unit = max(_unit(upper), _unit(lower))
    left = min(upper.min_x, lower.min_x)
    top = int(round(upper.grid[0].y[-1]))
    bottom = int(round(lower.grid[0].y[0]))
    if bottom <= top:
        return False
    x0, x1 = max(0, int(left - unit)), min(ink.shape[1], int(left + unit) + 1)
    if x1 <= x0:
        return False
    # The stroke may wander within the band: a row counts if any column in the band has ink
    rows = ink[top:bottom, x0:x1].max(axis=1)
    return float(np.mean(rows)) >= _BRACE_COVER


def _same_block(a: Staff, b: Staff) -> bool:
    shorter = min(a.max_x - a.min_x, b.max_x - b.min_x)
    overlap = min(a.max_x, b.max_x) - max(a.min_x, b.min_x)
    upper, lower = (a, b) if a.min_y <= b.min_y else (b, a)
    gap = lower.min_y - upper.max_y
    return overlap >= _BLOCK_OVERLAP * shorter and gap < _BLOCK_GAP * max(_unit(a), _unit(b))


def _blocks(staves: list[Staff]) -> list[list[Staff]]:
    parent = list(range(len(staves)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(staves)):
        for j in range(i + 1, len(staves)):
            if _same_block(staves[i], staves[j]):
                parent[root(i)] = root(j)
    groups: dict[int, list[Staff]] = {}
    for i, staff in enumerate(staves):
        groups.setdefault(root(i), []).append(staff)
    blocks = [sorted(group, key=lambda s: s.min_y) for group in groups.values()]
    # Reading order: rows of blocks top to bottom, each row left to right
    blocks.sort(key=lambda b: b[0].min_y)
    rows: list[list[list[Staff]]] = []
    for block in blocks:
        unit = _unit(block[0])
        if rows and block[0].min_y - rows[-1][0][0].min_y <= _SAME_ROW * unit:
            rows[-1].append(block)
        else:
            rows.append([block])
    return [block for row in rows for block in sorted(row, key=lambda b: min(s.min_x for s in b))]


def _systems(block: list[Staff], ink: NDArray) -> list[MultiStaff]:
    systems = []
    k = 0
    while k < len(block):
        if k + 1 < len(block) and _joined(block[k], block[k + 1], ink):
            block[k].is_grandstaff = block[k + 1].is_grandstaff = True
            systems.append(MultiStaff([block[k], block[k + 1]], []))
            k += 2
        else:
            systems.append(MultiStaff([block[k]], []))
            k += 1
    return systems


def arrange(staves: list[Staff], gray: NDArray) -> list[list[MultiStaff]]:
    """Blocks in reading order, each a list of systems top to bottom; [] for no staves."""
    if not staves:
        return []
    ink = _ink(gray)
    return [_systems(block, ink) for block in _blocks(staves)]
