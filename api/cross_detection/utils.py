import numpy as np


def _col_label_from_index(n):
    """Convert 0-based index to Excel-style column label (A, B, ..., Z, AA, AB, ...)."""
    result = ""
    while True:
        result = chr(ord('A') + n % 26) + result
        n = n // 26 - 1
        if n < 0:
            break
    return result


def list_to_letter_dict(items):
    """Map a list to an Excel-like lettered dict:
    A..Z, AA..AZ, BA..BZ, ... where A == items[0], B == items[1], etc.
    """
    return {_col_label_from_index(i): item for i, item in enumerate(items)}


def expand_point_2_rec(template):
    """Expand fiducial point coordinates from template settings into a bounding rectangle.

    Parameters
    ----------
    template : dict
        Template setting dict containing lettered keys (A, B, C, ...) with [x, y] values.

    Returns
    -------
    tuple
        (x_min, y_min, x_max, y_max) bounding rectangle of all points.
    """
    points = []
    for key, val in template.items():
        if isinstance(val, (list, tuple)) and len(val) == 2:
            try:
                points.append((float(val[0]), float(val[1])))
            except (TypeError, ValueError):
                continue

    if not points:
        return None

    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return (min(xs), min(ys), max(xs), max(ys))
