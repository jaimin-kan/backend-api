import numpy as np

def list_to_letter_dict(items):
    """
    Map a list to an Excel-like lettered dict:
    A..Z, AA..AZ, BA..BZ, ... where A == items[0], B == items[1], etc.
    """
    def _idx_to_key(i: int) -> str:
        # 0-based index -> Excel column label
        n = i + 1
        out = []
        while n > 0:
            n, rem = divmod(n - 1, 26)
            out.append(chr(ord('A') + rem))
        return ''.join(reversed(out))

    return {_idx_to_key(i): v for i, v in enumerate(items)}

def _col_label_from_index(n: int) -> str:
    # 0 -> 'A', 25 -> 'Z', 26 -> 'AA', ...
    s = ""
    while n >= 0:
        s = chr(ord("A") + (n % 26)) + s
        n = n // 26 - 1
    return s

def expand_point_2_rec(template):
    h, w = template.shape[:2]
    cy, cx = h // 2, w // 2
    # Convert to binary: 1 for white, 0 for black
    lx=cx
    while lx>0 and template[cy,lx-1]>0:
        lx-=1
    rx=cx
    while rx<w-1 and template[cy,rx+1]>0:
        rx+=1
    ty=cy
    while ty>0 and np.all(template[ty-1,lx:rx+1]>0):
        ty-=1
    by=cy
    while by<h-1 and np.all(template[by+1,lx:rx+1]>0):
        by+=1
    
    return (lx, ty, rx, by)