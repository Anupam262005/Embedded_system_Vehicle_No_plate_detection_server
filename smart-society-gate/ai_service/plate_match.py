"""Match an OCR read against registered plates, tolerating look-alike characters.

Example: OCR gives 'MH06FQ1000' but the registered plate is 'MH04FQ1000'
(6 and 4 look alike) -> still matched, flagged as fuzzy.
"""
import re

GROUPS = ["O0QD", "I1L", "Z27", "S5", "B8", "G64", "A4", "HMN", "T7", "UV", "CG", "KX"]
SUB_SIMILAR, SUB_OTHER, INDEL = 0.4, 1.0, 1.0


def _norm(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (s or "").upper())


def _sub_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    return SUB_SIMILAR if any(a in g and b in g for g in GROUPS) else SUB_OTHER


def distance(a: str, b: str) -> float:
    prev = [j * INDEL for j in range(len(b) + 1)]
    for i, ca in enumerate(a, 1):
        cur = [i * INDEL]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + INDEL, cur[j - 1] + INDEL, prev[j - 1] + _sub_cost(ca, cb)))
        prev = cur
    return prev[-1]


def match_registered(read: str, registered, max_cost: float = 1.3, min_margin: float = 0.8):
    """Return (plate, cost, exact) or None. Fuzzy matches must be clearly better than the runner-up."""
    read = _norm(read)
    regs = {_norm(r) for r in registered if _norm(r)}
    if read in regs:
        return read, 0.0, True
    scored = sorted((distance(read, r), r) for r in regs)
    if not scored or scored[0][0] > max_cost:
        return None
    if len(scored) > 1 and scored[1][0] - scored[0][0] < min_margin:
        return None  # ambiguous: two registered plates look equally close
    return scored[0][1], scored[0][0], False