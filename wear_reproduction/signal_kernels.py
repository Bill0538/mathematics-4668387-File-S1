"""Original CPU L2 binary segmentation and FIR filtering kernel."""

import numpy as np
from scipy.signal import filtfilt as cpu_filtfilt
from scipy.signal import firwin


def _binseg_cpu_l2(x: np.ndarray, penalty: float, min_size: int = 1) -> list[int]:
    """Finite event-window policy, copied without algorithm changes."""
    n = len(x)
    cs = np.concatenate(([0.0], np.cumsum(x)))
    cs2 = np.concatenate(([0.0], np.cumsum(x * x)))
    
    def seg_cost(s, e):
        L = e - s
        if L == 0:
            return 0.0
        s1, s2 = cs[e] - cs[s], cs2[e] - cs2[s]
        return s2 - (s1 * s1) / L
    
    bkps, segments = [], [(0, n)]
    while segments:
        s, e = segments.pop(0)
        if (e - s) < (2 * min_size):
            continue
        total_cost = seg_cost(s, e)
        ts = np.arange(s + min_size, e - min_size + 1)
        if len(ts) == 0:
            continue
        L1 = ts - s
        S1 = cs[ts] - cs[s]
        S1_2 = cs2[ts] - cs2[s]
        cost_left = S1_2 - (S1 * S1) / L1
        L2 = e - ts
        S2 = cs[e] - cs[ts]
        S2_2 = cs2[e] - cs2[ts]
        cost_right = S2_2 - (S2 * S2) / L2
        benefits = total_cost - (cost_left + cost_right)
        best_idx = np.argmax(benefits)
        if benefits[best_idx] > penalty:
            best_t = int(ts[best_idx])
            bkps.append(best_t)
            segments.extend([(s, best_t), (best_t, e)])
    return sorted(bkps)


def _apply_lowpass_filter(data: np.ndarray, cutoff: float = .05,
                          fs: float = 1., order: int = 101) -> np.ndarray:
    """Original CPU branch, including default odd-padding behavior."""
    b = firwin(order, cutoff / fs, window='hamming')
    return cpu_filtfilt(b, [1.0], data, padtype='odd')
