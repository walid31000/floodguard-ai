"""Reference metrics on the hourly table.

Persistence (the last observed Navan level) is the reference forecast. Its skill
against itself is zero by definition; later models are scored against its RMSE.
"""

import numpy as np

from floodguard.features import block_bounds, usable_mask


def persistence_reference(table, config):
    """RMSE of the persistence forecast per block and horizon, with row counts."""
    horizons = config["evaluation"]["horizons_h"]
    bounds = block_bounds(len(table), config["split_fractions"])
    rows = []
    for block, (first, last) in bounds.items():
        part = table.iloc[first:last]
        for horizon in horizons:
            target = part[f"navan_target_{horizon}h"]
            keep = usable_mask(part, horizon)
            errors = target[keep] - part["navan_level_m"][keep]
            rows.append({
                "block": block,
                "horizon_h": horizon,
                "origins": int(len(part)),
                "gap_flagged": int((part["gap_flag"] == 1).sum()),
                "target_missing": int(((part["gap_flag"] == 0) & target.isna()).sum()),
                "kept": int(keep.sum()),
                "persistence_rmse_m": round(float(np.sqrt((errors ** 2).mean())), 4),
                "skill_vs_persistence": 0.0,
            })
    return rows
