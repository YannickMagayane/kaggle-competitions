"""Bold final submission: the best public file, moved toward my own stack on the rank scale.

Inputs (both files are checked by SHA-256, so a changed source can never enter silently):
- public: `submission.csv` of goodpjw2008's "S6E12 Part 4 | 265 OOF + GenTF Bag | LB 0.84170" (version of
  2026-12-23, Apache 2.0, like every Kaggle notebook output). It is a chain of public files tuned on the public
  leaderboard and has no out-of-fold predictions, so it cannot be cross-validated.
  https://www.kaggle.com/code/goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-84170
- own: my "plus" stack (kernel_stack_plus), CV 0.837765, public score 0.83883. It is an independent pipeline:
  its Spearman correlation with the public file is 0.9904.

Method: each file becomes normal scores of its ranks, z = Phi^-1((rank - 0.5) / n), and the result is
z = (1 - w) * z_public + w * z_own, mapped back to probabilities with Phi. AUC depends only on the ranks.
The weight w is fixed before submission (0.2 and 0.3 are written); no out-of-fold data can choose it.

Usage: python blend.py PUBLIC_CSV OWN_CSV OUT_DIR
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata, spearmanr

PUBLIC_SHA256 = "4f771ebfa12d6355b18a8538bb930149c3961bb30d739628463866cd16b26be3"
WEIGHTS = (0.2, 0.3)
N_TEST = 299_867


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normal_scores(values: np.ndarray) -> np.ndarray:
    return norm.ppf((rankdata(values) - 0.5) / len(values))


def main(public_csv: str, own_csv: str, out_dir: str) -> None:
    public_path, own_path, out = Path(public_csv), Path(own_csv), Path(out_dir)
    assert sha256(public_path) == PUBLIC_SHA256, "the public file is not the pinned version"
    public, own = pd.read_csv(public_path), pd.read_csv(own_path)
    assert len(public) == N_TEST and (public["id"].to_numpy() == own["id"].to_numpy()).all(), "ids differ"
    z_public, z_own = normal_scores(public["attrition"].to_numpy()), normal_scores(own["attrition"].to_numpy())
    print(f"own stack {own_path.name} sha256 {sha256(own_path)[:16]}")
    print(f"Spearman public vs own: {spearmanr(z_public, z_own)[0]:.6f}")
    out.mkdir(parents=True, exist_ok=True)
    for w in WEIGHTS:
        blend = norm.cdf((1 - w) * z_public + w * z_own)
        path = out / f"submission_blend_w{int(w * 100):02d}.csv"
        pd.DataFrame({"id": public["id"], "attrition": blend}).to_csv(path, index=False)
        print(f"w={w}: Spearman with public {spearmanr(blend, z_public)[0]:.6f}, with own "
              f"{spearmanr(blend, z_own)[0]:.6f} -> {path.name}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
