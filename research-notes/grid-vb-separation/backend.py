"""Import the repository GLMM from the source checkout, one BLAS thread per worker."""

import os
import sys
from pathlib import Path

for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = ROOT / "results/period3-final-1000"
sys.path.insert(0, str(ROOT / "src"))
from model import Data, Params, design, integrate, loadings, mode_geometry
