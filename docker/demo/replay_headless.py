"""Headless replay of the bundled recording with the authors' classes.

Same loop as codes/replay.py without the drawing: tactile images -> authors'
network -> authors' GTSAM factor graph. Every per-step estimate is saved, then
evaluate.py compares the saved values with the recording.

Environment: OUT_DIR  folder for the results (default: a new temporary folder)
             DATASET  sample name (default: rectangle/20220914115144)
"""
import os
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
import torch

CODES = os.environ.get("CODES_DIR", "/opt/repo/codes")
os.chdir(CODES)
sys.path.insert(0, CODES)

if not torch.cuda.is_available():
    # tactile_module.py asks for torch.cuda.FloatTensor and loads weights saved
    # on a GPU; on a CPU-only host map both to the CPU (upstream file untouched).
    torch.cuda.FloatTensor = torch.FloatTensor
    _load = torch.load
    torch.load = lambda path: _load(path, map_location="cpu")

from scipy.spatial.transform import Rotation as R  # noqa: E402
from tactile_module import tactile_module  # noqa: E402
from utils_gtsam import gtsam_graph  # noqa: E402


def main():
    dataset = os.environ.get("DATASET", "rectangle/20220914115144")
    data_dir = os.path.join("..", "sample_data", dataset)
    out_dir = os.environ.get("OUT_DIR") or tempfile.mkdtemp(prefix="replay_")

    cart_init = np.load(os.path.join(data_dir, "cart_init.npy"))
    cart_seq = np.load(os.path.join(data_dir, "cart_g1_rock.npy")).squeeze()
    comrot_seq = np.load(os.path.join(data_dir, "comrot_g1.npy")).squeeze()

    tm = tactile_module(TCP_offset=np.array([-6.6, 0, -12.]),
                        r_convert=R.from_matrix([[0, 1, 0], [1, 0, 0], [0, 0, -1]]))
    tm.ema_decay_ = 0.
    graph = gtsam_graph()
    graph.restart(cart_init)
    print("[demo] device:", tm.device, flush=True)

    keys = ("tact", "ct", "cov", "force", "wrench", "disp", "st", "mode", "error")
    rec = {k: [] for k in keys}
    start = time.time()
    for i in range(len(cart_seq)):
        tm.call_back1(cv2.imread(os.path.join(data_dir, "g1_%d.jpg" % i)))
        tm.call_back2(cv2.imread(os.path.join(data_dir, "g2_%d.jpg" % i)))
        tact = np.expand_dims(tm.nn_output, 0)
        graph.add_new((cart_seq[[i]], tact, comrot_seq[[i]]))

        pose = np.eye(4)
        pose[:3, :3] = graph.ct_.rotation().matrix()
        pose[:3, 3] = graph.ct_.translation()
        values = (tact[0], pose, graph.ct_cov, graph.force_est, graph.wr_,
                  graph.disp_, graph.st, graph.mode, graph.error_raise)
        for key, value in zip(keys, values):
            rec[key].append(np.array(value))

        # Same switches as codes/replay.py
        if graph.i > 120:
            graph.cf_detect_on_1 = True
        if graph.mode == 1 and graph.i > graph.it + 100:
            graph.cf_detect_on_2 = True
        if i % 50 == 0:
            print("[demo] step %d mode %d" % (i, graph.mode), flush=True)

    print("[demo] replayed %d steps in %.0f s" % (len(cart_seq), time.time() - start))
    out_file = os.path.join(out_dir, "replay_estimates.npz")
    np.savez(out_file, **{k: np.array(v) for k, v in rec.items()})
    print("[demo] estimates saved to", out_file, flush=True)
    evaluate = os.path.join(os.path.dirname(os.path.abspath(__file__)), "evaluate.py")
    return subprocess.call([sys.executable, evaluate, out_file, data_dir])


if __name__ == "__main__":
    sys.exit(main())
