"""Extra test, not part of the PASS/FAIL criterion: detector switch-on times.

codes/replay.py turns the two contact-change detectors on at fixed graph steps;
on the robot the controller decides this. How much does that moment matter?

The detectors only read the residual of the torque factor, so two runs of the
authors' factor graph are enough (network outputs taken from the recording):
  run A  both detectors off, until step 375: gives the point->line change for
         every switch-on step (rule and thresholds of gtsam_graph.add_new);
  run B  as replay.py, but the line->patch detector stays off: gives the
         line->patch change for every delay, and shows if the graph reports an
         error when no patch contact is declared.
"""
import contextlib
import io
import os
import sys

import numpy as np

CODES = os.environ.get("CODES_DIR", "/opt/repo/codes")
sys.path.insert(0, CODES)

from evaluate import recorded_changes  # noqa: E402
from utils_gtsam import gtsam_graph  # noqa: E402


def run(data_dir, line_from, last):
    """Graph step, residual, mode and error flag after each recorded step."""
    def load(name):
        return np.load(os.path.join(data_dir, name + ".npy")).squeeze()

    cart, tact, comrot = load("cart_g1_rock"), load("tact_g1_rock"), load("comrot_g1")
    graph = gtsam_graph()
    graph.restart(load("cart_init"))
    out = []
    for i in range(min(last, len(cart))):
        graph.add_new((cart[[i]], tact[[i]].astype(float), comrot[[i]]))
        out.append((graph.i, graph.cf_signal_, graph.mode, graph.error_raise))
        if line_from is not None and graph.i > line_from:
            graph.cf_detect_on_1 = True
    return graph, np.array(out, dtype=float)


def line_change(graph, rows, line_from):
    """First step where the point->line rule of add_new fires."""
    last3 = [0., 0., 0.]
    for i in range(1, len(rows)):
        if rows[i - 1, 0] > line_from:
            last3 = last3[1:] + [rows[i, 1]]
            if last3[-1] > graph.cf_thres_1 or np.mean(last3) > graph.cf_thres_1_:
                return i
    return None


def main():
    data_dir = os.path.join(CODES, "..", "sample_data",
                            os.environ.get("DATASET", "rectangle/20220914115144"))
    command, free = recorded_changes(data_dir)
    n = len(np.load(os.path.join(data_dir, "cart_g1_rock.npy")))
    print("[extra] recording: line mode from record %s (command) / %s (covariance), last record %d"
          % (command, free, n - 1), flush=True)

    with contextlib.redirect_stdout(io.StringIO()):
        graph, a = run(data_dir, None, 375)
    print("[extra] run A: step of the point->line change, for the detector on after graph step ...")
    changes = [line_change(graph, a, k) for k in range(int(a[-1, 0]))]
    for k in (0, 50, 80, 100, 120, 140, 160, 180, 200, 220):
        who = {120: "(replay.py)", 140: "(robot: 100 cone steps + 40)"}.get(k, "")
        print("[extra]   %3d -> %s (record %s) %s" % (k, changes[k], changes[k] + 1 if changes[k] else None, who))
    same = [k for k, c in enumerate(changes) if c == changes[120]]
    print("[extra]   the same change as with 120 for every value from %d to %d" % (same[0], same[-1]))

    with contextlib.redirect_stdout(io.StringIO()):
        graph, b = run(data_dir, 120, n)
    line = int(np.argmax(b[:, 2] >= 1))
    errors = np.where(b[:, 3] > 0)[0]
    print("[extra] run B: change at step %d; graph errors without line->patch detector: %s" % (line, errors.tolist()))
    # cf_transition() advances graph.i to graph.it in the step of the change
    since = b[:, 0] - b[line, 0]
    for delay in (50, 80, 100, 120, 150):
        hit = np.where((np.arange(n) > line + 1) & (np.roll(since, 1) > delay) & (b[:, 1] > graph.cf_thres_2))[0]
        print("[extra]   line->patch detector %3d steps after the change -> patch at step %s"
              % (delay, hit[0] if len(hit) else "never"))


if __name__ == "__main__":
    main()
