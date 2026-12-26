"""Compare saved replay estimates with the values recorded online.

Usage: evaluate.py replay_estimates.npz <sample_data folder>

run.py stores, next to step i, the last factor-graph result received before
step i was sent. Record i is therefore compared with the replay result after
step i-1, where the online graph kept up (added[i] and added[i-1]).
"""
import os
import sys

import numpy as np

LIMIT = np.array([.25, .5, .5, .67, .67, 2.])  # network output limit (mm, deg)


def angle(a, b):
    """Angle in degrees between the rows of a and b."""
    c = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def recorded_changes(data_dir):
    """Two other signs of the point->line change in the recording.

    1. The controller (packing_environment.py, run_primitive) restarts the
       commanded rotation at zero when it receives the change.
    2. The covariance of the line angle is zero in point mode, not in line mode.
    Returns the first record with each sign (None if absent).
    """
    com = np.load(os.path.join(data_dir, "comrot_g1.npy")).reshape(-1, 3, 3)
    cov = np.load(os.path.join(data_dir, "ct_cov.npy")).reshape(-1, 6, 6)
    zero = np.all(np.abs(com - np.eye(3)) < 1e-12, axis=(1, 2))
    start = int(np.argmin(zero))  # first commanded rotation
    restart = np.where(zero[start:])[0]
    free = np.where(cov[:, 2, 2] > 1e-2)[0]
    return (start + int(restart[0]) if len(restart) else None,
            int(free[0]) if len(free) else None)


def main():
    rep = np.load(sys.argv[1])

    def load(name):
        return np.load(os.path.join(sys.argv[2], name + ".npy")).squeeze()

    n = len(load("cart_g1_rock"))
    ct_on = load("ct_est").reshape(-1, 4, 4)
    f_on, ft, added = load("force_est"), load("wrench")[:, :3], load("added")
    ct, force, mode = rep["ct"], rep["force"], rep["mode"]
    done = len(ct) == n and not rep["error"].any()

    # Online transition: the contact frame turns by more than 10 deg in one step
    # (the recorded change is spread over steps 361 to 363)
    x_on = ct_on[:, :3, 0]
    turn = np.where(angle(x_on[1:], x_on[:-1]) > 10)[0] + 1
    t_on = int(turn[0]) if len(turn) else n
    line = np.where(mode >= 1)[0]
    t_re = int(line[0]) if len(line) else n
    patch = np.where(mode >= 2)[0]

    i = np.arange(1, n)
    i = i[added[i] & added[i - 1]]
    k = i - 1
    checks = []

    def check(name, value, limit, unit):
        ok = bool(value <= limit)
        checks.append(ok)
        print("[demo] %-46s %7.3f %-5s (limit %.3f) %s"
              % (name, value, unit, limit, "ok" if ok else "NOT MET"))

    print("[demo] L1 steps %d/%d, graph errors %d, point->line at step %s (online record %d), line->patch %s"
          % (len(ct), n, rep["error"].sum(), t_re if t_re < n else "never", t_on,
             patch[0] if len(patch) else "never"))
    level1 = done and t_re < n

    mae = np.abs(rep["tact"] - load("tact_g1_rock")).mean(0)
    for name, value, lim in zip(("x", "y", "z", "yaw", "pitch", "roll"), mae, LIMIT):
        check("L2a network %s, mean abs. difference" % name, value, 0.1 * lim,
              "mm" if name in "xyz" else "deg")

    sel = (i >= 240) & (i < min(t_on, t_re))
    dist = np.linalg.norm(ct[k][:, :3, 3] - ct_on[i][:, :3, 3], axis=1)
    print("[demo] contact point, steps 142-239: median %.2f mm" % np.median(dist[(i >= 142) & (i < 240)]))
    check("L2b contact point (n=%d), median distance" % sel.sum(),
          np.median(dist[sel]) if sel.any() else np.inf, 1.3, "mm")
    check("L2c transition, |difference|", abs(t_re + 1 - t_on), 25, "steps")
    a = angle(ct[k][:, :3, 0], x_on[i])
    a = np.minimum(a, 180 - a)
    check("L2d line direction, last 100, median angle", np.median(a[i >= n - 100]), 1.15, "deg")
    con = i >= 142
    check("L2e force direction (n=%d), median angle" % con.sum(),
          np.median(angle(force[k][con], f_on[i][con])), 6.2, "deg")

    # Force against the F/T sensor (Table II metric), same steps for both
    mis_re, mis_on = angle(force[i], ft[i]), angle(f_on[i], ft[i])
    for name, s in (("all contact steps", con), ("point phase", con & (i < min(t_on, t_re))),
                    ("line phase", i > max(t_on, t_re))):
        if s.any():
            print("[demo] L3 force vs F/T sensor, %-17s mean angle: replay %.1f deg, online %.1f deg (paper 6.2, many trials)"
                  % (name, mis_re[s].mean(), mis_on[s].mean()))

    ok = level1 and all(checks)
    print("[demo] L1 %s, L2 %d/%d" % ("met" if level1 else "NOT met", sum(checks), len(checks)))
    print("[demo] RESULT: %s" % ("PASS" if ok else "FAIL"))

    # Written after the first FAIL; does not change the result above
    command, free = recorded_changes(sys.argv[2])
    errors = np.where(rep["error"])[0]
    print("[note] Observations made after the first FAIL; they do not change the result (see docker/REPLICATION_LOG.md):")
    print("[note] - the recorded command restarts at record %s and the line angle is free from record %s: the robot"
          % (command, free))
    print("[note]   changed to line mode there. L2c uses record %d, where the estimated line has turned; the replay changes at record %d."
          % (t_on, t_re + 1))
    print("[note] - graph errors at step(s) %s; patch contact detected at step %s, where the robot program stops."
          % (errors.tolist(), patch[0] if len(patch) else "never"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
