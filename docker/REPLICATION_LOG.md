---
venue: ICRA
year: 2023
repo: sangwkim__Tactile-Estimator-Controller
url: https://github.com/sangwkim/Tactile-Estimator-Controller
commit: 43e6f62
paper: "Simultaneous Tactile Estimation and Control of Extrinsic Contact"
languages: Python, C++
ros: "none for the replay (ROS 1 for the robot)"
upstream_docker: none
replication_files: Dockerfile, docker/demo/replay_headless.py, docker/demo/evaluate.py, docker/demo/detector_test.py, docker/demo/run_replay_xvfb.sh
base_image: ubuntu:20.04
gpu_required: optional
data: "bundled: one real recording (504 steps) with the estimates saved online, and the pretrained tactile network"
demo: replay of the bundled recording through the authors' network and factor graph, compared with the estimates their system saved online
run_command: "docker build -t osrr/sangwkim__tactile-estimator-controller:demo . && docker run --rm --init osrr/sangwkim__tactile-estimator-controller:demo"
result: partial
result_detail: "504 steps replayed; 9 of 10 comparisons with the recorded online estimates within limits (contact point 0.05 mm, line direction 0.07 deg, force direction 1.8 deg); point-to-line change 42 steps before the step 361 of our criterion (limit 25) and one graph error at the last step; a later test explains both: the recording changed at record 314, not 361, and the robot program stops before the step with the error; paper tables need many robot trials"
fixes: "GTSAM 69a3a75 and custom factors v2 built from source; replay.py needs a display and a plots folder it does not create -> Xvfb and /opt/plots; CUDA-only tensor type mapped to CPU in our script; no upstream file changed"
image_size: 4.73 GB
build_minutes: 11
work_minutes: 45
date: "2026-12-26"
---

## Summary

The method estimates the contact between a grasped object and its surroundings from tactile images. The repository has
the pretrained network and one complete real recording, with the estimates the authors' system saved during that
experiment. Our replay reproduces those estimates closely. Two points of the criterion written before the first run are
not met: the step of the point-to-line change and an error of the graph at the last step. A later test (below) shows that
our criterion used a wrong step for the change, and that the robot never processed the step with the error. We did not
change the criterion, so the demo still ends with `RESULT: FAIL`. The paper's
tables average 10 to 20 robot trials per object and cannot be reproduced from one recording. No network was trained.

## Steps

1. **Image.** Ubuntu 20.04, Python 3.8, PyTorch 1.8.1, GTSAM at the commit of the README, custom factors `v2` (the
   README's fallback to `v1` was not needed).
2. **Criterion**, written before the first replay, using only the recorded values:
   - L1: all 504 steps processed, no graph error, point-to-line change detected;
   - L2: replay against the recorded online estimates, ten comparisons with limits taken from the paper's errors or
     from the output range of the network. Record *i* holds the graph result of step *i* - 1 (see `run.py`), and only
     steps where the online graph kept up are compared.
3. **Headless replay** with the authors' classes and the same loop as `replay.py`, on the CPU, twice: identical results.
4. **Unmodified `replay.py`** on a virtual display with the GPU: all 504 steps, with the same change at step 318 and
   the same error at the last step.

## Result

| Comparison with the recording | Replay | Limit | |
| --- | --- | --- | --- |
| Network displacement, x / y / z (mm) | 0.011 / 0.008 / 0.011 | 0.025 / 0.05 / 0.05 | ok |
| Network displacement, yaw / pitch / roll (deg) | 0.016 / 0.010 / 0.022 | 0.067 / 0.067 / 0.2 | ok |
| Contact point, median distance, 71 steps (mm) | 0.048 | 1.3 | ok |
| Contact line direction, last 100 steps, median (deg) | 0.07 | 1.15 | ok |
| Force direction, 304 steps, median (deg) | 1.8 | 6.2 | ok |
| Point-to-line change (step) | 318, recorded 361: 42 early after alignment | 25 | **not met** |
| Graph errors | 1, at the last step | 0 | **not met** |

Angle between estimated force and force sensor (not part of the verdict): replay 8.9 deg, recorded online estimates
9.3 deg, paper 6.2 deg for the rectangle (mean of many trials). This trial is above the paper's mean online as well.

## Why the two points fail (extra test, after the FAIL)

These tests were made on 2026-12-26, after the result was known. They do not change the criterion or the result.

- **Point-to-line change: our reference step was wrong.** Record 361 is where the *estimated line direction* turns in the
  recording. The change of mode is earlier, and the recording shows it in two independent ways: at record 314 the
  commanded rotation (`comrot_g1.npy`) restarts at zero, which `packing_environment.py` does when it receives the change,
  and at the same record the variance of the line angle (`ct_cov.npy`) stops being zero. The replay with the images
  changes at step 318 (record 319): 5 records later than the robot, not 42 earlier.
- **With the network outputs saved in the recording** instead of the ones computed again from the JPG images, the graph
  changes at step 313, which is record 314: the same record as on the robot. The two sets of network outputs differ by
  about 0.01 mm and 0.02 deg.
- **The switch-on step of the detector is not the cause.** `replay.py` turns the detector on after graph step 120. The
  controller does it 40 steps after the end of the cone motion, that is after graph step 140 (100 cone steps, counted in
  the recorded commands). Every value from 82 to 174 gives the same change. To get a change at step 361 the detector
  would have to be off until graph step 224.
- **Error at step 503.** The replay declares the patch contact at step 502 (record 503, the last one of the recording),
  and the graph reports "error raised, too large cost term" one step later. On the robot, `run_primitive` leaves its loop when
  the patch contact is detected, and `added.npy` shows that record 503 was never sent to the graph. So the error belongs
  to a step that the robot did not process. Without the line-to-patch detector there is no error in all 504 steps, and
  with the detector on 50, 80, 100, 120 or 150 steps after the change the patch contact is always at step 502.

`docker/demo/detector_test.py` repeats this test.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/sangwkim__Tactile-Estimator-Controller.git
cd sangwkim__Tactile-Estimator-Controller
docker build -t osrr/sangwkim__tactile-estimator-controller:demo .
docker run --rm --init osrr/sangwkim__tactile-estimator-controller:demo
docker run --rm --init osrr/sangwkim__tactile-estimator-controller:demo python3 /opt/demo/detector_test.py
docker run --rm --init --gpus all osrr/sangwkim__tactile-estimator-controller:demo /opt/demo/run_replay_xvfb.sh
```

The first run takes about 3 minutes on 3 to 4 CPU cores (8 to 9 minutes on a busy computer) and
ends with `RESULT: FAIL` (exit code 1), as described above. This does not mean that the installation is broken.
`detector_test.py` is in the `osrr-docker` branch only.

## Limitations / notes

- One recording of one object (rectangle). Tables I to III, the ablations and the controller need the robot.
- Localisation error against ground truth was not judged: the paper does not say how its ground truth is obtained.
- Our first evaluation script missed the recorded change (it looked for a turn of over 45 deg in one step; the recorded
  one is spread over steps 361 to 363) and gave 185 steps instead of 42. Corrected to the step 361 named in the
  criterion; the verdict is the same.
- GTSAM is built at commit 69a3a75 (BSD licence). The custom factors, the network and the recording come from the
  repository itself, which has no licence file; nothing is downloaded or redistributed for them.
- Work time leaves out eight idle hours: `xvfb-run` as process 1 of a container without `--init` waits forever.

## Reviewer note (2026-12-26)

The main values were recomputed from the saved estimates with separate code; same values.

## Test of this branch

On 2026-12-26 the replication was repeated on a second computer, on the CPU only (3 cores, 24 GB of memory limit, 3 build
jobs), with the files of this branch.

- Build: 23 minutes on a busy computer. The image of the last test, from a fresh clone, used the cached layers of this build.
- Demo, twice: every value of the table above is the same, 9 of 10 comparisons, `RESULT: FAIL`, exit code 1. It took
  8.5 minutes on the busy computer and 3.6 minutes later.
- `detector_test.py`, twice: the values given above.
- `replay.py` without a `plots` folder beside the repository stops at the first figure with `FileNotFoundError`.
- A copy of `replay.py` that creates the folder and leaves the loop at the patch contact ended normally, without the graph
  error (virtual display, CUDA tensor type mapped to the CPU).
- Changes since the first replication: `JOBS` is 3 by default, `evaluate.py` prints notes after the result, and
  `detector_test.py` is new. The criterion and its limits are the same.
- Not repeated here: the unmodified `replay.py` on a GPU.
