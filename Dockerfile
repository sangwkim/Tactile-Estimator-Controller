# Simultaneous Tactile Estimation and Control of Extrinsic Contact (ICRA 2023)
# Replays the bundled real recording (504 steps) through the authors' tactile
# network and GTSAM factor graph, headless, and compares the estimates with the
# values saved online by the authors and with the force/torque sensor.
#
# Build:  docker build -t osrr/sangwkim__tactile-estimator-controller:demo .
# Demo (CPU, self-terminating):
#   docker run --rm --init osrr/sangwkim__tactile-estimator-controller:demo
# Keep the per-step estimates:
#   docker run --rm --init -e OUT_DIR=/out -v "$PWD/out:/out" <image>
# Upstream replay.py, unmodified, on a virtual display (needs an NVIDIA GPU,
# because tactile_module.py uses torch.cuda.FloatTensor):
#   docker run --rm --init --gpus all <image> /opt/demo/run_replay_xvfb.sh
FROM ubuntu:20.04

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake git ca-certificates libboost-all-dev \
      python3 python3-dev python3-pip python3-setuptools python3-tk \
      xvfb libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Versions of conda_env.yml (Python 3.8, PyTorch 1.8.1 with CUDA 10.2)
RUN pip3 install torch==1.8.1+cu102 torchvision==0.9.1+cu102 \
      -f https://download.pytorch.org/whl/torch_stable.html
RUN pip3 install numpy==1.19.2 scipy==1.5.2 matplotlib==3.3.2 pillow==8.0.1 \
      imageio==2.9.0 tqdm==4.50.2 numpy-stl==2.17.1 python-utils==3.3.3 \
      opencv-python==4.5.1.48 pyparsing==2.4.7

# GTSAM at the commit named in the README. Tests, examples and -march=native
# are off (portable image); the other options are the defaults.
ARG JOBS=3
RUN git clone https://github.com/borglab/gtsam.git /opt/gtsam \
    && cd /opt/gtsam && git checkout 69a3a75 \
    && pip3 install -r python/requirements.txt \
    && mkdir build && cd build \
    && cmake .. -DGTSAM_PYTHON_VERSION=3.8 -DGTSAM_BUILD_PYTHON=1 \
         -DGTSAM_BUILD_TESTS=OFF -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF \
         -DGTSAM_BUILD_UNSTABLE=OFF -DGTSAM_BUILD_WITH_MARCH_NATIVE=OFF \
         -DCMAKE_INSTALL_PREFIX=/usr/local \
    && make -j"${JOBS}" && make install && make python-install \
    && ldconfig && rm -rf /opt/gtsam

COPY custom-factors/v2 /opt/repo/custom-factors/v2
RUN cd /opt/repo/custom-factors/v2 && mkdir build && cd build \
    && cmake .. -DCMAKE_PREFIX_PATH=/usr/local -DWRAP_PYTHON_VERSION=3.8 \
    && make -j"${JOBS}" && make install && make python-install && ldconfig

COPY weights /opt/repo/weights
COPY sample_data /opt/repo/sample_data
COPY codes /opt/repo/codes
COPY docker/demo /opt/demo

# replay.py saves one figure per step in ../../plots, which it does not create
RUN useradd -m -u 1000 demo && install -d -o demo /opt/plots
USER demo
WORKDIR /opt/repo/codes
CMD ["python3", "/opt/demo/replay_headless.py"]
