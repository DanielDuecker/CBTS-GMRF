# CBTS-GMRF (IROS 2021, Duecker et al.) -- Continuous Belief Tree Search over a GMRF
# belief for stochastic field exploration, in pure Python (numpy/scipy/matplotlib).
#
# Build:   docker build -t osrr/danielduecker__cbts-gmrf:demo .
#
# Run the headless demo (random field, seqBayes GMRF belief; CBTS vs PI2 vs random
# walk, 2 seeds x 150 measurements; prints RMSE / total variance and
# "[demo] RESULT: PASS|FAIL"; field plots go to /out):
#          docker run --rm -e NVIDIA_VISIBLE_DEVICES=void -v $PWD/out:/out \
#              osrr/danielduecker__cbts-gmrf:demo
#   Tunables: -e DEMO_NITER=500 -e DEMO_NSIM=10 -e DEMO_CONTROLLERS=cbts,pi2,geist,randomWalk
#
# Upstream batch script simulation.py, headless (TkAgg line dropped in a copy; args: nSim nIter;
# repo defaults 10 x 500 for cbts, pi2, geist; svg/csv/pkl results in /cbts/sim/<date>_Ndemo/):
#          docker run --rm -e NVIDIA_VISIBLE_DEVICES=void -v $PWD/sim:/cbts/sim \
#              osrr/danielduecker__cbts-gmrf:demo docker/run_upstream_sim.sh 1 50
#
# Code is from 2019 (Python 3.6, scipy.sin/exp/pi re-exports, which were removed in
# later SciPy), so the Python stack is pinned to that era. No GPU needed.

FROM python:3.6-slim-buster

ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg

RUN pip install numpy==1.16.6 scipy==1.2.3 matplotlib==3.0.3

WORKDIR /cbts
COPY . /cbts

CMD ["python", "/cbts/docker/run_demo.py"]
