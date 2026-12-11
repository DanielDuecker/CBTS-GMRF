#!/bin/bash
# Run the upstream batch driver simulation.py headless (replication helper).
# A copy is made with matplotlib.use('TkAgg') removed (Agg via MPLBACKEND) and, optionally,
# fewer simulations / iterations:  run_upstream_sim.sh [nSim (default 10)] [nIter (default 500)]
# Results land in /cbts/sim/<date>_<n>demo/ (mount a volume there to keep them).
set -e
NSIM=${1:-10}
NITER=${2:-500}
cd /cbts
mkdir -p sim   # simulation.py uses os.mkdir (non-recursive) and sim/ is git-ignored
sed -e "s/^matplotlib.use('TkAgg')/# &/" \
    -e "s/^nSim = 10/nSim = ${NSIM}/" \
    -e "s/^nIter = 500/nIter = ${NITER}/" simulation.py > /tmp/simulation_headless.py
cp /tmp/simulation_headless.py /cbts/simulation_headless.py
echo demo | MPLBACKEND=Agg python simulation_headless.py | tr '\r' '\n' | grep -v '^Progess'
rm -f /cbts/simulation_headless.py
echo "[upstream] output files:"
ls -l /cbts/sim/*/
