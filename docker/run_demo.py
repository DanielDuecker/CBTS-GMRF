#!/usr/bin/env python3
"""Headless CBTS-GMRF demo (replication helper, not upstream).

Mirrors simulation.py (seqBayes GMRF belief, random static field, CBTS vs PI2 vs
random-walk exploration), but with a fixed seed, fewer iterations/simulations,
the Agg backend and no interactive prompt. Prints per-run RMSE / total variance
and a final `[demo] RESULT: PASS|FAIL` line.

PASS criteria (all must hold):
  * every controller run finishes without exceptions and produces finite metrics;
  * for CBTS the belief RMSE and the total predictive variance both drop clearly
    (final <= 0.8 * initial) over the run;
  * CBTS reduces the total predictive variance more than the random walk
    (mean over seeds), i.e. it explores more informatively.

Env vars: DEMO_NITER (default 150), DEMO_NSIM (default 2), DEMO_SEED (default 0),
DEMO_CONTROLLERS (default "cbts,pi2,randomWalk"), DEMO_OUT (default /out).
"""
import os
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.environ.get('CBTS_ROOT', '/cbts'))
import main  # noqa: E402
import functions  # noqa: E402
from parameters import par  # noqa: E402

nIter = int(os.environ.get('DEMO_NITER', 150))
nSim = int(os.environ.get('DEMO_NSIM', 2))
seed0 = int(os.environ.get('DEMO_SEED', 0))
controllers = os.environ.get('DEMO_CONTROLLERS', 'cbts,pi2,randomWalk').split(',')
outDir = os.environ.get('DEMO_OUT', '/out')
os.makedirs(outDir, exist_ok=True)
os.chdir(outDir)  # main.py / control.py write relative paths only when debug flags are on

belief, fieldType, temporal, varTimeKernel, obstacle, plot = 'seqBayes', 'random', False, False, False, False


def makePar(control):
    # same hyper-parameters as the defaults in simulation.py
    if control == 'pi2':
        return par(belief, control, 0, fieldType, temporal, varTimeKernel, obstacle, plot, nIter,
                   15, 10, 15, 0.01, 1, 0, 0, 0, 0, 0, 0, 0)
    if control == 'cbts':
        return par(belief, control, 'noUpdates', fieldType, temporal, varTimeKernel, obstacle, plot, nIter,
                   0, 0, 0, 0, 0, 6, 2, 1, 1, 0, 0.1, 0.9)
    return par(belief, control, 0, fieldType, temporal, varTimeKernel, obstacle, plot, nIter,
               0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)


results = {}
ok = True
print('[demo] CBTS-GMRF: belief=%s field=%s nIter=%d nSim=%d controllers=%s'
      % (belief, fieldType, nIter, nSim, controllers), flush=True)
for control in controllers:
    results[control] = []
    for j in range(nSim):
        np.random.seed(seed0 + j)  # same ground-truth field for every controller with seed j
        p = makePar(control)
        t0 = time.time()
        try:
            (x, y, trueField, gmrf1, controller, CBTS1, timeVec, xHist, yHist,
             wrmse, rmse, wTotalVar, totalVar) = main.main(p, False, False, control)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print('\n[demo] %s seed %d FAILED: %r' % (control, seed0 + j, e), flush=True)
            ok = False
            continue
        dt = time.time() - t0
        r = dict(rmse0=rmse[0], rmse=rmse[-1], wrmse=wrmse[-1], var0=totalVar[0], var=totalVar[-1],
                 wvar=wTotalVar[-1], tstep=float(np.mean(timeVec)), wall=dt,
                 xHist=xHist, yHist=yHist)
        results[control].append(r)
        print('\n[demo] %-10s seed %d: RMSE %.3f -> %.3f | wRMSE %.3f | totalVar %.1f -> %.1f | '
              'mean step %.3f s | wall %.1f s'
              % (control, seed0 + j, r['rmse0'], r['rmse'], r['wrmse'], r['var0'], r['var'], r['tstep'], dt),
              flush=True)
        if not all(np.isfinite([r['rmse'], r['var'], r['wrmse']])):
            ok = False
        try:
            fig = plt.figure(100, figsize=(19.2, 10.8), dpi=60)
            functions.plotFields(p, fig, x, y, trueField, gmrf1, controller, CBTS1, timeVec, xHist, yHist)
            fig.savefig(os.path.join(outDir, 'fields_%s_seed%d.png' % (control, seed0 + j)))
            plt.close(fig)
        except Exception as e:  # noqa: BLE001
            print('[demo] (plot of %s skipped: %r)' % (control, e))

print('\n[demo] Summary (mean over %d seeds, after %d measurements):' % (nSim, nIter))
print('[demo] %-10s %8s %8s %10s %12s' % ('controller', 'RMSE', 'wRMSE', 'totalVar', 's/step'))
for c, rs in results.items():
    if rs:
        print('[demo] %-10s %8.3f %8.3f %10.1f %12.3f' % (
            c, np.mean([r['rmse'] for r in rs]), np.mean([r['wrmse'] for r in rs]),
            np.mean([r['var'] for r in rs]), np.mean([r['tstep'] for r in rs])))

checks = []
if results.get('cbts'):
    cb = results['cbts']
    checks.append(('CBTS RMSE drops to <= 80% of the prior RMSE',
                   all(r['rmse'] <= 0.8 * r['rmse0'] for r in cb)))
    checks.append(('CBTS total variance drops to <= 80% of the prior',
                   all(r['var'] <= 0.8 * r['var0'] for r in cb)))
    if results.get('randomWalk'):
        checks.append(('CBTS total variance < random walk total variance (mean)',
                       np.mean([r['var'] for r in cb]) < np.mean([r['var'] for r in results['randomWalk']])))
else:
    checks.append(('CBTS ran', False))
for name, passed in checks:
    print('[demo] check: %-60s %s' % (name, 'OK' if passed else 'NO'))
    ok = ok and passed
print('[demo] figures written to %s' % outDir)
print('[demo] RESULT: %s' % ('PASS' if ok else 'FAIL'))
sys.exit(0 if ok else 1)
