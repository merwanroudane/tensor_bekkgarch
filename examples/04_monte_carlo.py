"""Monte Carlo experiments of Section 7 (reduced replication counts by default).

* Table 1   : bias / RMSE / ASE of the QMLE in design (7.1)
* Figure 1  : size and power of the mode-2 spillover score tests (Designs S1, S2)
* Figure 2  : size and power of the portmanteau test Q_T(h) (Designs P1, P2)

Increase REPS to 1000 to match the paper exactly (hours of CPU time).

Author: Dr Merwan Roudane <merwanroudane920@gmail.com>
"""
import os
import sys

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import tensor_bekkgarch as tb  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "output_mc"
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 200
JOBS = -1
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------ Table 1
for dist in ("normal", "t"):
    tab = tb.mc_qmle(T=1000, reps=REPS, dist=dist, df=10, n_jobs=JOBS, seed=2026)
    print(tab, "\n")
    for ext in ("txt", "md", "html"):
        tab.save(os.path.join(OUT, f"table1_{dist}.{ext}"))

# ----------------------------------------------------------------- Figure 1
taus = (0.0, 0.2, 0.4, 0.6)
s1 = tb.mc_spillover("S1", taus=taus, T=1000, reps=REPS // 2, n_jobs=JOBS)
s2 = tb.mc_spillover("S2", taus=taus, T=1000, reps=REPS // 2, n_jobs=JOBS)
s1["label"] = "ARCH-factor, " + s1["test"]
s2["label"] = "GARCH-factor, " + s2["test"]
fig1 = pd.concat([s1, s2])
fig1.to_csv(os.path.join(OUT, "figure1_rejections.csv"), index=False)
print(fig1, "\n")
tb.savefig(tb.plot_rejection_curves(fig1, x="tau", by="label", xlabel=r"$\tau$",
                                    title="Mode-2 spillover score tests, T = 1000"),
           os.path.join(OUT, "fig_mc_spillover"), formats=("png",))

# ----------------------------------------------------------------- Figure 2
parts = []
for des in ("P1", "P2"):
    d = tb.mc_portmanteau(des, deltas=(0.0, 0.4, 0.8), T=1000, lags=(4, 6, 8, 10), reps=REPS // 2, n_jobs=JOBS)
    d["case"] = des
    parts.append(d)
fig2 = pd.concat(parts)
fig2.to_csv(os.path.join(OUT, "figure2_rejections.csv"), index=False)
print(fig2, "\n")
tb.savefig(tb.plot_rejection_curves(fig2, x="delta", by="h", panel="case", xlabel=r"$\delta$",
                                    title="Portmanteau test Q_T(h), T = 1000"),
           os.path.join(OUT, "fig_mc_portmanteau"), formats=("png",))
