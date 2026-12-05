"""Pictures for more controls than drives: the Section 12 plant, 6 controls, 3 drives.

View 1: channel x frequency map of the best achievable error (signed dB), from
        achievable_response.achievable_diagonal (dB least squares per line).
View 2: against frequency -- the floor (best achievable worst-channel |dB|, minimax),
        the pseudo-inverse with buzz and with zero cross terms, the drive power the
        best solution needs, and the singular-value ratios of H.
View 3: per-channel errors at selected lines.

Run from this folder:  python3 tall_viz.py   (caches the achievable solve in tall_viz_cache.npz)
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

sys.path.insert(0, os.path.abspath("../control_laws/law_set/random"))
from achievable_response import achievable_diagonal

exec(open("tall.py").read().split("def report")[0])        # plant(), dres(), f (4 Hz lines), modal data
plt.rcParams.update({"font.size": 10})

M, N = 6, 3
H = plant(M, N, 3)
Sb = H @ H.conj().transpose(0, 2, 1); db = np.real(np.einsum("fii->fi", Sb))
d = np.exp(np.log(db).mean(1))[:, None]*np.ones(M)          # flat target at the buzz geometric mean (Section 12)

cache = "tall_viz_cache.npz"
if os.path.exists(cache):
    z = np.load(cache); ach, floor, drive = z["ach"], z["floor"], z["drive"]
else:
    r = achievable_diagonal(H, d, n_restarts=2, seed=0)
    ach, floor, drive = r["achieved"], r["best_minimax_db"], r["drive_trace"]
    np.savez(cache, ach=ach, floor=floor, drive=drive)

src = open("reachable_viz.py").read()
exec(src[src.index("def min_power"):src.index("def dual_bound")])     # min tr Sxx s.t. diag(H Sxx H^H) = d
from scipy.optimize import minimize
if "mindrive" not in (np.load(cache).files if os.path.exists(cache) else []):
    mindrive = np.array([min_power(H[k], ach[k], starts=3)[0] for k in range(len(f))])
    np.savez(cache, ach=ach, floor=floor, drive=drive, mindrive=mindrive)
else:
    mindrive = np.load(cache)["mindrive"]
drive = mindrive
e_best = 10*np.log10(ach/d)                                  # signed dB per channel (dB least-squares solution)
Hp = np.linalg.pinv(H, rcond=1e-3)
T = np.sqrt(d/db); St_buzz = T[:, :, None]*Sb*T[:, None, :]
St_diag = np.zeros_like(Sb); St_diag[:, np.arange(M), np.arange(M)] = d
law = {}
for name, S in [("pinv, buzz cross terms", St_buzz), ("pinv, zero cross terms", St_diag)]:
    X = Hp @ S @ Hp.conj().transpose(0, 2, 1)
    law[name] = 10*np.log10(np.maximum(dres(H, X), 1e-300)/d)
sv = np.linalg.svd(H, compute_uv=False)                      # (F, 3)

# ---------------------------------------------------------------- summary numbers for the text
met = np.abs(e_best).max(1) < 0.1
print(f"lines: {len(f)}; exactly met (floor < 0.1 dB): {met.mean():.0%}")
print(f"floor (minimax dB): median {np.nanmedian(floor):.2f}, 95th {np.nanpercentile(floor,95):.2f}, max {np.nanmax(floor):.1f} at {f[np.nanargmax(floor)]:.0f} Hz")
for k, v in law.items():
    m = np.abs(v).max(1)
    print(f"{k}: worst-channel median {np.median(m):.2f}, 95th {np.percentile(m,95):.2f}")
print(f"min drive for best achievable, x buzz: median {np.nanmedian(drive/N):.2f}, 95th {np.nanpercentile(drive/N,95):.1f}, max {np.nanmax(drive/N):.0f}")
for fr in [36, 120, 300, 640, 900, 1150, 1800, 3000]:
    k = np.argmin(abs(f-fr))
    print(f"{f[k]:5.0f} Hz  s2/s1 {20*np.log10(sv[k,1]/sv[k,0]):6.1f} dB  s3/s1 {20*np.log10(sv[k,2]/sv[k,0]):6.1f} dB  "
          f"floor {floor[k]:5.2f}  best per channel {np.round(e_best[k],1)}  pinv-buzz {np.round(law['pinv, buzz cross terms'][k],1)}")

# ---------------------------------------------------------------- view 1: channel x frequency map
fig, ax = plt.subplots(figsize=(6.6, 2.9))
edges = np.concatenate([[f[0]-2], (f[:-1]+f[1:])/2, [f[-1]+2]])
pm = ax.pcolormesh(edges, np.arange(M+1)+.5, e_best.T, cmap="RdBu_r",
                   norm=TwoSlopeNorm(vmin=-10, vcenter=0, vmax=10), shading="flat")
ax.set_xscale("log"); ax.set_xlim(4, 4096)
ax.set_yticks(np.arange(1, M+1)); ax.invert_yaxis()
ax.set_ylabel("control channel"); ax.set_xlabel("frequency, Hz")
for fnat in fn:
    ax.axvline(fnat, color="k", lw=.5, ls=":")
cb = fig.colorbar(pm, ax=ax, pad=.02, extend="both"); cb.set_label("best achievable, dB re target")
fig.tight_layout(); fig.savefig("tall_map.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- view 2: curves against frequency
fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.6, 5.4), sharex=True)
a1.plot(f, np.abs(law["pinv, zero cross terms"]).max(1), color="#bdbdbd", lw=.8, label="pinv, zero cross terms")
a1.plot(f, np.abs(law["pinv, buzz cross terms"]).max(1), color="#6baed6", lw=.8, label="pinv, buzz cross terms")
if os.path.exists("optdiag_cache.npz"):                  # from optdiag_vs_floor.py
    a1.plot(f, np.load("optdiag_cache.npz")["wod"], color="#54278f", lw=1, ls="--",
            label="optimal_diagonal objective, converged (no cap)")
a1.plot(f, floor, color="#d94801", lw=1.4, label="floor: best any law can do")
a1.set_ylabel("worst-channel error, dB"); a1.set_ylim(0, 22); a1.legend(fontsize=8, loc="upper right")
a2.plot(f, 20*np.log10(sv[:, 1]/sv[:, 0]), color="#08519c", lw=1, label=r"$\sigma_2/\sigma_1$")
a2.plot(f, 20*np.log10(sv[:, 2]/sv[:, 0]), color="#6baed6", lw=1, label=r"$\sigma_3/\sigma_1$")
a2.set_ylabel("singular value ratio, dB"); a2.set_ylim(-60, 0)
a3 = a2.twinx(); a3.plot(f, 10*np.log10(drive/N), color="#d94801", lw=1, label="min drive for best achievable")
a3.set_ylabel("drive power re buzz, dB", color="#d94801"); a3.tick_params(axis="y", colors="#d94801")
h1, l1 = a2.get_legend_handles_labels(); h2, l2 = a3.get_legend_handles_labels()
a2.legend(h1+h2, l1+l2, fontsize=8, loc="lower left")
for ax in (a1, a2):
    ax.set_xscale("log"); ax.set_xlim(4, 4096)
    for fnat in fn:
        ax.axvline(fnat, color="k", lw=.5, ls=":")
a2.set_xlabel("frequency, Hz")
fig.tight_layout(); fig.savefig("tall_curves.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- view 3: per-channel bars at selected lines
sel = [int(a) for a in os.environ.get("TALL_LINES", "36,208,900").split(",")]
fig, axs = plt.subplots(1, len(sel), figsize=(6.6, 2.9), sharey=True)
x = np.arange(1, M+1); wbar = .27
for ax, fr in zip(axs, sel):
    k = np.argmin(abs(f-fr))
    ax.bar(x-wbar, law["pinv, zero cross terms"][k], wbar, color="#bdbdbd", label="pinv, zero cross terms")
    ax.bar(x, law["pinv, buzz cross terms"][k], wbar, color="#6baed6", label="pinv, buzz cross terms")
    ax.bar(x+wbar, e_best[k], wbar, color="#d94801", label="best achievable (dB least squares)")
    ax.axhline(0, color="k", lw=.6); ax.set_xticks(x); ax.set_xlabel("channel")
    ax.set_title(f"{f[k]:.0f} Hz, floor {floor[k]:.1f} dB", fontsize=9)
axs[0].set_ylabel("dB re target"); axs[0].set_ylim(-20, 8)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=8, loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, .09, 1, 1)); fig.savefig("tall_bars.png", dpi=200); plt.close(fig)
print("wrote tall_map.png, tall_curves.png, tall_bars.png")
