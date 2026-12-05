# SDynPy test beds (2026-11-07)

| Bed | Model | Drives x controls (+monitor) | Rank | sigma_min/sigma_max median / p10 / min | Linear profile | Nonlinear profile |
|---|---|---|---|---|---|---|
| 6x8 (existing) | 18-node frame, nominal damping | 6 x 8 (+4) | 5 | — | sixdrive12resp | sixdrive12resp (bounded softening) |
| 10x14 | 18-node frame, 4x damping | 10 x 14 (+4) | 10 | 2.5e-2 / 2.4e-3 / 6.1e-4 | **new** | **new** |
| 12x24 | NEW 24-node frame, crossed braces, 4x damping | 12 x 24 (+12) | 12 | 3.1e-2 / 2.8e-3 / 6.4e-4 | **new** | **new** |

Files are in `examples/tendrive14resp/results/case/` and
`examples/twelvedrive24resp/results/case/`: system `.npz` (linear and
nonlinear), flat spec `.mat`, and linear and nonlinear profiles in the current
schema (hardware 6 = SDYNPY_SYSTEM, 9 = SDYNPY_NONLINEAR).

## Rebuild

```
cd examples/testbeds/code
/opt/anaconda3/envs/sdynpy/bin/python build_testbeds.py --validate   # checks only, writes nothing
/opt/anaconda3/envs/sdynpy/bin/python build_testbeds.py              # both beds
/opt/anaconda3/envs/sdynpy/bin/python build_testbeds.py --bed 10x14 --ref-run <run>_spec.nc4
```

The `--ref-run` option re-sizes the softening on a real 0 dB control drive,
like run 40 for 6x12. Use it once a linear run exists on the new bed.

## Damping: two versions of the 18-node frame

M and K are identical in both files. The damping differs:

- `sdynpy_frame6x12_system.npz`: zeta 0.70-1.19%. Used by the 6x8 linear and
  bounded-softening plants.
- `sdynpy_frame6x12_system_nonlinear.npz` (old cubic file): zeta 4x nominal,
  2.80-4.75%. It equals `control_laws/tests/data/frame18_model.npz`.

The 10x14 work (its README and `frame_plant.py`) uses the 4x version, so the
10x14 bed does too, and it reproduces the README's conditioning exactly.
The 12x24 frame is also built at 4x (`zeta_target 0.04`). On nominal damping,
10x14 conditioning would drop to a median of 9.0e-3.

## Nonlinearity

This is the same bounded-softening kernel as the 6x8 article in current use:
g(q) = alpha + (1-alpha) exp(-(q/qt)^2) with alpha 0.35, plus quadratic
damping, with a 1% shift at 0 dB on modes above 300 Hz. Modes below 300 Hz
are exactly linear, which keeps a linear control group. There's no escape at
any level, and `RATTLESNAKE_NONLINEARITY_STRENGTH` still scales qt.

| Bed | Softened modes | Loop gain | Shift at -18 / -12 / -6 / 0 dB (median) | System ID backoff |
|---|---|---|---|---|
| 6x8 (stored) | 27/33 | 0.507 | 0.015 / 0.061 / 0.243 / 1.000% | -2.0 dB |
| 10x14 | 27/33 | 0.109 | 0.015 / 0.062 / 0.246 / 1.000% | 0 dB |
| 12x24 | 34/45 | 0.064 | 0.016 / 0.062 / 0.248 / 1.000% | 0 dB |

The 4x-damped beds have much more margin against the soften-respond-soften
jump than the 6x8 rig.

### 3% versions (2026-11-07)

Built with `build_testbeds.py --target-shift 0.03`. A non-default target
writes only `..._nonlinear_boundedsoften_3pct.npz` and
`..._profile_nonlinear_3pct.xlsx`. The linear and 1% files are left
byte-identical.

| Bed | Loop gain | Shift at -18 / -12 / -6 / 0 dB (median) | System ID |
|---|---|---|---|
| 10x14 3% | 0.378 | 0.043 / 0.174 / 0.702 / 3.000% | -1.0 dB = 0.891 V rms (worst mode 0.58% at 1 V) |
| 12x24 3% | 0.221 | 0.045 / 0.179 / 0.720 / 3.000% | -1.0 dB = 0.891 V rms (worst mode 0.62% at 1 V) |

The system ID level is only lowered in the 3% nonlinear profiles; the linear
profiles stay at 1.0 V. To compare 3% runs against linear on the same
identification level, set the linear profile to 0.891 V too.

Target sweep for reference (loop gain):

| Target | 1% | 2% | 3% | 4% | 5% |
|---|---|---|---|---|---|
| 6x8 (run 40 drive) | 0.51 | 0.996 | unstable (1.70) | unstable | unstable |
| 10x14 | 0.11 | 0.24 | 0.38 | 0.52 | 0.66 |
| 12x24 | 0.06 | 0.14 | 0.22 | 0.31 | 0.41 |

On the 6x8 rig 3% isn't possible with this kernel at nominal damping. The
4x-damped `sdynpy_frame6x12_system_higherz.npz` is the likely route.

### Sizing drive (the main caveat)

qt is sized on the modal response under the 0 dB control drive. The 6x8
article used run 40's measured drive. The new beds have no run yet, so they
use a synthesized drive: a match-trace pseudoinverse on the linear plant,
Gxx = Z S Z^H with Z = pinv(H, rcond = 1e-2), scaled so that
trace(H Gxx H^H) = trace(S).

`--validate` checks the synthesized drive against run 40 on the 6x8 rig:

- Drive level: 13.67 vs 13.50 V rms.
- qt: median 1.10x run 40's, range 0.63-2.43x across the 27 modes.

So the shift at 0 dB is 1% on average. Under a real law's drive, individual
modes will soften more or less than that. A law that drives harder than
match-trace softens the plant more, as with the stored article. At
rcond 1e-3 the synthesized drive is unusable on the rank-5 6x8 layout
(89.7 V rms).

## Validation done

- **Builder:** `testbed_lib.design_bounded_softening` is
  `build_nonlinear_frf_system_boundedsoften.py` as a function. Given run 40's
  drive, it reproduces every field of the stored 6x8 article.
- **Hardware smoke test:** all four profiles were loaded by Rattlesnake's
  `SDynPy(Nonlinear)System*` classes from the workbook, then 4 s of random
  drive was integrated. Every output was finite, with no buffer warnings.
  - Linear beds: about 0.2x real time.
  - Nonlinear beds: 7.0x (10x14) and 8.1x (12x24), against 7.1x for the 6x8
    profile 44. Use the data-paced harness, not timed profile events.
- **Not done:**
  - No full Rattlesnake run.
  - No time-integration check of the realised shift
    (`verify_bounded_softening.py` is written for 6x12).
  - No offline `frame_plant` layout for 12x24.

## Placeholders to revisit

- **Control law** in the profiles: `match_trace_pseudoinverse`
  '1e-3,0.95,-9.0,,1,0.05,1', run 40's law. Pending the law list.
- **Spec `.mat` files are git-ignored** by `**/*.mat` (`.gitignore` line 27),
  so a commit would leave out the spec files the profiles point to. Add
  negations, or rebuild with `build_testbeds.py`. The `.npz` and `.xlsx`
  files show as untracked.
