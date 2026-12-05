# Rattlesnake PI Control Law — Session Summary (2026-09-03 to 2026-09-04)

## Background

`match_trace_pseudoinverse`, the control law in active use on the sixdrive12resp
rig, converges more slowly than intuition suggested it should. Investigation
showed why: its steady-state update,

    output(k) = last_output_cpsd * trace(specification) / trace(last_response_cpsd)

is, in log-power terms, a pure discrete integrator (gain 1, no proportional or
derivative term) acting on an error signal that has already passed through
whatever CPSD averaging lag the control phase uses. A pure integrator fed a
lagged error is a textbook slow-to-settle, overshoot-prone configuration —
confirmed in a simplified single-frequency-line simulation, where a
representative Exponential-averaging setup took roughly 53 control cycles
(~26 seconds of real time) and ~103% peak overshoot to settle within 5% of a
step change.

## New control law: `match_trace_pseudoinverse_pi`

Added as a new class-based control law in `control_laws.py`, left as an
addition alongside the existing `match_trace_pseudoinverse` rather than a
replacement — the original is untouched and still available.

Implements a PI (proportional + integral) update in velocity/incremental
form, so the proportional term doesn't double-count against gain that's
already baked into the accumulated `last_output_cpsd`:

    e(k)      = log(trace(specification)) - log(trace(last_response_cpsd))
    output(k) = last_output_cpsd * exp(Ki*e(k) + Kp*(e(k) - e(k-1)))

At the defaults (Kp=0.0, Ki=1.0) this is mathematically identical to
`match_trace_pseudoinverse`'s own update — turning on P is opt-in, not a
behavior change. A derivative term was tried in simulation and never helped
(it mainly amplifies the frame-to-frame measurement noise the CPSD averaging
exists to suppress), so this is PI only, not full PID.

**Parameter format:** `rcond,max_drive_coherence,startup_test_level_cap_db,Kp,Ki`
(all optional, same defaults/behavior as before if the last two are omitted).

## Bug found and fixed: the "zero-lock" stall

A live run showed the response crashing and staying pinned far below spec
for 1500+ cycles without recovering — traced to a real structural issue:
since the update is multiplicative (`output(k) = output(k-1) * correction`),
any frequency line ever driven to exactly zero output can never recover on
its own, because zero times any finite correction is still zero.

The original masking logic conflated two different cases: a line that's
genuinely outside the control band (`spec_trace <= 0` — a static property,
correctly silenced) versus a line that's *in* the spec but happened to
measure ~0 response for one cycle during a rough transient (which should
hold its last output and try again next cycle, not get zeroed permanently).
A complex division by an exact-zero response trace produces `inf+nanj`, and
`np.isnan()` on that returns `True` because of the NaN imaginary part — so
the original mask caught this transient case too and zeroed it, with no way
back.

Fixed by distinguishing the two cases explicitly, holding (not zeroing) a
transiently-bad line, and adding a small safety-net floor that keeps any
specified line's output trace from collapsing near machine epsilon even
under an aggressive proportional kick. Note: this same structural risk
exists latently in the original `match_trace_pseudoinverse` too (its
isnan-only mask has the identical gap) — that function was intentionally
left unchanged, since it apparently hasn't been triggered there in practice.

## Live tuning on the linear system

A guided sweep of Kp/Ki on the real linear (non-nonlinear) hardware
established the key finding motivating the next feature: **a single global
gain pair can't be both fast on flat lines and stable on a resonance.**

| Kp | Ki | Result |
|---|---|---|
| 0.2 | 0.8 | Fast, stable, settled ~54s; overshoot only near a 150-160 Hz resonance |
| 0.4 | 0.8 | Much worse — several lines reached ~100x (20 dB) over spec |
| 0.1 | 0.5 | No overshoot, but slow — stabilized near 0.005 instead of 0.01 target |
| 0.1 | 1.0 | Most lines fast, but the same resonance overshot to ~100x anyway — proving Ki alone (not just Kp) can trigger it |

## New feature: adaptive per-frequency-line resonance gain

Built on top of `match_trace_pseudoinverse_pi` only (no other control law
touched — verified via `git diff` that the change is a single contiguous
insertion, not a modification to `pseudoinverse_control`, `buzz_control`, or
either optimal-diagonal/octave-band law).

Each control cycle, every frequency line's FRF magnitude (Frobenius norm of
`transfer_function` at that line) is compared against a local sliding-window
median baseline computed over a `resonance_window`-wide neighborhood of
frequency lines (pure numpy, no new dependency). Lines whose magnitude
stands out above that baseline get both their Kp and Ki terms scaled down
together:

    peakiness  = line_gain / local_median_baseline(line_gain)
    gain_scale = 1 / (1 + resonance_sensitivity * max(0, peakiness - 1))

`resonance_sensitivity = 0.0` (the default) makes `gain_scale` exactly 1.0
everywhere — fully backward compatible with the fixed-gain behavior above,
and verified as such against the real FRF data.

**Extended parameter format:**
`rcond,max_drive_coherence,startup_test_level_cap_db,Kp,Ki,resonance_sensitivity,resonance_window`

### Tuning the new feature — a real diagnostic finding

First live test (`resonance_sensitivity=0.5`, `resonance_window=21`) showed
some improvement (overshoot down from ~100x to ~10x) but tripling the
sensitivity to 1.5 with the same window produced *no further change* —
worth investigating rather than dismissing.

Pulled the actual FRF file for this system
(`examples/sixdrive12resp/results/frf_frame6x12_H.npz`) and ran the exact
peakiness/gain-scale math offline. Root cause: at this system's 1 Hz/line
resolution, `resonance_window=21` only looks ±10 Hz around each line, but
the real resonance humps are 40-60 Hz wide — so the "local baseline" window
sits almost entirely inside the flank of the same hump it's trying to
measure against, understating peakiness (1.36 at a peak that's really much
sharper relative to a true flat baseline). Widening the window changed
this substantially:

| Window | Peakiness at 160 Hz peak | gain_scale (sens=0.5) | gain_scale (sens=1.5) |
|---|---|---|---|
| 21 | 1.36 | 0.85 | 0.65 |
| 41 | 2.13 | 0.64 | 0.37 |
| 61 | 2.81 | 0.52 | 0.27 |
| 101 | 3.65 | 0.43 | 0.20 |

**`resonance_window`, not `resonance_sensitivity`, was the knob that
actually mattered here.** With `resonance_sensitivity=1.0,
resonance_window=61`, the same live system settled in ~20 seconds with
substantially less resonance overshoot than either narrow-window attempt.

## Nonlinear system validation

The nonlinear system's `REFERENCE_DRIVE_LEVEL_VRMS` had separately been
recalibrated this session from 20.0 V to 2.5 V, to match real observed
closed-loop drive levels (~1.7-5.6 V across -12 dB to 0 dB) rather than an
idealized single-sine assumption. This required much larger k3 (cubic
stiffness) coefficients per mode to hit the same target frequency shift at
the smaller reference amplitude — which made the nonlinear hardware
simulation considerably more prone to numerical overflow under large
amplitude transients. This was the suspected root cause of an earlier GUI
freeze/"numbers not changing" symptom during PI testing, and plausibly
related to a separate, still-unresolved `spectral_processing.py`
`LinAlgError: Eigenvalues did not converge` crash (explicitly deferred by
request — not touched this session).

With the tuned PI + resonance-damping combination
(`1e-15,0.95,-12,0.2,0.8,1.0,61`), a full run on the nonlinear system was
taken up through 0 dB — the level at which the freeze had previously
occurred — without a recurrence. In-band response tracked spec tightly and
stably; energy appeared above the control band (~1000 Hz, notably near
1300 Hz) that wasn't present on the linear system, consistent with expected
odd-harmonic/intermodulation distortion from the cubic nonlinearity, not a
malfunction. This is a meaningful (though not yet exhaustively repeated)
positive result: reducing the size of transient overshoots via the
resonance-aware gain scheduling appears to have also kept the nonlinear
simulation's k3 term out of the regime that previously caused the overflow
crash.

## Other fix: `make kill-rattlesnake`

Separately, `make kill-rattlesnake` was found not to reliably stop
lingering processes, requiring a manual `kill`. Root cause: it used
`pkill -f`'s default SIGTERM, which a process blocked in a hardware/DAQ
call won't see until that call returns; its second pattern also only
matched workers whose command line literally contained the word
"multiprocessing," which isn't guaranteed. Fixed to use `-9` (SIGKILL)
against every process running through the `rattlesnake` conda
environment's interpreter path, matching the already-working
`restart_rattlesnake.sh` script's approach.

## Committed to git

Three commits on `main` (not pushed to remote):

1. `b60d2d00` — Recalibrate nonlinear system reference voltage to match
   observed drives (+ dynamic reference reading in
   `analyze_control_law_coherence.py`)
2. `d70621b2` — Add `match_trace_pseudoinverse_pi`: PI control with
   adaptive resonance gain
3. `ee53ca7d` — Fix `kill-rattlesnake` to actually stop lingering
   processes

## Open items

- **Deferred, standing:** the `spectral_processing.py` pinv/eigh
  `LinAlgError: Eigenvalues did not converge` crash — explicitly held for
  later discussion, not investigated further this session.
- **Not yet fully validated:** the nonlinear-system overflow fix is
  supported by one clean run to 0 dB, not repeated testing — worth
  confirming it holds up across multiple runs/levels before treating it
  as resolved.
- **Tuning starting points going forward:** linear system —
  `1e-15,0.95,-12,0.2,0.8,1.0,61`; nonlinear system — same combination,
  validated once through 0 dB.
