# RC plate: Brandon Zwink's 12 x 48 softening test bed

A removable component on a fixture plate, driven by 12 forces (lbf) and controlled at 48 accelerometers (g)
to the BARC response specification, 20-4000 Hz, sampled at 16384 Hz with 1 Hz lines. The plants are
state-space models whose modes can soften with response level, run in real time by Rattlesnake's
`STATE_SPACE` hardware (hardware type 5). Copied 2026-12-10 from Brandon Zwink's
`rattlesnake-band-average`, `studies/rc_plate` (bzwink/rattlesnake-band-average on GitHub), where the
models, the specification and his closed-loop study of the band-average law are documented in full.

## Run

```bash
python examples/rc_plate/run_rc_plate.py --plant soft8_noise --gui        # opens the GUI; Load Template the profile it names
python examples/rc_plate/run_rc_plate.py --plant soft8_noise              # headless, streams to runs/<name>.nc4
python examples/rc_plate/run_rc_plate.py -h                               # plants, level schedules, law options
```

The first run builds `barc_response_spec.npz` (157 MB, not in git) from the BARC mode shapes with
`build_spec.py`. It matches Brandon's file to 6e-14 absolute.

## Files

| File | What it is |
|---|---|
| `models/rc_plate_state_space.npz` | Linear: 25 elastic modes below 8192 Hz, rigid modes lifted to 1 Hz, 1 % damping |
| `models/rc_plate_noise_state_space.npz` | Linear, plus white response noise |
| `models/rc_plate_softening_state_space.npz` | Modes soften 4 % at full level (8 % asymptote), no noise |
| `models/rc_plate_softening4_noise_state_space.npz` | The same, with noise |
| `models/rc_plate_softening8_state_space.npz` | Modes soften 8 % at full level (16 % asymptote), no noise |
| `models/rc_plate_softening8_noise_state_space.npz` | The same, with noise: the plant of the 9-10 Dec 2026 runs |
| `models/barc_response_shapes.npy`, `barc_force_shapes.npy` | BARC modes at the 48 accelerometers and 12 drives, from which the specification is built |
| `build_spec.py` | Rebuilds the specification |
| `profile_template.xlsx` | Channel table, hardware and Random settings; `run_rc_plate.py` fills in the paths, the law and the level schedule |
| `run_rc_plate.py` | Writes a profile to `runs/` and runs it, in the GUI or headless |

Softening: after each 0.5 s read each softening mode's frequency is reset to
w0 (1 - fraction r^2 / (1 + r^2)), r = its modal displacement RMS over a reference, so the plant is
piecewise linear in time and generates no harmonics. The 8 % plant pins three modes at
1125/1191/1216 Hz down to about 960/1005/1027 Hz at full level, into a low part of the specification;
that is what makes it a hard test of FRF tracking. The plant writes each read's mode frequencies to
`models/<plant>_softening.csv`.
