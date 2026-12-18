"""The FRF law (mode = frf) called as Rattlesnake calls a class law, on a
plant whose modes soften with level, with and without the FRF update, and
the fast solve leaving lines with no target at zero drive."""
import numpy as np

from cva_fastsolve import asd_drive_fast
from cva_rattlesnake import HybridRandomControl

N_F, N_C, N_D, DF = 513, 6, 3, 2.0
F = DF * np.arange(N_F)
MODES = (120.0, 310.0, 640.0)
_rng = np.random.default_rng(0)
SHAPES = [(_rng.standard_normal((N_C, 1)), _rng.standard_normal((1, N_D)))
          for _ in MODES]


def plant(level_db):
    """FRF at a test level: every mode 1.5 % lower per 3 dB above -12 dB."""
    shift = 1 - 0.005 * (level_db + 12)
    H = np.zeros((N_F, N_C, N_D), complex)
    for fn0, (phi, psi) in zip(MODES, SHAPES):
        fn = fn0 * shift
        H += (phi @ psi)[None] / (fn ** 2 - F[:, None, None] ** 2
                                  + 2j * 0.02 * fn * F[:, None, None])
    return 1e4 * H


BAND = (F > 50) & (F < 800)
ASD = np.where(BAND, 1.0, 0.0)
SPEC = np.einsum('frd,f,fsd->frs', plant(0.0), ASD, plant(0.0).conj())


def ramp(frf_update):
    """-12 .. 0 dB in 3 dB steps, 4 control steps per level. Rattlesnake
    divides the measured spectra by the level and plays the law's drive
    times the level; with the FRF update on it passes the FRF measured at
    the level. Returns the ASD error (dB rms) after each level's first
    and last step."""
    law = HybridRandomControl(SPEC, None, None,
                              f'mode = frf\nfs = {2 * DF * (N_F - 1)}\nblocking = 1\n'
                              f'frf_update = {frf_update}',
                              plant(-12.0), frames=64, total_frames=64)
    law.system_id_update(plant(-12.0))
    out = law.control(plant(-12.0), None, 64, 64, None, None)
    asd_spec = np.real(np.einsum('fii->fi', SPEC))[BAND]
    first, last = [], []
    for lv in (-12.0, -9.0, -6.0, -3.0, 0.0):
        law.set_test_level_db(lv)
        lv2 = 10 ** (lv / 10)
        H = plant(lv)
        errs = []
        for _ in range(4):
            Syy = np.einsum('frd,fde,fse->frs', H, out * lv2, H.conj())
            e = 10 * np.log10(np.real(np.einsum('fii->fi', Syy))[BAND] / lv2 / asd_spec)
            errs.append(np.sqrt(np.mean(e ** 2)))
            out = law.control(H, None, 1, 1, Syy / lv2, out)   # a full fresh average each call
        first.append(errs[0])
        last.append(errs[-1])
    return np.array(first), np.array(last)


def test_frf_update_follows_the_level():
    f0, l0 = ramp(0)
    f1, l1 = ramp(1)
    print('no update  first', np.round(f0, 2), 'last', np.round(l0, 2))
    print('FRF update first', np.round(f1, 2), 'last', np.round(l1, 2))
    # at 0 dB, the end of the level: the updated FRF does better
    assert l1[-1] < l0[-1]
    assert l1[-1] < 1.0


def test_lines_without_target_get_zero_drive():
    H = plant(0.0)
    S = asd_drive_fast(H, np.repeat(ASD[:, None], N_C, 1))
    assert np.all(S[~BAND] == 0)
    assert np.all(np.real(np.einsum('fii->fi', S[BAND])) > 0)
