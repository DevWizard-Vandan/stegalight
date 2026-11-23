"""Remediation-only optical basis; the verified Phase 1 modem is unchanged."""

from functools import lru_cache

import numpy as np
from scipy import fft
from scipy.optimize import linear_sum_assignment

from core_crypto_ecc.optical_dsss import OpticalBasis

NEURAL_SYNC_FREQUENCIES = ((16, 6), (-7, 17))


@lru_cache(maxsize=1)
def neural_optical_basis() -> OpticalBasis:
    """Seeded orthogonal data/pilot in modes 13..19.5 (13.13..19.69px).

    Tone-reservation frequencies remain in the strict (6,20) pixel band.
    Disjoint conjugate supports guarantee exact carrier orthogonality.
    UI-axis interference is suppressed at readout via GCC-PHAT whitening;
    the noise reference mask excludes UI-axis bins from the energy ratio.
    """
    n = 256
    frequency = fft.fftfreq(n) * n
    yy, xx = np.meshgrid(frequency, frequency, indexing="ij")
    radius = np.hypot(xx, yy)
    band = (radius > n / 20) & (radius < n / 6)
    data_band = (radius >= 13) & (radius <= 19.5)
    half = (yy > 0) | ((yy == 0) & (xx > 0))
    sync_points = {(ky, kx) for kx, ky in NEURAL_SYNC_FREQUENCIES}
    # Keep all data_band half-plane bins except sync points for pilot/carrier
    # allocation. UI-axis bins are suppressed at readout time via GCC-PHAT
    # whitening rather than excluded from the basis (which would leave too few
    # bins for 128-carrier allocation in this 342-bin annulus).
    points = np.array([(int(y), int(x)) for y, x in zip(yy[data_band & half], xx[data_band & half])
                       if (int(y), int(x)) not in sync_points])
    rng = np.random.default_rng(42)
    rng.shuffle(points)

    def pattern(selected: np.ndarray) -> np.ndarray:
        spectrum = np.zeros((n, n), dtype=np.complex64)
        values = np.exp(1j * rng.uniform(0, 2 * np.pi, len(selected)))
        y, x = selected.T
        spectrum[y % n, x % n] = values
        spectrum[-y % n, -x % n] = values.conj()
        result = fft.ifft2(spectrum).real.astype(np.float32)
        return result / np.sqrt(np.mean(result ** 2))

    # Keep the existing data carrier assignments while choosing 48 of the
    # former 64 pilot pairs with balanced angular/radial coverage.
    candidate_pilot = points[:64]
    target_angle = np.repeat((np.arange(8)+.5)*np.pi/8, 6)
    target_radius = np.tile(np.linspace(13.25, 19.25, 6), 8)
    angles = np.arctan2(candidate_pilot[:, 0], candidate_pilot[:, 1])
    radii = np.hypot(candidate_pilot[:, 0], candidate_pilot[:, 1])
    cost = (2*np.sin((target_angle[:, None]-angles[None])/2))**2 + ((target_radius[:, None]-radii[None])/6.5)**2
    _, chosen = linear_sum_assignment(cost)
    chosen = np.sort(chosen)
    pilot_points = candidate_pilot[chosen]
    available = points[80:]
    per_bit = max(1, len(available) // 128)
    carriers = np.stack([pattern(available[i * per_bit:(i + 1) * per_bit]) for i in range(128)])
    # Reuse phases from the old pilot where possible; carriers stay identical.
    phases = np.exp(1j*rng.uniform(0, 2*np.pi, 64))[chosen]
    spectrum = np.zeros((n, n), dtype=np.complex64)
    py, px = pilot_points.T
    spectrum[py % n, px % n] = phases
    spectrum[-py % n, -px % n] = phases.conj()
    pilot = fft.ifft2(spectrum).real.astype(np.float32)
    pilot /= np.sqrt(np.mean(pilot**2))
    y, x = np.indices((n, n))
    sync = sum(np.cos(2 * np.pi * (kx * x + ky * y) / n) for kx, ky in NEURAL_SYNC_FREQUENCIES).astype(np.float32)
    occupied = (np.abs(fft.fft2(carriers)).max(0) > 1) | (np.abs(fft.fft2(pilot)) > 1)
    # Every unoccupied annular bin is reserved for the energy-ratio noise
    # reference. Tone reservation may not fill these bins with encoder energy.
    # UI-axis exclusion is applied dynamically in decoder in_band_energy_ratio.
    noise_mask = data_band & ~occupied
    for array in (carriers, pilot, sync, band, noise_mask):
        array.setflags(write=False)
    return OpticalBasis(carriers, pilot, sync, band, noise_mask)
