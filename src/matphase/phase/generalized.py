"""Generalized phase by a spatially smoothed catch-up correction of the Hilbert phase.

The Hilbert phase of a narrow-band signal briefly runs backwards where the instantaneous frequency turns negative.
Following the generalized-phase idea, each vertex's unwrapped Hilbert phase is replaced by a monotonic version that
holds its record high and joins successive record highs with a PCHIP curve ("catch-up"). The correction (catch-up
minus unwrapped Hilbert phase) is then smoothed over space with a Gaussian of width ``sigma`` grid points, and the
smoothed correction is added back to the Hilbert phase:

    phase = wrap(hilbert + G_sigma * (catchup(unwrap(hilbert)) - unwrap(hilbert)))

The manuscript uses sigma = 4.25 grid points (2-mm grid) and no temporal oversampling.
"""
import numpy as np
from scipy import signal, ndimage
from scipy.interpolate import PchipInterpolator


def wrap(value):
    """Wrap angles to [-pi, pi)."""
    return (value + np.pi) % (2 * np.pi) - np.pi


def catchup(raw):
    """PCHIP through increasing record-high anchors; nonnegative linear tail.

    An excursion is not considered complete merely because frequency turns positive: it must catch the previous
    retained phase level. Returns the monotonic continuous phase and the mask of samples that are not anchors.
    """
    unwrapped = np.unwrap(raw)
    running = np.maximum.accumulate(unwrapped)
    keep = np.r_[True, np.diff(running) > 1e-12]
    positions = np.flatnonzero(keep)
    if len(positions) < 2:
        return np.full(raw.shape, unwrapped[0]), ~keep
    values = unwrapped[positions]
    interpolator = PchipInterpolator(positions, values, extrapolate=False)
    t = np.arange(len(raw))
    out = interpolator(t)
    tail = t > positions[-1]
    slope = max(0., float(interpolator.derivative()(positions[-1])))
    out[tail] = values[-1] + slope * (t[tail] - positions[-1])
    if np.min(np.diff(out)) < -1e-9:
        raise AssertionError('Monotonic anchor interpolation failed')
    return out, ~keep


def lifted_catchup(cube, factor=1):
    """Catch-up displacement (continuous minus unwrapped Hilbert phase) for every finite, nonconstant trace.

    cube: (rows, columns, frames) band-passed signal. With factor > 1 the traces are Fourier-interpolated before the
    Hilbert transform and the result is read back at the original samples (the manuscript uses factor 1).
    Returns (displacement, catch-up phase), both with the shape of ``cube``.
    """
    traces = cube.reshape(-1, cube.shape[-1])
    length = traces.shape[-1]
    valid = np.flatnonzero(np.isfinite(traces).all(axis=1) & ~np.all(traces == traces[:, :1], axis=1))
    displacement = np.full(traces.shape, np.nan, np.float64)
    phase = np.full(traces.shape, np.nan, np.float32)
    for start in range(0, len(valid), 256):
        positions = valid[start:start + 256]
        original = traces[positions].astype(float)
        x = signal.resample(original, length * factor, axis=-1) if factor > 1 else original
        if factor > 1 and not np.allclose(x[:, ::factor], original, atol=1e-10, rtol=1e-10):
            raise AssertionError('Fourier interpolation changed measured samples')
        raw = np.angle(signal.hilbert(x, axis=-1))
        for i, index in enumerate(positions):
            continuous, _ = catchup(raw[i])
            unwrapped = np.unwrap(raw[i])
            delta = continuous - unwrapped
            displacement[index] = delta[::factor]
            phase[index] = wrap(continuous[::factor]).astype(np.float32)
    return displacement.reshape(cube.shape), phase.reshape(cube.shape)


def smooth_displacement(delta, sigma):
    """Normalized Gaussian smoothing over the two spatial axes on the finite support of ``delta``."""
    valid = np.isfinite(delta)
    kernel = (sigma, sigma) + (0.,) * (delta.ndim - 2)
    numerator = ndimage.gaussian_filter(np.where(valid, delta, 0.), kernel, mode='constant', cval=0., truncate=3.)
    denominator = ndimage.gaussian_filter(valid.astype(float), kernel, mode='constant', cval=0., truncate=3.)
    result = np.full(delta.shape, np.nan, float)
    np.divide(numerator, denominator, out=result, where=valid & (denominator > 0))
    return result


def lifted_phase(hilbert, delta, sigma):
    """Hilbert phase plus the spatially smoothed catch-up displacement, wrapped (float32)."""
    return wrap(hilbert.astype(float) + smooth_displacement(delta, sigma)).astype(np.float32)


def generalized_phase(cube, sampling_rate, sigma=4.25):
    """Hilbert phase and generalized phase of a band-passed cube (rows, columns, frames).

    The Hilbert phase is computed trace by trace with ``HilbertPhaseExtractor`` (float32 output), as in the
    original pipeline. Returns (hilbert_phase, generalized_phase), both float32 with NaN outside the cortex.
    """
    from matphase.preprocess.temporal import HilbertPhaseExtractor
    traces = cube.reshape(-1, cube.shape[-1])
    hilbert = HilbertPhaseExtractor(show_progress=False, output_dtype='float32').extract(
        traces, sampling_rate).phase.reshape(cube.shape)
    delta, _ = lifted_catchup(cube, 1)
    return hilbert, lifted_phase(hilbert, delta, sigma)
