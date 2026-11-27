"""MatPhase: phase-field spiral detection for cortical fMRI.

Subpackages
-----------
io          CIFTI, flat-surface and parcellation readers
preprocess  flat-grid interpolation, temporal band-pass and Hilbert phase, spatial difference-of-Gaussians filter
phase       generalized phase by spatially smoothed catch-up correction of the Hilbert phase
detect      phase-field operators and instantaneous (frame-wise) spiral detection
"""

__version__ = "1.0.0"

__all__ = ["__version__"]
