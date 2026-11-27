"""Phase-field operators, instantaneous spiral detection and spatiotemporally continuous spiral patterns."""

from .field import edge_field, Boundary, annular
from .instantaneous import region_centres, centre_radii, footprints, detect_scan
from .phase_field import compute_phase_gradient, normalize_vector_field
from .continuous import components_3d, detect_continuous

__all__ = ["edge_field", "Boundary", "annular", "region_centres", "centre_radii", "footprints", "detect_scan",
           "compute_phase_gradient", "normalize_vector_field",
           "components_3d", "detect_continuous"]
