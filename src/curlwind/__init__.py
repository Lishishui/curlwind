"""curlwind: Topological loop-closure relative-winding constraint generator."""

__version__ = "0.4.0"

from .detector import (
    CrossingVolume,
    build_sheet_score,
    estimate_local_period,
    extract_ray_crossings,
)
from .export_villa import (
    ARTIFACT_TYPE,
    FORMAT_VERSION,
    export_vc3d_point_collections,
    export_winding_inference_crossings,
    validate_vc3d_point_collections,
    verify_winding_inference_store,
)
from .io_s3 import (
    estimate_umbilicus_from_pyramid,
    load_transformed_umbilicus,
    transform_umbilicus_points,
)
from .polar import PolarSlab, estimate_local_slopes, resample_to_polar
from .streaming import extract_streaming
from .topology import (
    CertifiedRay,
    SameWindingTrack,
    TopologyResult,
    build_same_winding_pairs,
    certify_and_split_rays,
    compute_burgers_field,
    extract_same_winding_tracks,
    match_adjacent_rays,
    run_curlwind,
)
from .winding_fit import fit_winding_field, evaluate_winding_field

__all__ = [
    "__version__",
    "ARTIFACT_TYPE",
    "FORMAT_VERSION",
    "PolarSlab",
    "CrossingVolume",
    "CertifiedRay",
    "SameWindingTrack",
    "TopologyResult",
    "resample_to_polar",
    "estimate_local_slopes",
    "build_sheet_score",
    "estimate_local_period",
    "extract_ray_crossings",
    "match_adjacent_rays",
    "compute_burgers_field",
    "certify_and_split_rays",
    "build_same_winding_pairs",
    "extract_same_winding_tracks",
    "run_curlwind",
    "extract_streaming",
    "export_winding_inference_crossings",
    "verify_winding_inference_store",
    "validate_vc3d_point_collections",
    "export_vc3d_point_collections",
    "fit_winding_field",
    "evaluate_winding_field",
    "load_transformed_umbilicus",
    "transform_umbilicus_points",
    "estimate_umbilicus_from_pyramid",
]
