"""Request and response shapes (they also build the interactive docs at /docs)."""
from typing import Literal, Optional

from pydantic import BaseModel, Field

FieldName = Literal["pressure", "temperature", "density", "velocity", "mach"]
ModelName = Literal["2d", "3d"]


class PredictRequest(BaseModel):
    blade_id: int = Field(..., description="An example blade id from GET /v1/blades (to send your own blade, use /v1/predict/upload).",
                          examples=[394])
    inlet_angle_deg: float = Field(..., gt=-90, lt=90, description="Inlet flow angle in degrees.", examples=[36.7])
    exit_pressure_pa: float = Field(..., gt=0, description="Exit static pressure in Pa.", examples=[144057])
    model: ModelName = Field("3d", description="'2d' = mid-height slice (256 x 64, ~5 ms on GPU); "
                                               "'3d' = whole blade, 32 heights wall to wall (32 x 256 x 64, ~50-70 ms on GPU).")
    return_maps: bool = Field(False, description="Include the flow maps as nested lists (large). For full maps prefer /v1/predict/npz.")
    fields: Optional[list[FieldName]] = Field(None, description="Which maps to return (default: all five).")
    heights: Optional[list[int]] = Field(None, description="3D only: which height layers to return, 0 (bottom wall) to 31 (top wall).")


class BatchItem(BaseModel):
    blade_id: int
    inlet_angle_deg: float = Field(..., gt=-90, lt=90)
    exit_pressure_pa: float = Field(..., gt=0)


class BatchRequest(BaseModel):
    items: list[BatchItem] = Field(..., min_length=1)
    model: ModelName = "2d"


class FieldSummary(BaseModel):
    unit: str
    min: float
    max: float
    mean: float


class PredictResponse(BaseModel):
    model: ModelName
    blade: str
    inputs: dict[str, float] = Field(..., description="The 10 numbers the models used (shape numbers measured from the blade grid).")
    performance: dict[str, float] = Field(..., description="pressure_loss, outlet_flow_angle_deg, outlet_mach_number, shock_position, shock_strength.")
    warnings: list[str] = Field(..., description="When to be careful with this prediction. Empty = inputs inside what the models learned.")
    inference_ms: float = Field(..., description="Network time for the flow maps (excludes request handling).")
    map_shape: list[int]
    map_summary: dict[str, FieldSummary]
    maps: Optional[dict[str, list]] = None


class BatchResult(BaseModel):
    blade_id: int
    performance: Optional[dict[str, float]] = None
    mach_max: Optional[float] = None
    warnings: list[str] = []
    error: Optional[str] = None


class BatchResponse(BaseModel):
    model: ModelName
    results: list[BatchResult]
    total_ms: float
