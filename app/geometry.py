"""Measure a blade's 7 shape numbers from its grid (same method as the dataset's model table).

The blade surface is where the wall mask is 1, on grid lines j = 31 and 32 (the two sides of the blade).
"""
import numpy as np


class BladeError(ValueError):
    """The blade grid or maps are not in the expected format."""


def blade_columns(wall):
    """First and last grid column (i) of the blade surface in the wall mask (256, 64)."""
    cols = np.where((wall > 0.5).any(axis=1))[0]
    if cols.size < 3:
        raise BladeError("the wall mask marks no blade surface (expected 1 on grid lines 31 and 32 along the blade)")
    return int(cols.min()), int(cols.max())


def _angle(points):
    """Direction of a short polyline, degrees from the z axis (fit y = a z + b)."""
    a = np.polyfit(points[:, 0], points[:, 1], 1)[0]
    return float(np.degrees(np.arctan(a)))


def measure(coords_yz, wall):
    y, z = coords_yz
    le, te = blade_columns(wall)
    side_a = np.stack([z[le:te + 1, 31], y[le:te + 1, 31]], 1)
    side_b = np.stack([z[le:te + 1, 32], y[le:te + 1, 32]], 1)
    camber = (side_a + side_b) / 2
    thickness = np.linalg.norm(side_a - side_b, axis=1)

    p_le, p_te = camber[0], camber[-1]
    chord_vec = p_te - p_le
    chord = float(np.linalg.norm(chord_vec))
    if not chord > 0:
        raise BladeError("the blade has zero length (front and back edge are the same point)")
    unit = chord_vec / chord
    normal = np.array([-unit[1], unit[0]])
    along = (camber - p_le) @ unit / chord          # 0 at front edge, 1 at back edge
    camber_height = (camber - p_le) @ normal / chord

    n = max(3, len(camber) // 10)                    # first/last 10% of the blade
    inlet_angle, outlet_angle = _angle(camber[:n]), _angle(camber[-n:])
    k = int(thickness.argmax())
    pitch = float(np.median(y[:, 63] - y[:, 0]))
    return {
        "chord": chord,
        "stagger_deg": float(np.degrees(np.arctan2(chord_vec[1], chord_vec[0]))),
        "max_thickness": float(thickness.max() / chord),
        "max_thickness_pos": float(along[k]),
        "max_camber": float(np.abs(camber_height).max()),
        "max_camber_pos": float(along[np.abs(camber_height).argmax()]),
        "blade_inlet_angle_deg": inlet_angle,
        "blade_outlet_angle_deg": outlet_angle,
        "turning_deg": inlet_angle - outlet_angle,
        "pitch": pitch,
        "solidity": chord / pitch,
        "le_column": le,
        "te_column": te,
    }
