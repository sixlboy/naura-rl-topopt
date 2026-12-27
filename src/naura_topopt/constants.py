"""Physical constants, units and global status markers.

All physical quantities in this package use SI units unless a name explicitly
says otherwise (e.g. ``temperature_celsius``).  Temperature *differences* in K
and degC are numerically identical; absolute temperatures use Kelvin.
"""
from __future__ import annotations

# --- provenance / status markers -------------------------------------------
DEMO = "DEMO / NOT OFFICIAL"
OFFICIAL_SCORING_UNVERIFIED = "OFFICIAL_SCORING_UNVERIFIED"
BLOCKED = "BLOCKED"
PARTIAL = "PARTIAL"
PASS = "PASS"
FAIL = "FAIL"

DATA_VALIDITY_DEMO = "demo_fast_solver"
DATA_VALIDITY_COMSOL = "comsol_verified"
DATA_VALIDITY_INVALID = "invalid"

# --- SI unit registry (name -> SI unit string) -----------------------------
UNITS = {
    "length": "m",
    "temperature": "K",
    "temperature_difference": "K",
    "heat_flux": "W/m^2",
    "volumetric_heat": "W/m^3",
    "conductivity": "W/(m*K)",
    "convection_coefficient": "W/(m^2*K)",
    "stress": "Pa",
    "displacement": "m",
    "volume": "m^3",
    "time": "s",
}

# default demo material: aluminium-like (documented as ENGINEERING_ASSUMPTION)
K_SOLID = 180.0          # W/(m*K)
K_VOID = 0.2             # W/(m*K)  (residual 0-order material)
RHO_MIN = 1.0e-3         # minimum relative density
T_REF = 293.15           # K, thermal expansion reference
