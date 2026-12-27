"""Phase 9 — official 3-D electro-thermal-radiative base model.

This package is **independent** of the phase-1..8 DEMO model (``model_v4``).
Nothing here imports the 2-D solver, and nothing in the 2-D solver imports
this package: ``v4`` stays frozen as a standalone DEMO reference.

Scope of the model (all from the verified official statement, see
``research/official_problem/official_transcription.md``):

* geometry      solid tungsten cylinder, D = 5 mm, H = 15 mm, 0.1 mm resolution
* electric      DC 100 V between two end electrodes, sigma(T)
* thermal       conduction + surface radiation, no convection (official says
                explicitly to ignore gas convection)
* radiation     two spectral bands (eps = 0.35 below 3 um, 0.15 above),
                self-occlusion via ray-traced view factors
* evaporation   gamma_e = A exp(-B/T), used for mass loss / life ONLY, never
                fed back into the energy equation (official says to ignore the
                temperature change caused by continuous evaporation)

Every number produced here is ``DEMO / NOT OFFICIAL`` until the official
answers listed in :mod:`naura_topopt.official3d.spec` are obtained.
"""
from __future__ import annotations

__all__ = ["spec", "materials", "voxel", "electric", "radiation", "thermal",
           "coupled", "evaporate", "verify", "evaluate", "export3d"]
