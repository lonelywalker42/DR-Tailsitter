"""Plant-model variants for stress tests: the same physics with one aerodynamic family scaled."""
import copy
from dataclasses import replace

import numpy as np

FAMILIES = ('CL', 'Cm', 'Cm_delta')


def scale_aerodynamics(physics, family, factor):
    """Copy of physics with the CL or Cm fit amplitudes, or the elevator moment table, scaled by factor.

    Scaling the amplitude of each fitted harmonic keeps its roots; only the plant changes, so a policy
    built on the original physics stays frozen.
    """
    if family not in FAMILIES:
        raise ValueError(f'unknown aerodynamic family {family!r}; choose from {FAMILIES}')
    alt = copy.copy(physics)
    aero = physics.aero
    if family in ('CL', 'Cm'):
        name = 'cLfit' if family == 'CL' else 'cmfit'
        arr = np.array(getattr(aero, name)).copy()
        if arr.ndim == 1:
            arr = arr.reshape(-1, 3)
        arr[:, 0] *= factor
        alt.aero = replace(aero, **{name: arr})
    else:
        alt.aero = replace(aero, dcm=np.array(aero.dcm)*factor)
    return alt
