# Third-party notices

Runtime dependencies are installed separately, not vendored:

- NumPy, SciPy, Matplotlib - BSD-3-Clause.
- CasADi (optional, `.[opt]`) - LGPL-3.0; IPOPT is distributed under the EPL-1.0.

Two open-source projects informed the repository structure and the animation approach; no source
code was copied:

- SkywalkerX8_GNC, https://github.com/davidvanwyk/SkywalkerX8_GNC (BSD-3-Clause) - guidance and replay/animation layout reference. The airframe
  glyph used in the 3D figures follows its capsule layout and is re-implemented here.
- OpenFlight, https://github.com/running-mars/OpenFlight (MIT) - repository and packaging structure reference.

The `assets/model/DR-Tailsitter.stl` mesh is supplied by the repository author.
