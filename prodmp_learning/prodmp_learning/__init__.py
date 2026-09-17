"""prodmp_learning -- Probabilistic Dynamic Movement Primitives learned from demonstrations.

Built from scratch against three sources, and only these three:

* Ijspeert, Nakanishi, Hoffmann, Pastor, Schaal, "Dynamical Movement Primitives:
  Learning Attractor Models for Motor Behaviors", Neural Computation 25(2), 2013
  -- the DMP transformation system and canonical (phase) system.
* Li, Jin, Volpp, Otto, Lioutikov, Neumann, "ProDMPs: A Unified Perspective on
  Dynamic and Probabilistic Movement Primitives", IEEE RA-L 2023
  (arXiv:2210.01531) -- the closed-form solution of the DMP ODE (Eqs. 4-11), the
  boundary-condition solution (Eqs. 12-15), and the trajectory distribution
  (Eqs. 16-17).
* Cai, Liu, "A Probabilistic Dynamic Movement Primitives Framework on Human Hand
  Motion Prediction for an Object Transfer Scenario", IFAC-PapersOnLine 56(2),
  2023, Sec. 2.2 only -- rotation-based global spatial scaling of the forcing
  term (Eqs. 4-7, after Koutras and Doulgeri 2020).

Anything the implementation needs that these sources do not specify is marked as
an addition in its docstring and validated separately, not presented as coming
from the papers.

Design decisions taken before any code was written:

* Orientation is represented as rotation vectors relative to a reference
  orientation and treated as three more degrees of freedom of the same model,
  on the same clock and in the same covariance as position.
* The covariance is joint across degrees of freedom (no per-axis independence).
* Cai and Liu Eq. (7) is implemented exactly as written, including R = -I at
  theta = pi (which is a reflection, not a rotation).
* Time alignment is built two ways -- plain duration normalisation and Dynamic
  Time Warping (one warping path per demonstration, applied to every degree of
  freedom together) -- behind a config switch, and compared before one is kept.
  Without DTW, differences in *timing* between demonstrations remain baked into
  the learned trajectory distribution alongside differences in *shape*.
* Weight fitting from demonstrations is likewise built two ways -- a
  forcing-term route (classical DMP: differentiate position twice, fit basis
  weights to the reconstructed push) and a position route (ProDMP closed form:
  fit weights so the reconstructed position matches the recorded position
  directly, with no differentiation) -- behind a config switch, and compared
  before one is kept.

The package prodmp_processing is left unchanged; this package is built beside it.
"""
