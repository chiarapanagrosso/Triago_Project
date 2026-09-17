# QP controller and collision-CBF constructor: implemented mathematical formulation

> **Archived, pre-consolidation.** This document was written against the
> diagnostic, dual-velocity-source architecture (`qp_joint_velocity_source`
> / `cbf_velocity_source`, the `joint_state` / `position_derivative` /
> `qp_command` / `qp_selected` providers described in Section 2 and
> Section 15). Production has since been consolidated onto a single
> velocity source: the QP reads raw `/joint_states`, republishes the exact
> vector it used, and the CBF's only subscription is to that republished
> vector. The task-space, CLF, joint-limit, and collision-constraint algebra
> elsewhere in this document (given a velocity estimate $v_s$) still
> reflects the production implementation; the velocity-*source* discussion
> does not. Kept here for historical reference alongside the rest of
> `test/diagnostic/`.

## 1. Purpose and fidelity boundary

This document reconstructs the mathematics implemented by:

- `triago_qp_controller/src/qp_controller_diagnostic.cpp`;
- `triago_cbf_constructor/src/cbf_optimizer.cpp`, specifically the
  `solveHyperplane()` path run by `test1_cbf`;
- `triago_qp_controller/config/qp_controller_sim.yaml`; and
- `triago_qp_controller/launch/simulation.launch.py`.

It describes the equations that the code actually sends to CasADi/OSQP and the
equations used to construct the collision constraints. Where comments and code
differ, the code is authoritative. Implementation approximations, inactive code,
and interface assumptions are called out explicitly.

The diagnostic controller is currently retained as source only: it has no CMake
target and the standard launch starts `qp_controller_node`. Its optimization
formulation is nevertheless the reference used here. The production controller
contains the relevant state-estimation and QP behavior, while the diagnostic
source adds cycle-aligned telemetry.

The active collision method is **not** the sampled WLS method and is **not** the
KS soft-min method. `test1_cbf` constructs the node with `dt = 0.005 s` and
`N = 800`, but the timer calls `solveHyperplane()`. Consequently, `N` and the
reachable-set sampling radius do not affect the active collision constraints.

## 2. System-level signal path

At a high level, the active loop is

```text
joint state q, qdot ──> collision geometry/FCL ──> Hb, db ──┐
                                                            │
targets, q, selected qdot ─────────────────────────────────> QP ──> u command
                                                            │
                 previous u <───────────────────────────────┘
```

The production launch has two distinct velocity-source selections:

1. `qp_joint_velocity_source` selects the velocity used inside the QP node for
   velocity-dependent kinematics, vision-CBF disturbance compensation, and
   diagnostics.
2. `cbf_velocity_source` selects the velocity used by `cbf_constructor_node` to
   compute the predictive collision margin.

With the current simulation defaults these are different:

| Quantity | Current simulation value | Effect |
|---|---:|---|
| QP velocity source | `position_derivative` | Two-pole, 3 Hz estimate from stamped positions |
| Collision-CBF velocity source | `joint_state` | Raw finite values from `JointState.velocity` |
| Collision-CBF period | 0.005 s | Nominal 200 Hz ROS-time timer |
| QP trigger | each accepted `/joint_states` message | One solve per complete state sample |

Changing only the QP velocity source therefore does **not** change the
velocity-dependent collision-CBF right-hand side. That requires changing
`cbf_velocity_source` independently.

The opt-in diagnostic launch removes that ambiguity. Its single
`diagnostic_velocity_source` selects the QP provider. Before solving, the QP
publishes the exact selected vector, underlying source code, joint-state
sequence, and source timestamp. The diagnostic CBF consumes that vector through
its `qp_selected` provider, so

$$
v_s^{\mathrm{CBF}}=v_s^{\mathrm{QP}}.
$$

CBF telemetry records both vectors, their difference, freshness, sequence, and
age. A nonzero mismatch is therefore observable rather than being hidden by two
independent estimator instances.

## 3. Notation and joint ordering

Let

- $n$ be the number of controlled joints, normally $n=21$;
- $q\in\mathbb{R}^n$ be the controlled-joint configuration;
- $v\in\mathbb{R}^n$ be the selected joint-velocity estimate;
- $u\in\mathbb{R}^n$ be the QP joint-velocity command;
- $u^-$ be the previously published QP command; and
- $J$ denote geometric Jacobians in Pinocchio's linear-then-angular ordering.

The QP explicitly orders its variables as

$$
u = \begin{bmatrix}u_H & u_L & u_R\end{bmatrix}^{\!T},
$$

where each block normally contains seven head, left-arm, and right-arm joints.

The CBF constructor instead extracts controlled joint pairs $(q_i,v_i)$, sorts
them by the Pinocchio configuration index, removes duplicates, and publishes its
columns in that sorted order. The message contains no joint names. Correctness
therefore assumes that this sorted order is identical to the QP order. If the
published dimension is smaller than the QP dimension, the QP assumes that the
missing leading block is the head and prepends zero head columns.

This ordering contract is implicit and should be verified whenever the URDF or
controlled chains change.

### 3.1 Full mathematical structure of the implemented controller

This section collects the complete optimization problem in one place. Later
sections derive every term and explain how it is evaluated in the code.

For the normal robot configuration, $n=21$. Define the decision vector

$$
z =
\begin{bmatrix}
u^T &
\delta_p^L & \delta_R^L &
\delta_p^R & \delta_R^R &
\delta_{\mathrm{vis}}^L & \delta_{\mathrm{vis}}^R &
\delta_p^H & \delta_R^H
\end{bmatrix}^{T}
\in\mathbb{R}^{n+8}.
$$

The QP solved at control cycle $k$ is

$$
\begin{aligned}
\underset{u,\,\delta}{\operatorname{minimize}}\quad
\mathcal J(u,\delta)
={}&\frac{5}{2}u^Tu
+\frac{1}{2}\lVert u-u_{\mathrm{post}}\rVert_2^2
+\frac{20}{2}\lVert u-u^-\rVert_2^2\\
&+\frac{10000}{2}\left[(\delta_p^L)^2+(\delta_p^R)^2\right]
+\frac{5000}{2}\left[(\delta_R^L)^2+(\delta_R^R)^2\right]\\
&+\frac{100}{2}\left[(\delta_{\mathrm{vis}}^L)^2
+(\delta_{\mathrm{vis}}^R)^2\right]
+\frac{10000}{2}(\delta_p^H)^2
+\frac{5000}{2}(\delta_R^H)^2
\end{aligned}
$$

subject to the hard geometric collision constraints

$$
H_{b,j}(q_k,v_{s,k})u\le d_{b,j}(q_k,v_{s,k}),
\qquad j=1,\ldots,m_k,
$$

the four soft hand-pose CLFs

$$
\bar e_{t,k}^{T}\left(J_{t,k}u-v^d_{t,k}\right)
-\delta_t+\gamma_t\!\left(V_{t,k}\right)\le0,
\qquad
t\in\{p_L,R_L,p_R,R_R\},
$$

$$
V_{t,k}=\frac12\bar e_{t,k}^{T}\bar e_{t,k},
\qquad
\bar e_{t,k,i}=\varepsilon_e
\tanh\!\left(\frac{e_{t,k,i}}{\varepsilon_e}\right),
\qquad \varepsilon_e=0.05,
$$

the two soft vision CBFs

$$
-A_{\mathrm{vis},a}(q_k)u
+b_{\mathrm{vis},a}(q_k,v_k)
-\delta_{\mathrm{vis}}^a\le0,
\qquad a\in\{L,R\},
$$

the $n$ hard joint-limit CBFs

$$
-\left(q_i^+-2q_{i,k}+q_i^-\right)u_i
-0.5\left(q_i^+-q_{i,k}\right)
       \left(q_{i,k}-q_i^-\right)\le0,
\qquad i=1,\ldots,n,
$$

the two soft, conditionally activated head-target CLFs

$$
a_H\left[
(e_{H,r})^TJ_{H,r}u
+\gamma_{H,r}\!\left(\frac12e_{H,r}^Te_{H,r}\right)
\right]-\delta_r^H\le0,
\qquad r\in\{p,R\},
$$

and the variable bounds

$$
-\bar v_i\le u_i\le\bar v_i,
\qquad
\delta_t\ge0,
\qquad
\delta_{\mathrm{vis}}^a\ge0,
\qquad
\delta_r^H\ge0.
$$

The CLF rate function is selected at solver construction:

$$
\gamma_t(V)=
\begin{cases}
k_tV, & \texttt{clf\_gamma\_type=constant},\\
k_{1,t}\arctan(k_{2,t}V),
& \texttt{clf\_gamma\_type=atan}.
\end{cases}
$$

The currently active collision constructor produces each hard row from an FCL
distance $D_j$, its controlled-coordinate gradient $g_j$, and the constructor's
selected velocity $v_s$:

$$
\begin{aligned}
n_j & = \frac{p_{2,j}-p_{1,j}}
               {\lVert p_{2,j}-p_{1,j}\rVert_2},\\
g_j & = \mathcal S_v
      \left(J_{p_2,j}-J_{p_1,j}\right)^Tn_j,\\
a_j & = \max\!\left(0,-g_j^Tv_s\right),\\
m_j & = m_0+k_ba_j,\\
H_{b,j} & = -g_j^T,\\
d_{b,j} & = \alpha\left(D_j-m_j\right).
\end{aligned}
$$

Therefore, the complete collision condition seen by the QP is

$$
\boxed{
g_j^Tu\ge
-\alpha(D_j-m_0)
+\alpha k_b\max\!\left(0,-g_j^Tv_s\right)
}
$$

with the current launch values

$$
\alpha=0.5\ \mathrm{s}^{-1},
\qquad
m_0=0.03\ \mathrm{m},
\qquad
k_b=0.5\ \mathrm{s},
\qquad
D_{\mathrm{detect}}=0.20\ \mathrm{m}.
$$

Here $\mathcal S_v$ extracts and orders the controlled Pinocchio velocity
coordinates. The current manipulability gain is zero, so
$u_{\mathrm{post}}=0$. Collision rows and joint-limit rows are hard; all target
CLFs and vision rows are relaxed by penalized nonnegative slacks.

## 4. State and velocity preprocessing in the diagnostic QP

### 4.1 Accepted position sample

For every `/joint_states` message the QP builds a candidate $q_k$. It accepts
the cycle only if every controlled joint has a finite position. A one-coordinate
joint is copied directly. A two-coordinate continuous representation is filled as
$[\cos(q),\sin(q)]$.

There is no state prediction of the form

$$
q_{k+1}=q_k+T u_k
$$

inside the QP. The optimization is a continuous-time, instantaneous
velocity-level QP evaluated at the measured $q_k$. The previous command enters
only through the objective and, optionally, as a velocity estimate.

### 4.2 Raw message velocity

The message velocity is valid only if all controlled entries are finite and

$$
|v^{\mathrm{msg}}_i|\le s_v\,\bar v_i,
$$

where $s_v=1.5$ by default and $\bar v_i$ is the URDF velocity limit.

### 4.3 Causal position-derived velocity

For a valid source timestamp interval $\Delta t_k$, the raw finite-difference
estimate is

$$
r_{i,k}=\operatorname{clip}\!\left(
\frac{q_{i,k}-q_{i,k-1}}{\Delta t_k},-\bar v_i,\bar v_i\right).
$$

The estimator uses two cascaded first-order low-pass stages with

$$
\beta_k=1-\exp(-2\pi f_c\Delta t_k),
\qquad f_c=3\ \mathrm{Hz},
$$

$$
s_{i,k}=s_{i,k-1}+\beta_k(r_{i,k}-s_{i,k-1}),
$$

$$
v^{\mathrm{pos}}_{i,k}=v^{\mathrm{pos}}_{i,k-1}
 +\beta_k(s_{i,k}-v^{\mathrm{pos}}_{i,k-1}).
$$

If $\Delta t_k\le10^{-6}$ s or $\Delta t_k>0.1$ s, both filter states are
reset to zero for that cycle.

### 4.4 Selected QP velocity

The configured provider gives

$$
v_k=\begin{cases}
u^-_k, & \texttt{qp\_command},\\
v^{\mathrm{pos}}_k, & \texttt{position\_derivative and valid},\\
v^{\mathrm{msg}}_k, & \texttt{joint\_state and valid},\\
v^{\mathrm{pos}}_k, & \texttt{joint\_state invalid but derivative valid},\\
0, & \text{otherwise}.
\end{cases}
$$

The configured componentwise uncertainty used by the vision CBF is
$\epsilon_v=0.03$ rad/s for message velocity and $0.10$ rad/s for the
position estimate. It is set to zero for the previous-command provider.

## 5. QP decision vector

The optimization variable is

$$
z=\begin{bmatrix}
u\\
\delta^L_p\\
\delta^L_R\\
\delta^R_p\\
\delta^R_R\\
\delta^L_{\mathrm{vis}}\\
\delta^R_{\mathrm{vis}}\\
\delta^H_p\\
\delta^H_R
\end{bmatrix}\in\mathbb{R}^{n+8}.
$$

All eight slacks have lower bound zero and no finite upper bound. Collision CBFs
and joint-limit CBFs have **no slack**. Hand tracking, head tracking, and vision
constraints are soft.

For the normal 21-joint model, the QP has 29 decision variables.

## 6. QP objective

The implemented objective is

$$
\begin{aligned}
\min_z\quad
&\frac{w_v}{2}u^T W_vu
+\frac{w_p}{2}\|u-u_{\mathrm{post}}\|_2^2
+\frac{w_d}{2}\|u-u^-\|_2^2\\
&+\frac{w_{sp}}{2}\left[(\delta^L_p)^2+(\delta^R_p)^2\right]
+\frac{w_{sR}}{2}\left[(\delta^L_R)^2+(\delta^R_R)^2\right]\\
&+\frac{w_{sv}}{2}\left[(\delta^L_{\mathrm{vis}})^2
+(\delta^R_{\mathrm{vis}})^2\right]
+\frac{w^H_{sp}}{2}(\delta^H_p)^2
+\frac{w^H_{sR}}{2}(\delta^H_R)^2.
\end{aligned}
$$

The hard-coded/default weights are

| Symbol | Value |
|---|---:|
| $w_v$ | 5 |
| $W_v$ | $I_n$ |
| $w_p$ | 1 |
| $w_d$ | 20 |
| $w_{sp}$ | 10000 |
| $w_{sR}$ | 5000 |
| $w_{sv}$ | 100 |
| $w^H_{sp}$ | 10000 from simulation YAML |
| $w^H_{sR}$ | 5000 from simulation YAML |

### 6.1 Posture/manipulability reference

The code computes Yoshikawa measures

$$
w_L=\sqrt{\det(J_LJ_L^T)},\qquad
w_R=\sqrt{\det(J_RJ_R^T)},
$$

and analytical gradients using

$$
\tilde w=\sqrt{\det(JJ^T)+10^{-9}}.
$$

It also forms the damped projector

$$
J^\#=J^T(JJ^T+\lambda_N^2I)^{-1},\qquad
N=I-J^\#J,qquad \lambda_N=0.01,
$$

and

$$
u_{\mathrm{post}}=N k_{\mathrm{manip}}\nabla w.
$$

However, the implemented value is

$$
k_{\mathrm{manip}}=0,
$$

so $u_{\mathrm{post}}=0$. Manipulability is computed and published but does
not influence the QP solution.

### 6.2 Effective unconstrained command

Because $W_v=I$ and $u_{\mathrm{post}}=0$, the velocity part of the
objective is

$$
\frac{26}{2}\|u\|^2-20(u^-)^Tu+\text{constant}.
$$

Without any active task or safety constraint,

$$
u^\star=\frac{20}{26}u^-\approx0.7692u^-.
$$

Thus `weight_damping` is a soft command-continuity term, not an acceleration or
hard slew-rate bound. A changing active set can still cause an instantaneous
command change when the constraint benefit exceeds this quadratic penalty.

For fixed parameters the Hessian is positive definite, so the primal solution is
unique. This does not imply that the mapping from measurements to the solution is
smooth when constraints appear, disappear, reorder, or switch active status.

In the stated variable order, the objective Hessian is

$$
P=\operatorname{diag}\left(
26I_n,10000,5000,10000,5000,100I_2,10000,5000\right).
$$

Its unscaled objective-only spectral condition number is
$10000/26\approx384.6$. Constraint scaling, Jacobian singular values, and
active-row geometry can still dominate the numerical behavior seen by OSQP.

## 7. Geometric collision CBF constraints received by the QP

The QP reserves 80 collision rows and imposes

$$
H_bu\le d_b.
$$

Received rows are copied into the top of an $80\times n$ matrix. Remaining rows
are padded with

$$
H=0,\qquad d=10,
$$

and are therefore vacuous. If more than 80 rows arrive, only the first 80 are
used. Since the constructor sorts candidate pairs by distance, these are normally
the closest valid-gradient pairs.

These constraints are hard: no collision slack appears in the decision vector.

## 8. Hand Cartesian CLFs

### 8.1 Error definitions

For arm $a\in\{L,R\}$, position and orientation errors are

$$
e^a_p=p^a-p^a_d,
$$

$$
e^a_R=\log\!\left(R^a(R^a_d)^T\right)\in\mathbb{R}^3.
$$

Every component is then replaced by

$$
\bar e_i=\varepsilon_e\tanh(e_i/\varepsilon_e),
\qquad \varepsilon_e=0.05.
$$

The QP treats $\bar e$ as the error and approximates its derivative as
$Ju-v_d$. It does not include the derivative of the `tanh` map. Likewise, the
orientation CLF uses the angular Jacobian directly and does not include the
SO(3) log-map Jacobian. The implemented CLF derivative is therefore a local
velocity-level approximation, especially away from small errors.

For each three-component task,

$$
V=\frac12\bar e^T\bar e,
\qquad
\dot V_{\mathrm{impl}}=\bar e^T(Ju-v_d).
$$

With $\varepsilon_e=0.05$, each task satisfies

$$
V\le\frac12(3)(0.05)^2=0.00375.
$$

### 8.2 Rate function

Two implemented choices exist:

$$
\gamma(V)=k_1V
\quad\text{for `constant`,}
$$

$$
\gamma(V)=k_1\arctan(k_2V)
\quad\text{for `atan`.}
$$

The current simulation configuration uses `constant` with

$$
k_p=10,\qquad k_R=10.
$$

The configured but inactive `atan` values are $k_1=5$, $k_2=12$ for both
position and rotation.

### 8.3 Four soft inequalities

For left/right position/orientation tasks, the QP imposes

$$
\bar e^T(Ju-v_d)-\delta+\gamma(V)\le0,
$$

or equivalently

$$
\dot V_{\mathrm{impl}}\le-\gamma(V)+\delta,
\qquad \delta\ge0.
$$

The large slack penalties make tracking important, but hard collision and joint
constraints can always force the optimizer to sacrifice tracking by increasing
these slacks.

## 9. Joint-limit CBFs and velocity bounds

The QP first selects URDF soft limits when valid; otherwise it uses hard limits.
It then shrinks both ends by 0.01 rad:

$$
q_i^- = q_{i,\mathrm{selected}}^-+0.01,
\qquad
q_i^+ = q_{i,\mathrm{selected}}^+-0.01.
$$

For each joint,

$$
h_i(q_i)=(q_i^+-q_i)(q_i-q_i^-),
$$

$$
\dot h_i=(q_i^+-2q_i+q_i^-)u_i.
$$

The hard joint CBF is

$$
-\dot h_i-\alpha_ih_i\le0,
\qquad \alpha_i=0.5,
$$

equivalently

$$
\dot h_i\ge-0.5h_i.
$$

The decision variables also have hard URDF velocity bounds

$$
-\bar v_i\le u_i\le\bar v_i.
$$

## 10. Vision CBFs

These rows are active only when vision is enabled, camera calibration has been
received, and head-target tracking is inactive. The default simulation launch
sets `use_vision=false`, even though the YAML contains `use_vision: true`, because
the launch override takes precedence.

### 10.1 Bearing-space barrier

For hand coordinates $P_c=[x,y,z]^T$ in the optical frame,

$$
\theta_x=\operatorname{atan2}(x,z),\qquad
\theta_y=\operatorname{atan2}(y,z).
$$

Camera calibration and a hard-coded 30-pixel border define the bearing-space
center $(X_c,Y_c)$ and semi-axes $(a,b)$. With $p=4$,

$$
h_{\mathrm{vis}}=1-
\left|\frac{\theta_x-X_c}{a}\right|^4-
\left|\frac{\theta_y-Y_c}{b}\right|^4.
$$

Its gradient is

$$
\frac{\partial h}{\partial\theta_x}
=-\frac{4}{a}|\theta_x-X_c|^3\operatorname{sgn}(\theta_x-X_c),
$$

and analogously for $\theta_y$.

### 10.2 Implemented interaction matrix

The code constructs $L_\theta\in\mathbb{R}^{2\times6}$ such that bearing rate
is produced from the optical-frame twist. Its rows are

$$
L_{\theta_x}=\begin{bmatrix}
-z/\rho_{xz} & 0 & x/\rho_{xz} & xy/\rho_{xz} & -1 & yz/\rho_{xz}
\end{bmatrix},
$$

$$
L_{\theta_y}=\begin{bmatrix}
0 & -z/\rho_{yz} & y/\rho_{yz} & 1 & -xy/\rho_{yz} & -xz/\rho_{yz}
\end{bmatrix},
$$

where $\rho_{xz}=x^2+z^2$ and $\rho_{yz}=y^2+z^2$.

The head contribution is

$$
A_{\mathrm{vis}}=
\frac{\partial h}{\partial\theta}L_\theta J^c_H.
$$

The arm-motion disturbance coefficient is

$$
c=\frac{\partial h}{\partial\theta}L_\theta
\Gamma(P_c)R_{b\rightarrow c}J_a,
$$

with

$$
\Gamma(P_c)=
\begin{bmatrix}-I&-[P_c]_\times\\0&-I\end{bmatrix},
\qquad d_{\mathrm{arm}}=cv_a.
$$

Assuming componentwise velocity error $|\tilde v_i|\le\epsilon_v$, the robust
margin is

$$
m_v=\epsilon_v\|c\|_1.
$$

### 10.3 Soft vision inequality

The internal barrier margin is hard-coded to $m_h=0.2$ in dimensionless
superellipse-barrier units. The demanded rate is

$$
r_{\mathrm{raw}}=-\alpha_{\mathrm{vis}}(h_{\mathrm{vis}}-m_h),
$$

$$
r=\min(r_{\mathrm{raw}},r_{\max}),
\qquad \alpha_{\mathrm{vis}}=0.5,quad r_{\max}=0.3.
$$

The QP receives

$$
b_{\mathrm{vis}}=r-d_{\mathrm{arm}}+m_v
$$

and imposes

$$
-A_{\mathrm{vis}}u+b_{\mathrm{vis}}-delta_{\mathrm{vis}}\le0,
$$

or

$$
A_{\mathrm{vis}}u+\delta_{\mathrm{vis}}\ge b_{\mathrm{vis}}.
$$

Unlike geometric collision rows, this safety-like vision constraint is soft.

## 11. Optional head-target CLFs

When the head-control owner is `EXPLORING` and both owner and target leases are
fresh, an activation variable $a_H$ is set to one. Otherwise it is zero.

The optical-frame position and rotation errors are saturated componentwise with
limits 0.20 m and 0.35 rad respectively. For $j\in\{p,R\}$,

$$
a_H\left(e_{H,j}^TJ_{H,j}u+\gamma_j(V_{H,j})\right)-\delta^H_j\le0.
$$

When $a_H=0$, the row reduces to $-\delta^H_j\le0$, and the objective drives
the slack to zero. While head tracking is active, both vision-CBF rows are made
vacuous. Geometric collision and joint-limit CBFs remain active.

## 12. Complete QP in compact form

For fixed measurements and parameters, the controller solves

$$
\begin{aligned}
\min_z\quad & \frac12z^TPz+r^Tz\\
\text{s.t.}\quad
&H_bu\le d_b, &&\text{hard collision CBFs},\\
&\dot V^a_p-\delta^a_p+\gamma_p(V^a_p)\le0,
&&a\in\{L,R\},\\
&\dot V^a_R-\delta^a_R+\gamma_R(V^a_R)\le0,
&&a\in\{L,R\},\\
&-A^a_{\mathrm{vis}}u+b^a_{\mathrm{vis}}-delta^a_{\mathrm{vis}}\le0,
&&a\in\{L,R\},\\
&-\dot h_i-0.5h_i\le0, &&i=1,\ldots,n,\\
&a_H(\dot V^H_p+\gamma_p(V^H_p))-\delta^H_p\le0,\\
&a_H(\dot V^H_R+\gamma_R(V^H_R))-\delta^H_R\le0,\\
&-\bar v_i\le u_i\le\bar v_i,\\
&\delta\ge0.
\end{aligned}
$$

For $n=21$, CasADi constructs 109 inequality rows:

$$
80\ \text{collision}+4\ \text{hand CLF}+2\ \text{vision}
+21\ \text{joint limit}+2\ \text{head CLF}.
$$

OSQP settings are absolute/relative tolerances $10^{-5}$, maximum 4000
iterations, polishing enabled, and adaptive rho enabled. Primal, constraint-dual,
and bound-dual solutions are warm-started from the preceding QP solve.

## 13. Collision geometry and distance function

The collision constructor builds a Pinocchio/FCL geometry model containing:

- auto-generated arm capsules with configured radii 0.072 m;
- head-arm capsules with radius 0.075 m;
- simplified gripper capsules;
- simplified torso and mobile-base boxes; and
- perceived or ground-truth world objects represented as FCL boxes, cylinders,
  or spheres.

For every retained collision pair $j$, FCL returns the minimum signed/separation
distance $D_j(q)$ and nearest world points $p_{1j},p_{2j}$. The normal is

$$
n_j=\frac{p_{2j}-p_{1j}}{\|p_{2j}-p_{1j}\|}.
$$

When the nearest points coincide numerically, the code substitutes
$n_j=[0,0,1]^T$.

Initial self-collision pairs are filtered to remove, among other cases, identical
or parent-child joints, same-group pairs, fixed-only pairs, and several declared
physically impossible arm/base/torso combinations. New world obstacles are paired
with every robot geometry whose parent joint is nonzero. Grasp and handover state
callbacks intentionally remove and restore selected pairs.

Consequently, the distance set itself is hybrid: perception updates, grasp phases,
handover phases, and pair filtering can change which functions $D_j(q)$ exist.

## 14. Active analytic hyperplane CBF construction

### 14.1 Active-pair selection

At each 5 ms timer callback, all FCL distances are evaluated at the latest copied
configuration. A pair becomes a candidate when

$$
D_j(q)<D_{\mathrm{detect}},
\qquad D_{\mathrm{detect}}=0.20\ \mathrm{m}.
$$

Candidates are sorted in ascending distance. There is no activation/deactivation
hysteresis.

### 14.2 Distance Jacobian

For a nearest point $p$ rigidly attached to a geometry's parent joint, the code
transports the joint Jacobian to the point:

$$
J_p=J_{v,\mathrm{joint}}-[p-p_{\mathrm{joint}}]_\times
J_{\omega,\mathrm{joint}}.
$$

The full gradient of pair distance is

$$
\nabla_qD_j=(J_{p_2}-J_{p_1})^Tn_j.
$$

The controlled coordinates are extracted into

$$
g_j\in\mathbb{R}^n.
$$

Rows satisfying $\|g_j\|_2<10^{-4}$ are discarded.

### 14.3 Velocity-dependent predictive margin

Let $v_s$ be the collision constructor's selected arm/head velocity in its
controlled ordering. The estimated distance rate is

$$
\dot D^{\mathrm{src}}_j=g_j^Tv_s.
$$

The nonnegative approach speed is

$$
a_j=\max(0,-g_j^Tv_s).
$$

The dynamic margin is

$$
m_j=m_0+k_ba_j,
$$

where the current simulation launch sets

$$
m_0=0.03\ \mathrm{m},\qquad k_b=0.5\ \mathrm{s}.
$$

This is the value in the source at the time of this audit. A run made with the
previously tested 0.01 m launch override is mathematically a different case and
must be labelled as such when bags are compared.

### 14.4 Published row

The desired continuous-time zeroing-CBF condition is

$$
\dot D_j\ge-\alpha(D_j-m_j).
$$

Using $\dot D_j=g_j^Tu$, the constructor publishes

$$
H_{b,j}=-g_j^T,
$$

$$
d_{b,j}=\alpha\left[D_j-m_0-k_b
\max(0,-g_j^Tv_s)\right],
$$

so the QP inequality $H_{b,j}u\le d_{b,j}$ is exactly

$$
g_j^Tu\ge
-\alpha(D_j-m_0)
+\alpha k_b\max(0,-g_j^Tv_s).
$$

The current gain is $\alpha=0.5\ \mathrm{s}^{-1}$.

When no valid pair remains, the constructor publishes one dummy row
$H=0,d=10$, with `num_constraints=1`. The interface does not mark it as a
dummy, so diagnostics will report it as a received row even though it is vacuous.

## 15. Collision velocity providers

### 15.1 `joint_state`

All controlled velocity entries must be present, finite, and within the
configured multiple of the model velocity limit. Otherwise the provider uses
the causal position derivative when valid, or zero when neither candidate is
valid.

### 15.2 `qp_command`

The constructor subscribes to head, left, and right command topics. All three
seven-joint commands must have arrived and be no older than 0.10 s. If any group
is stale, the entire velocity vector used in the predictive margin is zero.

If $v_s$ approximately equals the previous closing command and
$a=-g^Tv_s>0$, the next constraint contains the delayed term
$\alpha k_ba$. This is a causal feedback path from the preceding QP command to
the next QP feasible set.

### 15.3 `qp_selected` diagnostic provider

This provider subscribes to `/qp_diagnostic/selected_velocity_for_cbf`. It is
used by the aligned diagnostic launch for all three experiments. For a fresh
sample,

$$
v_s=v_{\mathrm{selected}}^{\mathrm{QP}}.
$$

If the shared sample is stale, the CBF marks the source invalid and uses zero
rather than silently switching to another estimator. Provider alignment is
therefore a measured invariant.

## 16. Safety priority and its exact limits

For a fixed, correctly constructed collision row, collision avoidance is
mathematically prioritized over hand/head target tracking because:

- collision rows have no slack;
- target CLFs do have nonnegative slacks; and
- the optimizer can increase target slack to remain inside the collision-feasible
  set.

This priority does not guarantee a smooth command. When a hard row changes from
nonbinding to binding, the optimum moves to a different KKT branch. A unique
solution on each branch can still alternate between branches.

It also does not guarantee safety beyond the model assumptions:

- the CBF is continuous-time but executed with sampling, transport delay, and a
  lower-level TSID/plant response;
- distance, nearest points, and gradients come from approximate collision
  geometry;
- the predictive term can use a noisy, stale, or differently filtered velocity;
- rows beyond the first 80 are dropped;
- vision CBFs are soft; and
- collision rows can be infeasible together with velocity and joint-limit bounds.

After a solve, the safety gate evaluates the received collision rows with the
same $H_b,d_b$. If

$$
\max_j(H_{b,j}u-d_{b,j})>10^{-3},
$$

the published command is replaced by zero and the warm start is cleared. If
$d_{b,j}<0$, zero itself does not satisfy that CBF recovery inequality; braking
stops further commanded motion but does not command the separating velocity that
the CBF requested.

## 17. Why a well-conditioned QP can still oscillate

The fixed-data QP is strongly convex. The observed oscillation can therefore
arise from the **time-varying feasible set**, not from nonuniqueness of the static
optimization. The implemented paths that can move that feasible set rapidly are:

1. **Binding/free KKT switching.** A collision row may remain present but its
   multiplier alternates between approximately zero and positive. The optimum
   alternates between the unconstrained/CLF-dominated branch and the
   collision-boundary branch.
2. **Predictive-margin feedback.** The kink
   $\max(0,-g^Tv_s)$ changes formula at zero approach velocity. Noise or delayed
   velocity can alternate the right-hand side every cycle.
3. **Different velocity signals.** Current defaults use filtered position
   derivative in the QP but raw message velocity in the collision constructor.
   The QP and the constraint generator therefore do not describe motion with the
   same $v$.
4. **Nearest-feature switching.** FCL nearest points and normals are piecewise
   smooth. A small motion can switch box/capsule features and abruptly change
   $g_j$.
5. **Detection without hysteresis.** A row is inserted for $D<0.20$ m and
   removed otherwise. Crossing that threshold changes the QP dimension actually
   represented by nonvacuous rows.
6. **Row reordering with dual warm starts.** Rows are sorted by instantaneous
   distance. If two distances cross, their row indices exchange while OSQP's
   preceding dual warm start is reused by index.
7. **Soft damping only.** $\|u-u^-\|^2$ discourages command jumps but cannot
   prohibit them. There is no hard $|u-u^-|$ or acceleration bound.
8. **Sampled continuous-time model.** The constraint uses $\dot q=u$ at
   measured $q_k$; it contains no exact TSID dynamics, actuator delay, or
   discrete prediction of $q_{k+1}$.

These mechanisms are compatible with safety taking priority: the oscillation can
be the controller repeatedly moving between two safe or approximately safe
instantaneous solutions as the hard boundary itself moves.

## 18. Parameter effects and tuning interpretation

| Parameter | Appears in | Increasing it does |
|---|---|---|
| `cbf_safety_margin` $m_0$ | $D-m_0-k_ba$ | Moves the nominal boundary farther from contact; makes rows more restrictive at the same pose |
| `cbf_alpha` $\alpha$ | $-\alpha(D-m_0)+\alpha k_ba$ | Allows faster approach while safely outside, but demands faster recovery when inside the margin |
| `cbf_k_brake` $k_b$ | predictive margin | Reduces allowed approach based on the selected current/delayed velocity; increases velocity-feedback sensitivity |
| `cbf_detection_horizon` | row inclusion | Activates constraints earlier; does not smooth activation because no hysteresis exists |
| `joint_velocity_filter_cutoff_hz` | QP position velocity only | Raises bandwidth/noise passed to QP vision and diagnostics; it does not filter the default collision-CBF velocity |
| `clf_k_gamma_*` | target CLF | Demands faster target-error decrease, increasing conflict pressure against binding safety rows |
| `eps_err` | CLF error | Raises the maximum CLF energy and rate demand when increased |
| `weight_damping` | $\|u-u^-\|^2$ | Penalizes command variation more strongly, but is hard-coded and remains soft |
| CLF slack weights | target relaxation cost | Makes target compromise more expensive when increased; does not override hard safety |

Two subtleties are important:

- Lowering $\alpha$ is more conservative while $D>m_j$, because it permits
  less approach. If the system is already inside the dynamic margin, lowering
  $\alpha$ also asks for slower recovery.
- Increasing only $m_0$ can move operation away from a problematic contact
  feature and appear to cure one case, but it does not remove active-set,
  nearest-feature, or velocity-feedback switching.

For diagnosis, a mathematically clean tuning sequence is:

1. Set $k_b=0$ temporarily to remove velocity feedback while retaining the
   static hard margin.
2. Keep $m_0$ fixed and sweep $\alpha$, checking collision residual,
   multiplier, distance, and command variation.
3. Restore $k_b$ gradually, while recording the exact velocity used by the CBF.
4. Only then sweep $m_0$ according to the physically required standoff.
5. Evaluate command damping or a hard rate bound after the constraint generator
   has been shown to be stable.

This order separates constraint-generation oscillation from QP active-set
sensitivity and from low-level plant response.

## 19. Diagnostic quantities and mathematical interpretation

The diagnostic source publishes cycle-aligned arrays. The most useful fields for
the collision oscillation are:

- `/qp_diagnostic/state`: $q,v,u,u^-,u-u^-$;
- `/qp_diagnostic/collision_cbf`: for each received row,
  $(H_j,H_ju,d_j,H_ju-d_j,\lambda_j)$;
- `/qp_diagnostic/solver`: sample interval, solve time, status, message ages, and
  joint message sequence;
- `/qp_diagnostic/velocity_sources`: raw message, position-derived, and selected
  QP velocities;
- `/qp_diagnostic/clf`: $(V,\dot V,\gamma,\delta,
  \dot V-\delta+\gamma,\lambda)$;
- `/qp_diagnostic/joint_limits`: margins, $h,\dot h$, residual, and multiplier;
  and
- `/qp_diagnostic/vision_velocity`: velocity source, uncertainty,
  arm disturbance, robust margin, and final vision RHS;
- `/qp_diagnostic/selected_velocity_for_cbf`: exact QP-selected vector passed
  to the CBF, source code, source sequence, and timestamp;
- `/cbf_diagnostic/velocity`: QP-shared vector, CBF-consumed vector, age,
  validity, and underlying QP source code;
- `/cbf_diagnostic/pairs`: pair identity, distance, $g_j^Tv_s$, approach speed,
  dynamic margin, gradient norm, $d_j$, complete $H_j$, normal, and nearest
  points; and
- `/cbf_diagnostic/constraint_ids`: stable pair IDs in published QP-row order.

Use the sign convention

$$
\text{residual}\le0\quad\Longleftrightarrow\quad\text{feasible}.
$$

For a geometric collision row:

- `residual` near zero and nonzero signed multiplier means binding;
- negative residual and multiplier near zero means present but free;
- disappearance/reappearance means constructor active-set switching; and
- a large change in $d_j$ with similar $H_j,q$ points to predictive-margin
  velocity feedback.

The paired QP/CBF diagnostic topics contain the quantities required to
distinguish row reordering, nearest-feature switching, active-set switching,
and right-hand-side velocity feedback.

## 20. Implementation facts that affect interpretation

The following are faithful code observations, not changes to the intended math:

1. Diagnostic QP and CBF executables are compiled only when their explicit
   CMake options are enabled and are launched only by the isolated diagnostic
   simulation harness.
2. `CBFParams.alpha` is not assigned by the active `solveHyperplane()` publisher.
   The QP caches it on the first message, but `alpha_cbf_` is not used in the QP
   equations; the constructor has already embedded $\alpha$ in $d_b$.
3. `CBFParams.solver_converged` is always true in the active analytic method and
   is not used by the QP callback.
4. The active method publishes a dummy row rather than zero constraints.
5. The QP silently truncates collision rows above 80.
6. Collision rows carry no joint names or pair IDs, making ordering an implicit
   contract and making row identity unavailable in bags.
7. The QP warm-starts dual variables even when collision rows reorder or change
   identity.
8. The CBF constructor has no complete-state validity gate before its timer starts;
   it can initially evaluate the neutral/default cached state.
9. Under `joint_state`, a missing/non-finite velocity leaves the corresponding
   previous CBF velocity cached.
10. `QpTarget.duration` is received but does not enter the QP equations.
11. The diagnostic non-finite-command emergency-stop branch fills the left command
    array twice, fills the head array with the right-arm size, and leaves the right
    array empty. The normal solver-failure and CBF-gate stop branches fill all three
    correctly.

These details should be resolved or instrumented before treating a tuning result
as a property of the abstract CBF-QP alone.

## 21. Inactive CBF alternatives in the source

Two additional formulations remain in `cbf_optimizer.cpp` but are not called by
the node timer:

- `solveWLS()` samples the reachable configuration ball, fits a weighted linear
  distance gradient with SVD, and currently selects a dynamic-margin mode before
  publishing one aggregate row.
- `solve()` constructs a KS soft minimum
  $h_{KS}=D_{\min}-\rho^{-1}\log\sum_j
  \exp[-\rho(D_j-D_{\min})]$ with $\rho=40$, then publishes one aggregate CBF
  row.

Their gains, sampling behavior, and aggregate gradients must not be used to
interpret bags produced by the current `test1_cbf` executable.

## 22. Source map

- QP construction: `qp_controller_diagnostic.cpp::initCasadiSolver()`
- QP runtime parameter assembly and solve: `qp_controller_diagnostic.cpp::controlLoop()`
- QP velocity providers: `qp_controller_diagnostic.cpp::jointStateCallback()`
- Vision CBF: `qp_controller_diagnostic.cpp::computeVisionConstraint()`
- Collision message ingestion: `qp_controller_diagnostic.cpp::cbfCallback()`
- Active collision construction: `cbf_optimizer.cpp::solveHyperplane()`
- Collision geometry: `cbf_optimizer.cpp::buildAutoCapsules()`
- Pair filtering: `cbf_optimizer.cpp::defineCollisionPairs()`
- Runtime parameter values: `simulation.launch.py` and `qp_controller_sim.yaml`
