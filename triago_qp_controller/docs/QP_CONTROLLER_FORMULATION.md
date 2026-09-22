# QP controller: what it solves, how the code builds it, and why it converges slowly

**Scope.** The production node `qp_controller_node` (`src/qp_controller.cpp`), plus the two things it
depends on directly: the collision-CBF constructor (`triago_cbf_constructor/src/cbf_optimizer.cpp`)
and the TSID velocity controller that executes its output
(`tsid_ros2/tsid_controllers/src/joint_space_vel_controller.cpp`).
Line numbers refer to `HEAD` = `37d804c`. Nothing in the code was changed to write this.

**How to read it.** Sections 1–2 are background from scratch. Section 3 is the exact problem the code
solves. Section 4 is the reason for the slow tracking, derived by hand and checked against your two runs.
Sections 5–7 are reference (parameter map, an optional formulation change, inconsistencies I found).
If you only read one thing, read section 0 and then section 4.

The archived `test/diagnostic/docs/QP_CBF_MATHEMATICAL_FORMULATION.md` covers the same algebra for the
*diagnostic* build. Where it differs from production, section 7 says so.

---

## 0. Summary

Every control tick the node solves one small **quadratic program (QP)**. Its unknown is the vector of joint
velocities $u\in\mathbb{R}^{21}$ (7 head-arm, 7 left-arm, 7 right-arm joints), plus 8 "slack" variables.
It picks the cheapest $u$ that

* moves each hand toward its target (four **soft** rows: left/right × position/orientation),
* never breaks a joint limit, a joint velocity limit, or the collision margin (**hard** rows),
* keeps the head camera on the active hand (two more soft rows).

"Soft" means the row may be violated by a slack $\delta\ge0$, at a price $\tfrac12 W_s\delta^2$.

**The hand-tracking row is tiny compared with the price of moving.** It has the form

$$
\underbrace{\bar e^{\top}J\,u}_{\dot V}\;+\;\underbrace{k\cdot\tfrac12\lVert\bar e\rVert^2}_{\gamma}\;\le\;\delta ,
\qquad \lVert\bar e\rVert\le 0.087\ \text{m}.
$$

Both terms scale with the error ($\dot V\propto\lVert\bar e\rVert$ per unit joint speed, $\gamma\propto\lVert\bar e\rVert^2$),
so with a 5 cm error the whole row is of order $10^{-2}$. Buying it off with slack costs
$\tfrac12\cdot1000\cdot\delta^2$; enforcing it by moving costs $\tfrac12\cdot 6\cdot\lVert u\rVert^2$ in joint
velocity, and each rad/s of joint velocity only changes the row by $\lVert J^\top\bar e\rVert\approx 10^{-2}$.
Moving is far more expensive than paying the slack, so the QP pays almost the whole row as slack and barely moves.

The result, derived in section 4, is that the speed toward the target is

$$
\boxed{\;v \;=\; K\,\lVert\bar e\rVert\;\frac{\rho}{1+\rho},\qquad
\rho=\frac{W_s\,\lVert J^\top\bar e\rVert^{2}}{w_v+w_p},\qquad K=\frac{k}{2}=5\ \text{s}^{-1}\;}
$$

* $\rho\gg1$: the CLF is enforced, $v=K\lVert\bar e\rVert$, exponential convergence, time constant $1/K=0.2$ s.
* $\rho\ll1$: the CLF is bought off by slack, $v\approx K\rho\lVert\bar e\rVert\propto\lVert\bar e\rVert^{3}$,
  which is very slow and gets slower as the error shrinks.

In your runs $\rho\lesssim0.03$ (the slack $\delta$ equals $\gamma$ to within a few percent in fig2/fig9, and $\delta/\gamma=1/(1+\rho)$),
so the controller is deep in the slow regime. The two runs are consistent with this: the plotted $\gamma$ values
reproduce from the error to 3 digits (section 4.4), and $\delta/\gamma\approx0.99$ is exactly what $1/(1+\rho)$ predicts.

This is not the whole story. In run 100500 right joint 4 is pinned at its limit (≈ −2.35 rad) for the entire run, and in run 101437 a
collision row stays active with the minimum distance parked exactly on the 0.03 m margin. Those hard constraints can add to the slowness
independently of the cost weights. What I have and have not established is in sections 4.6–4.7.

---

## 1. The big picture

### 1.1 Signal path

```
 teleop / shared-autonomy stack ──► /qp/target_state/{left,right}     QpTarget = pose + twist
 (Haption → arbitrator → …)                        │
                                                   ▼
 /joint_states (q, v) ───────────────►  QP node  (qp_controller.cpp)
                                          │   timer 100 Hz, solves only if a NEW /joint_states arrived
 triago_cbf_constructor ─ CBFParams ────► │   (Hb, db): up to 80 collision rows
        ▲                                 │
        └── /triago/qp/selected_joint_velocity  (the velocity the QP used)
                                          ▼
   /arm_{head,left,right}_joint_space_controller_vel/joint_velocity_cmd     Float64MultiArray, 7 each
                                          ▼
   TSID JointSpaceVelTsidController  →  Gazebo joints  →  /joint_states     (loop closes)
```

* **Velocity-level control.** The QP outputs joint *velocities*. It does not predict $q_{k+1}=q_k+\Delta t\,u$ and
  it has no model of dynamics. TSID turns the velocity command into joint commands
  (`joint_space_vel_controller.cpp:52-80` adds a joint-velocity task with weight $10^{-3}$).
  In fig1 the measured joint velocities follow the QP command, so the plant is not the bottleneck.
* **Rate.** `control_rate_hz = 100` (default, not overridden in the sim YAML or launch). The loop returns early if no new
  `/joint_states` sample has arrived since the last solve (`qp_controller.cpp:947-949`), so it never solves the
  same measurement twice.
* **Targets.** `QpTarget` carries a pose and a twist. The twist is used as a feed-forward $v_d$ inside the CLF rows
  (`:2202-2229`). The target topics are published by the teleop / shared-autonomy stack
  (for example `shared_autonomy_arbitrator` republishes the blended target on them).

### 1.2 What "the QP" is choosing

Joint velocities, ordered `[head(0-6), left(7-13), right(14-20)]` (`left_col_offset_=7`, `right_col_offset_=14`, `:462-463`).
The left and right arm rows only touch their own 7 columns, so the two arms are coupled **only** through the shared
collision rows. The position and orientation rows of one arm compete for the same 7 joints.

---

## 2. Concepts, from scratch

### 2.1 Jacobian: joint velocity → hand velocity

For each arm, the hand's linear and angular velocity in world-aligned axes is linear in the joint velocities:

$$
\begin{bmatrix}\dot p\\ \omega\end{bmatrix}=J(q)\,u,\qquad J\in\mathbb{R}^{6\times7}\ \text{per arm}
$$

(Pinocchio `getFrameJacobian(..., LOCAL_WORLD_ALIGNED)`, `:1034-1046`). The controlled point is the grasp frame
(`grasp_translation: [0,0,0.157]` from the gripper base). $J$ depends on the arm configuration. Its "gain" in a
given direction $\hat e$ is $\sigma=\lVert J^\top\hat e\rVert$: how many m/s the hand moves per unit joint speed *if you
spend the joint speed optimally for that direction*. It is small near singularities and in poorly reachable directions.
This number $\sigma$ appears in section 4 and is the one quantity the code does not tell us.

### 2.2 A QP in one paragraph

A QP minimizes a quadratic cost over a vector $z$ subject to linear constraints:
$\min_z\tfrac12z^\top Pz+r^\top z\ \text{s.t.}\ Gz\le h$. It is convex, so it has one answer and solves in
about a millisecond. The controller re-solves it every tick with fresh $J$, errors and limits, so the *shape* of the
problem never changes but its numbers do.

### 2.3 Lyapunov function and CLF

Pick $V(e)=\tfrac12\lVert e\rVert^2$ as a "distance to the goal" score. If the error obeys $\dot V\le-kV$ then
$V(t)\le V(0)e^{-kt}$, so $\lVert e\rVert\le\lVert e(0)\rVert e^{-kt/2}$. A **control Lyapunov function (CLF) constraint**
is just that inequality imposed on the *command*: since $\dot e=Ju-\dot p_d$, it reads
$e^\top(Ju-\dot p_d)\le-kV$. It does not say which direction to move. Only that the projection of the hand velocity on
the error must be negative enough.

Toy check: 1-D, $e=x-x_d$, $x_d$ fixed, $\dot x=u$. The constraint is $e\,u\le-\tfrac k2 e^2$, i.e. $u\le-\tfrac k2e$
(for $e>0$), so $\dot e=-\tfrac k2e$ and $e(t)=e_0e^{-kt/2}$. With $k=10$ that is $e^{-5t}$, a 0.2 s time constant.
**This is what the configuration asks for.** Section 4 is about why it does not get it.

### 2.3.1 Slack: a constraint with a price

Written as a hard constraint, the CLF row could be infeasible (for instance when a joint limit blocks the motion).
So it is softened: $\dot V+\gamma(V)\le\delta$, $\delta\ge0$, with a cost $\tfrac12W_s\delta^2$.
The optimizer now trades *tracking* against *everything else in the cost* (joint speed, smoothness). The price $W_s$
decides who wins. If it is too low relative to the rest, "violate the constraint" is cheaper than "obey it", and the
constraint stops mattering. **That is the situation here.**

### 2.4 Control barrier function (CBF)

For safety, define a function $h(q)\ge0$ on the safe set (e.g. distance minus margin). Requiring
$\dot h\ge-\alpha h$ makes $h$ decay toward 0 at most exponentially, so the state cannot cross $h=0$.
$\alpha$ [1/s] sets how fast you may approach the boundary. The collision and joint-limit rows are of this type and are **hard** (no slack).

---

## 3. The QP exactly as coded

### 3.1 Unknowns (29)

$$
z=\big[\,u\in\mathbb{R}^{21},\;\delta_{p}^{L},\delta_{R}^{L},\delta_{p}^{R},\delta_{R}^{R},\;\delta_{\text{vis}}^{L},\delta_{\text{vis}}^{R},\;\delta_{p}^{H},\delta_{R}^{H}\,\big]
$$

`:576-591`. All slacks have a lower bound of 0 and no upper bound (`:777-793`). Only tracking and vision rows have
slack; collision, joint-limit and velocity limits do not.

### 3.2 Cost (`:620-646`)

$$
\begin{aligned}
\mathcal J={}&\tfrac{w_v}{2}\lVert u\rVert^2+\tfrac{w_p}{2}\lVert u-u_{\text{post}}\rVert^2+\tfrac{w_d}{2}\lVert u-u^-\rVert^2\\
&+\tfrac{W_{sp}}{2}\big[(\delta_p^L)^2+(\delta_p^R)^2\big]+\tfrac{W_{sR}}{2}\big[(\delta_R^L)^2+(\delta_R^R)^2\big]
+\tfrac{W_{sv}}{2}\lVert\delta_{\text{vis}}\rVert^2+\tfrac{W_{sp}^H}{2}(\delta_p^H)^2+\tfrac{W_{sR}^H}{2}(\delta_R^H)^2
\end{aligned}
$$

| Symbol | Meaning | Value | Where |
|---|---|---:|---|
| $w_v$ | joint-speed penalty ("be lazy") | 5 | `:626` hard-coded |
| $w_p$ | pull toward posture reference $u_{\text{post}}$ | 1 | `:627` hard-coded |
| $w_d$ | pull toward the previous command $u^-$ (smoothing) | 20 | `:628` hard-coded |
| $W_{sp}$, $W_{sR}$ | slack price, hand position / orientation | 1000, 500 at `HEAD` (both analysed runs); **10000, 5000 in the working tree since** | `:633-634` hard-coded |
| $W_{sv}$ | slack price, vision rows | 100 | `:635` |
| $W^H_{sp}$, $W^H_{sR}$ | slack price, head rows | 10000, 5000 | YAML `head_tracking_slack_weight_*` |

* $u_{\text{post}}=N\,k_{\text{manip}}\nabla w$ with `k_manip = 0.0` (`:1067`), so $u_{\text{post}}=0$ and the "posture"
  term is just extra joint-speed penalty.
* Merging the $u$ terms: $\tfrac{w_v+w_p+w_d}{2}\lVert u\rVert^2-w_d\,u^{-\top}u+\text{const}$. With **no** active
  constraint the optimum is $u^\star=\tfrac{w_d}{w_v+w_p+w_d}u^-=\tfrac{20}{26}u^-$: the command decays toward zero.
* **Important for section 4.** When the command stops changing ($u=u^-$) the $w_d$ term contributes nothing to the
  optimality condition. The joint-speed penalty that matters in steady state is $w=w_v+w_p=6$, **not** 26.
  $w_d$ only adds a short lag (section 4.5).

### 3.3 Constraints (109 rows, `:649-775`)

| Rows | Family | Hard/soft | Form | Code |
|---:|---|---|---|---|
| 80 | collision CBF (only the first $m\le80$ are real; rest are $0\le10$) | hard | $H_bu\le d_b$ | `:654`, `:1297-1313` |
| 4 | hand CLF: L-pos, L-rot, R-pos, R-rot | soft | $\bar e^\top(Ju-v_d)+\gamma(V)-\delta\le0$ | `:702-724` |
| 2 | vision CBF (left, right) | soft | $-A_{\text{vis}}u+b_{\text{vis}}-\delta_{\text{vis}}\le0$ | `:727-733` |
| 21 | joint-limit CBF | hard | $-\dot h_i-\alpha h_i\le0$ | `:736-746` |
| 2 | head CLF: pos, rot | soft | $a_H(\bar e_H^\top J_Hu+\gamma(V_H))-\delta_H\le0$ | `:759-773` |
| 21 | joint velocity box $\lvert u_i\rvert\le\bar v_i$ (URDF limit) | hard | variable bounds | `:744-745` |

### 3.4 Hand CLF rows in detail

**Error** (`:1009-1017`), in the model root frame:

$$
e_p=p-p_d,\qquad e_R=\log_3\!\big(R\,R_d^\top\big)\in\mathbb{R}^3
$$

**Saturation** (`:1026-1030`, per component, `eps_err = 0.05`):

$$
\bar e_i=\varepsilon\tanh(e_i/\varepsilon),\qquad \varepsilon=0.05
$$

$\bar e\approx e$ for $|e_i|\ll 5$ cm and $\bar e_i\to\pm5$ cm when the component error is larger than about 10 cm. Consequences:
the largest possible $V$ per row is $\tfrac12\cdot3\cdot0.05^2=0.00375$; a 13 cm and a 20 cm error look the same
($\bar e_z=0.0494$ vs $0.0500$); and because saturation is per component, $\bar e$ can point in a slightly different direction than $e$.

**Rows** (`:702-724`), with $V=\tfrac12\lVert\bar e\rVert^2$ and $\gamma(V)=kV$ (`clf_gamma_type: constant`):

$$
\bar e^\top\big(J\,u-v_d\big)\;-\;\delta\;+\;k\,V\;\le\;0
$$

* $v_d$ is the target's twist. It is a feed-forward inside the same row, so a moving target asks for
  $\bar e^\top Ju\le\bar e^\top v_d-kV+\delta$.
* The code's $\dot V$ is $\bar e^\top(Ju-v_d)$. It **ignores** the derivative of `tanh` and of the SO(3) log map. It is a
  local velocity-level approximation.
* The row is **scalar per arm and task**. It only fixes the component of hand motion along $\bar e$; the other two
  position directions are free, and the cost (which is on *joint* speed) decides them.
  With joint-speed cost only, the motion is $v\propto -JJ^\top\bar e$, which is **not parallel to $\bar e$** unless
  $JJ^\top\propto I$. The hand drifts toward directions where the arm has more gain. (In run 101437 the left arm's
  $e_x$ grows from $-0.023$ to $-0.037$ while $e_y$ shrinks; the norm still decreases, slowly, as a 99 %-relaxed row allows.
  This is consistent with that mechanism; I did not compute the Jacobian to confirm it.)
* With $k=10$, $\gamma/V=10$ is **by construction** (fig9 bottom panel is a flat line at 10 for any run).
  It is the *requested* rate, not evidence of anything achieved.

### 3.5 Joint-limit CBF (`:735-746`, $\alpha=0.5$ hard-coded at `:1368`)

With limits $q^\pm$ taken from the URDF (soft limits preferred) and shrunk by 0.01 rad (`:407-410`):

$$
h_i=(q_i^+-q_i)(q_i-q_i^-),\qquad \dot h_i=(q_i^++q_i^--2q_i)\,u_i,\qquad \dot h_i\ge-0.5\,h_i
$$

Reading it near the upper limit: $u_i\le 0.5\,(q_i^+-q_i)$. A joint 0.1 rad from its limit may move toward it at
most 0.05 rad/s, i.e. it approaches the limit exponentially with a 2 s time constant. Away from the limits the
row is inactive.

### 3.6 Collision CBF (`cbf_optimizer.cpp:1454-1584`, launch values `simulation.launch.py:326-329`)

For every collision pair $j$ closer than $D_{\text{detect}}=0.20$ m, FCL gives the distance $D_j$ and nearest points;
the distance gradient is $g_j=\mathcal S(J_{p_2}-J_{p_1})^\top n_j$. With $v_s$ the joint velocity the QP used:

$$
g_j^\top u\;\ge\;-\alpha\,(D_j-m_0)\;+\;\alpha\,k_b\max\!\big(0,-g_j^\top v_s\big),\qquad
\alpha=0.5,\;m_0=0.03\ \text{m},\;k_b=0.5\ \text{s}
$$

So the allowed closing speed is $\alpha(D_j-m_0)$ minus a braking term proportional to the current approach speed.
**When $D_j=m_0$ exactly, the row forbids any motion that shortens $D_j$.** Rows with $\lVert g_j\rVert<10^{-4}$
(the controlled joints cannot move that pair) are dropped. The constraint is hard; no slack.

### 3.7 Vision CBF and head CLF (short)

* **Vision CBF** (`computeVisionConstraint`, `:1950-2092`): a bearing-angle superellipse barrier keeping the active
  hand in the camera FOV. Soft (slack price 100). **Inactive in the simulation launch by default**
  (`use_vision` default `'false'`, `simulation.launch.py:119-123`), where $A_{\text{vis}}=0$, $b_{\text{vis}}=0$ and both rows are vacuous,
  unless you launched with `use_vision:=true`.
* **Head CLF** (`:1104-1220`): while nobody else owns the head (the normal teleop case), the head arm tracks the
  currently teleoperated hand with two extra CLF rows, $\gamma=1.0\cdot V$ ($K_H=0.5$ s⁻¹), error saturation 0.20 m / 0.35 rad,
  slack prices 10000 / 5000. It uses only head columns of $J$ so it does not interact with the hand rows except
  through shared hard constraints.

### 3.8 Solver, warm start and failure handling

* CasADi `qpsol` with **OSQP**: `eps_abs = eps_rel = 1e-5`, `max_iter = 4000`, `polish`, `adaptive_rho` (`:823-835`);
  primal and dual warm-started from the previous solve (`:1373-1382`).
* If the status is not `solved`/`solver inaccurate` (e.g. infeasible because hard rows conflict), or the result has NaN,
  the node publishes **zero velocity** and returns (`:1386-1429`).
* Safety gate (`:1438-1458`): if the returned $u$ violates a collision row by more than 1e-3, it publishes zero and clears the warm start.
* On success it publishes the three 7-vectors and stores $u^-\leftarrow u$ (`:1460-1468`).

### 3.9 What it does *not* do

No time-step prediction, no acceleration limit (only the soft $w_d$ smoothing), no dynamics, no explicit speed limit toward
the target other than the `tanh` cap on $\bar e$ and the URDF joint-velocity box, and no memory of the target beyond the current error.

### 3.10 How to read the debug plots

| Plot | What it is |
|---|---|
| fig2 "Slack" | the four hand-row slacks $\delta$ (`/qp_debug/slack_scalar`) |
| fig2 "CBF Value" | $\min_j D_j$ over **all** collision pairs [m], from `/triago/cbf_val` (`cbf_optimizer.cpp:1614`) |
| fig2 "$\lambda_{CBF}$" | $\lvert\text{dual}\rvert$ of the collision rows (`:1658-1662`) |
| fig2 "Left/Right Arm Box Constraints" | duals of the **joint-limit CBF rows** (`:1750-1778`), *not* the velocity box |
| fig9 $\gamma$ | $kV$ per hand row, published by `computeGammaValue` |
| fig7/fig3 | $e=p-p_d$ and pose vs reference (unsaturated) |

A dual multiplier $\lambda$ is the price of a row: how much the optimal cost would drop per unit of relaxing it.
$\lambda\ne0$ means the row is active (binding) this tick. For a CLF row, $\lambda=W_s\delta$.

---

## 4. Why the hand follows the target slowly

### 4.1 What the plots show

| Observation | Where |
|---|---|
| Reference z jumps +0.15 m in ~2 s (run 100500) and +0.11 m in ~4 s (run 101437). The hand barely follows (run 100500: $p_z$ stays ≈0.71–0.73 m for the first 10 s), then creeps at 2–4 mm/s | fig3, fig7 |
| Right-arm z error: $-0.18\to-0.13$ m in 20 s (run 100500), $-0.135\to-0.057$ m in 25 s (run 101437) | fig7 |
| Measured joint velocity ≈ QP command (≈0.01 rad/s in the tail) in both runs | fig1: the plant follows |
| Run 100500: right joint 4 flat at ≈ −2.35 rad all run (at its limit) | fig1 |
| Slack $\delta\approx\gamma$ on the hand-position rows ($0.012$ vs $0.012$; left arm $0.010$ vs $0.010$) | fig2 vs fig9 |
| Reference velocity spikes of 0.1–0.24 m/s never appear in the real velocity | fig8 |
| Left arm, run 101437: 5 cm error, $\delta_L=\gamma_L$, moving at ~1 mm/s | fig7/fig2/fig9 |

### 4.2 Solve one CLF row by hand

Take one arm, its position CLF row only, $v_d=0$, $u_{\text{post}}=0$, no other active constraint. Let
$a=J^\top\bar e\in\mathbb{R}^7$ (how each joint velocity changes $\dot V$) and $c=\gamma=kV$. The QP is

$$
\min_{u,\delta}\ \tfrac{w_v+w_p+w_d}{2}\lVert u\rVert^2-w_d\,u^{-\top}u+\tfrac{W_s}{2}\delta^2
\quad\text{s.t.}\quad a^\top u+c\le\delta,\ \delta\ge0 .
$$

Lagrangian with multiplier $\lambda\ge0$ on the row: $\;(w_v+w_p+w_d)\,u-w_d\,u^-+\lambda a=0$ and $W_s\delta=\lambda$.
The steady state is the fixed point $u=u^-$ (the command has stopped changing), where the $w_d$ terms cancel:

$$
u=-\frac{\lambda}{w}\,a,\quad w=w_v+w_p=6,\qquad
a^\top u+c=\delta\ \Rightarrow\ \lambda=\frac{c}{\lVert a\rVert^2/w+1/W_s},\qquad \delta=\frac{\lambda}{W_s}
$$

Define the dimensionless number

$$
\rho\;=\;\frac{W_s\,\lVert a\rVert^{2}}{w}\;=\;\frac{W_s\,\sigma^2\,\lVert\bar e\rVert^{2}}{w_v+w_p},\qquad \sigma=\lVert J^\top\hat e\rVert .
$$

Then

$$
\frac{\delta}{\gamma}=\frac{1}{1+\rho},\qquad \dot V=-\gamma\,\frac{\rho}{1+\rho},\qquad
\boxed{v_{\text{toward target}}=\frac{-\bar e^\top J u}{\lVert\bar e\rVert}=K\lVert\bar e\rVert\,\frac{\rho}{1+\rho}}
$$

with $K=k/2$. **$\rho$ is the price ratio "slack vs. moving".** It compares $W_s$ (what a unit of violation costs) with
$w/\lVert a\rVert^2$ (what it costs in joint speed to remove a unit of violation).

I checked these formulas against a numerical QP solve (7 joints, the real weights, iterated tick-to-tick until
$u=u^-$; `docs/clf_slack_model.py`): speed and $\delta/\gamma$ agree to all printed digits.
That is a check of the algebra for **one** active row, not a re-run of the full 21-joint CasADi/OSQP problem.

### 4.3 Two regimes, and why the tail is so slow

| Regime | Condition | Behavior |
|---|---|---|
| CLF enforced | $\rho\gg1$ | $v=K\lVert\bar e\rVert$: exponential, time constant $1/K=0.2$ s |
| CLF bought off | $\rho\ll1$ | $v\approx K\rho\lVert\bar e\rVert=\dfrac{K\,W_s\sigma^2}{w}\lVert\bar e\rVert^{3}$ |

$\rho$ contains $\lVert\bar e\rVert^{2}$. That is the root of the problem: $V=\tfrac12e^2$ makes $\gamma\propto e^2$ *and*
the row's sensitivity to $u$ proportional to $e$, so the row's "strength" relative to a fixed slack price falls like $e^2$.
For a 5 cm error that is $2.5\times10^{-3}$; at 1 cm it is $10^{-4}$. To have $\rho\ge10$ (row 90 % enforced) you would need

$$
W_s\ \ge\ \frac{10\,w}{\sigma^2\lVert\bar e\rVert^2}\;\approx\;
\begin{cases}6.7\times10^{4}\ (\sigma=0.6,\ \lVert\bar e\rVert=5\text{ cm})\\ 9\times10^{5}\ (\sigma=0.16,\ \lVert\bar e\rVert=5\text{ cm})\\ 1.7\times10^{6}\ \text{to}\ 2\times10^{7}\ (1\text{ cm})\end{cases}
$$

versus the present $W_s=1000$. Also: as the error shrinks the speed falls like $e^{3}$, not like $e$, so the last centimetres take
minutes, not seconds.

### 4.4 Numbers, and how they tie to your plots

$\sigma$ is not known from the code. I use two values: $0.6$ (a typical guess) and $0.16$ (the value that reproduces the
observed 2.5 mm/s at 13 cm, so this one is **fitted**, see 4.7). The tables in 4.4 are for $W_s=1000$, the weight of the two
analysed runs; section 4.8 gives the same for $W_s=10^4$ and beyond. Formulation as of `HEAD`, one straight-line error:

| error $e$ | $\sigma=0.16$: speed, $\rho$ | $\sigma=0.6$: speed, $\rho$ |
|---:|---|---|
| 13 cm | 2.55 mm/s, 0.010 | 31.6 mm/s, 0.147 |
| 5 cm | 1.17 mm/s, 0.006 | 15.2 mm/s, 0.087 |
| 2 cm | 0.15 mm/s, 0.0015 | 2.0 mm/s, 0.022 |
| 1 cm | 0.02 mm/s, 0.0004 | 0.29 mm/s, 0.006 |

Time to go from 13 cm to: 5 cm / 2 cm / 1 cm / 5 mm is **40 / 108 / 297 / 1014 s** for $\sigma=0.16$ and
**3 / 8 / 22 / 73 s** for $\sigma=0.6$ (the request is $K=5$ s⁻¹, i.e. about 1 s for the whole distance).

Consistency checks (the first is independent of $\sigma$; the second is what constrains it):

* **$\gamma$ reproduces from the error.** Run 100500, right arm, $t\approx25$ s: $e\approx(0,0,-0.13)$ so $\bar e_z=-0.0494$,
  $V=1.22\times10^{-3}$, $\gamma=kV=0.0122$. fig9 shows 0.0122. Run 101437, left arm, $t=0$: $e=(-0.023,-0.051,0.009)$,
  $\bar e=(-0.0215,-0.0385,0.0089)$, $V=1.01\times10^{-3}$, $\gamma=0.0101$. fig9 shows 0.0100.
  So the saturation and $\gamma$ definitions in section 3.4 are right.
* **$\delta\approx\gamma$.** fig2 shows the slack on top of $\gamma$ (0.012 vs 0.012; 0.0100 vs 0.0100). The model says
  $\delta/\gamma=1/(1+\rho)$, so $\rho\lesssim0.03$, which is only consistent with the *low-$\sigma$* column of the table
  (this is the observation that pins $\sigma$ down).
  Speed (2.5–3.5 mm/s observed at 13 cm) and slack fraction (≈0.99) are two observations explained by one parameter.
* **The tail shape.** The model predicts speed falling roughly like $\bar e^3$: 2.5 mm/s at 13 cm to ≈1.4 mm/s at 5.7 cm.
  Run 101437 shows ≈3.7 mm/s (5–15 s) then ≈2.7 mm/s (15–30 s). Same direction, weaker fall; one-row model, so I read
  that as roughly consistent, not confirmed.

### 4.5 What each weight does to this (steady state)

| Parameter | Effect on $\rho$ / speed |
|---|---|
| $W_s$ (1000) | $\rho\propto W_s$ |
| $w_v+w_p$ (5+1) | $\rho\propto 1/(w_v+w_p)$ |
| $\varepsilon$ (`eps_err`, 0.05) | enters through $\bar e$: $\rho\propto\bar e^2$, and caps the demand at $K\varepsilon$ |
| $k$ (10) | $K=k/2$ multiplies $v$, but $\rho$ does **not** depend on $k$. In the slack regime speed $\propto k$, the $e^3$ shape stays |
| $w_d$ (20) | **no** steady-state effect. Transient: pole $\approx\tfrac{w_d}{w+w_d}\tfrac{1}{1+\rho}$ per tick, about 4 ticks (40 ms at 100 Hz) to reach 63 % (numerically checked). It smooths noise but is not what makes tracking take tens of seconds |

Note on `clf_gamma_type: atan` (configured but inactive: $k_1=5$, $k_2=12$): since $V\le0.00375$, $k_2V\le0.045$ and
$\arctan(x)\approx x$ there, so it behaves like a linear rate $k_1k_2=60$, six times the current $k=10$. (The YAML comment already notes that
atan does not saturate unless $k_2V$ reaches ~1.)

### 4.6 Other things that can slow it (not established)

The slack regime above is one mechanism. A hard constraint can also block the direction of motion, which forces the slack up
(the QP has no choice) and looks identical in $\delta\approx\gamma$. The plots do not separate the two:

* **Run 100500.** Collision duals are non-zero only in bursts at 3.5, 7, 8 and 9.5 s (peak ≈1.5) and are 0 afterwards,
  so collision rows are not what limits the tail. But fig1 shows **right joint 4 flat at ≈ −2.35 rad for the entire run, with ≈0 velocity**
  (left joint 4 too, but that arm is idle). The `arm_4` lower limit in `pal_sea_arm_description/.../arm.limits.xacro` is −125° … −140°
  (−2.18 … −2.44 rad) depending on the arm variant, and the QP prefers the URDF soft limits and shrinks them by 0.01 rad;
  I did not resolve which variant/soft limit applies, but −2.35 rad is at that edge. The **joint-4 joint-limit dual ≈0.045 from ~5 s onward** says
  the row is binding: without it the QP would command joint 4 further toward the limit. So in this run the elbow is pinned at its limit while the
  hand still has ~13 cm to go. That is a hard constraint acting *in addition to* the cheap slack, and it may mean part of the target is
  hard to reach in this elbow configuration. I did not quantify how much of the slowness it explains; the error does keep shrinking, so the arm is not fully blocked.
* **Run 101437.** All joint-limit duals are 0, but the **collision dual is ≈0.3 for the entire run and the minimum distance is exactly 0.030 m,
  the configured `cbf_safety_margin`**, from $t=0$. At $D=m_0$ the row forbids any motion that shortens that pair's distance.
  Some pair is parked on the margin and its row is active all the time. Which pair is unknown. The constructor's
  "deep collision" log only prints for $D<m_0$, so it may be silent here. This could add to, or dominate, the slowness of run 101437.
* **Left arm drift** (run 101437): consistent with the scalar CLF plus $v\propto JJ^\top\bar e$ (3.4) rather than a hard constraint
  (no joint-limit dual is active), but not verified.

How to tell the two apart: $\delta/\gamma=1/(1+\rho)$ holds *only if the CLF row is the only active row on those joints*. If, in the same
tick, a hard row also has a non-zero dual on the joints the hand needs, the CLF row is being blocked rather than merely cheap.
A one-shot experiment (temporarily disabling the collision rows, or comparing against the QP solved with only the CLF rows) would settle it.

### 4.7 Established vs. inferred

* **Established from code:** all weights, the row forms, the $\tanh$ saturation, $\gamma=kV$, the scalar-row structure, the hard/soft split,
  and (by numerical check on one row) the closed form for $\delta/\gamma$ and the speed.
* **Established from plots:** $\delta\approx\gamma$ on the hand rows; $\gamma$ reproduces from the error; the plant follows the command;
  motion in the tail is 1–4 mm/s.
* **Established from plots (hard constraints):** run 100500 has right joint 4 pinned at ≈ −2.35 rad with an active joint-limit dual; run 101437 has
  an active collision dual and the minimum distance parked at exactly 0.030 m.
* **Inferred:** $\sigma\approx0.16$ (fitted to one speed value). How much of the slowness the joint-4 limit (run 100500) and the parked collision pair
  (run 101437) account for is unknown, and so is which collision pair it is.
* **Not done:** no closed-loop run, no reproduction with the real 21-joint CasADi/OSQP problem, no recorded raw data (the analysis used the PDFs).

### 4.8 After raising the slack price ($W_s=1000\to10000$): why a residual error remains

The working tree now has $W_{sp}=10^4$, $W_{sR}=5000$. Since $\rho\propto W_s$, every speed in the slack regime rises about tenfold.
That is the improvement you saw. But $\rho$ still contains $\lVert\bar e\rVert^{2}$, so the *shape* of the approach is unchanged.
There is a **crossover error**

$$
e^\ast=\sqrt{\frac{w_v+w_p}{W_s\,\sigma^{2}}}\qquad(\text{where }\rho=1)
$$

Above $e^\ast$ the row is roughly enforced (exponential, $v\approx K\lVert\bar e\rVert$). Below it the approach is cubic again.
A tenfold larger $W_s$ lowers $e^\ast$ only by $\sqrt{10}$. Each cell below is "$\sigma=0.16$ / $\sigma=0.6$"
(`python3 docs/clf_slack_model.py` prints this table):

| $W_s$ | crossover $e^\ast$ | 13 cm → 1 cm | 13 cm → 5 mm |
|---:|---|---|---|
| $10^3$ | 48 cm / 13 cm | 297 s / 22 s | 1014 s / 73 s |
| $10^4$ | 15 cm / 4.1 cm | 30 s / 3 s | 102 s / 8 s |
| $10^5$ | 4.8 cm / 1.3 cm | 4 s / 1 s | 11 s / 2 s |
| $10^6$ | 1.5 cm / 0.4 cm | 1 s / 1 s | 2 s / 1 s |

At $W_s=10^4$, $\sigma=0.16$ the model gives 0.20 mm/s at 1 cm (time constant $e/v\approx49$ s), 190 s at 5 mm and about 1200 s at 2 mm.
In the slack regime $\dot e=-\beta e^3$, so $e(t)=e_0/\sqrt{1+2\beta e_0^2t}$: the time to reach $e$ grows like $1/e^2$,
and accepting half the residual error costs four times the time. **No finite $W_s$ removes this; it only moves it to smaller errors.**
Making $\rho=1$ at 5 mm needs $W_s=w/(\sigma^2e^2)\approx9\times10^6$ ($\sigma=0.16$) or $7\times10^5$ ($\sigma=0.6$).

A check on data you already have: in run 100500 the left arm sat at a 7.8 mm error for 30 s ($0.0078\to0.0076$ m in fig7, joint speeds
of order $10^{-5}$ rad/s in fig1) with $W_s=1000$. The model predicts 0.010 mm/s for $\sigma=0.16$ and the observed rate is ≈0.005 mm/s.
An 8 mm error that "just sits there" is what this regime produces. At $W_s=10^4$ the same error would move about ten times faster (≈0.1 mm/s), which is still
a time constant of ~75 s for $\sigma=0.16$.

**Other things that leave a residual, and can look the same in the plots:**

1. **Weak directions of $J$.** The row is scalar and the cost is on joint speed, so the hand moves along $JJ^\top\bar e$ (3.4). The error component
   along a low-gain direction of $J$ moves in proportion to that gain, and the row's $\rho$ is small there through $\sigma$. One component can stay almost frozen while
   the others converge: run 101437, right arm, $e_x\approx+0.017$ m unchanged for 20 s while $e_z$ closes. Consistent with this; I did not compute the Jacobian.
2. **The orientation row.** Same law with $W_{sR}$ and $\lVert\bar e_R\rVert$ in rad (the shared `eps_err` = 0.05 also caps it at 0.05 rad). The right-arm quaternion
   error stays at ≈0.02 (≈0.04 rad) from ~10 s to the end in both runs. It shares the 7 joints with the position row. I did not model it, because the angular gain $\sigma_R$ is unknown.
3. **Binding hard constraints** give a *floor*, not a slow tail: right joint 4 at its limit (run 100500), a collision pair parked on the 0.03 m margin (run 101437).
   No weight helps the part of the error that points into a binding constraint.
4. **Solver resolution at mm scale (not tested).** The row is of size $\gamma=5\bar e^2$: $4.5\times10^{-5}$ at 3 mm and $2\times10^{-5}$ at 2 mm, while OSQP runs with
   `eps_abs = eps_rel = 1e-5`. Below a few mm the row is at the solver's own tolerance, so it may not be resolved (a dead-band). `polish` may reduce this.

**How to tell which one is acting in your new run** (I could not find new plots; the newest folders are the two analysed ones):

* Early in the move, $\delta/\gamma=1/(1+\rho)$ should now be below 1: 0.91 ($\sigma=0.16$) to 0.41 ($\sigma=0.6$) at 13 cm. In the tail it should be back at ≈1.
  That is the cubic regime, and the limit is the formulation, not the weights.
* A collision or joint-limit dual that is non-zero in the tail points to cause 3.

What removes the tail is not a bigger $W_s$ but a row whose strength does not fall with the error, i.e. the normalised row of section 6.

---

## 5. Parameter map

| Knob | Where | Now | Effect |
|---|---|---:|---|
| $w_v$, $w_p$ | `qp_controller.cpp:626-627` | 5, 1 | steady-state joint-speed price; $\rho\propto1/(w_v+w_p)$ |
| $w_d$ | `:628` | 20 | smoothing/lag only |
| $W_{sp}$, $W_{sR}$ | `:633-634` | 10000, 5000 (was 1000, 500) | $\rho\propto W_s$; see 4.8 |
| `clf_k_gamma_pos/rot` | YAML | 10 / 10 | $K=k/2$; speed $\propto k$ in the slack regime |
| `eps_err` | YAML | 0.05 | saturation of $\bar e$ (per component) |
| `clf_gamma_type` and atan gains | YAML | constant | atan ≈ linear with $k_1k_2=60$ |
| `head_tracking_clf_gamma_*`, slack weights, saturations | YAML | 1.0; 10000/5000; 0.20 m/0.35 rad | head rows only |
| joint-limit $\alpha$ | `:1368` | 0.5 | approach rate to joint limits |
| 0.01 rad limit shrink | `:407-409` | 0.01 | margin on joint limits |
| `cbf_alpha`, `cbf_safety_margin`, `cbf_k_brake`, `cbf_detection_horizon` | `simulation.launch.py:326-329` | 0.5, 0.03, 0.5, 0.20 | collision rows |
| `control_rate_hz` | param default | 100 | QP tick rate |
| `use_vision` | launch default | false | vision rows vacuous |

Only the last five rows are ROS parameters you can change without recompiling. The three cost-weight groups
$w_v/w_p$, $w_d$ and $W_s$ are hard-coded.

---

## 6. How a formulation change would relate to this (not implemented)

The problem in section 4 is a **scale** problem: the row's strength is $\propto e^2$ against a fixed slack price.

**The change, exactly.** Today (`qp_controller.cpp:703-705`, position row; the other three are identical):

$$
\bar e^\top\big(Ju-v_d\big)+\tfrac k2\lVert\bar e\rVert^2\;\le\;\delta,\qquad \text{cost }\tfrac12W_s\,\delta^2 .
$$

Divide the row by the positive scalar $n=\lVert\bar e\rVert$ and rename the slack $\delta'=\delta/n$:

$$
\underbrace{\hat e^\top\big(Ju-v_d\big)}_{\text{hand speed toward the target}}+\underbrace{\tfrac k2\lVert\bar e\rVert}_{K\lVert\bar e\rVert}\;\le\;\delta',
\qquad \hat e=\bar e/\lVert\bar e\rVert,\qquad \text{cost }\tfrac12W_s'\,\delta'^2 .
$$

Read it as: "the hand's velocity component along the direction to the target must be at least $K\lVert\bar e\rVert$ (a proportional law, $K=k/2=5\ \mathrm{s^{-1}}$);
$\delta'$ is how many m/s you may fall short." The feasible set of $u$ is **identical** to the old row. Only the *price* of violating it
changes: $\tfrac12W_s\delta^2=\tfrac12\,(W_s\lVert\bar e\rVert^2)\,\delta'^2$, so **the current formulation is the normalised row whose slack price in m/s units
is $W_s\lVert\bar e\rVert^2$**, which falls to zero as the error shrinks. The change makes that price a constant $W_s'$.

In the code only the four hand rows change (the head rows may be treated the same way). $n$ depends only on the parameter $\bar e$ (`e_clf_sym`),
so the rows stay affine in $(u,\delta)$ and it is still a QP. To avoid dividing by zero use a smoothed norm $n=\sqrt{\lVert\bar e\rVert^2+\eta^2}=\sqrt{2V+\eta^2}$ with $\eta\approx1$ mm:

```cpp
MX n_pos_left = sqrt(2.0 * V_pos_left + eta * eta);            // smoothed ||e_bar||
g.push_back((V_dot_pos_left + gamma_clf(lambda_pos_left, V_pos_left, k2_pos)) / n_pos_left
            - delta_pos_left);                                  // delta_pos_left is now in m/s
```

**It is still a CLF constraint, three equivalent ways** (the first two are exact; the third I checked numerically: same $u$, and $\delta=n\,\delta'$ to 16 digits):

1. *The hard condition is untouched.* The set $\{u:\ \dot V+\gamma(V)\le0\}$ is unchanged by dividing by a positive $n$. Only the relaxation is rescaled: $\dot V\le-\gamma(V)+n\,\delta'$.
2. *It is the CLF for another Lyapunov function.* With $V=\tfrac12V_2^2$, $V_2=\lVert\bar e\rVert$, the condition $\dot V\le-kV$ is exactly $\dot V_2\le-\tfrac k2V_2$.
   With the smoothed norm, $V_\eta=\sqrt{\lVert\bar e\rVert^2+\eta^2}-\eta$ is positive definite and $C^1$, and the row reads
   $\dot V_\eta+\gamma_\eta(V_\eta)\le\delta'$ with $\gamma_\eta(V_\eta)=\tfrac k2\,V_\eta\,\dfrac{V_\eta+2\eta}{V_\eta+\eta}$,
   which is class $\mathcal K_\infty$ ($\gamma_\eta(0)=0$, $\gamma_\eta'=\tfrac k2(1+\eta^2/(V_\eta+\eta)^2)>0$). In both limits $\lVert\bar e\rVert$ decays at rate $K=k/2$.
3. *Leave the CLF row exactly as coded* ($V=\tfrac12\lVert\bar e\rVert^2$, $\gamma=kV$, $\delta$) and change **only the slack price** to $W_s'/(\lVert\bar e\rVert^2+\eta^2)$.
   This gives the same optimum as the normalised row. It is the least intrusive form, at the cost of a parameter-dependent Hessian in the objective
   (I have not checked that the CasADi `qpsol` build accepts that; the normalised row avoids the question).

What is a design choice in any soft CLF-QP is the price of the slack. A constant $W_s$ is no more canonical than $W_s'/\lVert\bar e\rVert^2$. Note also that with the current
$\delta\approx\gamma$ the row is *not* enforcing $\dot V\le-\gamma(V)$ in practice (the decrease is 97–99 % relaxed away). The normalised price restores most of it
($\delta'/c'\approx0.19$ at large error for $\rho'=4.3$), but it is still a soft constraint, so no Lyapunov guarantee holds where $\delta'>0$.

Consequences: the weights `weight_slack_pos/rot` change **units** and must be re-tuned (the old 10000/5000 are not comparable);
the slack topics and the CLF Lagrange multipliers change scale, so in fig2 compare $\delta'$ with $K\lVert\bar e\rVert$ instead of $\delta$ with $\gamma$;
and the row is now of size $K\lVert\bar e\rVert$ (about 0.015 at 3 mm) instead of $K\lVert\bar e\rVert^2$, which also removes the OSQP-tolerance issue of 4.8 item 4.

**Result.** With $\rho'=W_s'\sigma^2/w$, which has **no** $\lVert\bar e\rVert^2$ factor, the speed is
$K\lVert\bar e\rVert\rho'/(1+\rho')$ at every error size, i.e. exponential convergence. With $W_s'=1000$ the same model predicts
13 cm → 5 mm in about **1.0 s ($\sigma=0.16$) or 0.85 s ($\sigma=0.6$)** instead of 1014 s or 73 s (`docs/clf_slack_model.py`).
With the smoothed norm, $\rho'$ is multiplied by $\lVert\bar e\rVert^2/(\lVert\bar e\rVert^2+\eta^2)$: the exponential law holds down to about $\eta/\sqrt{\rho'-1}$
(≈0.5 mm for $\eta=1$ mm, $\rho'=4.3$) and only below that turns cubic. I checked this, the closed form and the slack fraction against the same numeric QP
as in 4.2 (they agree to all printed digits, for $\eta=0$ and $\eta=1$ mm).
The trade-offs: the demanded speed becomes $K\varepsilon=0.25$ m/s along a 1-D error (the `tanh` cap), which needs joint speeds of
$v/\sigma\approx1.5$ rad/s at $\sigma=0.16$ (the joint-velocity box or the slack then limits it); near singularities
($\sigma\to0$) the row is still relaxed by slack, which is the graceful behavior you want there.
A starting value for the new weight: choose $\rho'=W_s'\sigma^2/w\gtrsim5$ at the smallest gain you care about,
i.e. $W_s'\gtrsim5w/\sigma^2\approx1200$ for $\sigma=0.16$ and $\approx12000$ for $\sigma=0.05$.
The other route is to keep the row and raise $W_s$ by $10^{2}$–$10^{4}$ (section 4.3), which makes the problem badly scaled for OSQP.
Neither would fix a blocking hard constraint (section 4.6).

---

## 7. Inconsistencies I found between code, config and docs

1. **Dead YAML keys.** `qp_controller_sim.yaml` sets `joint_velocity_source`, `joint_velocity_filter_cutoff_hz`,
   `joint_velocity_estimator_max_dt`, `joint_velocity_message_limit_scale`, `joint_velocity_message_uncertainty`,
   `joint_velocity_estimate_uncertainty`. The production `qp_controller.cpp` reads none of them (it reads only `control_rate_hz`,
   `joint_velocity_uncertainty` (default 0.03, not the YAML's `..._message_uncertainty` name) and `vision_velocity_robust_margin`).
   `jointStateCallback` (`:1840-1919`) uses raw `/joint_states.velocity`. These keys belong to the archived diagnostic build.
   The velocity is used only by the vision-CBF disturbance term and by the collision constructor's predictive braking margin, not by the hand CLF rows.
2. **Slack weights.** The archived formulation doc lists hand-row slack prices 10000/5000. Production at `HEAD` had **1000/500**
   (`:633-634`), which is what the two analysed runs used. The working tree now has 10000/5000, i.e. it matches the archived doc.
3. **`use_vision`.** The YAML says `true`; the simulation launch default is `false` and takes precedence.
4. **fig9 bottom panel** ($\gamma/V=10$) is a constant by construction in `constant` mode, not a measurement of convergence.
5. **fig2 "Box Constraints"** are the joint-limit CBF duals, not the velocity box.
6. **`k_manip = 0`**: the manipulability gradient is computed and published every tick but does not enter the QP.

---

## 8. Symbols

| Symbol | Meaning |
|---|---|
| $u$, $u^-$ | joint-velocity command (21), previous command |
| $J$ | hand Jacobian, $6\times7$ per arm (world-aligned) |
| $e$, $\bar e$ | pose error (current − desired), and its per-component `tanh`-saturated version |
| $V=\tfrac12\lVert\bar e\rVert^2$ | CLF value; $\dot V=\bar e^\top(Ju-v_d)$ (implemented form) |
| $\gamma(V)=kV$ | requested decrease rate ($k=10$) |
| $K=k/2$ | resulting error rate when enforced (5 s⁻¹) |
| $\delta$ | slack (constraint relaxation), price $\tfrac12W_s\delta^2$ |
| $w=w_v+w_p$ | steady-state joint-speed weight (6); $w_d$ is the smoothing weight (20) |
| $a=J^\top\bar e$ | sensitivity of $\dot V$ to $u$ |
| $\sigma=\lVert J^\top\hat e\rVert$ | Jacobian gain along the error direction $\hat e=\bar e/\lVert\bar e\rVert$ |
| $\rho=W_s\lVert a\rVert^2/w$ | slack price vs. joint-speed price; $\delta/\gamma=1/(1+\rho)$ |
| $h$, $\alpha$ | barrier function and its class-K gain |
| $D_j$, $m_0$, $k_b$ | pair distance, static margin (0.03 m), braking look-ahead (0.5 s) |
| $\lambda$ | dual multiplier of a row (its price) |
