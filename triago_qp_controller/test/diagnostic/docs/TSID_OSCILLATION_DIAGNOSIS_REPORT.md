# QP--CBF--TSID oscillation investigation

**Status date:** 2026-08-10  
**Current operating decision:** keep `joint_state_broadcaster` at its default
50 Hz rate.  
**Scope:** this report consolidates the hypotheses, experiments, mathematical
interpretation, rejected explanations, and remaining uncertainties developed
throughout the QP/CBF diagnostic investigation.

The mathematical details of the optimizer and collision constructor are in
[`QP_CBF_MATHEMATICAL_FORMULATION.md`](QP_CBF_MATHEMATICAL_FORMULATION.md).
The commands and telemetry schemas are in [`DIAGNOSTICS.md`](DIAGNOSTICS.md).

## 1. Executive conclusion

The evidence does **not** support a single defective component. It supports a
two-layer sampled-data mechanism:

1. The geometric collision CBF is the element that **excites the large
   oscillation**. Joint motion changes collision distance $h(q)$; this changes
   the scalar CBF bound $d$; the hard QP constraint then changes the joint
   velocity command. At 100 Hz this path can alternate on every sample.
2. The downstream TSID/simulation position-command loop has a lightly damped
   **period-two mode** at the 100 Hz TSID Nyquist frequency, 50 Hz. Once strongly
   excited, this mode can persist even when the QP applies exactly zero command.

The resulting loop is

```text
q_k -> collision geometry h(q_k) -> CBF bound d_k
    -> hard-constrained QP command u_k -> TSID/simulation -> q_(k+1).
```

At a 100 Hz QP rate, the observed limit cycle has the form

$$
q^+\rightarrow h^+\rightarrow d^+\rightarrow u^+
\rightarrow q^-\rightarrow h^-\rightarrow d^-\rightarrow u^-
\rightarrow q^+.
$$

The QP is therefore involved in generating the large alternating command, but
the static QP formulation is not numerically unstable and the QP is not the
only dynamic element. The collision CBF supplies the state-dependent forcing;
the TSID/simulation loop supplies a downstream mode that is particularly
sensitive to sample-alternating inputs.

Returning the state broadcaster to its original 50 Hz rate makes the QP run at
50 Hz because the QP is joint-state-callback driven. Each QP command is then
held for two 100 Hz TSID cycles. This strongly attenuates excitation of the
TSID period-two mode and removes the visible oscillation. It does not prove
that the downstream mode is gone: the latest recording retains approximately
$0.10$ mrad peak-to-peak alternation in the TSID commanded position, which a
50 Hz `/joint_states` stream largely aliases out.

## 2. Current architecture

The simulation currently contains three distinct rates:

| Element | Nominal/effective rate | State source or trigger |
|---|---:|---|
| ros2_control controller manager and TSID | 100 Hz | Direct ros2_control position/velocity state interfaces |
| `joint_state_broadcaster` | 50 Hz | Copies state interfaces to `/joint_states` |
| QP | 50 Hz | One solve in every `/joint_states` callback |
| CBF constructor | 200 Hz | Timer; reads the latest cached `/joint_states` state |

TSID does not subscribe to `/joint_states`. It reads the ros2_control state
interfaces directly in `TsidVelocityControl::getActualState()`. Consequently,
changing the broadcaster rate changes the QP/CBF observation and QP command
rate, but does not directly change TSID's own state-feedback rate.

At the current 50 Hz broadcaster rate, the outer and inner rates are related by

$$
T_{QP}=20\ \mathrm{ms},\qquad T_{TSID}=10\ \mathrm{ms}.
$$

The applied outer command has the sequence

$$
u_0,u_0,u_1,u_1,u_2,u_2,\ldots
$$

on the 100 Hz TSID grid. This two-sample hold has the discrete factor

$$
1+z^{-1},
$$

which is zero at the TSID period-two mode $z=-1$. This is why the default
50/100 Hz rate relationship strongly reduces the QP's ability to excite a
$+,-,+,-$ TSID response.

The 200 Hz CBF timer does not provide 200 Hz state information. With a 50 Hz
state source it nominally evaluates four times per new $q$ sample, usually
repeating collision geometry calculated from an unchanged configuration.

## 3. Why safety priority does not prevent the limit cycle

For collision pair $i$, the active hyperplane constructor evaluates distance
$h_i(q)$ and gradient $g_i(q)=\nabla h_i(q)$. With selected state velocity
$v_s$, it forms

$$
\dot h_i=g_i^Tv_s,
$$

$$
m_{\mathrm{dyn},i}=m+k_{\mathrm{brake}}\max(0,-\dot h_i),
$$

$$
d_i=\alpha\left(h_i-m_{\mathrm{dyn},i}\right),
\qquad H_i=-g_i^T,
$$

and the QP enforces the hard row

$$
H_i u\le d_i.
$$

The arm CLFs are soft, while the collision row is hard. The measurements did
not show persistent hard-row infeasibility. Safety is therefore being given
priority as intended.

However, $d_i\ge0$ does **not** mean that the only safe command is a command
away from the barrier. It permits some approach velocity:

$$
-g_i^Tu\le d_i
\quad\Longleftrightarrow\quad
\dot h_{i,u}=g_i^Tu\ge-d_i.
$$

When $h_i>m_{\mathrm{dyn},i}$, a target, posture, or minimum-velocity objective
may therefore select a command back toward the barrier while still satisfying
the CBF. At the next sample, the smaller distance reduces $d_i$ and the hard
row requests a stronger correction. A memoryless continuous-time CBF
inequality does not by itself create a stationary standoff target or add
damping to a sampled downstream period-two mode.

This resolves the apparent contradiction: the QP can be safe at every sampled
optimization and still participate in an oscillatory closed loop.

## 4. Investigation chronology and what each step established

### 4.1 Controlled QP startup and the normal-output bag

The first change added a launch gate so the simulation could settle, recording
could start, and the QP could then be enabled from another terminal. The
normal-output recording confirmed that the visible motion appeared when the QP
collision response became active rather than being an unrelated simulation
startup transient.

**Established:** QP activation and collision activation are temporally related
to the onset.  
**Not established:** whether the QP command, CBF input, or downstream TSID was
the root dynamic mechanism.

### 4.2 Velocity-source substitution (`case6_qp_command_velocity`)

The diagnostic QP and CBF were changed to use the QP-command velocity instead
of `JointState.velocity`. This tested the hypothesis that a noisy or inconsistent
velocity field was creating the oscillation.

The oscillation was not eliminated.

**Conclusion:** raw `JointState.velocity` is not necessary for the phenomenon.
Velocity-source quality can change the dynamic braking margin and amplitude,
but it is not the primary cause.

### 4.3 Open-loop TSID command replay (`case7` and `case8`)

The feedback QP was removed from the command path and two recorded command
patterns were replayed directly to TSID:

- `case7_tsid_replay_constant`: a constant command representative of the QP
  operating point;
- `case8_tsid_replay_alternating`: a command alternating between the two QP
  branch values at 100 Hz, producing a 50 Hz component.

The constant replay remained visually smooth, while the alternating replay
produced visible oscillation.

**Conclusion:** TSID/simulation is highly sensitive to the alternating command
component. A mean command alone is insufficient to reproduce the behavior.
This was the first strong evidence that temporal command structure, not simply
command magnitude, matters.

### 4.4 Alternating replay with TSID derivative gain removed (`case9`)

The alternating replay was repeated with the relevant TSID derivative gain set
to zero. This tested whether a conventional $K_d$ term alone created the
alternation.

The test did not overturn the alternating-input sensitivity.

**Conclusion:** the behavior cannot be assigned solely to the exposed TSID
derivative gain. Other elements of the internally integrated TSID position
path, position command interface, and sampled simulation response remain in
the downstream loop.

### 4.5 Safety-margin experiment (`case10_qp_margin_10mm`)

Using a 10 mm CBF safety margin removed the visible oscillation in that
operating condition.

**Conclusion:** moving the equilibrium/constraint operating point can avoid
strong excitation. This is a useful tuning observation, not a root-cause cure:
a different obstacle, target, or collision geometry could place the system
back in the sensitive regime.

The current source tree should not be confused with that isolated run: the
standard launch currently specifies a 30 mm collision safety margin.

### 4.6 Full mathematical audit and diagnostic telemetry

The QP and active `solveHyperplane()` CBF path were reconstructed term by term.
Static plots were added for the decision vector, state and velocity sources,
cost decomposition, slacks, residuals, multipliers, collision-pair identity,
distance, normal, nearest points, gradients, $H$, $d$, and source timing.

This established two important formulation facts:

1. Collision rows are hard constraints; arm CLFs use penalized slacks.
2. The active collision constructor passes $H(q)$ and $d(q,v_s)$ to a
   memoryless velocity QP. The QP does not predict or control the complete
   downstream TSID state transition.

### 4.7 Aligned velocity-source tests

The diagnostic QP was made the single selector of `joint_state`,
`position_derivative`, or `qp_command` velocity. The exact selected vector was
passed to the diagnostic CBF so the two nodes could not silently use different
providers.

The oscillation still appeared when the providers were aligned.

**Conclusion:** QP/CBF velocity-provider mismatch was a real architectural
ambiguity, but it is not required for the oscillation.

### 4.8 Reduced CLF slack penalties

Arm position and rotation slack weights in the diagnostic QP were reduced to
$1000/500$. This allowed target tracking to yield more readily to collision
safety.

The change affected cost sharing and command amplitude but did not eliminate
the mechanism.

**Conclusion:** excessive CLF pressure is not the root cause. Lower slack
weights can improve compromise and tuning, but cannot remove an oscillation
that also occurs without the CLFs. The current production QP still uses
$10000/5000$; the $1000/500$ values are in the diagnostic controller.

### 4.9 Collision-CBF stage localization

The QP was constructed cumulatively from minimal stages. The visible
oscillation appeared when the geometric collision-CBF rows were introduced;
the earlier velocity, damping, posture, arm-CLF, and joint-limit stages did not
reproduce it by themselves.

**Conclusion:** the collision-CBF state-dependent constraint is necessary to
excite the large behavior in the tested scene.

### 4.10 Dynamic hyperplane, static hyperplane, and KS/static methods

The collision constructor was tested with:

- dynamic hyperplane margin;
- hyperplane with $k_{\mathrm{brake}}=0$;
- the alternative static-margin aggregate/KS path.

An initial `std::bad_function_call` in the diagnostic CBF timer was an
implementation error caused by callback lifetime/type handling; it was fixed
and was unrelated to the physical oscillation.

Oscillatory behavior was not exclusive to the dynamic braking term or a single
collision solver.

**Conclusion:** the rectified approach-velocity margin and the choice of
hyperplane versus aggregate geometry may modify the signal, but neither is a
necessary root cause. The common element is a state-dependent collision bound
fed into the QP.

### 4.11 Test of whether collision geometry was jumping incorrectly

For individual collision pairs, the measured distance increment was compared
with its differential prediction:

$$
\Delta h_{\mathrm{pred}}=\nabla h(q_k)^T\Delta q_k.
$$

For representative pair IDs 31 and 140:

- correlation between measured and predicted $\Delta h$ exceeded
  $0.999999999999$;
- RMS prediction error was approximately $10^{-9}$ m;
- collision-normal variation was approximately $4\times10^{-9}$;
- the same pair's distance alternated by approximately $0.63$--$0.64$ mm.

The minimum-pair identity changed in only about 10.8% of diagnostic CBF
samples, while the alternation persisted inside individual pair identities.

**Conclusion:** FCL geometry was smooth and internally consistent. The apparent
`h` discontinuity was an effect of an approximately 2.786 mrad cycle-to-cycle
joint-position alternation, not erroneous closest-feature jumping. Pair
switching can add nonsmoothness, but was not the primary mechanism in this
run.

### 4.12 Test of whether $H$ or $d$ moved the QP solution

In the steady aggregate/static diagnostic run, the change in the scalar bound
was compared with the command effect of changing row direction:

$$
\operatorname{RMS}(\Delta d)=5.62\times10^{-4},
$$

$$
\operatorname{RMS}(\Delta H\,u)=2.63\times10^{-6}.
$$

The scalar-bound change was therefore approximately 214 times larger. Locally,
the command change satisfied

$$
H_{k-1}(u_k-u_{k-1})\approx d_k-d_{k-1}.
$$

**Conclusion:** the dominant QP forcing path is

$$
q_k\rightarrow h(q_k)\rightarrow
d_k=\alpha(h_k-m)\rightarrow u_k,
$$

not a discontinuous rotation or corruption of $H$.

### 4.13 CBF $\alpha$ sweep

The class-$\mathcal K$ gain was reduced in controlled tests. Because

$$
d=\alpha(h-m),
$$

reducing $\alpha$ reduced the alternating bound/command forcing and changed
whether a row visibly switched between binding and free. The oscillatory
sampled feedback was not eliminated merely by removing obvious active-set
switching.

**Conclusion:** $\alpha$ is an amplification and recovery-rate tuning knob,
not the sole cause. At $\alpha=0.25$, binding/free switching was an observable
consequence of the limit cycle, but it was not required for the underlying
sampled feedback mechanism. Smaller $\alpha$ also permits slower recovery
toward the safe set, so smoothness cannot be tuned independently of safety
transient performance.

### 4.14 Removal of arm CLFs and minimal collision-only QP

The four arm CLF rows were first removed while retaining velocity, damping,
posture, bounds, joint limits, and collision CBFs. A stricter
`collision_only` stage then retained only velocity magnitude,
previous-applied-command damping, joint limits, and collision CBFs.

Both configurations still oscillated.

**Conclusion:** conflict between collision CBFs and target-tracking CLFs is not
necessary. The sampled collision-CBF--QP--TSID loop is sufficient. CLFs and
their slack penalties can affect amplitude and operating point, but are not the
fundamental source.

### 4.15 Zero-command causal gate

In the decisive downstream-persistence test, the minimal collision QP was
allowed to excite the oscillation. After 25 seconds, the diagnostic node kept
solving but applied exact zero vectors to every TSID command topic. Computed
and applied commands were recorded separately.

The period-two position/TSID-command response persisted after the applied QP
command became exactly zero. At the earlier 100 Hz state/QP configuration its
estimated pole magnitude was approximately

$$
|p|=0.9999911\quad\text{per 10 ms step},
$$

corresponding to a very long fitted decay time of roughly 1125 simulation
seconds.

**Conclusion:** after excitation, a downstream TSID/simulation mode can sustain
the alternation without continuing QP forcing. The QP is the exciter of the
large mode, but continued nonzero QP output is not necessary for short-run
persistence.

### 4.16 TSID configured-rate experiment

The TSID controller YAML `update_rate` was temporarily changed from 1000 to
100 while the effective controller-manager rate remained 100 Hz. The observed
period-two pole did not materially move. The YAML was then returned to its
default value.

**Conclusion:** the exposed TSID configured-rate value was not the decisive
timing parameter in this simulation. The effective controller-manager update,
the internal integration/position command path, and the QP observation/command
rate are more relevant.

### 4.17 Return to the default 50 Hz joint-state broadcaster

The latest bag, `case_joint_state_broadcaster_50Hz`, records the default
multirate architecture:

- `/joint_states`: 50 Hz;
- QP solve and applied-command updates: 50 Hz;
- TSID internal/current-command and commanded-position outputs: approximately
  100 Hz.

The visible oscillation disappeared. Quantitatively:

- the former 100 Hz-QP period-two position amplitude was about 2.74 mrad
  peak-to-peak;
- the remaining TSID commanded-position component was about 0.098 mrad on the
  left and 0.096 mrad on the right;
- this is about a factor of 28, or 96%, reduction;
- the residual is still concentrated at the TSID Nyquist frequency, 50 Hz;
- it persists after the QP applied command is exactly zero;
- `/joint_states` largely misses it because sampling a 50 Hz alternation at
  50 Hz observes one parity and aliases the component toward DC.

**Conclusion:** the 50 Hz setting gives genuine attenuation through the
two-TSID-cycle command hold, combined with observation aliasing. The lack of
visible motion is real and operationally useful, but `/joint_states` alone
cannot prove that every inter-sample oscillation vanished.

## 5. Hypothesis ledger

| Hypothesis | Current status | Evidence |
|---|---|---|
| Raw `JointState.velocity` causes the oscillation | Rejected as necessary cause | Command-velocity and aligned-source tests still oscillated |
| QP and CBF using different velocity sources is the root cause | Rejected as necessary cause | Exact shared diagnostic velocity still reproduced behavior |
| FCL collision geometry jumps incorrectly | Strongly rejected for analyzed pairs | Differential prediction matched measured $\Delta h$ to about $10^{-9}$ m RMS |
| Switching between closest collision pairs is primary | Rejected for analyzed run | Same pair alternated continuously; minimum pair changed only about 10.8% of samples |
| Rotation/change of $H$ dominates | Rejected | $\Delta d$ effect was approximately 214 times larger than $\Delta H\,u$ |
| Dynamic $k_{\mathrm{brake}}$ margin is necessary | Rejected | Static-margin methods also reproduced oscillatory behavior |
| CLF--CBF conflict is necessary | Rejected | `collision_no_clf` and `collision_only` still oscillated |
| High CLF slack weights are the root cause | Rejected | Lower $1000/500$ weights did not remove mechanism; CLF-free test still oscillated |
| High $\alpha$ is the sole cause | Rejected | Lowering it scales forcing and switching but does not remove the sampled loop |
| QP active-set switching is the fundamental cause | Reclassified as consequence/amplifier | Oscillation can remain without obvious binding/free alternation |
| Collision CBF is necessary to excite the large oscillation in the tested scene | Supported | Stage-by-stage QP became oscillatory when collision CBF was added |
| Alternating QP commands excite TSID | Strongly supported | Constant replay smooth; alternating replay oscillatory |
| TSID/simulation contains a persistent period-two mode | Strongly supported | Alternation persisted after exact zero-command gate |
| 50 Hz QP attenuates the mode by holding commands for two TSID cycles | Strongly supported | About 28-fold reduction in latest bag |
| 50 Hz `/joint_states` proves the mode is absent | Rejected | Residual 50 Hz component exists in 100 Hz TSID output and aliases in `/joint_states` |

## 6. Present state of knowledge

### Confirmed with high confidence

1. The large oscillation requires the collision-CBF stage in the tested
   scenario.
2. The collision geometry itself is smooth; $h$ follows the alternating joint
   state correctly.
3. Changes in the scalar CBF bound $d$ dominate changes in row direction $H$.
4. Arm CLFs, high slack weights, velocity mismatch, and dynamic braking margin
   are not individually necessary.
5. A 100 Hz alternating command is sufficient to excite a strong 50 Hz TSID
   response; a constant command is not.
6. The downstream mode can persist after the QP applies zero.
7. The default 50 Hz QP rate strongly suppresses excitation by repeating each
   command over two TSID cycles.

### Probable interpretation

The collision CBF closes a sampled position-to-command feedback loop around an
inner TSID position-command implementation that has weak damping at $z=-1$.
The CBF is not violating safety; rather, its state-dependent hard bound turns
small alternating position motion into alternating admissible-command limits.
At 100 Hz the QP can reinforce that exact mode. At 50 Hz it cannot efficiently
generate the required sample-by-sample sign alternation.

### Not yet proven

1. The exact internal TSID/simulator equation or component responsible for the
   nearly undamped $z=-1$ pole. The evidence localizes it downstream but does
   not identify one line of TSID code, one gain, or one Gazebo position-interface
   behavior as the sole source.
2. Whether the roughly 0.10 mrad residual at the default rates is a harmless
   numerical/position-interface ripple under all robot configurations.
3. Worst-case sampled safety performance at a 50 Hz QP rate for fast approach
   velocities and different collision geometries.
4. Whether a temporally regularized 100 Hz QP could retain 100 Hz safety
   responsiveness without exciting the downstream mode. This idea was
   discussed but is not part of the current operating decision.

## 7. Current configuration and operational interpretation

The chosen current behavior is to retain the original 50 Hz
`joint_state_broadcaster`. Since the QP solves inside the joint-state callback,
this also retains a 50 Hz QP.

This is consistent with the architecture that existed before the oscillation
became prominent and explains why the phenomenon may not have appeared during
initial QP development. Increasing the broadcaster to 100 Hz did more than
improve measurement resolution: it doubled the QP feedback/command rate and
enabled direct excitation of the 100 Hz TSID period-two mode.

The practical interpretation is:

- **Visible behavior:** currently smooth in the tested scene.
- **Large QP-induced oscillation:** strongly suppressed.
- **Residual downstream ripple:** approximately 0.10 mrad in the latest run.
- **Safety:** still enforced by hard CBF rows at QP samples, but the 20 ms
  outer-loop period and message/CBF age must be considered when validating
  fast collision approaches.
- **Diagnostics:** a 50 Hz `/joint_states` bag is insufficient by itself for
  inter-sample diagnosis; retain the 100 Hz TSID command/state diagnostic
  topics in future safety-validation recordings.

## 8. Tuning implications

The experiments distinguish tuning knobs from root-cause corrections:

- **Safety margin:** changes the operating point and can avoid a sensitive
  region, but does not remove the temporal mechanism globally.
- **CBF $\alpha$:** scales allowable approach/recovery and alternating $d$;
  smaller values reduce forcing but slow recovery.
- **Slack weights:** determine how readily soft CLFs yield to safety. They do
  not change the hard CBF or remove the CLF-free oscillation.
- **Velocity source/filtering:** affects dynamic margin and prediction quality,
  but aligned alternatives did not eliminate the behavior.
- **QP rate:** is the strongest demonstrated temporal knob. The default 50 Hz
  rate creates a two-cycle hold relative to TSID and strongly attenuates the
  problematic mode.

No margin, $\alpha$, or slack value should be described as a universal cure
without checking minimum distance, recovery time, hard-row residual, and
command/position spectra in multiple collision configurations.

## 9. Recommended validation while keeping 50 Hz

The present decision does not require another architectural change. A focused
validation campaign should instead verify that the retained configuration is
safe and robust:

1. Record `/joint_states`, all three QP applied-command topics, all three TSID
   current-command topics, `/tsid_cmd_pos`, CBF pair geometry, $H$, $d$,
   residuals, multipliers, and effective parameters.
2. Test several approach directions, closest-pair identities, obstacle
   placements, and commanded speeds.
3. For each run report minimum distance, time below the requested margin,
   recovery time, maximum hard-CBF residual, solve age, and 50 Hz TSID spectral
   amplitude.
4. Treat the 100 Hz TSID telemetry, not the 50 Hz `/joint_states` topic, as the
   authoritative signal for residual period-two motion.
5. Keep production and diagnostic parameters explicitly separated. In the
   current tree the diagnostic arm slack weights are $1000/500$, whereas the
   production QP remains at $10000/5000$; the standard collision margin is
   30 mm, whereas the non-oscillating `case10` experiment used 10 mm.

## 10. Final diagnosis in one statement

> The large visible oscillation was produced by a sampled feedback interaction:
> collision-dependent changes in $h(q)$ changed the scalar hard-CBF bound $d$,
> the 100 Hz QP converted that change into an alternating velocity command, and
> this command excited a weakly damped 50 Hz period-two mode in the downstream
> TSID/simulation position path. Geometry corruption, CLF conflict, raw joint
> velocity, and a single CBF tuning parameter were excluded as necessary causes.
> Keeping the QP at its original 50 Hz rate strongly suppresses excitation by
> holding each command across two 100 Hz TSID updates, although a small residual
> TSID ripple remains and is partly hidden by 50 Hz state sampling.

