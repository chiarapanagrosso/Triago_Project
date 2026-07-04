# ProDMP processing notes

This package extracts a probabilistic DMP model from recorded demonstrations and
uses it to validate a shared-autonomy reference. The most important modeling
choice is the meaning of the ProDMP weight covariance.

## Mean trajectory and covariance are different questions

For each DTW-aligned and padded demonstration, the extractor fits a DMP weight
vector

\[
w_i \in \mathbb{R}^{D \times K}, \qquad i=1,\ldots,M,
\]

where \(D=3\) Cartesian dimensions and \(K\) is the number of basis functions.

The DBA barycenter gives a nominal geometric trajectory

\[
y_{DBA}(s),
\]

and fitting a DMP to this barycenter gives the nominal weight matrix

\[
\mu_w^{DBA} = \operatorname{Encode}(y_{DBA}).
\]

This nominal weight is the trajectory that the autonomous ProDMP reference is
intended to reproduce. In other words, the primal or nominal shared-autonomy
reference is

\[
y_{nom}(s) = y(s; \mu_w^{DBA}).
\]

The empirical arithmetic mean of the aligned demonstration weights is instead

\[
\bar{w} = \frac{1}{M}\sum_{i=1}^{M} w_i.
\]

These two weight means answer different questions:

- \(\mu_w^{DBA}\) is the DMP encoding of the geometric DBA template.
- \(\bar{w}\) is the maximum-likelihood mean of the fitted weight vectors.

They may be close in trajectory space even when they are not close in weight
space, because DMP weights can be redundant or ill-conditioned.

## Two covariance modes

The extractor supports two covariance-centering modes and can compute both for
validation.

### Sample-centered covariance

\[
\Sigma_w^{sample}
=
\frac{1}{M-1}
\sum_{i=1}^{M}
(w_i - \bar{w})(w_i - \bar{w})^T.
\]

This answers:

> How different are the aligned demonstrated shapes from each other?

This is the standard sample covariance of the fitted demonstration weights. It
is statistically natural if the random variable is the weight vector itself.

### DBA-centered covariance

\[
\Sigma_w^{DBA}
=
\frac{1}{M-1}
\sum_{i=1}^{M}
(w_i - \mu_w^{DBA})(w_i - \mu_w^{DBA})^T.
\]

This answers:

> How different are the aligned demonstrated shapes from the nominal DBA shape?

This is not the unbiased sample covariance around the empirical weight mean.
Instead, it is a covariance-like second moment around the exact nominal
trajectory that will be used as the autonomous reference.

## Interpretation for shared autonomy

For this project, the desired confidence region is not only the variability of
demonstrations among themselves. It is the allowed region around the nominal DBA
reference:

\[
y_{nom}(s) = y(s; \mu_w^{DBA}).
\]

The intended behavior is:

- If demonstrations agree closely with the DBA trajectory at a phase \(s\), the
  covariance tube should be narrow and the user should be strongly guided toward
  the nominal motion.
- If demonstrations differ significantly from the DBA trajectory at a phase
  \(s\), the covariance tube should be wider and the user should have more
  freedom inside the demonstrated variability region.

Under this interpretation, the DBA-centered covariance is often the more direct
choice:

\[
\Sigma_w^{DBA}
\quad\text{measures dispersion around the actual reference trajectory.}
\]

The sample-centered covariance is still important because it is the statistically
standard covariance of the demo-weight cloud. However, it measures shape spread
around \(\bar{w}\), not necessarily around the commanded reference
\(\mu_w^{DBA}\). If \(\bar{w}\neq\mu_w^{DBA}\), then a tube centered on the DBA
trajectory but sized using \(\Sigma_w^{sample}\) may under-represent how far the
demos are from the nominal DBA trajectory.

This is the mathematical difference:

\[
\frac{1}{M-1}\sum_i (w_i - \mu_w^{DBA})(w_i - \mu_w^{DBA})^T
=
\underbrace{\frac{1}{M-1}\sum_i (w_i - \bar{w})(w_i - \bar{w})^T}_{\text{demo spread around empirical mean}}
+
\underbrace{\frac{M}{M-1}(\bar{w}-\mu_w^{DBA})(\bar{w}-\mu_w^{DBA})^T}_{\text{offset of demo cloud from DBA reference}}.
\]

Thus, \(\Sigma_w^{DBA}\) contains both:

1. the spread of the aligned demonstrations; and
2. the offset between the empirical demo-weight mean and the DBA nominal weight.

For shared autonomy, this second term can be meaningful, because it increases
uncertainty when the demonstrated motions do not agree with the chosen DBA
reference.

## Practical observation from validation

The validation script plots both modes side by side in aligned phase \(s\):

```bash
python3 prodmp_processing/scripts/validate_bimanual_prodmp.py --plot --covariance-center both
```

The most relevant plots are:

```text
prodmp_bimanual_<arm>_covariance_modes_position_phase.png
prodmp_bimanual_<arm>_covariance_modes_heatmap.png
```

In the current real-data validation, the two covariance modes were observed to be
similar. The DBA-centered covariance also appeared to encode the aligned
phase-space trajectory spread well. This is a useful result: it suggests that the
DBA reference is not far from the empirical demonstration-weight cloud, so the
choice of covariance center does not drastically change the confidence tube.

## Recommended usage

For the shared-autonomy objective described above, prefer:

```yaml
covariance_center: "dba"
```

because the covariance region is intended to describe freedom around the nominal
DBA trajectory used as the autonomous reference.

Use:

```yaml
covariance_center: "both"
```

when validating, tuning, or comparing the two interpretations.

Use:

```yaml
covariance_center: "sample"
```

when the goal is a purely statistical estimate of shape variability among the
aligned demonstration weights, independent of the selected DBA nominal.
