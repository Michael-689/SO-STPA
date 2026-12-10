# Supplementary definitions of safety evaluation metrics

**Associated manuscript:** *Scenario safety constraint identification for autonomous driving: An ontology-integrated STPA extension method*

This document supplements the simulation verification section of the manuscript by providing mathematical definitions of the additional surrogate safety indicators used in the AV-X car-following and AV-LC lane-changing scenarios. The TTC definitions and the selection of risk-related objects follow those in the manuscript.

Let $S\in\{CF,LC\}$ denote the AV-X and AV-LC scenarios, respectively, $i$ denote the evaluation run ($i=1,\ldots,20$), and $t$ denote the simulation time step. The valid TTC time-step set for run $i$ and the corresponding pooled TTC observations are defined as

$$
\begin{aligned}
\mathcal T_i^S &= \{t:0<\mathrm{TTC}_{i,t}^S<+\infty\},\\
\mathcal X^S &= \bigl(\mathrm{TTC}_{i,t}^S:\ i=1,\ldots,20,\ t\in\mathcal T_i^S\bigr),
\end{aligned}
$$

where $\mathcal X^S$ denotes the collection of all positive finite TTC observations across the 20 evaluation runs, including repeated observations. Let $Q_p(\cdot)$ denote the empirical sample quantile at probability level $p$.

## 1. TTC ECDF, median and P10

The empirical cumulative distribution function (ECDF) of TTC is defined as

$$
\widehat F^S(x)=\frac{1}{|\mathcal X^S|}\sum_{i=1}^{20}\sum_{t\in\mathcal T_i^S}1[\mathrm{TTC}_{i,t}^S\leq x],
$$

where $x$ denotes the TTC value in seconds and $1[\cdot]$ is the indicator function.

The TTC median and P10 are defined as

$$
\begin{aligned}
\mathrm{TTC}_{\mathrm{median}}^S &= Q_{0.50}(\mathcal X^S),\\
\mathrm{TTC}_{P10}^S &= Q_{0.10}(\mathcal X^S).
\end{aligned}
$$

The TTC median and P10 characterize the central tendency and lower-tail temporal safety margin, respectively.

## 2. Mean per-run minimum positive longitudinal distance

The minimum longitudinal distance over positive finite TTC states in run $i$ is defined for the AV-X and AV-LC scenarios, respectively, as

$$
\begin{aligned}
d_{\min,+}^{CF,(i)} &= \min_{t\in\mathcal T_i^{CF}}d_{\mathrm{front},i,t},\\
d_{\min,+}^{LC,(i)} &= \min_{t\in\mathcal T_i^{LC}}d_{q_{i,t}^{*},i,t}^{LC},
\end{aligned}
$$

where $d_{\mathrm{front},i,t}$ is the longitudinal distance between the HV and the lead vehicle, and $d_{q_{i,t}^{*},i,t}^{LC}$ is the longitudinal distance to the risk-related object determining the scenario-level TTC at time step $t$ in the AV-LC scenario, as defined in the manuscript.

The mean per-run minimum positive longitudinal distance is then calculated as

$$
\overline d_{\min,+}^{S}=\frac{1}{20}\sum_{i=1}^{20}d_{\min,+}^{S,(i)}.
$$

## 3. Mean relative closing speed at conflict onset

Consistent with the TTC-based conflict threshold $\mathrm{TTC}_{\mathrm{th}}=2\,\mathrm{s}$ adopted in the manuscript, the conflict indicator and conflict-onset set are defined as

$$
I_{i,t}^{S}=1[0<\mathrm{TTC}_{i,t}^{S}<\mathrm{TTC}_{\mathrm{th}}],
$$

$$
\mathcal O^S=\{(i,t):I_{i,t}^{S}=1\ \land\ I_{i,t-1}^{S}=0\}.
$$

The mean relative closing speed at conflict onset is calculated as

$$
\begin{aligned}
\overline{\Delta v}_{\mathrm{onset}}^{CF}
&=\frac{\displaystyle\sum_{(i,t)\in\mathcal O^{CF}}(v_{a,i,t}-v_{\mathrm{lead},i,t})}{|\mathcal O^{CF}|},\\[2mm]
\overline{\Delta v}_{\mathrm{onset}}^{LC}
&=\frac{\displaystyle\sum_{(i,t)\in\mathcal O^{LC}}\Delta v_{q_{i,t}^{*},i,t}^{LC}}{|\mathcal O^{LC}|}.
\end{aligned}
$$

Here, $\Delta v_{q_{i,t}^{*},i,t}^{LC}$ denotes the relative closing speed with respect to the risk-related object determining the scenario-level TTC in the AV-LC scenario. Each transition from a non-conflict state to a TTC-based conflict contributes one observation.

## 4. 95th-percentile DRAC

For positive finite TTC states, the deceleration rate to avoid collision (DRAC) is defined for the AV-X and AV-LC scenarios, respectively, as

$$
\begin{aligned}
\mathrm{DRAC}_{i,t}^{CF}&=\frac{(v_{a,i,t}-v_{\mathrm{lead},i,t})^2}{2d_{\mathrm{front},i,t}},\\[2mm]
\mathrm{DRAC}_{i,t}^{LC}&=\frac{(\Delta v_{q_{i,t}^{*},i,t}^{LC})^2}{2d_{q_{i,t}^{*},i,t}^{LC}}.
\end{aligned}
$$

The reported 95th-percentile DRAC is defined as

$$
\mathrm{DRAC}_{P95}^{S}=Q_{0.95}\bigl(\mathrm{DRAC}_{i,t}^{S}:\ i=1,\ldots,20,\ t\in\mathcal T_i^S\bigr).
$$

DRAC is expressed in m/s², and its 95th percentile characterizes high-end collision-avoidance demand.
