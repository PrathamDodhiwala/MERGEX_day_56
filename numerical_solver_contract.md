# MERGEX — Numerical solver contract
## IRR / XIRR
NPV(r) = sum CF_i / (1+r)^((d_i-d_0)/365). Solve by bisection on [-99.99%, 1000%]
after checking a sign change exists. Return status codes, never a fabricated number:
OK, NO_SIGN_CHANGE (all flows one sign), NO_BRACKETED_ROOT (NPV same sign at both
bounds). Multiple-root cashflow patterns (sign changes > 1) may have several IRRs;
bisection returns one bracketed root — the application must warn when sign changes
exceed one and prefer MOIC/NPV for decisions. Tolerance: |NPV| < 1e-7 x paid-in or
200 iterations. Annual IRR with no interim flows must equal MOIC^(1/years)-1
(validation checks this identity).

## Break-even solvers
Break-even premium and synergy scale solve accretion(premium)=0 / accretion(scale)=0
by bisection (premium in [-50%, 300%], synergy scale in [0, 6]) on 2028 EPS accretion.
If no sign change exists in the bracket, return NaN with status NO_BRACKETED_ROOT —
e.g. a structure accretive at every premium has no finite break-even.

## Guards (reject, do not clamp)
WACC <= terminal growth; shares <= 0; premium < -100%; negative debt; exit multiple
<= 0; synergy probability outside [0,1]; tax rate outside [0,60%]. Each guard has a
validation case with expected_error_condition = REJECT_INPUT.

## Optimisation
Grid search only (financing mix 0-90% debt funding, leverage scale 0.70-1.30x, exit
5/6/7 years) under stated constraints (PF leverage <= 3.5x for financing mix;
interest coverage >= 2.0x for leverage). Report infeasible grid points as infeasible,
not as optima. No continuous optimiser is claimed; if the collaborator adds one
(e.g. SLSQP), it must reproduce grid optima within tolerance on these cases first.

## Monte Carlo reproducibility
Seed 5602, NumPy default_rng (PCG64), Cholesky-correlated normals, draw order as in
code/generate.py. Same versions + same order = identical paths. Different PRNG:
compare mean/std/quantiles with statistical tolerance (standard error of the mean at
30,000 paths), never claim bitwise equality.

## Tolerances
Money: INR 0.01m absolute for deterministic agreement. Ratios/multiples: 1e-9.
Probabilities from simulation: report to 0.1pp with path count.
