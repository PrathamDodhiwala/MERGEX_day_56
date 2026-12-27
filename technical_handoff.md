# MERGEX — Technical handoff (to Python / UI collaborator)
## Scope split
This package is the financial research layer: datasets, Excel model, validation
reference results and methodology. The collaborator owns the Python implementation,
numerical solvers, optimisation, simulation engine and UI/UX. Application validation
fields are deliberately PENDING — do not copy reference results into them.

## Data contract
28 CSVs in data/ (see docs/data_dictionary.xlsx for every column, type and unit).
IDs are stable: CMP### companies, PTX### precedent transactions, PE## investments,
V#### validation cases. Monetary values INR million; rates decimal; dates ISO.
Blank means not applicable / n.m., never zero. Join keys: company_id across
company_master, statements, valuation_assumptions, comparable_companies,
acquisition_targets; structure across transaction/merger/pro-forma/accretion files;
year across LBO schedule/covenants.

## Workspaces to build
Universe (filter industry, size, leverage) • Valuation (DCF inputs, WACC/g sensitivity
with WACC<=g rejection) • Comparables (industry medians/quartiles, outlier flags) •
Precedents (premium distribution; synthetic labelling must be visible) • Merger
(structure switcher, sources=uses check, PPA, accretion bridge, break-evens) •
Synergies (ramp/probability controls, PV) • LBO (tranche editor, debt schedule,
covenant headroom, exit sensitivity) • PE fund (waterfall toggle European/American,
DPI/RVPI/TVPI, XIRR) • Simulation (seed control, distributions, breach probability) •
Stress (30 named scenarios vs base) • Optimisation (constrained grids) •
Validation (run cases, write application fields, export).

## Acceptance criteria
Deterministic outputs match CSV/Excel to INR 0.01m and ratios to 1e-9. Monte Carlo
with the same seed and library versions reproduces monte_carlo_outputs.csv; other
PRNGs compare moments within statistical tolerance, not bitwise. Invalid inputs are
rejected, never silently clamped (see validation invalid-input cases). Sources=uses,
balance-sheet and waterfall identities must hold in the UI at all times; show the
check, do not hide it. Synthetic labelling on every screen and export.

## Known simplifications to improve
Interest on opening debt (no intra-year circularity); linearised Monte Carlo around
the base deal; European carry reserved pro-rata in fund cashflows; financial-services
companies on a corporate template; no tax-loss, stamp-duty or regulatory-capital
modelling. Flag these in the UI methodology panel rather than silently inheriting them.
