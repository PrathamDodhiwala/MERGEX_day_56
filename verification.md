# MERGEX — Verification
- Companies: 36 synthetic across 8 industries; precedent transactions:
  60 synthetic; PE investments: 18; Monte Carlo paths: 30,000
  (seed 5602); stress scenarios: 30.
- Validation: 1485 reference cases executed in Python, all PASS;
  application actual/pass-fail fields left PENDING for independent collaborator execution
  (not fabricated). Categories cover three-statement reconciliation, DCF/WACC/terminal
  value, comparables, precedents, sources=uses, PPA/goodwill, accretion, synergies,
  LBO debt schedule, covenants, sponsor IRR/MOIC, fund waterfall and DPI/RVPI/TVPI,
  stress, Monte Carlo flags, invalid-input rejection, boundary conditions and solver
  behaviour (including XIRR no-sign-change rejection).
- Balance-sheet check: max absolute residual across all company-years is at floating
  -point noise level (see validation_cases.csv); sources=uses and waterfall identities
  hold in every structure.
- Workbook: 47 worksheets; blue cells are live formulas (WACC/CAPM,
  DCF bridges, terminal-value guardrail, pro forma EPS, accretion, LBO totals, covenant
  headroom), yellow cells inputs/snapshots. Formula recalculation was checked in
  LibreOffice on the delivered file (see validation/Execution_Report.md).
- Regeneration: python code/generate.py with pinned requirements reproduces data,
  model, validation and docs deterministically.
- Limitations: synthetic data; linearised Monte Carlo; interest on opening debt;
  European carry reserved pro-rata in fund cashflows; no tax/regulatory compliance claim.
- LibreOffice recalculation of the delivered workbook: 47 sheets, 0 formula errors;
  WACC/CAPM, DCF bridge, accretion and covenant-headroom formula cells match CSV values.
  The delivered file carries cached formula results.
