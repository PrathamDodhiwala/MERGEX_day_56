# Day 56/60 — MERGEX

[![Watch the demo](media/poster.jpg)](media/demo.mp4)

▶ **[Watch the demo video](media/demo.mp4)**

Mergers, Acquisitions, Leveraged Buyouts & Private Equity Intelligence.
Synthetic data throughout; INR million unless stated.

Start with model/financial_model.xlsx (47 worksheets), then
docs/methodology.md and docs/technical_handoff.md. validation/financial_validation.xlsx
contains 1485 executed reference cases (application fields PENDING for the
collaborator); CSV equivalent in data/validation_cases.csv. code/generate.py regenerates
the whole package deterministically (seeds 5601/5602).

Contents: data/ 28 CSV datasets • model/ formula-driven workbook • validation/ cases +
execution report • docs/ requirements (docx), methodology, assumptions, handoff, solver
contract, insights, provenance, references, verification, LinkedIn draft, data dictionary
(xlsx) • code/ generator + requirements.

Blue Excel cells are live formulas; yellow cells are inputs or fixed snapshots.
Monte Carlo, stress and fund XIRR are fixed-seed snapshots — regenerate for changed
inputs. Nothing here is a real transaction or an investment recommendation.
