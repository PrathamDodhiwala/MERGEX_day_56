# MERGEX — Methodology
Day 56/60 • M&A, LBO & private equity intelligence • Synthetic INR million • As of 31 Dec 2025

## 1. Synthetic universe and three statements
36 synthetic companies across 8 industries, 5 historical years (2021-2025) and
5 projected years (2026-2030). Each company is generated from industry parameters
(growth, EBITDA margin, capex intensity, working-capital intensity, leverage, beta)
with fixed seed 5601. The income statement, balance sheet and cashflow statement
reconcile by construction and are independently checked: closing cash equals opening
cash plus CFO/CFI/CFF, closing equity equals opening equity plus net income less
dividends, and total assets equal debt plus other liabilities plus equity in every
company-year (see validation). Interest is charged on opening debt to avoid circularity.
Financial-services companies use the same corporate template for comparability; this is
a simplification, not a bank/NBFC regulatory model, and leverage there should be read
as stylised. Extends VALUORA (Day 34) valuation, CREDIX credit ratios and ALMORA
treasury/liquidity thinking.

## 2. Valuation (DCF, FCFF/FCFE, WACC, CAPM, terminal value)
Cost of equity by CAPM: Ke = Rf + beta x ERP with Rf = 6.8%, ERP = 5.0%.
After-tax cost of debt uses each company's marginal tax rate. Weights use market cap
and gross debt at the valuation date. FCFF = EBIT(1-t) + D&A - capex - change in
working capital, discounted at WACC over 2026-2030. Terminal value is shown two ways:
perpetuity growth, TV = FCFF_2030(1+g)/(WACC-g), and exit EV/EBITDA multiple. The
selected EV is the average of the two routes; equity value deducts net debt
(debt - cash) and divides by diluted shares. FCFE is discounted at Ke as a cross-check;
the FCFE-FCFF gap is reported, not hidden, because leverage paths differ from the
constant-weight WACC assumption. **Guardrail:** any perpetuity assumption with
WACC <= g is rejected outright (validation includes rejection cases); g is capped at
least 350bp below WACC in the generated set.

## 3. Trading comparables
EV/Revenue, EV/EBITDA, EV/EBIT, P/E, P/B and P/FCFF at 2025 market values. Median and
quartiles are reported by industry. P/E and P/FCFF are shown n.m. (blank) when the
denominator is non-positive — never as a negative multiple. IQR outliers on EV/EBITDA
are flagged and retained with disclosure rather than silently deleted; industry
selection matters (e.g. EV/Revenue is informative for Technology, P/B for Financial
services, EV/EBITDA for Infrastructure/Energy).

## 4. Precedent transactions
60 synthetic transactions (2018-2026), explicitly labelled synthetic in
every row — none is a real historical deal. Equity purchase price = EV - target net
debt; unaffected equity value = equity price/(1+premium); consideration mix
(cash/stock/debt-financed) sums to 100%. Premium and multiple distributions are
summarised by industry (median/quartiles) for implied valuation ranges.

## 5. Merger model, PPA and accretion/dilution
Focus deal: DataForge Ltd (Synthetic) acquires PixelGrid Ltd (Synthetic) at a 22% premium.
Four structures (all-cash, all-stock, mixed 50/50, debt-financed) separate *seller
consideration* (cash vs stock) from *funding* (cash on hand vs new debt). Uses are
equity purchase price + refinanced target debt + transaction and financing fees;
sources must equal uses. PPA: book equity + PP&E uplift (18% of PP&E) + identifiable
intangibles (15% of consideration) - deferred tax on uplifts = fair value of
identifiable net assets; goodwill is the residual. Incremental D&A amortises
intangibles over 12 years and the PP&E uplift over 15. Pro forma EPS includes target
earnings, probability-weighted synergies, integration costs, incremental D&A,
incremental interest (new debt, foregone cash yield, financing-fee amortisation,
less eliminated target interest) and new shares. Break-even premium and break-even
synergy scale are solved by bisection on 2028 accretion. 2028 accretion by structure:
All-cash +0.1%, All-stock -5.6%, Mixed 50/50 -2.6%, Debt-financed -3.0%.

## 6. Synergies
Five-year schedule: cross-selling revenue (4.2% of target revenue at full ramp,
recognised at 42% gross margin only), procurement savings (2.4% of target opex) and
operating-cost reduction (4.2% of target opex), ramped 35/65/85/100/100% and
probability-weighted (72-90%). Integration costs (workforce 55%, technology 45%) are
expensed separately; capex savings and working-capital release affect cashflow, not
EPS. Synergy PV (after tax, at acquirer WACC) is INR 27,429m; integration PV
INR 2,813m; net synergy value INR 24,616m. Standalone forecasts
contain no synergy, so nothing is double-counted; financing costs enter only through
incremental interest.

## 7. LBO, debt structure and covenants
CareGrid Ltd (Synthetic) at 9.5x EBITDA. Tranches: senior secured 2.6x, Term
Loan B 1.3x, mezzanine 0.8x (5.5% cash + 4.5% PIK), revolver 0.3x drawn of a 0.8x
commitment; sponsor equity is the plug (49% of uses).
Mandatory amortisation (5% senior, 1% TLB), 75% excess-cashflow sweep, repayment
priority revolver > senior > TLB > mezzanine bullet. Negative excess cashflow draws
the revolver to minimum cash rather than forcing negative cash. Senior debt is
refinanced in 2029 at -120bp for a 0.8% fee (stress-tested for failure). Covenants:
maximum leverage stepping down 5.25x to 3.75x, interest coverage >= 2.0x, DSCR >= 1.10x,
with headroom percentages and breach flags. Sponsor IRR/MOIC at 5/6/7-year exits assume
no interim distributions; equity value creation is bridged into EBITDA growth,
multiple change and deleveraging.

## 8. Private equity fund economics
Illustrative fund: LP commitments INR 52,000m, GP commitment 2%, 18 portfolio
investments, management fees 2% of commitments in the investment period then 1.5% of
invested capital, fund expenses 0.15% of commitments. European whole-fund waterfall:
return of capital, 8% preferred return, 100% GP catch-up to 20% of profit, then 80/20.
American deal-by-deal carry on exited deals is computed separately and compared with
the European entitlement to indicate clawback exposure (INR 578m indicative).
Gross/net IRR use dated cashflows (XIRR); DPI/RVPI/TVPI use paid-in capital including
fees and expenses. Net distributions reserve European carry pro-rata — a stated
simplification the collaborator should replace with exact distribution-by-distribution
allocation.

## 9. Monte Carlo, stress and optimisation
30,000 paths, seed 5602, seven correlated drivers (growth, margin, premium,
rates, synergy realisation, integration overrun, exit multiple) via Cholesky
decomposition, plus holding-period and refinancing-failure draws. Outputs: EV, equity
value, acquisition NPV, EPS accretion, sponsor IRR/MOIC, covenant breach and capital
loss probabilities. This is a linearised transaction simulation around the base deal,
not a full re-run of every statement per path — moments and tails are indicative.
30 deterministic stress scenarios include combined adverse cases. Optimisation grids
(financing mix, leverage scale, exit timing) state objective and constraints
explicitly; outputs are illustrative, never investment recommendations.
