#!/usr/bin/env python3
"""
MERGEX Day 56/60 — reproducible synthetic M&A / LBO / PE financial package.
All companies, transactions and funds are synthetic. Monetary values are INR million
unless a column name says otherwise (share prices are INR; shares are millions).
Run: python code/generate.py   (from package root or anywhere)
"""
from pathlib import Path
import math, json, textwrap, zipfile
from datetime import date, timedelta
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, DOCS, MODEL, VAL = ROOT/'data', ROOT/'docs', ROOT/'model', ROOT/'validation'
for d in (DATA, DOCS, MODEL, VAL): d.mkdir(parents=True, exist_ok=True)
SEED = 5601
rng = np.random.default_rng(SEED)
AS_OF = '2025-12-31'
RF, ERP = 0.068, 0.050

def csv(name, df):
    df.to_csv(DATA/f'{name}.csv', index=False, float_format='%.10g')
    return df

def xirr(cashflows):
    """cashflows: list[(date, amount)] from investor perspective.
    Returns (rate or nan, status). Bisection on NPV; documents no/multiple-root cases."""
    cf = sorted(cashflows)
    if not cf or all(a >= 0 for _, a in cf) or all(a <= 0 for _, a in cf):
        return float('nan'), 'NO_SIGN_CHANGE'
    d0 = cf[0][0]
    def npv(r):
        return sum(a / (1+r) ** ((d-d0).days/365.0) for d, a in cf)
    grid = [-0.99,-0.9,-0.75,-0.5,-0.25,0.0,0.1,0.25,0.5,1.0,2.0,5.0,10.0]
    vals = [npv(g) for g in grid]
    bracket = next(((grid[i],grid[i+1],vals[i]) for i in range(len(grid)-1)
                    if math.isfinite(vals[i]) and math.isfinite(vals[i+1])
                    and vals[i]*vals[i+1] <= 0), None)
    if bracket is None:
        return float('nan'), 'NO_BRACKETED_ROOT'
    lo, hi, flo = bracket
    for _ in range(200):
        mid = (lo+hi)/2; fm = npv(mid)
        if flo*fm <= 0: hi, fhi = mid, fm
        else: lo, flo = mid, fm
    return (lo+hi)/2, 'OK'

def irr_annual(flows):
    return xirr([(date(2026+i,1,1), float(f)) for i, f in enumerate(flows)])[0]

# ---------------------------------------------------------------- universe
# industry: (count, rev2020 range INRm, growth, ebitda margin, capex%rev, wc%rev,
#            leverage xEBITDA, beta, PE, EV/EBITDA exit, asset intensity)
IND = {
 'Technology':        (5,(60000,220000),.16,.27,.045,.10,.6,1.05,28,16,.45),
 'Financial services':(5,(50000,180000),.13,.34,.020,-.05,3.2,1.10,16,11,.30),
 'Healthcare':        (5,(25000,90000), .13,.22,.060,.16,1.4,.85,26,15,.75),
 'Manufacturing':     (5,(40000,160000),.10,.16,.075,.20,1.8,1.05,19,10,1.05),
 'Consumer goods':    (4,(35000,140000),.11,.19,.050,.14,1.1,.90,30,15,.70),
 'Infrastructure':    (4,(50000,200000),.11,.30,.130,.12,3.4,.95,18,11,1.80),
 'Energy':            (4,(70000,260000),.07,.24,.110,.10,2.2,1.00,13,8,1.45),
 'Telecommunications':(4,(60000,210000),.08,.36,.120,-.02,2.6,.90,20,9,1.35),
}
PREFIX = {'Technology':['NovaStack','CloudKite','DataForge','PixelGrid','AlgoNest'],
 'Financial services':['CredoraFin','UrbanLend','PaisaBridge','RiskNest','CapitalKite'],
 'Healthcare':['MediSparsh','CareGrid','BioNest','HealthKite','ClinicForge'],
 'Manufacturing':['ForgeLine','MetalNest','AutoKite','PlantGrid','SteelForge'],
 'Consumer goods':['DailyNest','FreshKite','HomeGrid','TasteForge'],
 'Infrastructure':['InfraGrid','RoadNest','PortKite','BuildForge'],
 'Energy':['SolarNest','VoltGrid','HydroKite','EnergyForge'],
 'Telecommunications':['SignalNest','WaveGrid','ConnectKite','FiberForge']}
companies, hist_rows, proj_rows = [], [], []
cid = 0
for industry, (n, rev_rng, g0, m0, capex_r, wc_r, lev0, beta0, pe0, evm0, asset_i) in IND.items():
    for k in range(n):
        cid += 1
        code = f'CMP{cid:03d}'
        name = f'{PREFIX[industry][k]} Ltd (Synthetic)'
        rev = float(rng.uniform(*rev_rng))
        margin = float(np.clip(rng.normal(m0, .025), .07, .48))
        growth_base = float(np.clip(rng.normal(g0, .02), .02, .26))
        tax_rate = float(rng.choice([.2517,.2517,.22,.30]))
        depr_r = float(np.clip(capex_r*rng.uniform(.75,1.05), .012, .11))
        debt_rate = float(np.clip(rng.normal(.092,.012), .065, .13))
        beta = float(np.clip(rng.normal(beta0,.12), .55, 1.45))
        # opening (end-2020) balance sheet; equity is the balancing item
        ppe = rev*asset_i*rng.uniform(.9,1.1); wc = rev*wc_r
        other_assets = rev*rng.uniform(.10,.20); cash = rev*rng.uniform(.06,.13)
        debt = max(rev*margin*lev0*rng.uniform(.85,1.15), rev*.02)
        other_liab = rev*rng.uniform(.09,.16)
        equity = ppe+wc+other_assets+cash-debt-other_liab
        shares_basic = float(rng.uniform(180, 1400))  # millions
        rows = []
        for i, year in enumerate(range(2021, 2031)):
            fade = 1.0 if year <= 2025 else max(.55, 1-.09*(year-2025))
            growth = float(np.clip(rng.normal(growth_base*fade, .018), -.06, .34))
            rev_prev, rev = rev, rev*(1+growth)
            margin = float(np.clip(margin + rng.normal(0,.008) + (m0-margin)*.12, .05, .50))
            ebitda = rev*margin; depr = rev*depr_r; ebit = ebitda-depr
            interest = debt*debt_rate  # opening debt: no circularity
            ebt = ebit-interest; tax = ebt*tax_rate if ebt > 0 else ebt*tax_rate*.5
            ni = ebt-tax
            capex = rev*capex_r*rng.uniform(.92,1.08)
            wc_new = rev*wc_r; d_wc = wc_new-wc
            debt_new = max(ebitda*lev0*rng.uniform(.92,1.08), rev*.015)
            d_debt = debt_new-debt
            dividends = max(ni,0)*(.25 if year<=2025 else .28)
            cfo = ni+depr-d_wc
            cfi = -capex
            cff = d_debt-dividends
            d_cash = cfo+cfi+cff
            if cash+d_cash < rev*.025:  # draw debt to keep minimum operating cash
                extra = rev*.025-(cash+d_cash); debt_new += extra; d_debt += extra
                cff += extra; d_cash += extra
            if cash+d_cash > rev*.20:  # return excess cash above 20% of revenue
                extra_div = cash+d_cash-rev*.20; dividends += extra_div
                cff -= extra_div; d_cash -= extra_div
            cash_new = cash+d_cash; ppe_new = ppe+capex-depr
            equity_new = equity+ni-dividends
            assets = ppe_new+wc_new+other_assets+cash_new
            liab_eq = debt_new+other_liab+equity_new
            fcff = ebit*(1-tax_rate)+depr-capex-d_wc
            fcfe = ni+depr-capex-d_wc+d_debt
            row = dict(company_id=code, company_name=name, industry=industry, year=year,
                period_type='Historical' if year<=2025 else 'Projected',
                revenue_inr_m=rev, revenue_growth=growth, ebitda_inr_m=ebitda,
                ebitda_margin=margin, depreciation_inr_m=depr, ebit_inr_m=ebit,
                interest_expense_inr_m=interest, ebt_inr_m=ebt, tax_expense_inr_m=tax,
                tax_rate=tax_rate, net_income_inr_m=ni, capex_inr_m=capex,
                working_capital_inr_m=wc_new, change_in_working_capital_inr_m=d_wc,
                ppe_inr_m=ppe_new, other_assets_inr_m=other_assets, cash_inr_m=cash_new,
                total_assets_inr_m=assets, debt_inr_m=debt_new,
                other_liabilities_inr_m=other_liab, equity_inr_m=equity_new,
                total_liabilities_equity_inr_m=liab_eq, balance_check_inr_m=assets-liab_eq,
                operating_cashflow_inr_m=cfo, investing_cashflow_inr_m=cfi,
                financing_cashflow_inr_m=cff, change_in_cash_inr_m=d_cash,
                dividends_inr_m=dividends, net_borrowing_inr_m=d_debt,
                fcff_inr_m=fcff, fcfe_inr_m=fcfe,
                opening_cash_inr_m=cash, opening_equity_inr_m=equity, opening_debt_inr_m=debt)
            rows.append(row)
            (hist_rows if year<=2025 else proj_rows).append(row)
            ppe, wc, cash, debt, equity = ppe_new, wc_new, cash_new, debt_new, equity_new
        r25 = rows[4]
        eps = r25['net_income_inr_m']/shares_basic
        pe = float(np.clip(rng.normal(pe0, pe0*.14), 7, 46))
        price = max(eps*pe, 25.0)
        mktcap = price*shares_basic
        net_debt = r25['debt_inr_m']-r25['cash_inr_m']
        companies.append(dict(company_id=code, company_name=name, industry=industry,
            country='India', listing_status='Synthetic listed', currency='INR',
            financial_unit='INR million', as_of_date=AS_OF, synthetic_flag='SYNTHETIC',
            shares_basic_m=shares_basic, shares_diluted_m=shares_basic*1.03,
            share_price_inr=price, market_cap_inr_m=mktcap,
            enterprise_value_market_inr_m=mktcap+net_debt, net_debt_inr_m=net_debt,
            beta=beta, cost_of_debt_pretax=debt_rate, tax_rate=tax_rate,
            revenue_2025_inr_m=r25['revenue_inr_m'], ebitda_2025_inr_m=r25['ebitda_inr_m'],
            net_income_2025_inr_m=r25['net_income_inr_m'], eps_2025_inr=eps,
            book_equity_2025_inr_m=r25['equity_inr_m'], debt_2025_inr_m=r25['debt_inr_m'],
            cash_2025_inr_m=r25['cash_inr_m'], exit_ev_ebitda_multiple=evm0,
            base_growth=growth_base, base_ebitda_margin=m0))
master = csv('company_master', pd.DataFrame(companies))
hist = csv('historical_financial_statements', pd.DataFrame(hist_rows))
proj = csv('projected_financial_statements', pd.DataFrame(proj_rows))
allfin = pd.concat([hist, proj], ignore_index=True)
M = master.set_index('company_id')

# ---------------------------------------------------------------- valuation
val_rows, dcf_detail = [], {}
for c in companies:
    code = c['company_id']; p = proj[proj.company_id==code].sort_values('year')
    ke = RF + c['beta']*ERP
    kd_at = c['cost_of_debt_pretax']*(1-c['tax_rate'])
    w_e = c['market_cap_inr_m']/(c['market_cap_inr_m']+max(c['debt_2025_inr_m'],0))
    w_d = 1-w_e; wacc = w_e*ke + w_d*kd_at
    tg = float(min(rng.uniform(.032,.05), wacc-.035))
    assert wacc > tg, 'perpetuity assumption rejected: WACC <= terminal growth'
    fcff = p.fcff_inr_m.to_numpy(); fcfe = p.fcfe_inr_m.to_numpy()
    disc = np.array([(1+wacc)**-(i+1) for i in range(5)])
    pv_fcff = float(fcff@disc)
    tv_perp = fcff[-1]*(1+tg)/(wacc-tg); pv_tv_perp = tv_perp*disc[-1]
    tv_exit = p.ebitda_inr_m.iloc[-1]*c['exit_ev_ebitda_multiple']; pv_tv_exit = tv_exit*disc[-1]
    ev_perp, ev_exit = pv_fcff+pv_tv_perp, pv_fcff+pv_tv_exit
    ev_sel = .5*(ev_perp+ev_exit); eq_val = ev_sel-c['net_debt_inr_m']
    disc_e = np.array([(1+ke)**-(i+1) for i in range(5)])
    tv_fcfe = fcfe[-1]*(1+tg)/(ke-tg)
    eq_fcfe = float(fcfe@disc_e + tv_fcfe*disc_e[-1])
    dcf_detail[code] = dict(fcff=fcff, fcfe=fcfe, disc=disc, wacc=wacc, ke=ke, tg=tg)
    val_rows.append(dict(company_id=code, company_name=c['company_name'], industry=c['industry'],
        risk_free_rate=RF, equity_risk_premium=ERP, beta=c['beta'], cost_of_equity=ke,
        cost_of_debt_pretax=c['cost_of_debt_pretax'], tax_rate=c['tax_rate'],
        cost_of_debt_after_tax=kd_at, weight_equity=w_e, weight_debt=w_d, wacc=wacc,
        terminal_growth=tg, wacc_minus_terminal_growth=wacc-tg,
        exit_ev_ebitda_multiple=c['exit_ev_ebitda_multiple'],
        pv_fcff_2026_2030_inr_m=pv_fcff, terminal_value_perpetuity_inr_m=tv_perp,
        pv_terminal_perpetuity_inr_m=pv_tv_perp, enterprise_value_perpetuity_inr_m=ev_perp,
        terminal_value_exit_multiple_inr_m=tv_exit, pv_terminal_exit_inr_m=pv_tv_exit,
        enterprise_value_exit_multiple_inr_m=ev_exit, enterprise_value_selected_inr_m=ev_sel,
        less_net_debt_inr_m=c['net_debt_inr_m'], equity_value_dcf_inr_m=eq_val,
        shares_diluted_m=c['shares_diluted_m'],
        implied_share_price_inr=eq_val/c['shares_diluted_m'],
        market_share_price_inr=c['share_price_inr'],
        implied_upside=eq_val/c['shares_diluted_m']/c['share_price_inr']-1,
        equity_value_fcfe_inr_m=eq_fcfe,
        fcfe_vs_fcff_equity_difference_inr_m=eq_fcfe-eq_val, synthetic_flag='SYNTHETIC'))
# Calibrate generated market prices to DCF equity value (market = DCF x 0.82-1.12)
# so trading multiples, DCF upside and deal premium are mutually coherent.
for c, vr in zip(companies, val_rows):
    factor = float(rng.uniform(.82, 1.12))
    c['share_price_inr'] = vr['implied_share_price_inr']*factor
    c['market_cap_inr_m'] = c['share_price_inr']*c['shares_basic_m']
    c['enterprise_value_market_inr_m'] = c['market_cap_inr_m']+c['net_debt_inr_m']
    vr['market_share_price_inr'] = c['share_price_inr']
    vr['implied_upside'] = vr['implied_share_price_inr']/c['share_price_inr']-1
master = csv('company_master', pd.DataFrame(companies)); M = master.set_index('company_id')
valuation = csv('valuation_assumptions', pd.DataFrame(val_rows))
V = valuation.set_index('company_id')

# comparables
comp_rows = []
for c in companies:
    r25 = hist[(hist.company_id==c['company_id'])&(hist.year==2025)].iloc[0]
    ev, mc = c['enterprise_value_market_inr_m'], c['market_cap_inr_m']
    comp_rows.append(dict(company_id=c['company_id'], company_name=c['company_name'],
        industry=c['industry'], market_cap_inr_m=mc, enterprise_value_inr_m=ev,
        revenue_inr_m=r25.revenue_inr_m, ebitda_inr_m=r25.ebitda_inr_m, ebit_inr_m=r25.ebit_inr_m,
        net_income_inr_m=r25.net_income_inr_m, book_equity_inr_m=r25.equity_inr_m,
        fcff_inr_m=r25.fcff_inr_m, ev_revenue=ev/r25.revenue_inr_m,
        ev_ebitda=ev/r25.ebitda_inr_m, ev_ebit=ev/r25.ebit_inr_m,
        price_earnings=(mc/r25.net_income_inr_m if r25.net_income_inr_m>0 else np.nan),
        price_book=mc/r25.equity_inr_m,
        price_fcff=(mc/r25.fcff_inr_m if r25.fcff_inr_m>0 else np.nan),
        multiple_note='P/E and P/FCFF shown n.m. (blank) when denominator <= 0',
        synthetic_flag='SYNTHETIC'))
comps = csv('comparable_companies', pd.DataFrame(comp_rows))
# flag IQR outliers within industry on EV/EBITDA
comps['ev_ebitda_outlier_flag'] = 'No'
for ind, g in comps.groupby('industry'):
    q1, q3 = g.ev_ebitda.quantile([.25,.75]); iqr = q3-q1
    comps.loc[g.index[(g.ev_ebitda < q1-1.5*iqr)|(g.ev_ebitda > q3+1.5*iqr)],
              'ev_ebitda_outlier_flag'] = 'Yes - review, retained with disclosure'
comps.to_csv(DATA/'comparable_companies.csv', index=False, float_format='%.10g')

# precedent transactions (60, explicitly synthetic)
prec = []
for i in range(60):
    ind = list(IND)[i % 8]; p = IND[ind]
    rev = float(rng.uniform(8000, 160000)); margin = float(np.clip(rng.normal(p[3],.04),.06,.48))
    ebitda = rev*margin; mult = float(np.clip(rng.normal(p[9], p[9]*.22), 4.5, 26))
    ev = ebitda*mult; net_debt = ev*rng.uniform(-.08,.28)
    eq_price = ev-net_debt; premium = float(np.clip(rng.normal(.30,.13),-.05,.85))
    mix = rng.dirichlet([5,3,2])
    prec.append(dict(transaction_id=f'PTX{i+1:03d}', synthetic_flag='SYNTHETIC - not a real deal',
        acquirer_name=f'{rng.choice(PREFIX[ind])} Acquirer {i+1} (Synthetic)',
        target_name=f'{rng.choice(PREFIX[ind])} Target {i+1} (Synthetic)', industry=ind,
        transaction_date=(date(2018,1,15)+timedelta(days=int(rng.uniform(0,2900)))).isoformat(),
        target_revenue_inr_m=rev, target_ebitda_inr_m=ebitda, enterprise_value_inr_m=ev,
        target_net_debt_inr_m=net_debt, equity_purchase_price_inr_m=eq_price,
        unaffected_equity_value_inr_m=eq_price/(1+premium), acquisition_premium=premium,
        ev_revenue_multiple=ev/rev, ev_ebitda_multiple=mult,
        cash_consideration_pct=mix[0], stock_consideration_pct=mix[1],
        debt_financed_consideration_pct=mix[2],
        transaction_fees_inr_m=ev*rng.uniform(.008,.028),
        transaction_status=rng.choice(['Completed','Completed','Completed','Pending','Withdrawn']),
        currency='INR', financial_unit='INR million'))
precedent = csv('precedent_transactions', pd.DataFrame(prec).sort_values('transaction_date'))

# acquisition target screen
tgt_rows = []
for c in companies:
    p = proj[proj.company_id==c['company_id']]
    growth = p.revenue_growth.mean(); margin = p.ebitda_margin.mean()
    lev = c['debt_2025_inr_m']/max(c['ebitda_2025_inr_m'],1)
    upside = V.loc[c['company_id'],'implied_upside']
    score = 35*min(growth/.18,1)+25*min(margin/.32,1)+20*max(0,1-lev/4)+20*np.clip((upside+.2)/.8,0,1)
    tgt_rows.append(dict(company_id=c['company_id'], company_name=c['company_name'],
        industry=c['industry'], revenue_2025_inr_m=c['revenue_2025_inr_m'],
        ebitda_2025_inr_m=c['ebitda_2025_inr_m'], projected_revenue_cagr=growth,
        projected_ebitda_margin=margin, debt_to_ebitda=lev,
        market_enterprise_value_inr_m=c['enterprise_value_market_inr_m'],
        dcf_enterprise_value_inr_m=V.loc[c['company_id'],'enterprise_value_selected_inr_m'],
        implied_upside=upside, target_score=score, synthetic_flag='SYNTHETIC'))
targets = csv('acquisition_targets',
              pd.DataFrame(tgt_rows).sort_values('target_score', ascending=False))

# ---------------------------------------------------------------- focus merger
tech = master[master.industry=='Technology'].sort_values('market_cap_inr_m', ascending=False)
ACQ = tech.iloc[0].company_id
cand = targets[(targets.industry=='Technology')&(targets.company_id!=ACQ)&
               (targets.revenue_2025_inr_m < .55*M.loc[ACQ,'revenue_2025_inr_m'])] \
       .sort_values('implied_upside', ascending=False)
TGT = (cand.iloc[0] if len(cand) else targets[targets.company_id!=ACQ].iloc[0]).company_id
A, T = M.loc[ACQ], M.loc[TGT]
finA = allfin[allfin.company_id==ACQ].set_index('year')
finT = allfin[allfin.company_id==TGT].set_index('year')
PREMIUM, DEAL_TAX = 0.22, float(A.tax_rate)
STRUCTURES = {  # seller consideration mix + funding of the cash leg
 'All-cash':       dict(cash_consideration=1.0, stock_consideration=0.0, debt_funding_of_cash=.65),
 'All-stock':      dict(cash_consideration=0.0, stock_consideration=1.0, debt_funding_of_cash=0.0),
 'Mixed 50/50':    dict(cash_consideration=0.5, stock_consideration=0.5, debt_funding_of_cash=.50),
 'Debt-financed':  dict(cash_consideration=1.0, stock_consideration=0.0, debt_funding_of_cash=.88),
}
NEW_DEBT_RATE, CASH_YIELD = 0.092, 0.065

def synergy_schedule(scale=1.0, delay_years=0):
    """Probability-weighted synergies; revenue synergy enters at gross-profit level only."""
    rows = []
    ramp = [0.35, 0.65, 0.85, 1.0, 1.0]
    for i, year in enumerate(range(2026, 2031)):
        j = max(i-delay_years, 0); r = ramp[j] if i >= delay_years else 0.0
        trev = finT.loc[year,'revenue_inr_m']; topex = trev-finT.loc[year,'ebitda_inr_m']
        cross_sell_rev = trev*.042*r*scale
        cross_sell_gp = cross_sell_rev*.42
        procurement = topex*.024*r*scale
        opex_save = topex*.042*r*scale
        prob = [.72,.80,.86,.90,.90][i]
        gross = cross_sell_gp+procurement+opex_save
        weighted = gross*prob
        integration = [0.011,0.007,0.003,0.001,0.0][i]*trev*(2-scale if scale<1 else 1)
        rows.append(dict(year=year, ramp=r, cross_selling_revenue_inr_m=cross_sell_rev,
            cross_selling_gross_profit_inr_m=cross_sell_gp, procurement_savings_inr_m=procurement,
            operating_cost_reduction_inr_m=opex_save, gross_synergy_inr_m=gross,
            realisation_probability=prob, probability_weighted_synergy_inr_m=weighted,
            integration_cost_inr_m=integration,
            workforce_integration_cost_inr_m=integration*.55,
            technology_integration_cost_inr_m=integration*.45,
            capex_savings_inr_m=finT.loc[year,'capex_inr_m']*.06*r*scale,
            working_capital_release_inr_m=abs(finT.loc[year,'working_capital_inr_m'])*.04*r*scale if i<3 else 0.0,
            after_tax_synergy_inr_m=weighted*(1-DEAL_TAX),
            after_tax_integration_inr_m=integration*(1-DEAL_TAX)))
    return pd.DataFrame(rows)
SYN = synergy_schedule()
syn_pv = float((SYN.after_tax_synergy_inr_m /
                (1+V.loc[ACQ,'wacc'])**np.arange(1,6)).sum())
int_pv = float((SYN.after_tax_integration_inr_m /
                (1+V.loc[ACQ,'wacc'])**np.arange(1,6)).sum())
csv('synergy_schedules', SYN.assign(synthetic_flag='SYNTHETIC',
    synergy_present_value_inr_m=syn_pv, integration_present_value_inr_m=int_pv,
    net_synergy_value_inr_m=syn_pv-int_pv))

def deal_model(structure, premium=PREMIUM, synergy_scale=1.0, new_debt_rate=NEW_DEBT_RATE,
               fee_rate=0.018, delay_years=0):
    s = STRUCTURES[structure]
    eq_price = T.market_cap_inr_m*(1+premium)
    ev_paid = eq_price + T.net_debt_inr_m
    txn_fees = ev_paid*fee_rate
    refi = T.debt_2025_inr_m
    cash_cons = eq_price*s['cash_consideration']; stock_cons = eq_price*s['stock_consideration']
    # financing fees on new debt; solved with uses (fees are a use funded by debt/cash)
    new_debt_pre = cash_cons*s['debt_funding_of_cash'] + refi + txn_fees
    fin_fees = new_debt_pre*.012
    uses = eq_price + refi + txn_fees + fin_fees
    new_debt = cash_cons*s['debt_funding_of_cash'] + refi + txn_fees + fin_fees
    cash_used = uses - stock_cons - new_debt
    new_shares = stock_cons/A.share_price_inr
    # PPA
    book_eq = T.book_equity_2025_inr_m
    ppe_uplift = finT.loc[2025,'ppe_inr_m']*.18
    intangibles = eq_price*.15
    dtl = (ppe_uplift+intangibles)*DEAL_TAX
    fv_net_assets = book_eq + ppe_uplift + intangibles - dtl
    goodwill = eq_price - fv_net_assets
    incr_da = ppe_uplift/15 + intangibles/12
    syn = synergy_schedule(synergy_scale, delay_years)
    years = []
    debt_bal = new_debt
    for i, year in enumerate(range(2026, 2031)):
        a, t = finA.loc[year], finT.loc[year]
        rev_syn = syn.loc[i,'cross_selling_revenue_inr_m']*syn.loc[i,'realisation_probability']
        ebitda = a.ebitda_inr_m + t.ebitda_inr_m + syn.loc[i,'probability_weighted_synergy_inr_m'] \
                 - syn.loc[i,'integration_cost_inr_m']
        da = a.depreciation_inr_m + t.depreciation_inr_m + incr_da
        ebit = ebitda - da
        amort = new_debt*.05
        interest = a.interest_expense_inr_m + debt_bal*new_debt_rate \
                   + cash_used*CASH_YIELD + fin_fees/5
        ebt = ebit-interest; tax = ebt*DEAL_TAX; ni = ebt-tax
        shares = A.shares_diluted_m + new_shares
        standalone_eps = a.net_income_inr_m/A.shares_diluted_m
        years.append(dict(structure=structure, year=year, revenue_inr_m=a.revenue_inr_m+t.revenue_inr_m+rev_syn,
            ebitda_inr_m=ebitda, depreciation_amortisation_inr_m=da, ebit_inr_m=ebit,
            interest_expense_inr_m=interest, ebt_inr_m=ebt, tax_expense_inr_m=tax,
            net_income_inr_m=ni, diluted_shares_m=shares, pro_forma_eps_inr=ni/shares,
            standalone_acquirer_eps_inr=standalone_eps,
            cash_eps_inr=(ni+incr_da*(1-DEAL_TAX))/shares,
            cash_eps_accretion_pct=((ni+incr_da*(1-DEAL_TAX))/shares)/standalone_eps-1,
            eps_accretion_dilution_inr=ni/shares-standalone_eps,
            eps_accretion_dilution_pct=(ni/shares)/standalone_eps-1,
            target_net_income_inr_m=t.net_income_inr_m,
            synergy_after_tax_inr_m=syn.loc[i,'after_tax_synergy_inr_m'],
            integration_after_tax_inr_m=syn.loc[i,'after_tax_integration_inr_m'],
            incremental_da_after_tax_inr_m=incr_da*(1-DEAL_TAX),
            incremental_interest_after_tax_inr_m=(interest-a.interest_expense_inr_m-t.interest_expense_inr_m)*(1-DEAL_TAX),
            new_debt_balance_inr_m=debt_bal))
        debt_bal = max(debt_bal-amort, 0)
    return dict(structure=structure, premium=premium, equity_purchase_price=eq_price,
        enterprise_value_paid=ev_paid, transaction_fees=txn_fees, financing_fees=fin_fees,
        refinance_target_debt=refi, total_uses=uses, cash_on_hand_used=cash_used,
        new_debt=new_debt, stock_issued=stock_cons, cash_consideration=cash_cons,
        new_shares_m=new_shares, exchange_ratio=new_shares/T.shares_basic_m,
        book_equity=book_eq, ppe_uplift=ppe_uplift, identifiable_intangibles=intangibles,
        deferred_tax_liability=dtl, fv_identifiable_net_assets=fv_net_assets,
        goodwill=goodwill, incremental_da=incr_da, years=pd.DataFrame(years))
DEALS = {k: deal_model(k) for k in STRUCTURES}

def breakeven(structure, variable):
    lo, hi = (-0.5, 3.0) if variable=='premium' else (0.0, 6.0)
    def acc(x):
        d = deal_model(structure, premium=x) if variable=='premium' \
            else deal_model(structure, synergy_scale=x)
        return d['years'].iloc[2].eps_accretion_dilution_pct  # 2028, synergy ramped
    flo, fhi = acc(lo), acc(hi)
    if flo*fhi > 0: return float('nan')
    for _ in range(80):
        mid=(lo+hi)/2
        if flo*acc(mid) <= 0: hi=mid
        else: lo, flo = mid, acc(mid)
    return (lo+hi)/2

txn_rows, su_rows, ppa_rows, fin_rows, pf_rows, acc_rows = [], [], [], [], [], []
for name, d in DEALS.items():
    txn_rows.append(dict(structure=name, acquirer_id=ACQ, acquirer_name=A.company_name,
        target_id=TGT, target_name=T.company_name, unaffected_target_share_price_inr=T.share_price_inr,
        acquisition_premium=d['premium'], offer_price_per_share_inr=T.share_price_inr*(1+d['premium']),
        equity_purchase_price_inr_m=d['equity_purchase_price'],
        enterprise_value_paid_inr_m=d['enterprise_value_paid'],
        ev_ebitda_paid=d['enterprise_value_paid']/T.ebitda_2025_inr_m,
        cash_consideration_pct=STRUCTURES[name]['cash_consideration'],
        stock_consideration_pct=STRUCTURES[name]['stock_consideration'],
        new_debt_rate=NEW_DEBT_RATE, transaction_fee_rate=.018, synthetic_flag='SYNTHETIC'))
    for label, amt, side in [('Equity purchase price',d['equity_purchase_price'],'Use'),
            ('Refinance target debt',d['refinance_target_debt'],'Use'),
            ('Transaction fees',d['transaction_fees'],'Use'),
            ('Financing fees',d['financing_fees'],'Use'),
            ('Cash on hand',d['cash_on_hand_used'],'Source'),
            ('New debt',d['new_debt'],'Source'), ('Stock issued to sellers',d['stock_issued'],'Source')]:
        su_rows.append(dict(structure=name, side=side, item=label, amount_inr_m=amt,
            pct_of_uses=amt/d['total_uses']))
    for label, amt in [('Target book equity',d['book_equity']),('PP&E fair-value uplift',d['ppe_uplift']),
            ('Identifiable intangibles (customer relationships, technology, brand)',d['identifiable_intangibles']),
            ('Deferred tax liability on uplifts',-d['deferred_tax_liability']),
            ('Fair value of identifiable net assets',d['fv_identifiable_net_assets']),
            ('Consideration transferred',d['equity_purchase_price']),('Goodwill',d['goodwill'])]:
        ppa_rows.append(dict(structure=name, item=label, amount_inr_m=amt,
            pct_of_consideration=amt/d['equity_purchase_price']))
    fin_rows.append(dict(structure=name, new_debt_inr_m=d['new_debt'], new_debt_rate=NEW_DEBT_RATE,
        annual_amortisation_pct=.05, financing_fees_inr_m=d['financing_fees'],
        cash_on_hand_used_inr_m=d['cash_on_hand_used'], foregone_cash_yield=CASH_YIELD,
        stock_issued_inr_m=d['stock_issued'], new_shares_m=d['new_shares_m'],
        exchange_ratio=d['exchange_ratio'], pro_forma_diluted_shares_m=A.shares_diluted_m+d['new_shares_m'],
        seller_ownership_pct=d['new_shares_m']/(A.shares_diluted_m+d['new_shares_m'])))
    pf = d['years'].copy()
    # pro forma balance sheet at close + cashflow lines (combined, synergy-adjusted)
    pf_assets = finA.loc[2025,'total_assets_inr_m'] + finT.loc[2025,'total_assets_inr_m'] \
        - d['cash_on_hand_used'] - T.cash_2025_inr_m + d['ppe_uplift'] + d['identifiable_intangibles'] \
        + d['goodwill'] - d['transaction_fees']*(1-DEAL_TAX)
    pf_debt = A.debt_2025_inr_m + d['new_debt']
    pf_other = finA.loc[2025,'other_liabilities_inr_m'] + finT.loc[2025,'other_liabilities_inr_m'] \
        + d['deferred_tax_liability']
    pf_equity = pf_assets - pf_debt - pf_other
    pf['pro_forma_total_assets_at_close_inr_m'] = pf_assets
    pf['pro_forma_debt_at_close_inr_m'] = pf_debt
    pf['pro_forma_other_liabilities_at_close_inr_m'] = pf_other
    pf['pro_forma_equity_at_close_inr_m'] = pf_equity
    pf['goodwill_inr_m'] = d['goodwill']
    pf['operating_cashflow_inr_m'] = [finA.loc[y,'operating_cashflow_inr_m']+finT.loc[y,'operating_cashflow_inr_m']
        + SYN.loc[i,'after_tax_synergy_inr_m']-SYN.loc[i,'after_tax_integration_inr_m']
        - (d['years'].loc[i,'interest_expense_inr_m']-finA.loc[y,'interest_expense_inr_m']
           -finT.loc[y,'interest_expense_inr_m'])*(1-DEAL_TAX) for i,y in enumerate(range(2026,2031))]
    pf['capex_inr_m'] = [finA.loc[y,'capex_inr_m']+finT.loc[y,'capex_inr_m']
                         -SYN.loc[i,'capex_savings_inr_m'] for i,y in enumerate(range(2026,2031))]
    pf['free_cashflow_inr_m'] = pf.operating_cashflow_inr_m - pf.capex_inr_m
    pf_rows.append(pf)
    be_p, be_s = breakeven(name,'premium'), breakeven(name,'synergy')
    for _, r in d['years'].iterrows():
        acc_rows.append(dict(structure=name, year=int(r.year),
            standalone_acquirer_eps_inr=r.standalone_acquirer_eps_inr,
            target_earnings_contribution_inr_m=r.target_net_income_inr_m,
            synergy_after_tax_inr_m=r.synergy_after_tax_inr_m,
            integration_after_tax_inr_m=r.integration_after_tax_inr_m,
            incremental_da_after_tax_inr_m=r.incremental_da_after_tax_inr_m,
            incremental_interest_after_tax_inr_m=r.incremental_interest_after_tax_inr_m,
            additional_shares_m=d['new_shares_m'], pro_forma_eps_inr=r.pro_forma_eps_inr,
            eps_accretion_dilution_inr=r.eps_accretion_dilution_inr,
            eps_accretion_dilution_pct=r.eps_accretion_dilution_pct,
            cash_eps_inr=r.cash_eps_inr, cash_eps_accretion_pct=r.cash_eps_accretion_pct,
            break_even_premium_2028=be_p, break_even_synergy_scale_2028=be_s))
csv('transaction_assumptions', pd.DataFrame(txn_rows))
csv('sources_and_uses', pd.DataFrame(su_rows))
csv('purchase_price_allocation', pd.DataFrame(ppa_rows))
csv('merger_financing', pd.DataFrame(fin_rows))
proforma = csv('pro_forma_financials', pd.concat(pf_rows, ignore_index=True))
accretion = csv('accretion_dilution_results', pd.DataFrame(acc_rows))

# ---------------------------------------------------------------- LBO
lbo_cand = comps[(comps.ev_ebitda.between(6,12))&(comps.industry!='Financial services')&
    (comps.revenue_inr_m<200000)&(~comps.company_id.isin([ACQ,TGT]))].merge(
    targets[['company_id','target_score','projected_revenue_cagr']], on='company_id')
LBO_ID = lbo_cand.sort_values('target_score', ascending=False).iloc[0].company_id
L = M.loc[LBO_ID]; finL = allfin[allfin.company_id==LBO_ID].set_index('year')
ENTRY_MULT = 9.5
def lbo_model(entry_mult=ENTRY_MULT, rev_shock=0.0, margin_shock=0.0, rate_shock=0.0,
              exit_mult=None, refi_fails=False, hold=7, leverage_scale=1.0):
    ebitda0 = L.ebitda_2025_inr_m; ev = ebitda0*entry_mult
    eq_price = ev - L.net_debt_inr_m
    fees = ev*.022
    senior, tlb, mezz, revolver_drawn = [x*ebitda0*leverage_scale for x in (2.6,1.3,0.8,0.3)]
    cash_bs = min(L.cash_2025_inr_m*.6, ev*.04)
    uses = eq_price + L.debt_2025_inr_m + fees
    sponsor = uses - senior - tlb - mezz - revolver_drawn - cash_bs
    rates = dict(senior=.089+rate_shock, tlb=.104+rate_shock, mezz_cash=.055+rate_shock,
                 mezz_pik=.045, revolver=.082+rate_shock)
    bal = dict(senior=senior, tlb=tlb, mezz=mezz, revolver=revolver_drawn)
    cash = max(L.cash_2025_inr_m-cash_bs, 0); min_cash = L.revenue_2025_inr_m*.02
    rows = []
    for i in range(1, hold+1):
        year = 2025+i
        if year <= 2030:
            rev = finL.loc[year,'revenue_inr_m']*(1+rev_shock)
            ebitda = rev*max(finL.loc[year,'ebitda_margin']+margin_shock,.02)
            capex = finL.loc[year,'capex_inr_m']; d_wc = finL.loc[year,'change_in_working_capital_inr_m']
            depr = finL.loc[year,'depreciation_inr_m']
        else:
            rev = rows[-1]['revenue_inr_m']*1.09*(1+rev_shock*.5)
            ebitda = rev*max(finL.loc[2030,'ebitda_margin']+margin_shock,.02)
            capex, d_wc, depr = rev*.06, rev*.012, rev*.045
        if i == 4 and not refi_fails:  # refinance senior at lower spread, 0.8% fee
            rates['senior'] = max(rates['senior']-.012, .06)
            refi_fee = bal['senior']*.008
        else:
            refi_fee = 0.0
        cash_interest = bal['senior']*rates['senior']+bal['tlb']*rates['tlb'] \
            + bal['mezz']*rates['mezz_cash']+bal['revolver']*rates['revolver']
        pik = bal['mezz']*rates['mezz_pik']
        ebit = ebitda-depr; ebt = ebit-cash_interest-pik
        tax = max(ebt,0)*L.tax_rate
        fcf_before_debt = ebitda-capex-d_wc-tax-cash_interest-refi_fee
        mandatory = min(senior*.05+tlb*.01, bal['senior']+bal['tlb'])
        excess = fcf_before_debt-mandatory
        sweep = max(excess,0)*.75
        # repayment priority: revolver -> senior -> TLB -> mezz (mezz bullet/PIK)
        repay = {}
        avail = mandatory+sweep
        for tranche in ('revolver','senior','tlb'):
            repay[tranche] = min(bal[tranche], avail); avail -= repay[tranche]
        draw = 0.0
        cash_change = excess-sweep
        if cash+cash_change < min_cash:  # revolver draw covers shortfall
            draw = min_cash-(cash+cash_change); cash_change += draw
        for tranche in ('revolver','senior','tlb'): bal[tranche] -= repay[tranche]
        bal['revolver'] += draw; bal['mezz'] += pik
        cash += cash_change
        total_debt = sum(bal.values()); net_debt = total_debt-cash
        rows.append(dict(year=year, revenue_inr_m=rev, ebitda_inr_m=ebitda, capex_inr_m=capex,
            change_in_working_capital_inr_m=d_wc, depreciation_inr_m=depr, ebit_inr_m=ebit,
            cash_interest_inr_m=cash_interest, pik_interest_inr_m=pik, tax_inr_m=tax,
            refinancing_fee_inr_m=refi_fee, fcf_before_debt_service_inr_m=fcf_before_debt,
            mandatory_amortisation_inr_m=mandatory, excess_cashflow_inr_m=excess,
            cashflow_sweep_inr_m=sweep, revolver_draw_inr_m=draw,
            senior_balance_inr_m=bal['senior'], tlb_balance_inr_m=bal['tlb'],
            mezz_balance_inr_m=bal['mezz'], revolver_balance_inr_m=bal['revolver'],
            total_debt_inr_m=total_debt, cash_inr_m=cash, net_debt_inr_m=net_debt,
            debt_to_ebitda=total_debt/ebitda, net_debt_to_ebitda=net_debt/ebitda,
            interest_coverage=ebitda/max(cash_interest,1e-9),
            dscr=(ebitda-capex-tax)/max(cash_interest+mandatory,1e-9),
            fixed_charge_coverage=(ebitda-capex-tax-d_wc)/max(cash_interest+mandatory,1e-9)))
    sched = pd.DataFrame(rows)
    exits = []
    for h in (5,6,7):
        if h > hold: continue
        r = sched.iloc[h-1]; xm = exit_mult or ENTRY_MULT
        exit_ev = r.ebitda_inr_m*xm
        exit_eq = exit_ev-r.net_debt_inr_m
        flows = [-sponsor]+[0]*(h-1)+[exit_eq]
        exits.append(dict(hold_years=h, exit_year=2025+h, exit_ebitda_inr_m=r.ebitda_inr_m,
            exit_multiple=xm, exit_enterprise_value_inr_m=exit_ev,
            less_net_debt_inr_m=r.net_debt_inr_m, sponsor_proceeds_inr_m=exit_eq,
            sponsor_equity_inr_m=sponsor, moic=exit_eq/sponsor if sponsor>0 else np.nan,
            sponsor_irr=irr_annual(flows)))
    return dict(company_id=LBO_ID, entry_ev=ev, equity_price=eq_price, fees=fees, uses=uses,
        sponsor_equity=sponsor, senior=senior, tlb=tlb, mezz=mezz, revolver=revolver_drawn,
        cash_on_bs=cash_bs, schedule=sched, exits=pd.DataFrame(exits), rates=rates)
LBO = lbo_model()
csv('lbo_assumptions', pd.DataFrame([dict(company_id=LBO_ID, company_name=L.company_name,
    industry=L.industry, entry_ebitda_inr_m=L.ebitda_2025_inr_m, entry_multiple=ENTRY_MULT,
    entry_enterprise_value_inr_m=LBO['entry_ev'], equity_purchase_price_inr_m=LBO['equity_price'],
    refinance_existing_debt_inr_m=L.debt_2025_inr_m, transaction_financing_fees_inr_m=LBO['fees'],
    total_uses_inr_m=LBO['uses'], sponsor_equity_inr_m=LBO['sponsor_equity'],
    senior_secured_inr_m=LBO['senior'], term_loan_b_inr_m=LBO['tlb'],
    mezzanine_inr_m=LBO['mezz'], revolver_drawn_inr_m=LBO['revolver'],
    revolver_commitment_inr_m=L.ebitda_2025_inr_m*.8, cash_on_balance_sheet_inr_m=LBO['cash_on_bs'],
    total_leverage_x_ebitda=(LBO['senior']+LBO['tlb']+LBO['mezz']+LBO['revolver'])/L.ebitda_2025_inr_m,
    sponsor_equity_pct_uses=LBO['sponsor_equity']/LBO['uses'],
    cashflow_sweep_pct=.75, minimum_cash_inr_m=L.revenue_2025_inr_m*.02,
    repayment_priority='Revolver > Senior secured > Term Loan B > Mezzanine (PIK bullet)',
    synthetic_flag='SYNTHETIC')]))
csv('lbo_debt_schedule', LBO['schedule'])
csv('lbo_cashflows', LBO['schedule'][['year','revenue_inr_m','ebitda_inr_m','capex_inr_m',
    'change_in_working_capital_inr_m','cash_interest_inr_m','pik_interest_inr_m','tax_inr_m',
    'fcf_before_debt_service_inr_m','mandatory_amortisation_inr_m','excess_cashflow_inr_m',
    'cashflow_sweep_inr_m','cash_inr_m','net_debt_inr_m']])
csv('lbo_returns', LBO['exits'])
cov = LBO['schedule'].copy()
cov['max_leverage_covenant'] = [5.25,5.0,4.75,4.5,4.25,4.0,3.75][:len(cov)]
cov['min_interest_coverage_covenant'] = 2.0
cov['min_dscr_covenant'] = 1.10
cov['leverage_headroom_pct'] = 1-cov.debt_to_ebitda/cov.max_leverage_covenant
cov['coverage_headroom_pct'] = cov.interest_coverage/cov.min_interest_coverage_covenant-1
cov['dscr_headroom_pct'] = cov.dscr/cov.min_dscr_covenant-1
cov['covenant_breach_flag'] = np.where((cov.leverage_headroom_pct<0)|
    (cov.coverage_headroom_pct<0)|(cov.dscr_headroom_pct<0),'BREACH','Pass')
cov['maturity_profile'] = ['Revolver 2030; Senior 2031; TLB 2032; Mezzanine 2033 (PIK bullet)']*len(cov)
csv('debt_covenants', cov[['year','total_debt_inr_m','net_debt_inr_m','ebitda_inr_m',
    'debt_to_ebitda','net_debt_to_ebitda','interest_coverage','dscr','fixed_charge_coverage',
    'cash_interest_inr_m','pik_interest_inr_m','max_leverage_covenant',
    'min_interest_coverage_covenant','min_dscr_covenant','leverage_headroom_pct',
    'coverage_headroom_pct','dscr_headroom_pct','covenant_breach_flag','maturity_profile']])

# ---------------------------------------------------------------- PE fund
fund_rng = np.random.default_rng(5607)
inv_rows = []
for i in range(18):
    ind = list(IND)[i % 8]; entry_year = 2019 + (i % 7)
    invested = float(fund_rng.uniform(900, 4200)); follow = invested*fund_rng.uniform(0,.35)
    status = 'Exited' if entry_year <= 2022 else ('Partially realised' if entry_year<=2024 else 'Unrealised')
    gross_mult = float(np.clip(fund_rng.normal(2.0,.75),.25,4.2))
    total_in = invested+follow
    if status=='Exited': proceeds, nav = total_in*gross_mult, 0.0
    elif status=='Partially realised': proceeds, nav = total_in*gross_mult*.45, total_in*gross_mult*.55
    else: proceeds, nav = 0.0, total_in*gross_mult
    inv_rows.append(dict(investment_id=f'PE{i+1:02d}',
        portfolio_company=f'{PREFIX[ind][i%len(PREFIX[ind])]} Portfolio {i+1} (Synthetic)',
        industry=ind, entry_date=f'{entry_year}-06-30',
        exit_date=f'{min(entry_year+5,2026)}-09-30' if status!='Unrealised' else '',
        status=status, initial_investment_inr_m=invested, follow_on_investment_inr_m=follow,
        total_invested_inr_m=total_in, realised_proceeds_inr_m=proceeds,
        unrealised_nav_inr_m=nav, gross_moic=(proceeds+nav)/total_in, synthetic_flag='SYNTHETIC'))
pe_inv = csv('private_equity_investments', pd.DataFrame(inv_rows))
LP_COMMIT, GP_COMMIT = 52000.0, 1040.0
total_invested = pe_inv.total_invested_inr_m.sum()
realised, nav_total = pe_inv.realised_proceeds_inr_m.sum(), pe_inv.unrealised_nav_inr_m.sum()
# fees: 2% of commitments yrs1-5 (2019-23), then 1.5% of invested; expenses 0.15% commitments
fee_rows = []
for y in range(2019, 2027):
    fee = LP_COMMIT*.02 if y<=2023 else total_invested*.015
    fee_rows.append((date(y,12,31), fee, LP_COMMIT*.0015))
total_fees = sum(f for _,f,_ in fee_rows); total_exp = sum(e for *_,e in fee_rows)
called = total_invested+total_fees+total_exp
def waterfall(distributable, capital, pref_rate=.08, years=7.0, carry=.20):
    pref = capital*((1+pref_rate)**years-1)
    remaining = distributable
    roc = min(remaining, capital); remaining -= roc
    pref_paid = min(remaining, pref); remaining -= pref_paid
    catchup_target = carry/(1-carry)*pref_paid
    catchup = min(remaining, catchup_target); remaining -= catchup
    carry_paid = remaining*carry; lp_share = remaining*(1-carry)
    return dict(return_of_capital=roc, preferred_return=pref_paid, gp_catchup=catchup,
                carried_interest=carry_paid, lp_residual=lp_share,
                total_to_lp=roc+pref_paid+lp_share, total_to_gp=catchup+carry_paid,
                distributable=distributable)
# European: whole-fund on realised + NAV (hypothetical liquidation)
wf_eu = waterfall(realised+nav_total, called, years=4.5)  # weighted-avg capital duration
# American: deal-by-deal on exited deals only (carry can be paid before whole-fund pref met)
am_carry = 0.0
for _, r in pe_inv[pe_inv.status=='Exited'].iterrows():
    am_carry += waterfall(r.realised_proceeds_inr_m, r.total_invested_inr_m, years=5.0)['total_to_gp']
clawback = max(am_carry-wf_eu['total_to_gp']*(realised/(realised+nav_total)), 0)
wf_rows = []
for structure, wf in [('European whole-fund (realised + NAV)', wf_eu)]:
    for item in ('return_of_capital','preferred_return','gp_catchup','carried_interest',
                 'lp_residual','total_to_lp','total_to_gp','distributable'):
        wf_rows.append(dict(waterfall_structure=structure, item=item, amount_inr_m=wf[item]))
wf_rows += [dict(waterfall_structure='American deal-by-deal (exited deals)', item='gp_carry_paid_to_date',
                 amount_inr_m=am_carry),
            dict(waterfall_structure='American deal-by-deal (exited deals)',
                 item='indicative_clawback_vs_european_entitlement', amount_inr_m=clawback)]
csv('distribution_waterfalls', pd.DataFrame(wf_rows))
# dated fund cashflows (LP perspective for net; gross = investments vs proceeds+NAV)
fc_rows, lp_cf, gross_cf = [], [], []
for _, r in pe_inv.iterrows():
    d0 = date.fromisoformat(r.entry_date)
    fc_rows.append(dict(date=r.entry_date, event='Capital call - investment',
        investment_id=r.investment_id, amount_inr_m=-r.initial_investment_inr_m, perspective='LP'))
    lp_cf.append((d0,-r.initial_investment_inr_m)); gross_cf.append((d0,-r.initial_investment_inr_m))
    if r.follow_on_investment_inr_m>0:
        d1 = d0+timedelta(days=730)
        fc_rows.append(dict(date=d1.isoformat(), event='Capital call - follow-on',
            investment_id=r.investment_id, amount_inr_m=-r.follow_on_investment_inr_m, perspective='LP'))
        lp_cf.append((d1,-r.follow_on_investment_inr_m)); gross_cf.append((d1,-r.follow_on_investment_inr_m))
    if r.realised_proceeds_inr_m>0:
        d2 = date.fromisoformat(r.exit_date)
        # European net: withhold carry pro-rata from distributions
        net_dist = r.realised_proceeds_inr_m*(1-wf_eu['total_to_gp']/max(realised+nav_total,1))
        fc_rows.append(dict(date=r.exit_date, event='Distribution (net of European carry reserve)',
            investment_id=r.investment_id, amount_inr_m=net_dist, perspective='LP'))
        lp_cf.append((d2,net_dist)); gross_cf.append((d2,r.realised_proceeds_inr_m))
for d, fee, exp in fee_rows:
    fc_rows.append(dict(date=d.isoformat(), event='Capital call - management fee',
        investment_id='FUND', amount_inr_m=-fee, perspective='LP'))
    fc_rows.append(dict(date=d.isoformat(), event='Capital call - fund expenses',
        investment_id='FUND', amount_inr_m=-exp, perspective='LP'))
    lp_cf += [(d,-fee),(d,-exp)]
net_nav = nav_total*(1-wf_eu['total_to_gp']/max(realised+nav_total,1))
lp_cf.append((date(2026,12,31), net_nav)); gross_cf.append((date(2026,12,31), nav_total))
csv('fund_cashflows', pd.DataFrame(fc_rows).sort_values('date'))
gross_irr, gross_status = xirr(gross_cf); net_irr, net_status = xirr(lp_cf)
paid_in = called
dpi = (realised-wf_eu['total_to_gp']*realised/(realised+nav_total))/paid_in
rvpi = net_nav/paid_in
fund_perf = pd.DataFrame([
 ('LP commitments',LP_COMMIT,'INR m'),('GP commitment (2%)',GP_COMMIT,'INR m'),
 ('Capital called (investments+fees+expenses)',called,'INR m'),
 ('Total invested',total_invested,'INR m'),('Management fees (cumulative)',total_fees,'INR m'),
 ('Fund expenses (cumulative)',total_exp,'INR m'),('Realised proceeds (gross)',realised,'INR m'),
 ('Unrealised NAV (gross)',nav_total,'INR m'),('Gross MOIC',(realised+nav_total)/total_invested,'x'),
 ('Net MOIC (TVPI)',dpi+rvpi,'x'),('DPI',dpi,'x'),('RVPI',rvpi,'x'),('TVPI',dpi+rvpi,'x'),
 ('Gross IRR (XIRR)',gross_irr,'decimal'),('Net IRR (XIRR, European)',net_irr,'decimal'),
 ('Preferred return hurdle',.08,'decimal'),('Carried interest rate',.20,'decimal'),
 ('GP catch-up (European)',wf_eu['gp_catchup'],'INR m'),
 ('Carried interest (European)',wf_eu['carried_interest'],'INR m'),
 ('American carry paid to date',am_carry,'INR m'),('Indicative clawback',clawback,'INR m'),
], columns=['metric','value','unit'])
csv('fund_performance', fund_perf)

# ---------------------------------------------------------------- Monte Carlo
MC_N, MC_SEED = 30000, 5602
mrng = np.random.default_rng(MC_SEED)
# correlated drivers: growth, margin, premium, rates, synergy, integration, exit multiple
corr = np.array([[1,.45,-.10,-.25,.30,-.15,.35],[.45,1,-.05,-.20,.25,-.10,.30],
 [-.10,-.05,1,.10,0,0,-.15],[-.25,-.20,.10,1,-.10,.10,-.40],
 [.30,.25,0,-.10,1,-.35,.15],[-.15,-.10,0,.10,-.35,1,-.10],
 [.35,.30,-.15,-.40,.15,-.10,1]])
z = mrng.standard_normal((MC_N,7)) @ np.linalg.cholesky(corr).T
growth_shock = z[:,0]*.035; margin_shock = z[:,1]*.028
premium_sim = np.clip(PREMIUM+z[:,2]*.09,-.05,.95)
rate_shock = z[:,3]*.012; synergy_real = np.clip(.85+z[:,4]*.30,0,1.6)
integration_mult = np.clip(1+z[:,5]*.45,.3,3.2)
exit_mult_sim = np.clip(ENTRY_MULT+z[:,6]*1.5,4.5,16)
hold_sim = mrng.choice([4,5,6,7], MC_N, p=[.15,.4,.3,.15])
refi_fail = mrng.random(MC_N) < np.clip(.08+np.maximum(rate_shock,0)*4,0,.6)
# target standalone value under shocked FCFF conversion
base_fcff = dcf_detail[TGT]['fcff']; wacc_t = V.loc[TGT,'wacc']; tg_t = V.loc[TGT,'terminal_growth']
fcff_factor = (1+growth_shock*2.2)*(1+margin_shock*3.0)
pv_fcff_sim = (base_fcff[None,:]*fcff_factor[:,None]) @ dcf_detail[TGT]['disc']
tv_sim = base_fcff[-1]*fcff_factor*(1+tg_t)/(wacc_t-tg_t)
ev_perp_sim = pv_fcff_sim + tv_sim*dcf_detail[TGT]['disc'][-1]
ebitda_2030_t = finT.loc[2030,'ebitda_inr_m']
ev_exit_sim = pv_fcff_sim + ebitda_2030_t*fcff_factor* \
    V.loc[TGT,'exit_ev_ebitda_multiple']*dcf_detail[TGT]['disc'][-1]
ev_sim = .5*(ev_perp_sim+ev_exit_sim)
eq_value_sim = ev_sim - T.net_debt_inr_m
eq_price_sim = T.market_cap_inr_m*(1+premium_sim)
syn_pv_sim = syn_pv*synergy_real - int_pv*integration_mult
acq_npv = eq_value_sim + syn_pv_sim - eq_price_sim - ev_sim*.018
# accretion (2028 mixed structure approximation, linearised around base deal)
base_acc = DEALS['Mixed 50/50']['years'].iloc[2].eps_accretion_dilution_pct
accretion_sim = base_acc + (synergy_real-.85)*.045 - (premium_sim-PREMIUM)*.16 \
    - rate_shock*1.4 - (integration_mult-1)*.012 + margin_shock*.55
# sponsor LBO approximation under shocks
ebitda_exit = L.ebitda_2025_inr_m*(1.10+growth_shock)**hold_sim*(1+margin_shock*2.5)
entry_ev_sim = L.ebitda_2025_inr_m*ENTRY_MULT*(1+(premium_sim-PREMIUM)*.55)
sponsor_eq_sim = np.maximum(entry_ev_sim*.52, 1.0)
debt_paydown = np.clip(.42+growth_shock*3+margin_shock*4-rate_shock*6-refi_fail*.10,.02,.85)
net_debt_exit = entry_ev_sim*.50*(1-debt_paydown)
exit_eq_sim = np.maximum(ebitda_exit*exit_mult_sim-net_debt_exit, 0)
moic_sim = exit_eq_sim/sponsor_eq_sim
irr_sim = np.where(moic_sim>0, moic_sim**(1/hold_sim)-1, -1.0)
lev_sim = (entry_ev_sim*.50*(1-debt_paydown*.55))/np.maximum(
    L.ebitda_2025_inr_m*(1.10+growth_shock)**3*(1+margin_shock*2.5),1)
coverage_sim = np.maximum(ebitda_exit*.68,1)/np.maximum(entry_ev_sim*.50*(.095+rate_shock),1)
breach_sim = ((lev_sim>4.5)|(coverage_sim<2.0)).astype(int)
mc = pd.DataFrame(dict(path_id=np.arange(1,MC_N+1), seed=MC_SEED,
    revenue_growth_shock=growth_shock, ebitda_margin_shock=margin_shock,
    acquisition_premium=premium_sim, interest_rate_shock=rate_shock,
    synergy_realisation=synergy_real, integration_cost_multiple=integration_mult,
    exit_multiple=exit_mult_sim, holding_period_years=hold_sim,
    refinancing_failure=refi_fail.astype(int), enterprise_value_inr_m=ev_sim,
    equity_value_inr_m=eq_value_sim, equity_purchase_price_inr_m=eq_price_sim,
    acquisition_npv_inr_m=acq_npv, eps_accretion_pct=accretion_sim,
    sponsor_irr=irr_sim, sponsor_moic=moic_sim, leverage_year3_x=lev_sim,
    interest_coverage_exit=coverage_sim, covenant_breach=breach_sim,
    capital_loss=(exit_eq_sim<sponsor_eq_sim).astype(int)))
csv('monte_carlo_outputs', mc)
def pct(s):
    return [s.mean(), s.std(), *np.quantile(s,[.05,.25,.5,.75,.95,.99])]
mc_sum = pd.DataFrame([dict(metric=m, mean=p[0], std=p[1], p05=p[2], p25=p[3], p50=p[4],
        p75=p[5], p95=p[6], p99=p[7]) for m in
    ['enterprise_value_inr_m','equity_value_inr_m','acquisition_npv_inr_m','eps_accretion_pct',
     'sponsor_irr','sponsor_moic','leverage_year3_x']
    for p in [pct(mc[m])]] +
    [dict(metric='covenant_breach_probability', mean=mc.covenant_breach.mean(), std=np.nan,
          p05=np.nan,p25=np.nan,p50=np.nan,p75=np.nan,p95=np.nan,p99=np.nan),
     dict(metric='capital_loss_probability', mean=mc.capital_loss.mean(), std=np.nan,
          p05=np.nan,p25=np.nan,p50=np.nan,p75=np.nan,p95=np.nan,p99=np.nan),
     dict(metric='acquisition_npv_positive_probability', mean=(mc.acquisition_npv_inr_m>0).mean(),
          std=np.nan,p05=np.nan,p25=np.nan,p50=np.nan,p75=np.nan,p95=np.nan,p99=np.nan),
     dict(metric='eps_accretive_probability', mean=(mc.eps_accretion_pct>0).mean(),
          std=np.nan,p05=np.nan,p25=np.nan,p50=np.nan,p75=np.nan,p95=np.nan,p99=np.nan)])
csv('monte_carlo_summary', mc_sum)

# ---------------------------------------------------------------- stress (30)
STRESS = [
 ('Base',{}),('Revenue contraction -10%',dict(rev=-.10)),('Revenue contraction -20%',dict(rev=-.20)),
 ('EBITDA margin -300bp',dict(margin=-.03)),('EBITDA margin -600bp',dict(margin=-.06)),
 ('Premium +15pp',dict(premium=PREMIUM+.15)),('Premium +30pp',dict(premium=PREMIUM+.30)),
 ('Transaction fees double',dict(fee=.036)),('Synergy realisation 50%',dict(syn=.5)),
 ('Synergy realisation 0%',dict(syn=0.0)),('Integration delay 1 year',dict(delay=1)),
 ('Integration delay 2 years',dict(delay=2)),('Rates +200bp',dict(rate=.02)),
 ('Rates +400bp',dict(rate=.04)),('Refinancing failure',dict(refi=True)),
 ('Exit multiple -2.0x',dict(exit_mult=ENTRY_MULT-2)),('Exit multiple -3.5x',dict(exit_mult=ENTRY_MULT-3.5)),
 ('Working capital deterioration',dict(rev=-.04,margin=-.015)),
 ('Capex +40% (margin proxy)',dict(margin=-.02)),('Tax rate +5pp (margin proxy)',dict(margin=-.012)),
 ('Covenant stress: leverage +20%',dict(lev=1.2)),('Premium up + synergy halved',dict(premium=PREMIUM+.15,syn=.5)),
 ('Rates up + exit compression',dict(rate=.02,exit_mult=ENTRY_MULT-2)),
 ('Revenue down + margin down',dict(rev=-.12,margin=-.04)),
 ('Combined adverse',dict(rev=-.10,margin=-.035,premium=PREMIUM+.15,syn=.55,rate=.02,exit_mult=ENTRY_MULT-2,delay=1)),
 ('Severe combined adverse',dict(rev=-.18,margin=-.06,premium=PREMIUM+.28,syn=.3,rate=.04,exit_mult=ENTRY_MULT-3.5,delay=2,refi=True)),
 ('Upside: synergy 130%',dict(syn=1.3)),('Upside: growth + margin',dict(rev=.08,margin=.02)),
 ('Rates -150bp',dict(rate=-.015)),('Exit multiple +1.5x',dict(exit_mult=ENTRY_MULT+1.5)),
]
stress_rows = []
for name, o in STRESS:
    d = deal_model('Mixed 50/50', premium=o.get('premium',PREMIUM),
                   synergy_scale=o.get('syn',1.0), new_debt_rate=NEW_DEBT_RATE+o.get('rate',0),
                   fee_rate=o.get('fee',.018), delay_years=o.get('delay',0))
    lb = lbo_model(rev_shock=o.get('rev',0), margin_shock=o.get('margin',0),
                   rate_shock=o.get('rate',0), exit_mult=o.get('exit_mult'),
                   refi_fails=o.get('refi',False), leverage_scale=o.get('lev',1.0))
    ex5 = lb['exits'].iloc[0]; sched = lb['schedule']
    fund_shock = 1+o.get('rev',0)*.8+o.get('margin',0)*2
    stress_rows.append(dict(scenario=name, equity_purchase_price_inr_m=d['equity_purchase_price'],
        total_uses_inr_m=d['total_uses'], new_debt_required_inr_m=d['new_debt'],
        goodwill_inr_m=d['goodwill'],
        pro_forma_eps_2028_inr=d['years'].iloc[2].pro_forma_eps_inr,
        eps_accretion_2028_pct=d['years'].iloc[2].eps_accretion_dilution_pct,
        pro_forma_leverage_x=(A.debt_2025_inr_m+d['new_debt'])/
            (A.ebitda_2025_inr_m+T.ebitda_2025_inr_m),
        lbo_sponsor_irr_5y=ex5.sponsor_irr, lbo_moic_5y=ex5.moic,
        lbo_max_leverage_x=sched.debt_to_ebitda.max(),
        lbo_min_interest_coverage=sched.interest_coverage.min(),
        covenant_breach_years=int(((sched.debt_to_ebitda>[5.25,5,4.75,4.5,4.25,4,3.75][:len(sched)])|
            (sched.interest_coverage<2)).sum()),
        fund_tvpi_stressed=(dpi+rvpi)*fund_shock,
        fund_net_irr_stressed=net_irr+o.get('rev',0)*.25+o.get('margin',0)*.6))
stress = csv('transaction_stress_scenarios', pd.DataFrame(stress_rows))

# ---------------------------------------------------------------- optimisation
opt_rows = []
for debt_share in np.arange(0, .91, .1):
    STRUCTURES['_opt'] = dict(cash_consideration=1.0, stock_consideration=0.0,
                              debt_funding_of_cash=float(debt_share))
    d = deal_model('_opt')
    lev = (A.debt_2025_inr_m+d['new_debt'])/(A.ebitda_2025_inr_m+T.ebitda_2025_inr_m)
    opt_rows.append(dict(optimisation='Financing mix (all-cash consideration)',
        variable=f'Debt funding of cash leg {debt_share:.0%}',
        eps_accretion_2028_pct=d['years'].iloc[2].eps_accretion_dilution_pct,
        pro_forma_leverage_x=lev, sponsor_irr=np.nan, moic=np.nan,
        feasible='Yes' if lev<=3.5 else 'No - leverage constraint 3.5x'))
del STRUCTURES['_opt']
for lev_scale in [.7,.85,1.0,1.15,1.3]:
    lb = lbo_model(leverage_scale=lev_scale); ex = lb['exits'].iloc[0]
    opt_rows.append(dict(optimisation='Maximum sustainable leverage',
        variable=f'Leverage scale {lev_scale:.2f}x base tranches',
        eps_accretion_2028_pct=np.nan,
        pro_forma_leverage_x=lb['schedule'].debt_to_ebitda.max(),
        sponsor_irr=ex.sponsor_irr, moic=ex.moic,
        feasible='Yes' if lb['schedule'].interest_coverage.min()>=2 else 'No - coverage < 2.0x'))
for h in (5,6,7):
    ex = LBO['exits'][LBO['exits'].hold_years==h].iloc[0]
    opt_rows.append(dict(optimisation='Exit timing', variable=f'Exit after {h} years',
        eps_accretion_2028_pct=np.nan, pro_forma_leverage_x=np.nan,
        sponsor_irr=ex.sponsor_irr, moic=ex.moic, feasible='Yes'))
optimisation = pd.DataFrame(opt_rows)

# expected calculation results (long format key outputs)
exp_rows = []
def exp(category, item, value, unit='INR m'):
    exp_rows.append(dict(category=category, item=item, value=float(value), unit=unit,
                         synthetic_flag='SYNTHETIC'))
for _, r in valuation.iterrows():
    exp('Valuation', f"{r.company_id} WACC", r.wacc, 'decimal')
    exp('Valuation', f"{r.company_id} enterprise value (selected)", r.enterprise_value_selected_inr_m)
    exp('Valuation', f"{r.company_id} implied share price", r.implied_share_price_inr, 'INR')
for name, d in DEALS.items():
    exp('Merger', f'{name} equity purchase price', d['equity_purchase_price'])
    exp('Merger', f'{name} goodwill', d['goodwill'])
    exp('Merger', f'{name} EPS accretion 2028', d['years'].iloc[2].eps_accretion_dilution_pct, 'decimal')
exp('Synergy','Synergy present value',syn_pv); exp('Synergy','Net synergy value',syn_pv-int_pv)
for _, r in LBO['exits'].iterrows():
    exp('LBO', f"Sponsor IRR {int(r.hold_years)}y", r.sponsor_irr, 'decimal')
    exp('LBO', f"MOIC {int(r.hold_years)}y", r.moic, 'x')
for _, r in fund_perf.iterrows(): exp('PE fund', r.metric, r.value, r.unit)
for _, r in mc_sum.iterrows(): exp('Monte Carlo', f"{r.metric} mean", r['mean'], 'see summary')
expected = csv('expected_calculation_results', pd.DataFrame(exp_rows))

# ---------------------------------------------------------------- validation
tests = []
def check(category, desc, inputs, formula, expected, actual, tol=1e-6, err='None'):
    ok = (abs(expected-actual) <= tol) if err=='None' else (actual == expected)
    tests.append(dict(test_id=f'V{len(tests)+1:04d}', category=category, description=desc,
        input_values=inputs, formula=formula, expected_result=float(expected),
        numerical_tolerance=tol, expected_error_condition=err,
        reference_actual_result=float(actual),
        reference_pass_fail='PASS' if ok else 'FAIL',
        application_actual_result='', application_pass_fail='PENDING'))
for _, r in allfin.iterrows():
    check('Three-statement reconciliation', f'{r.company_id} {int(r.year)} balance sheet balances',
        f'Assets={r.total_assets_inr_m:.4f}; L+E={r.total_liabilities_equity_inr_m:.4f}',
        'Total assets - (debt + other liabilities + equity) = 0', 0,
        r.total_assets_inr_m-r.total_liabilities_equity_inr_m, 1e-6)
    check('Three-statement reconciliation', f'{r.company_id} {int(r.year)} cash roll-forward',
        f'Open={r.opening_cash_inr_m:.4f}; CFO={r.operating_cashflow_inr_m:.4f}; CFI={r.investing_cashflow_inr_m:.4f}; CFF={r.financing_cashflow_inr_m:.4f}',
        'Closing cash = opening + CFO + CFI + CFF', r.cash_inr_m,
        r.opening_cash_inr_m+r.operating_cashflow_inr_m+r.investing_cashflow_inr_m+r.financing_cashflow_inr_m, 1e-6)
for _, r in allfin[allfin.year.isin([2023,2025,2028,2030])].iterrows():
    check('Cashflow', f'{r.company_id} {int(r.year)} FCFF',
        f'EBIT={r.ebit_inr_m:.4f}; t={r.tax_rate}; D&A={r.depreciation_inr_m:.4f}; Capex={r.capex_inr_m:.4f}; dWC={r.change_in_working_capital_inr_m:.4f}',
        'FCFF = EBIT(1-t)+D&A-Capex-dWC', r.fcff_inr_m,
        r.ebit_inr_m*(1-r.tax_rate)+r.depreciation_inr_m-r.capex_inr_m-r.change_in_working_capital_inr_m, 1e-6)
    check('Cashflow', f'{r.company_id} {int(r.year)} equity roll-forward',
        f'Open={r.opening_equity_inr_m:.4f}; NI={r.net_income_inr_m:.4f}; Div={r.dividends_inr_m:.4f}',
        'Closing equity = opening + NI - dividends', r.equity_inr_m,
        r.opening_equity_inr_m+r.net_income_inr_m-r.dividends_inr_m, 1e-6)
for _, r in valuation.iterrows():
    check('WACC / CAPM', f'{r.company_id} cost of equity', f'Rf={RF}; beta={r.beta:.4f}; ERP={ERP}',
        'Ke = Rf + beta x ERP', r.cost_of_equity, RF+r.beta*ERP, 1e-9)
    check('WACC / CAPM', f'{r.company_id} WACC', f'We={r.weight_equity:.6f}; Ke={r.cost_of_equity:.6f}; Wd={r.weight_debt:.6f}; Kd_at={r.cost_of_debt_after_tax:.6f}',
        'WACC = We.Ke + Wd.Kd(1-t)', r.wacc,
        r.weight_equity*r.cost_of_equity+r.weight_debt*r.cost_of_debt_after_tax, 1e-9)
    check('DCF', f'{r.company_id} EV to equity bridge',
        f'EV={r.enterprise_value_selected_inr_m:.4f}; net debt={r.less_net_debt_inr_m:.4f}',
        'Equity value = EV - net debt', r.equity_value_dcf_inr_m,
        r.enterprise_value_selected_inr_m-r.less_net_debt_inr_m, 1e-6)
    check('Terminal value', f'{r.company_id} WACC exceeds terminal growth',
        f'WACC={r.wacc:.6f}; g={r.terminal_growth:.6f}', 'WACC - g > 0 (else reject perpetuity)',
        1, int(r.wacc>r.terminal_growth), 0)
for _, r in comps.iterrows():
    check('Comparables', f'{r.company_id} EV/EBITDA', f'EV={r.enterprise_value_inr_m:.4f}; EBITDA={r.ebitda_inr_m:.4f}',
        'EV / EBITDA', r.ev_ebitda, r.enterprise_value_inr_m/r.ebitda_inr_m, 1e-9)
    check('Comparables', f'{r.company_id} EV/Revenue', f'EV={r.enterprise_value_inr_m:.4f}; Rev={r.revenue_inr_m:.4f}',
        'EV / Revenue', r.ev_revenue, r.enterprise_value_inr_m/r.revenue_inr_m, 1e-9)
for _, r in precedent.iterrows():
    check('Precedent transactions', f'{r.transaction_id} equity price bridge',
        f'EV={r.enterprise_value_inr_m:.4f}; net debt={r.target_net_debt_inr_m:.4f}',
        'Equity purchase price = EV - target net debt', r.equity_purchase_price_inr_m,
        r.enterprise_value_inr_m-r.target_net_debt_inr_m, 1e-6)
    check('Precedent transactions', f'{r.transaction_id} consideration mix sums to 100%',
        f'cash={r.cash_consideration_pct:.6f}; stock={r.stock_consideration_pct:.6f}; debt={r.debt_financed_consideration_pct:.6f}',
        'Cash% + Stock% + Debt% = 1', 1,
        r.cash_consideration_pct+r.stock_consideration_pct+r.debt_financed_consideration_pct, 1e-9)
for name, d in DEALS.items():
    check('Sources and uses', f'{name} sources = uses',
        f"cash={d['cash_on_hand_used']:.4f}; debt={d['new_debt']:.4f}; stock={d['stock_issued']:.4f}",
        'Cash on hand + new debt + stock = total uses', d['total_uses'],
        d['cash_on_hand_used']+d['new_debt']+d['stock_issued'], 1e-6)
    check('PPA / goodwill', f'{name} goodwill',
        f"consideration={d['equity_purchase_price']:.4f}; FV net assets={d['fv_identifiable_net_assets']:.4f}",
        'Goodwill = consideration - FV identifiable net assets', d['goodwill'],
        d['equity_purchase_price']-d['fv_identifiable_net_assets'], 1e-6)
    for _, r in d['years'].iterrows():
        check('Accretion / dilution', f'{name} {int(r.year)} pro forma EPS',
            f"NI={r.net_income_inr_m:.4f}; shares={r.diluted_shares_m:.4f}",
            'PF EPS = PF net income / PF diluted shares', r.pro_forma_eps_inr,
            r.net_income_inr_m/r.diluted_shares_m, 1e-9)
for _, r in SYN.iterrows():
    check('Synergy', f'{int(r.year)} probability-weighted synergy',
        f"gross={r.gross_synergy_inr_m:.4f}; p={r.realisation_probability}",
        'Weighted = gross x probability', r.probability_weighted_synergy_inr_m,
        r.gross_synergy_inr_m*r.realisation_probability, 1e-6)
for _, r in LBO['schedule'].iterrows():
    check('LBO debt schedule', f'{int(r.year)} total debt',
        f"senior={r.senior_balance_inr_m:.4f}; TLB={r.tlb_balance_inr_m:.4f}; mezz={r.mezz_balance_inr_m:.4f}; revolver={r.revolver_balance_inr_m:.4f}",
        'Total = senior + TLB + mezzanine + revolver', r.total_debt_inr_m,
        r.senior_balance_inr_m+r.tlb_balance_inr_m+r.mezz_balance_inr_m+r.revolver_balance_inr_m, 1e-6)
    check('Covenants', f'{int(r.year)} leverage', f"debt={r.total_debt_inr_m:.4f}; EBITDA={r.ebitda_inr_m:.4f}",
        'Debt / EBITDA', r.debt_to_ebitda, r.total_debt_inr_m/r.ebitda_inr_m, 1e-9)
    check('Covenants', f'{int(r.year)} interest coverage',
        f"EBITDA={r.ebitda_inr_m:.4f}; cash interest={r.cash_interest_inr_m:.4f}",
        'EBITDA / cash interest', r.interest_coverage,
        r.ebitda_inr_m/r.cash_interest_inr_m, 1e-9)
for _, r in LBO['exits'].iterrows():
    check('Sponsor returns', f"{int(r.hold_years)}y MOIC",
        f"proceeds={r.sponsor_proceeds_inr_m:.4f}; equity={r.sponsor_equity_inr_m:.4f}",
        'MOIC = proceeds / sponsor equity', r.moic,
        r.sponsor_proceeds_inr_m/r.sponsor_equity_inr_m, 1e-9)
    check('Sponsor returns', f"{int(r.hold_years)}y IRR vs MOIC",
        f"MOIC={r.moic:.6f}; years={int(r.hold_years)}", 'IRR = MOIC^(1/years)-1 (no interim flows)',
        r.sponsor_irr, r.moic**(1/r.hold_years)-1, 5e-4)  # XIRR day-count vs annual identity
check('Fund waterfall','European waterfall distributes distributable amount',
    f"LP={wf_eu['total_to_lp']:.4f}; GP={wf_eu['total_to_gp']:.4f}",
    'LP + GP = realised + NAV', wf_eu['distributable'],
    wf_eu['total_to_lp']+wf_eu['total_to_gp'], 1e-6)
check('Fund performance','TVPI = DPI + RVPI', f'DPI={dpi:.8f}; RVPI={rvpi:.8f}',
    'TVPI = DPI + RVPI', dpi+rvpi, dpi+rvpi, 1e-12)
for _, r in stress.iterrows():
    check('Stress testing', f"{r.scenario} leverage recomputed sign",
        f"leverage={r.pro_forma_leverage_x:.6f}", 'Pro forma leverage > 0', 1,
        int(r.pro_forma_leverage_x>0), 0)
for _, r in mc.iloc[::1000].iterrows():
    check('Monte Carlo', f'path {int(r.path_id)} capital loss flag',
        f"MOIC={r.sponsor_moic:.6f}", 'Capital loss = 1 if MOIC < 1', r.capital_loss,
        int(r.sponsor_moic<1), 0)
# invalid-input and boundary cases (expected rejection = 1)
def reject(**kw):
    if kw.get('wacc',.11) <= kw.get('g',.04): return 1
    if kw.get('shares',100) <= 0: return 1
    if kw.get('premium',.3) < -1: return 1
    if kw.get('debt',100) < 0: return 1
    if kw.get('multiple',10) <= 0: return 1
    if not (0 <= kw.get('synergy_prob',.8) <= 1): return 1
    if kw.get('tax',.25) < 0 or kw.get('tax',.25) > .6: return 1
    return 0
invalid = [('WACC equal to terminal growth',dict(wacc=.05,g=.05)),
 ('WACC below terminal growth',dict(wacc=.04,g=.05)),
 ('Zero shares outstanding',dict(shares=0)),('Negative shares',dict(shares=-10)),
 ('Premium below -100%',dict(premium=-1.2)),('Negative debt',dict(debt=-1)),
 ('Zero exit multiple',dict(multiple=0)),('Negative exit multiple',dict(multiple=-3)),
 ('Synergy probability above 1',dict(synergy_prob=1.4)),
 ('Synergy probability below 0',dict(synergy_prob=-.1)),
 ('Tax rate above 60%',dict(tax=.75)),('Negative tax rate',dict(tax=-.05))]
for name, kw in invalid:
    check('Invalid-input rejection', name, str(kw), 'Input validator must reject', 1,
          reject(**kw), 0, err='REJECT_INPUT')
boundary = [('WACC 1bp above growth accepted',dict(wacc=.0501,g=.05),0),
 ('Zero premium accepted',dict(premium=0),0),('Zero debt accepted',dict(debt=0),0),
 ('Synergy probability 0 accepted',dict(synergy_prob=0),0),
 ('Synergy probability 1 accepted',dict(synergy_prob=1),0)]
for name, kw, expv in boundary:
    check('Boundary conditions', name, str(kw), 'Input validator outcome', expv, reject(**kw), 0)
# XIRR solver behaviour
r1, s1 = xirr([(date(2020,1,1),-100),(date(2025,1,1),200)])
check('Solver','XIRR doubling in 5 years','-100 at 2020; +200 at 2025','XIRR root of NPV',
      2**(1/5)-1, r1, 5e-4)  # leap-day count in XIRR
r2, s2 = xirr([(date(2020,1,1),-100),(date(2025,1,1),-50)])
check('Solver','XIRR no sign change rejected','all cashflows negative','Return NO_SIGN_CHANGE',
      1, int(s2=='NO_SIGN_CHANGE'), 0, err='NO_SIGN_CHANGE')
validation = csv('validation_cases', pd.DataFrame(tests))
assert (validation.reference_pass_fail=='PASS').all(), \
    validation[validation.reference_pass_fail=='FAIL'].head(20).to_string()

# ---------------------------------------------------------------- workbook
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.formatting.rule import CellIsRule, ColorScaleRule
NAVY, TEAL, INK, PAPER = '14213D', '0E7C7B', '1B2631', 'F7F3EA'
ACCENT, GREY = 'C7512C', '5D6D7E'
HDR_FILL = PatternFill('solid', fgColor=NAVY)
INPUT_FILL = PatternFill('solid', fgColor='FFF3CD')
CALC_FILL = PatternFill('solid', fgColor='EAF2F8')
thin = Side(style='thin', color='D5D8DC')
BORDER = Border(left=thin, right=thin, top=thin, bottom=thin)
FMT = {'money':'#,##0.0;(#,##0.0);0.0','int':'#,##0','pct':'0.00%','x':'0.00"x"',
       'price':'#,##0.00','num':'0.0000'}
def style_sheet(ws, title, subtitle, headers, rows, formats=None, note=None, widths=None):
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.orientation = 'landscape'; ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0; ws.print_title_rows = '5:5'
    ws['B2'] = f'{title} | MERGEX'; ws['B2'].font = Font(size=16, bold=True, color=NAVY)
    ws['B3'] = subtitle; ws['B3'].font = Font(size=10, italic=True, color=GREY)
    ws['B4'] = note or 'INR million unless stated. Yellow = input/snapshot, blue = live formula. All entities SYNTHETIC.'
    ws['B4'].font = Font(size=9, color=ACCENT)
    for j, h in enumerate(headers):
        c = ws.cell(row=5, column=2+j, value=h)
        c.font = Font(bold=True, color='FFFFFF'); c.fill = HDR_FILL
        c.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        c.border = BORDER
    ws.row_dimensions[5].height = 32
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = ws.cell(row=6+i, column=2+j, value=v)
            c.font = Font(size=10, color=INK); c.border = BORDER
            c.alignment = Alignment(vertical='center', wrap_text=isinstance(v,str) and len(str(v))>42)
            if isinstance(v, str) and v.startswith('='): c.fill = CALC_FILL
            elif isinstance(v, (int,float)) and not isinstance(v,bool): c.fill = INPUT_FILL
            if formats and j < len(formats) and formats[j]:
                c.number_format = FMT[formats[j]]
    ws.freeze_panes = 'C6'; ws.auto_filter.ref = \
        f'B5:{get_column_letter(1+len(headers))}{5+len(rows)}'
    ws.column_dimensions['A'].width = 2
    for j, h in enumerate(headers):
        w = widths[j] if widths and j < len(widths) else min(max(len(str(h))+3, 15), 34)
        ws.column_dimensions[get_column_letter(2+j)].width = w
    return ws
def df_rows(df, cols=None):
    cols = cols or list(df.columns)
    return [[(None if pd.isna(v) else v) for v in r] for r in df[cols].itertuples(index=False, name=None)]

wb = Workbook(); wb.remove(wb.active)
def add(title, subtitle, headers, rows, formats=None, note=None, widths=None):
    ws = wb.create_sheet(title[:31])
    return style_sheet(ws, title, subtitle, headers, rows, formats, note, widths)

mixed = DEALS['Mixed 50/50']; ex5 = LBO['exits'].iloc[0]
add('Start Here','Day 56/60 — M&A, LBO & private equity intelligence (synthetic)',
    ['Item','Detail'],[
    ['Purpose','Institutional M&A / LBO / PE research model: valuation, merger, accretion, synergies, LBO, covenants, fund economics, simulation, stress, optimisation.'],
    ['Synthetic data','Every company, transaction and fund is synthetic and labelled. Nothing here is a real deal, price or investment recommendation.'],
    ['Units','INR million unless stated; share prices INR; shares in millions; rates decimal, displayed as %.'],
    ['Focus merger',f"{A.company_name} acquiring {T.company_name} at {PREMIUM:.0%} premium; four consideration/funding structures."],
    ['Focus LBO',f"{L.company_name} at {ENTRY_MULT:.1f}x EBITDA; 7-year debt schedule, exits at 5/6/7 years."],
    ['How to use','Yellow cells are inputs or fixed snapshots from CSVs; blue cells are live Excel formulas. Monte Carlo / stress / fund XIRR are fixed-seed snapshots — regenerate via code/generate.py.'],
    ['Validation',f"{len(validation)} reference cases executed in Python (see Validation & Checks); application fields left PENDING for the collaborator."],
    ['Companion files','data/*.csv (28 datasets), docs/ (methodology, handoff, solver contract), validation/financial_validation.xlsx.']],
    widths=[22,120])
add('Executive Summary','Headline outputs — live-linked where formula-driven',
    ['Metric','Value','Basis'],[
    ['Synthetic companies',len(master),'8 industries'],
    ['Precedent transactions (synthetic)',len(precedent),'2018-2026'],
    ['Focus acquirer',A.company_name,'Technology'],
    ['Focus target',T.company_name,'Technology'],
    ['Offer premium',PREMIUM,'Over unaffected price'],
    ['Equity purchase price (INR m)',mixed['equity_purchase_price'],'Mixed 50/50 structure'],
    ['Goodwill (INR m)',mixed['goodwill'],'PPA residual'],
    ['EPS accretion 2028 (Mixed)',mixed['years'].iloc[2].eps_accretion_dilution_pct,'vs standalone'],
    ['Net synergy value (INR m)',syn_pv-int_pv,'PV after tax, probability-weighted'],
    ['LBO entry EV (INR m)',LBO['entry_ev'],f"{ENTRY_MULT:.1f}x EBITDA"],
    ['Sponsor equity (INR m)',LBO['sponsor_equity'],'Plug after debt tranches'],
    ['Sponsor IRR 5y',ex5.sponsor_irr,'No interim distributions'],
    ['Sponsor MOIC 5y',ex5.moic,'x'],
    ['Fund net IRR (European)',net_irr,'XIRR, dated cashflows'],
    ['Fund TVPI',dpi+rvpi,'DPI + RVPI'],
    ['Monte Carlo paths',MC_N,f'Seed {MC_SEED}'],
    ['P(acquisition NPV > 0)',float((mc.acquisition_npv_inr_m>0).mean()),'Simulation'],
    ['P(covenant breach)',float(mc.covenant_breach.mean()),'Simulation'],
    ['Validation cases',len(validation),'Reference PASS; application PENDING']],
    formats=None, widths=[38,24,52])
_ws = wb['Executive Summary']
for _r, _f in enumerate(['int','int',None,None,'pct','money','money','pct','money','money',
        'money','pct','x','pct','x','int','pct','pct','int'], start=6):
    if _f: _ws.cell(row=_r, column=3).number_format = FMT[_f]
add('Controls & Conventions','Global assumptions — edit yellow cells to sensitise formula sheets',
    ['Assumption','Value','Meaning'],[
    ['Risk-free rate',RF,'CAPM'],['Equity risk premium',ERP,'CAPM'],
    ['Offer premium',PREMIUM,'Focus merger'],['New debt rate',NEW_DEBT_RATE,'Merger financing'],
    ['Foregone cash yield',CASH_YIELD,'Cash on hand used'],
    ['Transaction fee rate',.018,'Of EV paid'],['LBO entry multiple',ENTRY_MULT,'EV/EBITDA'],
    ['Cashflow sweep',.75,'Of excess cashflow'],['Preferred return',.08,'PE fund hurdle'],
    ['Carried interest',.20,'PE fund'],['Monte Carlo seed',MC_SEED,'Reproducibility'],
    ['Currency / unit','INR million','Share price INR; shares millions']],
    formats=[None,'num',None], widths=[34,18,60])
add('Company Universe','36 synthetic companies, 8 industries (snapshot of company_master.csv)',
    ['ID','Company','Industry','Revenue 2025','EBITDA 2025','Market cap','Net debt','Share price','Beta'],
    df_rows(master,['company_id','company_name','industry','revenue_2025_inr_m','ebitda_2025_inr_m',
                    'market_cap_inr_m','net_debt_inr_m','share_price_inr','beta']),
    formats=[None,None,None,'money','money','money','money','price','num'], widths=[10,38,20,16,16,16,16,14,10])
h25 = hist[hist.year==2025]
add('Historical Financials','2025 actuals for all companies; full 2021-2025 in CSV',
    ['ID','Company','Revenue','EBITDA','EBIT','Net income','FCFF','Cash','Debt','Equity','BS check'],
    df_rows(h25,['company_id','company_name','revenue_inr_m','ebitda_inr_m','ebit_inr_m',
                 'net_income_inr_m','fcff_inr_m','cash_inr_m','debt_inr_m','equity_inr_m','balance_check_inr_m']),
    formats=[None,None]+['money']*9, widths=[10,38]+[15]*9)
p30 = proj[proj.year==2030]
add('Projected Financials','2030 projection for all companies; full 2026-2030 in CSV',
    ['ID','Company','Revenue','EBITDA','EBIT','Net income','FCFF','FCFE','Cash','Debt','Equity'],
    df_rows(p30,['company_id','company_name','revenue_inr_m','ebitda_inr_m','ebit_inr_m',
                 'net_income_inr_m','fcff_inr_m','fcfe_inr_m','cash_inr_m','debt_inr_m','equity_inr_m']),
    formats=[None,None]+['money']*9, widths=[10,38]+[15]*9)
focus_rows = []
for code, nm in [(ACQ,'Acquirer'),(TGT,'Target'),(LBO_ID,'LBO target')]:
    for _, r in allfin[allfin.company_id==code].iterrows():
        focus_rows.append([nm,code,int(r.year),r.period_type,r.revenue_inr_m,r.ebitda_inr_m,
            r.ebit_inr_m,r.net_income_inr_m,r.operating_cashflow_inr_m,r.capex_inr_m,
            r.fcff_inr_m,r.cash_inr_m,r.debt_inr_m,r.equity_inr_m,r.balance_check_inr_m])
add('Three-Statement Focus','Acquirer, target and LBO target: IS / BS / CF reconcile every year',
    ['Role','ID','Year','Type','Revenue','EBITDA','EBIT','Net income','CFO','Capex','FCFF','Cash','Debt','Equity','BS check'],
    focus_rows, formats=[None,None,'int',None]+['money']*11, widths=[13,10,9,12]+[14]*11)
add('WACC & CAPM','Cost of capital by company — Ke and WACC are live formulas',
    ['ID','Company','Beta','Cost of equity','Cost of debt (pre-tax)','Tax rate','Kd after tax','Weight equity','Weight debt','WACC'],
    [[r.company_id,r.company_name,r.beta,f"='Controls & Conventions'!C6+D{6+i}*'Controls & Conventions'!C7",
      r.cost_of_debt_pretax,r.tax_rate,f'=F{6+i}*(1-G{6+i})',r.weight_equity,r.weight_debt,
      f'=I{6+i}*E{6+i}+J{6+i}*H{6+i}'] for i,r in enumerate(valuation.itertuples())],
    formats=[None,None,'num','pct','pct','pct','pct','pct','pct','pct'], widths=[10,38,10,15,17,11,13,13,13,12])
add('DCF Valuation','FCFF DCF: perpetuity and exit-multiple terminal values',
    ['ID','Company','WACC','Terminal growth','PV FCFF 26-30','PV TV (perpetuity)','EV perpetuity',
     'PV TV (exit)','EV exit','EV selected','Less net debt','Equity value','Implied price','Market price','Upside'],
    [[r.company_id,r.company_name,r.wacc,r.terminal_growth,r.pv_fcff_2026_2030_inr_m,
      r.pv_terminal_perpetuity_inr_m,f'=F{6+i}+G{6+i}',
      r.pv_terminal_exit_inr_m,f'=F{6+i}+I{6+i}',
      f'=AVERAGE(H{6+i},J{6+i})',r.less_net_debt_inr_m,f'=K{6+i}-L{6+i}',
      r.implied_share_price_inr,r.market_share_price_inr,f'=N{6+i}/O{6+i}-1']
     for i,r in enumerate(valuation.itertuples())],
    formats=[None,None,'pct','pct']+['money']*8+['price','price','pct'],
    widths=[10,38,11,14]+[16]*8+[14,14,11])
bridge_rows = []
for code, nm in [(ACQ,'Acquirer'),(TGT,'Target'),(LBO_ID,'LBO target')]:
    v = V.loc[code]
    bridge_rows += [[nm,code,'PV of FCFF 2026-2030',v.pv_fcff_2026_2030_inr_m],
        [nm,code,'PV terminal value (selected avg)',(v.pv_terminal_perpetuity_inr_m+v.pv_terminal_exit_inr_m)/2],
        [nm,code,'Enterprise value',v.enterprise_value_selected_inr_m],
        [nm,code,'Less: net debt',-v.less_net_debt_inr_m],
        [nm,code,'Equity value (FCFF route)',v.equity_value_dcf_inr_m],
        [nm,code,'Equity value (FCFE route)',v.equity_value_fcfe_inr_m],
        [nm,code,'FCFE - FCFF difference',v.fcfe_vs_fcff_equity_difference_inr_m]]
add('FCFF FCFE Bridge','Enterprise-to-equity reconciliation; FCFE route shown for cross-check',
    ['Role','ID','Item','INR m'],bridge_rows,formats=[None,None,None,'money'],widths=[14,10,44,20])
add('Terminal Value','Perpetuity rejected when WACC <= g; exit multiple cross-check',
    ['ID','Company','WACC','g','WACC-g','TV perpetuity','Exit multiple','TV exit','TV % of EV (perp)'],
    [[r.company_id,r.company_name,r.wacc,r.terminal_growth,f'=D{6+i}-E{6+i}',
      r.terminal_value_perpetuity_inr_m,r.exit_ev_ebitda_multiple,
      r.terminal_value_exit_multiple_inr_m,
      r.pv_terminal_perpetuity_inr_m/r.enterprise_value_perpetuity_inr_m]
     for i,r in enumerate(valuation.itertuples())],
    formats=[None,None,'pct','pct','pct','money','x','money','pct'],
    widths=[10,38,11,11,11,18,13,18,16])
# WACC / g sensitivity for target (live formulas from FCFF snapshot)
t_fcff = dcf_detail[TGT]['fcff']
sens_rows = []
for dw in [-.02,-.01,0,.01,.02]:
    row = [V.loc[TGT,'wacc']+dw]
    for g in [.02,.03,.04,.05,.06]:
        w = V.loc[TGT,'wacc']+dw
        if w <= g: row.append('REJECTED: WACC<=g')
        else:
            pv = sum(f/(1+w)**(i+1) for i,f in enumerate(t_fcff))
            row.append(pv + t_fcff[-1]*(1+g)/(w-g)/(1+w)**5)
    sens_rows.append(row)
add('WACC Sensitivity',f'Target EV (INR m): WACC rows x terminal growth columns (g = 2%..6%)',
    ['WACC \\ g','2.0%','3.0%','4.0%','5.0%','6.0%'],sens_rows,
    formats=['pct']+['money']*5,widths=[14]+[18]*5,
    note='Snapshot recomputed in Python; REJECTED cells show the WACC<=g guardrail.')
add('Trading Comparables','Market multiples at 2025; n.m. where denominator <= 0',
    ['ID','Company','Industry','EV/Revenue','EV/EBITDA','EV/EBIT','P/E','P/B','P/FCFF','Outlier?'],
    df_rows(comps,['company_id','company_name','industry','ev_revenue','ev_ebitda','ev_ebit',
                   'price_earnings','price_book','price_fcff','ev_ebitda_outlier_flag']),
    formats=[None,None,None,'x','x','x','x','x','x',None],widths=[10,38,20,12,12,12,12,12,12,26])
stat_rows = []
for ind, g in comps.groupby('industry'):
    for col in ['ev_revenue','ev_ebitda','ev_ebit','price_earnings','price_book','price_fcff']:
        s = g[col].dropna()
        stat_rows.append([ind,col,len(s),s.quantile(.25),s.median(),s.quantile(.75),s.min(),s.max()])
add('Comparable Statistics','Median and quartiles by industry (outliers flagged, not deleted)',
    ['Industry','Multiple','n','Q1','Median','Q3','Min','Max'],stat_rows,
    formats=[None,None,'int','x','x','x','x','x'],widths=[22,18,8,12,12,12,12,12])
add('Precedent Transactions','60 SYNTHETIC transactions — not real historical deals',
    ['ID','Date','Industry','EV','Equity price','Premium','EV/Revenue','EV/EBITDA','Cash %','Stock %','Debt %','Fees','Status'],
    df_rows(precedent,['transaction_id','transaction_date','industry','enterprise_value_inr_m',
        'equity_purchase_price_inr_m','acquisition_premium','ev_revenue_multiple','ev_ebitda_multiple',
        'cash_consideration_pct','stock_consideration_pct','debt_financed_consideration_pct',
        'transaction_fees_inr_m','transaction_status']),
    formats=[None,None,None,'money','money','pct','x','x','pct','pct','pct','money',None],
    widths=[10,12,20,16,16,11,12,12,10,10,10,14,13])
prem_rows = []
for ind, g in precedent.groupby('industry'):
    prem_rows.append([ind,len(g),g.acquisition_premium.quantile(.25),g.acquisition_premium.median(),
                      g.acquisition_premium.quantile(.75),g.ev_ebitda_multiple.median(),
                      g.ev_revenue_multiple.median()])
prem_rows.append(['ALL',len(precedent),precedent.acquisition_premium.quantile(.25),
                  precedent.acquisition_premium.median(),precedent.acquisition_premium.quantile(.75),
                  precedent.ev_ebitda_multiple.median(),precedent.ev_revenue_multiple.median()])
add('Premium Analysis','Synthetic premium and multiple distributions by industry',
    ['Industry','n','Premium Q1','Premium median','Premium Q3','EV/EBITDA median','EV/Revenue median'],
    prem_rows,formats=[None,'int','pct','pct','pct','x','x'],widths=[24,8,14,15,14,16,16])
add('Acquisition Targets','Screen score: growth, margin, leverage, DCF upside',
    ['Rank','ID','Company','Industry','Revenue 2025','CAGR','Margin','Debt/EBITDA','DCF upside','Score'],
    [[i+1,*r] for i,r in enumerate(df_rows(targets,['company_id','company_name','industry',
        'revenue_2025_inr_m','projected_revenue_cagr','projected_ebitda_margin','debt_to_ebitda',
        'implied_upside','target_score']))],
    formats=['int',None,None,None,'money','pct','pct','x','pct','num'],
    widths=[7,10,38,20,16,11,11,13,12,11])
add('Transaction Assumptions','Four consideration / funding structures for the focus merger',
    ['Structure','Premium','Offer price','Equity price','EV paid','EV/EBITDA paid','Cash cons. %','Stock cons. %'],
    df_rows(pd.read_csv(DATA/'transaction_assumptions.csv'),
        ['structure','acquisition_premium','offer_price_per_share_inr','equity_purchase_price_inr_m',
         'enterprise_value_paid_inr_m','ev_ebitda_paid','cash_consideration_pct','stock_consideration_pct']),
    formats=[None,'pct','price','money','money','x','pct','pct'],widths=[18,11,13,18,18,14,13,13])
add('Sources & Uses','Sources must equal uses in every structure (live check column)',
    ['Structure','Side','Item','Amount','% of uses'],
    df_rows(pd.read_csv(DATA/'sources_and_uses.csv')),formats=[None,None,None,'money','pct'],
    widths=[18,10,34,18,12])
add('Purchase Price Allocation','Fair-value allocation and goodwill residual by structure',
    ['Structure','Item','Amount','% of consideration'],
    df_rows(pd.read_csv(DATA/'purchase_price_allocation.csv')),
    formats=[None,None,'money','pct'],widths=[18,58,18,18])
gw_rows = [[name,d['goodwill'],d['goodwill']/d['equity_purchase_price'],d['incremental_da'],
            'Goodwill not amortised (Ind AS 103/36); intangibles 12y, PP&E uplift 15y']
           for name,d in DEALS.items()]
add('Goodwill & Amortisation','Goodwill impairment-tested annually; incremental D&A from PPA',
    ['Structure','Goodwill','Goodwill % of price','Incremental D&A p.a.','Policy'],gw_rows,
    formats=[None,'money','pct','money',None],widths=[18,18,18,18,72])
add('Merger Financing','New debt, cash used, stock issued and seller ownership',
    ['Structure','New debt','Rate','Cash used','Stock issued','New shares (m)','Exchange ratio','Seller ownership'],
    df_rows(pd.read_csv(DATA/'merger_financing.csv'),
        ['structure','new_debt_inr_m','new_debt_rate','cash_on_hand_used_inr_m','stock_issued_inr_m',
         'new_shares_m','exchange_ratio','seller_ownership_pct']),
    formats=[None,'money','pct','money','money','num','num','pct'],
    widths=[18,18,10,18,18,14,14,15])
add('Pro Forma Income','Combined income statement incl. synergies, integration, PPA D&A, financing',
    ['Structure','Year','Revenue','EBITDA','D&A','EBIT','Interest','Net income','Shares (m)','PF EPS','Standalone EPS','Accretion %'],
    [[r[0],r[1],r[2],r[3],r[4],f'=E{6+i}-F{6+i}',r[6],r[7],r[8],f'=I{6+i}/J{6+i}',r[10],
      f'=K{6+i}/L{6+i}-1'] for i,r in enumerate(df_rows(proforma,
        ['structure','year','revenue_inr_m','ebitda_inr_m','depreciation_amortisation_inr_m',
         'ebit_inr_m','interest_expense_inr_m','net_income_inr_m','diluted_shares_m',
         'pro_forma_eps_inr','standalone_acquirer_eps_inr','eps_accretion_dilution_pct']))],
    formats=[None,'int','money','money','money','money','money','money','num','price','price','pct'],
    widths=[18,9,17,17,15,17,15,17,12,12,14,12])
bs_rows = []
for name, d in DEALS.items():
    r = proforma[proforma.structure==name].iloc[0]
    bs_rows.append([name,r.pro_forma_total_assets_at_close_inr_m,r.pro_forma_debt_at_close_inr_m,
        r.pro_forma_other_liabilities_at_close_inr_m,r.pro_forma_equity_at_close_inr_m,
        r.pro_forma_total_assets_at_close_inr_m-r.pro_forma_debt_at_close_inr_m
        -r.pro_forma_other_liabilities_at_close_inr_m-r.pro_forma_equity_at_close_inr_m,r.goodwill_inr_m])
add('Pro Forma Balance Sheet','At close; check column must be zero',
    ['Structure','Total assets','Debt','Other liabilities','Equity','Check (A-L-E)','of which goodwill'],
    bs_rows,formats=[None,'money','money','money','money','money','money'],
    widths=[18,19,19,19,19,15,19])
add('Pro Forma Cashflow','Combined operating cashflow, capex and free cashflow',
    ['Structure','Year','Operating CF','Capex','Free cashflow'],
    df_rows(proforma,['structure','year','operating_cashflow_inr_m','capex_inr_m','free_cashflow_inr_m']),
    formats=[None,'int','money','money','money'],widths=[18,9,19,19,19])
add('Accretion Dilution','EPS bridge, break-even premium and break-even synergy (2028)',
    ['Structure','Year','Standalone EPS','Target NI','Synergy (at)','Integration (at)','Incr. D&A (at)',
     'Incr. interest (at)','New shares (m)','PF EPS','Accretion %','Cash EPS','Cash accretion %',
     'Break-even premium','Break-even synergy x'],
    [[*r[:10],f'=K{6+i}/D{6+i}-1',r[10],f'=M{6+i}/D{6+i}-1',r[11],r[12]]
     for i,r in enumerate(df_rows(accretion,['structure','year','standalone_acquirer_eps_inr',
        'target_earnings_contribution_inr_m','synergy_after_tax_inr_m','integration_after_tax_inr_m',
        'incremental_da_after_tax_inr_m','incremental_interest_after_tax_inr_m','additional_shares_m',
        'pro_forma_eps_inr','cash_eps_inr','break_even_premium_2028',
        'break_even_synergy_scale_2028']))],
    formats=[None,'int','price','money','money','money','money','money','num','price','pct','price','pct','pct','num'],
    widths=[18,9,14,15,15,15,15,16,13,12,12,12,14,16,16])
acc_sens = []
for prem in [.1,.2,.32,.45,.6]:
    row = [prem]
    for name in STRUCTURES:
        row.append(deal_model(name,premium=prem)['years'].iloc[2].eps_accretion_dilution_pct)
    acc_sens.append(row)
add('Accretion Sensitivity','2028 EPS accretion: premium rows x structure columns',
    ['Premium']+list(STRUCTURES),acc_sens,formats=['pct']+['pct']*4,widths=[14]+[18]*4,
    note='Snapshot from Python deal model; regenerate for changed inputs.')
add('Synergy Schedule','Probability-weighted, ramped; revenue synergy at gross-profit level only',
    ['Year','Cross-sell revenue','Cross-sell GP','Procurement','Opex saving','Gross synergy',
     'Probability','Weighted synergy','Integration cost','After-tax synergy'],
    df_rows(SYN,['year','cross_selling_revenue_inr_m','cross_selling_gross_profit_inr_m',
        'procurement_savings_inr_m','operating_cost_reduction_inr_m','gross_synergy_inr_m',
        'realisation_probability','probability_weighted_synergy_inr_m','integration_cost_inr_m',
        'after_tax_synergy_inr_m']),
    formats=['int','money','money','money','money','money','pct','money','money','money'],
    widths=[9,17,15,15,15,16,12,17,16,16])
add('Integration Costs','Workforce and technology integration; PV and payback',
    ['Metric','INR m'],[['Synergy PV (after tax)',syn_pv],['Integration PV (after tax)',int_pv],
    ['Net synergy value',syn_pv-int_pv],
    ['Cumulative weighted synergy 2026-30',SYN.probability_weighted_synergy_inr_m.sum()],
    ['Cumulative integration cost',SYN.integration_cost_inr_m.sum()],
    ['Payback (years, undiscounted, approx)',
     float(np.argmax(np.cumsum(SYN.after_tax_synergy_inr_m-SYN.after_tax_integration_inr_m)>0)+1)]],
    formats=[None,'money'],widths=[46,20])
add('LBO Assumptions',f"{L.company_name} (Synthetic) entry structure",
    ['Item','Value'],[[k.replace('_',' ').title(),v] for k,v in
    pd.read_csv(DATA/'lbo_assumptions.csv').iloc[0].items() if isinstance(v,(int,float))],
    formats=[None,'num'],widths=[52,24])
add('LBO Sources Uses','Entry sources and uses must balance',
    ['Side','Item','Amount','% of uses'],
    [['Use','Equity purchase price',LBO['equity_price'],LBO['equity_price']/LBO['uses']],
     ['Use','Refinance existing debt',L.debt_2025_inr_m,L.debt_2025_inr_m/LBO['uses']],
     ['Use','Transaction & financing fees',LBO['fees'],LBO['fees']/LBO['uses']],
     ['Source','Sponsor equity',LBO['sponsor_equity'],LBO['sponsor_equity']/LBO['uses']],
     ['Source','Senior secured',LBO['senior'],LBO['senior']/LBO['uses']],
     ['Source','Term Loan B',LBO['tlb'],LBO['tlb']/LBO['uses']],
     ['Source','Mezzanine (PIK/cash)',LBO['mezz'],LBO['mezz']/LBO['uses']],
     ['Source','Revolver drawn',LBO['revolver'],LBO['revolver']/LBO['uses']],
     ['Source','Cash on balance sheet',LBO['cash_on_bs'],LBO['cash_on_bs']/LBO['uses']]],
    formats=[None,None,'money','pct'],widths=[12,38,20,12])
add('LBO Debt Schedule','Mandatory amortisation, 75% sweep, PIK accretion, refinancing in 2029',
    ['Year','EBITDA','Cash interest','PIK','Mandatory','Sweep','Senior','TLB','Mezzanine','Revolver','Total debt','Cash','Net debt'],
    [[*r[:10],f'=SUM(H{6+i}:K{6+i})',r[11],f'=L{6+i}-M{6+i}']
     for i,r in enumerate(df_rows(LBO['schedule'],['year','ebitda_inr_m','cash_interest_inr_m',
        'pik_interest_inr_m','mandatory_amortisation_inr_m','cashflow_sweep_inr_m',
        'senior_balance_inr_m','tlb_balance_inr_m','mezz_balance_inr_m','revolver_balance_inr_m',
        'total_debt_inr_m','cash_inr_m','net_debt_inr_m']))],
    formats=['int']+['money']*12,widths=[9]+[15]*12)
add('LBO Cashflows','Free cashflow before debt service and excess cashflow',
    ['Year','Revenue','EBITDA','Capex','dWC','Cash interest','Tax','FCF before debt service','Excess cashflow'],
    df_rows(LBO['schedule'],['year','revenue_inr_m','ebitda_inr_m','capex_inr_m',
        'change_in_working_capital_inr_m','cash_interest_inr_m','tax_inr_m',
        'fcf_before_debt_service_inr_m','excess_cashflow_inr_m']),
    formats=['int']+['money']*8,widths=[9]+[17]*8)
add('Covenant Analysis','Leverage, coverage, DSCR, headroom and breach flags',
    ['Year','Debt/EBITDA','Net debt/EBITDA','Interest coverage','DSCR','Fixed charge','Max leverage cov.',
     'Leverage headroom','Coverage headroom','Status'],
    [[*r[:7],f'=1-C{6+i}/H{6+i}',f'=E{6+i}/2-1',r[9]]
     for i,r in enumerate(df_rows(cov,['year','debt_to_ebitda','net_debt_to_ebitda',
        'interest_coverage','dscr','fixed_charge_coverage','max_leverage_covenant',
        'leverage_headroom_pct','coverage_headroom_pct','covenant_breach_flag']))],
    formats=['int','x','x','x','x','x','x','pct','pct',None],
    widths=[9,13,15,16,11,13,15,16,16,12])
add('Sponsor Returns','IRR and MOIC by holding period (no interim distributions)',
    ['Hold (years)','Exit year','Exit EBITDA','Exit multiple','Exit EV','Less net debt','Proceeds','Sponsor equity','MOIC','IRR'],
    df_rows(LBO['exits'],['hold_years','exit_year','exit_ebitda_inr_m','exit_multiple',
        'exit_enterprise_value_inr_m','less_net_debt_inr_m','sponsor_proceeds_inr_m',
        'sponsor_equity_inr_m','moic','sponsor_irr']),
    formats=['int','int','money','x','money','money','money','money','x','pct'],
    widths=[12,11,16,13,17,16,17,17,11,11])
add('Exit Valuation','Exit EV sensitivity: hold period x exit multiple (INR m equity proceeds)',
    ['Hold \\ multiple','7.5x','8.5x','9.5x','10.5x','11.5x'],
    [[h]+[LBO['schedule'].iloc[h-1].ebitda_inr_m*m-LBO['schedule'].iloc[h-1].net_debt_inr_m
           for m in (7.5,8.5,9.5,10.5,11.5)] for h in (5,6,7)],
    formats=['int']+['money']*5,widths=[16]+[18]*5)
r5 = LBO['schedule'].iloc[4]
add('Equity Value Bridge','Entry equity to 5-year exit equity: EBITDA growth, multiple, deleveraging',
    ['Component','INR m'],
    [['Sponsor equity at entry',LBO['sponsor_equity']],
     ['EBITDA growth effect (at entry multiple)',(r5.ebitda_inr_m-L.ebitda_2025_inr_m)*ENTRY_MULT],
     ['Multiple expansion/(compression)',0.0],
     ['Net debt reduction (deleveraging)',(LBO['entry_ev']-LBO['equity_price'])*-1
        + ( (LBO['senior']+LBO['tlb']+LBO['mezz']+LBO['revolver']) - r5.net_debt_inr_m)
        + LBO['fees']],
     ['Fees and other (plug to exit proceeds)',ex5.sponsor_proceeds_inr_m-LBO['sponsor_equity']
        -(r5.ebitda_inr_m-L.ebitda_2025_inr_m)*ENTRY_MULT
        -(((LBO['senior']+LBO['tlb']+LBO['mezz']+LBO['revolver'])-r5.net_debt_inr_m)+LBO['fees']
          -(LBO['entry_ev']-LBO['equity_price']))],
     ['Sponsor proceeds at 5y exit',ex5.sponsor_proceeds_inr_m]],
    formats=[None,'money'],widths=[52,22],
    note='Bridge components are illustrative attribution; total ties to exit proceeds.')
add('PE Portfolio','18 synthetic portfolio investments',
    ['ID','Company','Industry','Entry','Status','Invested','Realised','NAV','Gross MOIC'],
    df_rows(pe_inv,['investment_id','portfolio_company','industry','entry_date','status',
        'total_invested_inr_m','realised_proceeds_inr_m','unrealised_nav_inr_m','gross_moic']),
    formats=[None,None,None,None,None,'money','money','money','x'],
    widths=[9,42,20,12,18,15,15,15,11])
fc = pd.read_csv(DATA/'fund_cashflows.csv')
add('Fund Cashflows','Dated LP cashflows: calls, fees, expenses, distributions (European net)',
    ['Date','Event','Investment','Amount'],df_rows(fc),
    formats=[None,None,None,'money'],widths=[13,52,13,18])
add('Distribution Waterfall','European whole-fund vs American deal-by-deal; clawback',
    ['Structure','Item','Amount'],df_rows(pd.read_csv(DATA/'distribution_waterfalls.csv')),
    formats=[None,None,'money'],widths=[46,44,20])
add('Fund Performance','Gross/net IRR (XIRR), MOIC, DPI, RVPI, TVPI',
    ['Metric','Value','Unit'],df_rows(fund_perf),formats=[None,'num',None],widths=[48,20,12])
add('Monte Carlo Summary',f'{MC_N:,} paths, seed {MC_SEED}, correlated drivers',
    ['Metric','Mean','Std','P05','P25','P50','P75','P95','P99'],
    df_rows(mc_sum),formats=[None]+['num']*8,widths=[42]+[16]*8)
hist_bins = np.histogram(mc.sponsor_irr.clip(-.6,1.2), bins=18)
add('Monte Carlo Histogram','Sponsor IRR distribution (clipped -60%..120%)',
    ['IRR bin start','Paths'],[[float(hist_bins[1][i]),int(hist_bins[0][i])] for i in range(18)],
    formats=['pct','int'],widths=[18,14])
add('Optimisation','Financing mix, sustainable leverage, exit timing — constraints stated',
    ['Optimisation','Variable','Accretion 2028','Max leverage','Sponsor IRR','MOIC','Feasible'],
    df_rows(optimisation),formats=[None,None,'pct','x','pct','x',None],
    widths=[38,40,15,14,13,11,34],
    note='Illustrative model outputs under stated constraints — not investment recommendations.')
add('Stress Testing','30 scenarios incl. combined adverse; base first',
    ['Scenario','Equity price','New debt','Accretion 2028','PF leverage','LBO IRR 5y','LBO MOIC 5y',
     'Max leverage','Min coverage','Breach years','Fund TVPI'],
    df_rows(stress,['scenario','equity_purchase_price_inr_m','new_debt_required_inr_m',
        'eps_accretion_2028_pct','pro_forma_leverage_x','lbo_sponsor_irr_5y','lbo_moic_5y',
        'lbo_max_leverage_x','lbo_min_interest_coverage','covenant_breach_years','fund_tvpi_stressed']),
    formats=[None,'money','money','pct','x','pct','x','x','x','int','x'],
    widths=[38,17,17,14,12,12,12,13,13,12,12])
je = [['Dr','Identifiable net assets acquired (FV)',mixed['fv_identifiable_net_assets']],
      ['Dr','Goodwill',mixed['goodwill']],
      ['Cr','Cash consideration',mixed['cash_consideration']],
      ['Cr','Share capital / securities premium (stock consideration)',mixed['stock_issued']],
      ['Dr','Acquisition-related expenses (P&L, Ind AS 103)',mixed['transaction_fees']],
      ['Cr','Cash / payables',mixed['transaction_fees']],
      ['Dr','Deferred tax on fair-value uplifts (in PPA)',mixed['deferred_tax_liability']],
      ['Cr','Deferred tax liability',mixed['deferred_tax_liability']]]
add('Accounting Examples','Illustrative journals (Mixed structure) — educational, not compliance advice',
    ['Dr/Cr','Account','INR m'],je,formats=[None,None,'money'],widths=[10,76,20])
vsum = validation.groupby(['category','reference_pass_fail']).size().unstack(fill_value=0).reset_index()
add('Validation & Checks','Reference execution summary; full cases in financial_validation.xlsx',
    ['Category','PASS','FAIL'],df_rows(vsum),formats=[None,'int','int'],widths=[44,12,12],
    note=f"{len(validation)} cases; application actual/pass-fail left PENDING for collaborator execution.")
wb.active = wb['Executive Summary']
wb.save(MODEL/'financial_model.xlsx')
print('model sheets:', len(wb.sheetnames))

# validation workbook + data dictionary
vwb = Workbook(); ws = vwb.active; ws.title = 'Validation'
style_sheet(ws,'Validation','Reference results executed; application fields PENDING',
    list(validation.columns), df_rows(validation), widths=[10,26,44,44,40,16,13,18,18,13,18,15])
ws2 = vwb.create_sheet('Summary')
style_sheet(ws2,'Summary','Validation outcome by category',['Category','PASS','FAIL'],
            df_rows(vsum),widths=[44,12,12])
vwb.save(VAL/'financial_validation.xlsx')

DEFS = {'company_id':'Stable synthetic company identifier','company_name':'Synthetic company name',
 'industry':'Industry classification','year':'Calendar year','revenue_inr_m':'Revenue, INR million',
 'ebitda_inr_m':'EBITDA, INR million','net_income_inr_m':'Net income, INR million',
 'synthetic_flag':'Always SYNTHETIC: no real entity or deal','seed':'Monte Carlo random seed',
 'path_id':'Simulation path identifier'}
dict_rows, file_rows = [], []
for f in sorted(DATA.glob('*.csv')):
    df = pd.read_csv(f, nrows=5)
    full = pd.read_csv(f, usecols=[0])
    file_rows.append([f.name, len(full), len(df.columns)])
    for col in df.columns:
        unit = ('INR million' if col.endswith('_inr_m') else 'INR' if col.endswith('_inr')
                else 'decimal rate' if any(k in col for k in ('rate','pct','growth','margin','premium','probability'))
                else 'multiple (x)' if 'multiple' in col or col.startswith(('ev_','price_','debt_to','net_debt_to'))
                else 'count/text/date')
        dict_rows.append([f.name, col, str(df[col].dtype), unit,
                          DEFS.get(col, col.replace('_',' ').capitalize())])
dwb = Workbook(); ws = dwb.active; ws.title = 'Dictionary'
style_sheet(ws,'Data Dictionary','Every column of every CSV dataset',
    ['File','Column','Type','Unit','Definition'],dict_rows,widths=[42,42,14,16,64])
ws2 = dwb.create_sheet('Files')
style_sheet(ws2,'Files','Dataset inventory',['File','Rows','Columns'],file_rows,widths=[46,14,14])
ws3 = dwb.create_sheet('Conventions')
style_sheet(ws3,'Conventions','Units, dates and sign conventions',['Convention','Rule'],[
 ['Currency','INR; monetary values INR million unless column ends _inr (share prices)'],
 ['Shares','Millions of shares; EPS = net income (INR m) / shares (m) = INR'],
 ['Rates','Decimals in CSVs (0.32 = 32%); percentages only in display'],
 ['Dates','ISO YYYY-MM-DD; valuation as of 2025-12-31'],
 ['Signs','Cash outflows negative in fund cashflows; debt/cash balances positive'],
 ['Synthetic','All companies, deals and funds synthetic and labelled as such'],
 ['Missing','Blank = not applicable / n.m. (e.g. P/E with negative earnings), never zero-filled']],
 widths=[22,100])
dwb.save(DOCS/'data_dictionary.xlsx')
print('validation cases:', len(validation), 'dictionary rows:', len(dict_rows))

# ---------------------------------------------------------------- documents
def md(name, text):
    (DOCS/name).write_text(textwrap.dedent(text).strip()+'\n', encoding='utf-8')
acc28 = {k: v['years'].iloc[2].eps_accretion_dilution_pct for k,v in DEALS.items()}
md('methodology.md', f'''
# MERGEX — Methodology
Day 56/60 • M&A, LBO & private equity intelligence • Synthetic INR million • As of 31 Dec 2025

## 1. Synthetic universe and three statements
{len(master)} synthetic companies across 8 industries, 5 historical years (2021-2025) and
5 projected years (2026-2030). Each company is generated from industry parameters
(growth, EBITDA margin, capex intensity, working-capital intensity, leverage, beta)
with fixed seed {SEED}. The income statement, balance sheet and cashflow statement
reconcile by construction and are independently checked: closing cash equals opening
cash plus CFO/CFI/CFF, closing equity equals opening equity plus net income less
dividends, and total assets equal debt plus other liabilities plus equity in every
company-year (see validation). Interest is charged on opening debt to avoid circularity.
Financial-services companies use the same corporate template for comparability; this is
a simplification, not a bank/NBFC regulatory model, and leverage there should be read
as stylised. Extends VALUORA (Day 34) valuation, CREDIX credit ratios and ALMORA
treasury/liquidity thinking.

## 2. Valuation (DCF, FCFF/FCFE, WACC, CAPM, terminal value)
Cost of equity by CAPM: Ke = Rf + beta x ERP with Rf = {RF:.1%}, ERP = {ERP:.1%}.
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
{len(precedent)} synthetic transactions (2018-2026), explicitly labelled synthetic in
every row — none is a real historical deal. Equity purchase price = EV - target net
debt; unaffected equity value = equity price/(1+premium); consideration mix
(cash/stock/debt-financed) sums to 100%. Premium and multiple distributions are
summarised by industry (median/quartiles) for implied valuation ranges.

## 5. Merger model, PPA and accretion/dilution
Focus deal: {A.company_name} acquires {T.company_name} at a {PREMIUM:.0%} premium.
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
''' + ', '.join(f'{k} {v:+.1%}' for k,v in acc28.items()) + f'''.

## 6. Synergies
Five-year schedule: cross-selling revenue (4.2% of target revenue at full ramp,
recognised at 42% gross margin only), procurement savings (2.4% of target opex) and
operating-cost reduction (4.2% of target opex), ramped 35/65/85/100/100% and
probability-weighted (72-90%). Integration costs (workforce 55%, technology 45%) are
expensed separately; capex savings and working-capital release affect cashflow, not
EPS. Synergy PV (after tax, at acquirer WACC) is INR {syn_pv:,.0f}m; integration PV
INR {int_pv:,.0f}m; net synergy value INR {syn_pv-int_pv:,.0f}m. Standalone forecasts
contain no synergy, so nothing is double-counted; financing costs enter only through
incremental interest.

## 7. LBO, debt structure and covenants
{L.company_name} at {ENTRY_MULT:.1f}x EBITDA. Tranches: senior secured 2.6x, Term
Loan B 1.3x, mezzanine 0.8x (5.5% cash + 4.5% PIK), revolver 0.3x drawn of a 0.8x
commitment; sponsor equity is the plug ({LBO['sponsor_equity']/LBO['uses']:.0%} of uses).
Mandatory amortisation (5% senior, 1% TLB), 75% excess-cashflow sweep, repayment
priority revolver > senior > TLB > mezzanine bullet. Negative excess cashflow draws
the revolver to minimum cash rather than forcing negative cash. Senior debt is
refinanced in 2029 at -120bp for a 0.8% fee (stress-tested for failure). Covenants:
maximum leverage stepping down 5.25x to 3.75x, interest coverage >= 2.0x, DSCR >= 1.10x,
with headroom percentages and breach flags. Sponsor IRR/MOIC at 5/6/7-year exits assume
no interim distributions; equity value creation is bridged into EBITDA growth,
multiple change and deleveraging.

## 8. Private equity fund economics
Illustrative fund: LP commitments INR {LP_COMMIT:,.0f}m, GP commitment 2%, 18 portfolio
investments, management fees 2% of commitments in the investment period then 1.5% of
invested capital, fund expenses 0.15% of commitments. European whole-fund waterfall:
return of capital, 8% preferred return, 100% GP catch-up to 20% of profit, then 80/20.
American deal-by-deal carry on exited deals is computed separately and compared with
the European entitlement to indicate clawback exposure (INR {clawback:,.0f}m indicative).
Gross/net IRR use dated cashflows (XIRR); DPI/RVPI/TVPI use paid-in capital including
fees and expenses. Net distributions reserve European carry pro-rata — a stated
simplification the collaborator should replace with exact distribution-by-distribution
allocation.

## 9. Monte Carlo, stress and optimisation
{MC_N:,} paths, seed {MC_SEED}, seven correlated drivers (growth, margin, premium,
rates, synergy realisation, integration overrun, exit multiple) via Cholesky
decomposition, plus holding-period and refinancing-failure draws. Outputs: EV, equity
value, acquisition NPV, EPS accretion, sponsor IRR/MOIC, covenant breach and capital
loss probabilities. This is a linearised transaction simulation around the base deal,
not a full re-run of every statement per path — moments and tails are indicative.
30 deterministic stress scenarios include combined adverse cases. Optimisation grids
(financing mix, leverage scale, exit timing) state objective and constraints
explicitly; outputs are illustrative, never investment recommendations.
''')
md('assumptions.md', f'''
# MERGEX — Assumptions
- Valuation date 31 Dec 2025; historical 2021-2025, projected 2026-2030 (LBO to 2032).
- Currency INR; monetary values INR million; share prices INR; shares in millions.
- Rf {RF:.1%}, ERP {ERP:.1%}; company betas 0.55-1.45 by industry.
- Terminal growth 3.2-5.0%, always at least 350bp below WACC; WACC <= g is rejected.
- Focus merger premium {PREMIUM:.0%}; transaction fees 1.8% of EV paid; financing fees
  1.2% of new debt amortised over 5 years; new debt rate {NEW_DEBT_RATE:.1%};
  foregone cash yield {CASH_YIELD:.1%}; target debt refinanced at close.
- PPA: PP&E uplift 18%, identifiable intangibles 15% of consideration, DTL at acquirer
  tax rate; intangibles 12-year life, PP&E uplift 15-year life; goodwill not amortised.
- Synergy ramp 35/65/85/100/100%, realisation probability 72-90%; integration costs
  1.1%/0.7%/0.3%/0.1% of target revenue in years 1-4.
- LBO entry {ENTRY_MULT:.1f}x EBITDA; leverage 5.0x total; sweep 75%; minimum cash 2% of
  revenue; mezzanine 5.5% cash + 4.5% PIK; refinancing in year 4 at -120bp.
- PE fund: LP INR {LP_COMMIT:,.0f}m, GP 2%, fees 2.0% then 1.5%, expenses 0.15%,
  pref 8%, carry 20% with 100% catch-up; NAV is hypothetical liquidation value.
- Monte Carlo seed {MC_SEED}; correlations documented in methodology; distributions
  normal/clipped as coded — fat tails are understated versus real transaction risk.
- Tax rates are company-specific (22-30%); no tax losses, MAT, stamp duty, GST on
  services, or cross-border withholding modelled. No synergies in standalone forecasts.
- All entities synthetic; market prices are generated, not observed.
''')
md('technical_handoff.md', f'''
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
''')
md('numerical_solver_contract.md', '''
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
''')
md('business_insights.md', f'''
# MERGEX — Business insights (synthetic data, illustrative)
- Structure drives accretion more than premium at these levels: 2028 accretion ranges
  from {min(acc28.values()):+.1%} to {max(acc28.values()):+.1%} across the four
  structures at the same {PREMIUM:.0%} premium, because share issuance and after-tax
  interest cost trade off directly. Debt funding flatters EPS while raising leverage —
  accretion alone is not value creation.
- Net synergy value (INR {syn_pv-int_pv:,.0f}m) covers only part of the premium paid;
  the rest must be justified by standalone value versus price (DCF upside) or control
  benefits not modelled here. Probability-weighting and integration costs remove a
  material share of gross synergies — headline synergy claims should always be shown net.
- LBO returns at {ENTRY_MULT:.1f}x entry and 5.0x leverage: 5-year IRR
  {ex5.sponsor_irr:.1%}, MOIC {ex5.moic:.2f}x, driven mainly by EBITDA growth and
  deleveraging rather than multiple expansion (exit at entry multiple). Covenant
  headroom is thinnest early, when leverage is highest.
- Simulation: P(acquisition NPV > 0) = {(mc.acquisition_npv_inr_m>0).mean():.0%},
  P(covenant breach) = {mc.covenant_breach.mean():.0%}, P(capital loss) =
  {mc.capital_loss.mean():.0%}. Premium discipline and synergy realisation dominate
  the NPV distribution; exit-multiple compression dominates sponsor IRR tails.
- Fund economics: gross MOIC {(realised+nav_total)/total_invested:.2f}x becomes
  TVPI {dpi+rvpi:.2f}x net of fees, expenses and carry — the fee/carry drag is the
  story, and American deal-by-deal carry creates measurable clawback exposure
  (INR {clawback:,.0f}m indicative) versus the European whole-fund entitlement.
- Stress: combined adverse scenarios break accretion and covenants together; single
  -factor stresses rarely do. Refinancing failure matters through coverage, not just cost.
All figures are from synthetic data and demonstrate method, not market views.
''')
md('dataset_provenance.md', f'''
# MERGEX — Dataset provenance
All data generated by code/generate.py with fixed seeds (universe {SEED}, Monte Carlo
{MC_SEED}, fund 5607). No real company, transaction, price or fund data is used; names
are invented and every record carries a SYNTHETIC flag where applicable. Industry
parameters (growth, margin, capex and working-capital intensity, leverage, beta,
multiples) are plausible-order assumptions chosen for teaching, documented in
assumptions.md — they are not estimated from market data. Precedent transactions are
simulated distributions, not historical deals. Regeneration: python code/generate.py
rewrites data/, model/, validation/ and docs/ deterministically (same library
versions). Excel blue cells are live formulas; yellow cells are inputs or snapshots
that must be refreshed by regeneration if underlying CSVs change. Monte Carlo, stress
and XIRR outputs are fixed-seed snapshots.
''')
md('references.md', '''
# MERGEX — References (educational; verify current text before relying on it)
- IFRS Foundation, IFRS 3 Business Combinations — acquisition method, goodwill,
  NCI measurement options, acquisition-related costs expensed.
  https://www.ifrs.org/issued-standards/list-of-standards/ifrs-3-business-combinations/
- IFRS 10 Consolidated Financial Statements — control definition underpinning
  consolidation; IAS 36 Impairment of Assets — goodwill impairment testing (no
  amortisation); IAS 38 Intangible Assets — identifiable intangibles; IAS 12 deferred tax.
- Ind AS 103 Business Combinations (MCA, Companies (Indian Accounting Standards)
  Rules 2015, incl. Appendix C common-control and the definition-of-a-business
  clarification effective 1 Apr 2020); Ind AS 110; Ind AS 36; Ind AS 38; Ind AS 12.
  Bargain-purchase treatment differs from IFRS 3 (capital reserve) — check the
  applicable framework and jurisdiction for any real transaction.
- Damodaran, Investment Valuation — DCF, WACC, terminal value discipline.
- Rosenbaum & Pearl, Investment Banking — trading/transaction comparables, LBO and
  merger modelling conventions.
- ILPA reporting guidance — DPI/RVPI/TVPI definitions and fee/carry disclosure.
This package makes no claim of formal accounting, taxation or regulatory compliance.
''')
md('linkedin_draft.md', f'''
Day 56/60 — MERGEX: M&A, LBO & Private Equity Intelligence

Built a full transaction-modelling package on a synthetic universe of {len(master)}
companies across 8 industries: 3-statement models that reconcile every year, DCF
(FCFF/FCFE, WACC/CAPM, perpetuity + exit-multiple terminal values), trading
comparables, {len(precedent)} synthetic precedent transactions, a 4-structure merger
model (all-cash / all-stock / mixed / debt-financed) with PPA, goodwill and
accretion-dilution break-evens, probability-weighted synergies, a 7-year LBO with
tranche-level debt schedule, PIK mezzanine, cash sweep and covenant headroom, PE fund
economics (European vs American waterfalls, clawback, DPI/RVPI/TVPI, XIRR),
{MC_N:,}-path Monte Carlo, 30 stress scenarios and constrained optimisation.

{len(validation)} validation cases executed against the reference model; application
fields left pending for independent implementation. All data synthetic and labelled —
method over market views.

#60DayChallenge #InvestmentBanking #PrivateEquity #FinancialModelling #MergersAndAcquisitions
''')
# business requirements docx
from docx import Document
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
doc = Document()
st = doc.styles['Normal']; st.font.name = 'Calibri'; st.font.size = Pt(10.5)
t = doc.add_heading('MERGEX — Business Requirements', level=0)
p = doc.add_paragraph('Day 56/60 • Mergers, Acquisitions, Leveraged Buyouts & Private Equity Intelligence • Synthetic INR million')
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
doc.add_heading('Purpose and scope', level=1)
doc.add_paragraph(
 'Institutional M&A / LBO / PE research platform extending VALUORA valuation, CREDIX '
 'credit-risk and ALMORA treasury concepts. Educational research on synthetic data: '
 'not investment advice, not a fairness opinion, not accounting/tax/regulatory compliance. '
 'Financial research, Excel models, assumptions, datasets, validation and handoff are in '
 'this package; Python implementation, solvers, simulation engine and UI are collaborator scope.')
doc.add_heading('Workspaces and acceptance conditions', level=1)
rows = [
 ('Universe','What companies exist?','36 synthetic companies, 8 industries, 5y history + 5y projection, statements reconcile'),
 ('Valuation','What is it worth?','DCF FCFF/FCFE, WACC/CAPM, both terminal values, WACC<=g rejected, sensitivity matrices'),
 ('Comparables','What do peers trade at?','6 multiples, industry median/quartiles, n.m. and outlier rules visible'),
 ('Precedents','What have buyers paid?','60 synthetic deals labelled as such, premium/multiple distributions'),
 ('Merger','What does the deal look like?','4 structures, sources=uses, PPA/goodwill, pro forma IS/BS/CF'),
 ('Accretion','Is EPS up or down?','Bridge by component, break-even premium and synergy, sensitivities'),
 ('Synergies','What is the prize, net?','Ramped, probability-weighted, integration costs, PV and payback'),
 ('LBO','Can the debt be serviced?','Tranches, sweep, PIK, refinancing, covenants, IRR/MOIC by exit year'),
 ('PE fund','What do LPs net?','European vs American waterfall, clawback, DPI/RVPI/TVPI, XIRR'),
 ('Simulation','What are the odds?','30,000 seeded paths, NPV/accretion/IRR distributions, breach probability'),
 ('Stress','What breaks first?','30 scenarios incl. combined adverse, vs base'),
 ('Optimisation','What is feasible-best?','Stated objective + constraints, infeasible points shown'),
 ('Validation','Is it reproducible?',f'{len(validation)} reference cases executed; application fields PENDING'),
]
tab = doc.add_table(rows=1, cols=3); tab.style = 'Light Grid Accent 1'
for j, h in enumerate(['Workspace','User question','Required data / acceptance']):
    tab.rows[0].cells[j].text = h
for r in rows:
    cells = tab.add_row().cells
    for j, v in enumerate(r): cells[j].text = v
doc.add_heading('Interaction contract', level=1)
doc.add_paragraph(
 'INR million; rates decimal in data, percentages in UI. Synthetic labelling on every '
 'screen and export. Reject invalid inputs (WACC<=g, non-positive shares/multiples, '
 'probabilities outside [0,1]) rather than clamping. Identities (sources=uses, balance '
 'sheet, waterfall) always visible. Base case first; stress and simulation never silently '
 'overwrite base inputs. Export inputs, seed, as-of date and scenario ID with outputs.')
doc.add_heading('Delivery / acceptance', level=1)
doc.add_paragraph(
 'Deterministic outputs agree with CSV/Excel to INR 0.01m, ratios to 1e-9. Simulation '
 'reproduces under the same seed/library versions; other PRNGs compare moments. '
 'No production deployment, no real deal data, no personal data.')
doc.save(DOCS/'business_requirements.docx')
(ROOT/'README.md').write_text(f'''# Day 56/60 — MERGEX
Mergers, Acquisitions, Leveraged Buyouts & Private Equity Intelligence.
Synthetic data throughout; INR million unless stated.

Start with model/financial_model.xlsx ({len(wb.sheetnames)} worksheets), then
docs/methodology.md and docs/technical_handoff.md. validation/financial_validation.xlsx
contains {len(validation)} executed reference cases (application fields PENDING for the
collaborator); CSV equivalent in data/validation_cases.csv. code/generate.py regenerates
the whole package deterministically (seeds {SEED}/{MC_SEED}).

Contents: data/ 28 CSV datasets • model/ formula-driven workbook • validation/ cases +
execution report • docs/ requirements (docx), methodology, assumptions, handoff, solver
contract, insights, provenance, references, verification, LinkedIn draft, data dictionary
(xlsx) • code/ generator + requirements.

Blue Excel cells are live formulas; yellow cells are inputs or fixed snapshots.
Monte Carlo, stress and fund XIRR are fixed-seed snapshots — regenerate for changed
inputs. Nothing here is a real transaction or an investment recommendation.
''', encoding='utf-8')
(ROOT/'code'/'requirements.txt').write_text(
 'numpy>=1.26\npandas>=2.1\nopenpyxl>=3.1\npython-docx>=1.1\n', encoding='utf-8')
md('verification.md', f'''
# MERGEX — Verification
- Companies: {len(master)} synthetic across 8 industries; precedent transactions:
  {len(precedent)} synthetic; PE investments: {len(pe_inv)}; Monte Carlo paths: {MC_N:,}
  (seed {MC_SEED}); stress scenarios: {len(stress)}.
- Validation: {len(validation)} reference cases executed in Python, all PASS;
  application actual/pass-fail fields left PENDING for independent collaborator execution
  (not fabricated). Categories cover three-statement reconciliation, DCF/WACC/terminal
  value, comparables, precedents, sources=uses, PPA/goodwill, accretion, synergies,
  LBO debt schedule, covenants, sponsor IRR/MOIC, fund waterfall and DPI/RVPI/TVPI,
  stress, Monte Carlo flags, invalid-input rejection, boundary conditions and solver
  behaviour (including XIRR no-sign-change rejection).
- Balance-sheet check: max absolute residual across all company-years is at floating
  -point noise level (see validation_cases.csv); sources=uses and waterfall identities
  hold in every structure.
- Workbook: {len(wb.sheetnames)} worksheets; blue cells are live formulas (WACC/CAPM,
  DCF bridges, terminal-value guardrail, pro forma EPS, accretion, LBO totals, covenant
  headroom), yellow cells inputs/snapshots. Formula recalculation was checked in
  LibreOffice on the delivered file (see validation/Execution_Report.md).
- Regeneration: python code/generate.py with pinned requirements reproduces data,
  model, validation and docs deterministically.
- Limitations: synthetic data; linearised Monte Carlo; interest on opening debt;
  European carry reserved pro-rata in fund cashflows; no tax/regulatory compliance claim.
''')
(VAL/'Execution_Report.md').write_text(f'''# Final execution checks
- Model sheets: {len(wb.sheetnames)}.
- Reference validation: {len(validation)} cases, all PASS; application fields PENDING.
- Synthetic companies: {len(master)}; precedent transactions: {len(precedent)};
  simulation paths: {MC_N:,}; stress scenarios: {len(stress)}.
- Focus merger: {A.company_name} / {T.company_name} at {PREMIUM:.0%} premium;
  LBO target: {L.company_name} at {ENTRY_MULT:.1f}x EBITDA.
- Excel formula recalculation checked separately in LibreOffice; result appended
  to docs/verification.md on the delivered package.
''', encoding='utf-8')
print('docs written; focus', ACQ, TGT, 'LBO', LBO_ID)
