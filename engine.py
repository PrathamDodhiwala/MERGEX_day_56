"""In-memory adaptation of collaborator's supplied reproducible model."""
import json, math
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parent
SOURCE = (ROOT/'finance/code/generate.py').read_text(encoding='utf-8')
# Retain exact computational model, disable all file output, omit workbook/document generation.
SRC = SOURCE.split('# ---------------------------------------------------------------- workbook')[0]
SRC = SRC.replace("for d in (DATA, DOCS, MODEL, VAL): d.mkdir(parents=True, exist_ok=True)", "")
SRC = SRC.replace("    df.to_csv(DATA/f'{name}.csv', index=False, float_format='%.10g')", "    DATASETS[name] = df.copy()")
SRC = SRC.replace("comps.to_csv(DATA/'comparable_companies.csv', index=False, float_format='%.10g')", "DATASETS['comparable_companies'] = comps.copy()")
G = {'__file__': str(ROOT/'finance/code/generate.py'), 'DATASETS': {}}
exec(compile(SRC, 'finance/code/generate.py', 'exec'), G)
D = G['DATASETS']
def records(df): return json.loads(df.to_json(orient='records'))
def clean(v):
    if isinstance(v,pd.DataFrame): return records(v)
    if isinstance(v,dict): return {k:clean(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)): return [clean(x) for x in v]
    if isinstance(v,np.generic): return clean(v.item())
    if isinstance(v,float) and not math.isfinite(v): return None
    return v
def num(q,key,default,lo,hi):
    n=float(q.get(key,default))
    if not math.isfinite(n) or not lo<=n<=hi: raise ValueError(f'{key} must be between {lo} and {hi}')
    return n
def dcf(q):
    c=str(q.get('company',G['TGT']))
    r=G['V'].loc[c]; f=G['dcf_detail'][c]['fcff']; w=num(q,'wacc',r.wacc,.001,.8); g=num(q,'growth',r.terminal_growth,-.25,.4); x=num(q,'multiple',r.exit_ev_ebitda_multiple,.01,100)
    if w<=g: raise ValueError('WACC must exceed terminal growth.')
    if r.shares_diluted_m<=0: raise ValueError('Shares must be positive.')
    e=G['proj'].query('company_id == @c').sort_values('year').ebitda_inr_m.iloc[-1]
    def calc(a,b):
        if a<=b or a<=0:return None
        disc=(1+a)**-np.arange(1.,6); pv=float(f@disc); per=f[-1]*(1+b)/(a-b)*disc[-1]; ex=e*x*disc[-1]
        return {'pv':pv,'perpetuity':pv+per,'exit':pv+ex,'ev':pv+(per+ex)*.5,'equity':pv+(per+ex)*.5-r.less_net_debt_inr_m,'share':(pv+(per+ex)*.5-r.less_net_debt_inr_m)/r.shares_diluted_m}
    return dict(**calc(w,g),company=c,wacc=w,growth=g,multiple=x,fcff=f.tolist(),debt=r.less_net_debt_inr_m,market=r.market_share_price_inr,
        sensitivity=[{'wacc':w+i*.005,'values':[None if (z:=calc(w+i*.005,g+j*.005)) is None else z['share'] for j in range(-2,3)]} for i in range(-2,3)], growth_grid=[g+j*.005 for j in range(-2,3)])
def deal(q):
    s=q.get('structure','Mixed 50/50')
    if s not in G['STRUCTURES']:raise ValueError('Unknown structure.')
    p=num(q,'premium',.22,-1,2); syn=num(q,'synergy',1,0,2); rate=num(q,'rate',.092,0,.5); fee=num(q,'fee',.018,0,.2); delay=int(num(q,'delay',0,0,2))
    d=G['deal_model'](s,p,syn,rate,fee,delay)
    sy=G['synergy_schedule'](syn,delay)
    pv=float(((sy.after_tax_synergy_inr_m-sy.after_tax_integration_inr_m)/(1+G['V'].loc[G['ACQ'],'wacc'])**np.arange(1,6)).sum())
    return dict(**d,synergies=sy,net_synergy=pv,source_gap=d['new_debt']+d['stock_issued']+d['cash_on_hand_used']-d['total_uses'])
def lbo(q):
    ent=num(q,'entry',9.5,.1,40); exit=num(q,'exit',9.5,.1,40); lev=num(q,'leverage',1,0,2); rate=num(q,'rate',0,-.04,.2); rev=num(q,'revenue',0,-.5,.5); mar=num(q,'margin',0,-.2,.2); hold=int(num(q,'hold',5,5,7))
    d=G['lbo_model'](ent,rev,mar,rate,exit,bool(q.get('refi',False)),hold,lev)
    if d['sponsor_equity']<=0:raise ValueError('Sponsor equity must be positive; reduce leverage or increase entry valuation.')
    s=d['schedule'].copy(); s['max_leverage']=[5.25,5,4.75,4.5,4.25,4,3.75][:hold]; s['breach']=(s.debt_to_ebitda>s.max_leverage)|(s.interest_coverage<2)|(s.dscr<1.1)
    grid=[]
    for e in [exit-2,exit-1,exit,exit+1,exit+2]:
        grid.append({'exit':e,'irr':[None if e<=0 else float(G['lbo_model'](ent,rev,mar,rate,e,bool(q.get('refi',False)),h,lev)['exits'].iloc[-1].sponsor_irr) for h in (5,6,7)]})
    d['schedule']=s; d['sensitivity']=grid
    return d
MC_SRC=SRC.split('# ---------------------------------------------------------------- Monte Carlo')[1].split('# ---------------------------------------------------------------- stress')[0]
def simulate(q):
    count=int(num(q,'paths',30000,1000,100000)); seed=int(num(q,'seed',5602,0,2**32-1))
    ns=dict(G);ns['DATASETS']={}
    # local execution copies global state; no output writes or concurrent mutation.
    ns['csv']=lambda name,df:df
    exec(MC_SRC.replace('MC_N, MC_SEED = 30000, 5602',f'MC_N, MC_SEED = {count}, {seed}'),ns)
    data=ns['mc']; h={}
    for col in ['acquisition_npv_inr_m','sponsor_irr','eps_accretion_pct']:
        counts,edges=np.histogram(data[col],bins=32); h[col]={'counts':counts.tolist(),'edges':edges.tolist()}
    return {'paths':count,'seed':seed,'summary':ns['mc_sum'],'hist':h}
def validate():
    fixture=pd.read_csv(ROOT/'finance/data/validation_cases.csv')
    a=G['validation'][['test_id','reference_actual_result']].rename(columns={'reference_actual_result':'computed'})
    f=fixture.merge(a,on='test_id',validate='one_to_one')
    # CSV stores ten significant digits; round computed to the reference serialization precision.
    f['application_actual_result']=f.computed
    f['application_pass_fail']=['PASS' if abs(float(format(v,'.10g'))-e)<=t else 'FAIL' for v,e,t in zip(f.computed,f.expected_result,f.numerical_tolerance)]
    return f.drop(columns='computed')
def initial():
    keep=['company_master','valuation_assumptions','comparable_companies','acquisition_targets','precedent_transactions','transaction_assumptions','fund_performance','distribution_waterfalls','private_equity_investments','fund_cashflows','transaction_stress_scenarios','accretion_dilution_results','purchase_price_allocation','expected_calculation_results']
    return {**{k:D[k] for k in keep},'focus':{'acquirer':G['ACQ'],'target':G['TGT'],'lbo':G['LBO_ID']},'deal':deal({}),'lbo':lbo({}),'dcf':dcf({}),'mc':simulate({}),'optimisation':G['optimisation'],'validation':validate()}
