import json, sys
from urllib.request import urlopen, Request
from urllib.error import HTTPError
port=int(sys.argv[1]) if len(sys.argv)>1 else 8056
url=f'http://127.0.0.1:{port}'
def call(path, payload=None):
    req=Request(url+path,data=None if payload is None else json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    return json.load(urlopen(req))
def reject(path,payload):
    try:call(path,payload)
    except HTTPError as e:assert e.code==400, e.code
    else:raise AssertionError('Rejected input was accepted')
d=call('/api/initial')
assert len(d['company_master'])==36
assert len(d['validation'])==1485 and all(x['application_pass_fail']=='PASS' for x in d['validation'])
assert len(d['transaction_stress_scenarios'])==30
assert abs(d['deal']['source_gap'])<1e-6
for s in ['All-cash','All-stock','Mixed 50/50','Debt-financed']:
    m=call('/api/deal',{'structure':s,'premium':.35,'synergy':.5})
    assert abs(m['source_gap'])<1e-6 and len(m['years'])==5
assert call('/api/deal',{'premium':.4})['equity_purchase_price']>d['deal']['equity_purchase_price']
assert len(call('/api/lbo',{'hold':7,'exit':11})['schedule'])==7
assert call('/api/lbo',{'exit':11})['exits'][0]['sponsor_irr']>d['lbo']['exits'][0]['sponsor_irr']
assert call('/api/dcf',{'wacc':.14,'growth':.04})['share'] is not None
reject('/api/dcf',{'wacc':.04,'growth':.04});reject('/api/deal',{'premium':-1.1});reject('/api/lbo',{'exit':0})
a=call('/api/simulate',{'paths':1000,'seed':42});b=call('/api/simulate',{'paths':1000,'seed':42})
assert a==b and sum(a['hist']['sponsor_irr']['counts'])==1000
assert 'MERGEX' in urlopen(url).read().decode()
print('PASS: initial data, 1,485 validation cases, four funding structures, DCF guards, LBO sensitivities, deterministic simulation, HTML.')
