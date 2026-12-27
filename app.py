import argparse, json, threading, webbrowser
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
import engine
ROOT=Path(__file__).resolve().parent
class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*a,**kw):super().__init__(*a,directory=str(ROOT/'web'),**kw)
    def respond(self,d,status=200):
        b=json.dumps(engine.clean(d),allow_nan=False).encode()
        self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(b)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(b)
    def do_GET(self):
        if self.path=='/api/initial':
            try:self.respond(INITIAL)
            except Exception as e:self.respond({'error':str(e)},500)
        else:super().do_GET()
    def do_POST(self):
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<=16384:raise ValueError('Invalid request length')
            q=json.loads(self.rfile.read(n))
            routes={'/api/deal':engine.deal,'/api/lbo':engine.lbo,'/api/dcf':engine.dcf,'/api/simulate':engine.simulate}
            if self.path not in routes: self.respond({'error':'Unknown endpoint'},404);return
            self.respond(routes[self.path](q))
        except (ValueError,KeyError,TypeError) as e:self.respond({'error':str(e)},400)
        except Exception as e:self.respond({'error':str(e)},500)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8056);p.add_argument('--no-browser',action='store_true');a=p.parse_args()
    try: server=ThreadingHTTPServer(('127.0.0.1',a.port),Handler)
    except OSError:raise SystemExit(f'Port {a.port} is already occupied. Close that app or use python app.py --port 8156. No browser was opened.')
    INITIAL=engine.clean(engine.initial())
    url=f'http://127.0.0.1:{a.port}/';print('MERGEX ready:',url,flush=True)
    if not a.no_browser:threading.Timer(.5,lambda:webbrowser.open_new_tab(url)).start()
    try:server.serve_forever()
    except KeyboardInterrupt:server.server_close()
