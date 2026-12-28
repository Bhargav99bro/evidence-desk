"""Loopback-only HTTP server. File uploads live in memory; no telemetry."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import RLock
from urllib.parse import urlparse
import argparse, base64, json, os
from .engine import demo_index, Index, passages_from_file
from .evaluate import run_evaluation

WEB=Path(__file__).resolve().parent.parent/"web"
lock=RLock()
index=demo_index()
is_demo=True
eval_result=run_evaluation()
challenge_result=run_evaluation("holdout.json")
regression_result=run_evaluation("regression.json")
MAX_BODY=8_000_000

class Handler(BaseHTTPRequestHandler):
    def send_json(self,obj,status=200):
        body=json.dumps(obj,ensure_ascii=False).encode()
        self.send_response(status);self.send_header("Content-Type","application/json; charset=utf-8")
        self.send_header("Cache-Control","no-store");self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Content-Length",str(len(body)));self.end_headers();self.wfile.write(body)
    def valid_host(self):
        return self.headers.get("Host") in {f"127.0.0.1:{self.server.server_port}",f"localhost:{self.server.server_port}"}
    def do_GET(self):
        if not self.valid_host(): return self.send_json({"error":"Loopback host required."},403)
        path=urlparse(self.path).path
        if path=="/api/info":
            with lock:
                p=list(index.passages)
            return self.send_json({"sources":sorted(set(x.source for x in p)),"passages":len(p),"model":os.environ.get("EVIDENCEDESK_MODEL","qwen2.5:3b")})
        if path=="/api/evaluation": return self.send_json({**eval_result,"challenge":challenge_result,"regression":regression_result})
        files={"/":("index.html","text/html"),"/app.js":("app.js","text/javascript"),"/app.css":("app.css","text/css")}
        if path not in files: return self.send_json({"error":"Not found"},404)
        name,typ=files[path];body=(WEB/name).read_bytes()
        self.send_response(200);self.send_header("Content-Type",typ+"; charset=utf-8")
        self.send_header("Content-Security-Policy","default-src 'self'; script-src 'self'; style-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        self.send_header("X-Content-Type-Options","nosniff");self.send_header("Content-Length",str(len(body)));self.end_headers();self.wfile.write(body)
    def do_POST(self):
        global index,is_demo
        if not self.valid_host(): return self.send_json({"error":"Loopback host required."},403)
        # Reject cross-origin browser requests. A locked loopback port is not an auth system.
        origin=self.headers.get("Origin")
        if origin and origin not in {"http://127.0.0.1:"+str(self.server.server_port),"http://localhost:"+str(self.server.server_port)}:
            return self.send_json({"error":"Cross-origin request blocked."},403)
        try:
            n=int(self.headers.get("Content-Length","0"))
            if not 0<n<=MAX_BODY: return self.send_json({"error":"Request size invalid."},413)
            data=json.loads(self.rfile.read(n));path=urlparse(self.path).path
            if path=="/api/ask":
                with lock: current=index
                return self.send_json(current.ask(str(data.get("question","")),bool(data.get("ollama",False)),os.environ.get("EVIDENCEDESK_MODEL","qwen2.5:3b")))
            if path=="/api/reset":
                with lock:
                    index=demo_index();is_demo=True
                return self.send_json({"ok":True})
            if path=="/api/upload":
                files=data.get("files",[])
                if not isinstance(files,list) or not 1<=len(files)<=3: raise ValueError("Upload 1–3 documents at a time.")
                uploads=[]
                for f in files: uploads.extend(passages_from_file(str(f["name"]),base64.b64decode(f["content"],validate=True)))
                with lock:
                    # First upload switches to a private corpus; further uploads replace by filename.
                    existing=[] if is_demo else index.passages
                    names={p.source for p in uploads}; combined=[p for p in existing if p.source not in names]+uploads
                    if len(combined)>1000: raise ValueError("Corpus exceeds 1,000 passages.")
                    index=Index(combined);is_demo=False
                return self.send_json({"ok":True,"passages":len(combined),"sources":sorted({p.source for p in combined})})
            return self.send_json({"error":"Not found"},404)
        except (ValueError,KeyError,TypeError,UnicodeError) as e:
            return self.send_json({"error":str(e)},400)
        except Exception:
            return self.send_json({"error":"Unable to process request. Check the document format and content."},400)
    def log_message(self,format,*args):
        # Avoid query content / documents in server logs.
        pass

def main():
    p=argparse.ArgumentParser();p.add_argument("--port",type=int,default=8766);p.add_argument("--open",action="store_true");args=p.parse_args()
    server=ThreadingHTTPServer(("127.0.0.1",args.port),Handler)
    print(f"EvidenceDesk: http://127.0.0.1:{args.port}",flush=True)
    if args.open:
        import webbrowser
        from threading import Thread
        Thread(target=webbrowser.open,args=(f"http://127.0.0.1:{args.port}",),daemon=True).start()
    try:server.serve_forever()
    except KeyboardInterrupt:server.server_close()
if __name__=="__main__":main()
