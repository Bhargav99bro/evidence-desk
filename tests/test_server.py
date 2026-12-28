from http.server import ThreadingHTTPServer
from threading import Thread
import base64,json,unittest,urllib.request,urllib.error
from evidencedesk.server import Handler

class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        cls.thread=Thread(target=cls.server.serve_forever,daemon=True);cls.thread.start()
        cls.base=f'http://127.0.0.1:{cls.server.server_port}'
        cls.opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    @classmethod
    def tearDownClass(cls):cls.server.shutdown();cls.server.server_close();cls.thread.join()
    def call(self,path,data=None,headers=None):
        req=urllib.request.Request(self.base+path,data=None if data is None else json.dumps(data).encode(),headers=headers or {'Content-Type':'application/json'})
        return self.opener.open(req,timeout=15)
    def setUp(self):self.call('/api/reset',{}).close()
    def test_homepage(self):
        with self.call('/') as r: self.assertIn(b'EvidenceDesk',r.read())
    def test_ask(self):
        with self.call('/api/ask',{'question':'What is the hotel reimbursement cap per night?'}) as r:self.assertIn('3,500',json.load(r)['answer'])
    def test_info(self):
        with self.call('/api/info') as r:self.assertEqual(json.load(r)['passages'],30)
    def test_upload_replaces_demo(self):
        data={'files':[{'name':'private.md','content':base64.b64encode(b'The Orion equipment budget is 750 dollars per employee.').decode()}]}
        with self.call('/api/upload',data) as r:self.assertEqual(json.load(r)['sources'],['private.md'])
        with self.call('/api/ask',{'question':'What is the Orion equipment budget?'}) as r:self.assertIn('750 dollars',json.load(r)['answer'])
    def test_invalid_upload(self):
        with self.assertRaises(urllib.error.HTTPError) as e:self.call('/api/upload',{'files':[{'name':'x.exe','content':'YQ=='}]})
        self.assertEqual(e.exception.code,400)
    def test_cross_origin(self):
        with self.assertRaises(urllib.error.HTTPError) as e:self.call('/api/reset',{},headers={'Origin':'https://example.com'})
        self.assertEqual(e.exception.code,403)
    def test_bad_host(self):
        with self.assertRaises(urllib.error.HTTPError) as e:self.call('/api/info',headers={'Host':'example.com'})
        self.assertEqual(e.exception.code,403)
