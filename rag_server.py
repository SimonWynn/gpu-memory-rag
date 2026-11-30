#!/usr/bin/env python3
import json
import os
import importlib.util
import sys
import threading
from datetime import datetime, timezone
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import rag

rag.INDEX = Path('/data/documents.json')
BASE = Path('/app')
MEM = BASE / 'gpu-memory-service.py'
os.environ.setdefault('XDG_RUNTIME_DIR', '/tmp/rag-runtime')

spec = importlib.util.spec_from_file_location('gpu_memory_service', MEM)
memory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(memory)

def mem(*args):
    command = {'action': args[0]}
    if args[0] == 'set': command['mib'] = int(args[1])
    result = memory.request(command)
    if not result.get('ok'): raise RuntimeError(result.get('error', 'memory operation failed'))
    return result

class Handler(BaseHTTPRequestHandler):
    def reply(self, status, obj):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status); self.send_header('Content-Type','application/json; charset=utf-8'); self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        if self.path != '/health': self.reply(404, {'error':'not found'}); return
        try: self.reply(200, {'status':'ok','model':'sshleifer/tiny-gpt2','device':str(device),'chunks':len(rag.load()),'memory':mem('status')})
        except Exception as e: self.reply(503, {'error':str(e)})
    def do_POST(self):
        if self.path not in ('/search', '/ask', '/add'):
            self.reply(404, {'error':'not found'}); return
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0 < n <= 1024*1024: raise ValueError('invalid request length')
            request=json.loads(self.rfile.read(n))
            if self.path == '/add':
                name=request.get('name'); text=request.get('text')
                if not isinstance(name,str) or not name or len(name)>200 or not isinstance(text,str) or not text: raise ValueError('name and text required')
                with index_lock:
                    data=[x for x in rag.load() if x['source'] != name]
                    data.extend({'source':name,'part':i+1,'text':text[j:j+800]} for i,j in enumerate(range(0,len(text),700)))
                    tmp=rag.INDEX.with_suffix('.tmp'); tmp.write_text(json.dumps(data,ensure_ascii=False),encoding='utf-8'); tmp.replace(rag.INDEX)
                self.reply(200,{'chunks':len(range(0,len(text),700))}); return
            query=request.get('query'); top=request.get('top',3)
            if not isinstance(query,str) or not query.strip() or type(top) is not int or not 1 <= top <= 10: raise ValueError('invalid query or top')
            with index_lock: matches=rag.search(query,top)
            sources=[dict(doc,score=score) for score,doc in matches]
            if self.path == '/search' or not sources: self.reply(200,{'results':sources}); return
            context='\n'.join(x['text'] for x in sources)
            prompt='Context: '+context[:1800]+'\nQuestion: '+query[:500]+'\nAnswer:'
            with model_lock:
                try:
                    os.nice(10)  # Lower priority for this request thread.
                except OSError:
                    pass
                inputs=tokenizer(prompt,return_tensors='pt',truncation=True,max_length=768)
                with torch.inference_mode():
                    output=cpu_model.generate(**inputs,max_new_tokens=40,do_sample=False,pad_token_id=tokenizer.eos_token_id)
                answer=tokenizer.decode(output[0][inputs['input_ids'].shape[1]:],skip_special_tokens=True)
            self.reply(200,{'answer':answer,'results':sources,'model':'sshleifer/tiny-gpt2'})
        except (KeyError, ValueError, TypeError, json.JSONDecodeError) as e: self.reply(400,{'error':str(e)})
        except Exception as e: self.reply(500,{'error':str(e)})

if __name__ == '__main__':
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model_path=BASE / 'tiny-gpt2'
    device=torch.device(os.getenv('MODEL_DEVICE','cuda:0'))
    tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True).to(device).eval()
    cpu_model=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True).eval()
    torch.set_num_threads(1)
    index_lock=threading.Lock(); model_lock=threading.Lock()
    auto_setting = os.getenv('GPU_AUTO_FILL', 'off').strip().lower()
    if auto_setting not in ('on', 'off'):
        raise ValueError('GPU_AUTO_FILL must be on or off')
    def run_memory():
        try:
            memory.serve(0, 256, 'fill', auto_setting == 'on')
        except BaseException as e:
            print(f'memory service failed: {e}',file=sys.stderr,flush=True)
        os._exit(1)
    worker=threading.Thread(target=run_memory,daemon=True)
    worker.start()
    for _ in range(120):
        if not worker.is_alive(): raise RuntimeError('memory service exited during startup')
        try: mem('status'); break
        except Exception: time.sleep(.5)
    else: raise RuntimeError('memory service did not become ready')
    def progress_log():
        path = Path('/data/progress.log')
        while True:
            try:
                with index_lock:
                    chunks = len(rag.load())
                stamp = datetime.now(timezone.utc).isoformat(timespec='seconds')
                line = f"{stamp} RAG service ready; indexed_chunks={chunks}\n"
                if path.exists() and path.stat().st_size >= 65536:
                    path.replace(path.with_suffix('.log.1'))
                with path.open('a', encoding='utf-8') as out:
                    out.write(line)
            except Exception as exc:
                print(f'progress log error: {exc}', file=sys.stderr, flush=True)
            time.sleep(300)
    threading.Thread(target=progress_log, daemon=True).start()
    ThreadingHTTPServer(('0.0.0.0',8000),Handler).serve_forever()
