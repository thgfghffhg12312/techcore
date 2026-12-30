import os, sys, json, time, threading, importlib.util, re, subprocess, urllib.request, hashlib, socket, traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer

print('=== CHAT API START ===', flush=True)

BUNDLE = '/kaggle/working/techcore_splitv2/techcore_splitv2_bundle'
TRAINER = os.path.join(BUNDLE, 'trainer', 'train.py')
TOK_PATH = '/kaggle/working/techcore_stage4/techcore/data/tokenizer.json'
MODEL_DIRS = {
    'pretrain_50m': '/kaggle/working/runs/pretrain_50m',
    'sft_50m': '/kaggle/working/runs/sft_50m',
}

tok = Tokenizer.from_file(TOK_PATH)
EOS = tok.token_to_id('<|eos|>')
USER = tok.token_to_id('<|user|>')
ASSISTANT = tok.token_to_id('<|assistant|>')
assert (tok.get_vocab_size(), EOS, USER, ASSISTANT) == (32768, 0, 6, 7)

spec = importlib.util.spec_from_file_location('tc_train_chat', TRAINER)
tc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tc)


def build_model(name):
    d = MODEL_DIRS[name]
    cfg = json.load(open(os.path.join(d, 'config.json'), encoding='utf-8'))
    model = tc.TechCoreLM(cfg)
    sd = load_file(os.path.join(d, 'model.safetensors'), device='cpu')
    sd['lm_head.weight'] = sd['embed_tokens.weight']
    missing, unexpected = model.load_state_dict(sd, strict=True)
    assert not missing and not unexpected
    return model.to('cuda').eval()


MODELS = {}
for _name in ('sft_50m', 'pretrain_50m'):
    t0 = time.time()
    MODELS[_name] = build_model(_name)
    print('LOADED', _name, '%.2fs' % (time.time() - t0), flush=True)
torch.cuda.empty_cache()


def apply_rope(x, cos, sin):
    half = x.shape[-1] // 2
    x0 = x[..., :half]
    x1 = x[..., half:]
    return torch.cat([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1)


@torch.inference_mode()
def model_step(model, tokens, cache):
    B, T = tokens.shape
    past = cache[0][0].shape[2] if cache and cache[0] is not None else 0
    x = model.embed_tokens(tokens)
    cos = model.rope_cos[:, past:past + T]
    sin = model.rope_sin[:, past:past + T]
    new_cache = []
    for li, layer in enumerate(model.layers):
        h = layer.ln1(x)
        q = layer.wq(h).view(B, T, layer.n_heads, layer.head_dim)
        k = layer.wk(h).view(B, T, layer.n_kv_heads, layer.head_dim)
        v = layer.wv(h).view(B, T, layer.n_kv_heads, layer.head_dim)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if layer.n_groups > 1:
            k = k.repeat_interleave(layer.n_groups, dim=2)
            v = v.repeat_interleave(layer.n_groups, dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if past > 0:
            pk, pv = cache[li]
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)
        new_cache.append((k, v))
        q = q.transpose(1, 2)
        ctx = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1))
        ctx = ctx.transpose(1, 2).contiguous().view(B, T, -1)
        x = x + layer.wo(ctx)
        h2 = layer.ln2(x)
        x = x + layer.w2(F.silu(layer.w1(h2)) * layer.w3(h2))
    x = model.ln_final(x)
    return model.lm_head(x), new_cache


@torch.inference_mode()
def generate(model, prompt_text, max_new_tokens=128, temperature=0.0, top_p=1.0, seed=None):
    ids = tok.encode(prompt_text, add_special_tokens=False).ids
    if len(ids) >= 2048:
        raise ValueError('prompt too long: %d tokens (max 2048)' % len(ids))
    max_new_tokens = int(max_new_tokens)
    max_new_tokens = max(1, min(max_new_tokens, 2048 - len(ids), 1024))
    t0 = time.time()
    logits, cache = model_step(model, torch.tensor([ids], dtype=torch.long, device='cuda'),
                               [None] * len(model.layers))
    gen = []
    stop = 'max_tokens'
    generator = None
    if temperature and temperature > 0:
        generator = torch.Generator(device='cuda')
        if seed is not None:
            generator.manual_seed(int(seed))
    for i in range(max_new_tokens):
        logit = logits[0, -1].float()
        if temperature and temperature > 0:
            probs = torch.softmax(logit / float(temperature), dim=-1)
            if top_p is not None and 0.0 < float(top_p) < 1.0:
                sp, si = torch.sort(probs, descending=True)
                cum = torch.cumsum(sp, dim=-1)
                sp = sp.masked_fill((cum - sp) > float(top_p), 0.0)
                sp = sp / sp.sum()
                nxt = int(si[torch.multinomial(sp, 1, generator=generator)].item())
            else:
                nxt = int(torch.multinomial(probs, 1, generator=generator).item())
        else:
            nxt = int(logit.argmax().item())
        if nxt == EOS:
            stop = 'eos'
            break
        gen.append(nxt)
        if i == max_new_tokens - 1:
            break
        logits, cache = model_step(model, torch.tensor([[nxt]], dtype=torch.long, device='cuda'), cache)
    text = tok.decode(gen, skip_special_tokens=True)
    return {
        'text': text,
        'prompt_tokens': len(ids),
        'completion_tokens': len(gen),
        'stop_reason': stop,
        'elapsed_s': round(time.time() - t0, 3),
    }


def messages_to_prompt(messages, add_generation_prompt=True):
    parts = []
    for m in messages:
        role = m.get('role', 'user')
        content = '' if m.get('content') is None else str(m.get('content'))
        if role == 'assistant':
            parts.append('<|assistant|>' + content + '<|eos|>')
        else:
            parts.append('<|user|>' + content + '<|eos|>')
    s = ''.join(parts)
    if add_generation_prompt:
        s += '<|assistant|>'
    return s


def single_prompt(text):
    return '<|user|>' + str(text) + '<|eos|><|assistant|>'


GEN_LOCK = threading.Lock()
START_TS = time.time()


def resolve_model(name):
    s = str(name or 'sft_50m').lower()
    if 'pretrain' in s or s in ('base', 'base_50m', 'pretrain'):
        return 'pretrain_50m'
    return 'sft_50m'


def run_chat(body):
    model_name = resolve_model(body.get('model'))
    max_new = body.get('max_new_tokens', body.get('max_new', body.get('max_tokens', 128)))
    temperature = float(body.get('temperature', 0.0) or 0.0)
    top_p = float(body.get('top_p', 1.0) or 1.0)
    seed = body.get('seed')
    if body.get('messages'):
        prompt = messages_to_prompt(body['messages'])
    elif body.get('message') is not None or body.get('prompt') is not None:
        text = body.get('message') if body.get('message') is not None else body.get('prompt')
        prompt = single_prompt(text)
    else:
        raise ValueError('provide "message" or "messages"')
    with GEN_LOCK:
        res = generate(MODELS[model_name], prompt, max_new_tokens=max_new,
                       temperature=temperature, top_p=top_p, seed=seed)
    res['model'] = model_name
    res['prompt'] = prompt
    res['reply'] = res['text']
    return res


INDEX_HTML = r'''<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TechCore 50M Chat</title>
<style>
:root { color-scheme: dark; }
* { box-sizing: border-box; }
body { margin: 0; background: #0f1115; color: #e6e8ee; font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; display: flex; flex-direction: column; height: 100vh; }
header { padding: 12px 18px; border-bottom: 1px solid #262b36; display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
header h1 { font-size: 16px; margin: 0 8px 0 0; }
header label { font-size: 12px; color: #9aa3b2; display: flex; align-items: center; gap: 6px; }
select, input[type=number] { background: #171b23; color: #e6e8ee; border: 1px solid #2b3240; border-radius: 6px; padding: 4px 6px; font-size: 12px; }
.note { font-size: 12px; color: #f0b35a; padding: 8px 18px; background: #1b1710; border-bottom: 1px solid #3a2e17; }
#chat { flex: 1; overflow-y: auto; padding: 18px; display: flex; flex-direction: column; gap: 12px; }
.msg { max-width: 860px; padding: 10px 13px; border-radius: 10px; white-space: pre-wrap; word-break: break-word; line-height: 1.45; font-size: 14px; }
.user { align-self: flex-end; background: #2457a6; }
.assistant { align-self: flex-start; background: #1c222d; border: 1px solid #2b3240; }
.meta { font-size: 11px; color: #8b95a5; margin-top: 6px; }
form { display: flex; gap: 10px; padding: 12px 18px; border-top: 1px solid #262b36; background: #12151b; }
textarea { flex: 1; min-height: 52px; max-height: 180px; resize: vertical; background: #171b23; color: #e6e8ee; border: 1px solid #2b3240; border-radius: 8px; padding: 9px 11px; font: inherit; font-size: 14px; }
button { background: #3b82f6; color: white; border: 0; border-radius: 8px; padding: 0 20px; font-size: 14px; cursor: pointer; }
button:disabled { opacity: 0.5; cursor: default; }
code { background: #171b23; padding: 1px 4px; border-radius: 4px; }
</style>
</head>
<body>
<header>
  <h1>TechCore 50M Chat</h1>
  <label>Модель <select id="model"><option value="sft_50m">sft_50m (SFT)</option><option value="pretrain_50m">pretrain_50m (Base)</option></select></label>
  <label>max_new <input id="maxnew" type="number" min="1" max="1024" value="96" style="width:70px"></label>
  <label>temperature <input id="temp" type="number" min="0" max="2" step="0.1" value="0" style="width:65px"></label>
</header>
<div class="note">Экспериментальная модель 50M (39M параметров, обучение 2000 шагов pretrain + 1000 шагов SFT). Качество низкое: возможны повторы, бессвязный текст и отсутствие EOS — это ожидаемо. API: <code>POST /api/chat</code>, <code>POST /api/generate</code>, <code>POST /v1/chat/completions</code>, <code>GET /health</code>.</div>
<div id="chat"></div>
<form id="form">
  <textarea id="input" placeholder="Напиши сообщение... (Enter — отправить, Shift+Enter — новая строка)"></textarea>
  <button id="send" type="submit">Отправить</button>
</form>
<script>
const chat = document.getElementById('chat');
const form = document.getElementById('form');
const input = document.getElementById('input');
const send = document.getElementById('send');
const history = [];
function addMsg(role, text, meta) {
  const d = document.createElement('div');
  d.className = 'msg ' + role;
  d.textContent = text || '(пусто)';
  if (meta) { const m = document.createElement('div'); m.className = 'meta'; m.textContent = meta; d.appendChild(m); }
  chat.appendChild(d);
  chat.scrollTop = chat.scrollHeight;
  return d;
}
async function sendMessage() {
  const text = input.value.trim();
  if (!text) return;
  input.value = '';
  addMsg('user', text);
  send.disabled = true;
  const pending = addMsg('assistant', '…');
  try {
    const body = {
      message: text, history: history.slice(),
      model: document.getElementById('model').value,
      max_new_tokens: parseInt(document.getElementById('maxnew').value || '96', 10),
      temperature: parseFloat(document.getElementById('temp').value || '0')
    };
    const r = await fetch('/api/chat', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || ('HTTP ' + r.status));
    pending.firstChild.textContent = data.text || '(пусто)';
    const m = document.createElement('div'); m.className = 'meta';
    m.textContent = data.model + ' · ' + data.completion_tokens + ' ток. · ' + data.stop_reason + ' · ' + data.elapsed_s + ' s';
    pending.appendChild(m);
    history.push({role: 'user', content: text});
    history.push({role: 'assistant', content: data.text || ''});
    if (history.length > 12) history.splice(0, history.length - 12);
  } catch (e) {
    pending.firstChild.textContent = 'Ошибка: ' + e.message;
  } finally {
    send.disabled = false;
    input.focus();
  }
}
form.addEventListener('submit', (e) => { e.preventDefault(); sendMessage(); });
input.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
});
</script>
</body>
</html>'''


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, fmt, *args):
        pass

    def _cors(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type, Authorization, X-API-Key')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')

    def _send_bytes(self, status, ctype, data):
        self.send_response(status)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(data)))
        self._cors()
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, status, obj):
        data = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        self._send_bytes(status, 'application/json; charset=utf-8', data)

    def _read_json(self):
        try:
            n = int(self.headers.get('Content-Length', '0'))
        except Exception:
            n = 0
        if n <= 0 or n > 4 * 1024 * 1024:
            raise ValueError('invalid body size')
        raw = self.rfile.read(n)
        try:
            return json.loads(raw.decode('utf-8'))
        except Exception as e:
            raise ValueError('invalid JSON: %s' % e)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.send_header('Content-Length', '0')
        self.end_headers()

    def do_GET(self):
        path = self.path.split('?', 1)[0].rstrip('/') or '/'
        try:
            if path == '/':
                self._send_bytes(200, 'text/html; charset=utf-8', INDEX_HTML.encode('utf-8'))
                return
            if path == '/health':
                self._send_json(200, {
                    'status': 'ok',
                    'service': 'techcore-50m-chat-api',
                    'models': sorted(MODELS.keys()),
                    'default_model': 'sft_50m',
                    'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
                    'uptime_s': round(time.time() - START_TS, 1),
                    'endpoints': ['GET /', 'GET /health', 'GET /v1/models',
                                  'POST /api/chat', 'POST /api/generate', 'POST /v1/chat/completions'],
                })
                return
            if path == '/v1/models':
                self._send_json(200, {
                    'object': 'list',
                    'data': [{'id': m, 'object': 'model', 'owned_by': 'techcore'} for m in sorted(MODELS.keys())],
                })
                return
            self._send_json(404, {'error': 'not found'})
        except Exception as e:
            self._send_json(500, {'error': str(e), 'trace': traceback.format_exc()[-1500:]})

    def do_POST(self):
        path = self.path.split('?', 1)[0].rstrip('/')
        try:
            body = self._read_json()
            if path == '/api/chat':
                res = run_chat(body)
                self._send_json(200, res)
                return
            if path in ('/api/generate', '/generate'):
                model_name = resolve_model(body.get('model'))
                max_new = body.get('max_new_tokens', body.get('max_new', body.get('max_tokens', 128)))
                temperature = float(body.get('temperature', 0.0) or 0.0)
                top_p = float(body.get('top_p', 1.0) or 1.0)
                seed = body.get('seed')
                if body.get('messages'):
                    prompt = messages_to_prompt(body['messages'])
                elif body.get('prompt') is not None:
                    prompt = body.get('prompt') if body.get('raw_prompt') else single_prompt(body.get('prompt'))
                else:
                    raise ValueError('provide "prompt" or "messages"')
                with GEN_LOCK:
                    res = generate(MODELS[model_name], prompt, max_new_tokens=max_new,
                                   temperature=temperature, top_p=top_p, seed=seed)
                res.update({'model': model_name, 'prompt': prompt, 'reply': res['text']})
                self._send_json(200, res)
                return
            if path == '/v1/chat/completions':
                model_name = resolve_model(body.get('model'))
                messages = body.get('messages')
                if not isinstance(messages, list) or not messages:
                    raise ValueError('"messages" must be a non-empty list')
                prompt = messages_to_prompt(messages)
                max_new = body.get('max_tokens', body.get('max_completion_tokens', 128))
                if max_new is None:
                    max_new = 128
                temperature = float(body.get('temperature', 0.0) or 0.0)
                top_p = float(body.get('top_p', 1.0) or 1.0)
                seed = body.get('seed')
                with GEN_LOCK:
                    res = generate(MODELS[model_name], prompt, max_new_tokens=max_new,
                                   temperature=temperature, top_p=top_p, seed=seed)
                cid = 'chatcmpl-' + hashlib.sha256((prompt + str(time.time())).encode('utf-8')).hexdigest()[:24]
                created = int(time.time())
                finish = 'stop' if res['stop_reason'] == 'eos' else 'length'
                usage = {'prompt_tokens': res['prompt_tokens'], 'completion_tokens': res['completion_tokens'],
                         'total_tokens': res['prompt_tokens'] + res['completion_tokens']}
                if body.get('stream'):
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
                    self.send_header('Cache-Control', 'no-cache')
                    self._cors()
                    self.end_headers()
                    base = {'id': cid, 'object': 'chat.completion.chunk', 'created': created, 'model': model_name}
                    text = res['text']
                    pieces = [text[i:i + 16] for i in range(0, len(text), 16)] or ['']
                    for idx, piece in enumerate(pieces):
                        chunk = dict(base)
                        chunk['choices'] = [{'index': 0, 'delta': ({'role': 'assistant', 'content': piece} if idx == 0 else {'content': piece}), 'finish_reason': None}]
                        self.wfile.write(('data: ' + json.dumps(chunk, ensure_ascii=False) + '\n\n').encode('utf-8'))
                        self.wfile.flush()
                    chunk = dict(base)
                    chunk['choices'] = [{'index': 0, 'delta': {}, 'finish_reason': finish}]
                    self.wfile.write(('data: ' + json.dumps(chunk, ensure_ascii=False) + '\n\n').encode('utf-8'))
                    self.wfile.write(b'data: [DONE]\n\n')
                    self.wfile.flush()
                    self.close_connection = True
                    return
                self._send_json(200, {
                    'id': cid, 'object': 'chat.completion', 'created': created, 'model': model_name,
                    'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': res['text']}, 'finish_reason': finish}],
                    'usage': usage,
                })
                return
            self._send_json(404, {'error': 'not found'})
        except ValueError as e:
            self._send_json(400, {'error': str(e)})
        except Exception as e:
            self._send_json(500, {'error': str(e), 'trace': traceback.format_exc()[-1500:]})


def pick_port(start=8000):
    for port in range(start, start + 30):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(('127.0.0.1', port))
            s.close()
            return port
        except OSError:
            s.close()
    raise RuntimeError('no free port')


class ReusableServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


PORT = pick_port(8000)
server = ReusableServer(('127.0.0.1', PORT), Handler)
srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
srv_thread.start()
time.sleep(0.5)

# local self-test
try:
    req = urllib.request.Request('http://127.0.0.1:%d/api/chat' % PORT,
                                 data=json.dumps({'message': 'Привет! Кто ты?', 'max_new_tokens': 24, 'model': 'sft_50m'}).encode('utf-8'),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=120) as r:
        selftest = json.loads(r.read().decode('utf-8'))
    print('CHAT_API_SELFTEST', json.dumps({'ok': True, 'tokens': selftest.get('completion_tokens'),
          'stop': selftest.get('stop_reason'), 'text': (selftest.get('text') or '')[:160]}, ensure_ascii=False), flush=True)
except Exception as e:
    print('CHAT_API_SELFTEST_FAIL', repr(e), flush=True)
    raise

# cloudflared quick tunnel
CF_BIN = '/kaggle/working/cloudflared'
CF_LOG = '/kaggle/working/cloudflared_tunnel.log'
if not os.path.exists(CF_BIN) or os.path.getsize(CF_BIN) < 1000000:
    url = 'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64'
    print('DOWNLOAD_CLOUDFLARED', url, flush=True)
    t0 = time.time()
    urllib.request.urlretrieve(url, CF_BIN)
    os.chmod(CF_BIN, 0o755)
    print('CLOUDFLARED_DOWNLOADED', os.path.getsize(CF_BIN), '%.1fs' % (time.time() - t0), flush=True)
try:
    subprocess.run([CF_BIN, '--version'], capture_output=True, timeout=20)
except Exception as e:
    print('CLOUDFLARED_VERSION_FAIL', repr(e), flush=True)


def start_tunnel():
    open(CF_LOG, 'wb').close()
    logf = open(CF_LOG, 'ab')
    proc = subprocess.Popen([CF_BIN, 'tunnel', '--no-autoupdate', '--url', 'http://127.0.0.1:%d' % PORT],
                            stdout=logf, stderr=subprocess.STDOUT)
    return proc


def wait_tunnel_url(proc, timeout=75):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return None
        try:
            txt = open(CF_LOG, encoding='utf-8', errors='ignore').read()
        except Exception:
            txt = ''
        found = re.findall(r'https://[a-z0-9-]+\.trycloudflare\.com', txt)
        if found:
            return found[-1]
        time.sleep(1)
    return None


proc = start_tunnel()
public_url = wait_tunnel_url(proc, 75)
print('CHAT_API_LOCAL http://127.0.0.1:%d' % PORT, flush=True)
if public_url is None:
    print('CHAT_API_TUNNEL_FAIL', open(CF_LOG, encoding='utf-8', errors='ignore').read()[-1200:], flush=True)
    raise RuntimeError('cloudflared tunnel did not start')
info = {'url': public_url, 'local': 'http://127.0.0.1:%d' % PORT,
        'models': sorted(MODELS.keys()), 'default_model': 'sft_50m', 'port': PORT,
        'ui': public_url + '/', 'api_chat': public_url + '/api/chat',
        'api_generate': public_url + '/api/generate',
        'api_openai': public_url + '/v1/chat/completions',
        'api_models': public_url + '/v1/models', 'health': public_url + '/health',
        'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
print('CHAT_API_READY', public_url, flush=True)
print('CHAT_API_INFO ' + json.dumps(info, ensure_ascii=False), flush=True)
print('CHAT_API_READY_END', flush=True)

last_beat = time.time()
while True:
    time.sleep(10)
    if proc.poll() is not None:
        print('CHAT_API_TUNNEL_DIED restarting', flush=True)
        proc = start_tunnel()
        new_url = wait_tunnel_url(proc, 75)
        if new_url and new_url != public_url:
            public_url = new_url
            info.update({'url': public_url, 'ui': public_url + '/', 'api_chat': public_url + '/api/chat',
                         'api_generate': public_url + '/api/generate',
                         'api_openai': public_url + '/v1/chat/completions',
                         'api_models': public_url + '/v1/models', 'health': public_url + '/health'})
            print('CHAT_API_URL_CHANGED ' + json.dumps(info, ensure_ascii=False), flush=True)
    if time.time() - last_beat > 300:
        last_beat = time.time()
        print('CHAT_API_ALIVE', time.strftime('%H:%M:%S', time.gmtime()), flush=True)
