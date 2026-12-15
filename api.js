require('dotenv').config();
const { spawn } = require('child_process');
const express = require('express');
const axios = require('axios');
const fs = require('fs');
const path = require('path');

const PORT = 3005; // HTTP lokal. Akses publik lewat Cloudflare Tunnel (cloudflared) ke http://localhost:3005
// Isi PUBLIC_URL dengan alamat https dari cloudflared, contoh: https://rangs-abc.trycloudflare.com
const PUBLIC_URL = (process.env.PUBLIC_URL || 'http://localhost:' + PORT).replace(/\/$/, '');
const TRUST_PROXY = true; // di belakang cloudflared

const GROQ_API_KEY = (process.env.GROQ_API_KEY || '').trim();
const GROQ_BASE = 'https://api.groq.com/openai/v1';
const GROQ_MODEL = 'openai/gpt-oss-120b';
const GROQ_VISION = 'qwen/qwen3.8-27b';
const GROQ_STT = 'whisper-large-v3-turbo';

const TPD_LIMIT = 50000;
const MAX_REPLY_TOKENS = 1024;
const VISION_RESERVE = 1500;
const KEYS_FILE = path.join(__dirname, 'rangs_keys.json');

// Model yang tampil di aplikasi dan di Rang's Studio
const MODELS = {
  'rangs-suprame': { name: "RANG'S Suprame", model: GROQ_MODEL },
  'rangs-5-5': { name: "RANG'S 5.5", model: GROQ_MODEL },
  'rangs-flash': { name: "RANG'S Flash", model: GROQ_MODEL },
  'rangs-70b-pro': { name: "RANG'S 70b Pro", model: GROQ_MODEL },
  'rangs-520b-flash-pro': { name: "RANG'S 520b Flash Pro", model: GROQ_MODEL },
  'rangs-vision': { name: "RANG'S Vision", model: GROQ_VISION }
};

const app = express();
if (TRUST_PROXY) app.set('trust proxy', 1);
app.use((req, res, next) => {
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'GET,POST,OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type, Authorization');
  // Izinkan halaman https (Netlify) memanggil server lokal ini (Private Network Access)
  res.setHeader('Access-Control-Allow-Private-Network', 'true');
  if (req.method === 'OPTIONS') return res.sendStatus(204);
  next();
});
app.use(express.json({ limit: '12mb' }));

// ---------- penyimpanan kunci & pemakaian harian ----------
let store = { keys: {} };
function loadStore() {
  try { store = JSON.parse(fs.readFileSync(KEYS_FILE, 'utf8')); }
  catch (e) { store = { keys: {} }; }
  if (!store.keys) store.keys = {};
}
function saveStore() {
  try { fs.writeFileSync(KEYS_FILE, JSON.stringify(store, null, 2)); }
  catch (e) { console.error('[RANGS] Gagal menyimpan kunci:', e.message); }
}
function todayKey() {
  const d = new Date();
  return d.getFullYear() + '-' + String(d.getMonth() + 1).padStart(2, '0') + '-' + String(d.getDate()).padStart(2, '0');
}
function makeApiKey() {
  const digits = String(1000 + Math.floor(Math.random() * 9000));
  const chars = 'abcdefghijklmnopqrstuvwxyz0123456789';
  let tail = '';
  for (let i = 0; i < 10; i++) tail += chars[Math.floor(Math.random() * chars.length)];
  return 'Rang-' + digits + '-' + tail;
}
function usedToday(rec) {
  return (rec.usage && rec.usage[todayKey()]) || 0;
}
function addUsed(rec, n) {
  rec.usage = rec.usage || {};
  rec.usage[todayKey()] = usedToday(rec) + n;
  const keep = Object.keys(rec.usage).sort().slice(-7);
  const next = {};
  keep.forEach((k) => { next[k] = rec.usage[k]; });
  rec.usage = next;
  saveStore();
}
function getKeyRecord(req) {
  const h = req.headers.authorization || '';
  const key = (h.startsWith('Bearer ') ? h.slice(7) : (req.query.key || '')).trim();
  if (!key || !store.keys[key]) return { key: null, rec: null };
  return { key, rec: store.keys[key] };
}
function groqConfigured() {
  return !!GROQ_API_KEY && !/^ISI_/i.test(GROQ_API_KEY) && GROQ_API_KEY !== 'gsk_xxxxx';
}

// ---------- identitas RANG'S AI ----------
function systemPromptFor(modelId) {
  const m = MODELS[modelId] || MODELS['rangs-suprame'];
  return "Kamu adalah RANG'S AI (model " + m.name + "), ciptaan RANG'S OPEN SOURCE. " +
    "Jawab dengan bahasa yang sama dengan pengguna, ramah, jelas, dan membantu. " +
    "Jika ditanya siapa pembuatmu, jawab RANG'S OPEN SOURCE. " +
    "Jika ditanya model apa yang kamu pakai, sebut nama model RANG'S yang dipilih pengguna (" + m.name + ").";
}
function estimateTokens(text) { return Math.ceil(String(text || '').length / 3) + 8; }
function textOf(data) {
  return String((data.choices && data.choices[0] && data.choices[0].message && data.choices[0].message.content) || '').trim();
}

// ---------- panggilan ke model (satu pintu) ----------
async function callUpstream(modelId, messages, maxTokens, imageDataUrl) {
  if (!groqConfigured()) throw new Error('GROQ_API_KEY belum diisi di server.');
  const m = MODELS[modelId] || MODELS['rangs-suprame'];
  let msgs = messages;
  let model = m.model;
  if (imageDataUrl) {
    model = GROQ_VISION;
    msgs = messages.slice();
    const last = msgs[msgs.length - 1];
    msgs[msgs.length - 1] = { role: 'user', content: [{ type: 'image_url', image_url: { url: imageDataUrl } }, { type: 'text', text: last.content }] };
  }
  const body = { model, messages: msgs, max_tokens: maxTokens, temperature: 0.7 };
  if (model === GROQ_MODEL) body.reasoning_effort = 'low';
  const { data } = await axios.post(GROQ_BASE + '/chat/completions', body,
    { headers: { Authorization: 'Bearer ' + GROQ_API_KEY, 'Content-Type': 'application/json' }, timeout: 120000 });
  return { reply: textOf(data), total: (data.usage && data.usage.total_tokens) || 0 };
}

function buildMessages(modelId, text, history) {
  const msgs = [{ role: 'system', content: systemPromptFor(modelId) }];
  (Array.isArray(history) ? history.slice(-10) : []).forEach((h) => {
    if (h && (h.role === 'user' || h.role === 'assistant') && typeof h.content === 'string') {
      msgs.push({ role: h.role, content: h.content.slice(0, 4000) });
    }
  });
  msgs.push({ role: 'user', content: text });
  return msgs;
}

async function answer(req, res, modelId, text, history, imageDataUrl) {
  const { rec } = getKeyRecord(req);
  if (!rec) return res.status(401).json({ success: false, error: 'API key tidak valid. Dapatkan API key di Rang\'s Studio.' });
  if (!text) return res.status(400).json({ success: false, error: 'Pesan kosong.' });

  const remaining = TPD_LIMIT - usedToday(rec);
  if (remaining <= 64) {
    console.warn('[RANGS] Token harian habis untuk satu kunci');
    return res.status(429).json({ success: false, error: 'Token harian kamu sudah habis (' + TPD_LIMIT + ' token per hari). Coba lagi besok.', remaining: 0 });
  }
  const messages = buildMessages(modelId, text, history);
  const promptEst = estimateTokens(messages.map((m) => (typeof m.content === 'string' ? m.content : '')).join(' ')) + (imageDataUrl ? VISION_RESERVE : 0);
  const budget = remaining - promptEst;
  if (budget < 64) {
    return res.status(429).json({ success: false, error: 'Token harian tidak cukup untuk pesan ini.', remaining });
  }
  const maxTokens = Math.min(MAX_REPLY_TOKENS, budget);
  try {
    const out = await callUpstream(modelId, messages, maxTokens, imageDataUrl);
    const reply = out.reply || '(kosong)';
    const spent = out.total || (promptEst + estimateTokens(reply));
    addUsed(rec, spent);
    const nowUsed = usedToday(rec);
    console.log('[RANGS] ' + modelId + ' selesai | pakai ' + spent + ' token | sisa hari ini ' + Math.max(0, TPD_LIMIT - nowUsed));
    res.json({ success: true, reply, model: modelId, usedToday: nowUsed, remaining: Math.max(0, TPD_LIMIT - nowUsed), publicUrl: PUBLIC_URL, server: PUBLIC_URL });
  } catch (err) {
    const msg = (err.response && err.response.data && err.response.data.error && (err.response.data.error.message || err.response.data.error)) || err.message;
    console.error('[RANGS] Error model ' + modelId + ':', msg);
    res.status(502).json({ success: false, error: 'Model gagal menjawab: ' + String(msg) });
  }
}

// ---------- rute ----------
app.get('/', (_req, res) => {
  res.json({ ok: true, name: "RANG'S AI", publicUrl: PUBLIC_URL, health: PUBLIC_URL + '/health', chat: PUBLIC_URL + '/chat', models: Object.keys(MODELS) });
});
// Daftar model untuk halaman Rang's Studio dan halaman tembak
app.get('/models', (_req, res) => {
  res.json({ success: true, models: Object.keys(MODELS).map((id) => ({ id, name: MODELS[id].name })) });
});
app.get('/tunnel', (_req, res) => {
  res.json({ url: tunnelUrl });
});
app.get('/health', (_req, res) => {
  res.json({ ok: true, publicUrl: PUBLIC_URL, models: Object.keys(MODELS), groqKeyConfigured: groqConfigured(), tpdLimit: TPD_LIMIT });
});

// Kunci API baru untuk satu project (dipanggil dari Rang's Studio / tombol Dapatkan API key)
app.post('/api-key', (req, res) => {
  let key = makeApiKey();
  while (store.keys[key]) key = makeApiKey();
  const name = String((req.body && req.body.name) || 'Project').trim().slice(0, 40) || 'Project';
  store.keys[key] = { name, createdAt: Date.now(), usage: {} };
  saveStore();
  res.json({ key, name, createdAt: store.keys[key].createdAt, tpdLimit: TPD_LIMIT, usedToday: 0, remaining: TPD_LIMIT, publicUrl: PUBLIC_URL, server: PUBLIC_URL });
});

// Cek kunci & sisa token hari ini
app.get('/usage', (req, res) => {
  const { key, rec } = getKeyRecord(req);
  if (!rec) return res.status(401).json({ success: false, error: 'API key tidak valid.' });
  const used = usedToday(rec);
  res.json({ key, name: rec.name || 'Project', tpdLimit: TPD_LIMIT, usedToday: used, remaining: Math.max(0, TPD_LIMIT - used), publicUrl: PUBLIC_URL, server: PUBLIC_URL });
});

// Chat teks (text, history, model)
app.post('/chat', async (req, res) => {
  const modelId = MODELS[req.body.model] ? req.body.model : 'rangs-suprame';
  const text = String(req.body.text || '').trim();
  await answer(req, res, modelId, text, req.body.history, null);
});

// Chat gambar (text, base64Image). Selalu lewat RANG'S Vision.
app.post('/chat-vision', async (req, res) => {
  const text = String(req.body.text || 'Jelaskan gambar ini').trim();
  let img = String(req.body.base64Image || '');
  if (!img) return res.status(400).json({ success: false, error: 'Gambar kosong.' });
  if (!/^data:/.test(img)) img = 'data:image/jpeg;base64,' + img.replace(/^base64,/, '');
  await answer(req, res, 'rangs-vision', text, req.body.history, img);
});

// Suara -> teks (Whisper via Groq). Dipakai fitur rekam suara di aplikasi.
app.post('/transcribe', async (req, res) => {
  const { rec } = getKeyRecord(req);
  if (!rec) return res.status(401).json({ success: false, error: 'API key tidak valid.' });
  if (!groqConfigured()) return res.status(503).json({ success: false, error: 'GROQ_API_KEY belum diisi di server.' });
  const raw = String(req.body.audio || '');
  const mime = String(req.body.mime || 'audio/webm');
  if (!raw) return res.status(400).json({ success: false, error: 'Audio kosong.' });
  const buf = Buffer.from(raw.replace(/^data:[^,]+,/, ''), 'base64');
  if (buf.length < 800) return res.status(400).json({ success: false, error: 'Rekaman terlalu pendek.' });
  if (buf.length > 20 * 1024 * 1024) return res.status(413).json({ success: false, error: 'Rekaman terlalu besar (maks 20 MB).' });
  const ext = mime.indexOf('mp4') !== -1 ? 'm4a' : (mime.indexOf('ogg') !== -1 ? 'ogg' : 'webm');
  try {
    const form = new FormData();
    form.append('file', new Blob([buf], { type: mime }), 'voice.' + ext);
    form.append('model', GROQ_STT);
    form.append('language', 'id');
    form.append('response_format', 'json');
    const r = await fetch(GROQ_BASE + '/audio/transcriptions', {
      method: 'POST',
      headers: { Authorization: 'Bearer ' + GROQ_API_KEY },
      body: form
    });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error((d.error && d.error.message) || ('HTTP ' + r.status));
    return res.json({ success: true, text: String(d.text || '').trim() });
  } catch (e) {
    console.error('[RANGS] transkripsi gagal:', e.message);
    return res.status(502).json({ success: false, error: 'Transkripsi gagal: ' + e.message });
  }
});

loadStore();

app.listen(PORT, '0.0.0.0', () => {
  console.log("RANG'S AI server aktif di http://localhost:" + PORT);
  console.log('   Akses publik (cloudflared): ' + PUBLIC_URL);
  console.log("   Model RANG'S (gpt-oss-120b via Groq): " + (groqConfigured() ? 'siap' : 'BELUM ADA GROQ_API_KEY'));
  console.log("   RANG'S Vision (Qwen via Groq): " + (groqConfigured() ? 'siap' : 'BELUM ADA GROQ_API_KEY'));
  console.log('   TPD per kunci: ' + TPD_LIMIT + ' token/hari');
});


// ================= TUNNEL (cloudflared) + REGISTRY OTOMATIS =================
// Setiap cloudflared hidup, alamat https-nya diumumkan ke kvdb.io (KV_BUCKET).
// User cukup membawa API key dan model; alamat server diambil otomatis dari registry.
// Kalau server/cloudflared mati, alamat dihapus dan API key tidak bisa dipakai.
const KV_BUCKET = process.env.KV_BUCKET || '';
const KV_URL = KV_BUCKET ? 'https://kvdb.io/' + KV_BUCKET + '/rangs-tunnel' : '';
let cf = null;
let tunnelUrl = null; // alamat https cloudflared yang sedang aktif
let heartbeat = null;

async function umumkan() {
  if (!KV_URL || !tunnelUrl) return;
  try {
    await fetch(KV_URL, { method: 'PUT', body: JSON.stringify({ url: tunnelUrl, ts: Date.now() }) });
  } catch (e) { console.log('[REGISTRY] gagal umumkan: ' + e.message); }
}
async function hapusRegistry() {
  if (!KV_URL) return;
  try { await fetch(KV_URL, { method: 'DELETE' }); } catch (e) {}
}

function mulaiTunnel() {
  try {
    cf = spawn('cloudflared', ['tunnel', '--url', 'http://localhost:' + PORT, '--no-autoupdate']);
  } catch (e) {
    console.log('[TUNNEL] cloudflared tidak ditemukan. Server tetap jalan di localhost.');
    return;
  }
  let sudah = false;
  const baca = (d) => {
    const m = String(d).match(/https:\/\/[a-z0-9-]+\.trycloudflare\.com/);
    if (m && !sudah) {
      sudah = true;
      tunnelUrl = m[0];
      try { fs.writeFileSync(path.join(__dirname, 'alamat.txt'), m[0] + '\n'); } catch (e) {}
      console.log('');
      console.log('=====================================================');
      console.log('ALAMAT PUBLIK SERVER: ' + m[0]);
      console.log(KV_URL ? 'Terdaftar otomatis di registry (KV_BUCKET).' : 'KV_BUCKET belum diisi: alamat tidak terdaftar otomatis.');
      console.log('=====================================================');
      console.log('');
      umumkan();
      heartbeat = setInterval(umumkan, 30000);
    }
  };
  cf.stdout.on('data', baca);
  cf.stderr.on('data', baca);
  cf.on('exit', () => {
    tunnelUrl = null;
    if (heartbeat) clearInterval(heartbeat);
    hapusRegistry();
    console.log('[TUNNEL] cloudflared berhenti. Alamat dihapus dari registry.');
  });
}

function matikan() {
  hapusRegistry().finally(() => {
    try { if (cf) cf.kill(); } catch (e) {}
    process.exit(0);
  });
}
process.on('SIGINT', matikan);
process.on('SIGTERM', matikan);
mulaiTunnel();
mulaiTunnel();
