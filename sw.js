/* تسميع — service worker
   - كاش التطبيق مسمّى بتاريخ النسخة
   - كاش الموديل tasmee-model-v1 ثابت ومبيتمسحش أبدًا
   - كل المسارات نسبية لـ self.registration.scope (يشتغل على الجذر وعلى /tasmee/) */
const SCOPE = self.registration.scope;
const VERSION = '2026-12-24.1100';
const APP_CACHE = 'tasmee-app-' + VERSION;
const MODEL_CACHE = 'tasmee-model-v1';
const FONT_CACHE = 'tasmee-mushaf-v3';  // حزمة المصحف (خطوط + بيانات): بتفضل مع التحديثات

const PRECACHE = [
  './',
  './index.html',
  './styles.css',
  './app.js',
  './norm.js',
  './asr.js',
  './asr-worker.js',
  './asr-classic.js',
  './ctc.js',
  './manifest.webmanifest',
  './bismillah.woff2',
  './surah-header.woff2',
  './pages.json',
  './page_surahs.json',
  './quran.json',
  './surahs.json',
  './surah_bands.json',
  './fonts/Amiri-Regular.woff2',
  './fonts/Cairo.woff2',
  './icons/icon-192.png',
  './icons/icon-512.png',
  './icons/icon-512-maskable.png',
  './icons/apple-touch-icon.png',
  './madani/index.html',
  './madani/quran_pages.json',
  './vendor/ort/ort.min.js'
];

self.addEventListener('install', (e) => {
  e.waitUntil((async () => {
    const cache = await caches.open(APP_CACHE);
    await Promise.all(PRECACHE.map(async (p) => {
      try { await cache.add(new Request(new URL(p, SCOPE).href, { cache: 'reload' })); } catch (err) { /* أصل مش موجود؟ كمّل */ }
    }));
    self.skipWaiting();
  })());
});

self.addEventListener('activate', (e) => {
  e.waitUntil((async () => {
    const names = await caches.keys();
    await Promise.all(names.map((n) => {
      if (n === APP_CACHE) return null;
      if (n.startsWith('tasmee-model-')) return null; // كاش الموديل عمره ما يتمسح
      if (n.startsWith('tasmee-fonts-')) return null;
      if (n.startsWith('tasmee-mushaf-')) return null; // حزمة المصحف كمان
      if (n.startsWith('tasmee-app-')) return caches.delete(n);
      return null;
    }));
    await self.clients.claim();
  })());
});

const ASSET_RE = /\.(?:html|css|js|json|woff2?|ttf|png|svg|webmanifest)$/i;

self.addEventListener('fetch', (e) => {
  const req = e.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);

  // الموديل: بيعدّي على الشبكة عادي — الـworker هو اللي بيخزّنه في tasmee-model-v1 بنفسه
  if (url.hostname === 'huggingface.co' || /\.onnx$/i.test(url.pathname)) return;

  const sameOrigin = url.origin === self.location.origin;
  const inScope = sameOrigin && url.href.startsWith(SCOPE);

  // خطوط صفحات المصحف (CDN) — كاش أولًا
  if (/\.woff2?$/i.test(url.pathname)) {
    e.respondWith((async () => {
      const cache = await caches.open(FONT_CACHE);
      const hit = await cache.match(req);
      if (hit) return hit;
      try {
        const res = await fetch(req);
        if (res && res.ok) { try { await cache.put(req, res.clone()); } catch (err) {} }
        return res;
      } catch (err) {
        return new Response('', { status: 504 });
      }
    })());
    return;
  }

  if (!inScope || !ASSET_RE.test(url.pathname)) return; // صوت/تعرّف/غيرها: نت عادي بدون كاش

  e.respondWith((async () => {
    const cache = await caches.open(APP_CACHE);
    let hit = await cache.match(req);
    if (!hit) hit = await cache.match(req, { ignoreSearch: true });   // نفس الملف ببارامتر مختلف (madani/index.html?p=293)
    if (!hit) { try { const mc = await caches.open(FONT_CACHE); hit = await mc.match(req, { ignoreSearch: true }); } catch (e) {} }
    if (hit) return hit;
    try {
      const res = await fetch(req);
      if (res && res.ok) { try { await cache.put(req, res.clone()); } catch (err) {} }
      return res;
    } catch (err) {
      const fallback = await cache.match(new URL('./index.html', SCOPE).href);
      return fallback || new Response('', { status: 504 });
    }
  })());
});

self.addEventListener('message', (e) => {
  if (e.data && e.data.type === 'SKIP_WAITING') { self.skipWaiting(); }
});
