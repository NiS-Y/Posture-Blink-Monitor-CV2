const CACHE='posturesense-v5-1';
const paths=['./','manifest.webmanifest','index.html','desk.svg','mark.svg',
  'css/guided.css','js/ui/guided.js','js/core/postureTest.js','js/core/eyeTest.js','js/core/testCsv.js',
  ...['tokens','base','components','layout'].map(n=>'css/'+n+'.css'),
  ...['ui/app','ui/icons','ui/vision','ui/charts','inference','core/blink','core/calibration','core/geometry','core/monitor','core/posture','core/profiles','core/reminders'].map(n=>'js/'+n+'.js'),
  'assets/v1/vision/vision_bundle.mjs',
  ...['vision_wasm_internal','vision_wasm_nosimd_internal'].flatMap(n=>
    ['js','wasm'].map(ext=>'assets/v1/vision/wasm/'+n+'.'+ext)),
  'assets/v1/models/pose_landmarker_lite.task','assets/v1/models/face_landmarker.task'];
const urls=paths.map(p=>new URL(p,self.registration.scope).href);
self.addEventListener('install',event=>event.waitUntil((async()=>{
  const cache=await caches.open(CACHE);
  // Limit simultaneous responses, especially on memory-constrained devices.
  const pending=urls.slice();
  async function storeAssets(){
    while(pending.length){
      const url=pending.shift();
      const response=await fetch(url,{cache:'reload'});
      if(!response.ok) throw Error('Unavailable offline asset');
      const bytes=await response.arrayBuffer();
      // Preserve deployment security headers on cached documents.
      const headers=new Headers(response.headers);
      headers.delete('content-encoding');
      headers.set('content-length',String(bytes.byteLength));
      await cache.put(url,new Response(bytes,{headers}));
    }
  }
  await Promise.all([storeAssets(),storeAssets()]);
  // Updates wait for the user's Reload action. First installs activate normally.
})()));
self.addEventListener('activate',event=>event.waitUntil((async()=>{
  for(const key of await caches.keys())
    if(key.startsWith('posturesense-') && key!==CACHE) await caches.delete(key);
  await self.clients.claim();
})()));
self.addEventListener('fetch',event=>{
  const req=event.request;
  if(req.method!=='GET'||!urls.includes(req.url)) return;
  event.respondWith((async()=>{
    const cache=await caches.open(CACHE);
    const hit=await cache.match(req);
    if(hit) return hit;
    const res=await fetch(req);
    if(res.ok) await cache.put(req,res.clone());
    return res;
  })());
});
self.addEventListener('message',event=>{
  if(event.data==='activate') event.waitUntil(self.skipWaiting());
  if(event.data==='verify') event.waitUntil((async()=>{
    const cache=await caches.open(CACHE);
    const stored=new Set((await cache.keys()).map(req=>req.url));
    event.ports[0].postMessage(urls.every(url=>stored.has(url)));
  })());
});
