const VERSION = "1.4.0";
const CACHE_NAME = `sfea-build-0009-v${VERSION}`;
const CDN_CACHE = "sfea-cdn-v1";
const CORE = ["./","./index.html","./style.css","./app.js","./manifest.json","./version.json","./assets/icon.svg","./assets/icon-192.png","./assets/icon-512.png","./assets/icon-maskable-512.png"];

self.addEventListener("install",e=>{
  e.waitUntil(caches.open(CACHE_NAME).then(c=>c.addAll(CORE)).then(()=>self.skipWaiting()));
});
self.addEventListener("activate",e=>{
  e.waitUntil(
    caches.keys()
      .then(keys=>Promise.all(keys.filter(k=>k.startsWith("sfea-build-")&&k!==CACHE_NAME).map(k=>caches.delete(k))))
      .then(()=>self.clients.claim())
  );
});

// 같은 출처: 네트워크 우선(항상 최신 배포 반영), 실패 시 캐시 → 오프라인 대응
async function networkFirst(req){
  const cache=await caches.open(CACHE_NAME);
  try{
    const res=await fetch(req,{cache:"no-cache"});
    if(res.ok) cache.put(req,res.clone());
    return res;
  }catch{
    const hit=await cache.match(req,{ignoreSearch:true});
    if(hit) return hit;
    if(req.mode==="navigate"){const idx=await cache.match("./index.html");if(idx)return idx;}
    return Response.error();
  }
}
// 버전 고정된 CDN 모듈: 캐시 우선(오프라인 실행 지원)
async function cdnCacheFirst(req){
  const cache=await caches.open(CDN_CACHE);
  const hit=await cache.match(req);
  if(hit) return hit;
  const res=await fetch(req);
  if(res.ok||res.type==="opaque") cache.put(req,res.clone());
  return res;
}
self.addEventListener("fetch",e=>{
  const req=e.request;
  if(req.method!=="GET")return;
  const u=new URL(req.url);
  if(u.origin===location.origin) e.respondWith(networkFirst(req));
  else if(u.hostname==="cdn.jsdelivr.net"&&/@\d+\.\d+\.\d+/.test(u.pathname)) e.respondWith(cdnCacheFirst(req));
});
