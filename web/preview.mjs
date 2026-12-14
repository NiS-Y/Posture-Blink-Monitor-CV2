// Optional loopback-only static preview for PostureSense. No packages or app backend.
import {createServer} from 'node:http';
import {readFile} from 'node:fs/promises';
import {extname} from 'node:path';
const mime={'.html':'text/html; charset=utf-8','.svg':'image/svg+xml','.css':'text/css',
  '.js':'text/javascript','.mjs':'text/javascript','.wasm':'application/wasm','.task':'application/octet-stream',
  '.json':'application/json','.webmanifest':'application/manifest+json','.py':'text/plain'};
const server=createServer(async(req,res)=>{
  if(!['GET','HEAD'].includes(req.method))return res.writeHead(405).end();
  const path=req.url.split('?')[0].replace(/\/$/,'/index.html');
  if(path.includes('..')||!/^\/(?:[a-zA-Z0-9_.-]+\/)*[a-zA-Z0-9_-]+\.[a-z]+$/.test(path)||!mime[extname(path)]||path==='/preview.mjs')
    return res.writeHead(404).end();
  try{
    const bytes=await readFile(new URL('.'+path,import.meta.url));
    res.writeHead(200,{'Content-Type':mime[extname(path)],'Content-Length':bytes.length,
      'Cache-Control':'no-cache','X-Content-Type-Options':'nosniff'});
    res.end(req.method==='HEAD'?undefined:bytes);
  }catch{res.writeHead(404).end();}
});
server.on('error',error=>{console.error('Preview could not start.',error.message);process.exitCode=1;});
const port=Number(process.argv[2]??8000);
server.listen(port,'127.0.0.1',()=>console.log('Open http://127.0.0.1:'+port+'/ · Press Ctrl+C to stop.'));

