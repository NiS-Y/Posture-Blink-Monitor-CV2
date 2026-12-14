import {icon} from './icons.js';
import {Monitor} from '../core/monitor.js';
import {defaults} from '../core/posture.js';
import {frontMetrics,sideMetrics,ear} from '../core/geometry.js';
import {loadModels,clearVision,drawFrame} from './vision.js';
import {plot,clock,summary,download} from './charts.js';
import {makeGuides} from './guided.js';

const $=id=>document.getElementById(id);
const all=selector=>[...document.querySelectorAll(selector)];
const video=document.querySelector('video'),drawer=$('drawer');
const now=()=>performance.now()/1000;
const storageKey='posturesense.settings.v1';
const prefs={view:'front',appearance:'system',sensitivity:'Balanced',sound:false,interval:'20',profiles:{}};
try {Object.assign(prefs,JSON.parse(localStorage.getItem(storageKey)));} catch {}
function save(){
  try {localStorage.setItem(storageKey,JSON.stringify(prefs));return true;}
  catch {$('fileNote').textContent='Preferences are temporary because browser storage is blocked.';return false;}
}
let screen='home',stage=0,stream,vision,mon,epoch=0,callback,usingVideo=false;
let session,toastType='',snoozed=0,audio;
const active=()=>screen==='dashboard'||screen==='setup';
const guides=makeGuides({prefs,show,setup,stopCamera,home,save,chime});
const locked=()=>screen==='dashboard'||(screen==='setup'&&stage===2&&
  (guides.mode?guides.phase:mon?.cal.phase)!=='READY');
function views(){
  const busy=locked();
  for(const b of all('[data-view]')){
    b.disabled=busy;b.setAttribute('aria-pressed',String(b.dataset.view===prefs.view));
  }
  $('switchHint').textContent=busy?'Stop to switch':guides.mode==='eye'?'Eye test needs Front. Switching returns to tests.':'';
  $('viewNote').textContent=(prefs.view==='front'?'Posture and blink monitoring.':'Posture only. Place the camera beside you.')+
    (busy?' Stop to switch.':'');
}
const system=matchMedia('(prefers-color-scheme: dark)');
function theme(){
  const dark=prefs.appearance==='system'?system.matches:prefs.appearance==='dark';
  document.documentElement.dataset.theme=dark?'dark':'light';
  $('appearance').value=prefs.appearance;
  $('theme').replaceChildren(icon(dark?'sun':'moon'));
  $('theme').setAttribute('aria-label','Use '+(dark?'light':'dark')+' theme');
  if(screen==='dashboard') plot(mon.samples,mon.view==='front');
}
system.onchange=theme;
$('theme').onclick=()=>{
  prefs.appearance=document.documentElement.dataset.theme==='dark'?'light':'dark';save();theme();
};
function show(name){
  screen=name;
  views();
  for(const el of all('main>section')) el.hidden=el.id!==name;
  $(name).querySelector('h1').focus({preventScroll:true});
  window.scrollTo(0,0);
}
function settings(){
  views();
  $('recal').disabled=screen!=='dashboard';
  $('sound').checked=prefs.sound;
  for(const id of ['sensitivity','interval','appearance']) $(id).value=prefs[id];
  $('presetNote').textContent={
    Relaxed:'Only break prompts. Posture and eye warnings stay on the dashboard.',
    Balanced:'Notify when a warning starts and when a break is due.',
    Strict:'Also notify when posture first needs checking.'
  }[prefs.sensitivity]+' Detection thresholds stay the same.';
  const personal=prefs.profiles[prefs.view];
  $('profileNote').textContent=(prefs.view==='front'?'Front':'Side')+' · '+(personal?'Saved thresholds':'Default thresholds');
  if(personal)for(const [k,v] of Object.entries(personal.thresholds)){
    const row=document.createElement('div');
    row.textContent=k+' · '+Number(v.toFixed(5))+' · '+(personal.status?.[k]==='personal'?'personal':'default');
    $('profileNote').append(row);
  }
  if(screen==='tools')guides.refresh();
  $('reset').disabled=!personal||active();
  $('importBtn').disabled=active();
  $('fileNote').textContent=active()?'End monitoring before changing profiles.':'';
}
for(const b of all('[data-view]')) b.onclick=()=>{
  if(locked()||prefs.view===b.dataset.view)return;
  prefs.view=b.dataset.view;save();
  if(screen==='setup'){
    if(guides.mode==='eye'){stopCamera();guides.tools();}
    else if(stage>0){
      // A view change must discard any provisional side lock and ready timer.
      if(mon?.samples.length)finish();
      else{mon=null;guides.reset();position();}
    }
  }
  settings();
};
for(const b of all('[data-panel]')) b.onclick=()=>{
  const privacy=b.dataset.panel==='privacy';
  $('panelTitle').textContent=privacy?'Privacy':'Settings';
  $('settings').hidden=privacy;$('privacy').hidden=!privacy;
  settings();drawer.showModal();drawer.scrollTop=0;
};
$('close').onclick=()=>drawer.close();
drawer.onclick=e=>{if(e.target===drawer&&e.clientX<drawer.getBoundingClientRect().left) drawer.close();};
function enableAudio(){
  if((prefs.sound||guides.mode) && window.AudioContext){
    audio??=new AudioContext();
    audio.resume().catch(()=>{});
  }
}
function chime(cue=false){
  if((!cue&&!prefs.sound)||!audio) return;
  const osc=audio.createOscillator(),gain=audio.createGain(),t=audio.currentTime;
  osc.frequency.value=540;gain.gain.setValueAtTime(.06,t);
  gain.gain.exponentialRampToValueAtTime(.0001,t+.38);
  osc.connect(gain).connect(audio.destination);osc.start(t);osc.stop(t+.4);
}
for(const id of ['sensitivity','interval','appearance','sound']) $(id).onchange=()=>{
  prefs[id]=id==='sound'?$(id).checked:$(id).value;save();settings();theme();
  if(id==='sound'){enableAudio();chime();}
};
$('reset').onclick=()=>{delete prefs.profiles[prefs.view];save();settings();};
$('importBtn').onclick=()=>$('file').click();
$('file').onchange=async()=>{
  try{
    const file=$('file').files[0];
    if(!file||file.size>16384) throw Error();
    const data=JSON.parse(await file.text()),view=prefs.view;
    if(data.view!==view||active()) throw Error();
    const thresholds={},status={};
    for(const key of Object.keys(defaults[view])){
      const value=data.thresholds[key];
      if(!Number.isFinite(value)||value<=0) throw Error();
      thresholds[key]=value;
      status[key]=data.status?.[key]==='personal'?'personal':'default (not separable)';
    }
    prefs.profiles[view]={view,thresholds,status,fraction:.4};
    settings();$('fileNote').textContent='Profile imported.';save();
  }catch{$('fileNote').textContent='Choose a valid '+prefs.view+' threshold JSON file with positive numeric values.';}
  $('file').value='';
};
$('exportBtn').onclick=()=>{
  const view=prefs.view;
  download('profile'+(view==='side'?'_side':'')+'.json',new Blob([
    JSON.stringify(prefs.profiles[view]??{view,thresholds:defaults[view],fraction:.4,status:{}},null,2)
  ],{type:'application/json'}));
};

function offlineStatus(text){
  $('offline').querySelector('span').textContent=text;
  $('cacheNote').textContent=text;
}
let registration;
function offerUpdate(){
  if(!registration?.waiting || !navigator.serviceWorker.controller)return;
  $('update').hidden=false;
}
$('reload').onclick=()=>{
  const worker=registration?.waiting;
  if(!worker){location.reload();return;}
  navigator.serviceWorker.addEventListener('controllerchange',()=>location.reload(),{once:true});
  worker.postMessage('activate');
};
document.addEventListener('visibilitychange',()=>{
  if(!document.hidden && navigator.onLine)registration?.update().catch(()=>{});
});
async function offline(){
  try{
    if(!navigator.serviceWorker) throw Error();
    offlineStatus('Preparing offline access');
    const reg=await navigator.serviceWorker.register('./sw.js',{updateViaCache:'none'});
    registration=reg;
    const watch=()=>{
      reg.installing?.addEventListener('statechange',e=>{
        if(e.target.state==='installed')offerUpdate();
        if(e.target.state==='redundant'&&!reg.active)offlineStatus('Offline setup failed · Retry');
      });
    };
    reg.onupdatefound=watch;
    watch();offerUpdate();
    const ready=await navigator.serviceWorker.ready;
    const channel=new MessageChannel();
    channel.port1.onmessage=e=>offlineStatus(e.data?'Ready offline':'Offline files incomplete · Retry');
    ready.active.postMessage('verify',[channel.port2]);
  }catch{offlineStatus('Offline access unavailable · Retry');}
}
$('retryCache').onclick=async()=>{
  try{
    const reg=await navigator.serviceWorker?.getRegistration();
    if(reg) await reg.unregister();
    await offline();
  }catch{offlineStatus('Reconnect and retry offline setup');}
};
theme();offline();

function pill(el,state,text){
  if(el.dataset.state===state && el.textContent===text) return;
  el.dataset.state=state;
  el.replaceChildren(icon(state==='GOOD'?'check':'alert'),text);
}
function step(n){
  stage=n;
  views();
  $('stepProgress').hidden=n!==2||!guides.mode;
  $('prompt').hidden=true;
  all('#steps li').forEach((li,i)=>{
    if(i===n) li.setAttribute('aria-current','step');else li.removeAttribute('aria-current');
  });
  $('permission').hidden=n!==0;$('position').hidden=n===0;
  $('ring').hidden=n!==2;$('calibrate').hidden=n!==1;
  $('feed').hidden=n===0;
  if(n) $('setupVideo').append($('feed'));
}
function stopCamera(){
  epoch++;
  if(usingVideo) video.cancelVideoFrameCallback(callback);else cancelAnimationFrame(callback);
  stream?.getTracks().forEach(t=>t.stop());stream=null;video.srcObject=null;
  $('overlay').width=1;
  if(vision) vision.canvas.width=1;
  $('feed').hidden=true;dismiss();
}
function forget(){
  mon=session=null;
  $('csv').onclick=$('report').onclick=null;
  $('breakdown').replaceChildren();$('totals').replaceChildren();$('duration').textContent='';
  for(const id of ['timeline','spark']) $(id).width=1;
}
function home(){stopCamera();forget();show('home');}
function setup(){
  forget();show('setup');step(0);snoozed=0;
  $('setup').querySelector('h1').textContent=guides.title??'Camera setup';
  all('#steps li')[2].textContent=guides.mode?'Begin':'Calibrate';
  $('cancel').textContent='Cancel';
  $('setupTitle').textContent='Allow camera access';
  $('explain').textContent='Video is processed on your device and never uploaded.';
  $('allow').hidden=false;$('allow').textContent='Allow camera';$('loading').hidden=true;
}
$('start').onclick=$('again').onclick=setup;
$('homeBtn').onclick=home;
$('cancel').onclick=()=>{
  if(guides.mode){stopCamera();guides.tools();}
  else if(mon?.samples.length)finish();
  else home();
};
const errors={
  NotAllowedError:['Camera access denied','Allow camera access in your browser’s site settings and device privacy settings, then try again.'],
  NotFoundError:['No camera found','Connect a webcam or enable your built-in camera, then try again.'],
  insecure:['Camera access unavailable','Open this site on HTTPS or localhost in a browser with webcam support.'],
  model:['Models failed to load','Reconnect to finish offline setup, then retry. If this continues, reload in a browser with WebAssembly and WebGL enabled.'],
  camera:['Camera unavailable','Close other apps using your camera, reconnect the device and try again.']
};
function failure(key){
  stopCamera();show('setup');step(0);
  guides.reset();
  if(key==='model'){clearVision();vision=null;}
  const [title,fix]=errors[key]??errors.camera;
  $('setupTitle').textContent=title;$('explain').textContent=fix;
  $('loading').hidden=true;$('allow').hidden=false;$('allow').textContent='Try again';
  $('cancel').textContent=mon?.samples.length?'View summary':'Cancel';
  $('allow').focus();
}
function progress(n,label){
  $('loading').querySelector('progress').value=n;
  $('loading').querySelector('p').textContent=label+' · '+n+'%';
}
let loadingTask;
$('allow').onclick=async()=>{
  if(!navigator.mediaDevices?.getUserMedia) return failure('insecure');
  const id=++epoch;
  enableAudio();$('allow').hidden=true;$('loading').hidden=false;
  progress(0,'Waiting for permission');
  let source;
  try{
    source=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:'user',width:{ideal:960},height:{ideal:720}}});
    if(id!==epoch){source.getTracks().forEach(t=>t.stop());return;}
    stream=source;stream.getVideoTracks()[0].onended=()=>{if(id===epoch) failure('camera');};
    video.srcObject=stream;await video.play();
  }catch(e){if(id===epoch)failure(e.name);return;}
  if(id!==epoch)return;
  $('setupTitle').textContent='Preparing your monitor';
  try{
    loadingTask??=loadModels(progress).finally(()=>{loadingTask=null;});
    const loaded=await loadingTask;
    if(id!==epoch)return;
    vision=loaded;
  }catch(e){console.error(e);if(id===epoch)failure('model');return;}
  position();schedule(id);
};
function position(){
  step(1);
  $('calibrate').textContent=guides.mode==='custom'?'Begin personal setup':guides.mode?'Begin '+guides.title.toLowerCase():'Start calibration';
  $('guideTitle').textContent='Find your position';
  $('guide').textContent=guides.mode==='eye'?'Face the camera and keep both eyes visible.':prefs.view==='front'?'Face the camera and keep your face and both shoulders in the outline.':'Place the camera beside you. Keep one ear and shoulder visible and look straight ahead.';
  $('calibrate').disabled=true;
  document.querySelector('.feedLabel').textContent=prefs.view==='front'?'Front view':'Side view';
  pill($('visible'),'CHECKING','Finding landmarks');
}
$('calibrate').onclick=()=>{
  if(guides.mode){guides.start();step(2);return;}
  mon??=new Monitor(prefs.view,prefs.profiles[prefs.view]?.thresholds);
  if(mon.cal.phase==='LIVE')mon.recalibrate(now());
  step(2);
};
$('recal').onclick=()=>{
  drawer.close();dismiss();mon.recalibrate(now());show('setup');step(2);
};
let lastVideo=-1;
function schedule(id){
  usingVideo=!!video.requestVideoFrameCallback;
  const tick=()=>{
    if(id!==epoch)return;
    try{
      if(video.readyState>=2 && (usingVideo||video.currentTime!==lastVideo)){
        lastVideo=video.currentTime;frame();
      }
      if(id===epoch)schedule(id);
    }catch(e){console.error(e);failure('model');}
  };
  callback=usingVideo?video.requestVideoFrameCallback(tick):requestAnimationFrame(tick);
}
function frame(){
  // Sample once for both MediaPipe inference and the Python-compatible monitor.
  const t=now(),view=prefs.view;
  const {pose,face,w,h}=vision.infer(video,view,t,guides.mode);
  const front=view==='front';
  const owner=guides.runner??mon;
  const side=front?null:sideMetrics(pose,w,h,owner?.lock);
  if(!front&&guides.runner)guides.runner.lock=side.lock;
  const metrics=front?frontMetrics(pose,w,h):side.metrics;
  const eye=front?ear(face,w,h):null;
  const visible=guides.mode==='eye'?eye!=null:!!metrics && (!front||!!guides.mode||eye!=null);
  drawFrame($('overlay'),vision.canvas,metrics&&guides.mode!=='eye'?pose:null,view,owner?.lock,screen==='setup');
  if(screen==='setup'){
    pill($('visible'),visible?'GOOD':'CHECKING',visible?'Landmarks visible':'Landmarks lost · Adjust your position');
    $('calibrate').disabled=!visible;
    if(stage===1)return;
    if(guides.mode){
      const phase=guides.phase;
      guides.update(metrics,eye,t);
      if(phase!==guides.phase)views();
      return;
    }
  }
  const before=mon.cal.phase;
  const result=mon.frame(pose,face,w,h,t);
  if(before!==result.phase)views();
  if(result.phase!=='LIVE'){
    const ready=result.phase==='READY',length=ready?(front?3:5):4;
    const left=Math.max(0,length-(t-mon.cal.start));
    $('ring').style.setProperty('--progress',(1-left/length)*100+'%');
    $('ring').querySelector('b').textContent=Math.ceil(left);
    $('guideTitle').textContent=ready?'Get ready':'Sit straight and stay still';
    $('guide').textContent=(mon.cal.failed?'Too few visible frames. Retrying. ':'')+
      (front?'Look ahead with your eyes open.':'Look straight ahead, away from the camera.');
    return;
  }
  if(screen!=='dashboard'){
    show('dashboard');$('liveVideo').append($('feed'));
    $('viewLabel').textContent=front?'Front view':'Side view';
    document.querySelector('.feedLabel').textContent='Live · On device';
    const labels=front?['Lean in','Slouch','Shoulder tilt','Head tilt']:['Forward head','Head drop'];
    $('loads').replaceChildren(...labels.map(label=>{
      const el=document.createElement('div');el.textContent=label;return el;
    }));
    session??={interval:Number(prefs.interval)*60,last:t,breaks:0,taken:0,until:0,draw:-1};
  }
  render(result,t,front,visible);
}
function dismiss(){toastType='';$('toast').hidden=true;$('message').textContent='';}
function notify(type,message,t){
  if(t<snoozed || (toastType==='break' && type!=='break'))return;
  if(toastType!==type)chime();
  toastType=type;$('toast').hidden=false;$('complete').hidden=type!=='break';
  if($('message').textContent!==message)$('message').textContent=message;
}
$('dismiss').onclick=dismiss;
$('snooze').onclick=()=>{snoozed=now()+600;dismiss();};
$('complete').onclick=()=>{session.taken++;dismiss();};
function render(r,t,front,visible){
  const s=session, state=r.status??'GOOD';
  const lost=state==='NO_BODY';
  pill($('status'),state,lost?'Landmarks lost':state==='GOOD'?'Good posture':state==='BAD'?'Needs attention':'Checking posture');
  const issues=lost?(front?'Move back until your face and shoulders are visible.':'Keep one ear and shoulder in view.') :
    r.displayIssues?.join(' · ')||'Aligned with your baseline';
  if($('issues').textContent!==issues)$('issues').textContent=issues;
  $('share').textContent=r.live.good_pct==null?'':Math.round(r.live.good_pct)+'% good';
  [...$('loads').children].forEach((el,i)=>{
    const load=r.loads[i]??0;
    const text=Math.round(load*100)+'% of limit';
    el.title=text;
    el.setAttribute('aria-label',el.textContent+' '+text);
    el.style.setProperty('--level',Math.min(100,load*100)+'%');
    el.dataset.high=String(load>1);
  });
  $('loads').hidden=lost;
  $('blinkTotal').textContent=front?r.live.blinks+' blinks this session':'';
  $('rateNote').dataset.low=String(r.low);
  $('elapsed').textContent=clock(r.live.session_s);
  $('rate').textContent=r.rate==null?'–':Math.round(r.rate);
  $('gauge').style.setProperty('--progress',Math.min(100,(r.rate??0)*5)+'%');
  $('rateNote').textContent=!front?'Off in side view':!visible?'Face lost · Look toward the camera':
    r.live.session_s<60?'Measuring · '+Math.ceil(60-r.live.session_s)+' s left':r.low?'Low rate · Rest your eyes':'Within range';
  const due=s.interval===1200 ? r.reminder?.count>s.breaks : t-s.last>=s.interval;
  if(due){
    s.last=t;s.breaks++;s.until=t+20;
    notify('break','Look 20 feet away for 20 seconds.',t);
  }
  if(toastType==='break'&&t>=s.until)dismiss();
  $('next').textContent=clock(Math.ceil(s.interval-(t-s.last)));
  $('taken').textContent=s.taken;
  if((toastType==='posture'&&(state==='GOOD'||lost))||(toastType==='eyes'&&!r.low))dismiss();
  if(prefs.sensitivity!=='Relaxed'){
    if(r.newWarning || (prefs.sensitivity==='Strict' && state==='CHECKING' && s.state!==state))
      notify('posture','Take a moment to realign. '+r.displayIssues.join(' · '),t);
    if(r.newEye) notify('eyes','Blink rate is low. Give your eyes a rest.',t);
  }
  s.state=state;
  if(s.draw!==mon.samples.length){
    plot(mon.samples,front);s.draw=mon.samples.length;
  }
}
function finish(){
  stopCamera();
  if(!mon?.samples.length) return home();
  summary(mon,session.taken,session.breaks);show('summary');
}
$('end').onclick=finish;
window.addEventListener('resize',()=>{if(screen==='dashboard')plot(mon.samples,mon.view==='front');});
window.addEventListener('pagehide',()=>{stopCamera();forget();guides.clear();});
window.addEventListener('pageshow',event=>{if(event.persisted)home();});
