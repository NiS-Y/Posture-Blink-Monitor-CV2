const colors={GOOD:'good',BAD:'bad',CHECKING:'check',NO_BODY:'quiet'};
export const clock=s=>[Math.floor(s/60),Math.floor(s%60)].map(n=>String(n).padStart(2,'0')).join(':');
const get=id=>document.getElementById(id);
function chart(id) {
  const canvas=get(id),w=canvas.clientWidth,h=canvas.clientHeight;
  const scale=window.devicePixelRatio||1;
  canvas.width=w*scale;canvas.height=h*scale;
  const c=canvas.getContext('2d');c.scale(scale,scale);
  return {c,w,h};
}
export function plot(samples,front) {
  if(!samples.length) return;
  const style=getComputedStyle(document.documentElement);
  const color=token=>style.getPropertyValue('--'+token).trim();
  const {c,w,h}=chart('timeline');
  const time=samples.at(-1)[0];
  const end=time+1;
  c.font='12px system-ui';
  samples.forEach(([t,state],i)=>{
    const x=w*t/end, width=w*((samples[i+1]?.[0]??end)-t)/end;
    c.fillStyle=color(colors[state]);
    const height={GOOD:18,CHECKING:25,BAD:34,NO_BODY:8}[state];
    c.fillRect(x,37-height,width+.5,height);
  });
  c.fillStyle=color('muted');c.fillText('00:00',0,h-6);c.textAlign='right';c.fillText(clock(time),w,h-6);
  const counts=Object.keys(colors).map(s=>s+' '+samples.filter(r=>r[1]===s).length);
  get('timeline').setAttribute('aria-label','Posture samples. '+counts.join(', '));
  const {c:g,w:width,h:height}=chart('spark');
  const points=samples.filter(r=>r[3]!=null && r[0]>=time-120);
  get('historyNote').textContent=!front?'Unavailable in side view':points.length<2?'Waiting for blink measurements…':'Last two minutes · Dashed line at 10 / min';
  if(points.length<2) return;
  const max=Math.max(20,...points.map(r=>r[3]));
  const y=n=>height-4-(height-8)*n/max;
  g.strokeStyle=color('check');g.setLineDash([5,5]);
  g.beginPath();g.moveTo(0,y(10));g.lineTo(width,y(10));g.stroke();
  g.setLineDash([]);g.strokeStyle=color('accent');g.lineWidth=2.5;
  g.beginPath();
  for(const [t,,,v] of points) g.lineTo(width*(t-points[0][0])/Math.max(.1,time-points[0][0]),y(v));
  g.stroke();
}
export function download(file,blob) {
  const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=file;a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}
export function summary(mon,taken,breaks) {
  const s=mon.summary();
  const totals=[['Good posture',mon.percent()==null?'—':Math.round(s.good_pct)+'%'],
    ['Average blinks/min',s.avg_rate?.toFixed(1)??'—'],['Posture warnings',s.posture_warnings],
    ['Low-blink warnings',s.eye_warnings],['Break reminders',breaks],['Breaks taken',taken]];
  const counts=new Map();
  for(const [,,issues] of mon.samples) if(issues)
    for(const issue of issues.split('+')) counts.set(issue,(counts.get(issue)??0)+1);
  const rows=[...counts].map(([name,n])=>[name,n+' sample'+(n===1?'':'s')]);
  if(!rows.length) rows.push(['No issues recorded','']);
  const duration=clock(s.duration_s)+' · '+(mon.view==='front'?'Front':'Side')+' view';
  get('duration').textContent=duration;
  function populate(id,items) {
    get(id).replaceChildren(...items.map(([name,value])=>{
      const el=document.createElement('div'),b=document.createElement('b');
      b.textContent=value;el.append(name,b);return el;
    }));
  }
  populate('totals',totals);populate('breakdown',rows);
  get('csv').onclick=()=>{
    const csv=['time_s,posture_status,issues,blinks_per_min,ear',...mon.samples.map(row=>row.join(','))].join('\r\n');
    download('posturesense.csv',new Blob([csv],{type:'text/csv'}));
  };
  get('report').onclick=()=>{
    const canvas=document.createElement('canvas');canvas.width=1080;canvas.height=1120;
    const ctx=canvas.getContext('2d');ctx.fillStyle='#f4faf8';ctx.fillRect(0,0,1080,1120);
    function text(str,x,y,size=28,color='#183732',bold=false) {
      ctx.fillStyle=color;ctx.font=(bold?'bold ':'')+size+'px system-ui';ctx.fillText(str,x,y);
    }
    text('PostureSense',60,90,52,'#087568',true);text(duration,60,150);
    totals.forEach(([k,v],i)=>{
      const x=60+325*(i%3),y=240+130*Math.floor(i/3);
      text(k,x,y,24);text(v,x,y+52,40,'#087568',true);
    });
    text('Posture timeline',60,520,32,undefined,true);
    mon.samples.forEach((r,i)=>{
      ctx.fillStyle={GOOD:'#147044',BAD:'#b13738',CHECKING:'#a9650b',NO_BODY:'#697a7b'}[r[1]];
      ctx.fillRect(60+960*i/mon.samples.length,550,960/mon.samples.length+1,36);
    });
    text('Green · Good       Amber · Checking       Red · Alert       Gray · Out of view',60,625,23);
    text('Posture issues',60,710,32,undefined,true);
    rows.forEach(([k,v],i)=>{text(k,60,770+i*54);text(v,785,770+i*54);});
    text('Experimental awareness tool, not a medical device.',60,1060,24);
    canvas.toBlob(blob=>download('posturesense.png',blob));
  };
}
