import {Monitor} from '../js/core/monitor.js';
import {BlinkDetector} from '../js/core/blink.js';
import {fitProfile} from '../js/core/profiles.js';
import {createInference} from '../js/inference.js';
import {PostureTest,subjectId} from '../js/core/postureTest.js';
import {EyeTest} from '../js/core/eyeTest.js';
import {frontMetrics,sideMetrics} from '../js/core/geometry.js';

function compare(actual,expected,path,errors) {
  if (actual === expected) return;
  if (typeof expected === 'number' && typeof actual === 'number' &&
      Math.abs(actual-expected) <= 1e-9) return;
  if (actual && expected && typeof actual === 'object' && typeof expected === 'object'
      && Array.isArray(actual) === Array.isArray(expected)) {
    for (const key of new Set([...Object.keys(expected),...Object.keys(actual)]))
      compare(actual[key],expected[key],path+'.'+key,errors);
  } else errors.push(path+' expected '+JSON.stringify(expected)+' got '+JSON.stringify(actual));
}

export function run(data,canvas=globalThis.document ? () => document.createElement('canvas') : null) {
  const results = [];
  function test(name,expected,fn) {
    const errors = [];
    try { compare(fn(),expected,name,errors); }
    catch (e) { errors.push(e.stack); }
    results.push({name,errors});
  }
  for (const [name,c] of Object.entries(data.runs)) test(name,c.expected,()=>{
    const mon = new Monitor(c.view,c.thresholds ?? undefined);
    const frames=[],app5=[];
    for (const [now,pid,fid] of c.events) {
      if (pid === 'reset') { mon.recalibrate(now); continue; }
      const {phase,status,smooth,issues,rate,low,blink,newWarning,newEye,reminder,loads,live} =
        mon.frame(data.poses[pid],data.faces[fid],data.w,data.h,now);
      frames.push({phase,status,smooth,issues,rate,low,blink,newWarning,newEye,
        active:reminder?.active ?? false,count:mon.breaks?.count ?? 0,lock:mon.lock});
      app5.push({loads,live});
    }
    return {frames,app5,baseline:mon.cal.baseline,open:mon.cal.open,
      samples:mon.samples,summary:mon.summary()};
  });
  test('blink boundaries',data.blink.map(row=>row[2]),()=>{
    const detector = new BlinkDetector();
    return data.blink.map(([now,ear])=>detector.update(ear,1,now));
  });
  for (const c of data.profiles) test(c.view+' profile / '+c.mode,c.expected,
    ()=>fitProfile(c.view,c.straight,c.data));
  for(const c of data.postureTests){
    const name=c.view+' / '+c.prep+' s'+(c.result.frames?'':' / all lost');
    let i=0;
    const runner=new PostureTest(c.view,c.subject,undefined,()=>c.swaps[i++]);
    test(name+' schedule and cues',[c.prep,c.trials,c.trace],()=>[runner.prep,runner.trials,c.events.map(([now,p])=>{
      const lm=data.poses[p];
      const m=c.view==='front'?frontMetrics(lm,data.w,data.h):sideMetrics(lm,data.w,data.h).metrics;
      const {phase,beep}=runner.update(m,now);
      return [phase,runner.index,beep,runner.rows.length,runner.lost];
    })]);
    test(name+' scoring and CSV',c.result,()=>runner.result(data.date));
  }
  for(const c of data.eyeTests){
    const name=c.manual<0?'eye / skipped count':'eye / manual count';
    const runner=new EyeTest();
    test(name+' phases and flashes',c.trace,()=>c.events.map(([now,x])=>{
      const {phase,flash}=runner.update(x,now);
      return [phase,flash];
    }));
    test(name+' matches, extras and CSV',c.result,()=>runner.result(c.manual,data.date));
  }
  test('session IDs',['S1','SD1','A_P_3','A_P'],()=>[
    subjectId('','front',false,[]),subjectId('','side',false,[]),
    subjectId('A','front',true,['A_P','A_P_2']),subjectId('A_P','front',true,[])]);
  if (canvas) {
    test('pixels received by pose and face before inference',
      [['pose',0,0,255],['face',0,0,255],['pose',1,255,0]],()=>{
        const src = canvas();
        src.width=2; src.height=1;
        const ctx=src.getContext('2d');
        ctx.fillStyle='red'; ctx.fillRect(0,0,1,1);
        ctx.fillStyle='blue'; ctx.fillRect(1,0,1,1);
        const calls=[];
        const spy = name => ({detectForVideo(frame,t) {
          const pixels = frame.getContext('2d').getImageData(0,0,2,1).data;
          calls.push([name,t,pixels[0],pixels[4]]);
          return {landmarks:[],faceLandmarks:[]};
        }});
        const infer=createInference(canvas(),spy('pose'),spy('face'),100);
        infer(src,'front',100);
        infer(src,'side',100);
        return calls;
      });
  }
  return results;
}
