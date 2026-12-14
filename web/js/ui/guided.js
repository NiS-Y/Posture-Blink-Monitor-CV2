import {PersonalSetup} from '../core/profiles.js';
import {PostureTest,subjectId} from '../core/postureTest.js';
import {EyeTest,durations,prompts} from '../core/eyeTest.js';
import {lead} from '../core/calibration.js';
import {download} from './charts.js';

const $=id=>document.getElementById(id);
const instructions={
  slouch:'SLOUCH the way you naturally do when tired (typical, not extreme)',
  lean:'LEAN IN to the screen, like reading small text (typical, not extreme)',
  head:'TILT your head sideways, ear toward shoulder (typical amount)',
  shoulder:'RAISE one shoulder (typical amount)',
  fhead:'PUSH your chin and head FORWARD (typical, not extreme)'
};
const names={custom:'Personalise',posture:'Posture test',eye:'Eye test'};
const metrics={lean:'Lean in',slouch:'Slouch',head:'Head tilt (°)',shoulder:'Shoulder tilt (°)',angle:'Angle drop (°)',nose:'Nose-drop rise'};
const pct=n=>(100*n).toFixed(1)+'%';
function stamp(){
  const d=new Date(),pad=n=>String(n).padStart(2,'0');
  return d.getFullYear()+'-'+pad(d.getMonth()+1)+'-'+pad(d.getDate())+' '+pad(d.getHours())+':'+pad(d.getMinutes());
}
function el(tag,text,cls){
  const node=document.createElement(tag);
  if(text!=null)node.textContent=text;
  if(cls)node.className=cls;
  return node;
}
function button(name,action){
  const b=el('button',name,'outline');b.onclick=action;return b;
}
function table(labels,rows){
  const wrap=el('div',null,'tableWrap'),t=el('table');
  wrap.tabIndex=0;
  const header=t.createTHead().insertRow();
  for(const name of labels)header.append(el('th',name));
  const body=t.createTBody();
  for(const row of rows){
    const tr=body.insertRow();
    for(const value of row)tr.insertCell().textContent=value;
  }
  wrap.append(t);return wrap;
}
function stats(values){
  const grid=el('div',null,'reportGrid');
  for(const [label,value] of Object.entries(values)){
    const item=el('div');item.append(el('small',label),el('b',value));grid.append(item);
  }
  return grid;
}
function results(entry,manage){
  const {mode,view,data,subject,date,personal}=entry;
  const body=$('reportBody'),actions=$('downloads');
  $('results').querySelector('h1').textContent=mode==='custom'?'Personal profile':names[mode]+' results';
  $('resultMeta').textContent=[date,view==='front'?'Front view':'Side view',subject,
    mode==='posture'?(personal?'Personal thresholds':'Default thresholds'):''].filter(Boolean).join(' · ');
  body.replaceChildren();actions.replaceChildren();
  const file=(label,name,content)=>actions.append(button(label,()=>download(name,new Blob([content],{type:'text/csv;charset=utf-8'}))));
  if(mode==='custom'){
    body.append(el('h2',entry.saved?'Profile saved':'Temporary profile · Storage blocked'),
      table(['Measurement','Threshold','Status'],Object.entries(data.thresholds).map(([k,v])=>
        [metrics[k],Number(v.toFixed(5)),data.status[k]==='personal'?'personal':'default'])),
      el('p','Defaults remain where there were too few visible frames or too little separation from straight sitting.'));
    actions.append(button('Export profile JSON',()=>download('profile'+(view==='side'?'_side':'')+'.json',
      new Blob([JSON.stringify(data,null,2)],{type:'application/json'}))),button('Manage profile',manage));
  }else if(mode==='posture'){
    const suffix=view==='side'?'_side.csv':'.csv';
    body.append(stats({'Frames':data.frames,'Lost frames':data.lost,'Accuracy':pct(data.accuracy),
      Precision:pct(data.precision),Recall:pct(data.recall),F1:data.f1.toFixed(3),'False-alarm rate':pct(data.far)}),
      el('h2','Labels by instructed posture'),
      table(['State','Frames','Good',...data.labels],data.shares.map(([name,n,...rates])=>
        [name,n,...rates.map(v=>v.toFixed(1)+'%')])),
      el('p','Labels may overlap. Binary scores count any issue as a deviation. Lost frames are excluded.'),
      el('small','TP '+data.tp+' · FP '+data.fp+' · FN '+data.fn+' · TN '+data.tn));
    file('Download frames CSV','posture_test_frames'+suffix,data.frameCsv);
    file('Download summary CSV','posture_test_summary'+suffix,data.summaryCsv);
  }else{
    body.append(stats({'Prompts detected':data.detected+' / 10','Extra events':data.extras,'Stare events':data.stare,
      'Natural · manual':data.manual<0?'Skipped':data.manual,'Natural · system':data.natural,
      'Open-eye EAR':data.open.toFixed(3),'Lowest stare EAR':data.minEAR.toFixed(3),
      'Precision':pct(data.precision),'Recall':pct(data.recall)}),
      el('p','Extra detections can include natural blinks between prompts.'));
    file('Download eye results CSV','eye_test_results.csv',data.eyeCsv);
  }
}
export function makeGuides({prefs,show,setup,stopCamera,home,save,chime}){
  const history=[];
  let runner,mode,personal,retry=false;
  function hasPersonal(){
    return Object.values(prefs.profiles[prefs.view]?.status??{}).includes('personal');
  }
  function id(){
    const used=history.filter(r=>r.view===prefs.view&&r.mode==='posture').map(r=>r.subject);
    return subjectId($('subject').value,prefs.view,hasPersonal(),used);
  }
  function refresh(){
    const front=prefs.view==='front';
    $('eye').disabled=!front;
    $('frontOnly').textContent=front?'Front view only · About 90 seconds':'Switch to Front to enable this test.';
    $('activeProfile').textContent=hasPersonal()?'Personal profile active':'Default thresholds active';
    $('setupPlan').textContent=front?'Sit straight, then practise slouching, leaning in, head tilt and shoulder tilt.':'Sit straight, then practise forward head and slouching.';
    $('trialPlan').textContent='Two shuffled rounds · '+(front?10:6)+' trials. Prepare for '+lead(prefs.view)+' seconds and hold each pose for 6 seconds.';
    $('finalId').textContent='Test ID · '+id();
    $('clear').disabled=!history.length;
    $('historyInfo').textContent=history.length?'Available until you reload or clear history.':'No tests in this tab yet.';
    $('history').replaceChildren(...history.map(entry=>{
      const b=button(names[entry.mode]+' · '+entry.view+(entry.subject?' · '+entry.subject:''),()=>display(entry));
      b.append(el('small',entry.date+' · View results'));return b;
    }));
  }
  function tools(){
    runner=mode=null;retry=false;
    $('reportBody').replaceChildren();$('downloads').replaceChildren();$('resultMeta').textContent='';
    $('count').value='';$('subject').value='';
    show('tools');refresh();
  }
  function display(entry){
    results(entry,()=>document.querySelector('nav [data-panel=settings]').click());
    show('results');
  }
  $('openTools').onclick=$('toTools').onclick=tools;
  $('backHome').onclick=home;
  $('clear').onclick=()=>{history.length=0;$('subject').value='';refresh();$('historyInfo').textContent='History cleared.';};
  $('subject').oninput=refresh;
  for(const key of Object.keys(names))$(key).onclick=()=>{
    if(key==='eye'&&prefs.view!=='front')return;
    if(key==='posture'&&/^[=+@-]/.test($('subject').value.trim())){
      $('finalId').textContent='Start the ID with a letter or number.';$('subject').focus();return;
    }
    mode=key;setup();
  };
  function start(){
    retry=false;
    personal=hasPersonal();
    runner=mode==='eye'?new EyeTest():mode==='custom'?new PersonalSetup(prefs.view):
      new PostureTest(prefs.view,id(),prefs.profiles[prefs.view]?.thresholds);
  }
  function finish(manual=-1){
    const date=stamp(),view=mode==='eye'?'front':runner.view;
    const entry={mode,view,date,personal,subject:runner.subject};
    if(mode==='custom'){
      entry.data={...runner.profile,created:date};
      prefs.profiles[view]=entry.data;
      entry.saved=save();
    }else{
      entry.data=mode==='eye'?runner.result(manual,date):runner.result(date);
      history.unshift(entry);
    }
    runner=mode=null;
    $('count').value='';$('subject').value='';
    display(entry);
  }
  $('countForm').onsubmit=e=>{
    e.preventDefault();
    const raw=$('count').value;
    finish(raw===''?-1:Number(raw));
  };
  function update(m,eye,t){
    const view=prefs.view,side=view==='side',wait=lead(view);
    const prev=runner.phase;
    const {phase,beep,flash,step}=runner.update(mode==='eye'?eye:m,t);
    if(beep)chime(true);
    if(phase==='DONE'){
      stopCamera();
      if(mode==='eye'){show('manual');$('count').focus();}
      else finish();
      return;
    }
    if(phase==='READY'&&prev!=='READY')retry=true;
    if(phase!=='READY')retry=false;
    const elapsed=t-runner.start;
    let length=wait,offset=0,title=side?'Sit straight. Look straight ahead.':'Sit straight, face and both shoulders in view',
      label='Get ready',detail=retry?'Landmarks not visible long enough. Reposition yourself. Retrying…':'',
      index=0,total=mode==='custom'?(side?3:5):mode==='eye'?4:runner.trials.length;
    if(mode==='custom'){
      if(phase==='READY')title=side?'Personal setup (side). Sit straight. Side view: camera beside you, ear and shoulder in view. Then look straight ahead, NOT at the camera.':'Personal setup (front). Sit straight, face and both shoulders in view';
      if(phase==='STRAIGHT'){
        index=1;length=6;label='Recording';
        title=side?'Sit STRAIGHT, look straight ahead, hold still':'Sit STRAIGHT and relaxed, hold still';
      }else if(phase==='STEPS'){
        index=runner.index+2;
        title=side&&step==='slouch'?'ROUND your back and sink down (typical, not extreme)':instructions[step];
        if(runner.recording){label='RECORDING - hold';offset=wait;length=5;}
        else if(side)detail='When you hear the beep, hold it and look straight ahead.';
      }
    }else if(mode==='posture'){
      if(phase==='CALIB'){
        length=4;label='Calibrating';title=side?'Sit STRAIGHT, look straight ahead and still':'Sit STRAIGHT and still';
      }else if(phase==='TRIAL'){
        index=runner.index+1;length=runner.prep;
        title=runner.trials[runner.index][1];
        detail='Round '+Math.ceil(index/(total/2))+' of 2';
        if(runner.recording){length=6;offset=runner.prep;label='RECORDING - hold';}
        else if(side)detail+=' · Then look straight ahead';
      }
    }else{
      length=durations[phase];
      index=['READY','CALIB','PROMPT','STARE','NATURAL'].indexOf(phase);
      title={READY:'Sit normally and face the camera',CALIB:'Eyes open, look at the screen',
        PROMPT:'Blink ONCE each time you see BLINK NOW.',STARE:'STARE - do NOT blink',
        NATURAL:'Blink NATURALLY and COUNT your blinks'}[phase];
      label=['Get ready','Calibrating','Prompted blinks','Stare','Natural blinks'][index];
      if(phase==='PROMPT')detail='Prompt '+prompts.filter(p=>elapsed>=p).length+'/10';
      if(phase==='STARE')detail='Detected blinks: '+runner.events.STARE.length+' · Stop if uncomfortable.';
    }
    const left=Math.max(0,length+offset-elapsed);
    $('ring').style.setProperty('--progress',(1-left/length)*100+'%');
    $('ring').querySelector('b').textContent=Math.ceil(left);
    $('stepProgress').querySelector('strong').textContent=(index?(mode==='posture'?'Trial ':'Step ')+index+'/'+total+' · ':'')+label;
    $('stepProgress').querySelector('progress').value=index/total;
    if($('guideTitle').textContent!==title)$('guideTitle').textContent=title;
    $('guide').textContent=detail;
    $('prompt').hidden=!flash;
  }
  function clear(){
    history.length=0;runner=mode=null;
    for(const name of ['reportBody','downloads','resultMeta','history','finalId'])$(name).replaceChildren();
    $('subject').value=$('count').value='';
  }
  return {refresh,start,update,tools,clear,get mode(){return mode;},get phase(){return runner?.phase;},
    get title(){return names[mode];},get runner(){return runner;},reset(){runner=null;retry=false;}};
}

