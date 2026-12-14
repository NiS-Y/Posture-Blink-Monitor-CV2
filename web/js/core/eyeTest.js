import {BlinkDetector} from './blink.js';
import {percentile} from './calibration.js';
import {csv,decimal} from './testCsv.js';

export const prompts=Array.from({length:10},(_,i)=>2+3*i);
export const durations={READY:3,CALIB:4,PROMPT:33,STARE:20,NATURAL:30};
export class EyeTest {
  phase='READY';
  start=null;
  calib=[];
  minEAR=1;
  events={PROMPT:[],STARE:[],NATURAL:[]};
  update(eye,now){
    this.start??=now;
    const phase=this.phase,t=now-this.start;
    let flash=false;
    if(phase==='CALIB'&&eye!=null)this.calib.push(eye);
    if(this.events[phase]){
      if(this.detector.update(eye,this.open,now))this.events[phase].push(t);
      if(phase==='STARE'&&eye!=null)this.minEAR=Math.min(this.minEAR,eye);
      if(phase==='PROMPT')flash=prompts.some(p=>p<=t&&t<=p+.6);
    }
    if(t>=durations[phase]){
      this.start=now;
      if(phase==='READY')this.calib=[];
      if(phase==='CALIB'&&this.calib.length>=10)this.open=percentile(this.calib,80);
      this.phase={READY:'CALIB',CALIB:this.calib.length>=10?'PROMPT':'READY',
        PROMPT:'STARE',STARE:'NATURAL',NATURAL:'DONE'}[phase];
      this.detector=new BlinkDetector();
    }
    return {phase:this.phase,flash};
  }
  result(manual,date){
    const detected=prompts.filter(p=>this.events.PROMPT.some(t=>p<=t&&t<=p+2)).length;
    const extras=this.events.PROMPT.length-detected;
    const stare=this.events.STARE.length,natural=this.events.NATURAL.length;
    const eyeCsv=csv([['date','open_ear','detected','of','extras','stare_false','natural_manual','natural_system'],
      [date,decimal(this.open,3),detected,10,extras,stare,manual,natural]]);
    return {open:this.open,detected,extras,stare,natural,manual,minEAR:this.minEAR,
      precision:detected/(detected+extras||1),recall:detected/10,eyeCsv};
  }
}

