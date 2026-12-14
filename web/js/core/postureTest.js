import {average,lead,Smoother} from './calibration.js';
import {defaults,classify} from './posture.js';
import {csv,decimal} from './testCsv.js';

const combined='Forward head / slouching';
const straight=['Straight','Sit straight and relaxed',null];
export const states={
  front:[straight,
    ['Slouch','SLOUCH: let your head sink toward your shoulders','Slouching'],
    ['Lean in','LEAN IN: move your face close to the screen','Leaning in'],
    ['Head tilt','TILT your head sideways (ear toward shoulder)','Head tilt'],
    ['Shoulder tilt','RAISE one shoulder','Shoulder tilt']],
  side:[straight,['Forward head','FORWARD HEAD: push your chin and head forward',combined],
    ['Slouch','SLOUCH: round your back and sink down',combined]]
};
export function subjectId(input,view,personal,existing){
  let base=input.trim()||((view==='front'?'S':'SD')+(existing.length+1));
  if(personal&&!base.endsWith('_P'))base+='_P';
  let id=base;
  for(let i=2;existing.includes(id);i++)id=base+'_'+i;
  return id;
}
function shuffle(view,random){
  const order=[...states[view]];
  for(let i=order.length-1;i>0;i--){
    const j=Math.floor(random()*(i+1));
    [order[i],order[j]]=[order[j],order[i]];
  }
  return order;
}
const div=(n,d)=>d?n/d:0;
export class PostureTest {
  phase='READY';
  start=null;
  index=0;
  smooth=new Smoother();
  calib=[];
  rows=[];
  lost=0;
  recording=false;
  constructor(view,subject,thresholds=defaults[view],random=Math.random){
    this.view=view;
    this.subject=subject;
    this.thresholds={...thresholds};
    this.prep=lead(view);
    this.trials=[...shuffle(view,random),...shuffle(view,random)];
  }
  update(metrics,now){
    this.start??=now;
    const t=now-this.start;
    const m=this.smooth.push(metrics);
    let beep=false,issues=null;
    if(this.phase==='READY'&&t>=lead(this.view)){
      this.calib=[];this.phase='CALIB';this.start=now;
    }else if(this.phase==='CALIB'){
      if(metrics)this.calib.push(metrics);
      if(t>=4){
        this.start=now;
        this.phase=this.calib.length<20?'READY':'TRIAL';
        if(this.phase==='TRIAL'){
          this.baseline=average(this.calib);
          this.smooth.clear();
        }
      }
    }else if(this.phase==='TRIAL'&&t>=this.prep){
      if(t<this.prep+6){
        beep=!this.recording;this.recording=true;
        if(!m)this.lost++;
        else{
          const [state,,expected]=this.trials[this.index];
          issues=classify(this.view,m,this.baseline,this.thresholds);
          this.rows.push({state,expected,issues,smooth:m});
        }
      }else{
        this.recording=false;this.start=now;this.smooth.clear();
        if(++this.index===this.trials.length)this.phase='DONE';
      }
    }
    return {phase:this.phase,beep,issues};
  }
  result(date){
    const side=this.view==='side';
    const labels=side?[combined]:['Slouching','Leaning in','Head tilt','Shoulder tilt'];
    const shares=states[this.view].map(([name])=>{
      const sub=this.rows.filter(r=>r.state===name);
      const pct=predicate=>div(100*sub.filter(predicate).length,sub.length);
      return [name,sub.length,pct(r=>!r.issues.length),...labels.map(l=>pct(r=>r.issues.includes(l)))];
    });
    let tp=0,fp=0,tn=0,fn=0;
    for(const row of this.rows){
      if(row.expected)row.issues.length?tp++:fn++;
      else row.issues.length?fp++:tn++;
    }
    const frames=this.rows.length,accuracy=div(tp+tn,frames),precision=div(tp,tp+fp),
      recall=div(tp,tp+fn),f1=div(2*precision*recall,precision+recall),far=div(fp,fp+tn);
    const keys=side?['angle','nose']:['shoulder_tilt','head_tilt','lean','slouch','sh_ratio'];
    const values=m=>keys.map(k=>decimal(m[k],4));
    const frameCsv=csv([['subject','state',...keys,...keys.map(k=>'b_'+k),'issues'],
      ...this.rows.map(r=>[this.subject,r.state,...values(r.smooth),...values(this.baseline),r.issues.join('+')])]);
    const summaryCsv=csv([['date','subject','frames','accuracy','precision','recall','f1'],
      [date,this.subject,frames,...[frames,tp+fp,tp+fn,precision+recall].map((den,i)=>
        den?decimal([accuracy,precision,recall,f1][i],3):'0')]]);
    return {labels,shares,tp,fp,tn,fn,frames,lost:this.lost,accuracy,precision,recall,f1,far,frameCsv,summaryCsv};
  }
}

