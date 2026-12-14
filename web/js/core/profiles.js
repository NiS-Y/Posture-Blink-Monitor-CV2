import {average, percentile, lead, Smoother} from './calibration.js';
import {defaults, relative} from './posture.js';

const steps = {front:['slouch','lean','head','shoulder'], side:['fhead','slouch']};
const margins = {lean:.02,slouch:.03,shoulder:1,head:1,angle:3,nose:.03};
const minStep = {lean:.02,slouch:.02,shoulder:.5,head:.5,angle:2,nose:.02};

export function fitProfile(view,straight,data) {
  const baseline = average(straight);
  const thresholds = {...defaults[view]}, status = {};
  for (const key of Object.keys(thresholds)) {
    const extract = row => relative(view,row,baseline,false)[key];
    const sign = key === 'slouch' ? -1 : 1;
    const edge = percentile(straight.map(extract),sign < 0 ? 5 : 95);
    const medians = (view === 'side' ? steps.side : [key]).map(step => {
      const values = data[step] ?? [];
      return values.length >= 30 ? percentile(values.map(extract),50) : NaN;
    });
    const gap = sign*(Math.min(...medians)-edge);
    const personal = sign*Math.min(...medians) > sign*edge+margins[key];
    if (personal) thresholds[key] = edge+sign*Math.max(.4*gap,minStep[key]);
    status[key] = personal ? 'personal' : 'default (not separable)';
  }
  return {view, fraction:.4, thresholds, status};
}

export class PersonalSetup {
  phase = 'READY';
  start = null;
  index = 0;
  smooth = new Smoother();
  straight = [];
  constructor(view) {
    this.view = view;
    this.data = Object.fromEntries(steps[view].map(k=>[k,[]]));
  }
  update(metrics,now) {
    this.start ??= now;
    const t = now-this.start, wait = lead(this.view);
    const m = this.smooth.push(metrics);
    const advance = phase => {
      this.phase = phase;
      this.start = now;
      this.smooth.clear();
      this.recording = false;
    };
    let beep = false;
    if (this.phase === 'READY' && t >= wait) {
      this.straight = [];
      advance('STRAIGHT');
    } else if (this.phase === 'STRAIGHT') {
      if (m) this.straight.push(m);
      if (t >= 6) advance(this.straight.length < 40 ? 'READY' : 'STEPS');
    } else if (this.phase === 'STEPS' && t >= wait) {
      if (t < wait+5) {
        beep = this.view === 'side' && !this.recording;
        this.recording = true;
        if (m) this.data[steps[this.view][this.index]].push(m);
      } else if (++this.index === steps[this.view].length) {
        this.profile = fitProfile(this.view,this.straight,this.data);
        advance('DONE');
      } else advance('STEPS');
    }
    return {phase:this.phase,step:steps[this.view][this.index],beep,profile:this.profile};
  }
}
