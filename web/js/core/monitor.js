import {frontMetrics,sideMetrics,ear} from './geometry.js';
import {Calibration,Smoother} from './calibration.js';
import {defaults,classify,gauges,PostureTimer} from './posture.js';
import {BlinkDetector,BlinkWindow} from './blink.js';
import {BreakReminder} from './reminders.js';

// Match Python round(x,n) on binary floats, including halfway-to-even.
function round(x,n) {
  if (x == null) return null;
  const scaled = x*10**n;
  if (Math.abs(scaled%1) === .5 && Number.isInteger(x*2**(n+1))) {
    const floor = Math.floor(scaled);
    return (floor + Math.abs(floor%2))/10**n;
  }
  return Number(x.toFixed(n));
}

export class Monitor {
  lock = null;
  smooth = new Smoother();
  timer = new PostureTimer();
  window = new BlinkWindow();
  samples = [];
  previous = null;
  start = null;
  lastTime = null;
  lastSample = 0;
  good = 0;
  bad = 0;
  warnings = 0;
  eyeWarnings = 0;
  prevBad = false;
  prevLow = false;
  constructor(view='front',thresholds=defaults[view]) {
    this.view = view;
    this.thresholds = {...thresholds};
    this.cal = new Calibration(view);
  }
  recalibrate(now) {
    if (this.cal.phase !== 'LIVE') return;
    this.cal = new Calibration(this.view,now);
    this.lock = null;
    this.smooth.clear();
    this.timer.reset();
  }
  frame(pose,face,w,h,now) {
    if (this.view === 'front') return this.process(frontMetrics(pose,w,h),ear(face,w,h),now);
    const result = sideMetrics(pose,w,h,this.lock);
    this.lock = result.lock;
    return this.process(result.metrics,null,now);
  }
  process(metrics,eye,now) {
    const dt = this.previous == null ? 0 : Math.min(now-this.previous,.5);
    this.previous = now;
    const result = {status:null, issues:[], smooth:null, loads:[], blink:false,
      rate:null, low:false, newWarning:false, newEye:false, reminder:null, live:null};
    if (this.cal.phase !== 'LIVE') {
      if (this.cal.update(metrics,eye,now) === 'LIVE') {
        this.detector = new BlinkDetector();
        this.smooth.clear();
        this.start ??= now;
        this.breaks ??= new BreakReminder(now);
      }
    } else {
      this.lastTime = now;
      const m = result.smooth = this.smooth.push(metrics);
      if (m) {
        result.issues = classify(this.view,m,this.cal.baseline,this.thresholds);
        result.loads = gauges(this.view,m,this.cal.baseline,this.thresholds);
      }
      result.status = this.timer.update(m ? result.issues : null,now);
      const bad = result.status === 'BAD';
      if (bad) this.bad += dt;
      if (result.status === 'GOOD') this.good += dt;
      result.displayIssues = bad || result.status === 'CHECKING' ? this.timer.lastIssues : [];
      if (this.view === 'front') {
        result.blink = this.detector.update(eye,this.cal.open,now);
        Object.assign(result,this.window.update(result.blink,this.start,now));
      }
      result.reminder = this.breaks.update(now);
      result.newWarning = bad && !this.prevBad;
      result.newEye = result.low && !this.prevLow;
      if (result.newWarning) this.warnings++;
      if (result.newEye) this.eyeWarnings++;
      this.prevBad = bad;
      this.prevLow = result.low;
      if (now-this.lastSample >= 1) {
        this.lastSample = now;
        this.samples.push([round(now-this.start,1),result.status,result.issues.join('+'),
          round(result.rate,1),round(eye,3)]);
      }
    }
    result.phase = this.cal.phase;
    if (result.phase === 'LIVE') {
      result.live = {session_s:now-this.start,good_pct:this.percent(),
        warnings:this.warnings,blinks:this.window.total,rate:result.rate,eye_warnings:this.eyeWarnings};
    }
    return result;
  }
  percent() {
    return this.good+this.bad > 0 ? 100*this.good/(this.good+this.bad) : null;
  }
  summary() {
    const duration = this.lastTime == null ? 0 : this.lastTime-this.start;
    return {duration_s:duration, good_pct:this.percent() ?? 0, posture_warnings:this.warnings,
      blinks:this.window.total, avg_rate:this.view === 'front' && duration >= 10 ?
        this.window.total*60/duration : null, eye_warnings:this.eyeWarnings,
      breaks:this.breaks?.count ?? 0};
  }
}
