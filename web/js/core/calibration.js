export function average(rows) {
  return Object.fromEntries(Object.keys(rows[0]).map(k =>
    [k,rows.reduce((sum,row) => sum+row[k],0)/rows.length]));
}

export function percentile(values,p) {
  const sorted = [...values].sort((a,b)=>a-b);
  const index = (sorted.length-1)*(p/100);
  const a = sorted[Math.floor(index)], b = sorted[Math.ceil(index)];
  const f = index % 1;
  return f < .5 ? a+(b-a)*f : b-(b-a)*(1-f);
}

export class Smoother {
  rows = [];
  clear() { this.rows.length = 0; }
  push(metrics) {
    if (!metrics) { this.clear(); return null; }
    this.rows.push(metrics);
    if (this.rows.length > 8) this.rows.shift();
    return average(this.rows);
  }
}

export const lead = view => view === 'side' ? 5 : 3;

export class Calibration {
  constructor(view, now=null) {
    this.view = view;
    this.phase = 'READY';
    this.start = now;
    this.baseline = this.open = null;
    this.failed = false;
  }
  update(metrics, ear, now) {
    this.start ??= now;
    const front = this.view === 'front';
    if (this.phase === 'READY') {
      if (now-this.start >= lead(this.view)) {
        this.samples = [];
        this.ears = [];
        this.phase = 'CALIB';
        this.start = now;
      }
    } else if (this.phase === 'CALIB') {
      if (metrics) this.samples.push(metrics);
      if (ear != null) this.ears.push(ear);
      if (now-this.start >= 4) {
        this.failed = this.samples.length < 20 || (front && this.ears.length < 20);
        if (this.failed) {
          this.phase = 'READY';
          this.start = now;
        } else {
          this.baseline = average(this.samples);
          this.open = front ? percentile(this.ears,80) : 0;
          this.phase = 'LIVE';
        }
      }
    }
    return this.phase;
  }
}
