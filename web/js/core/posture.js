export const defaults = Object.freeze({
  front:Object.freeze({lean:1.08,slouch:.87,shoulder:4,head:4}),
  side:Object.freeze({angle:10,nose:.07})
});

export function relative(view,m,b,guard=true) {
  if (view === 'side') return {angle:b.angle-m.angle,nose:m.nose-b.nose};
  const ratio = k => guard && b[k] <= 0 ? 1 : m[k]/b[k];
  return {lean:ratio('lean'), slouch:ratio('slouch'),
    shoulder:Math.abs(m.shoulder_tilt-b.shoulder_tilt),
    head:Math.abs(m.head_tilt-b.head_tilt)};
}

export function classify(view,m,b,t=defaults[view]) {
  const r = relative(view,m,b);
  if (view === 'side') return r.angle > t.angle || r.nose > t.nose ?
    ['Forward head / slouching'] : [];
  const issues = [];
  if (r.lean > t.lean) issues.push('Leaning in');
  else if (r.slouch < t.slouch) issues.push('Slouching');
  if (r.shoulder > t.shoulder) issues.push('Shoulder tilt');
  if (r.head > t.head) issues.push('Head tilt');
  return issues;
}

// App5 reports gauge loads independently, including a suppressed slouch.
export function gauges(view,m,b,t=defaults[view]) {
  const r = relative(view,m,b);
  const load = (value,limit) => Math.max(0,value)/Math.max(limit,1e-6);
  return view === 'side' ?
    [load(r.angle,t.angle),load(r.nose,t.nose)] :
    [load(r.lean-1,t.lean-1),load(1-r.slouch,1-t.slouch),
     load(r.shoulder,t.shoulder),load(r.head,t.head)];
}

export class PostureTimer {
  bad = null;
  good = null;
  lastIssues = [];
  reset() { this.bad = this.good = null; }
  update(issues,now) {
    if (issues == null) { this.reset(); return 'NO_BODY'; }
    if (issues.length) {
      this.lastIssues = issues;
      this.good = null;
      this.bad ??= now;
    } else {
      this.good ??= now;
      if (now-this.good >= 1) this.bad = null;
    }
    if (this.bad == null) return 'GOOD';
    return now-this.bad >= 3 ? 'BAD' : 'CHECKING';
  }
}
