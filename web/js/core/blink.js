export class BlinkDetector {
  closed = 0;
  last = -1;
  update(ear, open, now) {
    if (ear == null) { this.closed = 0; return false; }
    if (ear < .70*open) { this.closed++; return false; }
    const event = this.closed >= 2 && this.closed <= 20 && now-this.last > .3;
    this.closed = 0;
    if (event) this.last = now;
    return event;
  }
}

export class BlinkWindow {
  times = [];
  total = 0;
  update(event, start, now) {
    if (event) { this.total++; this.times.push(now); }
    while (this.times.length && now-this.times[0] > 60) this.times.shift();
    const elapsed = now-start;
    const rate = elapsed >= 10 ? this.times.length*60/Math.min(elapsed,60) : null;
    return {rate, low:elapsed >= 60 && rate < 10};
  }
}
