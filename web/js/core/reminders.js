export class BreakReminder {
  until = 0;
  count = 0;
  constructor(now) { this.last = now; }
  update(now) {
    if (now-this.last >= 1200) {
      this.last = now;
      this.until = now+20;
      this.count++;
    }
    return {active:now < this.until, remaining:Math.max(0,Math.trunc(this.until-now)),
      next:this.last+1200-now, count:this.count};
  }
}
