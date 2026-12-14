const point = (lm, i, w, h) => [lm[i].x * w, lm[i].y * h];
export const distance = (a,b) => Math.hypot(a[0]-b[0], a[1]-b[1]);
export const degrees = (y,x) => Math.atan2(y,x) * (180 / Math.PI);
export function angle(a,b) {
  if (a[0] > b[0]) [a,b] = [b,a];
  return degrees(b[1]-a[1], b[0]-a[0]);
}

export function frontMetrics(lm,w,h) {
  const ids = [0,7,8,11,12];
  if (ids.some(i => !lm?.[i] || lm[i].visibility < 0.5)) return null;
  const [nose,l,r,a,b] = ids.map(i => point(lm,i,w,h));
  const width = distance(a,b), ears = distance(l,r);
  if (width < 1 || ears < 1) return null;
  return {shoulder_tilt:angle(a,b), head_tilt:angle(l,r), lean:ears/w,
    slouch:((a[1]+b[1])/2 - nose[1])/width, sh_ratio:width/ears};
}

export function sideMetrics(lm,w,h,lock=null) {
  const lost = {metrics:null, lock};
  if (!lm?.[0]) return lost;
  const score = i => (lm[7+i].visibility + lm[11+i].visibility)/2;
  const side = lock?.[0] ?? (score(0) >= score(1) ? 0 : 1);
  if (lm[7+side].visibility < .5 || lm[11+side].visibility < .5) return lost;
  const [e,s,n] = [7+side,11+side,0].map(i => point(lm,i,w,h));
  const direction = lock?.[1] ?? (n[0] > e[0] ? 1 : -1);
  const forward = (e[0]-s[0])*direction, up = s[1]-e[1];
  const d = Math.hypot(forward,up);
  if (d < 1 || up <= 0) return lost;
  return {metrics:{angle:degrees(up,forward), nose:(n[1]-e[1])/d},
    lock:[side,direction], points:{ear:e, shoulder:s, nose:n}};
}

export const eyes = [[33,160,158,133,153,144],[362,385,387,263,373,380]];
export function ear(face,w,h) {
  if (!face) return null;
  const ratios = eyes.map(ids => {
    const [a,b,c,d,e,f] = ids.map(i => point(face,i,w,h));
    return (distance(b,f)+distance(c,e))/(2*distance(a,d)+1e-6);
  });
  return (ratios[0]+ratios[1])/2;
}
