const paths={
  shield:'M12 2 3 6v5q0 7 9 11 9-4 9-11V6Z M8 12l3 3 5-6',
  settings:'M9 4l1-2h4l1 2 3 2 2-.2 2 4-2 2v2l1 2-2 3-3-.2-2 1-1 2H9l-1-3-2-1-2 .2-2-4 2-2v-2L3 8l2-3 2 .2Z M15.5 12a3.5 3.5 0 1 1-7 0 3.5 3.5 0 1 1 7 0',
  moon:'M20 15A9 9 0 0 1 9 3a9.5 9.5 0 1 0 11 12Z',
  sun:'M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1 1m12 12 1 1M5 19l1-1M18 6l1-1',
  pulse:'M2 12h5l3-9 4 18 3-9h5',arrow:'M4 12h16m-7-7 7 7-7 7',
  check:'M4 12l5 5L20 6',eye:'M2 12Q12-4 22 12 12 28 2 12ZM15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
  monitor:'M4 3h16q2 0 2 2v10q0 2-2 2H4q-2 0-2-2V5q0-2 2-2M12 17v4m-4 0h8',
  lock:'M6 10h12q2 0 2 2v8q0 2-2 2H6q-2 0-2-2v-8q0-2 2-2M7 10V7a5 5 0 0 1 10 0v3m-5 5v2',
  user:'M14 7a4 4 0 1 1-8 0 4 4 0 1 1 8 0M2 21v-2q0-4 5-4h4q3 0 4 2m1-6 2 2 4-5',
  camera:'M4 6h4l2-3h4l2 3h4q2 0 2 2v10q0 2-2 2H4q-2 0-2-2V8q0-2 2-2M16 13a4 4 0 1 1-8 0 4 4 0 1 1 8 0',
  stop:'M6 6H18V18H6Z',download:'M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5',
  x:'M5 5l14 14M5 19 19 5',cloud:'M6 18A5 5 0 0 1 5 8a7 7 0 0 1 14 2 4 4 0 0 1 0 8M9 15l3 3 4-5',
  alert:'M12 3 2 21h20ZM12 10v4m0 3v.2'
};
export function icon(name) {
  const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
  const path=document.createElementNS(svg.namespaceURI,'path');
  for(const [k,v] of Object.entries({class:'icon',viewBox:'0 0 24 24',fill:'none',stroke:'currentColor',
    'stroke-width':1.9,'stroke-linecap':'round','stroke-linejoin':'round','aria-hidden':true})) svg.setAttribute(k,v);
  path.setAttribute('d',paths[name]);
  svg.append(path);
  return svg;
}
document.querySelectorAll('[data-i]').forEach(i=>i.replaceWith(icon(i.dataset.i)));
