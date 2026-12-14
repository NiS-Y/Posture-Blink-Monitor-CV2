// Supply a dedicated canvas and initialized Tasks Vision VIDEO landmarkers.
// now is elapsed time in seconds on the same clock as start.
export function createInference(canvas, pose, face, start) {
  const context = canvas.getContext('2d');
  let last = -1;
  return (source,view,now) => {
    const w = source.videoWidth || source.width, h = source.videoHeight || source.height;
    if (canvas.width !== w) canvas.width = w;
    if (canvas.height !== h) canvas.height = h;
    const front = view === 'front';
    context.setTransform(front ? -1 : 1,0,0,1,front ? w : 0,0);
    context.drawImage(source,0,0,w,h);
    context.resetTransform();
    last = Math.max(Math.trunc((now-start)*1000),last+1);
    return {pose:pose.detectForVideo(canvas,last).landmarks[0] ?? null,
      face:front ? face.detectForVideo(canvas,last).faceLandmarks[0] ?? null : null,
      w,h};
  };
}
