import {createInference} from '../inference.js';

let tasks;
export async function loadModels(progress) {
  if (tasks) return tasks;
  progress(5,'Loading local vision runtime');
  const {FilesetResolver,PoseLandmarker,FaceLandmarker} =
    await import('../../assets/v1/vision/vision_bundle.mjs');
  const files=await FilesetResolver.forVisionTasks(new URL('assets/v1/vision/wasm',document.baseURI).href);
  const sizes=[5777746,3758596], loaded=[0,0];
  async function read(file,index) {
    const response=await fetch('./assets/v1/models/'+file+'.task');
    if (!response.ok) throw Error('Missing '+file);
    const reader=response.body.getReader();
    const bytes=new Uint8Array(sizes[index]);
    while(true) {
      const {done,value}=await reader.read();
      if(done) break;
      bytes.set(value,loaded[index]);
      loaded[index]+=value.length;
      progress(10+Math.round(50*(loaded[0]+loaded[1])/(sizes[0]+sizes[1])),'Reading posture and face models');
    }
    if(loaded[index]!==bytes.length) throw Error('Incomplete '+file);
    return {baseOptions:{modelAssetBuffer:bytes,delegate:'CPU'},runningMode:'VIDEO'};
  }
  const [poseOptions,faceOptions]=await Promise.all([read('pose_landmarker_lite',0),read('face_landmarker',1)]);
  progress(65,'Starting posture detection');
  const pose=await PoseLandmarker.createFromOptions(files,poseOptions);
  try {
    progress(85,'Starting face detection');
    const face=await FaceLandmarker.createFromOptions(files,{...faceOptions,numFaces:1});
    const canvas=document.createElement('canvas');
    // Retain one adapter across sessions to keep VIDEO timestamps increasing.
    // Preserve the adapter's single timestamp sequence. Guided posture work
    // needs only pose, and the eye protocol uses only the face model.
    let mode;
    const adapter=createInference(canvas,
      {detectForVideo:(...args)=>mode==='eye'?{landmarks:[]}:pose.detectForVideo(...args)},
      {detectForVideo:(...args)=>mode&&mode!=='eye'?{faceLandmarks:[]}:face.detectForVideo(...args)},
      performance.now()/1000);
    tasks={canvas,pose,face,infer(video,view,t,activity){
      mode=activity;
      return adapter(video,view,t);
    }};
    progress(100,'Ready');
    return tasks;
  } catch(e) {pose.close();throw e;}
}
export function clearVision() {
  tasks?.pose.close();
  tasks?.face.close();
  tasks=null;
}

export function drawFrame(canvas,source,pose,view,lock,guide) {
  const w=source.width,h=source.height;
  if(canvas.width!==w || canvas.height!==h) {canvas.width=w;canvas.height=h;}
  const ctx=canvas.getContext('2d');
  ctx.drawImage(source,0,0);
  ctx.save();
  ctx.lineWidth=Math.max(2,w/320);
  ctx.strokeStyle='white';
  ctx.shadowColor='#11262499';ctx.shadowBlur=4;
  if(guide) {
    ctx.setLineDash([w/55,w/80]);
    ctx.beginPath();
    ctx.ellipse(w*.5,h*.34,h*.165,h*.226,0,0,Math.PI*2);
    ctx.moveTo(w*.18,h*.92);
    ctx.bezierCurveTo(w*.19,h*.54,w*.81,h*.54,w*.82,h*.92);
    ctx.stroke();ctx.setLineDash([]);
  }
  if(pose) {
    const side=lock?.[0] ?? 0;
    const ids=view==='front'?[11,12,7,8,0]:[11+side,7+side,0];
    ctx.strokeStyle='#95fbe4';
    const point=i=>[pose[i].x*w,pose[i].y*h];
    ctx.beginPath();ctx.moveTo(...point(ids[0]));ctx.lineTo(...point(ids[1]));ctx.stroke();
    for(const i of ids) {
      ctx.beginPath();ctx.arc(...point(i),w*.006,0,Math.PI*2);
      ctx.fillStyle='#076f62';ctx.fill();ctx.stroke();
    }
  }
  ctx.restore();
}
