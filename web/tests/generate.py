"""python generate.py PATH_TO_POSTURE_MONITOR  (requires NumPy).

Compile the original computation definitions without importing the desktop GUI,
camera libraries or module-level side effects. Capture profile writes in memory.
"""
import ast
import csv
import io
import random
import datetime
import json
import math
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import mock_open

import numpy as np

ROOT = Path(sys.argv[1]).resolve()
W, H = 800, 600


def reference(app):
    ns = dict(math=math, np=np, deque=deque, datetime=datetime, json=json,
              random=random.Random(314),csv=csv,open=mock_open())
    for name, stop in [('posture_v3', 'put'), (app, 'Tooltip' if app=='app5' else 'PostureTest')]:
        path = ROOT / (name + '.py')
        tree = ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
        keep = []
        for node in tree.body:
            if getattr(node, 'name', '') == stop:
                break
            if isinstance(node,ast.Assign) and ast.unparse(node.targets[0])=='FONT':
                break
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                keep.append(node)
            elif isinstance(node, ast.Assign):
                target = node.targets[0]
                if isinstance(target, (ast.Name, ast.Tuple)) and ast.unparse(target) != 'BASE':
                    keep.append(node)
        tree.body = keep
        exec(compile(tree, str(path), 'exec'), ns)
    return SimpleNamespace(**ns)


a4, a5 = reference('app4'), reference('app5')


def point(x, y, v=1):
    return dict(x=x/W, y=y/H, visibility=v)


def front(width=160, gap=160, head=0, shoulder=0, v=1):
    return {0: point(400,400-gap,v), 7: point(400-width/2,200),
            8: point(400+width/2,200+head), 11: point(240,400-shoulder/2),
            12: point(560,400+shoulder/2)}


def side(x=400, drop=0, v=1):
    return {0: point(x+60,200+drop,0), 7: point(x,200,v),
            8: point(420,200,.8), 11: point(400,400,v), 12: point(420,400,.8)}


def face(gap):
    pts = {}
    for offset, ids in [(200,a4.R_EYE),(400,a4.L_EYE)]:
        coords = [(0,0),(10,-gap/2),(30,-gap/2),(40,0),(30,gap/2),(10,gap/2)]
        pts.update({i:point(offset+x,200+y) for i,(x,y) in zip(ids,coords)})
    return pts


poses = dict(u=front(), lean=front(190), slouch=front(gap=110),
             both=front(190,100,22,-40), head=front(head=-20),
             shoulder=front(shoulder=36), hidden=front(v=.499), edge=front(v=.5),
             tiny=front(width=.5), s=side(), forward=side(460), drop=side(drop=20),
             lost=side(v=.3), below={**side(),7:point(400,410)},
             right={**side(v=.2),0:point(370,200)}, missing=None)
faces = {str(i):face(i) for i in [3,10,11,12,13,14]}
faces['-'] = None


def lm(points):
    return {i:SimpleNamespace(**p) for i,p in points.items()} if points else None


def sequence(view, events, thresholds=None):
    def run(ref):
        cfg = ref.VIEW_CFG[view]
        mon = ref.Monitor(thresholds or cfg['default'], bool(thresholds), view)
        frames, loads = [], []
        for now, pid, fid in events:
            if pid == 'reset':
                mon.recalibrate(now)
                continue
            pose, mesh = lm(poses[pid]), lm(faces[fid])
            eye = ref.get_ear(mesh,W,H) if mesh and view == 'front' else None
            m = None
            if pose and view == 'front':
                m = ref.get_metrics(pose,W,H)
            elif pose:
                m, _, lock = ref.side_metrics(pose,W,H,*(mon.lock or (None,None)))
                mon.lock = mon.lock or lock
            live = mon.phase == 'LIVE'
            before = mon.total_blinks
            info = mon.process(m,eye,now)
            smooth = ref.average(list(mon.recent)) if live and m else None
            issues = cfg['classify'](smooth,mon.baseline,mon.thr) if smooth else []
            status = None
            if live:
                status = ('NO_BODY' if not m else 'BAD' if info['level']=='bad'
                          else 'CHECKING' if info['level']=='check' else 'GOOD')
            frames.append(dict(phase=mon.phase, status=status, smooth=smooth, issues=issues,
                               rate=info['rate'], low=info['eye_level']=='bad',
                               blink=mon.total_blinks>before, newWarning=info['new_pw'],
                               newEye=info['new_ew'], active=bool(info['break_msg']),
                               count=mon.breaks, lock=mon.lock))
            loads.append(dict(loads=[g[1] for g in info.get('gauges',[])],live=info.get('live')))
        return dict(frames=frames,baseline=mon.baseline,open=mon.baseline_ear,
                    samples=mon.samples,summary=mon.summary()), loads

    expected, _ = run(a4)
    check, gauges = run(a5)
    assert expected == check, 'app4/app5 monitor divergence'
    return dict(view=view, events=events, thresholds=thresholds,
                expected={**expected,'app5':gauges})


def calibration(side_view=False, start=100):
    p = 's' if side_view else 'u'
    t = start + (5 if side_view else 3)
    return [(start,p,'-'),(t,p,'-')] + [
        (t+i/5,p if side_view or i%2 else 'edge',str(10+i%5)) for i in range(1,21)]


def series(start, names, interval=.05):
    return [(start+i*interval,k,'12') for i,k in enumerate(names)]


runs = {}
runs['mixed calibration and interpolated P80'] = sequence('front',
    [(100,'u','-'),(103,'u','-')] +
    [(103+i/5, 'head' if i%3 else 'lean', '10' if i<=16 else '14')
     for i in range(1,21)] + [(108,'u','12')])
runs['front rules and smoothing'] = sequence('front', calibration()+series(108,
    ['u','edge','tiny','hidden']+sum(([k]*10+['missing'] for k in
    ['lean','slouch','head','shoulder','both']),[])))
runs['timers and recovery'] = sequence('front', calibration()+[
    (108,'lean','12'),(110.9,'both','12'),(111,'both','12'),
    (112,'hidden','-'),(113,'lean','12'),(115.8,'u','12'),
    (116,'u','12'),(116.79,'u','12'),(116.8,'u','12'),(117,'u','12')])
runs['side lock and rules'] = sequence('side',calibration(True)+series(110,
    ['s','forward','lost','drop','below','s','missing','forward'])+
    [(114,'forward','-'),(169,'s','-'),(1309,'s','-'),(1329,'s','-')])
runs['side facing left'] = sequence('side',[(t,'right','-') for t,_,_ in calibration(True)]+
    [(110,'right','-'),(111,'s','-')])
runs['retry and recalibrate'] = sequence('front',[(93,'u','-'),(96,'u','-')]+calibration()+
    [(108,'u','3'),(108.1,'u','3'),(108.2,'u','12'),(110,'reset','-')]+
    calibration(start=110)+[(118,'u','12'),(167,'missing','-')])
eye_events = [(107.1,'u','12')]
for i in range(10):
    t = 108+i
    eye_events.extend([(t-.2,'u','3'),(t-.1,'u','3'),(t,'u','12')])
eye_events.extend((t,'missing','-') for t in
                  [166.99,167,168,168.01,1306.99,1307,1326.99,1327,2507])
runs['blink window and breaks'] = sequence('front',calibration()+eye_events)
runs['custom thresholds'] = sequence('front',calibration()+series(108,['lean','head','both']),
    dict(lean=1.2,slouch=.9,head=2,shoulder=3))

# Closure counts, exact cooldown, just above cooldown, missing face and equality.
blink_events = []
for t,n in [(0,2),(.3,2),(.301,2),(1,1),(2,20),(3,21),(4,2)]:
    blink_events += [[t-.0001*(n-i),.5] for i in range(n)] + [[t,.7]]
blink_events += [[5,.2],[5.1,.2],[5.2,None],[5.3,1]]
det = a4.BlinkDetector()
blink = [[t,x,det.update(x,1,t)] for t,x in blink_events]

profiles = []
for view in ['front','side']:
    for mode in ['separated','overlap','insufficient','minimum step']:
        def fit(ref):
            obj = ref.Customize() if view=='front' else ref.CustomizeSide()
            def row(x):
                if view=='side':
                    return dict(angle=90-100*x,nose=x)
                return dict(lean=1+x,slouch=1-x,head_tilt=x*40,shoulder_tilt=x*40)
            obj.straight = [row((i-19.5)*.0004) for i in range(40)]
            obj.baseline = ref.average(obj.straight)
            gap = {'separated':.18,'overlap':.002,'insufficient':.2,'minimum step':.04}[mode]
            for j,key in enumerate(obj.data):
                n = 29 if mode=='insufficient' and not j else 30
                obj.data[key] = [row(gap+(i-14.5)*.0001+(j*.05 if view=='side' else 0))
                                 for i in range(n)]
            ref.open.reset_mock()
            obj.save_and_report()
            profile = json.loads(''.join(c.args[0] for c in ref.open().write.call_args_list))
            del profile['created']
            return dict(view=view,mode=mode,straight=obj.straight,data=obj.data,expected=profile)
        item = fit(a4)
        assert item == fit(a5)
        profiles.append(item)

DATE='2000-01-02 03:04'

class FixedTime(datetime.datetime):
    @classmethod
    def now(cls):
        return cls(2000,1,2,3,4)

class Capture(io.StringIO):
    def __exit__(self,*args):
        pass

def capture(test,*args):
    """Run the original report, intercept both CSVs and numeric locals."""
    files={}
    env=test.result.__globals__
    env.update(open=lambda path,*a,**kw:files.setdefault(path,Capture()),
               datetime=SimpleNamespace(datetime=FixedTime),
               os=SimpleNamespace(path=SimpleNamespace(exists=lambda p:False)))
    values={}
    def record(frame,event,arg):
        if event=='return' and frame.f_code is test.result.__code__:
            values.update(frame.f_locals)
    sys.setprofile(record)
    try:
        test.result(*args)
    finally:
        sys.setprofile(None)
    return values,[f.getvalue() for f in files.values()]

def posture_case(view,empty=False):
    cfg=a5.VIEW_CFG[view]
    test=a5.PostureTest('Demo, "A"',cfg['default'],False,view)
    # Replay the swaps required to produce Python's seeded, independent rounds.
    swaps=[]
    for r in range(2):
        order=cfg['states'][:]
        for i in range(len(order)-1,0,-1):
            j=order.index(test.trials[r*len(order)+i])
            swaps.append((j+.5)/(i+1))
            order[i],order[j]=order[j],order[i]
    wait=a5.lead(view,a5.READY_SEC)
    prep=a5.lead(view,a5.P_GET_READY)
    side=view=='side'
    neutral='s' if side else 'u'
    events=[[0,None],[wait,None],[wait+4,None],[2*wait+4,None]]
    t=2*wait+4
    events.extend([[t+i/5,neutral] for i in range(1,21)])
    t+=4
    for i,trial in enumerate(test.trials):
        bad='forward' if side else 'both'
        if side:
            # The front cue time must still be preparation in side view.
            events.append([t+3,None if empty else bad])
        events.extend([[t+dt,None if empty else pid] for dt,pid in [
            (prep-.1,neutral),(prep,neutral),(prep+.2,None),(prep+1,bad),
            (prep+5.99,bad),(prep+6,None)]])
        t+=prep+6
    trace=[]
    for now,pid in events:
        m=None
        if pid:
            points=lm(poses[pid])
            m=a5.side_metrics(points,W,H)[0] if side else a5.get_metrics(points,W,H)
        info=test.process(m,None,now)
        trace.append(['DONE' if info['done'] else test.phase,test.ti,info['beep'],len(test.rows),test.lost])
    values,files=capture(test)
    shares=[]
    for name,_,_ in cfg['states']:
        rows=[r['issues'] for r in test.rows if r['state']==name]
        shares.append([name,len(rows),a5.pct(rows.count([]),len(rows))]+
                      [a5.pct(sum(label in row for row in rows),len(rows)) for label in cfg['labels']])
    result={k:values[k] for k in ['tp','fp','tn','fn','f1','far']}
    result.update(labels=cfg['labels'],shares=shares,frames=len(test.rows),lost=test.lost,
                  accuracy=values['acc'],precision=values['prec'],recall=values['rec'],
                  frameCsv=files[0],summaryCsv=files[1])
    return dict(view=view,prep=prep,subject=test.subject,events=events,swaps=swaps,
                trials=test.trials,trace=trace,result=result)

def eye_case(manual,quiet=False):
    test=a5.EyeTest()
    events=[[0,None],[3,None],[7,None],[10,None]]+[[10+i/4,.3] for i in range(1,17)]
    # Include hits exactly at both ends, duplicate hits, and out-of-window events.
    for start,length,blinks in [(14,33,[1,2,2.5,7,10.01,29]),(47,20,[2]),(67,30,[2,6])]:
        points={length:.3}
        if start==14:
            for p in test.prompt_times:
                for dt in [0,.6,.601]:
                    points[p+dt]=.3
        if not quiet:
            for end in blinks:
                points.update({end-.1:.1,end-.05:.1,end:.3})
        events.extend([[start+t,v] for t,v in sorted(points.items())])
    trace=[]
    for now,x in events:
        info=test.process(None,x,now)
        trace.append(['DONE' if info['done'] else test.phase,bool(info['overlay'])])
    values,files=capture(test,manual)
    result={k:values[k] for k in ['detected','extras','precision','recall']}
    result.update(open=test.open_ear,manual=manual,natural=len(test.ev_natural),
                  stare=len(test.ev_stare),minEAR=test.min_ear_stare,eyeCsv=files[0])
    return dict(events=events,trace=trace,manual=manual,result=result)

fixture = dict(w=W,h=H,poses=poses,faces=faces,runs=runs,blink=blink,profiles=profiles,
               date=DATE,postureTests=[posture_case('front'),posture_case('side'),
                   posture_case('side',empty=True),posture_case('front',empty=True)],
               eyeTests=[eye_case(3),eye_case(-1,True)])
out = Path(__file__).with_name('golden.json')
out.write_text(json.dumps(fixture,allow_nan=False,separators=(',',':')),encoding='utf-8')
print(len(runs),'monitor sequences,',len(blink),'blink frames,',len(profiles),'profile cases')

