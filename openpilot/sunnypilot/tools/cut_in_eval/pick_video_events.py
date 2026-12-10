import pickle,sys,json,numpy as np,random
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import c2k19_replay as R
import os
DATA = os.environ.get("CUT_IN_DATA", os.path.expanduser("~/cut_in_data"))
sys.modules['__main__'].Segment=R.Segment
segs=pickle.load(open(f'{DATA}/holdout/Chunk_6.pkl','rb'))
events=[];controls=[]
for seg in segs:
  gts=R.ground_truth(seg); gt_ids={g[0] for g in gts}
  for tid,t_out,t_cross,t_in in gts:
    i=int(round((t_cross-seg.t[0])/R.DT)); io=int(round((t_out-seg.t[0])/R.DT))
    f=[x for x in seg.frames[i] if x[0]==tid]; fo=[x for x in seg.frames[io] if x[0]==tid]
    if f and fo and 8<=f[0][1]<=40 and t_cross-seg.t[0]>3.5 and seg.v_ego[i]>5:
      events.append(dict(seg=seg.name,tid=tid,t_end=float(t_cross),d=float(f[0][1]),side=int(np.sign(fo[0][2]))))
  # controls: adjacent-lane cars steady for >=3 s at 8-40 m, never a GT cut-in
  hist={}
  for i,fr in enumerate(seg.frames):
    for tid,d,y,vr in fr:
      if tid in gt_ids: continue
      ok=8<=d<=40 and 2.2<=abs(y)<=3.6 and seg.v_ego[i]>5
      h=hist.setdefault(tid,[None,0])
      if ok:
        h[1]+=1
        if h[1]==int(3.0/R.DT) and seg.t[i]-seg.t[0]>3.5: controls.append(dict(seg=seg.name,tid=tid,t_end=float(seg.t[i]),d=float(d),side=int(np.sign(y))))
      else: h[1]=0
random.seed(0)
events=sorted(events,key=lambda e:e['seg']); controls=random.sample(controls,min(len(controls),len(events)*2))
print(len(events),'cut-in windows,',len(controls),'control windows,', len({e['seg'] for e in events+controls}),'segments')
json.dump(dict(events=events,controls=controls),open('video_windows.json','w'))
