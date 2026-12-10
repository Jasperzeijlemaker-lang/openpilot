import json, pickle, sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import c2k19_replay as R
sys.modules['__main__'].Segment=R.Segment
KEYS=('hours','gt_cut_ins','gt_within_55m','recall_within_55m','median_lead_vs_fully_in_s','median_lead_vs_line_cross_s','partial_intrusions_reacted','false_lift_per_hour','false_braking_per_hour','false_hard_braking_per_hour')
for path in sys.argv[1:]:
  segs=pickle.load(open(path,'rb'))
  r=R.evaluate(segs, verbose=True)
  print(path.split('/')[-1], json.dumps({k:(float(r[k]) if r[k] is not None else None) for k in KEYS}))
  if '--worst' in sys.argv[-1:]: pass
  print(' worst false:', r['false_examples'][:5])
