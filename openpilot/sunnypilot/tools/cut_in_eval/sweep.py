import itertools, json, sys
from multiprocessing import Pool
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[4]))
import evaluate as E
from openpilot.sunnypilot.selfdrive.controls.lib.cut_in import cut_in_predictor as cip
SEGS=E.load(sys.argv[1].split(','))
GRID=json.loads(sys.argv[2])
def run(cfg):
  for k,v in cfg.items(): setattr(cip,k,v)
  r=E.evaluate(SEGS); r.update(cfg); return r
if __name__=='__main__':
  cfgs=[dict(zip(GRID,v)) for v in itertools.product(*GRID.values())]
  with Pool(int(sys.argv[3]) if len(sys.argv)>3 else 1) as p: res=p.map(run,cfgs)
  import pandas as pd; pd.set_option('display.width',250)
  df=pd.DataFrame(res)
  print(df[list(GRID)+['gt_cut_ins','recall','median_lead_vs_fully_in_s','caught_with_blinker','false_lift_per_hour','false_braking_per_hour','false_hard_braking_per_hour']].sort_values('false_lift_per_hour').to_string(index=False))
