import io, pickle, sys, numpy as np
from concurrent.futures import ThreadPoolExecutor
from remotezip import RemoteZip
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import c2k19_replay as R
import os
DATA = os.environ.get("CUT_IN_DATA", os.path.expanduser("~/cut_in_data"))
NEED={'processed_log__CAN__radar__t':'processed_log/CAN/radar/t','processed_log__CAN__radar__value':'processed_log/CAN/radar/value',
      'processed_log__CAN__speed__t':'processed_log/CAN/speed/t','processed_log__CAN__speed__value':'processed_log/CAN/speed/value',
      'processed_log__CAN__steering_angle__t':'processed_log/CAN/steering_angle/t','processed_log__CAN__steering_angle__value':'processed_log/CAN/steering_angle/value',
      'processed_log__IMU__gyro__t':'processed_log/IMU/gyro/t','processed_log__IMU__gyro__value':'processed_log/IMU/gyro/value',
      'processed_log__CAN__raw_can__address':'processed_log/CAN/raw_can/address','processed_log__CAN__raw_can__src':'processed_log/CAN/raw_can/src',
      'processed_log__CAN__raw_can__t':'processed_log/CAN/raw_can/t','processed_log__CAN__raw_can__data':'processed_log/CAN/raw_can/data'}
def fetch_chunk(chunk, max_segs):
  url=f"https://huggingface.co/datasets/commaai/comma2k19/resolve/main/raw_data/{chunk}.zip"
  with RemoteZip(url) as z:
    names=set(z.namelist())
    segs=sorted({'/'.join(n.split('/')[:3]) for n in names if n.count('/')>=3})[:max_segs]
  def one(seg):
    try:
      with RemoteZip(url) as z:
        log={}
        for k,rel in NEED.items():
          arr=np.load(io.BytesIO(z.read(f"{seg}/{rel}")), allow_pickle=True)
          log[k]=list(arr) if k.endswith('raw_can__data') else arr
        return R.load_segment(seg, log)
    except Exception as e:
      print('fail',seg,e); return None
  with ThreadPoolExecutor(6) as ex:
    out=[s for s in ex.map(one, segs) if s is not None]
  return out
if __name__=='__main__':
  segs=fetch_chunk(sys.argv[1], int(sys.argv[2]))
  pickle.dump(segs, open(f'{DATA}/holdout/{sys.argv[1]}.pkl','wb'))
  print(sys.argv[1], len(segs), 'segments')
