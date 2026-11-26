"""Professor TLN inference and original steering/speed postprocessing."""
import time
import numpy as np
import tensorflow as tf
from paths import TLN_MODEL

BASE=TLN_MODEL


def preprocess(scan):
    scan=np.asarray(scan,dtype=np.float32)
    if len(scan)==1080:
        scan=np.append(scan,scan[-1])
    return np.clip(np.nan_to_num(scan,nan=10.,posinf=10.,neginf=0.),0.,10.)[::2,None]


class Policy:
    def __init__(self,path,kind):
        self.model=tf.keras.models.load_model(path,compile=False,safe_mode=False)
        self.call=tf.function(lambda x:self.model(x,training=False),input_signature=[tf.TensorSpec([1,541,1],tf.float32)])
        self.call(tf.zeros([1,541,1]));self.kind=kind;self.ema=0.

    def command(self,scan):
        start=time.perf_counter()
        raw=self.call(preprocess(scan)[None]).numpy()[0]
        latency=(time.perf_counter()-start)*1000
        steering_raw=float(raw[0]) if not self.kind.startswith('learned') else float(raw[0])*.36
        alpha=1. if self.kind=='learned_direct' else .7
        self.ema=(1-alpha)*self.ema+alpha*steering_raw
        steering=float(np.clip(self.ema,-.36,.36))
        if self.kind.startswith('learned'):
            cap=2. if self.kind=='learned_cap2' else 3.5
            speed=float(np.clip((float(raw[1])+1)*3.25,0,cap))
        else:
            value=(float(raw[1])+1)*1.75+3
            speed=float(np.clip(value*(1-.65*min(abs(self.ema)/.36,1)),3,6.5))
            if self.kind=='cap2':speed=min(speed,2.)
            if self.kind=='cap35':speed=min(speed,3.5)
        return steering,speed,latency
