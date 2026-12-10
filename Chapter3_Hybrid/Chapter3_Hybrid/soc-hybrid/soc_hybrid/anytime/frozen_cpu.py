"""CPU reference for the single pinned checkpoint. Tensor order/shapes are fixed by its digest."""
import time
import zipfile
import numpy as np
from exact import CHECKPOINT, digest

class FrozenCPU:
    def __init__(self,path):
        if digest(path)!=CHECKPOINT:raise ValueError('unknown checkpoint layout')
        self.evaluated_states=0
        self.layers=[]
        shapes=[(4096,484),(2048,4096),(512,2048),(18,512),(512,2048),(1,512)]
        with zipfile.ZipFile(path) as z:
            for i,(out,n) in enumerate(shapes):
                get=lambda j:np.frombuffer(z.read(f'deepcube_soc_checkpoint/data/{j}'),dtype='<f4')
                self.layers.append((get(2*i).reshape(out,n).T,get(2*i+1).reshape(out)))
    def evaluate(self,idx,deadline):
        values=[];policies=[]
        def elu(x):
            return np.maximum(x,0)+np.expm1(np.minimum(x,0))
        def fc(x,i):
            w,b=self.layers[i];return x@w+b
        for start in range(0,len(idx),256):
            if time.perf_counter()>=deadline:raise TimeoutError
            inds=idx[start:start+256];self.evaluated_states+=len(inds)
            w,b=self.layers[0];x=elu(w[inds].sum(axis=1)+b)
            x=elu(fc(x,1));p=fc(elu(fc(x,2)),3);p-=p.max(axis=1,keepdims=True)
            policies.append(p-np.log(np.exp(p).sum(axis=1,keepdims=True)))
            values.append(fc(elu(fc(x,4)),5).ravel())
        if time.perf_counter()>=deadline:raise TimeoutError
        return np.concatenate(values),np.concatenate(policies)
