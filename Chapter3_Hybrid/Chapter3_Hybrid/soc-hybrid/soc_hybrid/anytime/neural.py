"""Frozen model consumers. All entry points accept only a packed cube state."""
import heapq,itertools,time
import numpy as np
import torch
from deepcube.soc_env import ACTION_NAMES,slot_indices,expand_children,is_solved_batch
from deepcube.mcts_solver import DeepCubeMCTS,SearchBudgetExceeded
from states import decode,verify

class Guide:
    def __init__(self,model,device,chunk):
        self.solver=DeepCubeMCTS(model,device,verbose=False,beam_depth=28,eval_chunk=chunk)
    def beam(self,raw,width,deadline):
        seconds=deadline-time.perf_counter()
        if seconds<=0:return None
        self.solver.beam_width=width
        path=self.solver.solve(decode(raw),beam_only=True,seconds=seconds)
        if path is not None:verify(raw,path)
        return path
    def evaluate_bidir(self,indices,deadline):
        self.solver.deadline=deadline
        try:return self.solver._eval(indices)
        except SearchBudgetExceeded as exc:raise TimeoutError from exc
    def order(self,raw,deadline,levels):
        """Breadth-first prefix numbering agrees with native heap indexing."""
        s=self.solver;s.deadline=deadline
        current=decode(raw).arrays();rows=[]
        try:
            for _ in range(levels):
                _,parent=s._eval(slot_indices(*current))
                children=expand_children(*current)
                current=tuple(a.reshape((-1,)+a.shape[2:]) for a in children)
                values,_=s._eval(slot_indices(*current))
                scores=values.reshape(parent.shape)+0.3*parent
                rows.append(np.argsort(-scores,axis=1,kind='stable').astype(np.uint8).tobytes())
        except SearchBudgetExceeded:pass
        return b''.join(rows)
    def bwas(self,raw,deadline,batch,weight):
        # Batched graph search with reopens. w*g - v is the DeepCubeA
        # path-cost weighting convention. Complete exact byte keys.
        s=self.solver;s.deadline=deadline;s.evaluated_states=0
        if decode(raw).is_solved():return []
        states=[raw];parents=[(-1,-1)];depths=[0];best={raw:0};serial=itertools.count()
        queue=[(0.,next(serial),0)]
        try:
            while queue:
                s._check_budget();chosen=[]
                while queue and len(chosen)<batch:
                    _,_,i=heapq.heappop(queue)
                    if depths[i]==best[states[i]]:chosen.append(i)
                if not chosen:break
                matrix=np.frombuffer(b''.join(states[i] for i in chosen),dtype=np.uint8).reshape(-1,41)
                children=expand_children(matrix[:,:8],matrix[:,8:16],matrix[:,16:28],matrix[:,28:40],matrix[:,40])
                goals=is_solved_batch(*children)
                if goals.any():
                    k,a=np.argwhere(goals)[0];moves=[ACTION_NAMES[int(a)]];idx=chosen[k]
                    while parents[idx][0]>=0:
                        idx,action=parents[idx];moves.append(ACTION_NAMES[action])
                    moves.reverse();verify(raw,moves);return moves
                childmat=np.concatenate([*children[:-1],children[-1][...,None]],axis=2).astype(np.uint8)
                pending=[]
                for k,idx in enumerate(chosen):
                    g=depths[idx]+1
                    for a,child in enumerate(childmat[k]):
                        key=child.tobytes()
                        if best.get(key,10**9)<=g:continue
                        best[key]=g;pending.append(len(states));states.append(key);depths.append(g);parents.append((idx,a))
                if not pending:continue
                m=np.frombuffer(b''.join(states[i] for i in pending),np.uint8).reshape(-1,41)
                v,_=s._eval(slot_indices(m[:,:8],m[:,8:16],m[:,16:28],m[:,28:40],m[:,40].astype(np.int64)))
                for idx,value in zip(pending,v):heapq.heappush(queue,(weight*depths[idx]-float(value),next(serial),idx))
        except SearchBudgetExceeded:pass
        return None
