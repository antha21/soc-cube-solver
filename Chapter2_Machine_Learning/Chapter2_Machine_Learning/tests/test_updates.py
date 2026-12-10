import copy, tempfile, unittest, random, warnings
from pathlib import Path
import numpy as np
import torch
from deepcube.model import DeepCubeSOCNet, load_checkpoint, save_checkpoint, restore_training_state
from deepcube.adi_train import train
from deepcube.mcts_solver import DeepCubeMCTS
from deepcube.soc_env import SOCCube
from deepcube.geometry import replay
from deepcube.benchmark import make_cases

class Updates(unittest.TestCase):
    def test_resume_trajectory(self):
        with tempfile.TemporaryDirectory() as td:
            a,b=[str(Path(td)/n) for n in ('a.pt','b.pt')]
            opts=dict(iterations=4,num_walks=2,start_k=1,max_k=2,seed=41,
                net_kwargs=dict(hidden1=16,hidden2=8,head_dim=4),device='cpu',
                log_every=99,save_every=1,tf32=False)
            train(save_path=a,resume=False,**opts)
            train(save_path=b,resume=False,stop_after=2,**opts)
            train(save_path=b,resume=True,**opts)
            x=torch.load(a,weights_only=True);y=torch.load(b,weights_only=True)
            for group in ['model','target_model']:
                for k,v in x[group].items():self.assertTrue(torch.equal(v,y[group][k]),(group,k))
            self.assertEqual(x['iteration'],y['iteration'])
            for i,st in x['optimizer']['state'].items():
                for key,v in st.items():self.assertTrue(torch.equal(v,y['optimizer']['state'][i][key]))
    def test_rng_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'s.pt';rng=np.random.default_rng(9)
            model=DeepCubeSOCNet(hidden1=8,hidden2=4,head_dim=4);target=copy.deepcopy(model)
            opt=torch.optim.Adam(model.parameters())
            save_checkpoint(path,model,target,optimizer=opt,rng=rng)
            expected=(rng.random(8),np.random.random(8),torch.rand(8),random.random())
            model2,meta=load_checkpoint(path,'cpu');target2=copy.deepcopy(model2);opt2=torch.optim.Adam(model2.parameters())
            self.assertTrue(restore_training_state(meta,target2,opt2,rng))
            actual=(rng.random(8),np.random.random(8),torch.rand(8),random.random())
            for a,b in zip(expected,actual):self.assertTrue(np.array_equal(a,b))
    def test_budgets(self):
        model=DeepCubeSOCNet(hidden1=8,hidden2=4,head_dim=4)
        solver=DeepCubeMCTS(model,'cpu',verbose=False,beam_width=4)
        c=SOCCube().apply_moves(['R','U','F','L'])
        self.assertIsNone(solver.solve(c,max_evaluations=1));self.assertEqual(solver.last_reason,'evaluation_budget')
        self.assertLessEqual(solver.evaluated_states,1)
        self.assertIsNone(solver.solve(c,seconds=1e-12));self.assertEqual(solver.last_reason,'time_budget')
        self.assertEqual(solver.beam_depth,28)
    def test_geometry(self):
        self.assertTrue(replay(['U','R'],["R'","U'"])['passed'])
        self.assertFalse(replay(['U'],[])['passed'])
        witness=['U','R']*105
        r=replay(witness,[]);self.assertTrue(r['stickers_solved']);self.assertEqual(r['u_center'],1)
    def test_cases(self):
        cases=make_cases('data/cases.json',3,42)
        self.assertEqual(len(cases),53)
        self.assertEqual(cases,make_cases('data/cases.json',3,42))
        self.assertEqual([c['k'] for c in cases[:35]],[k for k in (4,8,12,14,16,18,20) for _ in range(5)])
if __name__=='__main__':
    torch.set_num_threads(1);unittest.main()
