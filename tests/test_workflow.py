import json
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset
from dropout_lab import mnist_data
from dropout_lab.mnist_data import split_indices, test_loader as get_test_loader
from dropout_lab.train import fit, fingerprint
from dropout_lab.tune import tune, final_runs, ARMS
from experiments.run import compute_fingerprint


BASE=dict(dataset='mnist',model='mlp',architecture=[4,8,2],seed=3,epochs=3,
          phase='tune',learning_rate=.1,dropout=True,dropout_p_input=.8,
          dropout_p_hidden=.5,batch_size=4,num_threads=2)


def tiny_loaders(config,root,generator):
    data=TensorDataset(torch.arange(64,dtype=torch.float32).reshape(16,4)/64,
                       torch.arange(16)%2)
    return (DataLoader(data,batch_size=4,shuffle=True,generator=generator),
            DataLoader(data,batch_size=4),{'test_accessed':False})


def test_resume_is_exact_and_idempotent(tmp_path,monkeypatch):
    import dropout_lab.train as training
    monkeypatch.setattr(training,'training_loaders',tiny_loaders)
    monkeypatch.setattr(training,'test_loader',lambda *a: pytest.fail('test leak'))
    whole=fit(BASE,tmp_path/'whole')
    fit(BASE,tmp_path/'resume',stop_after=1)
    resumed=fit(BASE,tmp_path/'resume')
    a=torch.load(whole['checkpoint'],weights_only=False)
    b=torch.load(resumed['checkpoint'],weights_only=False)
    assert all(torch.equal(a['model'][k],b['model'][k]) for k in a['model'])
    assert whole['results']['validation']==resumed['results']['validation']
    assert len(resumed['history'])==3
    assert fit(BASE,tmp_path/'resume')==resumed
    assert not resumed['results']['test_accessed']


def test_final_test_only_once_and_all_train(tmp_path,monkeypatch):
    import dropout_lab.train as training
    calls=[]
    monkeypatch.setattr(training,'training_loaders',tiny_loaders)
    def test(config,root):
        calls.append(config['phase'])
        return tiny_loaders(config,root,None)[1]
    monkeypatch.setattr(training,'test_loader',test)
    cfg=dict(BASE,phase='final')
    fit(cfg,tmp_path); fit(cfg,tmp_path)
    assert calls==['final']
    with pytest.raises(ValueError):
        fit(dict(cfg,train_size=10),tmp_path)
    with pytest.raises(ValueError):
        get_test_loader(BASE,tmp_path)


def test_interrupted_force_does_not_reuse_stale_completion(tmp_path,monkeypatch):
    import dropout_lab.train as training
    monkeypatch.setattr(training,'training_loaders',tiny_loaders)
    fit(BASE,tmp_path)
    result_file=tmp_path/'results'/f'{fingerprint(BASE)}.json'
    assert result_file.exists()
    fit(BASE,tmp_path,force=True,stop_after=1)
    assert not result_file.exists()
    saved=torch.load(tmp_path/'checkpoints'/f'{fingerprint(BASE)}.pt',weights_only=False)
    assert saved['epoch']==1
    assert len(fit(BASE,tmp_path)['history'])==3


def test_saved_split_overlap_and_balance(tmp_path):
    labels=np.tile(np.arange(10),6000)
    train,val,audit=split_indices(labels,tmp_path)
    assert len(train)==50000 and len(val)==10000
    assert not np.intersect1d(train,val).size
    assert max(abs(np.array(audit['val_class_counts'])-1000)) < 100
    t,v,_=split_indices(labels,tmp_path)
    assert np.array_equal(train,t) and np.array_equal(val,v)
    np.savez(audit['path'],train=train,val=train[:10000])
    with pytest.raises(ValueError):
        split_indices(labels,tmp_path)


def test_training_adapter_never_instantiates_test(tmp_path,monkeypatch):
    calls=[]
    class FakeMNIST:
        def __len__(self):
            return len(self.targets)

        def __init__(self,root,train,download):
            calls.append(train)
            assert train
            self.data=torch.zeros(60000,28,28,dtype=torch.uint8)
            self.targets=torch.arange(60000)%10
    monkeypatch.setattr(mnist_data,'MNIST',FakeMNIST)
    for phase,n in [('tune',50000),('final',60000)]:
        tr,val,audit=mnist_data.training_loaders(dict(BASE,phase=phase),tmp_path,torch.Generator())
        assert len(tr.dataset)==n
        assert (val is None)==(phase=='final')
    assert calls==[True,True]


def test_equal_budget_selection_uses_validation(tmp_path,monkeypatch):
    import dropout_lab.tune as tuning
    calls=[]
    def fake_fit(cfg,root,run_id=None):
        assert cfg['phase']=='tune'
        calls.append(cfg)
        return {'results':{'validation':{'error_pct':cfg['learning_rate']}}}
    monkeypatch.setattr(tuning,'fit',fake_fit)
    selection=tune(BASE,tmp_path,trials=3,epochs=2)
    assert len(calls)==15
    assert all(sum(c['arm']==arm for c in calls)==3 for arm in ARMS)
    records=json.loads((tmp_path/'results/mnist_tuning_trials.json').read_text())
    assert all(not r['test_accessed'] for r in records)
    for arm,w in selection['winners'].items():
        assert w['validation_error_pct']==min(c['learning_rate'] for c in calls if c['arm']==arm)


def test_final_seed_grid(tmp_path,monkeypatch):
    import dropout_lab.tune as tuning
    calls=[]
    monkeypatch.setattr(tuning,'fit',lambda cfg,root: calls.append(cfg))
    selection={'winners':{arm:{'config':dict(BASE,arm=arm,train_size=100),'run_id':'trial'} for arm in ARMS}}
    final_runs(selection,tmp_path)
    assert len(calls)==25
    assert all(c['phase']=='final' and 'train_size' not in c for c in calls)
    assert all({c['seed'] for c in calls if c['arm']==a}==set(range(1,6)) for a in ARMS)


def test_fingerprint_semantics():
    assert compute_fingerprint('seed: 1\nepochs: 2')==compute_fingerprint('#comment\nepochs: 2\nseed: 1')
    assert fingerprint(dict(BASE,seed=1))!=fingerprint(dict(BASE,seed=2))
