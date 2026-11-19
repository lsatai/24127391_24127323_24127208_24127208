import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from dropout_lab.layers import Dropout, max_norm_, mc_dropout
from dropout_lab.eval import evaluate
from dropout_lab.models import MLP
from dropout_lab.train import schedule, train_epoch, set_all_seeds
from experiments.theory_check import check


@pytest.mark.parametrize('p', [0.2,0.5,0.8,1.])
def test_mask_mean_and_zero_gradient(p):
    torch.manual_seed(3)
    layer = Dropout(p)
    x = torch.ones(100000, requires_grad=True)
    out = layer(x)
    assert abs(out.mean().item()-p) < .008
    out.sum().backward()
    assert torch.equal(x.grad, out)


@pytest.mark.parametrize('p',[0.,-1.,1.1,float('nan')])
def test_invalid_probability(p):
    with pytest.raises(ValueError):
        Dropout(p)


@pytest.mark.parametrize('convention',['paper','inverted'])
def test_expected_output_and_deterministic_eval(convention):
    torch.manual_seed(1)
    d = Dropout(.6,convention)
    x = torch.tensor([1.,-2.,4.]).repeat(100000,1)
    mean = d(x).mean(0)
    d.eval()
    assert torch.allclose(mean,d(x[:1])[0],atol=.025)
    assert torch.equal(d(x[:4]),d(x[:4]))


def test_weight_scaling_leaves_bias_and_parameters_unchanged():
    d, linear = Dropout(.4), nn.Linear(3,2)
    d.eval()
    x = torch.randn(4,3)
    weights = linear.weight.detach().clone()
    assert torch.allclose(linear(d(x)), nn.functional.linear(x,.4*linear.weight,linear.bias),atol=1e-7)
    assert torch.equal(weights,linear.weight)


@pytest.mark.parametrize('layer',[nn.Linear(7,3),nn.Conv2d(2,4,3)])
def test_maxnorm_incoming_axes_and_bias(layer):
    with torch.no_grad():
        layer.weight.mul_(100)
    bias = layer.bias.detach().clone()
    max_norm_(layer,2.)
    assert torch.all(layer.weight.flatten(1).norm(dim=1) <= 2.000001)
    assert torch.equal(bias,layer.bias)
    weights = layer.weight.detach().clone()
    max_norm_(layer,2.)
    assert torch.allclose(weights,layer.weight)


def test_maxnorm_after_every_step():
    m = MLP([4,8,2],p_input=1,p_hidden=1)
    loader = DataLoader(TensorDataset(torch.randn(30,4),torch.randint(2,(30,))),batch_size=5)
    opt = torch.optim.SGD(m.parameters(),lr=100.)
    original = opt.step
    # Observe the next step's precondition: last step already projected.
    calls = []
    def step():
        if calls:
            for l in m.modules():
                if isinstance(l,nn.Linear):
                    assert l.weight.norm(dim=1).max() <= .200001
        calls.append(1)
        original()
    opt.step = step
    train_epoch(m,loader,opt,'cpu',.2)
    assert len(calls)==6
    assert all(l.weight.norm(dim=1).max() <= .200001 for l in m.modules() if isinstance(l,nn.Linear))


def test_p1_exact_training_and_rng():
    set_all_seeds(8)
    a = MLP([4,8,2],1,1)
    set_all_seeds(8)
    b = nn.Sequential(nn.Flatten(),nn.Linear(4,8),nn.ReLU(),nn.Linear(8,2))
    with torch.no_grad():
        for u,v in zip(a.parameters(),b.parameters()):
            v.copy_(u)
    data = DataLoader(TensorDataset(torch.randn(20,4),torch.randint(2,(20,))),batch_size=5)
    for model in (a,b):
        opt = torch.optim.SGD(model.parameters(),lr=.3,momentum=.9)
        for _ in range(3):
            train_epoch(model,data,opt,'cpu')
    assert all(torch.equal(u,v) for u,v in zip(a.parameters(),b.parameters()))
    rng = torch.get_rng_state()
    a(torch.ones(1,4))
    assert torch.equal(rng,torch.get_rng_state())


def test_paper_inverted_reparameterization_and_sgd():
    # For each receiving layer W_inverted = p * W_paper, LR_inv=p^2*LR_paper.
    # Under a fixed mask logits and the reparameterized SGD trajectory agree.
    paper = MLP([4,5,2],.8,.5,convention='paper')
    inv = MLP([4,5,2],.8,.5,convention='inverted')
    pp = [m for m in paper.modules() if isinstance(m,nn.Linear)]
    ii = [m for m in inv.modules() if isinstance(m,nn.Linear)]
    groups=[]
    with torch.no_grad():
        for a,b,p in zip(pp,ii,[.8,.5]):
            b.weight.copy_(p*a.weight)
            b.bias.copy_(a.bias)
            groups += [{'params':[b.weight],'lr':.1*p*p},{'params':[b.bias],'lr':.1}]
    op, oi = torch.optim.SGD(paper.parameters(),lr=.1),torch.optim.SGD(groups)
    x,y = torch.randn(12,4),torch.randint(2,(12,))
    for _ in range(4):
        op.zero_grad(); oi.zero_grad()
        torch.manual_seed(2); a=paper(x)
        torch.manual_seed(2); b=inv(x)
        assert torch.allclose(a,b,atol=1e-7)
        nn.functional.cross_entropy(a,y).backward()
        nn.functional.cross_entropy(b,y).backward()
        op.step(); oi.step()
        for u,v,p in zip(pp,ii,[.8,.5]):
            assert torch.allclose(p*u.weight,v.weight,atol=1e-7)
    paper.eval(); inv.eval()
    assert torch.allclose(paper(x),inv(x),atol=1e-7)


def test_mc_restores_flags_even_on_exception():
    model = nn.Sequential(Dropout(.5),nn.BatchNorm1d(4))
    model.train()
    model[0].eval()
    flags=[m.training for m in model.modules()]
    with pytest.raises(RuntimeError):
        with mc_dropout(model):
            assert model[0].training and not model[1].training
            raise RuntimeError('test')
    assert flags==[m.training for m in model.modules()]


@pytest.mark.parametrize('mode',['arithmetic','geometric'])
def test_mc_p1_matches_scaling(mode):
    m = MLP([4,8,2],1,1)
    data = DataLoader(TensorDataset(torch.randn(20,4),torch.randint(2,(20,))),batch_size=5)
    a,b = evaluate(m,data),evaluate(m,data,samples=50,averaging=mode)
    assert abs(a['loss']-b['loss']) < 1e-6
    assert a['accuracy']==b['accuracy']


def test_schedule_and_theory():
    cfg={'learning_rate':1.,'lr_schedule':'decay','lr_decay_epochs':10,
         'momentum_start':.5,'momentum':.95,'momentum_ramp_epochs':10}
    assert schedule(cfg,0)==(1.,.5)
    assert schedule(cfg,10)==(.5,.95)
    assert check()['passed']
