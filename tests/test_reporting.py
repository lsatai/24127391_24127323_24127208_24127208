import json
import pytest
from experiments.report import export


def result(seed,error,**overrides):
    cfg=dict(phase='final',group='table9',arm='dropout_maxnorm',seed=seed,epochs=70)
    cfg.update(overrides)
    return dict(config=cfg,results=dict(status='complete',test_accessed=True,test=dict(error_pct=error)),
                history=[],fingerprint=f'seed{seed}')


def test_report_sample_sd_relative_error_and_missing_results(tmp_path):
    (tmp_path/'results').mkdir()
    for seed,error in [(1,1.),(2,1.2)]:
        (tmp_path/'results'/f'{seed}.json').write_text(json.dumps(result(seed,error)))
    rows=export(tmp_path)
    assert rows[0]['mean_error_pct']==pytest.approx(1.1)
    assert rows[0]['std_error_pct']==pytest.approx(.2/2**.5)
    assert rows[0]['absolute_deviation_pp']==pytest.approx(.05)
    assert rows[0]['relative_deviation_pct']==pytest.approx(100*.05/1.05)
    assert rows[0]['n']==2
    assert json.loads((tmp_path/'results/exports/mnist_gates.json').read_text())['table9']['status']=='pending'
    assert (tmp_path/'results/exports/mnist_comparison.png').exists()
    empty=tmp_path/'empty'
    assert export(empty)==[]
    assert 'No final runs' in (empty/'results/exports/mnist_comparison.md').read_text()


def test_report_rejects_mixed_recipes(tmp_path):
    (tmp_path/'results').mkdir()
    for seed,epochs in [(1,70),(2,20)]:
        (tmp_path/'results'/f'{seed}.json').write_text(json.dumps(result(seed,1.,epochs=epochs)))
    with pytest.raises(ValueError,match='different final recipes'):
        export(tmp_path)
