"""Small real-data integration check; NOT a paper reproduction or final test run."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dropout_lab.tune import tune
from dropout_lab.train import atomic_json
from experiments.supplementary import run
from experiments.report import export


def main():
    root = Path(__file__).resolve().parents[1]
    # Share downloaded raw data without copying it; all results stay in verification/.
    out = root/'verification'
    (out/'data').mkdir(parents=True,exist_ok=True)
    import shutil
    shutil.copytree(root/'data'/'MNIST',out/'data'/'MNIST',dirs_exist_ok=True)
    base=dict(dataset='mnist',model='mlp',architecture=[784,64,32,10],
              activation='relu',seed=1,epochs=2,batch_size=128,init_std=.05,
              train_size=1000,learning_rate=.1,lr_schedule='decay',
              momentum=.95,momentum_start=.5,momentum_ramp_epochs=10,
              num_threads=4,download=False)
    base['verification_only']=True
    selection=tune(base,out,trials=2,epochs=2)
    cfg=selection['winners']['dropout_maxnorm']['config']
    rows=run(cfg,out,seeds=(1,2),epochs=2,probabilities=(.4,.8,1.),
             sizes=(100,500,1000),mc_samples=(1,5,50))
    export(out)
    audit={'purpose':'integration smoke only, not paper conclusions',
           'architecture':base['architecture'],'training_subset':1000,
           'trials_per_arm':2,'supplementary_seeds':[1,2],
           'supplementary_rows':len(rows),'test_accessed':False,
           'all_five_arms_selected':len(selection['winners'])==5}
    atomic_json(out/'results'/'workflow_verification.json',audit)
    print(audit)


if __name__=='__main__':
    main()
