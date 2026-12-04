"""Export measured results, sample SD, paper deviations and original figures."""
import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path
import statistics
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dropout_lab.train import atomic_json

PAPER = {'table9': {'l2':1.62, 'maxnorm':1.35, 'dropout_l2':1.25, 'dropout_maxnorm':1.05},
         'table10': {'dropout_maxnorm':1.08},
         'table4': {'none': 15.60, 'dropout_fc': 14.32, 'dropout_all': 12.61}}


def export(root):
    root = Path(root)
    out = root/'results'/'exports'
    out.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    completed = []
    for path in (root/'results').glob('*.json'):
        doc = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(doc,dict) or doc.get('results',{}).get('status') != 'complete':
            continue
        cfg, result = doc['config'], doc['results']
        completed.append(doc)
        if cfg.get('phase') == 'final' and result.get('test_accessed'):
            groups[(cfg.get('group','table9'),cfg['arm'])].append(doc)
    rows = []
    for (group,arm), docs in sorted(groups.items()):
        configs = [{k:v for k,v in d['config'].items() if k != 'seed'} for d in docs]
        if any(c != configs[0] for c in configs[1:]):
            raise ValueError(f'Cannot pool different final recipes for {group}/{arm}')
        if len({d['config']['seed'] for d in docs}) != len(docs):
            raise ValueError(f'Duplicate final seed in {group}/{arm}')
        values = [d['results']['test']['error_pct'] for d in docs]
        mean = statistics.mean(values)
        paper = PAPER.get(group,{}).get(arm)
        rows.append(dict(group=group,arm=arm,n=len(values),
                         seeds=','.join(str(d['config']['seed']) for d in docs),
                         mean_error_pct=mean, std_error_pct=statistics.stdev(values) if len(values)>1 else None,
                         paper_error_pct=paper, absolute_deviation_pp=mean-paper if paper else None,
                         relative_deviation_pct=100*(mean-paper)/paper if paper else None,
                         run_ids=','.join(d['fingerprint'] for d in docs)))
    fields = ['group','arm','n','seeds','mean_error_pct','std_error_pct','paper_error_pct',
              'absolute_deviation_pp','relative_deviation_pct','run_ids']
    with (out/'mnist_comparison.csv').open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    text = ['# Measured MNIST comparison','',
            'No final runs available yet.' if not rows else 'SD is the sample SD (undefined for n=1).', '',
            '| Group | Arm | n | Ours error % | Paper error % | Delta pp | Relative delta % |',
            '|---|---|---:|---:|---:|---:|---:|']
    def fmt(value):
        return 'N/A' if value is None else f'{value:.3f}'
    for row in rows:
        text.append(f"| {row['group']} | {row['arm']} | {row['n']} | "
                    f"{fmt(row['mean_error_pct'])} +/- {fmt(row['std_error_pct'])} | "
                    f"{fmt(row['paper_error_pct'])} | {fmt(row['absolute_deviation_pp'])} | "
                    f"{fmt(row['relative_deviation_pct'])} |")
    mnist_rows = [r for r in rows if r['group'] in {'table9', 'table10'}]
    cifar_rows = [r for r in rows if r['group'] == 'table4']

    # 1. MNIST Comparison Export
    mnist_text = ['# Measured MNIST comparison', '',
                  'No final runs available yet.' if not mnist_rows else 'SD is the sample SD (undefined for n=1).', '',
                  '| Group | Arm | n | Ours error % | Paper error % | Delta pp | Relative delta % |',
                  '|---|---|---:|---:|---:|---:|---:|']
    for row in mnist_rows:
        mnist_text.append(f"| {row['group']} | {row['arm']} | {row['n']} | "
                          f"{fmt(row['mean_error_pct'])} +/- {fmt(row['std_error_pct'])} | "
                          f"{fmt(row['paper_error_pct'])} | {fmt(row['absolute_deviation_pp'])} | "
                          f"{fmt(row['relative_deviation_pct'])} |")
    (out/'mnist_comparison.md').write_text('\n'.join(mnist_text)+'\n', encoding='utf-8')
    atomic_json(out/'mnist_comparison.json', mnist_rows)

    by_arm = {r['arm']: r for r in mnist_rows if r['group'] == 'table9'}
    required = {'none', 'l2', 'maxnorm', 'dropout_l2', 'dropout_maxnorm'}
    ready = required <= by_arm.keys() and all(by_arm[a]['n'] >= 5 for a in required)
    gate = {'table9': {'status': 'pending', 'required_seeds_per_arm': 5,
                       'available_arms': sorted(by_arm), 'tolerance_pp': .3}}
    if ready:
        ordering = all(by_arm[a]['mean_error_pct'] > by_arm[b]['mean_error_pct'] for a, b in
                       [('none', 'maxnorm'), ('l2', 'maxnorm'), ('maxnorm', 'dropout_l2'), ('dropout_l2', 'dropout_maxnorm')])
        tolerance = all(abs(by_arm[a]['absolute_deviation_pp']) <= .3 for a in PAPER['table9'])
        gate['table9'].update(status='pass' if ordering and tolerance else 'fail',
                              ordering_pass=ordering, tolerance_pass=tolerance)
    atomic_json(out/'mnist_gates.json', gate)

    # 2. CIFAR Comparison Export
    cifar_text = ['# Measured CIFAR-10 comparison (Table 4)', '',
                  'No final runs available yet.' if not cifar_rows else 'SD is the sample SD (undefined for n=1).', '',
                  '| Group | Arm | n | Ours error % | Paper error % | Delta pp | Relative delta % |',
                  '|---|---|---:|---:|---:|---:|---:|']
    for row in cifar_rows:
        cifar_text.append(f"| {row['group']} | {row['arm']} | {row['n']} | "
                          f"{fmt(row['mean_error_pct'])} +/- {fmt(row['std_error_pct'])} | "
                          f"{fmt(row['paper_error_pct'])} | {fmt(row['absolute_deviation_pp'])} | "
                          f"{fmt(row['relative_deviation_pct'])} |")
    (out/'cifar_comparison.md').write_text('\n'.join(cifar_text)+'\n', encoding='utf-8')
    atomic_json(out/'cifar_comparison.json', cifar_rows)
    with (out/'cifar_comparison.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(cifar_rows)

    cifar_by_arm = {r['arm']: r for r in cifar_rows}
    cifar_required = {'none', 'dropout_fc', 'dropout_all'}
    cifar_ready = cifar_required <= cifar_by_arm.keys() and all(cifar_by_arm[a]['n'] >= 3 for a in cifar_required)
    c_gate = {'table4': {'status': 'pending', 'required_seeds_per_arm': 3,
                         'available_arms': sorted(cifar_by_arm), 'tolerance_pp': 2.0}}
    if cifar_ready:
        ordering = (cifar_by_arm['none']['mean_error_pct'] > cifar_by_arm['dropout_fc']['mean_error_pct'] >
                    cifar_by_arm['dropout_all']['mean_error_pct'])
        margin = (cifar_by_arm['none']['mean_error_pct'] - cifar_by_arm['dropout_all']['mean_error_pct']) >= 1.5
        tolerance = all(abs(cifar_by_arm[a]['absolute_deviation_pp']) <= 2.0 for a in PAPER['table4'])
        c_gate['table4'].update(status='pass' if ordering and margin and tolerance else 'fail',
                                ordering_pass=ordering, margin_pass=margin, tolerance_pass=tolerance)
    atomic_json(out/'cifar_gates.json', c_gate)
    os.environ.setdefault('MPLCONFIGDIR',str(out/'_mplconfig'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    suffix = '\nIntegration verification only' if any(d['config'].get('verification_only') for d in completed) else ''
    # 3. Learning Curves Export (Plots the selected validation winners)
    sel_path = root / 'results' / 'mnist_selection.json'
    if sel_path.exists():
        sel = json.loads(sel_path.read_text(encoding='utf-8'))
        winners = sel.get('winners', {})
        fig, ax = plt.subplots(figsize=(9, 5))
        for arm in ['none', 'l2', 'maxnorm', 'dropout_l2', 'dropout_maxnorm']:
            if arm in winners:
                run_id = winners[arm]['run_id']
                run_file = root / 'results' / f'{run_id}.json'
                if run_file.exists():
                    doc = json.loads(run_file.read_text(encoding='utf-8'))
                    h = doc.get('history', [])
                    if h and h[0].get('val_acc') is not None:
                        lr = doc['config'].get('learning_rate', 0.1)
                        ax.plot([r['epoch'] for r in h], [100 * (1 - r['val_acc']) for r in h],
                                label=f"{arm} (LR={lr:.3f})")
        ax.set(xlabel='Epoch', ylabel='Validation error (%)',
               title='MNIST: Validation Learning Curves (Selected Winners)' + suffix)
        if ax.lines:
            ax.legend()
            fig.tight_layout()
            fig.savefig(out / 'validation_curves.png', dpi=160)
        plt.close(fig)
    elif completed:
        seen = set()
        fig, ax = plt.subplots(figsize=(9, 5))
        for doc in completed:
            cfg = doc['config']
            if cfg.get('dataset', 'mnist') != 'mnist':
                continue
            key = (cfg['phase'], cfg.get('arm', 'none'))
            if key in seen:
                continue
            seen.add(key)
            h = doc['history']
            if h and h[0]['val_acc'] is not None:
                ax.plot([r['epoch'] for r in h], [100 * (1 - r['val_acc']) for r in h],
                        label='/'.join(key) + f" seed={cfg['seed']}")
        ax.set(xlabel='Epoch', ylabel='Validation error (%)',
               title='Measured validation learning curves' + suffix)
        if ax.lines:
            ax.legend()
            fig.tight_layout()
            fig.savefig(out / 'validation_curves.png', dpi=160)
        plt.close(fig)
    if rows:
        fig, ax = plt.subplots(figsize=(9,4))
        labels = [r['group']+'/'+r['arm'] for r in rows]
        ax.errorbar(range(len(rows)), [r['mean_error_pct'] for r in rows],
                    yerr=[r['std_error_pct'] or 0 for r in rows], fmt='o', label='Ours, mean +/- sample SD')
        for i,r in enumerate(rows):
            if r['paper_error_pct'] is not None:
                ax.scatter(i,r['paper_error_pct'],marker='x',color='black',label='Paper' if i==0 else None)
        ax.set_xticks(range(len(rows)),labels,rotation=25,ha='right')
        ax.set_ylabel('Test classification error (%)')
        ax.legend()
        fig.tight_layout()
        fig.savefig(out/'mnist_comparison.png',dpi=160)
        plt.close(fig)
    if cifar_rows:
        fig, ax = plt.subplots(figsize=(8, 4))
        labels = [r['arm'] for r in cifar_rows]
        ax.errorbar(range(len(cifar_rows)), [r['mean_error_pct'] for r in cifar_rows],
                    yerr=[r['std_error_pct'] or 0 for r in cifar_rows], fmt='o', label='Ours, mean +/- sample SD')
        for i, r in enumerate(cifar_rows):
            if r['paper_error_pct'] is not None:
                ax.scatter(i, r['paper_error_pct'], marker='x', color='black', label='Paper' if i == 0 else None)
        ax.set_xticks(range(len(cifar_rows)), labels)
        ax.set_ylabel('Test classification error (%)')
        ax.set_title('CIFAR-10 ConvNet (Paper Table 4)' + suffix)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / 'cifar_comparison.png', dpi=160)
        plt.close(fig)
    path = root/'results'/'mnist_supplementary.json'
    if path.exists():
        data = json.loads(path.read_text(encoding='utf-8'))
        with (out/'supplementary.csv').open('w',newline='',encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['analysis','value','seed','run_id','test_accessed',
                                                   'train_error_pct','validation_error_pct'])
            writer.writeheader()
            writer.writerows(data)
        for analysis in sorted({d['analysis'] for d in data}):
            buckets = defaultdict(list)
            for row in data:
                if row['analysis'] == analysis:
                    buckets[row['value']].append(row)
            xs = sorted(buckets)
            fig, ax = plt.subplots(figsize=(6,4))
            for key, label in [('validation_error_pct','Validation'),('train_error_pct','Train (dropout off)')]:
                available = [x for x in xs if all(key in r for r in buckets[x])]
                if available:
                    ax.errorbar(available,[statistics.mean(r[key] for r in buckets[x]) for x in available],
                                yerr=[statistics.stdev(r[key] for r in buckets[x]) if len(buckets[x])>1 else 0
                                      for x in available],fmt='o-',label=label)
            ax.set(xlabel=analysis,ylabel='Classification error (%)',title='MNIST: '+analysis+suffix)
            ax.legend()
            fig.tight_layout()
            fig.savefig(out/(analysis+'.png'),dpi=160)
            plt.close(fig)
        # Matched curves put the dataset-size baseline and dropout on one axis.
        fig, ax = plt.subplots(figsize=(7,4))
        for analysis,label in [('size_baseline','No dropout'),('size_dropout','Dropout')]:
            buckets = defaultdict(list)
            for row in data:
                if row['analysis']==analysis:
                    buckets[row['value']].append(row['validation_error_pct'])
            if buckets:
                xs=sorted(buckets)
                ax.errorbar(xs,[statistics.mean(buckets[x]) for x in xs],
                            yerr=[statistics.stdev(buckets[x]) if len(buckets[x])>1 else 0 for x in xs],
                            fmt='o-',label=label)
        if ax.lines:
            ax.set(xlabel='Training examples',ylabel='Validation error (%)',title='MNIST size comparison'+suffix)
            ax.set_xscale('log')
            ax.legend()
            fig.tight_layout()
            fig.savefig(out/'size_comparison.png',dpi=160)
        plt.close(fig)
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root', type=Path, default=Path(__file__).resolve().parents[1])
    export(p.parse_args().output_root)
