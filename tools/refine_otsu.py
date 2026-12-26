"""Reproducible validation-only Otsu parameter selection and frozen test audit.

Usage: python tools/refine_otsu.py tune|evaluate|verify
Original outputs and neural-network checkpoints are never overwritten.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from smallmedseg.data import read_manifest
from smallmedseg.metrics import binary_metrics
from smallmedseg.otsu_enhanced import SIZE, enhanced_otsu, prepare_image, finish_mask

OUT = ROOT / 'outputs/otsu_revision'
DATASETS = ('monuseg', 'drive', 'busi')
KEYS = ('dice', 'iou', 'precision', 'recall', 'hd95')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def protected_files():
    files = list((ROOT / 'checkpoints').glob('*'))
    for d in DATASETS:
        files += list((ROOT / 'outputs' / d / 'otsu').glob('*'))
        files += [ROOT / f'outputs/{d}/comparison.json', ROOT / f'data/processed/{d}/manifest.csv']
    return {str(p.relative_to(ROOT)): sha(p) for p in files if p.is_file()}


def source_hashes():
    return {p: sha(ROOT / p) for p in ('smallmedseg/otsu_enhanced.py', 'tools/refine_otsu.py')}


def candidates(dataset):
    if dataset == 'monuseg':
        return [dict(feature=f, sigma=s, factor=t, min_size=4)
                for f,s,t in itertools.product(('hematoxylin','blue_excess','gray_dark'), (0,0.7,1.2), (0.8,1.,1.2))]
    if dataset == 'drive':
        return [dict(feature=f, radius=r, clip=c, factor=t, min_size=4)
                for f,r in [('black_tophat',3),('black_tophat',5),('black_tophat',7),('sato',0)]
                for c,t in itertools.product((0.01,0.03),(0.7,1.,1.3))]
    return [dict(feature=f, margin=m, factor=t, min_contrast=c)
            for f in ('global_dark','local_dark')
            for m,t,c in itertools.product((0.04,0.08),(0.65,0.85,1.),(0.0,0.08,0.16))]


def truth_roi(row):
    truth = np.asarray(Image.open(row['mask']).convert('L').resize((SIZE,SIZE), Image.Resampling.NEAREST)) > 0
    roi = np.ones_like(truth)
    if row.get('roi'):
        roi = np.asarray(Image.open(row['roi']).convert('L').resize((SIZE,SIZE), Image.Resampling.NEAREST)) > 0
    return truth & roi, roi


def overlap(pred, target):
    total = int(pred.sum()+target.sum())
    return 2*int((pred & target).sum())/total if total else 1.


def original_mask(dataset, stem):
    directory=ROOT/f'outputs/{dataset}/otsu'
    path=directory/f'{stem}_evaluation.png'
    if not path.exists():
        path=directory/f'{stem}_prediction.png'
    return np.asarray(Image.open(path).convert('L').resize((SIZE,SIZE),Image.Resampling.NEAREST))>0


def tune():
    if (OUT / 'comparison.json').exists():
        raise RuntimeError('Test evaluation already exists: do not retune against observed test results.')
    if not (OUT/'protected_hashes.json').exists():
        write_json(OUT/'protected_hashes.json',protected_files())
    for dataset in DATASETS:
        manifest = ROOT / f'data/processed/{dataset}/manifest.csv'
        rows = read_manifest(manifest,'val')
        grid = candidates(dataset)
        write_json(OUT/dataset/'candidate_grid.json',grid)
        # Only validation images/masks are opened here. No test metrics are used.
        images = [Image.open(r['image']).convert('RGB') for r in rows]
        targets = [truth_roi(r) for r in rows]
        cache = {}; scores = []
        for idx,config in enumerate(grid):
            feature_key = json.dumps({k:v for k,v in config.items() if k not in ('factor','min_size','min_contrast')},sort_keys=True)
            if feature_key not in cache:
                cache[feature_key] = [prepare_image(im,dataset,config) for im in images]
            groups = defaultdict(list); case_scores=[]
            for r,prepared,(truth,roi) in zip(rows,cache[feature_key],targets):
                pred = finish_mask(*prepared,dataset,config) & roi
                score = overlap(pred,truth)
                groups[r['case_id']].append(score)
                case_scores.append({'image':Path(r['image']).name,'dice':score})
            score = float(np.mean([np.mean(v) for v in groups.values()]))
            scores.append({'candidate':idx,'parameters':config,'validation_group_macro_dice':score,'cases':case_scores})
        best = max(scores,key=lambda r:r['validation_group_macro_dice'])
        write_json(OUT/dataset/'validation_search.json',scores)
        config_doc = {'dataset':dataset,'image_size':SIZE,'parameters':best['parameters'],
                      'selection':'maximum validation group-macro Dice; first candidate breaks ties',
                      'validation_images':len(rows),'validation_groups':len({r['case_id'] for r in rows}),
                      'validation_dice':best['validation_group_macro_dice'],'candidate_count':len(grid),
                      'manifest_sha256':sha(manifest),'source_sha256':source_hashes(),
                      'frozen_utc':datetime.now(timezone.utc).isoformat(),'inference_inputs':'image and dataset only; no target mask, box, category, or supplied FOV'}
        write_json(ROOT/f'configs/otsu_{dataset}.json',config_doc)
        print(dataset,'FROZEN',json.dumps({k:config_doc[k] for k in ('parameters','validation_dice','candidate_count')}),flush=True)


def aggregate(records):
    result = {'images':len(records)}
    for k in KEYS:
        vals=[r[k] for r in records if r[k] is not None and np.isfinite(r[k])]
        result[k] = float(np.mean(vals)) if vals else None
    result['hd95_valid_cases']=sum(r['hd95'] is not None for r in records)
    result['positive_empty_predictions']=sum(r['truth_pixels']>0 and r['prediction_pixels']==0 for r in records)
    result['normal_false_positives']=sum(r['truth_pixels']==0 and r['prediction_pixels']>0 for r in records)
    return result


def measure(pred,truth,row):
    metrics=binary_metrics(pred,truth)
    return {'image':row['image'],'case_id':row['case_id'],'category':row.get('category',''),
            **{k:float(v) if np.isfinite(v) else None for k,v in metrics.items()},
            'prediction_pixels':int(pred.sum()),'truth_pixels':int(truth.sum())}


def panel(dataset,rows,records):
    ranked=sorted(range(len(records)),key=lambda i:records[i]['dice'])
    chosen=list(dict.fromkeys([ranked[0],ranked[len(ranked)//2],ranked[-1]]))
    normals=[i for i,r in enumerate(records) if r['truth_pixels']==0]
    if normals and normals[0] not in chosen:chosen.append(normals[0])
    canvas=Image.new('RGB',(4*SIZE, len(chosen)*(SIZE+45)+40),'white')
    draw=ImageDraw.Draw(canvas);font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',15)
    for j,label in enumerate(('Input','Ground truth','Original Otsu','Enhanced Otsu')):
        draw.text((j*SIZE+5,10),label,font=font,fill='black')
    for n,i in enumerate(chosen):
        r=rows[i];stem=Path(r['image']).stem
        im=Image.open(r['image']).convert('RGB').resize((SIZE,SIZE))
        gt,roi=truth_roi(r)
        old=original_mask(dataset,stem) & roi
        new=np.asarray(Image.open(OUT/dataset/f'{stem}_evaluation.png'))>0
        for j,arr in enumerate((im,Image.fromarray(gt.astype('uint8')*255),Image.fromarray(old.astype('uint8')*255),Image.fromarray(new.astype('uint8')*255))):
            canvas.paste(arr.convert('RGB'),(j*SIZE,40+n*(SIZE+45)))
        draw.text((5,40+n*(SIZE+45)+SIZE+5),f'{stem} | old Dice {overlap(old,gt):.3f} | enhanced Dice {records[i]["dice"]:.3f}',font=font,fill='black')
    canvas.save(OUT/dataset/'qualitative.png')
    return [Path(rows[i]['image']).name for i in chosen]


def evaluate():
    if (OUT/'comparison.json').exists():
        raise RuntimeError('Frozen test results already exist. Use verify, do not overwrite.')
    comparison={}
    for dataset in DATASETS:
        cfg=ROOT/f'configs/otsu_{dataset}.json';doc=json.loads(cfg.read_text(encoding='utf-8'))
        assert doc['source_sha256']==source_hashes(),'Code changed after freezing'
        manifest=ROOT/f'data/processed/{dataset}/manifest.csv'
        assert doc['manifest_sha256']==sha(manifest),'Split changed'
        rows=read_manifest(manifest,'test');records=[];oldrecords=[]
        out=OUT/dataset;out.mkdir(parents=True,exist_ok=True)
        for r in rows:
            im=Image.open(r['image']).convert('RGB');truth,roi=truth_roi(r)
            # Algorithm does not receive the evaluation truth, ROI, or category.
            pred=enhanced_otsu(im,dataset,doc['parameters']) & roi
            stem=Path(r['image']).stem
            old=original_mask(dataset,stem) & roi
            records.append(measure(pred,truth,r));oldrecords.append(measure(old,truth,r))
            png=Image.fromarray(pred.astype(np.uint8)*255)
            png.save(out/f'{stem}_evaluation.png')
            png.resize(im.size,Image.Resampling.NEAREST).save(out/f'{stem}_prediction.png')
        with (out/'per_case_metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
        summary={'model':'otsu_enhanced','dataset':dataset,'image_size':SIZE,'hd95_unit':'resized pixels',
                 'config_sha256':sha(cfg),'manifest_sha256':sha(manifest),'all':aggregate(records),
                 'original_all':aggregate(oldrecords),'prompt_protocol':'none',
                 'evaluation_region':'official FOV where supplied; inference FOV estimated from image',
                 'source_sha256':source_hashes()}
        if dataset=='busi':
            for cat in ('lesion_positive','benign','malignant','normal'):
                def selected(rec):return rec['truth_pixels']>0 if cat=='lesion_positive' else rec['category']==cat
                summary[cat]=aggregate([r for r in records if selected(r)])
                summary['original_'+cat]=aggregate([r for r in oldrecords if selected(r)])
        historical=json.loads((ROOT/f'outputs/{dataset}/otsu/summary.json').read_text())
        for k in KEYS:
            assert np.isclose(summary['original_all'][k],historical[k],atol=1e-10),(dataset,k,'Legacy reconstruction mismatch')
        summary['visual_examples_worst_median_best_and_normal']=panel(dataset,rows,records)
        write_json(out/'summary.json',summary);comparison[dataset]=summary
        print(dataset,json.dumps({'old':summary['original_all'],'new':summary['all']}),flush=True)
    write_json(OUT/'comparison.json',comparison)
    verify()


def verify():
    protected=json.loads((OUT/'protected_hashes.json').read_text(encoding='utf-8'))
    assert all(sha(ROOT/p)==v for p,v in protected.items()),'Original files changed'
    verified=0
    for dataset in DATASETS:
        out=OUT/dataset;summary=json.loads((out/'summary.json').read_text(encoding='utf-8'))
        saved=list(csv.DictReader((out/'per_case_metrics.csv').open(encoding='utf-8-sig')))
        rows=read_manifest(ROOT/f'data/processed/{dataset}/manifest.csv','test')
        assert len(saved)==len(rows)
        records=[]
        for row,record in zip(rows,saved):
            assert row['image']==record['image']
            truth,roi=truth_roi(row);stem=Path(row['image']).stem
            pred=np.asarray(Image.open(out/f'{stem}_evaluation.png'))
            assert set(np.unique(pred)) <= {0,255} and pred.shape==(SIZE,SIZE)
            assert not np.any((pred>0)&~roi)
            measured=measure(pred>0,truth,row);records.append(measured)
            for k in KEYS:
                if measured[k] is None:assert record[k]==''
                else:assert np.isclose(measured[k],float(record[k]),atol=1e-10)
            verified+=1
        assert aggregate(records)==summary['all']
        assert sha(ROOT/f'configs/otsu_{dataset}.json')==summary['config_sha256']
    write_json(OUT/'verification.json',{'prediction_records_recomputed':verified,'original_files_unchanged':len(protected),'passed':True})
    print('VERIFIED',verified,'saved predictions; original artifacts unchanged',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['tune','evaluate','verify'])
    globals()[parser.parse_args().action]()
