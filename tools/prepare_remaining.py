"""Audit official archives, merge BUSI lesions, and freeze leakage-aware splits."""
from pathlib import Path
from zipfile import ZipFile
from collections import Counter, defaultdict
import csv, hashlib, io, json, re, sys
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from smallmedseg.data import split_pairs, to_project_relative

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save_manifest(dataset, rows, audit):
    dest = ROOT / 'data/processed' / dataset
    dest.mkdir(parents=True, exist_ok=True)
    manifest = dest / 'manifest.csv'
    rows.sort(key=lambda r: (r['split'], r['case_id'], r['image']))
    with manifest.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['image','mask','case_id','split','category','roi'])
        w.writeheader(); w.writerows(rows)
    audit['split_images'] = dict(Counter(r['split'] for r in rows))
    audit['split_groups'] = {s: len({r['case_id'] for r in rows if r['split']==s}) for s in ('train','val','test')}
    audit['manifest_sha256'] = digest(manifest)
    (dest/'audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf-8')
    # Review a deterministic sample, independent of eventual test scores.
    chosen = rows[::max(1,len(rows)//12)][:12]
    canvas = Image.new('RGB',(720,160*len(chosen)), 'white'); draw=ImageDraw.Draw(canvas)
    for i,r in enumerate(chosen):
        im=Image.open(r['image']).convert('RGB').resize((240,140))
        mask=Image.open(r['mask']).convert('L').resize((240,140),Image.Resampling.NEAREST)
        a=np.asarray(im).copy(); m=np.asarray(mask)>0; a[m]=(a[m]*.55+np.array([255,0,0])*.45).astype('uint8')
        for j,p in enumerate([im,mask.convert('RGB'),Image.fromarray(a)]):canvas.paste(p,(j*240,i*160))
        draw.text((4,i*160+141),Path(r['image']).stem+' / '+r['split'],fill='black')
    canvas.save(dest/'annotation_preview.png')
    print(dataset,json.dumps({k:audit[k] for k in ('split_images','split_groups','manifest_sha256')}),flush=True)

def drive():
    archive=ROOT/'data/downloads/DRIVE_datasets.zip'
    dest=ROOT/'data/raw/drive'
    for d in ('images','masks','roi'):(dest/d).mkdir(parents=True,exist_ok=True)
    rows=[]
    with ZipFile(archive) as outer:
        raw=outer.read('training.zip')
        with ZipFile(io.BytesIO(raw)) as z:
            for n in sorted(x for x in z.namelist() if re.search(r'/images/\d+_training\.tif$',x)):
                cid=Path(n).stem.split('_')[0]
                sources=[n,f'training/1st_manual/{cid}_manual1.gif',f'training/mask/{cid}_training_mask.gif']
                ims=[Image.open(io.BytesIO(z.read(x))) for x in sources]
                assert len({im.size for im in ims})==1
                paths=[dest/d/f'drive_{cid}.png' for d in ('images','masks','roi')]
                ims[0].convert('RGB').save(paths[0])
                for im,p in zip(ims[1:],paths[1:]):Image.fromarray((np.asarray(im.convert('L'))>0).astype('uint8')*255).save(p)
                rows.append({'image':to_project_relative(paths[0]),'mask':to_project_relative(paths[1]),'case_id':f'drive_{cid}','category':'vessel','roi':to_project_relative(paths[2])})
    assignment={r['case_id']:r['split'] for r in split_pairs([(Path(r['image']),Path(r['mask'])) for r in rows],seed=42)}
    for r in rows:r['split']=assignment[r['case_id']]
    assert len(rows)==20
    save_manifest('drive',rows,{'source':'https://drive.grand-challenge.org/Download/','download':'https://www.dropbox.com/sh/z4hbbzqai0ilqht/AAARqnQhjq3wQcSVFNR__6xNa?dl=0','archive_sha256':digest(archive),'training_zip_sha256':hashlib.sha256(raw).hexdigest(),'license':'No explicit license text in inspected download page or archive. Retain attribution; do not claim a Creative Commons license.','scope':'Only 20 official training images, first manual observer; internal 14/3/3 split. Official challenge test images are not scored.','evaluation_region':'FOV mask applied to prediction and truth at 256x256; HD95 uses these masked regions.','seed':42})

def busi():
    archive=ROOT/'data/downloads/Dataset_BUSI.zip'
    dest=ROOT/'data/raw/busi'
    for d in ('images','masks'):(dest/d).mkdir(parents=True,exist_ok=True)
    rows=[]; details=[]; hashes=[]; dhashes=[]
    with ZipFile(archive) as z:
        names=set(z.namelist())
        images=sorted(n for n in names if n.lower().endswith('.png') and '_mask' not in Path(n).stem)
        used=set()
        for n in images:
            stem=Path(n).stem; category=Path(n).parent.name
            cid=re.sub(r'[^a-z0-9]+','_',stem.lower()).strip('_')
            mask_names=sorted(x for x in names if re.fullmatch(re.escape(str(Path(n).parent).replace('\\','/')+'/'+stem)+r'_mask(?:_\d+)?\.png',x))
            assert mask_names,n
            im=Image.open(io.BytesIO(z.read(n))).convert('RGB'); mask=np.zeros((im.height,im.width),dtype=bool)
            for m in mask_names:
                mi=Image.open(io.BytesIO(z.read(m))).convert('L');assert mi.size==im.size,(n,m)
                ma=np.asarray(mi);assert set(np.unique(ma)).issubset({0,255}),(m,np.unique(ma))
                mask|=ma>0;used.add(m)
            image_path=dest/'images'/f'{cid}.png';mask_path=dest/'masks'/f'{cid}.png'
            im.save(image_path);Image.fromarray(mask.astype('uint8')*255).save(mask_path)
            rows.append({'image':to_project_relative(image_path),'mask':to_project_relative(mask_path),'case_id':cid,'category':category,'roi':''})
            details.append({'image_id':cid,'source_image':n,'source_masks':mask_names,'size':list(im.size),'foreground_fraction':float(mask.mean())})
            hashes.append(hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest())
            small=np.asarray(im.convert('L').resize((17,16),Image.Resampling.BILINEAR))
            dhashes.append(int.from_bytes(np.packbits(small[:,1:]>small[:,:-1]).tobytes(),'big'))
        assert used=={n for n in names if n.endswith('.png') and '_mask' in Path(n).stem}
    assert len(rows)==780
    # Conservative image-similarity groups, NOT claimed to be patient IDs.
    parent=list(range(len(rows)))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    links=[]
    for i in range(len(rows)):
        for j in range(i):
            distance=(dhashes[i]^dhashes[j]).bit_count()
            if hashes[i]==hashes[j] or distance<=4:
                parent[find(i)]=find(j)
                links.append({'a':rows[i]['case_id'],'b':rows[j]['case_id'],'exact_pixels':hashes[i]==hashes[j],'dhash_distance_256_bits':distance})
    groups=defaultdict(list)
    for i in range(len(rows)):groups[find(i)].append(i)
    strata=defaultdict(list)
    for members in groups.values():
        gid=min(rows[i]['case_id'] for i in members)
        strata['+'.join(sorted({rows[i]['category'] for i in members}))].append((gid,members))
    for stratum,gs in sorted(strata.items()):
        gs.sort(key=lambda g:hashlib.sha256(f'42:{g[0]}'.encode()).hexdigest())
        n=len(gs);nt=max(1,round(n*.7));nv=max(1,round(n*.15)) if n>=3 else 0
        if n>=3 and nt+nv>=n:nt,nv=n-2,1
        for k,(gid,members) in enumerate(gs):
            split='train' if k<nt else ('val' if k<nt+nv else 'test')
            for i in members:rows[i]['case_id']=gid;rows[i]['split']=split
    audit={'source':'https://scholar.cu.edu.eg/?q=afahmy/pages/dataset','download':'https://scholar.cu.edu.eg/Dataset_BUSI.zip','citation':'Al-Dhabyani et al. Data in Brief 28 (2020),104863, doi:10.1016/j.dib.2019.104863','license':'Author page provides download and citation requirement; archive has no explicit license file. Do not infer a license from third-party mirrors.','archive_sha256':digest(archive),'image_count':len(rows),'class_counts':dict(Counter(r['category'] for r in rows)),'mask_file_count':len(used),'empty_masks':sum(d['foreground_fraction']==0 for d in details),'multi_lesion_images':sum(len(d['source_masks'])>1 for d in details),'image_records':details,'duplicate_links':links,'grouping':'Exact decoded RGB pixels OR 256-bit dHash Hamming distance <=4; connected components; category-stratified hash split seed42. Conservatively groups very similar images, not a verified patient mapping.','patient_limitation':'Source describes 600 women and 780 images, but archive has only class/index filenames, no patient mapping. This experiment is image-similarity-grouped, cannot certify patient-independent performance.','seed':42}
    save_manifest('busi',rows,audit)
    print('BUSI audit',audit['class_counts'],'masks',len(used),'multi-lesion',audit['multi_lesion_images'],'empty',audit['empty_masks'],'duplicate links',len(links),flush=True)

if __name__=='__main__':drive();busi()
