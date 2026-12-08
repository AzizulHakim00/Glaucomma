# GLAUCOMMA V4.5-A3.6 | ANATOMICAL GROUND-TRUTH AND LABEL CONSISTENCY AUDIT
# Single Colab cell. Read-only A1/A3.3, source train/validation only, no GPU.
DATA_ROOT_OVERRIDE = ''
CHUNK_SIZE = 16
RESUME = True
REVERIFY_RESUMED_INPUTS = False # previously verified bytes bound to shard; True rehash every resumed input
AUTO_DOWNLOAD = True
EXPERIMENT_VERSION = 'a3_6_v1'
BOOTSTRAP_DRAWS = 1000
SEED = 2029
import ast, os, sys, json, math, time, hashlib, re, shutil, tempfile, io, zipfile, platform, urllib.request, subprocess
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict
import numpy as np, pandas as pd, cv2
from scipy.stats import fisher_exact, spearmanr
from sklearn.metrics import roc_auc_score
from PIL import Image
cv2.setNumThreads(1)
REPO = 'https://raw.githubusercontent.com/AzizulHakim00/Glaucomma'
REVISION = 'd71c11be1a13a25ed0352cdde01453c17b234429'
RAW_SHA256 = '46ba27c7446662460456bc2bab186729c0df1b3e76533ce44f208150208335e2'
PARTS = [f'v4_parts/part_{i:02d}.py' for i in range(7)]
PATCHES = [('runner_patch_v41.py','apply_v41'),('runner_patch_v42.py','apply_v42'),
           ('runner_patch_v43.py','apply_v43'),('runner_patch_v43_autograd.py','apply_v43_autograd'),
           ('runner_patch_v44_runtime.py','apply_v44_runtime'),('runner_patch_v45_masks.py','apply_v45_masks'),
           ('runner_patch_v45_lowlabels.py','apply_v45_lowlabels')]
BLOB_HASHES = dict(zip(PARTS + [p for p,_ in PATCHES], [
    '8774d338e35f1ffd4fb931f28edd665079ffc5e4','f5634bc157d4af15754cd885103ca17cc075d96f',
    '7b595114fd189c3b182a9a9c074f06bd72ac963e','1a95aec224da20971b24917c36a2006e55dc3ed6',
    '8faea8891d45e7e39562276ab30feefb9974b687','6ecedae33c071fac50fa8d2c662f328560bf663e',
    '4312b302edda57dc53c643ee83dfba72afc27372','c84474ea3fe6d70f4d11a220b8b9962f0b440166',
    'add796348b7bd75434df790cdd4b8eed23715829','7a2f8eb8645bc8b777b9d05a92d7be8008c0fa62',
    '278f7a2bd9420619c214ca1e75631f8acaeac06a','f4c58daf976dfc36adacd0ceb14994ec748e5713',
    'ddc04b57feb4d84bc4675751cbcf828035a12dab','d792832822fc2ccb95eb0988dd96ae6d201455ef']))
def require(ok, message):
    if not bool(ok): raise RuntimeError(message)

def sha_file(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def stable_hash(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),default=str).encode()).hexdigest()

def read_json(path): return json.loads(Path(path).read_text(encoding='utf-8'))

def atomic_bytes(path, data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with open(tmp,'wb') as f: f.write(data); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)

def save_json(path,obj): atomic_bytes(path,json.dumps(obj,indent=2,default=str,allow_nan=False).encode())
def save_csv(path,df): atomic_bytes(path,df.to_csv(index=False).encode())
def now(): return datetime.now(timezone.utc).isoformat()

def safe_mount():
    from google.colab import drive
    candidates=[Path('/content/drive')]+sorted(Path('/content').glob('glaucomma_drive_*'))
    for p in candidates:
        if os.path.ismount(p) and (p/'MyDrive').is_dir(): return p
    p=candidates[0]
    if p.exists() and (not p.is_dir() or any(p.iterdir())):
        p=Path(tempfile.mkdtemp(prefix='glaucomma_drive_',dir='/content'))
    drive.mount(str(p),force_remount=False)
    require(os.path.ismount(p) and (p/'MyDrive').is_dir(), 'Drive mount could not be verified; no output written.')
    return p

def fetch_pinned(path):
    url=f'{REPO}/{REVISION}/{path}'
    last=None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url,timeout=60) as f: data=f.read()
            blob=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
            require(blob==BLOB_HASHES[path],f'Git blob mismatch: {path}')
            return data.decode('utf-8')
        except Exception as exc:
            last=exc; time.sleep(2*(attempt+1))
    raise RuntimeError(f'Unable to verify pinned source {path}: {last}')

def once(source,old,new):
    require(source.count(old)==1,'Expected exactly one source insertion: '+old[:100])
    return source.replace(old,new,1)

def prepare_source():
    raw='\n'.join(fetch_pinned(p) for p in PARTS)
    require(hashlib.sha256(raw.encode()).hexdigest()==RAW_SHA256,'Combined V4.5 source hash mismatch')
    code=raw
    for p,fn in PATCHES:
        ns={}; exec(compile(fetch_pinned(p),p,'exec'),ns,ns)
        code=ns[fn](code); print('[SOURCE]',p,'PASS',flush=True)
    # Reproduce the A1 inference-stage patch, not the A1 training loop.
    old='''        fs = self.struct_proj(struct)
        q = torch.sigmoid(self.quality_head(global_raw))
        if stage == "global_seg":
            gates = torch.zeros(x.shape[0], 4, device=x.device, dtype=x.dtype); gates[:, 0] = 1.0
        else:
            gate_logits = self.gate(torch.cat([fg, fl, fr, fs, q], dim=1))
            if stage == "anatomy": gate_logits[:, 2] = -1e4
            gates = torch.softmax(gate_logits, dim=1)
'''
    new='''        if stage in {"vcdr_only", "sector_vcdr"}:
            selected_struct = torch.zeros_like(struct)
            selected_struct[:, 3] = struct[:, 3]
            if stage == "sector_vcdr":
                selected_struct[:, 5:] = struct[:, 5:]
            struct = selected_struct
            fr = torch.zeros_like(fr)
        fs = self.struct_proj(struct)
        q = torch.sigmoid(self.quality_head(global_raw))
        if stage == "global_seg":
            gates = torch.zeros(x.shape[0], 4, device=x.device, dtype=x.dtype)
            gates[:, 0] = 1.0
        else:
            gate_logits = self.gate(torch.cat([fg, fl, fr, fs, q], dim=1))
            if stage in {"anatomy", "vcdr_only", "sector_vcdr"}:
                gate_logits[:, 2] = -1e4
            gates = torch.softmax(gate_logits, dim=1)
'''
    code=once(code,old,new)
    code=once(code,'        if return_features: out["p1"] = p1\n',
              '        out.update({"a3_stack": stack, "a3_p1": p1, "a3_global_raw": global_raw})\n        if return_features: out["p1"] = p1\n')
    # Execute only named definitions, NEVER the original setup/training/main.
    keep={'image_fingerprint','read_rgb','_read_mask_gray','_border_mode','_mask_levels',
          'read_binary_mask','decode_combined_mask','load_masks','fov_bbox','crop_and_pad_square',
          'vcdr_from_mask','normalize_key','normalize_label','infer_source','fallback_label',
          'column_map','choose_column','_json_records'}
    tree=ast.parse(code)
    nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in keep]
    require(len(nodes)==len(keep) and {n.name for n in nodes}==keep,'Pinned definitions missing or duplicated')
    compiled=compile(ast.Module(body=nodes,type_ignores=[]),'pinned_v45_inference.py','exec')
    exec(compiled,globals(),globals())
    return hashlib.sha256(code.encode()).hexdigest()


A1_HASHES = {'artifact_manifest.csv': 'd28a35ecc9d28f76365c75d01277917a5f77018a081f22dc3fa5c2908dd77c74', 'mask_validity_audit.csv': '376ac71885bd76bb8f4289f339cbb22e53ebd997d48def70b46a24f6b98ecdcb', 'metadata.csv': 'afbd31134fb50b7c2ab3059902d51dbcbabfbf462a6630e7f4a4373032b7e937', 'config.json': '1b9c295cd55e02e537041865a793bbeeab2f24381871938e28917c8121c139a3', 'folds/ORIGA/seed_2029/train_split.csv': 'cc5beacd9bf02ef22006749b823496ae22b4df4e2f48bbf2acb89bbf8d7ec5ed', 'folds/ORIGA/seed_2029/val_split.csv': 'b03155b3efa4405b56f3c295c3a1fb6d7e01cabbdcb14c83e96bc845301a70da'}
A33_HASHES = {'input_fingerprints.csv': 'a6debc8adf5c400afd22546e7763232cba631637faa6c1a51ddd4df280d573c9', 'run_config.json': '5e06badd502649197cfb1d9e9075caca53667eac23c90371795c0c5dd1b51e63'}
A1_RUN = 'rimgraph_ablation_v1'
A33_RUN = 'rimgraph_a3_3_v1_acee4fad6a1b'
EXPECTED_PATCHED = 'c083f4c49b561d25cab39f177f823a4e28bfed941430101b929eb1e6d074af94'
PATH_COLS = ['image_path','combined_mask_path','disc_mask_path','cup_mask_path']
SOURCE_COUNTS = {'train': {('G1020',0):579,('G1020',1):237,('REFUGE',0):576,('REFUGE',1):64},
                 'val': {('G1020',0):145,('G1020',1):59,('REFUGE',0):144,('REFUGE',1):16}}

def verify_files(root, hashes):
    for name,h in hashes.items():
        p=root/name; require(p.is_file() and sha_file(p)==h, 'Prior artifact mismatch: '+str(p))

def read_prior(base):
    a1=base/A1_RUN; a33=base/A33_RUN
    verify_files(a1,A1_HASHES); verify_files(a33,A33_HASHES)
    cfg=read_json(a1/'config.json'); require(cfg['image_size']==320 and cfg['canonicalize_laterality'], 'Unexpected historical preprocessing')
    frames=[]
    for split,counts in SOURCE_COUNTS.items():
        df=pd.read_csv(a1/f'folds/ORIGA/seed_2029/{split}_split.csv'); df['split']=split
        require(df.groupby(['source','label']).size().to_dict()==counts,'Split counts differ')
        df['sample_id']=df.source+'/'+df.image_key; frames.append(df)
    df=pd.concat(frames,ignore_index=True); require(df.sample_id.is_unique and df.fingerprint.is_unique,'Duplicate saved identity/fingerprint')
    hist=pd.read_csv(a1/'mask_validity_audit.csv'); hist['sample_id']=hist.source+'/'+hist.image_key
    hist=hist.set_index('sample_id').loc[df.sample_id].reset_index(); require(np.array_equal(hist.label,df.label),'Historical label mismatch')
    fp=pd.read_csv(a33/'input_fingerprints.csv'); fp=fp[fp.split.isin(['train','val'])].set_index('sample_id').loc[df.sample_id].reset_index()
    for c in ['split','source','label','fingerprint','laterality']:
        require(df[c].fillna('').tolist()==fp[c].fillna('').tolist(),'Prior fingerprint record mismatch: '+c)
    for c in ['disc_valid','cup_valid','vcdr_valid','disc_pixels','cup_pixels','mask_shape','mask_levels']:
        df['historical_'+c]=hist[c].values
    for c in PATH_COLS: df[c+'_sha256']=fp[c+'_sha256'].values
    return df,cfg

def relative_path(value, source):
    if pd.isna(value): return None
    parts=Path(str(value).replace('\\','/')).parts
    hits=[i for i,v in enumerate(parts) if v.upper()==source]
    require(len(hits)==1,'Ambiguous source path: '+str(value))
    return Path(*parts[hits[0]:])

def find_root(df):
    first=df.iloc[0]; rel=relative_path(first.image_path,first.source)
    roots=[Path(DATA_ROOT_OVERRIDE)] if DATA_ROOT_OVERRIDE else [Path('/kaggle/input/glaucoma-datasets'),Path('/root/.cache/kagglehub/datasets/arnavjain1/glaucoma-datasets/versions/4'),Path('/kaggle/input/datasets/arnavjain1/glaucoma-datasets')]
    for root in roots:
        if (root/rel).is_file(): return root
    require(not DATA_ROOT_OVERRIDE,'DATA_ROOT_OVERRIDE lacks expected data layout')
    import kagglehub
    root=Path(kagglehub.dataset_download('arnavjain1/glaucoma-datasets/versions/4'))
    require((root/rel).is_file(),'Pinned dataset layout not found'); return root

def relocate(row,root,verify=True):
    r=row.copy()
    for c in PATH_COLS:
        rel=relative_path(row[c],row.source)
        if rel is None:
            require(pd.isna(row[c+'_sha256']),'Missing path has recorded hash'); r[c]=None; continue
        p=root/rel; require(p.is_file(),'Missing input: '+str(p))
        if verify: require(sha_file(p)==row[c+'_sha256'],'A3.3 input byte hash mismatch: '+str(rel))
        r[c]=str(p)
    return r

def metrics(d,c):
    d=np.asarray(d)>0.5; c=np.asarray(c)>0.5
    nd=int(d.sum()); nc=int(c.sum()); outside=int(np.count_nonzero(c & ~d))
    # Inclusive bounding box extent, same convention as historical vCDR.
    dy=np.flatnonzero(d.any(1)); dx=np.flatnonzero(d.any(0)); cy=np.flatnonzero(c.any(1)); cx=np.flatnonzero(c.any(0))
    dv=len(dy)>0; cv=len(cy)>0
    dh=int(dy[-1]-dy[0]+1) if dv else 0; dw=int(dx[-1]-dx[0]+1) if dv else 0
    ch=int(cy[-1]-cy[0]+1) if cv else 0; cw=int(cx[-1]-cx[0]+1) if cv else 0
    out={'disc_pixels':nd,'cup_pixels':nc,'cup_outside_disc_pixels':outside,'disc_height':dh,'disc_width':dw,'cup_height':ch,'cup_width':cw,
         'vcdr':ch/dh if dv and cv else np.nan,'hcdr':cw/dw if dv and cv else np.nan,'area_ratio':nc/nd if nd and nc else np.nan,
         'rim_area_fraction':1-nc/nd if nd and nc else np.nan,'cup_border_contact_fraction':np.nan,'rim_top_norm':np.nan,'rim_bottom_norm':np.nan,'rim_left_norm':np.nan,'rim_right_norm':np.nan}
    if dv and cv:
        # Bounding-box margins, not clinical ISNT measurements. Compute on cropped OD box.
        out.update(rim_top_norm=(int(cy[0])-int(dy[0]))/dh,rim_bottom_norm=(int(dy[-1])-int(cy[-1]))/dh,
                   rim_left_norm=(int(cx[0])-int(dx[0]))/dw,rim_right_norm=(int(dx[-1])-int(cx[-1]))/dw)
        y0=max(0,int(dy[0])-2); y1=min(d.shape[0],int(dy[-1])+3); x0=max(0,int(dx[0])-2); x1=min(d.shape[1],int(dx[-1])+3)
        dd=d[y0:y1,x0:x1].astype('uint8'); cc=c[y0:y1,x0:x1].astype('uint8')
        kernel=np.ones((3,3),np.uint8); edge=cc & (1-cv2.erode(cc,kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0)); near=1-cv2.erode(dd,kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0)
        out['cup_border_contact_fraction']=float((edge & near).sum()/max(1,edge.sum()))
    return out

def prefixed(prefix,d): return {prefix+'_'+k:v for k,v in d.items()}

def resized_metrics(image,d,c,laterality):
    if laterality=='R': image=cv2.flip(image,1); d=cv2.flip(d,1); c=cv2.flip(c,1)
    x0,y0,x1,y1=fov_bbox(image)
    # Same historical square padding for masks, without copying RGB or augmenting.
    dd=d[y0:y1,x0:x1].astype('uint8'); cc=c[y0:y1,x0:x1].astype('uint8'); h,w=dd.shape; side=max(h,w)
    pad=( (side-h)//2, side-h-(side-h)//2, (side-w)//2, side-w-(side-w)//2 )
    dd=cv2.copyMakeBorder(dd,*pad,cv2.BORDER_CONSTANT,value=0); cc=cv2.copyMakeBorder(cc,*pad,cv2.BORDER_CONSTANT,value=0)
    result={**prefixed('crop',metrics(dd,cc)),'fov_x0':x0,'fov_y0':y0,'fov_x1':x1,'fov_y1':y1}
    for size in [320,640]:
        ds=cv2.resize(dd,(size,size),interpolation=cv2.INTER_NEAREST); cs=cv2.resize(cc,(size,size),interpolation=cv2.INTER_NEAREST)*ds
        result.update(prefixed(str(size),metrics(ds,cs)))
    return result

def dice(a,b):
    a=np.asarray(a)>0; b=np.asarray(b)>0; den=int(a.sum()+b.sum()); return 2*int((a&b).sum())/den if den else np.nan

def polygon_index(root,ids):
    # LabelMe originals may not be distributed in the Kaggle conversion.
    out=defaultdict(list)
    for src in ['G1020','REFUGE']:
        for p in sorted((root/src).rglob('*.json')):
            key=normalize_key(p.stem)
            if src+'/'+key in ids: out[src+'/'+key].append(p)
    return out

def polygon_reference(paths, shape):
    # Independent explicitly named disc/cup polygons; no guesses from contour size.
    candidates=[]
    for p in paths:
        try: obj=read_json(p)
        except Exception: continue
        if not isinstance(obj,dict) or not isinstance(obj.get('shapes'),list): continue
        if (obj.get('imageHeight'),obj.get('imageWidth'))!=tuple(shape): continue
        d=np.zeros(shape,np.uint8); c=np.zeros(shape,np.uint8); n=[0,0]
        for s in obj['shapes']:
            if not isinstance(s,dict) or s.get('shape_type','polygon')!='polygon': continue
            name=re.sub(r'[^a-z]','',str(s.get('label','')).lower()); k=0 if name in {'disc','opticdisc','od'} else 1 if name in {'cup','opticcup','oc'} else -1
            if k<0: continue
            try: pts=np.asarray(s['points'],dtype=float)
            except Exception: continue
            if pts.ndim!=2 or pts.shape[1]!=2 or len(pts)<3 or not np.isfinite(pts).all(): continue
            if (pts<0).any() or (pts[:,0]>=shape[1]).any() or (pts[:,1]>=shape[0]).any(): continue
            cv2.fillPoly(d if k==0 else c,[np.rint(pts).astype(np.int32)],1); n[k]+=1
        if n[0] and d.any(): candidates.append((p,d,c,n))
    return candidates[0] if len(candidates)==1 else None

def audit_one(row,root,polys):
    r=relocate(row,root,True); require(image_fingerprint(r.image_path)==row.fingerprint,'Historical image fingerprint mismatch: '+row.sample_id)
    image=read_rgb(r.image_path); shape=image.shape[:2]; p=r.combined_mask_path
    require(p is not None,'No combined mask in saved source data')
    raw=cv2.imread(p,cv2.IMREAD_GRAYSCALE); require(raw is not None,'Unreadable mask: '+row.sample_id)
    with Image.open(p) as im:
        raw_mode=im.mode; indexed=np.asarray(im) if raw_mode in {'P','L','I','I;16','1'} else None
        palette_diff=bool(indexed is not None and indexed.shape==raw.shape and not np.array_equal(indexed,raw)); del indexed
    hist_d,hist_c,dv,cv=load_masks(r,raw.shape)
    h=metrics(hist_d,hist_c); levels=_mask_levels(raw); leveltext=';'.join(f'{v}:{n}' for v,n in levels[:12]); counts=dict(levels)
    oldmatch=int(dv>0)==row.historical_disc_valid and int(cv>0)==row.historical_cup_valid and h['disc_pixels']==row.historical_disc_pixels and h['cup_pixels']==row.historical_cup_pixels and leveltext==row.historical_mask_levels and f'{raw.shape[0]}x{raw.shape[1]}'==row.historical_mask_shape
    rec={k:row[k] for k in ['sample_id','split','source','label','laterality','fingerprint','image_path_sha256','combined_mask_path_sha256','disc_mask_path_sha256','cup_mask_path_sha256']}
    rec.update(raw_mode=raw_mode,palette_grayscale_disagreement=int(palette_diff),mask_shape=f'{raw.shape[0]}x{raw.shape[1]}',image_shape=f'{shape[0]}x{shape[1]}',mask_levels=leveltext,border_mode=_border_mode(raw),historical_replay_match=int(oldmatch),historical_disc_valid=int(dv>0),historical_cup_valid=int(cv>0),**prefixed('historical',h))
    # Candidate semantic mapping based on compact converted labels, NOT established truth.
    # The single foreground value 2 case is deliberately ambiguous, not a full-disc cup.
    compact=set(counts).issubset({0,1,2}) and 0 in counts and _border_mode(raw)==0
    supported=compact and 1 in counts; ambiguous=compact and 2 in counts and 1 not in counts
    rec.update(compact_012=int(compact),semantic_candidate_available=int(supported),ambiguous_02=int(ambiguous),label1_pixels=counts.get(1,0),label2_pixels=counts.get(2,0),historical_selected_smaller_label1=int(supported and 2 in counts and counts[1]<counts[2]),semantic_native_cup_present=int(supported and counts.get(2,0)>10))
    # historical image-resolution targets and exact deterministic eval preprocessing
    if raw.shape==shape: d,c,iv,ic=hist_d,hist_c,dv,cv
    else: d,c,iv,ic=load_masks(r,shape)
    rec.update(historical_loader_disc_valid=int(iv>0),historical_loader_cup_valid=int(ic>0),**prefixed('hist_image',metrics(d,c)))
    rec.update(prefixed('hist',resized_metrics(image,d,c,row.laterality))); del d,c
    if supported:
        sd=(raw!=0).astype('uint8'); sc=(raw==2).astype('uint8')
        rec.update(prefixed('semantic',metrics(sd,sc)),semantic_hist_cup_dice=dice(sc,hist_c))
        if raw.shape!=shape:
            sd=cv2.resize(sd,(shape[1],shape[0]),interpolation=cv2.INTER_NEAREST); sc=cv2.resize(sc,(shape[1],shape[0]),interpolation=cv2.INTER_NEAREST)
        rec.update(prefixed('semantic',resized_metrics(image,sd,sc,row.laterality)))
    # Independent reference if named original polygons are available at original mask dimensions.
    poly=polygon_reference(polys.get(row.sample_id,[]),raw.shape); rec['polygon_reference_available']=int(poly is not None)
    if poly is not None:
        pp,pd_,pc_,n=poly
        rec.update(polygon_file=str(pp.relative_to(root)),polygon_sha256=sha_file(pp),polygon_cup_count=n[1],**prefixed('polygon',metrics(pd_,pc_)),polygon_historical_disc_dice=dice(pd_,hist_d),polygon_historical_cup_dice=dice(pc_,hist_c))
        if supported: rec['polygon_semantic_cup_dice']=dice(pc_,raw==2)
    return rec

def annotation_evidence(root,df):
    # Reinspect original distributed tables; no majority vote or silent label edits.
    ids=set(df.sample_id); keys=defaultdict(list)
    for r in df.itertuples(): keys[r.image_key].append(r.sample_id)
    records=[]; inventory=[]; patient=[]
    file_names=['image','filename','file','img','imgname','img_name','image_name','imageid','image_id','id','name']
    label_names=['glaucoma','label','class','diagnosis','target','binary','binarylabels','binary_labels','is_glaucoma','glaucoma_label']
    ratio_names=['vcdr','v_cdr','vertical_cdr','vertical_cup_to_disc_ratio','vertical_cup_disc_ratio','vertical_cup_disc','v_cup_disc_ratio']
    patient_names=['patient_id','patientid','subject_id','subjectid','patient','subject','participant_id']
    for p in sorted(root.rglob('*')):
        if not p.is_file() or p.suffix.lower() not in {'.csv','.xlsx','.xls','.json'}: continue
        rel=str(p.relative_to(root)); src=infer_source(rel)
        if src not in {'G1020','REFUGE',None}: continue
        # Per-image polygon JSON is handled separately; ignore ORIGA and per-image JSON tables.
        if p.suffix.lower()=='.json' and normalize_key(p.stem) in keys: continue
        try:
            if p.suffix.lower()=='.csv': t=pd.read_csv(p)
            elif p.suffix.lower()=='.json': t=pd.json_normalize(_json_records(read_json(p)),sep='_')
            else: t=pd.read_excel(p)
        except Exception as e:
            inventory.append({'table':rel,'status':'unreadable','detail':str(e)[:200]}); continue
        if t.empty: continue
        t.columns=[str(c).strip() for c in t.columns]; lower=column_map(t)
        fcol=choose_column(lower,file_names); lcol=choose_column(lower,label_names); ratio=choose_column(lower,ratio_names); pat=choose_column(lower,patient_names)
        fmode='named' if fcol else 'heuristic_filename'; lmode='named' if lcol else 'heuristic_binary'
        if fcol is None:
            fcol=next((c for c in t.columns if t[c].astype(str).str.contains(r'\.(jpg|jpeg|png|tif|tiff|bmp)$',case=False,regex=True).mean()>.2),None)
        if lcol is None:
            lcol=next((c for c in t.columns if t[c].map(normalize_label).notna().mean()>.75 and t[c].map(normalize_label).nunique(dropna=True)<=2),None)
        inventory.append({'table':rel,'sha256':sha_file(p),'status':'parsed','n_rows':len(t),'source_scope':src,'id_col':fcol,'label_col':lcol,'label_mode':lmode,'ratio_col':ratio,'patient_col':pat})
        if fcol is None: continue
        for i,row in t.iterrows():
            k=normalize_key(row[fcol]); matches=[src+'/'+k] if src in {'G1020','REFUGE'} else keys.get(k,[])
            for sid in matches:
                if sid not in ids: continue
                y=normalize_label(row[lcol]) if lcol is not None else np.nan
                v=pd.to_numeric(row[ratio],errors='coerce') if ratio else np.nan
                if pd.notna(v) and not 0<=float(v)<=1: v=np.nan
                records.append({'sample_id':sid,'table':rel,'row_number':int(i)+2,'source_scope':src or 'unscoped','id_col':fcol,'id_mode':fmode,'label_col':lcol,'label_mode':lmode,'mapped_label':y,'vcdr_col':ratio,'table_vcdr':v})
                # Only source-scoped explicit patient identifiers; never export raw IDs.
                if pat and src in {'G1020','REFUGE'} and pd.notna(row[pat]):
                    patient.append({'sample_id':sid,'source':src,'table':rel,'patient_hash':hashlib.sha256((src+'|'+str(row[pat]).strip()).encode()).hexdigest()})
    cols=['sample_id','table','row_number','source_scope','id_col','id_mode','label_col','label_mode','mapped_label','vcdr_col','table_vcdr']
    ev=pd.DataFrame(records,columns=cols); inv=pd.DataFrame(inventory,columns=['table','status','detail','sha256','n_rows','source_scope','id_col','label_col','label_mode','ratio_col','patient_col']); grouping=pd.DataFrame(patient,columns=['sample_id','source','table','patient_hash'])
    rows=[]
    for r in df.itertuples():
        q=ev[ev.sample_id==r.sample_id]; explicit=q[(q.source_scope==r.source)&(q.label_mode=='named')&(q.id_mode=='named')]
        labels=sorted(set(explicit.mapped_label.dropna().astype(int))); all_labels=sorted(set(q.mapped_label.dropna().astype(int)))
        ref=fallback_label(Path(r.image_path)); ratios=sorted(set(explicit.table_vcdr.dropna().astype(float)))
        rows.append({'sample_id':r.sample_id,'split':r.split,'source':r.source,'label':r.label,'explicit_table_labels':';'.join(map(str,labels)),'all_candidate_labels':';'.join(map(str,all_labels)),
                     'explicit_status':'unverified' if not labels else 'conflict' if len(labels)>1 else 'match' if labels[0]==r.label else 'mismatch',
                     'filename_label':ref,'filename_conflict':int(pd.notna(ref) and ref!=r.label),'table_vcdr':ratios[0] if len(ratios)==1 else np.nan,'table_vcdr_conflict':int(len(ratios)>1)})
    label=pd.DataFrame(rows); pg=[]
    if len(grouping):
        g=grouping.merge(df[['sample_id','split']],on='sample_id',validate='many_to_one')
        for (src,table),t in g.groupby(['source','table']):
            pg.append({'source':src,'table':table,'n_images':t.sample_id.nunique(),'n_groups':t.patient_hash.nunique(),'cross_split_groups':int((t.groupby('patient_hash').split.nunique()>1).sum()),'conflicting_image_groups':int((t.groupby('sample_id').patient_hash.nunique()>1).sum())})
    return label,ev,inv,pd.DataFrame(pg,columns=['source','table','n_images','n_groups','cross_split_groups','conflicting_image_groups'])

def paired_bootstrap(y,a,b=None):
    y=np.asarray(y,dtype=int); a=np.asarray(a,dtype=float); b=None if b is None else np.asarray(b,dtype=float)
    pos=np.flatnonzero(y==1); neg=np.flatnonzero(y==0)
    if not len(pos) or not len(neg): return (np.nan,np.nan,np.nan)
    rng=np.random.default_rng(SEED); counts=np.zeros((BOOTSTRAP_DRAWS,len(y)),dtype=np.int32)
    for i in range(BOOTSTRAP_DRAWS):
        idx=np.r_[rng.choice(pos,len(pos),replace=True),rng.choice(neg,len(neg),replace=True)]
        counts[i]=np.bincount(idx,minlength=len(y))
    def boot(p):
        order=np.argsort(-p,kind='stable'); pp=p[order]; yy=y[order]; starts=np.r_[0,np.flatnonzero(pp[1:]!=pp[:-1])+1]
        w=counts[:,order]; positive=np.add.reduceat(w*yy[None,:],starts,axis=1).astype(float)
        negative=np.add.reduceat(w*(1-yy)[None,:],starts,axis=1).astype(float)
        fp=np.cumsum(negative,axis=1)
        return (positive*(negative.sum(1)[:,None]-fp+negative/2)).sum(1)/(positive.sum(1)*negative.sum(1))
    est=roc_auc_score(y,a)-(roc_auc_score(y,b) if b is not None else 0)
    vals=boot(a)-(boot(b) if b is not None else 0); lo,hi=np.percentile(vals,[2.5,97.5]); return float(est),float(lo),float(hi)

def summarize(detail,labels):
    d=detail.merge(labels[['sample_id','table_vcdr','explicit_status','filename_conflict']],on='sample_id',validate='one_to_one')
    s=[]; au=[]; compare=[]; miss=[]; ref=[]
    measure=['historical_vcdr','historical_area_ratio','semantic_vcdr','semantic_area_ratio','hist_320_vcdr','hist_640_vcdr','semantic_320_vcdr','semantic_640_vcdr','table_vcdr','polygon_vcdr']
    for (source,split),g in d.groupby(['source','split']):
        s.append({'source':source,'split':split,'n':len(g),'historical_replay_matches':int(g.historical_replay_match.sum()),'historical_cup_valid':int(g.historical_cup_valid.sum()),'semantic_candidate_available':int(g.semantic_candidate_available.sum()),'ambiguous_02':int(g.ambiguous_02.sum()),'smaller_label1':int(g.historical_selected_smaller_label1.sum()),'polygon_reference_available':int(g.polygon_reference_available.sum()),'label_mismatch':int(g.explicit_status.eq('mismatch').sum()),'label_conflict':int(g.explicit_status.eq('conflict').sum()),'label_unverified':int(g.explicit_status.eq('unverified').sum()),'filename_conflict':int(g.filename_conflict.sum())})
        ct=pd.crosstab(g.label,g.historical_cup_valid).reindex(index=[0,1],columns=[0,1],fill_value=0)
        odds,p=fisher_exact(ct.to_numpy()); miss.append({'source':source,'split':split,'normal_no_cup':int(ct.loc[0,0]),'glaucoma_no_cup':int(ct.loc[1,0]),'normal_valid':int(ct.loc[0,1]),'glaucoma_valid':int(ct.loc[1,1]),'fisher_odds_ratio':odds,'p_unadjusted':p})
        for m in measure:
            if m not in g: continue
            t=g[g[m].notna()]; n0=int((t.label==0).sum()); n1=int((t.label==1).sum())
            if n0 and n1:
                v,lo,hi=paired_bootstrap(t.label,t[m]); au.append({'source':source,'split':split,'measurement':m,'n':len(t),'n_normal':n0,'n_glaucoma':n1,'normal_mean':t.loc[t.label==0,m].mean(),'glaucoma_mean':t.loc[t.label==1,m].mean(),'auroc':v,'ci_low_unadjusted':lo,'ci_high_unadjusted':hi})
        for a,b in [('historical_vcdr','semantic_vcdr'),('historical_area_ratio','semantic_area_ratio'),('hist_image_vcdr','hist_320_vcdr'),('hist_image_vcdr','hist_640_vcdr'),('semantic_vcdr','semantic_320_vcdr'),('semantic_vcdr','semantic_640_vcdr'),('hist_image_area_ratio','hist_320_area_ratio')]:
            if a not in g or b not in g: continue
            t=g.dropna(subset=[a,b]); delta=t[b]-t[a]
            if not len(t): continue
            v,lo,hi=paired_bootstrap(t.label,t[b],t[a]); compare.append({'source':source,'split':split,'reference':a,'alternative':b,'n_matched':len(t),'mean_delta':delta.mean(),'mae':delta.abs().mean(),'max_abs':delta.abs().max(),'auc_delta':v,'ci_low_unadjusted':lo,'ci_high_unadjusted':hi})
        for m in ['historical_vcdr','semantic_vcdr','hist_320_vcdr','semantic_320_vcdr']:
            if m not in g: continue
            for truth in ['table_vcdr','polygon_vcdr']:
                if truth not in g: continue
                t=g.dropna(subset=[truth,m]); diff=t[m]-t[truth]
                if len(t): ref.append({'source':source,'split':split,'candidate':m,'reference':truth,'n':len(t),'mae':diff.abs().mean(),'bias':diff.mean(),'spearman':spearmanr(t[m],t[truth]).statistic if len(t)>2 else np.nan})
    return {'mask_summary':pd.DataFrame(s),'measurement_auc':pd.DataFrame(au),'paired_measurement_comparisons':pd.DataFrame(compare),'missingness_tests':pd.DataFrame(miss),'independent_reference_agreement':pd.DataFrame(ref,columns=['source','split','candidate','reference','n','mae','bias','spearman'])}

def check_shard(path,marker,signature,sub):
    require(path.is_file() and marker.is_file(),'Missing committed shard')
    m=read_json(marker); require(m['signature']==signature and m['sha256']==sha_file(path),'Shard hash/signature mismatch')
    a=pd.read_csv(path); require(a.sample_id.tolist()==sub.sample_id.tolist() and a.label.tolist()==sub.label.tolist() and a.fingerprint.tolist()==sub.fingerprint.tolist(),'Shard identity mismatch')
    for c in PATH_COLS:
        k=c+'_sha256'; require(a[k].fillna('').tolist()==sub[k].fillna('').tolist(),'Shard input hash mismatch '+k)
    return a

def export(out,files):
    manifest={'protocol':'a3.6','files':{str(p.relative_to(out)):{'sha256':sha_file(p),'size_bytes':p.stat().st_size} for p in files}}
    save_json(out/'EXPORT_MANIFEST.json',manifest)
    zpath=out.parent/(out.name+'_LIGHTWEIGHT.zip'); tmp=zpath.with_suffix('.zip.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files+[out/'EXPORT_MANIFEST.json']: z.write(p,str(p.relative_to(out)))
    os.replace(tmp,zpath); return zpath

def main():
    print('='*72+'\nGLAUCOMMA V4.5-A3.6 | GROUND-TRUTH CONSISTENCY AUDIT | CPU\n'+'='*72,flush=True)
    base=safe_mount()/'MyDrive'/'Glaucomma_RimGraphDG'; df,cfg=read_prior(base)
    print('[PRIOR PASS] 1,820 source identities; A1/A3.3 hashes verified; no ORIGA evaluation',flush=True)
    patched=prepare_source(); require(patched==EXPECTED_PATCHED,'Patched historical source identity differs')
    root=find_root(df); polys=polygon_index(root,set(df.sample_id))
    label,ev,inv,groups=annotation_evidence(root,df)
    polygon_hashes={str(p.relative_to(root)):sha_file(p) for paths in polys.values() for p in paths}
    evidence_hash=stable_hash({'inventory':inv.fillna('').to_dict('records'),'labels':label.fillna('').to_dict('records'),'polygons':polygon_hashes})
    config={'reference_evidence_hash':evidence_hash,'protocol':'source_only_mask_consistency_v1','version':EXPERIMENT_VERSION,'prior_A1':A1_HASHES,'prior_A33':A33_HASHES,'source_hash':patched,'chunk_size':CHUNK_SIZE,'opencv':cv2.__version__,'numpy':np.__version__,'pandas':pd.__version__,'bootstrap_draws':BOOTSTRAP_DRAWS,'seed':SEED,'resize_sizes':[320,640],'candidate':'compact 0=background 1=rim 2=cup; 0/2-only ambiguous; no labels changed','n':len(df)}
    sig=stable_hash(config); out=base/f'rimgraph_{EXPERIMENT_VERSION}_{sig[:12]}'; out.mkdir(parents=True,exist_ok=True)
    # Separate prior data from our outputs. Config mismatch is a hard stop.
    if (out/'run_config.json').exists(): require(read_json(out/'run_config.json')==config,'Existing configuration mismatch')
    else: save_json(out/'run_config.json',config)
    print('A3.6 output:',out,flush=True)
    for name,t in [('label_verification',label),('label_evidence',ev),('annotation_table_inventory',inv),('patient_group_audit',groups)]: save_csv(out/(name+'.csv'),t)
    print('[LABELS]',label.groupby(['source','explicit_status']).size().to_string(),flush=True)
    print('[POLYGONS] matched candidate filenames:',len(polys),flush=True)
    parts=[]; progress=[]
    for start in range(0,len(df),CHUNK_SIZE):
        end=min(start+CHUNK_SIZE,len(df)); sub=df.iloc[start:end]; p=out/'chunks'/f'{start:05d}_{end:05d}.csv'; marker=p.with_suffix('.json')
        status='new'
        if RESUME and p.exists() and marker.exists():
            try:
                a=check_shard(p,marker,sig,sub)
                if REVERIFY_RESUMED_INPUTS:
                    for _,r in sub.iterrows(): relocate(r,root,True)
                status='resumed'
            except Exception as exc:
                print('[REPAIR]',start,str(exc),flush=True); status='repair'
        if status!='resumed':
            a=pd.DataFrame([audit_one(r,root,polys) for _,r in sub.iterrows()]); save_csv(p,a); save_json(marker,{'signature':sig,'sha256':sha_file(p),'n':len(a),'completed_at':now()}); a=check_shard(p,marker,sig,sub)
        parts.append(a); progress.append({'start':start,'end':end,'status':status,'sha256':sha_file(p)}); save_csv(out/'progress.csv',pd.DataFrame(progress))
        print(f'[{status.upper()}] {end}/{len(df)} committed | historical replay {int(a.historical_replay_match.sum())}/{len(a)}',flush=True)
    detail=pd.concat(parts,ignore_index=True); require(len(detail)==len(df) and detail.sample_id.is_unique,'Final coverage mismatch')
    save_csv(out/'measurement_detail.csv',detail)
    for name,t in summarize(detail,label).items(): save_csv(out/(name+'.csv'),t)
    flags=detail[(detail.historical_replay_match!=1)|(detail.historical_selected_smaller_label1==1)|(detail.ambiguous_02==1)|(detail.palette_grayscale_disagreement==1)|((detail.historical_cup_valid==1)&(detail.hist_320_cup_pixels<=0))]
    save_csv(out/'review_flags.csv',flags)
    status={'status':'COMPLETE','n':len(detail),'historical_replay_matches':int(detail.historical_replay_match.sum()),'semantic_review_count':int(detail.historical_selected_smaller_label1.sum()),'ambiguous_02':int(detail.ambiguous_02.sum()),'no_images_saved':True,'no_labels_changed':True,'no_origa_evaluation':True,'resumed_inputs_rehashed':REVERIFY_RESUMED_INPUTS,'complete_at':now()}
    save_json(out/'RUN_STATUS.json',status)
    print('\n=== MASK SUMMARY ===\n',pd.read_csv(out/'mask_summary.csv').to_string(index=False)); print('\n=== MEASUREMENT AUROC ===\n',pd.read_csv(out/'measurement_auc.csv').round(4).to_string(index=False))
    files=sorted([p for p in out.iterdir() if p.is_file() and p.suffix in {'.csv','.json'} and p.name!='EXPORT_MANIFEST.json'])
    z=export(out,files); print('Evidence ZIP:',z, f'({z.stat().st_size/1048576:.2f} MiB)',flush=True); print('[PASS] All source images audited. Upload lightweight ZIP. No original data or models modified.')
    if AUTO_DOWNLOAD:
        try:
            from google.colab import files
            files.download(str(z))
        except Exception as e: print('Automatic download unavailable:',e,'Use the Drive path above.')

if __name__=='__main__': main()
