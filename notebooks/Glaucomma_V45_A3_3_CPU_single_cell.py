# GLAUCOMMA V4.5-A3.3 | SOURCE-ONLY FROZEN REPRESENTATION PROBES
# Run this entire file as ONE Colab cell. Original A1/A3 artifacts are read-only.
# No deep-network training; CPU logistic regression only. Do not tune on ORIGA.
# --------------------------- SETTINGS --------------------------------
MODEL_IDS = ['E', 'F', 'C', 'G'] # E/F first; may run a subset, then restore all four
DEVICE_MODE = 'cpu'             # cpu / auto / cuda
CPU_THREADS = 4                # capped at available CPU threads
CHUNK_SIZE = 32                # even: original forward batch size is 2
RESUME = True                  # verify and reuse committed shards
C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0] # L2 regularization; ascending = stronger first
BOOTSTRAP_DRAWS = 1000
DATA_ROOT_OVERRIDE = ''
AUTO_DOWNLOAD = True
EXPERIMENT_VERSION = 'a3_3_v1'  # use a NEW version for intentional protocol changes
# ---------------------------------------------------------------------
import ast, os, sys, json, math, time, hashlib, re, shutil, tempfile, pickle, io
import subprocess, urllib.request, zipfile, gc, platform, importlib.util
from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone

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
MODELS = {'B':('B_global_segmentation','global_seg',[0]),
          'C':('C_roi_vcdr','vcdr_only',[0,1,3]),
          'D':('D_sector_features','sector_vcdr',[0,1,3]),
          'E':('E_graph_attention','full',[0,1,2,3]),
          'F':('F_domain_adversarial','full',[0,1,2,3]),
          'G':('G_prototype_alignment','full',[0,1,2,3])}
BRANCHES = ['global','local','graph','struct']
TOL = {'raw_mae':5e-4,'raw_max':5e-3,'cal_max':5e-3,'gate_max':5e-3,
       'auc_abs':1e-3,'ap_abs':1e-3,'vcdr_max':5e-3,'rebuild_max':2e-5}
SEED = 2029
FOLD_REL = Path('folds/ORIGA/seed_2029')
EPS = 1e-8
PROTOCOL = 'a3.3-frozen-probe-v1'
# Hash of the exact artifact manifest supplied in the A1 evidence ZIP.
A1_MANIFEST_SHA = 'd28a35ecc9d28f76365c75d01277917a5f77018a081f22dc3fa5c2908dd77c74'
# Provenance from the verified, completed E/F A3 evidence archive.
PRIOR_A3 = {'run_name': 'rimgraph_a3_v1_cf65803659aa', 'config_sha256': '7ff8106b36a48c6f713381ec7629ce32d8c5af98c7cbf5dfb7c4fa9c4bd66237', 'source_hash': 'c083f4c49b561d25cab39f177f823a4e28bfed941430101b929eb1e6d074af94', 'current_input_sha256': '0aede1b6ff6f37064afa9fadac3cf1845f9fb892d13c386671ee62fbc3eb3c76', 'source_config_sha256': '1b9c295cd55e02e537041865a793bbeeab2f24381871938e28917c8121c139a3', 'split_sha256': '154c96496ca36f887554bf5d772880e9f5ff674f71b82f678f5b7db236c9bce1', 'perturb_radii': [1, 2], 'bootstrap_draws': 1000, 'seed': 2029}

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
          'random_augment','vcdr_from_mask','GlaucomaDataset','create_backbone','ConvGNAct','FPNDecoder',
          'GradReverse','grad_reverse','SimpleGAT','RimGraphV4','expected_calibration_error','safe_auc',
          'sensitivity_at_specificity','classification_metrics','apply_temperature'}
    tree=ast.parse(code)
    nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in keep]
    require(len(nodes)==len(keep) and {n.name for n in nodes}==keep,'Pinned definitions missing or duplicated')
    compiled=compile(ast.Module(body=nodes,type_ignores=[]),'pinned_v45_inference.py','exec')
    exec(compiled,globals(),globals())
    return hashlib.sha256(code.encode()).hexdigest()

def image_id(path): return Path(str(path).replace('\\','/')).name.lower()

def find_data_root(saved):
    import kagglehub
    if DATA_ROOT_OVERRIDE: candidates=[Path(DATA_ROOT_OVERRIDE)]
    else:
        candidates=[Path('/kaggle/input/glaucoma-datasets'),
                    Path('/root/.cache/kagglehub/datasets/arnavjain1/glaucoma-datasets/versions/4')]
        candidates += sorted(Path('/kaggle/input').glob('**/glaucoma-datasets')) if Path('/kaggle/input').exists() else []
    first=Path(str(saved.iloc[0].image_path)).parts
    def rel(parts):
        ix=[i for i,p in enumerate(parts) if p.upper()=='ORIGA']
        require(len(ix)==1,'Unexpected saved ORIGA path: '+str(parts))
        return Path(*parts[ix[0]:])
    for root in candidates:
        if (root/rel(first)).is_file(): return root
    if DATA_ROOT_OVERRIDE: raise FileNotFoundError('DATA_ROOT_OVERRIDE does not contain the saved ORIGA layout.')
    root=Path(kagglehub.dataset_download('arnavjain1/glaucoma-datasets/versions/4'))
    require((root/rel(first)).is_file(),f'Pinned dataset root has unexpected structure: {root}')
    return root

def relocate(saved,root):
    df=saved.copy(); df['sample_id']=df.image_path.map(image_id)
    require(len(df)==650 and df.sample_id.is_unique and set(df.source)=={'ORIGA'},'Expected 650 unique ORIGA rows')
    require(df.label.value_counts().to_dict()=={0:482,1:168},'Unexpected held-out labels')
    require(df.fingerprint.notna().all(),'Missing original image fingerprints')
    cols=['image_path','combined_mask_path','disc_mask_path','cup_mask_path']
    for c in cols:
        def move(value):
            if pd.isna(value): return None
            parts=Path(str(value)).parts; ix=[i for i,p in enumerate(parts) if p.upper()=='ORIGA']
            require(len(ix)==1,f'Cannot relocate {value}')
            p=root/Path(*parts[ix[0]:]); require(p.is_file(),f'Missing input: {p}')
            return str(p)
        df[c]=df[c].map(move)
    records=[]
    for i,r in df.iterrows():
        require(image_fingerprint(r.image_path)==r.fingerprint,f'Original fingerprint mismatch: {r.sample_id}')
        record={'sample_id':r.sample_id,'label':int(r.label),'fingerprint':r.fingerprint,'laterality':r.laterality}
        for c in cols: record[c+'_sha256']=sha_file(r[c]) if pd.notna(r[c]) else None
        records.append(record)
        if (i+1)%100==0: print(f'[DATA] verified {i+1}/650',flush=True)
    print('[DATA] 650 saved image fingerprints matched; current bytes hashed (not historical SHA256).')
    return df.reset_index(drop=True), records


def replay_check(df,reference,metrics):
    a=df[df.condition=='I01_original'].set_index('sample_id').sort_index()
    b=reference.set_index('sample_id').sort_index()
    require(a.index.equals(b.index) and a.label.equals(b.label),'Replay sample/label mismatch')
    y=a.label.values; p=a.prob_calibrated.values
    auroc=float(roc_auc_score(y,p)); ap=float(average_precision_score(y,p))
    diff={'raw_mae':float((a.prob_raw-b.prob_raw).abs().mean()),'raw_max':float((a.prob_raw-b.prob_raw).abs().max()),
          'cal_max':float((a.prob_calibrated-b.prob_calibrated).abs().max()),
          'gate_max':float((a[[f'gate_{k}' for k in BRANCHES]]-b[[f'gate_{k}' for k in BRANCHES]]).abs().max().max()),
          'auc_abs':abs(auroc-float(metrics['auroc'])),'ap_abs':abs(ap-float(metrics['auprc'])),
          'vcdr_max':float((a[['vcdr_pred','vcdr_mask']]-b[['vcdr_pred','vcdr_mask']]).abs().max().max()),
          'rebuild_max':float(a.rebuild_max_error.max())}
    passed=all(math.isfinite(v) and v<=TOL[k] for k,v in diff.items())
    return {'passed':bool(passed),'n':len(a),'auroc':auroc,'auprc':ap,'original_auroc':metrics['auroc'],
            'original_auprc':metrics['auprc'],**diff}

def bootstrap_counts(y,draws):
    rng=np.random.default_rng(SEED); pos=np.flatnonzero(y==1); neg=np.flatnonzero(y==0)
    require(len(pos)>0 and len(neg)>0,'Bootstrap needs both classes')
    counts=np.zeros((draws,len(y)),dtype=np.int32)
    for i in range(draws):
        idx=np.r_[rng.choice(pos,len(pos),replace=True),rng.choice(neg,len(neg),replace=True)]
        counts[i]=np.bincount(idx,minlength=len(y))
    return counts

def weighted_rank_metrics(y,p,counts):
    # Exact weighted AUROC/AP, including ties, for each stratified resample.
    # Equivalent to repeating rows and using sklearn; no GPU needed.
    order=np.argsort(-p,kind='stable'); sorted_p=p[order]; yy=y[order]
    starts=np.r_[0,np.flatnonzero(sorted_p[1:]!=sorted_p[:-1])+1]
    w=counts[:,order]
    positive=np.add.reduceat(w*yy[None,:],starts,axis=1).astype(np.float64)
    negative=np.add.reduceat(w*(1-yy)[None,:],starts,axis=1).astype(np.float64)
    pos_total=positive.sum(1); neg_total=negative.sum(1)
    tp=np.cumsum(positive,axis=1); fp=np.cumsum(negative,axis=1)
    auc=(positive*(neg_total[:,None]-fp+negative/2)).sum(1)/(pos_total*neg_total)
    precision=np.divide(tp,tp+fp,out=np.zeros_like(tp),where=(tp+fp)>0)
    ap=(precision*positive).sum(1)/pos_total
    return auc,ap

def verified_path(root,manifest,rel):
    key=str(rel); require(key in manifest,f'Original manifest has no record for {key}')
    path=root/key; require(path.is_file(),f'Missing original artifact: {path}')
    record=manifest[key]; require(path.stat().st_size==int(record['size_bytes']),f'Original size mismatch: {key}')
    actual=sha_file(path); require(actual==record['sha256'],f'Original SHA256 mismatch: {key}')
    return path,actual

def configure_device():
    require(DEVICE_MODE in {'cpu','auto','cuda'}, "DEVICE_MODE must be cpu, auto, or cuda")
    require(isinstance(CPU_THREADS,int) and CPU_THREADS>=1, 'CPU_THREADS must be a positive integer')
    available=torch.cuda.is_available()
    if DEVICE_MODE=='cuda':
        require(available,'CUDA unavailable. Set DEVICE_MODE="cpu" or "auto" and rerun.')
    device=torch.device('cuda' if available and DEVICE_MODE in {'auto','cuda'} else 'cpu')
    if device.type=='cpu':
        n_available=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 1)
        torch.set_num_threads(max(1,min(CPU_THREADS,n_available)))
        cv2.setNumThreads(1)
    torch.manual_seed(SEED)
    if device.type=='cuda':
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.benchmark=False
    return device

def release_device_cache():
    gc.collect()
    if DEVICE.type=='cuda': torch.cuda.empty_cache()

# ---------- Source manifests and byte-level cache identity ----------
SPLIT_COUNTS = {'train': {'G1020': {0:579,1:237}, 'REFUGE': {0:576,1:64}},
                'val': {'G1020': {0:145,1:59}, 'REFUGE': {0:144,1:16}},
                'test': {'ORIGA': {0:482,1:168}}}
FEATURE_DIM = 256


def relocate_source(saved, root, split):
    df=saved.copy().reset_index(drop=True)
    require(df.image_key.notna().all() and df.fingerprint.notna().all(), f'{split}: missing identifiers')
    df['sample_id']=df.source.astype(str)+'/'+df.image_key.astype(str)
    require(df.sample_id.is_unique, f'{split}: duplicate source/image key')
    cols=['image_path','combined_mask_path','disc_mask_path','cup_mask_path']
    records=[]
    for i,r in df.iterrows():
        rec={'split':split,'sample_id':r.sample_id,'source':r.source,'label':int(r.label),
             'fingerprint':r.fingerprint,'laterality':r.laterality}
        for c in cols:
            v=r[c]
            if pd.isna(v): df.at[i,c]=None; rec[c+'_sha256']=None; continue
            parts=Path(str(v)).parts
            hits=[j for j,p in enumerate(parts) if p.upper()==r.source]
            require(len(hits)==1, f'{split}: cannot relocate {v}')
            p=root/Path(*parts[hits[0]:]); require(p.is_file(), f'Missing input: {p}')
            df.at[i,c]=str(p); rec[c+'_sha256']=sha_file(p)
        require(image_fingerprint(df.at[i,'image_path'])==r.fingerprint, f'Fingerprint mismatch: {r.sample_id}')
        records.append(rec)
        if (i+1)%200==0 or i+1==len(df): print(f'[DATA] {split}: {i+1}/{len(df)} verified',flush=True)
    return df,records


def validate_splits(splits):
    for split,df in splits.items():
        expected={(s,k):v for s,counts in SPLIT_COUNTS[split].items() for k,v in counts.items()}
        require(df.groupby(['source','label']).size().to_dict()==expected, f'{split}: source/class counts differ from A1')
        require(df.image_key.notna().all() and df.fingerprint.notna().all(), f'{split}: missing identifiers')
        require(not df.duplicated(['source','image_key']).any(), f'{split}: duplicate source/image key')
    for i,a in enumerate(splits):
        for b in list(splits)[i+1:]:
            x,y=splits[a],splits[b]
            require(not(set(zip(x.source,x.image_key)) & set(zip(y.source,y.image_key))),f'ID overlap {a}/{b}')
            require(not(set(x.fingerprint) & set(y.fingerprint)),f'Fingerprint overlap {a}/{b}')


def probe_plan(active):
    # 4 singles + anatomy + 4 global/combined/fused alternatives for full models.
    # No graph probe for C; collapse exact duplicate feature sets rather than count twice.
    p={BRANCHES[i]:[i] for i in active}
    p.update({'anatomy':[i for i in active if i!=0], 'global_roi':[0,1], 'global_struct':[0,3],
              'global_roi_struct':[0,1,3], 'global_anatomy':list(active), 'fused':[4]})
    if 2 not in active: del p['global_roi_struct'] # same as global_anatomy
    return p


def cache_valid(arr, df, active):
    n=len(df)
    expected={'ids','source','label','stack','fused','logit','gates','vcdr_pred','vcdr_mask','rebuild_max_error'}
    require(set(arr)==expected,'Feature shard fields differ')
    require(arr['ids'].tolist()==df.sample_id.tolist() and arr['source'].tolist()==df.source.tolist(), 'Feature shard identity/order mismatch')
    require(np.array_equal(arr['label'],df.label.to_numpy()),'Feature shard label mismatch')
    shapes={'stack':(n,4,FEATURE_DIM),'fused':(n,FEATURE_DIM),'logit':(n,), 'gates':(n,4),
            'vcdr_pred':(n,),'vcdr_mask':(n,),'rebuild_max_error':(n,)}
    for k,shape in shapes.items():
        require(arr[k].shape==shape and np.isfinite(arr[k]).all(),f'Feature shard {k}: invalid shape or nonfinite values')
    require(np.allclose(arr['gates'].sum(1),1,atol=2e-6) and (arr['gates']>=0).all(),'Invalid gates')
    inactive=list(set(range(4))-set(active))
    if inactive: require((np.abs(arr['gates'][:,inactive])<=1e-7).all(),'Inactive branch has nonzero gate')
    require(np.allclose((arr['stack']*arr['gates'][...,None]).sum(1),arr['fused'],atol=2e-6,rtol=2e-5),'Cached fusion reconstruction mismatch')
    require(float(arr['rebuild_max_error'].max())<=TOL['rebuild_max'],'Classifier reconstruction mismatch')


def save_npz(path, arrays):
    buf=io.BytesIO(); np.savez_compressed(buf,**arrays); atomic_bytes(path,buf.getvalue())


def read_npz(path):
    with np.load(path,allow_pickle=False) as z: return {k:z[k] for k in z.files}


def checked_marker(dest, marker, sig):
    m=read_json(marker)
    require(m.get('signature')==sig and bool(m.get('files')),'Saved completion identity mismatch')
    for name,h in m['files'].items():
        require((dest/name).is_file() and sha_file(dest/name)==h,f'Completed artifact mismatch: {name}')
    return m


def mark(dest, marker, sig, paths, **extra):
    save_json(marker,{'signature':sig,'files':{str(p):sha_file(dest/p) for p in paths},'completed_at':now(),**extra})


def extract_features(model, df, split, stage, active, dest, sig):
    parts=[]
    for start in range(0,len(df),CHUNK_SIZE):
        end=min(start+CHUNK_SIZE,len(df)); sub=df.iloc[start:end]
        p=dest/'features'/split/f'{start:05d}_{end:05d}.npz'; flag=p.with_suffix('.json')
        if RESUME and p.exists() and flag.exists():
            m=read_json(flag)
            require(m.get('signature')==sig,'Feature shard identity mismatch')
            if m.get('sha256')==sha_file(p):
                a=read_npz(p); cache_valid(a,sub,active); parts.append(a)
                print(f'[RESUME] {split} {end}/{len(df)}',flush=True); continue
            print(f'[REPAIR] invalid hash; recomputing {split} shard {start}',flush=True)
        loader=DataLoader(GlaucomaDataset(sub,train=False,seed=SEED,domain_map={s:i for i,s in enumerate(sorted(sub.source.unique()))}),batch_size=2,shuffle=False,num_workers=0)
        chunks=defaultdict(list)
        with torch.no_grad():
            for b in loader:
                out=model(b['image'].to(DEVICE),stage=stage,grl_lambda=0.0)
                st=out['a3_stack']; gates=out['gates']; fused=out['fused']; logit=out['logit']
                rebuilt=(st*gates.unsqueeze(-1)).sum(1)
                err=(model.classifier(rebuilt).squeeze(1)-logit).abs()
                require(torch.allclose(rebuilt,fused,atol=2e-6,rtol=2e-5),'Feature fusion differs from native forward')
                for k,v in {'stack':st,'gates':gates,'fused':fused,'logit':logit,'vcdr_pred':out['vcdr_reg'],'vcdr_mask':out['vcdr_mask'],'rebuild_max_error':err}.items():
                    chunks[k].append(v.detach().cpu().numpy())
                # Check the actual loader order and labels, not just intended metadata.
                chunks['actual_path'].extend(str(v) for v in b['path']); chunks['actual_label'].extend(int(v) for v in b['label'])
        require(chunks.pop('actual_path')==sub.image_path.tolist() and chunks.pop('actual_label')==sub.label.tolist(),'Loader order/labels differ')
        a={k:np.concatenate(v,axis=0) for k,v in chunks.items()}
        a.update(ids=np.asarray(sub.sample_id.tolist(),dtype=str),source=np.asarray(sub.source.tolist(),dtype=str),label=sub.label.to_numpy(dtype=np.int64))
        cache_valid(a,sub,active); save_npz(p,a); save_json(flag,{'signature':sig,'sha256':sha_file(p),'n':len(sub)})
        parts.append(a); print(f'[CACHE] {split} {end}/{len(df)} committed',flush=True)
    out={k:np.concatenate([a[k] for a in parts],axis=0) for k in parts[0]}
    cache_valid(out,df,active)
    return out


def design_matrix(a, indices):
    # Probe projected vectors before gating, or the native fused vector.
    return a['fused'] if indices==[4] else a['stack'][:,indices,:].reshape(len(a['label']),-1)


def sigmoid64(z):
    from scipy.special import expit
    return expit(np.asarray(z,dtype=np.float64))


def native_raw(a):
    # Preserve the float32 Torch sigmoid used by A1, not a float64 reimplementation.
    return torch.sigmoid(torch.from_numpy(a['logit'])).numpy()


def native_replay(a, reference, metrics):
    p=native_raw(a)
    df=pd.DataFrame({'condition':'I01_original','sample_id':a['ids'],'label':a['label'],
                     'prob_raw':p,'prob_calibrated':apply_temperature(p,metrics['temperature']),
                     'vcdr_pred':a['vcdr_pred'],'vcdr_mask':a['vcdr_mask'],'rebuild_max_error':a['rebuild_max_error']})
    for i,b in enumerate(BRANCHES): df['gate_'+b]=a['gates'][:,i]
    return replay_check(df,reference,metrics)


def rank_scores(y,p,source):
    by=[]
    for s in sorted(set(source)):
        m=source==s; require(len(np.unique(y[m]))==2,'Source validation missing class')
        by.append((s,float(roc_auc_score(y[m],p[m])),float(average_precision_score(y[m],p[m]))))
    return float(np.mean([r[1] for r in by])),by


def fit_temperature_val(y,z):
    from scipy.optimize import minimize_scalar
    # Scalar temperature, no intercept; choose with pooled source validation NLL only.
    def objective(logt):
        x=np.asarray(z,dtype=np.float64)/np.exp(logt)
        return float(np.mean(np.logaddexp(0,x)-y*x))
    fit=minimize_scalar(objective,bounds=(math.log(.05),math.log(10.0)),method='bounded',options={'xatol':1e-8})
    require(fit.success and math.isfinite(fit.fun),'Temperature fitting failed')
    options=[1.0,.05,10.,float(np.exp(fit.x))]
    return min(options,key=lambda t:objective(math.log(t)))


def threshold_val(y,p):
    fpr,tpr,t=roc_curve(y,p); idx=np.flatnonzero(np.isfinite(t)&(t>=0)&(t<=1))
    require(len(idx)>0,'No finite validation threshold')
    return float(t[idx[np.argmax((tpr-fpr)[idx])]])


def fit_probe(train,val,name,indices,mid,job_sig):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.exceptions import ConvergenceWarning
    import warnings
    X=design_matrix(train,indices); V=design_matrix(val,indices); y=train['label']; vy=val['label']
    candidates=[]; best=None; best_score=-np.inf
    for c in sorted(C_GRID):
        pipe=make_pipeline(StandardScaler(),LogisticRegression(C=float(c),penalty='l2',solver='lbfgs',max_iter=3000,tol=1e-7,random_state=SEED))
        # Unweighted likelihood; equal-domain macro validation AUROC chooses C.
        with warnings.catch_warnings():
            warnings.simplefilter('error',ConvergenceWarning)
            pipe.fit(X,y)
        z=pipe.decision_function(V); p=sigmoid64(z)
        require(np.isfinite(z).all(),'Nonfinite validation logits')
        macro,by=rank_scores(vy,z,val['source'])
        row={'model':mid,'probe':name,'C':float(c),'val_macro_auroc':macro,
             'val_pooled_auroc':float(roc_auc_score(vy,z)),'val_pooled_auprc':float(average_precision_score(vy,z)),
             'n_features':X.shape[1], 'iterations':int(pipe[-1].n_iter_[0])}
        for s,auc,ap in by: row['val_auroc_'+s]=auc; row['val_auprc_'+s]=ap
        candidates.append(row)
        if macro>best_score+1e-12: best_score=macro; best=(pipe,float(c),z)
    pipe,c,z=best; t=fit_temperature_val(vy,z); p=sigmoid64(z/t); threshold=threshold_val(vy,p)
    for r in candidates: r['selected']=int(r['C']==c)
    obj={'signature':job_sig,'model':mid,'probe':name,'indices':indices,'pipeline':pipe,'C':c,
         'temperature':t,'threshold':threshold,'n_features':int(X.shape[1]),'fit_split':'train','selection_split':'val',
         'feature_order':([BRANCHES[i] for i in indices] if indices!=[4] else ['fused']),
         'source_revision':REVISION,'selection_rule':'max source macro AUROC, ties smaller C'}
    return obj,pd.DataFrame(candidates)


def fit_all(train,val,plan,dest,sig,mid):
    # Bind selected probes to actual feature-array bytes, not just the input manifest.
    h=hashlib.sha256()
    for split,a in [('train',train),('val',val)]:
        for k in ['ids','source','label','stack','fused']:
            v=np.ascontiguousarray(a[k]); h.update(f'{split}:{k}:{v.dtype}:{v.shape}'.encode()); h.update(v.tobytes())
    source_feature_hash=h.hexdigest()
    models={}; tables=[]; paths=[]
    for name,indices in plan.items():
        pk=dest/'probes'/f'{name}.pkl'; cs=pk.with_suffix('.csv'); marker=pk.with_suffix('.json')
        if RESUME and marker.exists():
            meta=checked_marker(dest,marker,sig)
            require(meta.get('source_feature_sha256')==source_feature_hash,'Source features changed since fitting; use a new run instead of mixing probes')
            # Only unpickle our own previously written, hash-verified outputs.
            with open(pk,'rb') as f: obj=pickle.load(f)
            require(obj['signature']==sig and obj['indices']==indices and obj['probe']==name,'Probe identity mismatch')
            tab=pd.read_csv(cs); print(f'[RESUME] probe {mid}/{name}',flush=True)
        else:
            obj,tab=fit_probe(train,val,name,indices,mid,sig)
            atomic_bytes(pk,pickle.dumps(obj,protocol=pickle.HIGHEST_PROTOCOL)); save_csv(cs,tab)
            mark(dest,marker,sig,[pk.relative_to(dest),cs.relative_to(dest)],source_feature_sha256=source_feature_hash)
            print(f'[FIT] {mid}/{name} C={obj["C"]} T={obj["temperature"]:.4f} threshold={obj["threshold"]:.4f}',flush=True)
        models[name]=obj; tables.append(tab); paths.extend([pk.relative_to(dest),cs.relative_to(dest),marker.relative_to(dest)])
    save_csv(dest/'selection.csv',pd.concat(tables,ignore_index=True))
    # Commit every selected probe before extracting/evaluating external features.
    mark(dest,dest/'SOURCE_SELECTION_COMPLETE.json',sig,paths+[Path('selection.csv')],n_probes=len(plan),source_feature_sha256=source_feature_hash)
    return models


def predictions(a,probes,metrics,mid,split):
    common={'model':mid,'split':split,'sample_id':a['ids'],'source':a['source'],'label':a['label']}
    p=native_raw(a); rows=[pd.DataFrame({**common,'probe':'native','logit':a['logit'],'prob_raw':p,
                        'prob_calibrated':apply_temperature(p,metrics['temperature']),'threshold':float(metrics['threshold'])})]
    for name,obj in probes.items():
        z=obj['pipeline'].decision_function(design_matrix(a,obj['indices']))
        rows.append(pd.DataFrame({**common,'probe':name,'logit':z,'prob_raw':sigmoid64(z),
                    'prob_calibrated':sigmoid64(z/obj['temperature']),'threshold':obj['threshold']}))
    return pd.concat(rows,ignore_index=True)


def summarize_probes(valpred,testpred,mid):
    rows=[]; contrasts=[]
    for df in [valpred,testpred]:
        for probe,g in df.groupby('probe',sort=False):
            for domain,q in [('pooled',g),*list(g.groupby('source'))]:
                y=q.label.to_numpy(); p=q.prob_calibrated.to_numpy(); th=float(q.threshold.iloc[0])
                row={'model':mid,'split':q.split.iloc[0],'probe':probe,'domain':domain,'n':len(q),'n_positive':int(y.sum())}
                row.update(classification_metrics(y,p,th)); rows.append(row)
    test={k:g.set_index('sample_id').sort_index() for k,g in testpred.groupby('probe')}
    ref=test['native']; y=ref.label.to_numpy(); counts=bootstrap_counts(y,BOOTSTRAP_DRAWS)
    values={}
    for k,g in test.items():
        require(ref.index.equals(g.index) and ref.label.equals(g.label),'Probe comparison ID/label mismatch')
        p=g.prob_calibrated.to_numpy(); values[k]=(roc_auc_score(y,p),average_precision_score(y,p),*weighted_rank_metrics(y,p,counts))
    pairs=[('native',k) for k in test if k!='native']
    pairs += [('global',k) for k in test if k not in {'native','global'}]
    if 'global_roi_struct' in test: pairs.append(('global_roi_struct','global_anatomy'))
    for a,b in pairs:
        x,z=values[a],values[b]; au=np.percentile(z[2]-x[2],[2.5,97.5]); ap=np.percentile(z[3]-x[3],[2.5,97.5])
        contrasts.append({'model':mid,'reference':a,'comparison':b,'n_paired':len(y),'delta_auroc':z[0]-x[0],
                          'auc_ci_low':au[0],'auc_ci_high':au[1],'delta_auprc':z[1]-x[1],
                          'ap_ci_low':ap[0],'ap_ci_high':ap[1],'bootstrap_draws':BOOTSTRAP_DRAWS})
    return pd.DataFrame(rows),pd.DataFrame(contrasts)


def feature_diagnostics(data,mid,active):
    rows=[]
    for split,a in data.items():
        for b in [*active,4]:
            v=design_matrix(a,[b]); norm=np.linalg.norm(v,axis=1)
            rows.append({'model':mid,'split':split,'branch':BRANCHES[b] if b<4 else 'fused','n':len(v),
                         'mean_norm':float(norm.mean()),'mean_feature_std':float(v.std(0).mean()),
                         'zero_variance_dimensions':int((v.std(0)<1e-8).sum())})
    return pd.DataFrame(rows)


def run_model(mid, original, manifest, data, root, settings_sig, cfg):
    global CFG
    name,stage,active=MODELS[mid]; rel=FOLD_REL/name; plan=probe_plan(active)
    paths={}; hashes={}
    for f in ['model_state_dict.pt','test_predictions.csv','metrics.json','COMPLETED.json','model_info.json']:
        paths[f],hashes[f]=verified_path(original,manifest,rel/f)
    metrics=read_json(paths['metrics.json']); info=read_json(paths['model_info.json']); done=read_json(paths['COMPLETED.json'])
    require(info['model_name']==name and info['experiment_signature']==done['experiment_signature'],'Checkpoint identity mismatch')
    require(metrics['model_type']==name and metrics['seed']==SEED and metrics['held_out_source']=='ORIGA','Original metric identity mismatch')
    require(float(metrics['temperature'])>0 and 0<=float(metrics['threshold'])<=1,'Original calibration invalid')
    reference=pd.read_csv(paths['test_predictions.csv']); reference['sample_id']=reference.path.map(image_id)
    test=data['test']; current=test.set_index('sample_id').sort_index(); ref=reference.set_index('sample_id').sort_index()
    require(reference.sample_id.is_unique and set(reference.source)=={'ORIGA'} and set(reference.model_type)=={name} and set(reference.seed)=={SEED},'Original predictions identity mismatch')
    require(ref.index.equals(current.index) and ref.label.equals(current.label),'Original prediction IDs/labels mismatch')
    job={'input_signature':settings_sig,'model':mid,'model_name':name,'stage':stage,'active':active,'original_hashes':hashes,'probe_plan':plan}
    sig=stable_hash(job); dest=root/f'{mid}_{sig[:12]}'; dest.mkdir(parents=True,exist_ok=True)
    job['signature']=sig
    if (dest/'job.json').exists(): require(read_json(dest/'job.json')==job,'Job identity mismatch')
    else: save_json(dest/'job.json',job)
    final=dest/'COMPLETED.json'
    if final.exists():
        require(RESUME,'Completed job exists. Use a new version rather than overwrite.')
        m=checked_marker(dest,final,sig); require(m['replay']['passed'],'Completed job missing replay pass')
        checked_marker(dest,dest/'SOURCE_SELECTION_COMPLETE.json',sig)
        print(f'[RESUME] {mid} complete; output and probe hashes verified',flush=True)
        return dest
    CFG=dict(cfg); CFG.update({'pretrained':False,'gradient_checkpointing':False,'backbone_fallback':cfg['backbone']})
    model=RimGraphV4(num_domains=2)
    state=torch.load(paths['model_state_dict.pt'],map_location='cpu',weights_only=True)
    require(isinstance(state,dict) and all(torch.is_tensor(v) for v in state.values()),'Expected tensor-only state dict')
    model.load_state_dict(state,strict=True); del state
    model.requires_grad_(False).to(DEVICE).eval()
    # A small test replay verifies checkpoint and forward stage before long extraction.
    # No test labels or scores are used for fitting or selecting any probe.
    # Full external prediction/metrics occur only after source selection is committed.
    probe_test=test.iloc[:2]
    a=extract_features(model,probe_test,'preflight',stage,active,dest,sig)
    ids=a['ids']; b=reference.set_index('sample_id').loc[ids]
    p=native_raw(a); cal=apply_temperature(p,metrics['temperature'])
    errors={'raw_max':float(np.max(np.abs(p-b.prob_raw.to_numpy()))),'cal_max':float(np.max(np.abs(cal-b.prob_calibrated.to_numpy()))),
            'gate_max':float(np.max(np.abs(a['gates']-b[['gate_'+k for k in BRANCHES]].to_numpy()))),
            'vcdr_max':float(np.max(np.abs(np.column_stack([a['vcdr_pred'],a['vcdr_mask']])-b[['vcdr_pred','vcdr_mask']].to_numpy())))}
    require(all(math.isfinite(v) and v<=TOL[k] for k,v in errors.items()),f'{mid}: preflight replay failed {errors}')
    save_json(dest/'preflight.json',{'passed':True,'n':2,**errors}); print('[PREFLIGHT PASS]',mid,errors,flush=True)
    tr=extract_features(model,data['train'],'train',stage,active,dest,sig)
    va=extract_features(model,data['val'],'val',stage,active,dest,sig)
    probes=fit_all(tr,va,plan,dest,sig,mid)
    checked_marker(dest,dest/'SOURCE_SELECTION_COMPLETE.json',sig)
    te=extract_features(model,test,'test',stage,active,dest,sig)
    del model; release_device_cache()
    audit=native_replay(te,reference,metrics); audit['model']=mid
    save_json(dest/'replay.json',audit); print('[REPLAY]',mid,audit,flush=True)
    require(audit['passed'],f'{mid}: full checkpoint replay failed; cached features quarantined, no external metrics accepted')
    valpred=predictions(va,probes,metrics,mid,'val'); testpred=predictions(te,probes,metrics,mid,'test')
    summary,contrasts=summarize_probes(valpred,testpred,mid)
    diag=feature_diagnostics({'train':tr,'val':va,'test':te},mid,active)
    for n,df in [('val_predictions.csv',valpred),('test_predictions.csv',testpred),('summary.csv',summary),('paired_deltas.csv',contrasts),('feature_diagnostics.csv',diag)]: save_csv(dest/n,df)
    outputs=['job.json','preflight.json','replay.json','SOURCE_SELECTION_COMPLETE.json','selection.csv','val_predictions.csv','test_predictions.csv','summary.csv','paired_deltas.csv','feature_diagnostics.csv']
    mark(dest,final,sig,outputs,replay=audit,n_probes=len(probes),n_test=len(te['label']))
    print(f'[COMPLETE] {mid}: {len(probes)} source-trained probes + native reference',flush=True)
    display(summary[(summary.split=='test')&(summary.domain=='pooled')][['probe','auroc','auprc','balanced_accuracy','sensitivity','specificity','brier','nll','ece']].round(4))
    return dest


def export_evidence(root,status,completed):
    save_csv(root/'progress.csv',pd.DataFrame(status))
    names=['run_config.json','input_fingerprints.csv','progress.csv']
    summaries=[]; contrasts=[]; replays=[]; selections=[]; diagnostics=[]
    for mid,dest in completed.items():
        job=read_json(dest/'job.json'); sig=job['signature']; m=checked_marker(dest,dest/'COMPLETED.json',sig)
        checked_marker(dest,dest/'SOURCE_SELECTION_COMPLETE.json',sig)
        for f in m['files']:
            # Selection marker lists model files; never publish serialized models or features in ZIP.
            if not f.endswith(('.pkl','.npz')): names.append(str((dest/f).relative_to(root)))
        names.append(str((dest/'COMPLETED.json').relative_to(root)))
        for p in sorted((dest/'probes').glob('*.csv')): names.append(str(p.relative_to(root)))
        summaries.append(pd.read_csv(dest/'summary.csv')); contrasts.append(pd.read_csv(dest/'paired_deltas.csv'))
        replays.append(read_json(dest/'replay.json')); selections.append(pd.read_csv(dest/'selection.csv')); diagnostics.append(pd.read_csv(dest/'feature_diagnostics.csv'))
    if summaries:
        summary=pd.concat(summaries,ignore_index=True)
        for n,df in [('probe_summary.csv',summary),('paired_deltas.csv',pd.concat(contrasts,ignore_index=True)),('replay_audit.csv',pd.DataFrame(replays)),('selection.csv',pd.concat(selections,ignore_index=True)),('feature_diagnostics.csv',pd.concat(diagnostics,ignore_index=True))]:
            save_csv(root/n,df); names.append(n)
        print('\n=== EXTERNAL EXPLORATORY RESULTS (NOT A SELECTION TABLE) ===')
        display(summary[(summary.split=='test')&(summary.domain=='pooled')][['model','probe','auroc','auprc','balanced_accuracy','sensitivity','specificity','brier','ece']].round(4))
    all_done=len(completed)==len(MODEL_IDS)
    save_json(root/'RUN_STATUS.json',{'status':'COMPLETE' if all_done else 'PARTIAL_OR_FAILED','models':status,'requested_models':MODEL_IDS,'updated':now(),
             'limitations':'Single seed; reused ORIGA is exploratory; no patient clustering; unadjusted bootstrap contrasts; source validation reused for tuning/calibration/threshold.'})
    names.append('RUN_STATUS.json')
    # Distinct per-selection ZIP name: a subset run cannot overwrite full four-model evidence.
    target=root.parent/(root.name+'_'+'-'.join(sorted(MODEL_IDS))+'_LIGHTWEIGHT.zip'); temp=target.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        records=[]
        for f in sorted(set(names)):
            p=root/f; z.write(p,f); records.append({'file':f,'bytes':p.stat().st_size,'sha256':sha_file(p)})
        z.writestr('EXPORT_MANIFEST.json',json.dumps(records,indent=2))
    with zipfile.ZipFile(temp) as z: require(z.testzip() is None,'ZIP CRC failed')
    os.replace(temp,target)
    print('\n=== A3.3 STATUS ==='); display(pd.DataFrame(status))
    print('Result folder:',root,'\nLightweight evidence ZIP:',target,f'({target.stat().st_size/1024**2:.2f} MiB)')
    print('Original A1/A3 checkpoints unchanged. No images saved. PKLs and features remain on Drive.')
    return target,all_done


def main():
    global np,pd,cv2,torch,nn,F,timm,Dataset,DataLoader,DEVICE,CFG,display
    global roc_auc_score,average_precision_score,accuracy_score,balanced_accuracy_score,precision_score,recall_score,f1_score,matthews_corrcoef,confusion_matrix,roc_curve,brier_score_loss,log_loss
    require(MODEL_IDS and len(set(MODEL_IDS))==len(MODEL_IDS) and set(MODEL_IDS)<={'C','E','F','G'},'Choose C/E/F/G only')
    require(EXPERIMENT_VERSION.startswith('a3_3_'),'Use a separate a3_3_ version')
    require(CHUNK_SIZE>=2 and CHUNK_SIZE%2==0,'Chunk size must be even')
    require(len(C_GRID)>0 and len(set(C_GRID))==len(C_GRID) and all(math.isfinite(c) and c>0 for c in C_GRID),'Invalid C grid')
    require(BOOTSTRAP_DRAWS>=100,'Use at least 100 bootstrap draws')
    from google.colab import files
    from IPython.display import display
    import numpy as np,pandas as pd,cv2,torch,torch.nn as nn,torch.nn.functional as F
    from torch.utils.data import Dataset,DataLoader
    from sklearn.metrics import roc_auc_score,average_precision_score,accuracy_score,balanced_accuracy_score,precision_score,recall_score,f1_score,matthews_corrcoef,confusion_matrix,roc_curve,brier_score_loss,log_loss
    import sklearn,scipy
    from threadpoolctl import threadpool_limits
    if importlib.util.find_spec('timm') is None: subprocess.check_call([sys.executable,'-m','pip','install','-q','timm==1.0.31'])
    if importlib.util.find_spec('kagglehub') is None: subprocess.check_call([sys.executable,'-m','pip','install','-q','kagglehub'])
    import timm
    DEVICE=configure_device(); nthreads=max(1,min(CPU_THREADS,len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 1)))
    runtime={'python':platform.python_version(),'torch':str(torch.__version__),'timm':timm.__version__,'numpy':np.__version__,'pandas':pd.__version__,
             'opencv':cv2.__version__,'sklearn':sklearn.__version__,'scipy':scipy.__version__,'device':DEVICE.type,'cpu_arch':platform.machine(),
             'cpu_threads':nthreads,'gpu':torch.cuda.get_device_name(0) if DEVICE.type=='cuda' else None,'cuda':str(torch.version.cuda),
             'cudnn':torch.backends.cudnn.version() if DEVICE.type=='cuda' else None,'tf32_cudnn':torch.backends.cudnn.allow_tf32 if DEVICE.type=='cuda' else None,
             'tf32_matmul':torch.backends.cuda.matmul.allow_tf32 if DEVICE.type=='cuda' else None,'batch_size':2,'precision':'FP32'}
    print('='*72+'\nGLAUCOMMA V4.5-A3.3 | FROZEN REPRESENTATION PROBES\n'+'='*72)
    print(runtime); print('[PLAN]',{m:list(probe_plan(MODELS[m][2])) for m in MODEL_IDS},flush=True)
    print('[CPU] Feature extraction is much larger than A3; resume after each committed shard. Only logistic probes are fitted.',flush=True)
    mount=safe_mount(); home=mount/'MyDrive'/'Glaucomma_RimGraphDG'; original=home/'rimgraph_ablation_v1'
    require(original.is_dir(),f'Missing original run: {original}')
    manpath=original/'artifact_manifest.csv'; require(sha_file(manpath)==A1_MANIFEST_SHA,'Original manifest differs from verified A1')
    man=pd.read_csv(manpath); require(man.file.is_unique,'Duplicate manifest paths'); manifest=man.set_index('file').to_dict('index')
    cfgp,cfgh=verified_path(original,manifest,'config.json'); cfg=read_json(cfgp); CFG=dict(cfg)
    require(cfg['image_size']==320 and cfg['batch_size']==2 and cfg['num_sectors']==12 and cfg['feature_dim']==FEATURE_DIM,'Original model configuration mismatch')
    source_hash=prepare_source(); require(source_hash==PRIOR_A3['source_hash'],'Patched definitions differ from verified A3')
    saved={}; split_hashes={}
    for split in ('train','val','test'):
        p,h=verified_path(original,manifest,FOLD_REL/(split+'_split.csv')); split_hashes[split]=h
        saved[split]=pd.read_csv(p,dtype={'image_key':str,'fingerprint':str})
    validate_splits(saved)
    require(cfgh==PRIOR_A3['source_config_sha256'] and split_hashes['test']==PRIOR_A3['split_sha256'],'A1 source config or test split differs from A3')
    dataset=find_data_root(saved['test']); data={}; records=[]
    for split in ('train','val'): data[split],r=relocate_source(saved[split],dataset,split); records.extend(r)
    data['test'],test_records=relocate(saved['test'],dataset)
    require(stable_hash(test_records)==PRIOR_A3['current_input_sha256'],'Current ORIGA bytes differ from audited A3')
    records.extend([{'split':'test','source':'ORIGA',**r} for r in test_records])
    print('[PASS] Exact saved splits, no cross-split source/image-key or saved fingerprint overlap; ORIGA current bytes match A3. Source current bytes recorded (not historical SHA256).',flush=True)
    # Model list is intentionally omitted from root signature: run E/F now, C/G later.
    settings={'protocol':PROTOCOL,'version':EXPERIMENT_VERSION,'revision':REVISION,'patched_source_hash':source_hash,'manifest_sha256':A1_MANIFEST_SHA,
              'config_sha256':cfgh,'split_hashes':split_hashes,'all_current_input_hash':stable_hash(records),'test_current_input_hash':stable_hash(test_records),
              'runtime':runtime,'chunk_size':CHUNK_SIZE,'C_grid':sorted(C_GRID),'bootstrap_draws':BOOTSTRAP_DRAWS,'seed':SEED,'tolerances':TOL,
              'selection':'source macro AUROC, ties strongest L2; source validation pooled NLL temperature and Youden threshold','solver':'StandardScaler + unweighted L2 logistic LBFGS, max_iter=3000 tol=1e-7','plans':{m:probe_plan(MODELS[m][2]) for m in ['C','E','F','G']}}
    sig=stable_hash(settings); root=home/f'rimgraph_{EXPERIMENT_VERSION}_{sig[:12]}'
    if root.exists() and not RESUME: raise RuntimeError('Run already exists; choose a new version instead of overwriting')
    root.mkdir(parents=True,exist_ok=True)
    if (root/'run_config.json').exists(): require(read_json(root/'run_config.json')==settings,'Run signature collision')
    else: save_json(root/'run_config.json',settings)
    save_csv(root/'input_fingerprints.csv',pd.DataFrame(records)); print('A3.3 Drive output:',root,flush=True)
    completed={}; status=[]
    with threadpool_limits(limits=nthreads):
        for mid in MODEL_IDS:
            print('\n'+'-'*60+'\nMODEL '+mid+' | '+MODELS[mid][0],flush=True)
            try:
                dest=run_model(mid,original,manifest,data,root,sig,cfg); completed[mid]=dest
                status.append({'model':mid,'status':'COMPLETE','folder':dest.name})
            except Exception as exc:
                import traceback
                traceback.print_exc(); status.append({'model':mid,'status':'ERROR','error':str(exc)})
            save_csv(root/'progress.csv',pd.DataFrame(status)); release_device_cache()
    zip_path,done=export_evidence(root,status,completed)
    if AUTO_DOWNLOAD: files.download(str(zip_path))
    if done: print('[PASS] Requested models completed. Upload lightweight ZIP; no checkpoint upload needed.')
    else: print('[ACTION] Upload partial ZIP or error log. Rerun unchanged to resume verified shards.')


if __name__=='__main__':
    main()
