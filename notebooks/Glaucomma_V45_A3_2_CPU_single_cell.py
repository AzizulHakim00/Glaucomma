# ================================================================
# GLAUCOMMA V4.5-A3.2 | C/G FROZEN INTERVENTIONS | ONE COLAB CELL
# No training. Original A1 and completed E/F A3 artifacts are read-only.
# Resume at committed inference chunks; no retinal image output.
# ================================================================
# ------------------------ USER SETTINGS -------------------------
MODEL_IDS = ['C', 'G']           # Extend completed E/F A3; do not rerun E/F
DEVICE_MODE = 'cpu'              # 'cpu', 'auto', or 'cuda'
CPU_THREADS = 4                  # capped at available logical CPUs
RESUME = True
EXPORT_MODEL_PKL = ['C']          # G already has an original A1 PKL; add G to duplicate it
BOOTSTRAP_DRAWS = 1000            # exploratory paired 95% intervals
PERTURB_RADII = [1, 2]           # pixels on the 80x80 predicted probability map
CHUNK_SIZE = 32                  # committed after each 32 images
DATA_ROOT_OVERRIDE = ''          # leave blank, or exact dataset root
AUTO_DOWNLOAD = True             # small CSV/JSON ZIP, no model weights/images
EXPERIMENT_VERSION = 'a3_2_v1'  # separate output; device/runtime included in signature
# ---------------------------------------------------------------
import ast, os, sys, json, math, time, hashlib, re, shutil, tempfile, pickle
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
PROTOCOL = 'a3-frozen-soft-morphology-v1-cpu-compatible'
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

def soft_erode(x,r): return -F.max_pool2d(-x,2*r+1,stride=1,padding=r)
def soft_dilate(x,r): return F.max_pool2d(x,2*r+1,stride=1,padding=r)
def shift_x(x,dx):
    if dx>0: return F.pad(x,(dx,0,0,0))[...,:x.shape[-1]]
    if dx<0: return F.pad(x,(0,-dx,0,0))[...,-dx:]
    return x.clone()

def force_weights(g,active,uniform=False):
    mask=torch.zeros_like(g); mask[:,active]=1
    w=mask if uniform else g*mask
    mass=w.sum(1,keepdim=True)
    valid=mass.squeeze(1)>EPS
    return w/mass.clamp_min(EPS),valid,mass.squeeze(1)

def condition_plan(active):
    plan=['I01_original','I02_global_only']
    anatomical=[i for i in active if i!=0]
    if anatomical:
        plan+=['I03_anatomy_renorm','I03b_anatomy_uniform']
        for i,n in [(2,'I04_remove_graph'),(1,'I05_remove_roi'),(3,'I06_remove_struct')]:
            if i in active: plan.append(n)
        plan.append('I07_uniform_active')
        for r in PERTURB_RADII:
            for condition in ('I08_cup_erode','I09_cup_dilate','I10_disc_shift_left','I10_disc_shift_right'):
                for mode in ('frozen','adaptive'): plan.append(f'{condition}_r{r}_{mode}')
    return plan

def rebuild(model,out,disc,cup,stage):
    p1=out['a3_p1']; fg=out['a3_stack'][:,0]; q=out['gate_context'].unsqueeze(1)
    local_raw,_=model._roi_pool(p1,disc)
    nodes,struct,vcdr=model._polar_graph(p1,disc,cup)
    z,_=model.gat1(nodes,model.adjacency); z,_=model.gat2(z,model.adjacency)
    fl=model.local_proj(local_raw); fr=model.graph_proj(z.mean(1))
    if stage in {'vcdr_only','sector_vcdr'}:
        selected=torch.zeros_like(struct); selected[:,3]=struct[:,3]
        if stage=='sector_vcdr': selected[:,5:]=struct[:,5:]
        struct=selected; fr=torch.zeros_like(fr)
    fs=model.struct_proj(struct)
    stack=torch.stack([fg,fl,fr,fs],dim=1)
    if stage=='global_seg':
        gates=torch.zeros_like(out['gates']); gates[:,0]=1
    else:
        logits=model.gate(torch.cat([fg,fl,fr,fs,q],dim=1))
        if stage in {'anatomy','vcdr_only','sector_vcdr'}: logits[:,2]=-1e4
        gates=torch.softmax(logits,dim=1)
    return stack,gates,vcdr

def make_rows(model,batch,out,stage,active,temperature):
    # Each branch intervention is on fixed representations, after gate logits.
    # Morphological interventions recompute dependent ROI/graph/structural features.
    stack=out['a3_stack']; g=out['gates']; n=len(g); dev=g.device
    d=torch.sigmoid(out['seg_small'][:,0:1]); c=torch.sigmoid(out['seg_small'][:,1:2])*d
    ref_stack,ref_g,ref_v=rebuild(model,out,d,c,stage)
    err=max((ref_stack-stack).abs().max().item(),(ref_g-g).abs().max().item(),(ref_v-out['vcdr_mask']).abs().max().item())
    require(err<=TOL['rebuild_max'],f'Unperturbed anatomy rebuild mismatch: {err}')
    all_ok=torch.ones(n,device=dev,dtype=torch.bool); one=torch.ones(n,device=dev)
    rows=[]
    def emit(name,st,w,valid,mass,dd,cc,vm,base=False):
        fused=(st*w.unsqueeze(-1)).sum(1)
        logits=out['logit'] if base else model.classifier(fused).squeeze(1)
        vp=out['vcdr_reg'] if base else model.vcdr_head(fused).squeeze(1)
        raw=torch.sigmoid(logits).cpu().numpy(); cal=apply_temperature(raw,temperature)
        # Native output and all derived values are checked before committing.
        arrays=[logits,st,w,vm,vp,dd,cc]
        require(all(torch.isfinite(t).all().item() for t in arrays),f'Nonfinite tensors: {name}')
        norms=st.norm(dim=-1); weighted=norms*w.abs()
        base_d=d.sum((1,2,3)).clamp_min(EPS); base_c=c.sum((1,2,3)).clamp_min(EPS)
        common={'logit':logits,'vcdr_pred':vp,'vcdr_mask':vm,'retained_gate_mass':mass,
                'disc_mass_ratio':dd.sum((1,2,3))/base_d,'cup_mass_ratio':cc.sum((1,2,3))/base_c,
                'disc_change_mae':(dd-d).abs().mean((1,2,3)),'cup_change_mae':(cc-c).abs().mean((1,2,3)),
                'gt_vcdr':batch['vcdr'].to(dev),'gt_vcdr_valid':batch['vcdr_valid'].to(dev)}
        common.update({f'gate_{b}':w[:,i] for i,b in enumerate(BRANCHES)})
        common.update({f'norm_{b}':norms[:,i] for i,b in enumerate(BRANCHES)})
        common.update({f'weighted_norm_{b}':weighted[:,i] for i,b in enumerate(BRANCHES)})
        cpu={k:v.detach().cpu().numpy() for k,v in common.items()}; valid_cpu=valid.cpu().numpy()
        for j in range(n):
            ok=bool(valid_cpu[j]); row={'sample_id':image_id(batch['path'][j]),'label':int(batch['label'][j]),
                'condition':name,'valid':int(ok),'prob_raw':float(raw[j]) if ok else np.nan,
                'prob_calibrated':float(cal[j]) if ok else np.nan,'rebuild_max_error':err}
            row.update({k:float(v[j]) for k,v in cpu.items()})
            if not ok:
                for k in ['logit','vcdr_pred']+[f'gate_{b}' for b in BRANCHES]+[f'weighted_norm_{b}' for b in BRANCHES]: row[k]=np.nan
            rows.append(row)
    emit('I01_original',stack,g,all_ok,one,d,c,out['vcdr_mask'],True)
    w,ok,m=force_weights(g,[0],True); emit('I02_global_only',stack,w,ok,g[:,0],d,c,out['vcdr_mask'])
    anatomy=[i for i in active if i!=0]
    if anatomy:
        w,ok,m=force_weights(g,anatomy); emit('I03_anatomy_renorm',stack,w,ok,m,d,c,out['vcdr_mask'])
        w,ok,_=force_weights(g,anatomy,True); emit('I03b_anatomy_uniform',stack,w,ok,g[:,anatomy].sum(1),d,c,out['vcdr_mask'])
        for i,name in [(2,'I04_remove_graph'),(1,'I05_remove_roi'),(3,'I06_remove_struct')]:
            if i not in active: continue
            w,ok,m=force_weights(g,[a for a in active if a!=i]); emit(name,stack,w,ok,m,d,c,out['vcdr_mask'])
        w,ok,m=force_weights(g,active,True); emit('I07_uniform_active',stack,w,ok,one,d,c,out['vcdr_mask'])
        for r in PERTURB_RADII:
            variants=[('I08_cup_erode',d,soft_erode(c,r)),('I09_cup_dilate',d,soft_dilate(c,r)),
                      ('I10_disc_shift_left',shift_x(d,-r),c),('I10_disc_shift_right',shift_x(d,r),c)]
            for name,dd,cc in variants:
                dd=dd.clamp(0,1); cc=torch.minimum(cc.clamp(0,1),dd)
                st,adaptive,vm=rebuild(model,out,dd,cc,stage)
                emit(f'{name}_r{r}_frozen',st,g,all_ok,one,dd,cc,vm)
                emit(f'{name}_r{r}_adaptive',st,adaptive,all_ok,one,dd,cc,vm)
    return rows

def validate_chunk(df,ids,labels,conditions):
    require(len(df)==len(ids)*len(conditions),'Chunk row count mismatch')
    require(not df.duplicated(['sample_id','condition']).any(),'Duplicate chunk prediction')
    require(set(df.sample_id)==set(ids) and set(df.condition)==set(conditions),'Chunk keys mismatch')
    require(df.groupby('sample_id').condition.nunique().eq(len(conditions)).all(),'Incomplete conditions')
    expected=dict(zip(ids,labels))
    require((df.label==df.sample_id.map(expected)).all(),'Chunk labels mismatch')
    require(df.valid.isin([0,1]).all(),'Invalid validity flag')
    ok=df.valid.eq(1); require(np.isfinite(df.loc[ok,['prob_raw','prob_calibrated','logit']]).all().all(),'Nonfinite valid predictions')
    require(df.loc[ok,'prob_raw'].between(0,1).all() and df.loc[ok,'prob_calibrated'].between(0,1).all(),'Probability outside [0,1]')
    require(df.loc[~ok,'prob_raw'].isna().all(),'Invalid rows must not contain probabilities')
    require(df[df.condition=='I01_original'].valid.eq(1).all(),'Native prediction invalid')

def early_replay_check(df,reference):
    a=df[df.condition=='I01_original'].set_index('sample_id').sort_index()
    b=reference.set_index('sample_id').loc[a.index]
    require(a.label.equals(b.label),'Early replay label mismatch')
    cols={ 'raw_max':['prob_raw'], 'cal_max':['prob_calibrated'],
           'gate_max':[f'gate_{k}' for k in BRANCHES], 'vcdr_max':['vcdr_pred','vcdr_mask'] }
    errors={k:float((a[v]-b[v]).abs().max().max()) for k,v in cols.items()}
    return {'passed':all(math.isfinite(v) and v<=TOL[k] for k,v in errors.items()), 'n':len(a),**errors}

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

def paired_ci(y,base,other,draws):
    counts=bootstrap_counts(y,draws)
    a,p=weighted_rank_metrics(y,base,counts); b,q=weighted_rank_metrics(y,other,counts)
    return (*np.percentile(b-a,[2.5,97.5]),*np.percentile(q-p,[2.5,97.5]))

def summarize(df,metrics,model_id,only_condition=None):
    ref=df[df.condition=='I01_original'].set_index('sample_id').sort_index()
    rows=[]
    for name,g in df.groupby('condition',sort=False):
        if only_condition is not None and name!=only_condition: continue
        g=g.set_index('sample_id').sort_index(); require(g.index.equals(ref.index) and g.label.equals(ref.label),'Summary alignment failed')
        valid=g.valid.eq(1); row={'model':model_id,'condition':name,'n_total':len(g),'n_valid':int(valid.sum()),
                                  'coverage':float(valid.mean()),'temperature_fixed':float(metrics['temperature']),
                                  'threshold_fixed':float(metrics['threshold'])}
        if valid.any():
            q=g.loc[valid]
            row.update({f'mean_{k}':float(q[k].mean()) for k in ['retained_gate_mass','disc_mass_ratio','cup_mass_ratio','disc_change_mae','cup_change_mae']+[f'gate_{b}' for b in BRANCHES]+[f'norm_{b}' for b in BRANCHES]+[f'weighted_norm_{b}' for b in BRANCHES]})
            row['mean_abs_logit_change']=float((q.logit-ref.loc[valid,'logit']).abs().mean())
            v=q.gt_vcdr_valid.eq(1)
            row['n_vcdr_gt']=int(v.sum())
            if v.any():
                row['vcdr_mask_mae_vs_annotation']=float((q.loc[v,'vcdr_mask']-q.loc[v,'gt_vcdr']).abs().mean())
                row['vcdr_reg_mae_vs_annotation']=float((q.loc[v,'vcdr_pred']-q.loc[v,'gt_vcdr']).abs().mean())
        # Do not compare AUROC on silently reduced subsets.
        if valid.all():
            y=g.label.values; p=g.prob_calibrated.values; b=ref.prob_calibrated.values
            row.update(classification_metrics(y,p,float(metrics['threshold'])))
            row['delta_auroc']=float(roc_auc_score(y,p)-roc_auc_score(y,b))
            row['delta_auprc']=float(average_precision_score(y,p)-average_precision_score(y,b))
            if name=='I01_original': ci=(0.,0.,0.,0.)
            else: ci=paired_ci(y,b,p,BOOTSTRAP_DRAWS)
            row.update(dict(zip(['delta_auc_ci_low','delta_auc_ci_high','delta_ap_ci_low','delta_ap_ci_high'],map(float,ci))))
        rows.append(row)
        print(f'[STATS] {model_id} {name}: coverage={row["coverage"]:.3f}, AUC={row.get("auroc",float("nan")):.4f}',flush=True)
    return pd.DataFrame(rows)

def verified_path(root,manifest,rel):
    key=str(rel); require(key in manifest,f'Original manifest has no record for {key}')
    path=root/key; require(path.is_file(),f'Missing original artifact: {path}')
    record=manifest[key]; require(path.stat().st_size==int(record['size_bytes']),f'Original size mismatch: {key}')
    actual=sha_file(path); require(actual==record['sha256'],f'Original SHA256 mismatch: {key}')
    return path,actual

def export_weights(path,state,cfg,model_id,weight_hash):
    # Portable NumPy state dict; do not unpickle untrusted files.
    tmp=path.with_name(path.name+'.tmp')
    with open(tmp,'wb') as f:
        pickle.dump({'architecture':'RimGraphV4','model_id':model_id,'source_revision':REVISION,
                     'source_state_sha256':weight_hash,'config':cfg,
                     'inference_stage':MODELS[model_id][1],'num_domains':2,
                     'state_dict':{k:v.detach().cpu().numpy() for k,v in state.items()}},f,pickle.HIGHEST_PROTOCOL)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)

def run_model(mid,original,manifest,test,run_dir,input_signature,base_cfg,runtime):
    global CFG
    name,stage,active=MODELS[mid]; rel=FOLD_REL/name
    conditions=condition_plan(active)
    weight,wh=verified_path(original,manifest,rel/'model_state_dict.pt')
    reference_path,rh=verified_path(original,manifest,rel/'test_predictions.csv')
    metrics_path,mh=verified_path(original,manifest,rel/'metrics.json')
    completion_path,ch=verified_path(original,manifest,rel/'COMPLETED.json')
    info_path,ih=verified_path(original,manifest,rel/'model_info.json')
    metrics=read_json(metrics_path); complete=read_json(completion_path); info=read_json(info_path)
    require(info['experiment_signature']==complete['experiment_signature'] and info['model_name']==name,'Original identity mismatch')
    require(metrics['model_type']==name and int(metrics['seed'])==SEED and metrics['held_out_source']=='ORIGA','Original metrics identity mismatch')
    require(float(metrics['temperature'])>0,'Invalid original temperature')
    reference=pd.read_csv(reference_path); reference['sample_id']=reference.path.map(image_id)
    require(reference.sample_id.is_unique and len(reference)==650,'Invalid original prediction manifest')
    require(set(reference.source)=={'ORIGA'} and set(reference.model_type)=={name} and set(reference.seed)=={SEED},'Original prediction identity mismatch')
    ref=reference.set_index('sample_id'); current=test.set_index('sample_id')
    require(set(ref.index)==set(current.index) and ref.label.sort_index().equals(current.label.sort_index()),'Original predictions not aligned to saved split')
    require(np.isfinite(reference[['prob_raw','prob_calibrated','vcdr_pred','vcdr_mask']+[f'gate_{b}' for b in BRANCHES]]).all().all(),'Original predictions nonfinite')
    sig=stable_hash({'input':input_signature,'model':name,'stage':stage,'weights':wh,'predictions':rh,'metrics':mh,'completion':ch,'info':ih,'conditions':conditions})
    dest=run_dir/f'{mid}_{sig[:12]}'; dest.mkdir(parents=True,exist_ok=True)
    shard_dir=dest/'chunks'; shard_dir.mkdir(exist_ok=True)
    record={'model':mid,'signature':sig,'model_name':name,'stage':stage,'weights_sha256':wh,'conditions':conditions,'runtime':runtime}
    config_path=dest/'job.json'
    if config_path.exists(): require(read_json(config_path)==record,'Saved job identity mismatch')
    else: save_json(config_path,record)
    marker=dest/'COMPLETED.json'; outpath=dest/'summary.csv'; predpath=dest/'predictions.csv'
    if not RESUME and marker.exists():
        raise RuntimeError('Completed output exists. Use a new EXPERIMENT_VERSION rather than overwrite it.')
    if RESUME and marker.exists():
        m=read_json(marker)
        require(m['signature']==sig and all((dest/f).is_file() and sha_file(dest/f)==h for f,h in m['files'].items()),'Completed output integrity mismatch; inspect rather than overwrite')
        require(m['replay']['passed'],'Saved completion missing replay pass')
        if mid in EXPORT_MODEL_PKL and not (dest/'model.pkl').exists():
            state=torch.load(weight,map_location='cpu',weights_only=True); export_weights(dest/'model.pkl',state,base_cfg,mid,wh); del state
            m['files']['model.pkl']=sha_file(dest/'model.pkl'); save_json(marker,m)
        print(f'[RESUME] {mid} already complete and verified')
        return {'model':mid,'status':'COMPLETE','folder':dest.name},dest
    CFG=dict(base_cfg); CFG.update({'pretrained':False,'gradient_checkpointing':False,'backbone_fallback':base_cfg['backbone']})
    model=RimGraphV4(num_domains=2)
    state=torch.load(weight,map_location='cpu',weights_only=True)
    require(isinstance(state,dict) and all(torch.is_tensor(v) for v in state.values()),'Expected tensor-only exported state dict')
    model.load_state_dict(state,strict=True); model.requires_grad_(False).to(DEVICE).eval()
    del state
    all_parts=[]
    for start in range(0,len(test),CHUNK_SIZE):
        end=min(start+CHUNK_SIZE,len(test)); subset=test.iloc[start:end]
        part=shard_dir/f'{start:04d}_{end:04d}.csv'; flag=part.with_suffix('.json')
        ids=subset.sample_id.tolist(); labels=subset.label.tolist()
        if RESUME and flag.exists() and part.exists():
            meta=read_json(flag)
            if meta.get('signature')==sig and meta.get('sha256')==sha_file(part):
                df=pd.read_csv(part); validate_chunk(df,ids,labels,conditions); all_parts.append(df)
                print(f'[RESUME] {mid} {end}/650',flush=True); continue
        loader=DataLoader(GlaucomaDataset(subset,train=False,seed=SEED,domain_map={'ORIGA':0}),batch_size=2,shuffle=False,num_workers=0)
        rows=[]
        with torch.no_grad():
            for batch in loader:
                x=batch['image'].to(DEVICE)
                out=model(x,stage=stage,grl_lambda=0.0)
                rows.extend(make_rows(model,batch,out,stage,active,float(metrics['temperature'])))
        df=pd.DataFrame(rows); validate_chunk(df,ids,labels,conditions)
        # Stop early on a numerical mismatch that would necessarily fail full replay.
        early=early_replay_check(df,reference)
        if not early['passed']:
            early.update({'model':mid,'start':start,'end':end,'device':DEVICE.type,'scope':'chunk_only'})
            save_json(dest/'replay.json',early)
            print('[EARLY REPLAY FAIL]',json.dumps(early),flush=True)
            return {'model':mid,'status':'REPLAY_FAILED','folder':dest.name},dest
        if start==0: print('[EARLY REPLAY PASS]',mid,early,flush=True)
        save_csv(part,df); save_json(flag,{'signature':sig,'sha256':sha_file(part),'n':len(df)})
        all_parts.append(df); print(f'[INFERENCE] {mid} {end}/650 committed to Drive',flush=True)
    del model; release_device_cache()
    df=pd.concat(all_parts,ignore_index=True); validate_chunk(df,test.sample_id.tolist(),test.label.tolist(),conditions)
    audit=replay_check(df,reference,metrics); audit['model']=mid
    save_json(dest/'replay.json',audit)
    print('[REPLAY]',mid,'PASS' if audit['passed'] else 'FAIL',json.dumps(audit),flush=True)
    if not audit['passed']:
        # Counterfactual shards stay quarantined; never publish metrics as results.
        return {'model':mid,'status':'REPLAY_FAILED','folder':dest.name},dest
    # Summaries are committed only after the replay gate. Save each condition
    # separately so interruption during CPU bootstrap is also resumable.
    stats_dir=dest/'stats'; stats_dir.mkdir(exist_ok=True); stats=[]
    for condition in conditions:
        sp=stats_dir/(condition+'.csv'); sm=sp.with_suffix('.json')
        if RESUME and sp.exists() and sm.exists():
            meta=read_json(sm)
            if meta.get('signature')==sig and meta.get('sha256')==sha_file(sp):
                stats.append(pd.read_csv(sp)); continue
        subset=df[df.condition.isin(['I01_original',condition])]
        s=summarize(subset,metrics,mid,only_condition=condition)
        save_csv(sp,s); save_json(sm,{'signature':sig,'sha256':sha_file(sp)})
        stats.append(s)
    summary=pd.concat(stats,ignore_index=True)
    save_csv(outpath,summary); save_csv(predpath,df)
    if mid in EXPORT_MODEL_PKL:
        state=torch.load(weight,map_location='cpu',weights_only=True)
        export_weights(dest/'model.pkl',state,base_cfg,mid,wh); del state
    files={f:sha_file(dest/f) for f in ['summary.csv','predictions.csv','replay.json','job.json']}
    if (dest/'model.pkl').exists(): files['model.pkl']=sha_file(dest/'model.pkl')
    save_json(marker,{'signature':sig,'replay':audit,'files':files,'completed_at':now()})
    print(f'[COMPLETE] {mid} | {len(conditions)} conditions | {len(df)} rows',flush=True)
    return {'model':mid,'status':'COMPLETE','folder':dest.name},dest

def export_small(run_dir,statuses,folders):
    from IPython.display import display
    status=pd.DataFrame(statuses); save_csv(run_dir/'progress.csv',status)
    replay=[]; summaries=[]; names=['progress.csv','run_config.json','input_fingerprints.csv']
    for info,dest in zip(statuses,folders):
        if dest is None: continue
        for f in ['job.json','replay.json']:
            if (dest/f).exists(): names.append(str((dest/f).relative_to(run_dir)))
        if (dest/'replay.json').exists(): replay.append(read_json(dest/'replay.json'))
        if info['status']=='COMPLETE':
            summaries.append(pd.read_csv(dest/'summary.csv'))
            for f in ['summary.csv','predictions.csv','COMPLETED.json']: names.append(str((dest/f).relative_to(run_dir)))
    if replay:
        rep=pd.DataFrame(replay); save_csv(run_dir/'replay_audit.csv',rep); names.append('replay_audit.csv')
        print('\n=== REPLAY AUDIT ==='); display(rep.round(6))
    if summaries:
        s=pd.concat(summaries,ignore_index=True); save_csv(run_dir/'intervention_summary.csv',s); names.append('intervention_summary.csv')
        print('\n=== ALL VALID INTERVENTIONS ===')
        show=['model','condition','coverage','auroc','auprc','delta_auroc','delta_auc_ci_low','delta_auc_ci_high','delta_auprc','sensitivity','specificity','mean_abs_logit_change']
        display(s.reindex(columns=show).round(4))
    all_done=len(statuses)==len(MODEL_IDS) and all(x['status']=='COMPLETE' for x in statuses)
    save_json(run_dir/'RUN_STATUS.json',{'status':'COMPLETE' if all_done else 'PARTIAL_OR_FAILED','models':statuses,'updated':now(),
              'interpretation':'Exploratory ORIGA inference interventions, not clinical validation or causal training evidence.'})
    names.append('RUN_STATUS.json')
    zip_path=run_dir.parent/(run_dir.name+'_LIGHTWEIGHT.zip'); tmp=zip_path.with_suffix('.zip.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        manifest=[]
        for f in sorted(set(names)):
            path=run_dir/f; z.write(path,f); manifest.append({'file':f,'bytes':path.stat().st_size,'sha256':sha_file(path)})
        z.writestr('EXPORT_MANIFEST.json',json.dumps(manifest,indent=2))
    with zipfile.ZipFile(tmp) as z: require(z.testzip() is None,'Evidence ZIP CRC failure')
    os.replace(tmp,zip_path)
    print('\n=== A3.2 STATUS ==='); display(status)
    print('Result folder:',run_dir,'\nEvidence ZIP:',zip_path,f'({zip_path.stat().st_size/1024**2:.2f} MiB)')
    print('All original A1 models/checkpoints unchanged. No fundus images saved.')
    return zip_path,all_done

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

def main():
    global np,pd,cv2,torch,nn,F,timm,Dataset,DataLoader,DEVICE,CFG
    global roc_auc_score,average_precision_score,accuracy_score,balanced_accuracy_score,precision_score,recall_score,f1_score,matthews_corrcoef,confusion_matrix,roc_curve,brier_score_loss,log_loss
    require(MODEL_IDS and len(set(MODEL_IDS))==len(MODEL_IDS) and set(MODEL_IDS)<=set(MODELS),'Invalid MODEL_IDS; B-G supported')
    require(EXPERIMENT_VERSION.startswith('a3_2_'), 'Use an a3_2_ experiment version to keep A3.2 separate from earlier results.')
    require(set(EXPORT_MODEL_PKL)<=set(MODELS),'Invalid PKL export selection')
    require(CHUNK_SIZE>=2 and CHUNK_SIZE%2==0,'CHUNK_SIZE must be a positive even number to preserve original batch grouping')
    require(BOOTSTRAP_DRAWS>=100 and PERTURB_RADII and len(set(PERTURB_RADII))==len(PERTURB_RADII) and all(isinstance(r,int) and 1<=r<=5 for r in PERTURB_RADII),'Invalid bootstrap/perturbation settings')
    from google.colab import files
    import numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.nn.functional as F
    from torch.utils.data import Dataset,DataLoader
    from sklearn.metrics import roc_auc_score,average_precision_score,accuracy_score,balanced_accuracy_score,precision_score,recall_score,f1_score,matthews_corrcoef,confusion_matrix,roc_curve,brier_score_loss,log_loss
    import sklearn
    # Match original timm version when installing; avoid replacing a working Torch/CUDA stack.
    if importlib.util.find_spec('timm') is None: subprocess.check_call([sys.executable,'-m','pip','install','-q','timm==1.0.31'])
    if importlib.util.find_spec('kagglehub') is None: subprocess.check_call([sys.executable,'-m','pip','install','-q','kagglehub'])
    import timm
    DEVICE=configure_device()
    is_cuda=DEVICE.type=='cuda'
    runtime={'python':platform.python_version(),'torch':str(torch.__version__),'timm':timm.__version__,'numpy':np.__version__,
             'pandas':pd.__version__,'opencv':cv2.__version__,'sklearn':sklearn.__version__,
             'device':DEVICE.type,'cpu_threads':torch.get_num_threads() if not is_cuda else None,
             'cpu_arch':platform.machine() if not is_cuda else None,
             'gpu':torch.cuda.get_device_name(0) if is_cuda else None,'cuda':str(torch.version.cuda) if is_cuda else None,
             'cudnn':torch.backends.cudnn.version() if is_cuda else None,
             'tf32_cudnn':torch.backends.cudnn.allow_tf32 if is_cuda else None,
             'tf32_matmul':torch.backends.cuda.matmul.allow_tf32 if is_cuda else None,'precision':'FP32','batch_size':2}
    print(f'[DEVICE] {DEVICE.type.upper()} | No training | FP32',flush=True)
    if not is_cuda: print('[CPU] Full frozen inference may be substantially slower than T4. Results are stored after every chunk.',flush=True)
    print('='*68+'\nGLAUCOMMA V4.5-A3.2 | C/G FROZEN INTERVENTIONS | NO TRAINING\n'+'='*68)
    print(runtime)
    mount=safe_mount(); root=mount/'MyDrive'/'Glaucomma_RimGraphDG'; original=root/'rimgraph_ablation_v1'
    require(original.is_dir(),f'Original A1 run missing: {original}')
    manifest_path=original/'artifact_manifest.csv'; require(sha_file(manifest_path)==A1_MANIFEST_SHA,'A1 artifact manifest differs from uploaded evidence; use the original completed run, do not bypass this check.')
    man=pd.read_csv(manifest_path); require(man.file.is_unique,'Duplicate original manifest paths'); manifest=man.set_index('file').to_dict('index')
    cfgp,cfgh=verified_path(original,manifest,'config.json'); base_cfg=read_json(cfgp); CFG=dict(base_cfg)
    split,split_hash=verified_path(original,manifest,FOLD_REL/'test_split.csv')
    require(base_cfg['image_size']==320 and base_cfg['batch_size']==2 and base_cfg['num_sectors']==12,'Original model configuration mismatch')
    source_hash=prepare_source()
    saved=pd.read_csv(split,dtype={'image_key':str,'fingerprint':str}); data_root=find_data_root(saved)
    test,records=relocate(saved,data_root)
    input_hash=stable_hash(records)
    require(source_hash==PRIOR_A3['source_hash'],'Patched model source differs from verified E/F A3; stop before inference.')
    require(input_hash==PRIOR_A3['current_input_sha256'],'Image/mask bytes or identity records differ from E/F A3; stop rather than mix input versions.')
    require(cfgh==PRIOR_A3['source_config_sha256'] and split_hash==PRIOR_A3['split_sha256'],'A1 config or split differs from E/F A3.')
    same_design=(PERTURB_RADII==PRIOR_A3['perturb_radii'] and BOOTSTRAP_DRAWS==PRIOR_A3['bootstrap_draws'] and SEED==PRIOR_A3['seed'])
    print('[CROSS-RUN PROVENANCE] PASS: identical patched source, saved split and current image/mask bytes as E/F A3.',flush=True)
    if not same_design: print('[DESIGN WARNING] Perturbation/statistical settings differ from original E/F; report separately.',flush=True)
    print('[PLAN]', {mid:len(condition_plan(MODELS[mid][2])) for mid in MODEL_IDS}, 'conditions per model',flush=True)
    settings={'protocol':PROTOCOL,'experiment_version':EXPERIMENT_VERSION,'revision':REVISION,'source_hash':source_hash,
              'prior_a3':PRIOR_A3,'same_intervention_settings_as_prior':same_design,
              'source_config_sha256':cfgh,'split_sha256':split_hash,'manifest_sha256':A1_MANIFEST_SHA,'current_input_sha256':stable_hash(records),
              'runtime':runtime,'perturb_radii':PERTURB_RADII,'bootstrap_draws':BOOTSTRAP_DRAWS,'chunk_size':CHUNK_SIZE,'tolerances':TOL,'seed':SEED}
    input_signature=stable_hash(settings); run_dir=root/f'rimgraph_{EXPERIMENT_VERSION}_{input_signature[:12]}'; run_dir.mkdir(parents=True,exist_ok=True)
    print('A3.2 Drive output:',run_dir,flush=True)
    require(not (run_dir/'run_config.json').exists() or read_json(run_dir/'run_config.json')==settings,'Run signature collision')
    save_json(run_dir/'run_config.json',settings); save_csv(run_dir/'input_fingerprints.csv',pd.DataFrame(records))
    statuses=[]; folders=[]
    for mid in MODEL_IDS:
        print('\n'+'-'*60+'\nMODEL '+mid+' | '+MODELS[mid][0],flush=True)
        try:
            status,dest=run_model(mid,original,manifest,test,run_dir,input_signature,base_cfg,runtime)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            status={'model':mid,'status':'ERROR','error':str(exc)}; dest=None
            candidates=sorted(run_dir.glob(mid+'_*'))
            if len(candidates)==1 and (candidates[0]/'job.json').exists():
                dest=candidates[0]; status['folder']=dest.name
        statuses.append(status); folders.append(dest)
        save_csv(run_dir/'progress.csv',pd.DataFrame(statuses))
        release_device_cache()
    zip_path,all_done=export_small(run_dir,statuses,folders)
    if AUTO_DOWNLOAD: files.download(str(zip_path))
    if not all_done: print('[ACTION] Upload the partial evidence ZIP or error log. Do not interpret quarantined results.')
    else: print('[PASS] Every requested model passed replay. Upload the A3.2 lightweight ZIP; E/F need not be rerun.')

if __name__=='__main__':
    main()
