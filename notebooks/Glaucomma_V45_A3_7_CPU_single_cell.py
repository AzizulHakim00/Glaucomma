# Glaucomma V4.5-A3.7 | source-only semantic annotation verification
DATA_ROOT_OVERRIDE = ''
REFUGE_REFERENCE_ROOT = '' # optional original masks, not required to execute
REFUGE_REFERENCE_PROVENANCE = '' # record original source if supplying references
CHUNK_SIZE = 16
RESUME = True
REVERIFY_RESUMED_INPUTS = False
AUTO_DOWNLOAD = True
EXPERIMENT_VERSION = 'a3_7_v1'
DISC_DICE_MIN = 0.98
CUP_DICE_MIN = 0.95
DICE_MARGIN = 0.05
import os, json, hashlib, re, tempfile, io, zipfile
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict
import numpy as np, pandas as pd, cv2
from PIL import Image
cv2.setNumThreads(1)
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

A1_HASHES = {'artifact_manifest.csv': 'd28a35ecc9d28f76365c75d01277917a5f77018a081f22dc3fa5c2908dd77c74', 'mask_validity_audit.csv': '376ac71885bd76bb8f4289f339cbb22e53ebd997d48def70b46a24f6b98ecdcb', 'metadata.csv': 'afbd31134fb50b7c2ab3059902d51dbcbabfbf462a6630e7f4a4373032b7e937', 'config.json': '1b9c295cd55e02e537041865a793bbeeab2f24381871938e28917c8121c139a3', 'folds/ORIGA/seed_2029/train_split.csv': 'cc5beacd9bf02ef22006749b823496ae22b4df4e2f48bbf2acb89bbf8d7ec5ed', 'folds/ORIGA/seed_2029/val_split.csv': 'b03155b3efa4405b56f3c295c3a1fb6d7e01cabbdcb14c83e96bc845301a70da'}

A33_HASHES = {'input_fingerprints.csv': 'a6debc8adf5c400afd22546e7763232cba631637faa6c1a51ddd4df280d573c9', 'run_config.json': '5e06badd502649197cfb1d9e9075caca53667eac23c90371795c0c5dd1b51e63'}

A1_RUN = 'rimgraph_ablation_v1'

A33_RUN = 'rimgraph_a3_3_v1_acee4fad6a1b'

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

def export(out,files):
    manifest={'protocol':'a3.7','files':{str(p.relative_to(out)):{'sha256':sha_file(p),'size_bytes':p.stat().st_size} for p in files}}
    save_json(out/'EXPORT_MANIFEST.json',manifest)
    zpath=out.parent/(out.name+'_LIGHTWEIGHT.zip'); tmp=zpath.with_suffix('.zip.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files+[out/'EXPORT_MANIFEST.json']: z.write(p,str(p.relative_to(out)))
    os.replace(tmp,zpath); return zpath

# A3.7 additions: no network source execution, no model inference.
A36_RUN='rimgraph_a3_6_v1_6b6202fc742a'
A36_HASHES={'measurement_detail.csv':'04d53bd7dfba15eadd024b0ff60910ffca88998445b8c92679f3db3c6b2ccf8b','review_flags.csv':'eacdf2d19f6a648b9d2a36e01c180eb17f74690b3ccfd68dce1010216dc8b0eb','label_verification.csv':'289af2980c346e45d459a8dbdd3de8264653e4a8a46d46b3935c6355e016690a','run_config.json':'9ebb822bb02a633b34e59d0d9660f0fdb553276838fce108e7f40af121db858d','RUN_STATUS.json':'a466cc8eb6f0a44e7e4318ed42ec537e9b6d35a178ea99e5967bf955eebeeebb'}
from PIL import ImageDraw
from collections import Counter
import base64

def key(s): return re.sub(r'[^a-z0-9]+','',Path(str(s).replace('\\','/')).stem.lower())
def shape_tuple(s): return tuple(map(int,str(s).split('x')))
def named_role(s):
    s=re.sub(r'[^a-z0-9]','',str(s).lower())
    if s in {'disc','opticdisc','opticdisk','disk','od','odboundary','opticdiscboundary','disccontour'}: return 'disc'
    if s in {'cup','opticcup','oc','ocboundary','opticcupboundary','cupcontour'}: return 'cup'
    return None

def load_a36(base,df):
    p=base/A36_RUN; verify_files(p,A36_HASHES)
    a=pd.read_csv(p/'measurement_detail.csv'); f=pd.read_csv(p/'review_flags.csv'); labels=pd.read_csv(p/'label_verification.csv')
    require(a.sample_id.is_unique and set(a.sample_id)==set(df.sample_id),'A3.6 coverage mismatch')
    a=a.set_index('sample_id').loc[df.sample_id].reset_index()
    for c in ['label','source','split','fingerprint','laterality']+[x+'_sha256' for x in PATH_COLS]:
        require(a[c].fillna('').tolist()==df[c].fillna('').tolist(),'A3.6 identity mismatch '+c)
    require(a.historical_replay_match.eq(1).all() and len(f)==39 and f.sample_id.is_unique,'A3.6 review population mismatch')
    require(labels.explicit_status.eq('match').all(),'Previous label mapping not verified')
    return a,set(f.sample_id)

def discover_json(root,df):
    index=defaultdict(list); inv=[]; ids=set(df.sample_id)
    for source in ['G1020','REFUGE']:
        for p in sorted((root/source).rglob('*.json')):
            sid=source+'/'+key(p.name)
            if sid in ids: index[sid].append(p)
    return index

def official_index(df):
    # Optional reference masks supplied by user, no automatic claim of official provenance.
    if not REFUGE_REFERENCE_ROOT: return {},[]
    require(bool(REFUGE_REFERENCE_PROVENANCE.strip()),'Provide origin of the supplied REFUGE reference masks')
    root=Path(REFUGE_REFERENCE_ROOT); require(root.is_dir(),'REFUGE reference folder missing')
    index=defaultdict(list)
    for p in sorted(root.rglob('*')):
        if p.is_file() and p.suffix.lower() in {'.bmp','.png','.tif','.tiff'}: index[key(p.name)].append(p)
    out={}; inv=[]
    for r in df[df.source.eq('REFUGE')].itertuples():
        hits=index.get(r.image_key,[])
        # Require uniqueness: do not choose by geometric agreement.
        if len(hits)==1: out[r.sample_id]=hits[0]
        if hits: inv.append({'sample_id':r.sample_id,'n_candidates':len(hits),'sha256':sha_file(hits[0]) if len(hits)==1 else '', 'status':'unique_user_reference' if len(hits)==1 else 'ambiguous_filename'})
    return out,inv

def parse_polygon(p,r,a):
    # LabelMe older versions omit dimensions / shape_type. Require image ID evidence,
    # verified native image dimensions, and named polygon labels. Never use area to name classes.
    info={'json_file':str(p.name),'json_sha256':sha_file(p),'parse_status':'unparsed','dimension_basis':'','schema_keys':'','shape_inventory':'','disc_count':0,'cup_count':0,'unknown_count':0}
    def fail(reason): info['parse_status']=reason; return info,None,None
    try: obj=read_json(p)
    except Exception: return fail('json_unreadable')
    if not isinstance(obj,dict): return fail('non_object_json')
    info['schema_keys']=';'.join(sorted(map(str,obj.keys())))
    shapes=obj.get('shapes');
    if not isinstance(shapes,list): return fail('no_shapes_list')
    inv=Counter((str(s.get('label','')),str(s.get('shape_type') or 'unspecified')) for s in shapes if isinstance(s,dict)); info['shape_inventory']=json.dumps([[k[0],k[1],v] for k,v in sorted(inv.items())])
    image_id=key(r.image_path); declared=obj.get('imagePath') or obj.get('image_path')
    if declared and key(declared)!=image_id: return fail('imagePath_identity_conflict')
    if not declared and key(p.name)!=image_id: return fail('no_identity_match')
    native=shape_tuple(a.image_shape); target=shape_tuple(a.mask_shape)
    # Read embedded image dimensions only if present; never export imageData.
    declared_h=obj.get('imageHeight',obj.get('image_height')); declared_w=obj.get('imageWidth',obj.get('image_width'))
    if declared_h is not None or declared_w is not None:
        try: canvas=(int(declared_h),int(declared_w))
        except Exception: return fail('invalid_declared_dimensions')
        info['dimension_basis']='declared'
    else: canvas=native; info['dimension_basis']='verified_native_image_dimensions'
    if obj.get('imageData'):
        try:
            with Image.open(io.BytesIO(base64.b64decode(obj['imageData']))) as im: embedded=(im.height,im.width)
            if embedded!=canvas: return fail('embedded_dimension_conflict')
            info['dimension_basis']+=';embedded_size_match'
        except Exception: return fail('embedded_image_unreadable')
    # Strict: no guessed crop/scale/rotation. Native polygons may be compared with
    # a same-aspect resized mask only through explicit nearest-neighbor resizing.
    if canvas!=native: return fail('canvas_not_native')
    if abs(canvas[1]/canvas[0]-target[1]/target[0])>0.002: return fail('mask_aspect_mismatch')
    polys={'disc':[],'cup':[]}; bad=False
    for s in shapes:
        if not isinstance(s,dict): bad=True; continue
        role=named_role(s.get('label')); typ=s.get('shape_type') or 'polygon'
        if role is None:
            # Bounding boxes are deliberately ignored, unknown polygons block no-cup inference.
            if typ=='polygon' and re.sub(r'[^a-z0-9]','',str(s.get('label','')).lower()) not in {'discloc','discbox','discbbox','opticdiscbbox','boundingbox','bbox'}: info['unknown_count']+=1
            continue
        if typ!='polygon': bad=True; continue
        try: pts=np.asarray(s['points'],float)
        except Exception: bad=True; continue
        if pts.ndim!=2 or pts.shape[1]!=2 or len(pts)<3 or not np.isfinite(pts).all() or (pts<0).any() or (pts[:,0]>=canvas[1]).any() or (pts[:,1]>=canvas[0]).any(): bad=True; continue
        if abs(cv2.contourArea(pts.astype('float32')))<10: bad=True; continue
        polys[role].append(pts)
    info['disc_count']=len(polys['disc']); info['cup_count']=len(polys['cup'])
    if bad or info['unknown_count']: return fail('invalid_or_unknown_polygon')
    if len(polys['disc'])!=1 or len(polys['cup'])>1: return fail('missing_or_multiple_named_polygons')
    masks=[]
    for role in ['disc','cup']:
        im=Image.new('L',(canvas[1],canvas[0]),0)
        for pts in polys[role]: ImageDraw.Draw(im).polygon([tuple(v) for v in pts],outline=1,fill=1)
        arr=np.asarray(im,dtype=np.uint8)
        if canvas!=target: arr=cv2.resize(arr,(target[1],target[0]),interpolation=cv2.INTER_NEAREST)
        masks.append(arr>0)
    d,c=masks
    if not d.any() or (len(polys['cup']) and not c.any()): return fail('empty_rasterized_polygon')
    outside=int((c&~d).sum()); info['reference_cup_outside_fraction']=outside/max(1,int(c.sum()))
    if outside/max(1,int(c.sum()))>0.01: return fail('reference_cup_outside_disc')
    info['parse_status']='named_polygon_reference'; return info,d,c

def dice2(a,b):
    n=int(a.sum()+b.sum()); return float(2*(a&b).sum()/n) if n else 1.0

def official_reference(p,target):
    # Original REFUGE convention: background 255, rim 128, cup 0.
    raw=cv2.imread(str(p),cv2.IMREAD_GRAYSCALE)
    if raw is None or raw.shape!=target or not set(np.unique(raw)).issubset({0,128,255}) or 255 not in raw or 128 not in raw or 0 not in raw: return None,None
    d=raw!=255; c=raw==0
    return d,c

def compare_one(r,a,root,index,official,flag):
    rr=relocate(r,root,True) # verify exact A3.3 image/mask bytes before measurement
    raw=cv2.imread(rr.combined_mask_path,cv2.IMREAD_GRAYSCALE); require(raw is not None,'Unreadable mask '+r.sample_id)
    require(tuple(raw.shape)==shape_tuple(a.mask_shape),'Mask shape differs')
    vals,counts=np.unique(raw,return_counts=True); compact=set(vals).issubset({0,1,2}) and 0 in vals
    require(compact,'Unexpected palette '+r.sample_id)
    d=raw!=0; c2=raw==2; c1=raw==1
    rec={'sample_id':r.sample_id,'source':r.source,'split':r.split,'label':int(r.label),'fingerprint':r.fingerprint,'image_sha256':r.image_path_sha256,'mask_sha256':r.combined_mask_path_sha256,'flagged':int(flag),'ambiguous_02':int(a.ambiguous_02),'historical_cup_valid':int(a.historical_cup_valid),'n_json_candidates':len(index.get(r.sample_id,[])),'reference_status':'none','reference_kind':'none','disc_status':'unverified','cup_status':'unverified','verified_cup_label':-1,'verified_disc_target':0,'verified_cup_target':0,'verified_vcdr_target':0,'classification_keep':1,'candidate_action':'hold_unverified','historical_vcdr':a.historical_vcdr,'candidate_vcdr':a.semantic_vcdr}
    schema=[]; refs=[]
    for p in index.get(r.sample_id,[]):
        q,rd,rc=parse_polygon(p,r,a); q['sample_id']=r.sample_id; schema.append(q)
        if rd is not None: refs.append((q['json_sha256'],rd,rc,'named_polygon'))
    if r.sample_id in official:
        p=official[r.sample_id]; rd,rc=official_reference(p,raw.shape)
        schema.append({'sample_id':r.sample_id,'json_file':p.name,'json_sha256':sha_file(p),'parse_status':'user_supplied_REFUGE_reference' if rd is not None else 'invalid_REFUGE_reference'})
        if rd is not None: refs.append((sha_file(p),rd,rc,'user_supplied_original_mask'))
    if len(refs)!=1 or len(index.get(r.sample_id,[]))>1:
        rec['reference_status']='ambiguous_multiple_references' if len(refs)>1 or len(index.get(r.sample_id,[]))>1 else 'no_usable_reference'
        if a.ambiguous_02: rec['candidate_action']='exclude_anatomy_ambiguous_02'
        elif flag: rec['candidate_action']='review_flagged_case'
        elif int(a.historical_cup_valid)==0: rec['candidate_action']='no_valid_cup_historical'
        else: rec['candidate_action']='candidate_agrees_historical_unverified'
        return rec,schema
    refhash,rd,rc,kind=refs[0]; rec.update(reference_sha256=refhash,reference_kind=kind,reference_status='usable',disc_dice=dice2(d,rd),cup1_dice=dice2(c1,rc),cup2_dice=dice2(c2,rc),reference_cup_pixels=int(rc.sum()))
    # Independent reference required; ambiguous 0/2-only masks can be disc-only,
    # cup-only or another encoding. Never infer disc from a cup-only reference.
    if rec['disc_dice']<DISC_DICE_MIN: rec['disc_status']='reference_disagreement'; rec['candidate_action']='hold_reference_disagreement'; return rec,schema
    rec.update(disc_status='reference_matched',verified_disc_target=1)
    if not rc.any():
        if c2.any() and c1.any(): rec['cup_status']='unexpected_foreground_class'; rec['candidate_action']='review_no_cup_reference_conflict'
        else: rec['cup_status']='no_named_cup'; rec['candidate_action']='verified_disc_only'
        return rec,schema
    if a.ambiguous_02: rec['cup_status']='ambiguous_02'; rec['candidate_action']='hold_ambiguous_cup'; return rec,schema
    v1,v2=rec['cup1_dice'],rec['cup2_dice']; best=1 if v1>v2 else 2
    if max(v1,v2)>=CUP_DICE_MIN and abs(v1-v2)>=DICE_MARGIN:
        rec.update(cup_status='reference_matched',verified_cup_label=best,verified_cup_target=1,verified_vcdr_target=1,candidate_action='verified_compact_label_'+str(best))
    else: rec.update(cup_status='reference_disagreement',candidate_action='verified_disc_hold_cup')
    return rec,schema

def main():
    print('GLAUCOMMA V4.5-A3.7 | SEMANTIC ANNOTATION VERIFICATION | CPU',flush=True)
    base=safe_mount()/'MyDrive'/'Glaucomma_RimGraphDG'; df,_=read_prior(base); a,flags=load_a36(base,df); root=find_root(df)
    index=discover_json(root,df); official,ref_inv=official_index(df)
    # Hash source JSONs once at startup, binding all resume shards to exact reference bytes.
    jhash={str(p.relative_to(root)):sha_file(p) for ps in index.values() for p in ps}
    ohash={sid:sha_file(p) for sid,p in official.items()}
    cfg={'protocol':'semantic_verification_v1','version':EXPERIMENT_VERSION,'prior_A36':A36_HASHES,'prior_A1':A1_HASHES,'prior_A33':A33_HASHES,'json_hashes':jhash,'optional_ref_hashes':ohash,'optional_ref_provenance':REFUGE_REFERENCE_PROVENANCE,'chunk_size':CHUNK_SIZE,'disc_dice_min':DISC_DICE_MIN,'cup_dice_min':CUP_DICE_MIN,'dice_margin':DICE_MARGIN,'opencv':cv2.__version__,'numpy':np.__version__,'pillow':Image.__version__,'pandas':pd.__version__}
    sig=stable_hash(cfg); out=base/f'rimgraph_{EXPERIMENT_VERSION}_{sig[:12]}'; out.mkdir(parents=True,exist_ok=True)
    if (out/'run_config.json').exists(): require(read_json(out/'run_config.json')==cfg,'Configuration mismatch')
    else: save_json(out/'run_config.json',cfg)
    print('[PRIOR PASS] A1/A3.3/A3.6 hashes; 1820 identities; 39 flagged',flush=True); print('[JSON INDEX]',len(index),'images;',len(jhash),'files; optional REFUGE references',len(official),flush=True); print('A3.7 output:',out,flush=True)
    allr=[]; alls=[]; progress=[]
    for start in range(0,len(df),CHUNK_SIZE):
        end=min(start+CHUNK_SIZE,len(df)); sub=df.iloc[start:end]; p=out/'chunks'/f'{start:05d}_{end:05d}.csv'; s=p.with_suffix('.schema.json'); m=p.with_suffix('.commit.json'); status='NEW'
        if RESUME and p.exists() and s.exists() and m.exists():
            try:
                marker=read_json(m); require(marker['signature']==sig and marker['csv_sha256']==sha_file(p) and marker['schema_sha256']==sha_file(s),'Cache integrity mismatch'); rec=pd.read_csv(p); schema=read_json(s)
                require(rec.sample_id.tolist()==sub.sample_id.tolist() and rec.label.tolist()==sub.label.tolist() and rec.mask_sha256.tolist()==sub.combined_mask_path_sha256.tolist(),'Cache identity mismatch')
                if REVERIFY_RESUMED_INPUTS:
                    for _,r in sub.iterrows(): relocate(r,root,True)
                status='RESUME'
            except Exception as e: print('[REPAIR]',start,e,flush=True)
        if status=='NEW':
            rows=[]; schema=[]
            for i in range(start,end):
                r=df.iloc[i]; q,ss=compare_one(r,a.iloc[i],root,index,official,r.sample_id in flags); rows.append(q); schema.extend(ss)
            rec=pd.DataFrame(rows); save_csv(p,rec); save_json(s,schema); save_json(m,{'signature':sig,'csv_sha256':sha_file(p),'schema_sha256':sha_file(s),'n':len(rec)}); rec=pd.read_csv(p)
        allr.append(rec); alls.extend(schema); progress.append({'start':start,'end':end,'status':status,'verified_disc':int(rec.verified_disc_target.sum()),'verified_cup':int(rec.verified_cup_target.sum())}); save_csv(out/'progress.csv',pd.DataFrame(progress)); print(f'[{status}] {end}/{len(df)} | disc {rec.verified_disc_target.sum()}/{len(rec)} | cup {rec.verified_cup_target.sum()}/{len(rec)}',flush=True)
    result=pd.concat(allr,ignore_index=True); require(result.sample_id.tolist()==df.sample_id.tolist(),'Final coverage mismatch')
    save_csv(out/'supervision_manifest.csv',result); save_csv(out/'json_schema_inventory.csv',pd.DataFrame(alls) if alls else pd.DataFrame(columns=['sample_id','parse_status'])); save_csv(out/'reference_inventory.csv',pd.DataFrame(ref_inv,columns=['sample_id','n_candidates','sha256','status']))
    save_csv(out/'flagged_case_review.csv',result[result.flagged==1]); summary=result.groupby(['source','split','candidate_action'],dropna=False).size().rename('n').reset_index(); save_csv(out/'supervision_summary.csv',summary)
    save_csv(out/'reference_summary.csv',result.groupby(['source','reference_status','reference_kind','disc_status','cup_status'],dropna=False).size().rename('n').reset_index())
    unresolved=result[(result.verified_disc_target==0)|((result.verified_cup_target==0)&(~result.cup_status.eq('no_named_cup')))]; save_csv(out/'unresolved_targets.csv',unresolved)
    # No automatic training authorization: unresolved reference semantics may require review.
    status={'status':'COMPLETE','n':len(result),'flagged':int(result.flagged.sum()),'verified_disc':int(result.verified_disc_target.sum()),'verified_cup':int(result.verified_cup_target.sum()),'unresolved_targets':len(unresolved),'flagged_verified_cup':int(result.loc[result.flagged==1,'verified_cup_target'].sum()),'training_authorized':False,'no_original_data_modified':True,'no_retinal_images_exported':True,'no_ORIGA_evaluation':True,'complete_at':now()}; save_json(out/'RUN_STATUS.json',status)
    print('\n=== SUPERVISION SUMMARY ===\n',summary.to_string(index=False)); print('\n=== FLAGGED CASES ===\n',result[result.flagged==1].groupby(['source','candidate_action']).size().to_string()); print(status)
    files=sorted(p for p in out.iterdir() if p.is_file() and p.suffix in {'.csv','.json'} and p.name!='EXPORT_MANIFEST.json'); z=export(out,files); print('Evidence ZIP:',z,flush=True); print('[PASS] Audit complete; semantic verification coverage is reported separately. Do not retrain automatically.')
    if AUTO_DOWNLOAD:
        try:
            from google.colab import files
            files.download(str(z))
        except Exception as e: print('Use Drive path:',e)

if __name__=='__main__': main()
