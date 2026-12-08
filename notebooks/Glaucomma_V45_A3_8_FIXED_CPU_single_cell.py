# Glaucomma V4.5-A3.8 | REFUGE reference verification | CPU
# Prefer extracted official REFUGE files; otherwise fetch a separate mirror via KaggleHub.
# Use only if permitted by dataset terms; mirror provenance is not independently authenticated.
REFUGE_REFERENCE_ROOT = ''  # optional extracted official dataset folder
REFUGE_REFERENCE_PROVENANCE = 'user-supplied reference (provenance requires confirmation)'
AUTO_FETCH_REFERENCE = True  # set False if reference download is not permitted
REFERENCE_HANDLE = 'victorlemosml/refuge2'
# KaggleHub reuses its cache; the returned reference version and all matched bytes are recorded.
# The mirror is not an independently authenticated official release.
DATA_ROOT_OVERRIDE = ''
CHUNK_SIZE = 16
RESUME = True
REVERIFY_RESUMED_INPUTS = False
AUTO_DOWNLOAD = True
EXPERIMENT_VERSION = 'a3_8_v2_auto_reference'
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


A37_RUN='rimgraph_a3_7_v1_c19a58ceb4f5'
A37_HASHES = {'RUN_STATUS.json': '6f1c7b8330686fc00dccf9a0ad21e7ded22028515f080bd85199228bc717f924', 'flagged_case_review.csv': 'ff3151d2060f38398efd7de2542a4b7db4fb9decfa91e241521a11db0acca946', 'json_schema_inventory.csv': 'c0e84969f6d2771815f116e5672288e3ff7299c2db9943db4c4ba7f27bde02b2', 'progress.csv': 'b63cf8d0bf74ba5a281621343bfe3b13ee4f228fb1845830f982a346489b5619', 'reference_inventory.csv': 'b916536b30057c39c6578702c744fe7437723677edb86be4ec5b37835f61fefe', 'reference_summary.csv': '45e758fe5f1a1dbf3d624fd8a3d7c12eea840c00dd3730b104d99164ae865e80', 'run_config.json': 'af90714a54ab53fa7d11d72143e135ae818d7fb5303c131d5f7f44f543fb88fd', 'supervision_manifest.csv': '78c1b66d8649de75e030586c819d2393101dc714130f8aa0e4ef20d1bc1e0914', 'supervision_summary.csv': '7507f43c5635762bc5d526021836ed48d6af478e9636198981218ef59e102724', 'unresolved_targets.csv': '587bcca7bf003bce1b524c4912111304d09f54953f3c5c233ae5f116f712f25c'}

def load_a37(base,df,flags):
    root=base/A37_RUN; verify_files(root,A37_HASHES)
    stat=read_json(root/'RUN_STATUS.json')
    require(stat['status']=='COMPLETE' and stat['n']==1820 and stat['training_authorized'] is False,'Unexpected A3.7 completion state')
    t=pd.read_csv(root/'supervision_manifest.csv')
    require(t.sample_id.is_unique and set(t.sample_id)==set(df.sample_id),'A3.7 coverage mismatch')
    t=t.set_index('sample_id').loc[df.sample_id].reset_index()
    for c,d in [('source','source'),('split','split'),('label','label'),('fingerprint','fingerprint'),('image_sha256','image_path_sha256'),('mask_sha256','combined_mask_path_sha256')]:
        require(t[c].tolist()==df[d].tolist(),'A3.7 mismatch: '+c)
    require(set(t.loc[t.flagged==1,'sample_id'])==flags,'A3.7 flagged population mismatch')
    g=t[t.source.eq('G1020')]; r=t[t.source.eq('REFUGE')]
    require(len(g)==1020 and len(r)==800 and g.verified_disc_target.sum()==1016 and g.verified_cup_target.sum()==790 and r.verified_disc_target.sum()==0,'Unexpected prior coverage')
    require(g.loc[g.verified_cup_target==1,'verified_cup_label'].eq(2).all(),'Prior G1020 cup label mismatch')
    return t

def index_reference(root,ids):
    # Filename identity is a candidate only. Unique original image + exact pixel/byte match is required for strict verification.
    index=defaultdict(list); inv=[]
    if not root.is_dir(): return index,inv
    for p in sorted(root.rglob('*')):
        if not p.is_file(): continue
        if p.suffix.lower() not in {'.bmp','.png','.jpg','.jpeg','.tif','.tiff'}: continue
        k=key(p.name)
        if k not in ids: continue
        try:
            with Image.open(p) as im:
                # Indexed BMP/PNG may have a palette: evaluate rendered grayscale, not palette indices.
                arr=np.asarray(im.convert('RGB'))
                gray=np.array_equal(arr[:,:,0],arr[:,:,1]) and np.array_equal(arr[:,:,1],arr[:,:,2])
                palette=set(np.unique(arr[:,:,0]).tolist()) if gray else set()
                canonical=gray and palette=={0,128,255}
                # Image candidate is a non-mask JPEG or other genuinely colored file.
                role='mask' if canonical else ('image' if not gray else 'unsupported')
                sh=sha_file(p)
                rec={'key':k,'relative_path':str(p.relative_to(root)),'sha256':sh,'role':role,'height':arr.shape[0],'width':arr.shape[1]}
        except Exception as e:
            rec={'key':k,'relative_path':str(p.relative_to(root)),'sha256':sha_file(p),'role':'unreadable','height':0,'width':0}
        inv.append(rec); index[k].append(rec)
    return index,inv

def reference_coverage(index):
    return sum(bool(unique_files(entries,'image')) and bool(unique_files(entries,'mask'))
               for entries in index.values())


def resolve_reference(base, ids):
    # An explicit path is authoritative; do not silently mix distributions.
    local = Path(REFUGE_REFERENCE_ROOT) if REFUGE_REFERENCE_ROOT else base/'REFUGE_ORIGINAL'
    index, inv = index_reference(local, ids)
    n = reference_coverage(index)
    print(f'[LOCAL REFERENCE] {n}/{len(ids)} candidate image/mask pairs | {local}', flush=True)
    provenance = {'kind':'user_supplied_reference','description':REFUGE_REFERENCE_PROVENANCE}
    if REFUGE_REFERENCE_ROOT or n > 0 or not AUTO_FETCH_REFERENCE:
        return local,index,inv,provenance,''
    print('[REFERENCE DOWNLOAD] KaggleHub:', REFERENCE_HANDLE, '| cache reused when available', flush=True)
    try:
        try:
            import kagglehub
        except ImportError:
            import sys, subprocess
            subprocess.check_call([sys.executable,'-m','pip','install','-q','kagglehub'])
            import kagglehub
        refroot = Path(kagglehub.dataset_download(REFERENCE_HANDLE))
        require(refroot.is_dir(),'KaggleHub did not return a dataset directory')
        index, inv = index_reference(refroot,ids)
        provenance = {'kind':'third_party_kaggle_mirror','handle':REFERENCE_HANDLE,
                      'resolved_version_directory':refroot.name if refroot.parent.name=='versions' else None,
                      'description':'Separate distribution; official provenance not independently authenticated'}
        print(f'[MIRROR INDEX] {reference_coverage(index)}/{len(ids)} candidate pairs | {len(inv)} matching files',flush=True)
        return refroot,index,inv,provenance,''
    except Exception as ex:
        # Preserve a valid blocked run rather than pretending missing data is a result.
        print('[REFERENCE DOWNLOAD BLOCKED]',type(ex).__name__,flush=True)
        return local,index,inv,{'kind':'third_party_kaggle_mirror_attempt','handle':REFERENCE_HANDLE},type(ex).__name__

def rgb(p):
    with Image.open(p) as im: return np.asarray(im.convert('RGB'))

def unique_files(entries,role):
    # Identical duplicate copies are acceptable; conflicting references are not selected by Dice.
    by_hash={}
    for e in entries:
        if e['role']==role: by_hash.setdefault(e['sha256'],e)
    return list(by_hash.values())

def official_mask(p):
    x=rgb(p)
    if not (np.array_equal(x[:,:,0],x[:,:,1]) and np.array_equal(x[:,:,1],x[:,:,2])): return None,None
    a=x[:,:,0]
    if set(np.unique(a).tolist())!={0,128,255}: return None,None
    return a!=255,a==0

def dice(a,b):
    n=int(a.sum())+int(b.sum()); return float(2*np.count_nonzero(a&b)/n) if n else 1.

def check_one(row,prior,root,refroot,index):
    # Check the exact historical image/mask bytes, not just the filename.
    rr=relocate(row,root,True)
    entries=index.get(row.image_key,[]); images=unique_files(entries,'image'); masks=unique_files(entries,'mask')
    rec={'sample_id':row.sample_id,'source':row.source,'split':row.split,'label':int(row.label),'flagged':int(prior.flagged),'image_sha256':row.image_path_sha256,'mask_sha256':row.combined_mask_path_sha256,'reference_image_count':len(images),'reference_mask_count':len(masks),'image_identity':'unverified','reference_status':'missing_or_conflicting','verified_disc_target':0,'verified_cup_target':0,'verified_vcdr_target':0,'verified_cup_label':-1,'candidate_action':'hold_missing_or_conflicting_reference','disc_dice':np.nan,'cup1_dice':np.nan,'cup2_dice':np.nan,'reference_image_sha256':'','reference_mask_sha256':'','reference_mask_path':'','reference_image_path':'','historical_vcdr':prior.historical_vcdr,'candidate_vcdr':prior.candidate_vcdr}
    if len(images)==1:
        e=images[0]; p=refroot/e['relative_path']; require(sha_file(p)==e['sha256'],'Reference image changed')
        rec.update(reference_image_sha256=e['sha256'],reference_image_path=e['relative_path'])
        if e['sha256']==row.image_path_sha256: rec['image_identity']='exact_bytes'
        elif np.array_equal(rgb(p),rgb(rr.image_path)): rec['image_identity']='exact_rgb_pixels'
        else: rec['image_identity']='pixel_mismatch'
    elif len(images)>1: rec['image_identity']='conflicting_images'
    if len(masks)!=1: return rec
    e=masks[0]; p=refroot/e['relative_path']; require(sha_file(p)==e['sha256'],'Reference mask changed')
    rec.update(reference_mask_sha256=e['sha256'],reference_mask_path=e['relative_path'])
    rd,rc=official_mask(p)
    raw=cv2.imread(rr.combined_mask_path,cv2.IMREAD_GRAYSCALE)
    if rd is None or raw is None or rd.shape!=raw.shape or not set(np.unique(raw).tolist()).issubset({0,1,2}):
        rec.update(reference_status='shape_or_palette_mismatch',candidate_action='hold_shape_or_palette_mismatch'); return rec
    # Do not register/resize to maximize Dice: native coordinate agreement required.
    rec.update(disc_dice=dice(raw!=0,rd),cup1_dice=dice(raw==1,rc),cup2_dice=dice(raw==2,rc))
    if rec['image_identity'] not in {'exact_bytes','exact_rgb_pixels'}:
        rec.update(reference_status='mask_comparison_only',candidate_action='hold_image_identity_unverified'); return rec
    rec['reference_status']='identity_matched'
    if rec['disc_dice']<DISC_DICE_MIN:
        rec['candidate_action']='hold_disc_disagreement'; return rec
    rec['verified_disc_target']=1
    v1,v2=rec['cup1_dice'],rec['cup2_dice']
    if max(v1,v2)>=CUP_DICE_MIN and abs(v1-v2)>=DICE_MARGIN and rc.any():
        best=1 if v1>v2 else 2
        rec.update(verified_cup_target=1,verified_vcdr_target=1,verified_cup_label=best,candidate_action='verified_compact_label_'+str(best))
    else: rec['candidate_action']='verified_disc_hold_cup'
    return rec

def export38(out):
    files=sorted(p for p in out.iterdir() if p.is_file() and p.suffix in {'.csv','.json'} and p.name!='EXPORT_MANIFEST.json')
    save_json(out/'EXPORT_MANIFEST.json',{'protocol':'a3.8','files':{p.name:{'sha256':sha_file(p),'size_bytes':p.stat().st_size} for p in files}})
    z=out.parent/(out.name+'_LIGHTWEIGHT.zip'); tmp=z.with_suffix('.zip.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as f:
        for p in files+[out/'EXPORT_MANIFEST.json']: f.write(p,p.name)
    os.replace(tmp,z); return z

def main():
    print('GLAUCOMMA V4.5-A3.8 | REFUGE SEMANTIC VERIFICATION | CPU',flush=True)
    base=safe_mount()/'MyDrive'/'Glaucomma_RimGraphDG'
    df,_=read_prior(base); a,flags=load_a36(base,df); prior=load_a37(base,df,flags)
    print('[PRIOR PASS] A1/A3.3/A3.6/A3.7; 1820 identities; 39 flags; REFUGE 800',flush=True)
    r=df[df.source.eq('REFUGE')].reset_index(drop=True); pr=prior[prior.source.eq('REFUGE')].reset_index(drop=True)
    refroot,index,inv,provenance,download_error=resolve_reference(base,set(r.image_key))
    cfg={'protocol':'a3.8_refuge_exact_identity_v2','version':EXPERIMENT_VERSION,'prior_A1':A1_HASHES,'prior_A33':A33_HASHES,'prior_A36':A36_HASHES,'prior_A37':A37_HASHES,'reference_inventory':inv,'reference_provenance':provenance,'chunk_size':CHUNK_SIZE,'disc_dice_min':DISC_DICE_MIN,'cup_dice_min':CUP_DICE_MIN,'dice_margin':DICE_MARGIN,'numpy':np.__version__,'pandas':pd.__version__,'opencv':cv2.__version__,'pillow':Image.__version__}
    sig=stable_hash(cfg); out=base/f'rimgraph_{EXPERIMENT_VERSION}_{sig[:12]}'; out.mkdir(parents=True,exist_ok=True)
    if (out/'run_config.json').exists(): require(read_json(out/'run_config.json')==cfg,'Config mismatch')
    else: save_json(out/'run_config.json',cfg)
    save_csv(out/'reference_inventory.csv',pd.DataFrame(inv,columns=['key','relative_path','sha256','role','height','width']))
    print('[REFERENCE INDEX]',len(index),'image keys;',len(inv),'files; root:',refroot,flush=True)
    if reference_coverage(index)==0:
        save_csv(out/'reference_requirements.csv',r[['sample_id','dataset_split','image_key']].assign(priority=pr.flagged.values))
        save_json(out/'RUN_STATUS.json',{'status':'WAITING_FOR_REFERENCE_FILES','training_authorized':False,'n_refuge':800,'refuge_verified_cup':0,'reference_root':str(refroot),'download_error_type':download_error,'reference_provenance':provenance,'complete_at':now()})
        z=export38(out); print('[BLOCKED] No candidate image/canonical-mask pairs. Check dataset access, palette and filenames. Official files can be placed in',base/'REFUGE_ORIGINAL'); print('Inventory ZIP:',z); return
    root=find_root(df); rows=[]; prog=[]
    for s in range(0,len(r),CHUNK_SIZE):
        e=min(s+CHUNK_SIZE,len(r)); sub=r.iloc[s:e]; p=out/'chunks'/f'{s:05d}_{e:05d}.csv'; m=p.with_suffix('.commit.json'); status='NEW'
        if RESUME and p.is_file() and m.is_file():
            try:
                mark=read_json(m); require(mark['signature']==sig and mark['sha256']==sha_file(p),'Shard hash mismatch'); q=pd.read_csv(p)
                require(q.sample_id.tolist()==sub.sample_id.tolist() and q.label.tolist()==sub.label.tolist() and q.image_sha256.tolist()==sub.image_path_sha256.tolist() and q.mask_sha256.tolist()==sub.combined_mask_path_sha256.tolist(),'Shard identities mismatch')
                if REVERIFY_RESUMED_INPUTS:
                    for _,x in sub.iterrows(): relocate(x,root,True)
                status='RESUME'
            except Exception as ex: print('[REPAIR]',s,ex,flush=True)
        if status=='NEW':
            q=pd.DataFrame([check_one(r.iloc[i],pr.iloc[i],root,refroot,index) for i in range(s,e)])
            save_csv(p,q); save_json(m,{'signature':sig,'sha256':sha_file(p),'n':len(q)}); q=pd.read_csv(p)
        rows.append(q); prog.append({'start':s,'end':e,'status':status,'disc':int(q.verified_disc_target.sum()),'cup':int(q.verified_cup_target.sum())}); save_csv(out/'progress.csv',pd.DataFrame(prog)); print(f'[{status}] {e}/800 | disc {q.verified_disc_target.sum()}/{len(q)} | cup {q.verified_cup_target.sum()}/{len(q)}',flush=True)
    ref=pd.concat(rows,ignore_index=True); require(ref.sample_id.tolist()==r.sample_id.tolist(),'REFUGE coverage mismatch')
    save_csv(out/'refuge_verification.csv',ref)
    # Preserve G1020 verified fields; REFUGE results replace ONLY verification fields.
    merged=prior.copy().set_index('sample_id'); u=ref.set_index('sample_id')
    for c in ['verified_disc_target','verified_cup_target','verified_vcdr_target','verified_cup_label','candidate_action','disc_dice','cup1_dice','cup2_dice','reference_status']:
        merged.loc[u.index,c]=u[c].values
    merged.loc[u.index,'reference_kind']=provenance['kind']
    merged.loc[u.index,'reference_sha256']=u.reference_mask_sha256.values
    merged.loc[u.index,'disc_status']=np.where(u.verified_disc_target.eq(1),'reference_matched','unverified')
    merged.loc[u.index,'cup_status']=np.where(u.verified_cup_target.eq(1),'reference_matched','unverified')
    merged=merged.reset_index(); require(merged.classification_keep.eq(1).all(),'Classification retention failed')
    save_csv(out/'supervision_manifest.csv',merged); save_csv(out/'flagged_case_review.csv',merged[merged.flagged.eq(1)])
    summary=merged.groupby(['source','split','candidate_action'],dropna=False).size().rename('n').reset_index(); save_csv(out/'supervision_summary.csv',summary)
    unresolved=merged[merged.verified_disc_target.eq(0)|((merged.verified_cup_target.eq(0))&~merged.cup_status.eq('no_named_cup'))]; save_csv(out/'unresolved_targets.csv',unresolved)
    stat={'status':'COMPLETE' if ref.verified_cup_target.eq(1).all() and ref.verified_disc_target.eq(1).all() else 'COMPLETE_WITH_UNRESOLVED_REFERENCES','n':1820,'reference_provenance':provenance,'refuge_verified_disc':int(ref.verified_disc_target.sum()),'refuge_verified_cup':int(ref.verified_cup_target.sum()),'refuge_flagged_verified':int(ref.loc[ref.flagged.eq(1),'verified_cup_target'].sum()),'all_verified_disc':int(merged.verified_disc_target.sum()),'all_verified_cup':int(merged.verified_cup_target.sum()),'unresolved_targets':len(unresolved),'training_authorized':False,'provenance_requires_human_confirmation':True,'no_original_data_modified':True,'no_retinal_images_exported':True,'no_ORIGA_evaluation':True,'complete_at':now()}
    save_json(out/'RUN_STATUS.json',stat); print(summary.to_string(index=False)); print(stat); z=export38(out); print('Evidence ZIP:',z,flush=True)
    if AUTO_DOWNLOAD:
        try:
            from google.colab import files
            files.download(str(z))
        except Exception as e: print('Use Drive path:',e)

if __name__=='__main__': main()
