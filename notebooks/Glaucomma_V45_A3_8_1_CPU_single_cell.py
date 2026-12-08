# Glaucomma V4.5-A3.8.1 | Resolution-aware REFUGE reference verification | CPU
# Prefer extracted official REFUGE files; otherwise fetch a separate mirror via KaggleHub.
# Use only if permitted by dataset terms; mirror provenance is not independently authenticated.
REFUGE_REFERENCE_ROOT = ''  # optional extracted official dataset folder
REFUGE_REFERENCE_PROVENANCE = 'user-supplied reference (provenance requires confirmation)'
AUTO_FETCH_REFERENCE = True  # set False if reference download is not permitted
REFERENCE_HANDLE = 'victorlemosml/refuge2/versions/1'
# KaggleHub reuses its cache; the returned reference version and all matched bytes are recorded.
# The mirror is not an independently authenticated official release.
DATA_ROOT_OVERRIDE = ''
CHUNK_SIZE = 8
RESUME = True
REVERIFY_RESUMED_INPUTS = False
AUTO_DOWNLOAD = True
EXPERIMENT_VERSION = 'a3_8_1_v1_image_alignment'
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

def rgb(p):
    with Image.open(p) as im: return np.asarray(im.convert('RGB'))

def official_mask(p):
    x=rgb(p)
    if not (np.array_equal(x[:,:,0],x[:,:,1]) and np.array_equal(x[:,:,1],x[:,:,2])): return None,None
    a=x[:,:,0]
    if set(np.unique(a).tolist())!={0,128,255}: return None,None
    return a!=255,a==0

def dice(a,b):
    n=int(a.sum())+int(b.sum()); return float(2*np.count_nonzero(a&b)/n) if n else 1.

def export38(out):
    files=sorted(p for p in out.iterdir() if p.is_file() and p.suffix in {'.csv','.json'} and p.name!='EXPORT_MANIFEST.json')
    save_json(out/'EXPORT_MANIFEST.json',{'protocol':'a3.8.1','files':{p.name:{'sha256':sha_file(p),'size_bytes':p.stat().st_size} for p in files}})
    z=out.parent/(out.name+'_LIGHTWEIGHT.zip'); tmp=z.with_suffix('.zip.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as f:
        for p in files+[out/'EXPORT_MANIFEST.json']: f.write(p,p.name)
    os.replace(tmp,z); return z


A38_RUN = "rimgraph_a3_8_v2_auto_reference_407591034fb2"
A38_HASHES = {'RUN_STATUS.json': 'e7ede8c26cfb81be9fe59695733166184d7a6ff0329946548ee7023517367b8e', 'flagged_case_review.csv': '188e666d2c0982322b8bab3586a809295dd0c0012dd008dcd0eef9badd5f62c7', 'progress.csv': '5f251c27e0fb2ca8739fb7d9dafaa259823f6cd194c7467b0a2c8f42f18035e7', 'reference_inventory.csv': '242b1c359ac920613bef29118d227543533237c0d11ed754a8381085b888f6be', 'refuge_verification.csv': 'ff54140c53652fb3d73d15b026603c275495617539ffbb1df0cc540f9222b8b5', 'run_config.json': '7ad6787eed16c823734f7069e0b2b860ba265a67f134b5368cf20226ee011140', 'supervision_manifest.csv': '6039ffd122490519f51cdaf743c0dca0941f20f589d40fb0a7fdec778aca8c36', 'supervision_summary.csv': 'fa018479a27864452db8f69e837b87458dbc498f63789f90257e5762a242c371', 'unresolved_targets.csv': '12b137b0fc93456bb169d26b85d6c6d8612faeefc1e814a820376d38155f019d'}

# Predeclared image-only gates. No mask or class label enters registration.
ALIGN_SIZE = 768
SIFT_RATIO = 0.75
MIN_TRAIN_MATCHES = 30
MIN_HOLDOUT_MATCHES = 20
MIN_INLIER_FRACTION = 0.90
MAX_REPROJECTION_PX = 2.0
MIN_FEATURE_SPAN = 0.25
MIN_FG_COVERAGE = 0.97
MIN_INTENSITY_NCC = 0.97
MIN_GRADIENT_NCC = 0.90
MAX_ROTATION_DEG = 5.0
MIN_SCALE, MAX_SCALE = 0.75, 1.50
ALIGN_SEED = 2029


def load_a38(base,df,prior):
    root=base/A38_RUN; verify_files(root,A38_HASHES)
    st=read_json(root/'RUN_STATUS.json'); require(st['status']=='COMPLETE_WITH_UNRESOLVED_REFERENCES' and st['refuge_verified_cup']==400 and st['training_authorized'] is False,'A3.8 state mismatch')
    m=pd.read_csv(root/'supervision_manifest.csv'); r=pd.read_csv(root/'refuge_verification.csv'); inv=pd.read_csv(root/'reference_inventory.csv')
    require(m.sample_id.is_unique and set(m.sample_id)==set(df.sample_id) and r.sample_id.is_unique and len(r)==800 and len(inv)==1600,'A3.8 coverage mismatch')
    m=m.set_index('sample_id').loc[df.sample_id].reset_index()
    for c in ['sample_id','source','split','label','fingerprint','image_sha256','mask_sha256','flagged','classification_keep']:
        require(m[c].tolist()==prior[c].tolist(),'A3.8 prior mismatch '+c)
    g=m.source.eq('G1020'); pd.testing.assert_frame_equal(m[g].reset_index(drop=True),prior[g].reset_index(drop=True),check_dtype=False)
    rr=m[~g].set_index('sample_id').loc[r.sample_id]
    for c in ['verified_disc_target','verified_cup_target','verified_cup_label','candidate_action']:
        require(rr[c].tolist()==r[c].tolist(),'A3.8 result mismatch '+c)
    done=r.verified_cup_target.eq(1); require(done.sum()==400 and r.loc[done,'image_identity'].eq('exact_bytes').all() and r.loc[done,'verified_cup_label'].eq(2).all(),'Prior verified partition mismatch')
    require(r.loc[~done,'reference_status'].eq('shape_or_palette_mismatch').all(),'Unexpected unresolved cause')
    require(r.loc[~done,'flagged'].sum()==12,'Flag count mismatch')
    require(inv.relative_path.is_unique,'Duplicate reference path')
    iv=inv.set_index('relative_path')
    for _,row in r.iterrows():
        for role in ['image','mask']:
            rec=iv.loc[row['reference_'+role+'_path']]; require(rec.sha256==row['reference_'+role+'_sha256'] and rec.role==role and str(rec.key)==row.sample_id.split('/')[-1],'Prior reference inventory mismatch')
    return m,r,inv,st


def reference_root(base,inv):
    roots=[Path(REFUGE_REFERENCE_ROOT)] if REFUGE_REFERENCE_ROOT else [Path('/root/.cache/kagglehub/datasets/victorlemosml/refuge2/versions/1'),base/'REFUGE_ORIGINAL']
    def present(p): return all((p/x).is_file() for x in inv.relative_path)
    for p in roots:
        if present(p): return p
    require(not REFUGE_REFERENCE_ROOT,'Explicit reference root does not contain the exact A3.8 inventory layout')
    require(AUTO_FETCH_REFERENCE,'Reference cache absent and auto-fetch disabled')
    try:
        import kagglehub
    except ImportError:
        import sys, subprocess
        subprocess.check_call([sys.executable,'-m','pip','install','-q','kagglehub'])
        import kagglehub
    p=Path(kagglehub.dataset_download(REFERENCE_HANDLE)); require(present(p),'Pinned mirror inventory missing'); return p


def small_gray(im):
    return cv2.resize(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),(ALIGN_SIZE,ALIGN_SIZE),interpolation=cv2.INTER_AREA)


def mutual_matches(a,b):
    sift=cv2.SIFT_create(nfeatures=3500,contrastThreshold=0.015)
    ka,da=sift.detectAndCompute(a,None); kb,db=sift.detectAndCompute(b,None)
    if da is None or db is None or min(len(da),len(db))<2: return np.empty((0,2)),np.empty((0,2))
    bf=cv2.BFMatcher(cv2.NORM_L2)
    def pairs(d,e):
        return {x.queryIdx:x.trainIdx for pair in bf.knnMatch(d,e,k=2) if len(pair)==2 for x,y in [pair] if x.distance<SIFT_RATIO*y.distance}
    f=pairs(da,db); rev=pairs(db,da); ids=sorted((i,j) for i,j in f.items() if rev.get(j)==i)
    return np.asarray([ka[i].pt for i,j in ids],dtype=np.float64).reshape(-1,2),np.asarray([kb[j].pt for i,j in ids],dtype=np.float64).reshape(-1,2)


def project(M,xy): return xy@M[:,:2].T+M[:,2]
def errors(M,x,y): return np.linalg.norm(project(M,x)-y,axis=1)
def ncc(x,y):
    x=x.astype(np.float64); y=y.astype(np.float64); x-=x.mean(); y-=y.mean(); d=np.linalg.norm(x)*np.linalg.norm(y)
    return float(np.dot(x,y)/d) if d>1e-12 else -1.


def resize_matrix(hw):
    h,w=hw; sx=ALIGN_SIZE/w; sy=ALIGN_SIZE/h
    return np.array([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1]],np.float64)


def align_images(ref,target):
    a,b=small_gray(ref),small_gray(target)
    x,y=mutual_matches(a,b)
    rec={'n_matches':len(x),'n_train_matches':0,'n_holdout_matches':0,'alignment_method':'none','alignment_pass':0,'alignment_reason':'insufficient_features','train_inlier_fraction':np.nan,'holdout_inlier_fraction':np.nan,'holdout_median_error_px':np.nan,'holdout_p90_error_px':np.nan,'feature_span_x':np.nan,'feature_span_y':np.nan,'scale_small':np.nan,'rotation_deg':np.nan,'foreground_coverage':np.nan,'intensity_ncc':np.nan,'gradient_ncc':np.nan,'native_transform_json':''}
    if len(x)<MIN_TRAIN_MATCHES+MIN_HOLDOUT_MATCHES: return rec,None
    # Seeded split, selected before fitting. Holdout never used to select a transform.
    order=np.random.default_rng(ALIGN_SEED).permutation(len(x)); ntest=max(MIN_HOLDOUT_MATCHES,len(x)//3); te,tr=order[:ntest],order[ntest:]
    rec.update(n_train_matches=len(tr),n_holdout_matches=len(te))
    if len(tr)<MIN_TRAIN_MATCHES: return rec,None
    ident=np.array([[1.,0,0],[0,1.,0]])
    # Prefer simple global resize if it explains training matches. Otherwise fit a constrained similarity.
    if np.mean(errors(ident,x[tr],y[tr])<=MAX_REPROJECTION_PX)>=MIN_INLIER_FRACTION:
        M=ident; method='full_frame_resize'
    else:
        cv2.setRNGSeed(ALIGN_SEED)
        M,_=cv2.estimateAffinePartial2D(x[tr],y[tr],method=cv2.RANSAC,ransacReprojThreshold=MAX_REPROJECTION_PX,maxIters=3000,confidence=.999,refineIters=20)
        method='image_only_similarity'
        if M is None or not np.isfinite(M).all(): rec['alignment_reason']='fit_failed'; return rec,None
    train_err=errors(M,x[tr],y[tr]); held_err=errors(M,x[te],y[te]); inlier=held_err<=MAX_REPROJECTION_PX
    scale=float(np.linalg.norm(M[:,0])); angle=float(np.degrees(np.arctan2(M[1,0],M[0,0])))
    span=np.ptp(y[te][inlier],axis=0)/ALIGN_SIZE if inlier.any() else [0.,0.]
    rec.update(alignment_method=method,train_inlier_fraction=float(np.mean(train_err<=MAX_REPROJECTION_PX)),holdout_inlier_fraction=float(inlier.mean()),holdout_median_error_px=float(np.median(held_err)),holdout_p90_error_px=float(np.quantile(held_err,.9)),feature_span_x=float(span[0]),feature_span_y=float(span[1]),scale_small=scale,rotation_deg=angle)
    if not (MIN_SCALE<=scale<=MAX_SCALE and abs(angle)<=MAX_ROTATION_DEG and np.linalg.det(M[:,:2])>0 and rec['train_inlier_fraction']>=MIN_INLIER_FRACTION and rec['holdout_inlier_fraction']>=MIN_INLIER_FRACTION and min(span)>=MIN_FEATURE_SPAN):
        rec['alignment_reason']='geometric_gate_failed'; return rec,None
    w=cv2.warpAffine(a,M,(ALIGN_SIZE,ALIGN_SIZE),flags=cv2.INTER_LINEAR)
    valid=cv2.warpAffine(np.ones_like(a),M,(ALIGN_SIZE,ALIGN_SIZE),flags=cv2.INTER_NEAREST)>0
    # Target foreground alone defines coverage; black background does not inflate similarity.
    fg=cv2.erode((b>15).astype(np.uint8),np.ones((9,9),np.uint8))>0
    if fg.sum()<ALIGN_SIZE**2*.1: rec['alignment_reason']='insufficient_foreground'; return rec,None
    rec['foreground_coverage']=float((fg&valid).sum()/fg.sum()); use=fg&valid
    if use.sum()<100: rec['alignment_reason']='insufficient_overlap'; return rec,None
    def grad(im):
        f=cv2.GaussianBlur(im.astype(np.float32),(5,5),1.0)
        return cv2.magnitude(cv2.Sobel(f,cv2.CV_32F,1,0),cv2.Sobel(f,cv2.CV_32F,0,1))
    rec['intensity_ncc']=ncc(w[use],b[use]); rec['gradient_ncc']=ncc(grad(w)[use],grad(b)[use])
    if not (rec['foreground_coverage']>=MIN_FG_COVERAGE and rec['intensity_ncc']>=MIN_INTENSITY_NCC and rec['gradient_ncc']>=MIN_GRADIENT_NCC): rec['alignment_reason']='photometric_gate_failed'; return rec,None
    H=np.linalg.inv(resize_matrix(target.shape[:2]))@np.vstack([M,[0,0,1]])@resize_matrix(ref.shape[:2]); T=H[:2]
    rec.update(alignment_pass=1,alignment_reason='image_only_gates_pass',native_transform_json=json.dumps(T.tolist(),separators=(',',':')))
    return rec,T


def check_aligned(row,old,root,refroot):
    rr=relocate(row,root,True)
    ip=refroot/old.reference_image_path; mp=refroot/old.reference_mask_path
    require(sha_file(ip)==old.reference_image_sha256 and sha_file(mp)==old.reference_mask_sha256,'Reference bytes differ from pinned A3.8')
    ref,target=rgb(ip),rgb(rr.image_path)
    rec=old.to_dict(); rec.update(reference_status='alignment_unverified',candidate_action='hold_image_alignment_unverified',image_identity='unverified',disc_dice=np.nan,cup1_dice=np.nan,cup2_dice=np.nan,verified_disc_target=0,verified_cup_target=0,verified_vcdr_target=0,verified_cup_label=-1,reference_height=ref.shape[0],reference_width=ref.shape[1],target_height=target.shape[0],target_width=target.shape[1],aligned_disc_pixels=0,aligned_cup_pixels=0,reference_disc_coverage=np.nan)
    diag,T=align_images(ref,target); rec.update(diag)
    if T is None: return rec
    rec.update(image_identity='image_only_alignment_supported',reference_status='aligned_image_identity_supported')
    # Only now read mask pixels; transformation is frozen. No alternate mask-based search.
    rd,rc=official_mask(mp); raw=cv2.imread(rr.combined_mask_path,cv2.IMREAD_GRAYSCALE)
    if rd is None or raw is None or rd.shape!=ref.shape[:2] or raw.shape!=target.shape[:2] or set(np.unique(raw).tolist())!={0,1,2}:
        rec.update(reference_status='aligned_mask_shape_or_palette_mismatch',candidate_action='hold_mask_shape_or_palette_mismatch'); return rec
    h,w=raw.shape
    # Transform support, disc and cup using identical nearest-neighbor mapping.
    d=cv2.warpAffine(rd.astype(np.uint8),T,(w,h),flags=cv2.INTER_NEAREST)>0
    c=cv2.warpAffine(rc.astype(np.uint8),T,(w,h),flags=cv2.INTER_NEAREST)>0
    expected=rd.sum()*abs(np.linalg.det(T[:,:2])); cov=float(d.sum()/expected) if expected else 0.
    rec.update(aligned_disc_pixels=int(d.sum()),aligned_cup_pixels=int(c.sum()),reference_disc_coverage=cov,disc_dice=dice(raw!=0,d),cup1_dice=dice(raw==1,c),cup2_dice=dice(raw==2,c))
    if not (0.97<=cov<=1.03 and d.any() and c.any() and not (c&~d).any()): rec['candidate_action']='hold_reference_geometry'; return rec
    if rec['disc_dice']<DISC_DICE_MIN: rec['candidate_action']='hold_disc_disagreement'; return rec
    rec['verified_disc_target']=1
    v1,v2=rec['cup1_dice'],rec['cup2_dice']
    if max(v1,v2)>=CUP_DICE_MIN and abs(v1-v2)>=DICE_MARGIN:
        best=1 if v1>v2 else 2; rec.update(verified_cup_target=1,verified_vcdr_target=1,verified_cup_label=best,candidate_action='verified_aligned_compact_label_'+str(best))
    else: rec['candidate_action']='verified_aligned_disc_hold_cup'
    return rec


def main():
    print('GLAUCOMMA V4.5-A3.8.1 | RESOLUTION-AWARE REFUGE VERIFICATION | CPU',flush=True)
    base=safe_mount()/'MyDrive'/'Glaucomma_RimGraphDG'
    df,_=read_prior(base); _,flags=load_a36(base,df); prior=load_a37(base,df,flags); merged,prev,inv,st=load_a38(base,df,prior)
    pending=prev[prev.verified_cup_target.eq(0)].reset_index(drop=True); sub=df.set_index('sample_id').loc[pending.sample_id].reset_index()
    print('[PRIOR PASS] 1820 identities; 400 exact REFUGE results preserved; 400 pending; 12 pending REFUGE flags',flush=True)
    # Same mirror version, same hashes; cache preferred, automatic re-fetch only if needed.
    refroot=reference_root(base,inv); root=find_root(df)
    gates={k:globals()[k] for k in ['ALIGN_SIZE','SIFT_RATIO','MIN_TRAIN_MATCHES','MIN_HOLDOUT_MATCHES','MIN_INLIER_FRACTION','MAX_REPROJECTION_PX','MIN_FEATURE_SPAN','MIN_FG_COVERAGE','MIN_INTENSITY_NCC','MIN_GRADIENT_NCC','MAX_ROTATION_DEG','MIN_SCALE','MAX_SCALE','ALIGN_SEED','DISC_DICE_MIN','CUP_DICE_MIN','DICE_MARGIN']}
    cfg={'protocol':'a3.8.1_image_only_registration','version':EXPERIMENT_VERSION,'prior_A1':A1_HASHES,'prior_A33':A33_HASHES,'prior_A36':A36_HASHES,'prior_A37':A37_HASHES,'prior_A38':A38_HASHES,'gates':gates,'reference_handle':REFERENCE_HANDLE,'chunk_size':CHUNK_SIZE,'numpy':np.__version__,'pandas':pd.__version__,'opencv':cv2.__version__,'pillow':Image.__version__}
    sig=stable_hash(cfg); out=base/f'rimgraph_{EXPERIMENT_VERSION}_{sig[:12]}'; out.mkdir(parents=True,exist_ok=True)
    if (out/'run_config.json').exists(): require(read_json(out/'run_config.json')==cfg,'Config mismatch')
    else: save_json(out/'run_config.json',cfg)
    print('[REFERENCE CACHE]',refroot,flush=True); print('A3.8.1 output:',out,flush=True)
    rows=[]; prog=[]
    for s in range(0,len(sub),CHUNK_SIZE):
        e=min(s+CHUNK_SIZE,len(sub)); p=out/'chunks'/f'{s:05d}_{e:05d}.csv'; m=p.with_suffix('.commit.json'); status='NEW'; a=sub.iloc[s:e]; b=pending.iloc[s:e]
        if RESUME and p.is_file() and m.is_file():
            try:
                mark=read_json(m); require(mark['signature']==sig and mark['sha256']==sha_file(p) and mark['n']==len(a),'Shard hash mismatch'); q=pd.read_csv(p)
                for c in ['sample_id','label','image_sha256','mask_sha256','reference_image_sha256','reference_mask_sha256']:
                    require(q[c].tolist()==b[c].tolist(),'Shard identity mismatch '+c)
                if REVERIFY_RESUMED_INPUTS:
                    for _,x in a.iterrows(): relocate(x,root,True)
                    for _,x in b.iterrows():
                        for role in ['image','mask']: require(sha_file(refroot/x['reference_'+role+'_path'])==x['reference_'+role+'_sha256'],'Resumed reference hash mismatch')
                status='RESUME'
            except Exception as ex: print('[REPAIR]',s,type(ex).__name__,str(ex),flush=True)
        if status=='NEW':
            records=[]
            for i in range(s,e):
                records.append(check_aligned(sub.iloc[i],pending.iloc[i],root,refroot))
                print(f'  [{i+1}/400] {sub.iloc[i].sample_id} | {records[-1]["alignment_reason"]} | {records[-1]["candidate_action"]}',flush=True)
            q=pd.DataFrame(records); save_csv(p,q); save_json(m,{'signature':sig,'sha256':sha_file(p),'n':len(q)}); q=pd.read_csv(p)
        rows.append(q); prog.append({'start':s,'end':e,'status':status,'aligned':int(q.alignment_pass.sum()),'disc':int(q.verified_disc_target.sum()),'cup':int(q.verified_cup_target.sum())}); save_csv(out/'progress.csv',pd.DataFrame(prog)); print(f'[{status}] {e}/400 | alignment {q.alignment_pass.sum()}/{len(q)} | disc {q.verified_disc_target.sum()}/{len(q)} | cup {q.verified_cup_target.sum()}/{len(q)}',flush=True)
    r=pd.concat(rows,ignore_index=True); require(r.sample_id.tolist()==pending.sample_id.tolist(),'Pending coverage mismatch')
    save_csv(out/'resolution_verification.csv',r)
    # Keep every exact-reference result and every G1020 row unchanged.
    m=merged.set_index('sample_id'); u=r.set_index('sample_id')
    for c in ['verified_disc_target','verified_cup_target','verified_vcdr_target','verified_cup_label','candidate_action','disc_dice','cup1_dice','cup2_dice','reference_status']: m.loc[u.index,c]=u[c].values
    m.loc[u.index,'reference_kind']='third_party_mirror_image_only_alignment'
    m.loc[u.index,'reference_sha256']=u.reference_mask_sha256.values
    m.loc[u.index,'disc_status']=np.where(u.verified_disc_target.eq(1),'aligned_reference_matched','unverified'); m.loc[u.index,'cup_status']=np.where(u.verified_cup_target.eq(1),'aligned_reference_matched','unverified')
    m=m.reset_index(); keep=~m.sample_id.isin(u.index); pd.testing.assert_frame_equal(m[keep].reset_index(drop=True),merged[keep].reset_index(drop=True),check_dtype=False)
    require(m.classification_keep.eq(1).all(),'Classification retention failed')
    save_csv(out/'supervision_manifest.csv',m); save_csv(out/'flagged_case_review.csv',m[m.flagged.eq(1)])
    summary=m.groupby(['source','split','candidate_action'],dropna=False).size().rename('n').reset_index(); save_csv(out/'supervision_summary.csv',summary)
    unresolved=m[m.verified_disc_target.eq(0)|((m.verified_cup_target.eq(0))&~m.cup_status.eq('no_named_cup'))]; save_csv(out/'unresolved_targets.csv',unresolved)
    diagnostics=r.groupby(['alignment_method','alignment_reason','candidate_action'],dropna=False).size().rename('n').reset_index(); save_csv(out/'alignment_summary.csv',diagnostics)
    stat={'status':'COMPLETE' if r.verified_cup_target.eq(1).all() else 'COMPLETE_WITH_UNRESOLVED_REFERENCES','n':1820,'previous_exact_refuge_preserved':400,'pending_processed':400,'image_alignment_pass':int(r.alignment_pass.sum()),'new_verified_disc':int(r.verified_disc_target.sum()),'new_verified_cup':int(r.verified_cup_target.sum()),'new_flagged_verified_cup':int(r.loc[r.flagged.eq(1),'verified_cup_target'].sum()),'all_verified_disc':int(m.verified_disc_target.sum()),'all_verified_cup':int(m.verified_cup_target.sum()),'all_flagged_verified_cup':int(m.loc[m.flagged.eq(1),'verified_cup_target'].sum()),'unresolved_targets':len(unresolved),'training_authorized':False,'reference_provenance':st['reference_provenance'],'provenance_requires_human_confirmation':True,'no_original_data_modified':True,'no_retinal_images_exported':True,'no_ORIGA_evaluation':True,'complete_at':now()}
    save_json(out/'RUN_STATUS.json',stat); print(diagnostics.to_string(index=False)); print(summary.to_string(index=False)); print(stat)
    z=export38(out); print('Evidence ZIP:',z,flush=True)
    if AUTO_DOWNLOAD:
        try:
            from google.colab import files
            files.download(str(z))
        except Exception as e: print('Use Drive path:',e)

if __name__=='__main__': main()
