# GLAUCOMMA V4.5-A3.4 | CACHE-ONLY SOURCE-TRAINED DECISION FUSION
# One Colab cell. No retinal image loading, deep inference or GPU training.
MODEL_IDS = ['E','F','C','G']
CPU_THREADS = 4
RESUME = True
AUTO_DOWNLOAD = True
EXPERIMENT_VERSION = 'a3_4_v1'
PRIOR_RUN = 'rimgraph_a3_3_v1_acee4fad6a1b'
DRIVE_HOME_OVERRIDE = ''
BASE_C = 0.01  # fixed, predeclared; no external tuning
N_FOLDS = 5
STRUCT_FLOOR = 0.40
FUSION_L2 = 0.05
BOOTSTRAP_DRAWS = 1000
SEED = 2029
import os, json, hashlib, math, tempfile, pickle, io, zipfile, platform, warnings
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import scipy, sklearn
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning, InconsistentVersionWarning
from sklearn.metrics import (roc_auc_score, average_precision_score, roc_curve, confusion_matrix,
    balanced_accuracy_score, brier_score_loss, log_loss, matthews_corrcoef, f1_score)
from threadpoolctl import threadpool_limits
FEATURE_DIM=256
BRANCHES=['global','local','graph','struct']
TOL={'rebuild_max':2e-5}

PRIOR_HASHES={'C_5c3b8ea26fa5/COMPLETED.json': '82aec0c571773908331656284b2de0de76ce5ac0aa1e592c98727f3224eb5bb2', 'E_2bb506e589a7/COMPLETED.json': 'f765159f3d58fbf8c7d1178a55347749230f5a10c593f40129e955a51de6c2cf', 'F_2029886085f4/COMPLETED.json': '049c943b039ccec77ed6cf1ee54dfee236d9c7045a931428c7d216cfd7adc77d', 'G_61b791027421/COMPLETED.json': 'b746ab082e83084c9ca2bd2bd976117e9828a3f03fb6427e12903bb830c3a406', 'input_fingerprints.csv': 'a6debc8adf5c400afd22546e7763232cba631637faa6c1a51ddd4df280d573c9', 'run_config.json': '5e06badd502649197cfb1d9e9075caca53667eac23c90371795c0c5dd1b51e63'}
PRIOR_FOLDERS={'E': 'E_2bb506e589a7', 'F': 'F_2029886085f4', 'C': 'C_5c3b8ea26fa5', 'G': 'G_61b791027421'}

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

def design_matrix(a, indices):
    # Probe projected vectors before gating, or the native fused vector.
    return a['fused'] if indices==[4] else a['stack'][:,indices,:].reshape(len(a['label']),-1)

def sigmoid64(z):
    from scipy.special import expit
    return expit(np.asarray(z,dtype=np.float64))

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

def pinned_prior(path):
    for name,h in PRIOR_HASHES.items():
        p=path/name
        require(p.is_file() and sha_file(p)==h,f'Audited A3.3 artifact differs: {name}')
    cfg=read_json(path/'run_config.json'); sig=stable_hash(cfg)
    require(sig.startswith('acee4fad6a1b') and cfg['chunk_size']==32,'Prior root identity mismatch')
    frame=pd.read_csv(path/'input_fingerprints.csv',dtype={'sample_id':str,'source':str,'fingerprint':str})
    expected={'train':{('G1020',0):579,('G1020',1):237,('REFUGE',0):576,('REFUGE',1):64},'val':{('G1020',0):145,('G1020',1):59,('REFUGE',0):144,('REFUGE',1):16},'test':{('ORIGA',0):482,('ORIGA',1):168}}
    require(set(frame.split)==set(expected),'Unexpected split')
    splits={s:frame[frame.split==s].reset_index(drop=True) for s in expected}
    for s,df in splits.items():
        require(df.groupby(['source','label']).size().to_dict()==expected[s],f'Wrong counts {s}')
        require(df.sample_id.is_unique and df.fingerprint.notna().all(),f'Wrong IDs {s}')
    for i,a in enumerate(splits):
        for b in list(splits)[i+1:]:
            require(not set(splits[a].sample_id)&set(splits[b].sample_id),'Overlapping sample IDs')
            require(not set(splits[a].fingerprint)&set(splits[b].fingerprint),'Overlapping fingerprints')
    return cfg,sig,splits


def prior_job(prior,mid,root_sig):
    d=prior/PRIOR_FOLDERS[mid]; job=read_json(d/'job.json'); sig=job['signature']
    require(job['model']==mid and job['input_signature']==root_sig and stable_hash({k:v for k,v in job.items() if k!='signature'})==sig,'A3.3 job identity mismatch')
    require(job['active']==([0,1,3] if mid=='C' else [0,1,2,3]),'Wrong active branches')
    m=checked_marker(d,d/'COMPLETED.json',sig); require(m['replay']['passed'] and m['n_test']==650,'Missing A3.3 replay')
    sel=checked_marker(d,d/'SOURCE_SELECTION_COMPLETE.json',sig)
    require(sel['n_probes']==len(job['probe_plan']),'Prior probe count mismatch')
    return d,job,sel


def read_shards(d,split,df,job):
    parts=[]; hashes={}
    for start in range(0,len(df),32):
        end=min(start+32,len(df)); p=d/'features'/split/f'{start:05d}_{end:05d}.npz'; flag=p.with_suffix('.json')
        require(p.is_file() and flag.is_file(),f'Missing cache {p}; restore original A3.3 cache')
        meta=read_json(flag); h=sha_file(p)
        require(meta.get('signature')==job['signature'] and meta.get('sha256')==h and meta.get('n')==end-start,f'Invalid feature shard {p}')
        a=read_npz(p); cache_valid(a,df.iloc[start:end],job['active']); parts.append(a); hashes[str(p.relative_to(d))]=h
    a={k:np.concatenate([p[k] for p in parts],axis=0) for k in parts[0]}
    cache_valid(a,df,job['active']); print(f'[CACHE PASS] {job["model"]} {split} {len(df)}/{len(df)}',flush=True)
    return a,hashes


def source_hash(tr,va):
    h=hashlib.sha256()
    for split,a in [('train',tr),('val',va)]:
        for k in ['ids','source','label','stack','fused']:
            v=np.ascontiguousarray(a[k]); h.update(f'{split}:{k}:{v.dtype}:{v.shape}'.encode()); h.update(v.tobytes())
    return h.hexdigest()


def prior_predictions(d,job,sel,a,split):
    df=pd.read_csv(d/f'{split}_predictions.csv',dtype={'sample_id':str})
    require(set(df.probe)==set(job['probe_plan'])|{'native'},'Prior prediction plan mismatch')
    require(len(df)==len(a['ids'])*(len(job['probe_plan'])+1),'Prior prediction count mismatch')
    rows=[]; ordered=[]
    for name,g in df.groupby('probe',sort=False):
        require(g.sample_id.is_unique,'Duplicate prior IDs'); g=g.set_index('sample_id').loc[a['ids']].reset_index()
        require(np.array_equal(g.label,a['label']) and np.array_equal(g.source,a['source']),'Prior labels/source mismatch')
        require(set(g.model)=={job['model']} and set(g.split)=={split},'Prior identity mismatch')
        if name=='native': pred=a['logit']
        else:
            # Only trusted local PKLs anchored by the audited completion hash.
            rel=f'probes/{name}.pkl'; require(sha_file(d/rel)==sel['files'][rel],'Prior PKL hash mismatch')
            with warnings.catch_warnings():
                warnings.simplefilter('error',InconsistentVersionWarning)
                with open(d/rel,'rb') as f: obj=pickle.load(f)
            require(obj['signature']==job['signature'] and obj['probe']==name and obj['indices']==job['probe_plan'][name],'Prior PKL identity mismatch')
            pred=obj['pipeline'].decision_function(design_matrix(a,obj['indices']))
        err=float(np.max(np.abs(pred-g.logit.to_numpy())))
        require(np.allclose(pred,g.logit.to_numpy(),atol=5e-5,rtol=2e-5),f'{split}/{name} score replay differs: {err}')
        rows.append({'model':job['model'],'split':split,'probe':name,'n':len(g),'max_abs_logit_error':err,'passed':True})
        g['configuration']='a33_'+name; g['family']='A3.3 reference'; g['selected_primary']=0; g['selected_macro']=0
        ordered.append(g[['model','split','sample_id','source','label','configuration','family','logit','prob_calibrated','threshold','selected_primary','selected_macro']])
    return pd.concat(ordered,ignore_index=True),pd.DataFrame(rows)


def fit_base(X,y):
    p=make_pipeline(StandardScaler(),LogisticRegression(C=BASE_C,penalty='l2',solver='lbfgs',max_iter=3000,tol=1e-7,random_state=SEED))
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning); p.fit(X,y)
    return p


def make_folds(a):
    strata=np.char.add(np.char.add(a['source'].astype(str),':'),a['label'].astype(str))
    folds=list(StratifiedKFold(n_splits=N_FOLDS,shuffle=True,random_state=SEED).split(np.zeros(len(strata)),strata))
    assignment=np.full(len(strata),-1,dtype=int)
    for i,(tr,ho) in enumerate(folds):
        require(not np.intersect1d(tr,ho).size and (assignment[ho]<0).all(),'Fold overlap')
        require(set(strata[tr])==set(strata) and set(strata[ho])==set(strata),'Missing domain/class stratum'); assignment[ho]=i
    require((assignment>=0).all(),'Incomplete OOF partition'); return folds,assignment


def branch_fit(a,b,folds,dest,sig):
    name=BRANCHES[b]; rel=f'base/{name}.pkl'; nr=f'base/{name}_oof.npz'; marker=dest/f'base/{name}.json'
    if marker.exists():
        require(RESUME,'Existing branch; use RESUME=True'); checked_marker(dest,marker,sig)
        with open(dest/rel,'rb') as f: obj=pickle.load(f)
        arr=read_npz(dest/nr); require(np.array_equal(arr['ids'],a['ids']) and np.array_equal(arr['label'],a['label']),'OOF identity mismatch')
        require(obj['signature']==sig and obj['branch']==name and obj['C']==BASE_C,'Base identity mismatch')
        require(arr['oof'].shape==(len(a['ids']),) and np.isfinite(arr['oof']).all(),'Invalid OOF')
        print('[RESUME] base',name,flush=True); return obj,arr['oof']
    X=design_matrix(a,[b]); y=a['label']; oof=np.full(len(y),np.nan,dtype=float)
    for i,(tr,ho) in enumerate(folds):
        p=fit_base(X[tr],y[tr]); oof[ho]=p.decision_function(X[ho]); print(f'[OOF] {name} fold {i+1}/{len(folds)}',flush=True)
    require(np.isfinite(oof).all(),'Incomplete OOF'); p=fit_base(X,y)
    obj={'signature':sig,'branch':name,'index':b,'C':BASE_C,'pipeline':p,'mean':float(oof.mean()),'std':max(float(oof.std()),1e-8),'fit_split':'source_train'}
    atomic_bytes(dest/rel,pickle.dumps(obj,protocol=pickle.HIGHEST_PROTOCOL)); buf=io.BytesIO(); np.savez_compressed(buf,ids=a['ids'],label=y,oof=oof); atomic_bytes(dest/nr,buf.getvalue())
    mark(dest,marker,sig,[rel,nr]); print('[BASE COMPLETE]',name,flush=True); return obj,oof


def score_columns(a,base,native_scale):
    d={k:(v['pipeline'].decision_function(design_matrix(a,[v['index']]))-v['mean'])/v['std'] for k,v in base.items()}
    d['native']=(a['logit'].astype(float)-native_scale[0])/native_scale[1]
    require(all(np.isfinite(x).all() for x in d.values()),'Nonfinite branch scores'); return d

def plan_configs(active):
    names=[BRANCHES[i] for i in active]
    p={f'base_{n}':{'branches':[n],'mode':'equal','balanced':False,'floor':0.0} for n in names}
    for k,ns in [('equal_global_struct',['global','struct']),('equal_roi_struct',['local','struct']),('equal_no_graph',['global','local','struct'])]+([('equal_all',names)] if 'graph' in names else []):
        p[k]={'branches':ns,'mode':'equal','balanced':False,'floor':0.0}
    for k,mode,balanced,floor in [('ridge_signed','ridge',False,0.),('simplex','simplex',False,0.),('simplex_prior','simplex',False,STRUCT_FLOOR),('balanced_simplex','simplex',True,0.),('balanced_prior','simplex',True,STRUCT_FLOOR)]:
        p[k]={'branches':names,'mode':mode,'balanced':balanced,'floor':floor}
    p['native_struct_equal']={'branches':['native','struct'],'mode':'equal','balanced':False,'floor':0.0}
    return p


def fit_fusion(spec,columns,y,source):
    names=spec['branches']; X=np.column_stack([columns[n] for n in names]); k=X.shape[1]
    target=np.full(k,1/k); sw=np.ones(len(y),dtype=float)
    if spec['balanced']:
        for s in np.unique(source): sw[source==s]=len(y)/(len(np.unique(source))*int((source==s).sum()))
    sw/=sw.sum()
    if spec['mode']=='equal':
        # Fixed weights, no label-trained fusion: source-validation intercept/temperature below.
        return target,0.0
    lower=np.zeros(k); lower[names.index('struct')]=float(spec['floor'])
    if spec['mode']=='simplex':
        initial=lower+(1-lower.sum())/k; bounds=[(float(v),1.) for v in lower]+[(-15.,15.)]
        constraints=[{'type':'eq','fun':lambda q:float(q[:-1].sum()-1),'jac':lambda q:np.r_[np.ones(k),0.]}]
    else:
        initial=target; bounds=[(-10.,10.)]*k+[(-15.,15.)]; constraints=[]
    def loss(q):
        w,b=q[:-1],q[-1]; z=X@w+b
        return float(np.dot(sw,np.logaddexp(0,z)-y*z)+FUSION_L2*np.sum((w-target)**2))
    def grad(q):
        w,b=q[:-1],q[-1]; residual=sw*(expit(X@w+b)-y)
        return np.r_[X.T@residual+2*FUSION_L2*(w-target),residual.sum()]
    init=np.r_[initial,np.log((y.mean()+1e-6)/(1-y.mean()+1e-6))]
    fit=minimize(loss,init,jac=grad,bounds=bounds,constraints=constraints,method='SLSQP',options={'maxiter':500,'ftol':1e-10})
    require(fit.success and np.isfinite(fit.x).all(),f'Fusion optimizer failed: {fit.message}')
    w,b=fit.x[:-1],float(fit.x[-1])
    if spec['mode']=='simplex': require(abs(w.sum()-1)<1e-7 and (w>=lower-1e-7).all(),'Fusion constraint violation')
    return w,b


def apply_fusion(obj,cols):
    return np.column_stack([cols[n] for n in obj['spec']['branches']])@np.asarray(obj['weights'])+obj['intercept']


def calibrate(y,z):
    # Positive slope plus offset, source validation only. Necessary for centered base scores.
    y=np.asarray(y,dtype=float); z=np.asarray(z,dtype=float)
    def obj(q):
        v=z*q[0]+q[1]; return float(np.mean(np.logaddexp(0,v)-y*v))
    def jac(q):
        r=expit(z*q[0]+q[1])-y; return np.array([np.mean(r*z),np.mean(r)])
    fit=minimize(obj,[1.,0.],jac=jac,method='L-BFGS-B',bounds=[(.05,20.),(-20.,20.)],options={'maxiter':500,'ftol':1e-12})
    require(fit.success and np.isfinite(fit.x).all(),'Calibration optimization failed')
    slope,bias=map(float,fit.x); return slope,bias,threshold_val(y,expit(slope*z+bias))


def val_rank(y,z,s):
    macro,domains=rank_scores(y,z,s)
    return {'val_macro_auroc':macro,'val_worst_auroc':min(x[1] for x in domains),**{f'val_auroc_{x[0]}':x[1] for x in domains}}


def prediction_table(a,obj,cols,mid,split,selected):
    z=apply_fusion(obj,cols); p=expit(obj['cal_slope']*z+obj['cal_bias'])
    return pd.DataFrame({'model':mid,'split':split,'sample_id':a['ids'],'source':a['source'],'label':a['label'],'configuration':obj['configuration'],
                         'family':obj['spec']['mode'] if obj['configuration']!='native_struct_equal' else 'fixed_native_hybrid',
                         'logit':z,'prob_calibrated':p,'threshold':obj['threshold'],'selected_primary':int(obj['configuration']==selected['primary']),
                         'selected_macro':int(obj['configuration']==selected['macro'])})


def metrics_table(df):
    rows=[]
    for name,g in df.groupby('configuration',sort=False):
        for dom,q in [('pooled',g),*list(g.groupby('source'))]:
            y=q.label.to_numpy(); p=q.prob_calibrated.to_numpy(); th=float(q.threshold.iloc[0]); pred=p>=th
            tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel(); fpr,tpr,_=roc_curve(y,p)
            ece=0.
            for i in range(15):
                m=(p>=i/15)&((p<(i+1)/15) if i<14 else (p<=1))
                if m.any(): ece+=m.mean()*abs(p[m].mean()-y[m].mean())
            rows.append({'model':q.model.iloc[0],'split':q.split.iloc[0],'configuration':name,'domain':dom,'n':len(q),'n_positive':int(y.sum()),
                         'auroc':roc_auc_score(y,p),'auprc':average_precision_score(y,p),'balanced_accuracy':balanced_accuracy_score(y,pred),
                         'sensitivity':tp/(tp+fn),'specificity':tn/(tn+fp),'sensitivity_at_95_specificity':float(max(tpr[fpr<=.05+1e-12])),
                         'brier':brier_score_loss(y,p),'nll':log_loss(y,p,labels=[0,1]),'ece_15':ece,'f1':f1_score(y,pred,zero_division=0),'mcc':matthews_corrcoef(y,pred),
                         'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'threshold':th,'selected_primary':int(q.selected_primary.iloc[0]),'selected_macro':int(q.selected_macro.iloc[0])})
    return pd.DataFrame(rows)


def paired_results(df,plan,selected):
    groups={k:g.set_index('sample_id').sort_index() for k,g in df.groupby('configuration')}; ref=groups['a33_native']; y=ref.label.to_numpy(); counts=bootstrap_counts(y,BOOTSTRAP_DRAWS)
    pairs=[(r,k) for k in plan for r in ('a33_native','a33_struct')]
    pairs += [('simplex','simplex_prior'),('balanced_simplex','balanced_prior'),('simplex','balanced_simplex'),('simplex_prior','balanced_prior')]
    if 'equal_all' in plan: pairs.append(('equal_no_graph','equal_all'))
    pairs += [(selected['prior_primary'],selected['primary']),(selected['prior_macro'],selected['macro'])]
    pairs=list(dict.fromkeys(pairs)); vals={}
    for k in sorted(set(x for pair in pairs for x in pair)):
        g=groups[k]; require(g.index.equals(ref.index) and g.label.equals(ref.label),'Paired ID mismatch'); p=g.prob_calibrated.to_numpy()
        vals[k]=(roc_auc_score(y,p),average_precision_score(y,p),*weighted_rank_metrics(y,p,counts))
    rows=[]
    for a,b in pairs:
        x,z=vals[a],vals[b]; ac=np.percentile(z[2]-x[2],[2.5,97.5]); ap=np.percentile(z[3]-x[3],[2.5,97.5])
        rows.append({'model':df.model.iloc[0],'reference':a,'comparison':b,'n_paired':len(y),'delta_auroc':z[0]-x[0],'auc_ci_low':ac[0],'auc_ci_high':ac[1],
                     'delta_auprc':z[1]-x[1],'ap_ci_low':ap[0],'ap_ci_high':ap[1],'bootstrap_draws':BOOTSTRAP_DRAWS,'selected_primary_contrast':int(b==selected['primary']),'selected_macro_contrast':int(b==selected['macro'])})
    return pd.DataFrame(rows)


def run_model(mid,prior,root,prior_sig,splits,settings_sig):
    d,job,sel=prior_job(prior,mid,prior_sig); sig=stable_hash({'settings':settings_sig,'job':job,'source_feature_sha256':sel['source_feature_sha256']})
    dest=root/f'{mid}_{sig[:12]}'; dest.mkdir(parents=True,exist_ok=True)
    final=dest/'COMPLETED.json'; lock=dest/'SOURCE_SELECTION_COMPLETE.json'
    if final.exists():
        require(RESUME,'Existing complete job; use RESUME=True'); checked_marker(dest,final,sig); checked_marker(dest,lock,sig)
        print('[RESUME COMPLETE]',mid,flush=True); return dest
    tr,th=read_shards(d,'train',splits['train'],job); va,vh=read_shards(d,'val',splits['val'],job)
    require(source_hash(tr,va)==sel['source_feature_sha256'],'Source feature bytes differ from audited A3.3 selection')
    vp,replay_val=prior_predictions(d,job,sel,va,'val')
    plan=plan_configs(job['active']); folds,assignment=make_folds(tr)
    provenance={'signature':sig,'model':mid,'prior_job':job['signature'],'prior_source_feature_sha256':sel['source_feature_sha256'],'source_shards':{**th,**vh},'plan':plan}
    if (dest/'job.json').exists(): require(read_json(dest/'job.json')==provenance,'Existing job provenance differs')
    else: save_json(dest/'job.json',provenance)
    base={}; oof={}; base_files=[]
    for b in job['active']:
        name=BRANCHES[b]; obj,raw=branch_fit(tr,b,folds,dest,sig); base[name]=obj; oof[name]=(raw-obj['mean'])/obj['std']; base_files.extend([f'base/{name}.pkl',f'base/{name}_oof.npz',f'base/{name}.json'])
    native_scale=[float(tr['logit'].mean(dtype=np.float64)),max(float(tr['logit'].std(dtype=np.float64)),1e-8)]
    # Native classifier was trained on these source images; not OOF. Fixed hybrid is not eligible for source selection.
    oof['native']=(tr['logit'].astype(float)-native_scale[0])/native_scale[1]; vc=score_columns(va,base,native_scale)
    fdf=pd.DataFrame({'sample_id':tr['ids'],'source':tr['source'],'label':tr['label'],'fold':assignment,**{f'oof_{k}':v for k,v in oof.items() if k!='native'}})
    if not lock.exists():
        save_csv(dest/'oof_source_scores.csv',fdf)
        save_json(dest/'score_scaling.json',{'base':{k:{'mean':v['mean'],'std':v['std'],'C':v['C']} for k,v in base.items()},'native':{'mean':native_scale[0],'std':native_scale[1],'in_sample_native':True}})
    objs={}; rows=[]; fpaths=[]
    for name,spec in plan.items():
        rel=f'fusion/{name}.pkl'; jr=f'fusion/{name}.json'; marker=dest/f'fusion/{name}.commit.json'
        if marker.exists():
            require(RESUME,'Existing fusion; use RESUME=True'); checked_marker(dest,marker,sig)
            with open(dest/rel,'rb') as f: obj=pickle.load(f)
            require(obj['signature']==sig and obj['configuration']==name and obj['spec']==spec,'Fusion identity mismatch')
            rec=read_json(dest/jr); print('[RESUME] fusion',name,flush=True)
        else:
            require(not lock.exists(),'Locked source selection missing a fusion artifact')
            w,b=fit_fusion(spec,oof,tr['label'],tr['source']); obj={'signature':sig,'configuration':name,'spec':spec,'weights':w.tolist(),'intercept':b,'native_scale':native_scale,'base_models':{k:base[k] for k in spec['branches'] if k!='native'},'fit_scope':'source_train_oof' if name!='native_struct_equal' else 'fixed_native_hybrid'}
            z=apply_fusion(obj,vc); slope,bias,threshold=calibrate(va['label'],z); obj.update(cal_slope=slope,cal_bias=bias,threshold=threshold)
            rec={'model':mid,'configuration':name,'eligible':int(name!='native_struct_equal'),'mode':spec['mode'],'balanced':int(spec['balanced']),'struct_floor':spec['floor'],'cal_slope':slope,'cal_bias':bias,'threshold':threshold,'intercept':b,**{f'weight_{n}':float(w[spec['branches'].index(n)]) if n in spec['branches'] else 0. for n in [*BRANCHES,'native']},**val_rank(va['label'],z,va['source'])}
            atomic_bytes(dest/rel,pickle.dumps(obj,protocol=pickle.HIGHEST_PROTOCOL)); save_json(dest/jr,rec); mark(dest,marker,sig,[rel,jr]); print(f'[FUSION] {mid}/{name} macro={rec["val_macro_auroc"]:.4f} worst={rec["val_worst_auroc"]:.4f}',flush=True)
        objs[name]=obj; rows.append(rec); fpaths.extend([rel,jr,str(marker.relative_to(dest))])
    tab=pd.DataFrame(rows); elig=tab[tab.eligible==1]
    ref_rows=[{'configuration':n,**val_rank(g.label.to_numpy(),g.logit.to_numpy(),g.source.to_numpy())} for n,g in vp.groupby('configuration')]
    refs=pd.DataFrame(ref_rows)
    def choose(t,primary):
        cols=['val_worst_auroc','val_macro_auroc'] if primary else ['val_macro_auroc','val_worst_auroc']
        return t.sort_values(cols+['configuration'],ascending=[False,False,True]).iloc[0].configuration
    selected={'primary':choose(elig,True),'macro':choose(elig,False),'prior_primary':choose(refs,True),'prior_macro':choose(refs,False),'rule':'maximize worst-domain AUROC, then macro AUROC, then lexical configuration; secondary macro-first; fixed hybrid excluded'}
    if lock.exists():
        checked_marker(dest,lock,sig); require(read_json(dest/'source_choices.json')==selected,'Locked source choices differ')
    else:
        save_csv(dest/'selection.csv',tab); save_csv(dest/'prior_source_ranking.csv',refs); save_json(dest/'source_choices.json',selected)
        mark(dest,lock,sig,['job.json','oof_source_scores.csv','score_scaling.json','selection.csv','prior_source_ranking.csv','source_choices.json',*base_files,*fpaths],selected=selected)
    print('[SOURCE LOCK]',mid,selected,flush=True)
    # No external cache or external prediction values loaded before this commit.
    te,eh=read_shards(d,'test',splits['test'],job); tp,replay_test=prior_predictions(d,job,sel,te,'test'); tc=score_columns(te,base,native_scale)
    vp=pd.concat([vp,*[prediction_table(va,obj,vc,mid,'val',selected) for obj in objs.values()]],ignore_index=True)
    tp=pd.concat([tp,*[prediction_table(te,obj,tc,mid,'test',selected) for obj in objs.values()]],ignore_index=True)
    summ=pd.concat([metrics_table(vp),metrics_table(tp)],ignore_index=True); pairs=paired_results(tp,plan,selected)
    for n,df in [('val_predictions.csv',vp),('test_predictions.csv',tp),('summary.csv',summ),('paired_deltas.csv',pairs),('cache_replay.csv',pd.concat([replay_val,replay_test],ignore_index=True))]: save_csv(dest/n,df)
    save_json(dest/'cache_provenance.json',{'source_hash':source_hash(tr,va),'source_shards':{**th,**vh},'test_shards':eh,'prior_job':job['signature']})
    mark(dest,final,sig,['job.json','SOURCE_SELECTION_COMPLETE.json','selection.csv','prior_source_ranking.csv','source_choices.json','score_scaling.json','val_predictions.csv','test_predictions.csv','summary.csv','paired_deltas.csv','cache_replay.csv','cache_provenance.json'],n_configs=len(objs),n_test=len(te['ids']),source_choices=selected)
    print(f'[COMPLETE] {mid}: {len(objs)} new configurations',flush=True)
    print(summ[(summ.split=='test')&(summ.domain=='pooled')][['configuration','auroc','auprc','balanced_accuracy','sensitivity_at_95_specificity','selected_primary']].round(4).to_string(index=False),flush=True)
    return dest


def export_evidence(root,status,completed):
    save_csv(root/'progress.csv',pd.DataFrame(status)); save_json(root/'RUN_STATUS.json',{'status':'COMPLETE' if len(completed)==len(MODEL_IDS) else 'PARTIAL','models':status,'updated':now()})
    names=['run_config.json','progress.csv','RUN_STATUS.json']; tables={k:[] for k in ['summary.csv','selection.csv','paired_deltas.csv','cache_replay.csv']}
    for mid,d in completed.items():
        sig=read_json(d/'job.json')['signature']; m=checked_marker(d,d/'COMPLETED.json',sig); checked_marker(d,d/'SOURCE_SELECTION_COMPLETE.json',sig)
        names.extend(str((d/f).relative_to(root)) for f in [*m['files'],'COMPLETED.json','oof_source_scores.csv'])
        for k in tables: tables[k].append(pd.read_csv(d/k))
    for k,parts in tables.items():
        if parts: save_csv(root/k,pd.concat(parts,ignore_index=True)); names.append(k)
    if completed:
        choices=[]
        for mid,d in completed.items():
            sel=read_json(d/'source_choices.json'); ss=pd.read_csv(d/'summary.csv')
            for rule in ['primary','macro']:
                for origin,key in [('A3.4',rule),('A3.3','prior_'+rule)]:
                    config=sel[key]; vv=ss[(ss.configuration==config)&(ss.split=='val')&ss.domain.isin(['G1020','REFUGE'])]
                    tt=ss[(ss.configuration==config)&(ss.split=='test')&(ss.domain=='pooled')].iloc[0]
                    require(len(vv)==2,'Missing source-domain metrics')
                    choices.append({'model':mid,'rule':rule,'origin':origin,'configuration':config,'val_macro_auroc':float(vv.auroc.mean()),'val_worst_auroc':float(vv.auroc.min()),'external_auroc':tt.auroc,'external_auprc':tt.auprc,'external_balanced_accuracy':tt.balanced_accuracy,'external_sens_at_95_spec':tt.sensitivity_at_95_specificity})
        table=pd.DataFrame(choices); save_csv(root/'locked_choices_summary.csv',table); names.append('locked_choices_summary.csv')
        print('\n=== SOURCE-LOCKED CHOICES (ORIGA exploratory only) ===',flush=True); print(table.round(4).to_string(index=False),flush=True)
    names=sorted(set(names)); manifest=[{'file':n,'bytes':(root/n).stat().st_size,'sha256':sha_file(root/n)} for n in names]; save_json(root/'EXPORT_MANIFEST.json',manifest)
    zip_path=root.parent/(root.name+'_'+'-'.join(sorted(completed))+'_LIGHTWEIGHT.zip'); tmp=zip_path.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for n in names+['EXPORT_MANIFEST.json']: z.write(root/n,n)
    os.replace(tmp,zip_path); print('Evidence ZIP:',zip_path,f'({zip_path.stat().st_size/2**20:.2f} MiB)',flush=True); return zip_path


def main():
    require(MODEL_IDS and len(set(MODEL_IDS))==len(MODEL_IDS) and set(MODEL_IDS)<=set(PRIOR_FOLDERS),'Choose C/E/F/G')
    require(EXPERIMENT_VERSION.startswith('a3_4_') and 0<STRUCT_FLOOR<1 and BASE_C>0 and N_FOLDS>=2 and FUSION_L2>=0 and BOOTSTRAP_DRAWS>=100,'Invalid settings')
    print('='*72+'\nGLAUCOMMA V4.5-A3.4 | CACHE-ONLY DECISION FUSION | CPU\n'+'='*72,flush=True)
    home=Path(DRIVE_HOME_OVERRIDE) if DRIVE_HOME_OVERRIDE else safe_mount()/'MyDrive'/'Glaucomma_RimGraphDG'
    prior=home/PRIOR_RUN; require(prior.is_dir(),f'Missing prior A3.3 Drive folder: {prior}')
    cfg,psig,splits=pinned_prior(prior)
    require(sklearn.__version__==cfg['runtime']['sklearn'],f'Prior PKL sklearn version is {cfg["runtime"]["sklearn"]}; current {sklearn.__version__}. Use matching runtime or install matching sklearn and restart before running.')
    runtime={'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'scipy':scipy.__version__,'arch':platform.machine()}
    nthreads=max(1,min(CPU_THREADS,len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 1)))
    settings={'protocol':'a3.4-source-oof-decision-fusion-v1','version':EXPERIMENT_VERSION,'prior_run':PRIOR_RUN,'prior_signature':psig,'prior_hashes':PRIOR_HASHES,'runtime':runtime,'threads':nthreads,
              'base_C':BASE_C,'folds':N_FOLDS,'struct_floor':STRUCT_FLOOR,'fusion_L2':FUSION_L2,'bootstrap_draws':BOOTSTRAP_DRAWS,'seed':SEED,
              'plans':{m:plan_configs([0,1,3] if m=='C' else [0,1,2,3]) for m in sorted(PRIOR_FOLDERS)},'selection':'worst-domain then macro then lexical; secondary macro-first; fixed hybrid excluded',
              'limitations':'Frozen backbone trained on source train; OOF applies to lightweight branch heads only. Source validation reused; ORIGA previously explored. Single seed, no patient grouping.'}
    sig=stable_hash(settings); root=home/f'rimgraph_{EXPERIMENT_VERSION}_{sig[:12]}'; root.mkdir(parents=True,exist_ok=True)
    if (root/'run_config.json').exists(): require(RESUME and read_json(root/'run_config.json')==settings,'Existing run incompatible or RESUME=False')
    else: save_json(root/'run_config.json',settings)
    print('[PRIOR PASS] audited A3.3 identity and splits verified; no dataset download',flush=True); print('A3.4 output:',root,flush=True)
    print('[PLAN]',{m:len(settings['plans'][m]) for m in MODEL_IDS},flush=True)
    status=[]; completed={}
    with threadpool_limits(limits=nthreads):
        for mid in MODEL_IDS:
            try:
                print('\nMODEL',mid,flush=True); d=run_model(mid,prior,root,psig,splits,sig); completed[mid]=d; status.append({'model':mid,'status':'COMPLETE','folder':d.name})
            except Exception as exc:
                import traceback; traceback.print_exc(); status.append({'model':mid,'status':'ERROR','error':str(exc)})
            save_csv(root/'progress.csv',pd.DataFrame(status))
    out=export_evidence(root,status,completed)
    if AUTO_DOWNLOAD:
        from google.colab import files
        files.download(str(out))
    print('[PASS] All requested models completed. Upload lightweight ZIP.' if len(completed)==len(MODEL_IDS) else '[ACTION] Partial output. Upload error log or rerun unchanged.',flush=True)

if __name__=='__main__':
    main()
