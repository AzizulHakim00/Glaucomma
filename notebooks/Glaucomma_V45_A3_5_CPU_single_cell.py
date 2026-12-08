# GLAUCOMMA V4.5-A3.5 | SOURCE-DOMAIN FAILURE ANALYSIS | CPU ONLY
# Single cell; read-only A1/A3.3/A3.4 inputs; no retinal images or ORIGA evaluation.
MODEL_IDS = ['E','F','C','G']
CPU_THREADS = 4
RESUME = True
AUTO_DOWNLOAD = True
EXPERIMENT_VERSION = 'a3_5_v1'
DRIVE_HOME_OVERRIDE = ''
PRIOR_RUN = 'rimgraph_a3_3_v1_acee4fad6a1b'
FUSION_RUN = 'rimgraph_a3_4_v1_9732ddef9678'
A1_RUN = 'rimgraph_ablation_v1'
BASE_C = 0.01
SEED = 2029
BOOTSTRAP_DRAWS = 1000
import os, json, hashlib, math, tempfile, pickle, zipfile, platform, warnings
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import scipy, sklearn
from scipy.special import expit
from scipy.stats import spearmanr, fisher_exact
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score, roc_curve
from threadpoolctl import threadpool_limits
FEATURE_DIM=256
BRANCHES=['global','local','graph','struct']
TOL={'rebuild_max':2e-5}
DOMAINS=['G1020','REFUGE']
VARIANTS=['pooled','domain_balanced','domain_class_balanced','remove_class_conditional_shift','G1020_only','REFUGE_only']
PRIOR_HASHES={'C_5c3b8ea26fa5/COMPLETED.json': '82aec0c571773908331656284b2de0de76ce5ac0aa1e592c98727f3224eb5bb2', 'E_2bb506e589a7/COMPLETED.json': 'f765159f3d58fbf8c7d1178a55347749230f5a10c593f40129e955a51de6c2cf', 'F_2029886085f4/COMPLETED.json': '049c943b039ccec77ed6cf1ee54dfee236d9c7045a931428c7d216cfd7adc77d', 'G_61b791027421/COMPLETED.json': 'b746ab082e83084c9ca2bd2bd976117e9828a3f03fb6427e12903bb830c3a406', 'input_fingerprints.csv': 'a6debc8adf5c400afd22546e7763232cba631637faa6c1a51ddd4df280d573c9', 'run_config.json': '5e06badd502649197cfb1d9e9075caca53667eac23c90371795c0c5dd1b51e63'}
PRIOR_FOLDERS={'E': 'E_2bb506e589a7', 'F': 'F_2029886085f4', 'C': 'C_5c3b8ea26fa5', 'G': 'G_61b791027421'}

FUSION_PROVENANCE={'C': 'C_c2fffce6afd8/cache_provenance.json', 'E': 'E_af45c133c0c6/cache_provenance.json', 'F': 'F_6064dfe3568b/cache_provenance.json', 'G': 'G_863cff401d6d/cache_provenance.json'}
FUSION_HASHES={'C_c2fffce6afd8/cache_provenance.json': '3f2ee91ae3fbc293cb1675427a9031da3016dcbce283691aded44eab83d51118', 'E_af45c133c0c6/cache_provenance.json': 'de4a2ee80eecf214bed90fc5a75c940dcffc95e95867677f6dc06bbae98903cc', 'F_6064dfe3568b/cache_provenance.json': '6ec5f053e7e028b56e64e398a483f541bd17484514639de053ce30c38c11b015', 'G_863cff401d6d/cache_provenance.json': 'e53a81c6145798d0038128dc111c3f9a0cfa383ec5a2bfed6258a858a814731a'}
A1_HASHES={'mask_validity_audit.csv': '376ac71885bd76bb8f4289f339cbb22e53ebd997d48def70b46a24f6b98ecdcb', 'metadata.csv': 'afbd31134fb50b7c2ab3059902d51dbcbabfbf462a6630e7f4a4373032b7e937', 'folds/ORIGA/seed_2029/train_split.csv': 'cc5beacd9bf02ef22006749b823496ae22b4df4e2f48bbf2acb89bbf8d7ec5ed', 'folds/ORIGA/seed_2029/val_split.csv': 'b03155b3efa4405b56f3c295c3a1fb6d7e01cabbdcb14c83e96bc845301a70da'}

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


def finite_float(x):
    return float(x) if np.isfinite(x) else None


def auc(y,p):
    return float(roc_auc_score(y,p)) if len(np.unique(y))==2 else np.nan


def rank_metrics(y,p):
    if len(np.unique(y))<2: return {'auroc':np.nan,'auprc':np.nan,'sensitivity_at_95_specificity':np.nan}
    fpr,tpr,_=roc_curve(y,p,drop_intermediate=False)
    return {'auroc':auc(y,p),'auprc':float(average_precision_score(y,p)),'sensitivity_at_95_specificity':float(tpr[fpr<=.05+1e-12].max())}


def annotation_table(home,splits):
    a1=home/A1_RUN
    for rel,h in A1_HASHES.items():
        require((a1/rel).is_file() and sha_file(a1/rel)==h,f'A1 audited metadata unavailable or changed: {a1/rel}')
    cols=['source','image_key','label','fingerprint','label_origin','laterality','dataset_split']
    meta=pd.read_csv(a1/'metadata.csv',dtype={'image_key':str,'fingerprint':str})[cols]
    mask=pd.read_csv(a1/'mask_validity_audit.csv',dtype={'image_key':str})
    mcols=['source','image_key','label','disc_valid','cup_valid','vcdr_valid','disc_pixels','cup_pixels','mask_shape','mask_levels']
    require(not meta.duplicated(['source','image_key']).any() and not mask.duplicated(['source','image_key']).any(),'Duplicate metadata')
    merged=meta.merge(mask[mcols],on=['source','image_key','label'],validate='one_to_one')
    merged['sample_id']=merged.source+'/'+merged.image_key
    result={}
    for split in ['train','val']:
        original=pd.read_csv(a1/f'folds/ORIGA/seed_2029/{split}_split.csv',dtype={'image_key':str,'fingerprint':str})
        original['sample_id']=original.source+'/'+original.image_key
        df=splits[split][['sample_id','source','label','fingerprint','laterality']].merge(merged,on=['sample_id','source','label','fingerprint','laterality'],how='left',validate='one_to_one')
        require(len(df)==len(original) and set(original.sample_id)==set(df.sample_id) and df.disc_valid.notna().all(),'Metadata/split join failed')
        require(df.sample_id.tolist()==splits[split].sample_id.tolist(),'Metadata order mismatch')
        valid=(df.disc_valid==1)&(df.cup_valid==1)&(df.disc_pixels>0)&(df.cup_pixels>0)&(df.cup_pixels<=df.disc_pixels)
        df['annotation_area_ratio']=np.where(valid,df.cup_pixels/df.disc_pixels.clip(lower=1),np.nan)
        df['split']=split; result[split]=df
    return result


def annotation_audit(ann,root):
    a=pd.concat(ann.values(),ignore_index=True); rows=[]; tests=[]; strata=[]
    for split,dd in [('train',ann['train']),('val',ann['val']),('all_source',a)]:
        for domain,g in dd.groupby('source'):
            for label,h in [('all',g),*list(g.groupby('label'))]:
                v=h.annotation_area_ratio.dropna()
                rows.append({'split':split,'source':domain,'label':label,'n':len(h),'disc_valid':int(h.disc_valid.sum()),'cup_valid':int(h.cup_valid.sum()),'vcdr_valid':int(h.vcdr_valid.sum()),'area_ratio_n':len(v),'area_ratio_mean':v.mean(),'area_ratio_median':v.median(),'area_ratio_sd':v.std()})
                for field in ['label_origin','laterality','dataset_split','mask_levels']:
                    if field=='mask_levels': continue # raw levels include pixel counts, not categorical encodings
                    for value,n in h[field].fillna('missing').value_counts().items(): strata.append({'split':split,'source':domain,'label':label,'field':field,'value':value,'n':int(n)})
            tab=pd.crosstab(g.label,g.cup_valid).reindex(index=[0,1],columns=[0,1],fill_value=0)
            if (tab.sum(0)>0).all():
                odds,p=fisher_exact(tab.to_numpy()); tests.append({'split':split,'source':domain,'comparison':'label vs cup validity','odds_ratio':odds,'p_unadjusted':p})
            valid=g.annotation_area_ratio.notna(); yy=g.loc[valid,'label'].to_numpy(); pp=g.loc[valid,'annotation_area_ratio'].to_numpy()
            tests.append({'split':split,'source':domain,'comparison':'annotation cup/disc AREA ratio vs label (valid-only)','n':len(yy),**rank_metrics(yy,pp)})
    save_csv(root/'annotation_summary.csv',pd.DataFrame(rows)); save_csv(root/'annotation_tests.csv',pd.DataFrame(tests)); save_csv(root/'annotation_metadata_counts.csv',pd.DataFrame(strata))
    print('[ANNOTATION]',pd.DataFrame(rows).query("split=='all_source' and label=='all'")[['source','n','cup_valid','area_ratio_n']].to_string(index=False),flush=True)


def weight_vector(y,d,mode):
    if mode=='pooled': return np.ones(len(y))
    keys=d.astype(str) if mode=='domain_balanced' else np.char.add(np.char.add(d.astype(str),':'),y.astype(str))
    u,c=np.unique(keys,return_counts=True); counts=dict(zip(u,c)); w=np.array([1/counts[k] for k in keys]); return w/w.mean()


def fit_probe(X,y,d,variant):
    sel=np.ones(len(y),dtype=bool)
    if variant.endswith('_only'): sel=d==variant[:-5]
    X=X[sel]; y=y[sel]; d=d[sel]
    require(len(np.unique(y))==2,'Training missing class')
    weight=weight_vector(y,d,variant if variant in ['domain_balanced','domain_class_balanced'] else 'pooled')
    scaler=StandardScaler().fit(X,sample_weight=weight); Z=scaler.transform(X)
    basis=np.empty((Z.shape[1],0))
    if variant=='remove_class_conditional_shift':
        # Fit a shared projection on training data only. Remove the span of two class-conditional domain mean differences.
        shifts=np.stack([Z[(y==c)&(d==DOMAINS[0])].mean(0)-Z[(y==c)&(d==DOMAINS[1])].mean(0) for c in [0,1]],axis=1)
        U,S,_=np.linalg.svd(shifts,full_matrices=False); basis=U[:,S>max(float(S[0])*1e-10,1e-12)]
        Z=Z-(Z@basis)@basis.T
    lr=LogisticRegression(C=BASE_C,solver='lbfgs',max_iter=3000,tol=1e-7,random_state=SEED)
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning); lr.fit(Z,y,sample_weight=weight)
    return {'scaler':scaler,'basis':basis,'classifier':lr,'variant':variant,'n_train':len(y),'C':BASE_C}


def probe_score(obj,X):
    Z=obj['scaler'].transform(X); B=obj['basis']; return obj['classifier'].decision_function(Z-(Z@B)@B.T)


def source_probe(X,y,d,Xv,yv,dv):
    # Domain separability: pooled and within each glaucoma class, source train -> source validation.
    out=[]; models={}
    for c in ['all',0,1]:
        a=np.ones(len(y),bool) if c=='all' else y==c; b=np.ones(len(yv),bool) if c=='all' else yv==c
        dt=(d[a]==DOMAINS[1]).astype(int); dvb=(dv[b]==DOMAINS[1]).astype(int)
        obj=fit_probe(X[a],dt,d[a],'pooled'); score=probe_score(obj,Xv[b]); out.append({'label_subset':c,'n_train':int(a.sum()),'n_val':int(b.sum()),'domain_auroc':auc(dvb,score),'domain_balanced_accuracy':balanced_accuracy_score(dvb,score>=0)})
        models[str(c)]=obj
    return out,models


def geometry(tr,va,ann,mid):
    rows=[]; measures=[]
    for split,a in [('train',tr),('val',va)]:
        df=ann[split].copy(); df['vcdr_reg_pred']=a['vcdr_pred']; df['vcdr_soft_pred']=a['vcdr_mask']; df['native_logit']=a['logit']
        # Annotation area ratio is not vertical CDR. No vCDR MAE is computed against this ratio.
        for domain,g in df.groupby('source'):
            for name in ['vcdr_reg_pred','vcdr_soft_pred','native_logit']:
                for label,h in [('all',g),*list(g.groupby('label'))]:
                    for valid,j in [('all',h),*list(h.groupby('cup_valid'))]:
                        x=j[name].to_numpy(); rows.append({'model':mid,'split':split,'source':domain,'measure':name,'label':label,'cup_valid_subset':valid,'n':len(j),'mean':x.mean(),'median':np.median(x),'sd':x.std(),'q05':np.quantile(x,.05),'q95':np.quantile(x,.95)})
                for v,h in [('all',g),*list(g.groupby('cup_valid'))]:
                    valid=h.annotation_area_ratio.notna(); r=h.loc[valid,'annotation_area_ratio']; p=h.loc[valid,name]
                    rho=spearmanr(r,p).statistic if len(r)>2 and r.nunique()>1 and p.nunique()>1 else np.nan
                    measures.append({'model':mid,'split':split,'source':domain,'measure':name,'cup_valid_subset':v,'n':len(h),**rank_metrics(h.label.to_numpy(),h[name].to_numpy()),'n_area_valid':int(valid.sum()),'spearman_with_annotation_area_ratio':rho})
    return pd.DataFrame(rows),pd.DataFrame(measures)


def feature_geometry(X,y,d,Xv,yv,dv):
    # Shared scaling fitted on training only; descriptive standardized centroid shifts.
    sc=StandardScaler().fit(X); rows=[]
    for split,Z,yy,dd in [('train',sc.transform(X),y,d),('val',sc.transform(Xv),yv,dv)]:
        for s in DOMAINS:
            a=Z[(dd==s)&(yy==0)]; b=Z[(dd==s)&(yy==1)]
            rows.append({'split':split,'kind':'within_domain_class_centroid_gap','group':s,'n0':len(a),'n1':len(b),'rms_centroid_distance':float(np.linalg.norm(a.mean(0)-b.mean(0))/np.sqrt(Z.shape[1]))})
        for c in [0,1]:
            a=Z[(dd==DOMAINS[0])&(yy==c)]; b=Z[(dd==DOMAINS[1])&(yy==c)]
            rows.append({'split':split,'kind':'within_class_domain_centroid_gap','group':str(c),'n0':len(a),'n1':len(b),'rms_centroid_distance':float(np.linalg.norm(a.mean(0)-b.mean(0))/np.sqrt(Z.shape[1]))})
    return rows


def run_branch(dest,sig,mid,b,tr,va,ann):
    name=BRANCHES[b]; bd=dest/'branches'/name; bd.mkdir(parents=True,exist_ok=True); marker=bd/'COMPLETED.json'
    if marker.exists():
        require(RESUME,'Existing branch; RESUME=False'); checked_marker(bd,marker,sig); print('[RESUME]',mid,name,flush=True); return bd
    X=tr['stack'][:,b,:].astype(np.float64); Xv=va['stack'][:,b,:].astype(np.float64)
    y=tr['label']; d=tr['source']; yv=va['label']; dv=va['source']; rows=[]; pred=[]; pairs=[]; models={}
    probs={}
    for variant in VARIANTS:
        obj=fit_probe(X,y,d,variant); z=probe_score(obj,Xv); p=expit(z); probs[variant]=z; models[variant]=obj
        # Raw probabilities, no validation-fitting/calibration or threshold tuning in this diagnostic stage.
        pred.append(pd.DataFrame({'model':mid,'branch':name,'variant':variant,'sample_id':va['ids'],'source':dv,'label':yv,'cup_valid':ann['val'].cup_valid.to_numpy(),'logit':z,'prob_raw':p}))
        for domain in ['pooled',*DOMAINS]:
            domain_mask=np.ones(len(yv),bool) if domain=='pooled' else dv==domain
            for mask_subset in ['all','valid','invalid']:
                m=domain_mask if mask_subset=='all' else domain_mask&(ann['val'].cup_valid.to_numpy()==int(mask_subset=='valid'))
                if not m.any(): continue
                yy=yv[m]; pp=z[m]
                rows.append({'model':mid,'branch':name,'variant':variant,'domain':domain,'cup_subset':mask_subset,'n':int(m.sum()),'n_pos':int(yy.sum()),'n_train':obj['n_train'],**rank_metrics(yy,pp),'balanced_accuracy_at_raw_0_5':balanced_accuracy_score(yy,pp>=0) if len(np.unique(yy))==2 else np.nan})
        print('[PROBE]',mid,name,variant,flush=True)
    # Paired stratified bootstrap; predeclared contrasts; same draws within each domain.
    for domain in DOMAINS:
        m=dv==domain; yy=yv[m]; counts=bootstrap_counts(yy,BOOTSTRAP_DRAWS)
        cache={k:weighted_rank_metrics(yy,v[m],counts)[0] for k,v in probs.items()}
        for v,ref in [('domain_balanced','pooled'),('domain_class_balanced','pooled'),('remove_class_conditional_shift','pooled'),('G1020_only','REFUGE_only')]:
            delta=cache[v]-cache[ref]; pairs.append({'model':mid,'branch':name,'domain':domain,'variant':v,'reference':ref,'delta_auroc':auc(yy,probs[v][m])-auc(yy,probs[ref][m]),'ci_low_unadjusted':float(np.quantile(delta,.025)),'ci_high_unadjusted':float(np.quantile(delta,.975))})
    ds,dm=source_probe(X,y,d,Xv,yv,dv); fg=feature_geometry(X,y,d,Xv,yv,dv)
    for r in ds+fg:r.update(model=mid,branch=name)
    for fn,df in [('probe_metrics.csv',pd.DataFrame(rows)),('val_predictions.csv',pd.concat(pred,ignore_index=True)),('paired_deltas.csv',pd.DataFrame(pairs)),('domain_separability.csv',pd.DataFrame(ds)),('feature_geometry.csv',pd.DataFrame(fg))]:save_csv(bd/fn,df)
    atomic_bytes(bd/'probes.pkl',pickle.dumps({'signature':sig,'model':mid,'branch':name,'glaucoma_probes':models,'domain_probes':dm},protocol=pickle.HIGHEST_PROTOCOL))
    mark(bd,marker,sig,['probe_metrics.csv','val_predictions.csv','paired_deltas.csv','domain_separability.csv','feature_geometry.csv','probes.pkl']); print('[BRANCH COMPLETE]',mid,name,flush=True);return bd


def run_model(home,prior,root,psig,splits,ann,mid,root_sig):
    # A3.4 independently audited exact feature shard hashes anchor both source caches.
    pp=home/FUSION_RUN/FUSION_PROVENANCE[mid]; require(pp.is_file() and sha_file(pp)==FUSION_HASHES[FUSION_PROVENANCE[mid]],'A3.4 provenance changed or missing')
    prov=read_json(pp); d,job,sel=prior_job(prior,mid,psig)
    require(prov['prior_job']==job['signature'] and prov['source_hash']==sel['source_feature_sha256'],'Prior provenance mismatch')
    sig=stable_hash({'root':root_sig,'model':mid,'job':job['signature'],'source_shards':prov['source_shards']}); dest=root/f'{mid}_{sig[:12]}'; dest.mkdir(exist_ok=True)
    if (dest/'COMPLETED.json').exists():
        require(RESUME,'Existing job; RESUME=False'); checked_marker(dest,dest/'COMPLETED.json',sig); print('[RESUME COMPLETE]',mid,flush=True);return dest
    tr,th=read_shards(d,'train',splits['train'],job); va,vh=read_shards(d,'val',splits['val'],job)
    require({**th,**vh}==prov['source_shards'] and source_hash(tr,va)==prov['source_hash'],'Source cache bytes differ from audited A3.4')
    save_json(dest/'provenance.json',{'signature':sig,'model':mid,'prior_job':job['signature'],'source_hash':prov['source_hash'],'source_shards':{**th,**vh}})
    geom,meas=geometry(tr,va,ann,mid); save_csv(dest/'anatomy_distributions.csv',geom);save_csv(dest/'anatomy_associations.csv',meas)
    files=['provenance.json','anatomy_distributions.csv','anatomy_associations.csv']
    for b in job['active']:
        bd=run_branch(dest,sig,mid,b,tr,va,ann); m=checked_marker(bd,bd/'COMPLETED.json',sig); files.extend(str((bd/f).relative_to(dest)) for f in [*m['files'],'COMPLETED.json'])
    mark(dest,dest/'COMPLETED.json',sig,files,n_branches=len(job['active']));print('[MODEL COMPLETE]',mid,flush=True);return dest


def export(root,done,status):
    save_csv(root/'progress.csv',pd.DataFrame(status));save_json(root/'RUN_STATUS.json',{'status':'COMPLETE' if len(done)==len(MODEL_IDS) else 'PARTIAL','models':status,'updated':now()})
    names=['run_config.json','progress.csv','RUN_STATUS.json','annotation_summary.csv','annotation_tests.csv','annotation_metadata_counts.csv']; tables={k:[] for k in ['probe_metrics.csv','val_predictions.csv','paired_deltas.csv','domain_separability.csv','feature_geometry.csv','anatomy_distributions.csv','anatomy_associations.csv']}
    for mid,d in done.items():
        m=read_json(d/'COMPLETED.json');checked_marker(d,d/'COMPLETED.json',m['signature'])
        for rel in m['files']:
            if rel.endswith('.pkl'):continue
            f=d/rel; names.append(str(f.relative_to(root)))
            if f.name in tables: tables[f.name].append(pd.read_csv(f))
        names.append(str((d/'COMPLETED.json').relative_to(root)))
    for k,parts in tables.items():
        if parts:save_csv(root/k,pd.concat(parts,ignore_index=True));names.append(k)
    if done:
        m=pd.read_csv(root/'probe_metrics.csv'); t=m[(m.branch=='struct')&(m.cup_subset=='all')&m.domain.isin(DOMAINS)]
        print('\n=== STRUCTURAL SOURCE VALIDATION AUROC (NO ORIGA) ===',flush=True); print(t.pivot(index=['model','variant'],columns='domain',values='auroc').round(4).to_string(),flush=True)
        print('\n=== DOMAIN SEPARABILITY (STRUCTURAL) ===',flush=True); q=pd.read_csv(root/'domain_separability.csv');print(q[q.branch=='struct'].round(4).to_string(index=False),flush=True)
    names=sorted(set(names)); save_json(root/'EXPORT_MANIFEST.json',[{'file':n,'bytes':(root/n).stat().st_size,'sha256':sha_file(root/n)} for n in names]);out=root.parent/f'{root.name}_{"-".join(sorted(done)) or "PARTIAL"}_LIGHTWEIGHT.zip';tmp=out.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for n in names+['EXPORT_MANIFEST.json']:z.write(root/n,n)
    os.replace(tmp,out);print('Evidence ZIP:',out,f'({out.stat().st_size/2**20:.2f} MiB)',flush=True);return out


def main():
    require(MODEL_IDS and len(set(MODEL_IDS))==len(MODEL_IDS) and set(MODEL_IDS)<=set(PRIOR_FOLDERS),'Choose C/E/F/G')
    require(BASE_C>0 and BOOTSTRAP_DRAWS>=100 and EXPERIMENT_VERSION.startswith('a3_5_'),'Invalid configuration')
    print('='*72+'\nGLAUCOMMA V4.5-A3.5 | SOURCE-DOMAIN FAILURE ANALYSIS | CPU\n'+'='*72,flush=True)
    home=Path(DRIVE_HOME_OVERRIDE) if DRIVE_HOME_OVERRIDE else safe_mount()/'MyDrive'/'Glaucomma_RimGraphDG'; prior=home/PRIOR_RUN
    cfg,psig,splits=pinned_prior(prior); ann=annotation_table(home,splits)
    threads=max(1,min(CPU_THREADS,len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count() or 1))
    settings={'protocol':'a3.5-source-only-diagnostics-v1','version':EXPERIMENT_VERSION,'prior_signature':psig,'prior_hashes':PRIOR_HASHES,'fusion_hashes':FUSION_HASHES,'a1_hashes':A1_HASHES,'runtime':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'arch':platform.machine()},'threads':threads,'C':BASE_C,'seed':SEED,'bootstrap_draws':BOOTSTRAP_DRAWS,'variants':VARIANTS,'limitations':'Source train backbone already trained on both domains; transfer probes are head-level only. Source validation reused. No ORIGA feature loading/evaluation. Annotation area ratio is not vCDR; no true mask-based vertical CDR or segmentation Dice available from cached arrays. Patient grouping unavailable.'}
    sig=stable_hash(settings);root=home/f'rimgraph_{EXPERIMENT_VERSION}_{sig[:12]}';root.mkdir(parents=True,exist_ok=True)
    if (root/'run_config.json').exists():require(RESUME and read_json(root/'run_config.json')==settings,'Incompatible resume')
    else:save_json(root/'run_config.json',settings)
    print('[PRIOR PASS] Exact source split identity and historical A1 annotation hashes verified. No retinal data download.',flush=True); print('A3.5 output:',root,flush=True)
    annotation_audit(ann,root); done={};status=[]
    with threadpool_limits(limits=threads):
        for mid in MODEL_IDS:
            try:
                d=run_model(home,prior,root,psig,splits,ann,mid,sig);done[mid]=d;status.append({'model':mid,'status':'COMPLETE','folder':d.name})
            except Exception as e:
                import traceback;traceback.print_exc();status.append({'model':mid,'status':'ERROR','error':str(e)})
            save_csv(root/'progress.csv',pd.DataFrame(status))
    out=export(root,done,status)
    if AUTO_DOWNLOAD:
        from google.colab import files
        files.download(str(out))
    print('[PASS] All requested models completed. Upload lightweight ZIP.' if len(done)==len(MODEL_IDS) else '[ACTION] Partial output; restore missing/corrupt inputs or send error log. Rerun unchanged.',flush=True)

if __name__=='__main__':main()
