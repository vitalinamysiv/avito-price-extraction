"""Cross-fitted stacking model: train without test labels or in-sample text scores."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
import argparse,json,joblib,pandas as pd,numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from model_utils import VERTICALS, make_rows, vectorize_transform, select as pick_v2
from context_model import fit_dense,transform_dense,pick,metric
import gc

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--data-dir',default='data')
 ap.add_argument('--base-model',default='artifacts/price_extractor.joblib')
 ap.add_argument('--model-dir',default='artifacts')
 args=ap.parse_args();d=Path(args.data_dir);out=Path(args.model_dir);out.mkdir(exist_ok=True,parents=True)
 train=pd.read_csv(d/'train.csv',dtype=str,keep_default_na=False)
 val=pd.read_csv(d/'val.csv',dtype=str,keep_default_na=False)
 bundle=joblib.load(args.base_model)
 print('Extract candidates with full contextual evidence',flush=True)
 tr,ts=make_rows(train,True); print('train',ts,flush=True)
 va,vs=make_rows(val,False); print('val',vs,flush=True)
 X=vectorize_transform(tr,bundle['vectorizers']); Xv=vectorize_transform(va,bundle['vectorizers'])
 print('Matrix',X.shape,X.nnz,flush=True)
 y=np.array([r['label'] for r in tr]);vert=np.array([r['vertical'] for r in tr]);g=np.array([r['chat_id'] for r in tr]);vvert=np.array([r['vertical'] for r in va])
 w=np.ones(len(y))
 for vv in VERTICALS:
  for lab in (0,1):
   mask=(vert==vv)&(y==lab)
   w[mask]=len(y)/8/max(1,mask.sum())
 oof=np.zeros(len(y)); sg=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42)
 # The vectorizer is label-free and fixed from training data. Each fold fits
 # new supervised weights excluding all dialog IDs being scored.
 for index,(trn,hold) in enumerate(sg.split(X,y,groups=g)):
  clf=LogisticRegression(C=1.0,solver='liblinear',max_iter=200,random_state=42)
  clf.fit(X[trn],y[trn],sample_weight=w[trn])
  oof[hold]=clf.predict_proba(X[hold])[:,1]
  print('OOF fold',index+1,'ready',len(hold),flush=True)
 del X;gc.collect()
 vp=bundle['pooled'].predict_proba(Xv)[:,1]
 print('Build dense stacking features',flush=True)
 Z,dvec=fit_dense(tr,oof);Zv=transform_dense(va,vp,dvec)
 print('Dense features',Z.shape,flush=True)
 # Dampen class reweighting: the booster is an ancillary calibrated model;
 # thresholds can then account for different positive prevalence.
 ww=np.sqrt(w)
 boosters=[]
 for leaves in (15,31):
  clf=HistGradientBoostingClassifier(max_iter=180,max_leaf_nodes=leaves,learning_rate=.07,
    l2_regularization=3.,min_samples_leaf=25,max_bins=127,early_stopping=True,
    validation_fraction=.12,n_iter_no_change=15,random_state=42)
  clf.fit(Z,y,sample_weight=ww)
  boosters.append(clf)
  print('Boost model ready',leaves,clf.n_iter_,flush=True)
 q=np.mean([m.predict_proba(Zv)[:,1] for m in boosters],axis=0)
 configs={}; stats={}; result={};baseline={}
 for vv in VERTICALS:
  mask=vvert==vv; r=[r for r in va if r['vertical']==vv]; dval=val[val.vertical==vv];base_cfg=bundle['configs'][vv]
  # v2 chose the pooled model for every vertical, so we use its original config.
  base=pick(vp[mask],r,base_cfg['threshold'],base_cfg['amount_bonus'])
  base_m=metric(dval,base);baseline[vv]=base_m
  cand=[]
  for mix in (.30,.50,.70,1.0):
   blend=(1-mix)*vp[mask]+mix*q[mask]
   for cutoff in np.arange(.25,.81,.05):
    pp=pick(blend,r,float(cutoff),0)
    m=metric(dval,pp)
    cand.append((m['F1'],mix,float(cutoff),m))
  cand.sort(key=lambda z:(z[0],-abs(z[2]-.5),-z[1]),reverse=True)
  print(vv,'baseline',base_m,'top',cand[:6],flush=True)
  f,mix,cut,mt=cand[0]
  # Keep the prior classifier in a vertical if no material gain.
  if f<base_m['F1']+.005:
   cfg={'mix':0.0,'cutoff':base_cfg['threshold'],'amount_bonus':base_cfg['amount_bonus']}
   pred=base;mt=base_m
  else:
   cfg={'mix':mix,'cutoff':cut,'amount_bonus':0.0}
   pred=pick((1-mix)*vp[mask]+mix*q[mask],r,cut,0)
  configs[vv]=cfg;stats[vv]=mt;result.update(pred)
 stats['macro_f1']=sum(stats[vv]['F1'] for vv in VERTICALS)/4
 baseline['macro_f1']=sum(baseline[vv]['F1'] for vv in VERTICALS)/4
 print('Final',json.dumps(stats),flush=True)
 joblib.dump({'boosters':boosters,'dense_vectorizer':dvec,'configs':configs},out/'context_classifier.joblib',compress=3)
 (out/'validation_report.json').write_text(json.dumps({'metrics':stats,'baseline_v2':baseline,'configs':configs,'training':ts,'val':vs},ensure_ascii=False,indent=2),encoding='utf-8')
 pd.DataFrame({'chat_id':val.chat_id,'target_price':[result.get(cid,'NONE') for cid in val.chat_id]}).to_csv(out/'val_predictions.csv',index=False)
 print('Saved',flush=True)
if __name__=='__main__':main()
