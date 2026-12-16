"""Train a complementary model and compare with preserved v3 on validation."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
import argparse,json,joblib,pandas as pd,numpy as np,gc
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer
from ensemble_model import VERTICALS,make_rows,fit_sparse,transform_sparse,more_features,base_scores,key,final_scores,pick,metric

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--data-dir',default='data')
 ap.add_argument('--base-model',default='artifacts/price_extractor.joblib')
 ap.add_argument('--context-model',default='artifacts/context_classifier.joblib')
 ap.add_argument('--model-dir',default='artifacts')
 args=ap.parse_args();d=Path(args.data_dir);o=Path(args.model_dir);o.mkdir(parents=True,exist_ok=True)
 trdf=pd.read_csv(d/'train.csv',dtype=str,keep_default_na=False);vdf=pd.read_csv(d/'val.csv',dtype=str,keep_default_na=False)
 b=joblib.load(args.base_model);s=joblib.load(args.context_model)
 tr,ts=make_rows(trdf,True);print('Train coverage',ts,flush=True)
 vr,vs=make_rows(vdf,False);print('Val coverage',vs,flush=True)
 X,ex=fit_sparse(tr,b['vectorizers']);V=transform_sparse(vr,b['vectorizers'],ex);print('Matrix',X.shape,X.nnz,flush=True)
 y=np.array([r['label'] for r in tr]);g=np.array([r['chat_id'] for r in tr]);vert=np.array([r['vertical'] for r in tr]);vv=np.array([r['vertical'] for r in vr])
 # Each vertical/class shares equal weight; downweight chats with many
 # irrelevant candidates modestly to reduce long-dialog domination.
 w=np.ones(len(y))
 for a in VERTICALS:
  for t in (0,1):
   m=(vert==a)&(y==t);w[m]=len(y)/8/max(1,m.sum())
 count=pd.Series(g).value_counts()
 w=w/np.array([max(1,count[x]/5)**.25 for x in g])
 cv=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=191)
 oof=np.zeros(len(y));pvs=[];models=[]
 for i,(ti,hi) in enumerate(cv.split(X,y,groups=g)):
  clf=LogisticRegression(C=1.5,solver='liblinear',max_iter=180,random_state=42)
  clf.fit(X[ti],y[ti],sample_weight=w[ti]);oof[hi]=clf.predict_proba(X[hi])[:,1];pvs.append(clf.predict_proba(V)[:,1]);models.append(clf)
  print('Fold',i+1,flush=True)
 # Fold ensemble at inference to align the training and inference probability distributions.
 p=np.mean(pvs,axis=0)
 dv=DictVectorizer(sparse=False,dtype=np.float32)
 Z=dv.fit_transform(more_features(tr,oof));Zv=dv.transform(more_features(vr,p));del X,V;gc.collect()
 print('Dense',Z.shape,flush=True)
 booster=HistGradientBoostingClassifier(max_iter=200,max_leaf_nodes=31,learning_rate=.06,l2_regularization=4,min_samples_leaf=20,max_bins=127,early_stopping=True,validation_fraction=.12,n_iter_no_change=15,random_state=73)
 booster.fit(Z,y,sample_weight=np.sqrt(w));q=booster.predict_proba(Zv)[:,1]
 print('Booster',booster.n_iter_,flush=True)
 br,bs=base_scores(vdf,b,s);old={key(r):v for r,v in zip(br,bs)}
 result={};configs={};metrics={};baseline={}
 for a in VERTICALS:
  r=[r for r in vr if r['vertical']==a];m=vv==a;df=vdf[vdf.vertical==a]
  bmask=np.array([r['vertical']==a for r in br]);brr=[x for x in br if x['vertical']==a];cfg=s['configs'][a]
  orig=pick(bs[bmask],brr,cfg['cutoff'],cfg['amount_bonus']);baseline[a]=metric(df,orig)
  options=[]
  # Relatively small grid; require material gain before replacing v3.
  for weight in (.4,.7,1.):
   for boost in (.3,.7,1.):
    score=final_scores(r,old,(1-boost)*p[m]+boost*q[m],weight)
    for th in (.35,.45,.55,.65,.75,.80):
     pred=pick(score,r,th,0);res=metric(df,pred)
     options.append((res['F1'],weight,boost,th,res))
  options.sort(key=lambda t:(t[0],-abs(t[3]-.6),-t[1]),reverse=True)
  print(a,'v3',baseline[a],'top',options[:4],flush=True)
  f,weight,boost,th,res=options[0]
  if f<baseline[a]['F1']+.005:
   configs[a]={'mode':'v3'};metrics[a]=baseline[a];result.update(orig)
  else:
   configs[a]={'mode':'v4','weight':weight,'boost':boost,'cutoff':th};metrics[a]=res
   result.update(pick(final_scores(r,old,(1-boost)*p[m]+boost*q[m],weight),r,th,0))
 metrics['macro_f1']=sum(metrics[a]['F1'] for a in VERTICALS)/4
 baseline['macro_f1']=sum(baseline[a]['F1'] for a in VERTICALS)/4
 print('Final',metrics,flush=True)
 joblib.dump({'extra_vec':ex,'models':models,'dense_vec':dv,'booster':booster,'configs':configs},o/'ensemble_classifier.joblib',compress=3)
 (o/'validation_report.json').write_text(json.dumps({'metrics':metrics,'baseline_v3':baseline,'configs':configs,'training':ts,'val':vs},ensure_ascii=False,indent=2),encoding='utf-8')
 pd.DataFrame({'chat_id':vdf.chat_id,'target_price':[result.get(c,'NONE') for c in vdf.chat_id]}).to_csv(o/'val_predictions.csv',index=False)
if __name__=='__main__':main()
