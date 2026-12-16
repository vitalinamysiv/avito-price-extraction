import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
import argparse, json, joblib, pandas as pd, numpy as np
from sklearn.linear_model import LogisticRegression
from model_utils import VERTICALS, make_rows, vectorize_fit, vectorize_transform, select, counts
from pathlib import Path
import gc

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-dir',default='data')
    ap.add_argument('--model-dir',default='artifacts')
    args=ap.parse_args()
    d=Path(args.data_dir); out=Path(args.model_dir);out.mkdir(exist_ok=True,parents=True)
    train=pd.read_csv(d/'train.csv',dtype=str,keep_default_na=False)
    val=pd.read_csv(d/'val.csv',dtype=str,keep_default_na=False)
    print('Building new training candidates',flush=True)
    tr,ts=make_rows(train,True); print('train',ts,flush=True)
    va,vs=make_rows(val,False); print('val',vs,flush=True)
    print('Vectorizing',flush=True)
    X,vec=vectorize_fit(tr);Xv=vectorize_transform(va,vec)
    print('Training matrix shape',X.shape,'nnz',X.nnz,flush=True)
    y=np.array([r['label'] for r in tr]); tr_vert=np.array([r['vertical'] for r in tr]); va_vert=np.array([r['vertical'] for r in va])
    # Verticals have different sample prevalence. Give each vertical roughly
    # equal total weight and each label equal weight in that vertical.
    weights=np.ones(len(y))
    for vert in VERTICALS:
        for label in (0,1):
            m=(tr_vert==vert)&(y==label)
            weights[m]=len(y)/8/max(1,m.sum())
    del tr;gc.collect()
    pooled=LogisticRegression(C=1.0,solver='liblinear',max_iter=250,random_state=42)
    pooled.fit(X,y,sample_weight=weights)
    pp=pooled.predict_proba(Xv)[:,1]
    print('Pooled classifier ready',flush=True)
    configs={}; models={}; valout={}; metrics={}
    for vert in VERTICALS:
        tm=tr_vert==vert; vm=va_vert==vert
        valpart=val[val.vertical==vert]; vr=[r for r in va if r['vertical']==vert]
        clf=LogisticRegression(C=1.0,solver='liblinear',max_iter=250,random_state=42,class_weight='balanced')
        clf.fit(X[tm],y[tm]); sp=clf.predict_proba(Xv[vm])[:,1]
        models[vert]=clf
        results=[]
        for mix in (0.,0.35,0.65,1.):
            p=mix*sp+(1-mix)*pp[vm]
            for bonus in (0.,0.04,0.12,0.25):
                for thresh in np.arange(.25,.91,.05):
                    pred=select(vr,p,float(thresh),bonus)
                    score=counts(valpart,pred)
                    results.append((score['F1'],mix,bonus,float(thresh),score))
        # Avoid aggressive threshold search beyond the moderate grid.
        # Tie-break: prefer a shared model and a threshold near 0.5.
        results.sort(key=lambda z:(z[0],-abs(z[3]-.5),-z[1],-z[2]),reverse=True)
        for z in results[:5]:print(vert,'candidate',z,flush=True)
        f,mix,bonus,thresh,score=results[0]
        config={'mix':mix,'amount_bonus':bonus,'threshold':thresh}
        configs[vert]=config;metrics[vert]=score
        valout.update(select(vr,mix*sp+(1-mix)*pp[vm],thresh,bonus))
    metrics['macro_f1']=sum(metrics[v]['F1'] for v in VERTICALS)/4
    print('final',json.dumps(metrics,ensure_ascii=False),flush=True)
    pd.DataFrame({'chat_id':val.chat_id,'target_price':[valout.get(id,'NONE') for id in val.chat_id]}).to_csv(out/'val_predictions.csv',index=False)
    joblib.dump({'vectorizers':vec,'pooled':pooled,'models':models,'configs':configs},out/'price_extractor.joblib',compress=3)
    (out/'validation_report.json').write_text(json.dumps({'metrics':metrics,'configs':configs,'train_stats':ts,'val_stats':vs},ensure_ascii=False,indent=2),encoding='utf-8')
    print('Saved model',flush=True)
if __name__=='__main__':main()
