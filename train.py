import argparse
import json
import os
import joblib
import numpy as np
import pandas as pd
from collections import defaultdict
from sklearn.linear_model import LogisticRegression

from model_utils import build_candidate_rows, vectorize_fit, vectorize_transform, make_output_mapping, output_for_candidate
from candidate_extraction import parse_amount

VERTICALS=['Goods','Transport','Realty','Services']


def predict_vertical(df, rows, probs, mapping, threshold):
    by_chat=defaultdict(list)
    for r,p in zip(rows,probs):
        amount=parse_amount(r['candidate'])
        if float(p)>=threshold and amount is not None:
            by_chat[r['chat_id']].append((amount,float(p),len(r['candidate']),r['candidate']))
    result={}
    for chat_id in df.chat_id.astype(str):
        eligible=by_chat.get(chat_id,[])
        if eligible:
            best=max(eligible,key=lambda x:(x[0],x[1],x[2]))
            result[chat_id]=output_for_candidate(best[3],mapping)
        else:
            result[chat_id]='NONE'
    return result


def score_vertical(df, predictions, vertical):
    part=df[df.vertical==vertical]
    P=T=C=0
    for r in part.itertuples(index=False):
        pred=predictions.get(str(r.chat_id),'NONE'); truth=r.target
        P += pred!='NONE'; T += truth!='NONE'; C += pred==truth and truth!='NONE'
    return {'F1':2*C/(P+T) if P+T else 0.0,'P':P,'T':T,'C':C}


def main():
    ap=argparse.ArgumentParser(description='Train separate price-span classifiers for the four Avito verticals.')
    ap.add_argument('--data-dir',default='data')
    ap.add_argument('--model-dir',default='artifacts')
    ap.add_argument('--C',type=float,default=1.0)
    ap.add_argument('--max-iter',type=int,default=400)
    ap.add_argument('--vertical',choices=VERTICALS,default=None,help='Train one vertical; omit to train all four.')
    args=ap.parse_args()
    os.makedirs(args.model_dir,exist_ok=True)
    train=pd.read_csv(os.path.join(args.data_dir,'train.csv'),dtype={'chat_id':str},keep_default_na=False)
    val=pd.read_csv(os.path.join(args.data_dir,'val.csv'),dtype={'chat_id':str},keep_default_na=False)
    print('Preparing candidate rows...')
    tr_rows,tr_stats=build_candidate_rows(train,True)
    va_rows,va_stats=build_candidate_rows(val,False)
    model_path=os.path.join(args.model_dir,'price_extractor.joblib')
    if args.vertical and os.path.exists(model_path):
        existing=joblib.load(model_path)
        bundle=existing if 'models' in existing else {'models':{},'validation_report':{}}
    else:
        bundle={'models':{},'validation_report':{}}
    bundle['validation_report']['train_stats']=tr_stats
    bundle['validation_report']['val_stats']=va_stats
    verticals=[args.vertical] if args.vertical else VERTICALS
    for vertical in verticals:
        train_v=[r for r in tr_rows if r['vertical']==vertical]
        val_v=[r for r in va_rows if r['vertical']==vertical]
        y=np.array([r['label'] for r in train_v],dtype=int)
        print(f'[{vertical}] train candidates={len(train_v)}, positives={int(y.sum())}, validation candidates={len(val_v)}')
        X,vecs=vectorize_fit(train_v)
        Xv=vectorize_transform(val_v,vecs)
        clf=LogisticRegression(C=args.C,class_weight='balanced',max_iter=args.max_iter,solver='liblinear',random_state=42)
        clf.fit(X,y)
        probs=clf.predict_proba(Xv)[:,1] if len(val_v) else np.array([])
        mapping=make_output_mapping(train_v)
        best=(-1.0,0.5,None)
        for threshold in np.linspace(0,1,101):
            pred=predict_vertical(val,val_v,probs,mapping,float(threshold))
            metrics=score_vertical(val,pred,vertical)
            if metrics['F1']>best[0]: best=(metrics['F1'],float(threshold),metrics)
        print(f'[{vertical}] best threshold={best[1]:.2f}, validation F1={best[0]:.4f}, details={best[2]}')
        bundle['models'][vertical]={'vectorizers':vecs,'classifier':clf,'output_mapping':mapping,'threshold':best[1]}
        bundle['validation_report'][vertical]=best[2] | {'threshold':best[1],'train_candidate_rows':len(train_v),'train_positive_candidates':int(y.sum()),'val_candidate_rows':len(val_v)}
        if len(bundle['models'])==4:
            bundle['validation_report']['macro_f1']=float(np.mean([bundle['validation_report'][v]['F1'] for v in VERTICALS]))
        joblib.dump(bundle,model_path,compress=3)
        with open(os.path.join(args.model_dir,'validation_report.json'),'w',encoding='utf-8') as f:
            json.dump(bundle['validation_report'],f,ensure_ascii=False,indent=2)
        print('Saved checkpoint:',model_path)
    if len(bundle['models'])==4:
        print('Validation macro-F1:',round(bundle['validation_report']['macro_f1'],6))

if __name__=='__main__': main()
