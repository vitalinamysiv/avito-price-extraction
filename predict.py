import argparse
import joblib
import pandas as pd
from collections import defaultdict

from model_utils import build_candidate_rows, vectorize_transform, output_for_candidate
from candidate_extraction import parse_amount

VERTICALS=['Goods','Transport','Realty','Services']


def main():
    ap=argparse.ArgumentParser(description='Predict maximum buyer-acceptable price for test conversations.')
    ap.add_argument('--input',default='data/test.csv')
    ap.add_argument('--model',default='artifacts/price_extractor.joblib')
    ap.add_argument('--output',default='answer.csv')
    args=ap.parse_args()
    df=pd.read_csv(args.input,dtype={'chat_id':str},keep_default_na=False)
    bundle=joblib.load(args.model)
    missing=set(VERTICALS)-set(bundle['models'])
    if missing:
        raise ValueError(f'Model is missing verticals: {sorted(missing)}. Run train.py for all verticals first.')
    rows,stats=build_candidate_rows(df,False)
    predictions={str(cid):'NONE' for cid in df.chat_id}
    for vertical in VERTICALS:
        rows_v=[r for r in rows if r['vertical']==vertical]
        if not rows_v: continue
        model=bundle['models'][vertical]
        X=vectorize_transform(rows_v,model['vectorizers'])
        probs=model['classifier'].predict_proba(X)[:,1]
        by_chat=defaultdict(list)
        for r,p in zip(rows_v,probs):
            amount=parse_amount(r['candidate'])
            if float(p)>=model['threshold'] and amount is not None:
                by_chat[r['chat_id']].append((amount,float(p),len(r['candidate']),r['candidate']))
        for chat_id,eligible in by_chat.items():
            best=max(eligible,key=lambda x:(x[0],x[1],x[2]))
            predictions[chat_id]=output_for_candidate(best[3],model['output_mapping'])
    out=pd.DataFrame({'chat_id':df.chat_id.astype(str),'target_price':[predictions[str(cid)] or 'NONE' for cid in df.chat_id]},columns=['chat_id','target_price'])
    out.to_csv(args.output,index=False,encoding='utf-8')
    print('Saved',args.output,'rows=',len(out),'candidate_stats=',stats)
    print('Predicted prices:',int((out.target_price!='NONE').sum()),'NONE:',int((out.target_price=='NONE').sum()))

if __name__=='__main__': main()
