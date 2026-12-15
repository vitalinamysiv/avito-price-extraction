import argparse
import json
import pandas as pd


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--truth',default='data/val.csv')
    ap.add_argument('--pred',default='answer.csv')
    args=ap.parse_args()
    truth=pd.read_csv(args.truth,dtype={'chat_id':str},keep_default_na=False)
    pred=pd.read_csv(args.pred,dtype={'chat_id':str},keep_default_na=False)
    merged=truth[['chat_id','vertical','target']].merge(pred[['chat_id','target_price']],on='chat_id',how='left')
    merged['target_price']=merged.target_price.fillna('NONE')
    result={}
    for v in ['Goods','Transport','Realty','Services']:
        part=merged[merged.vertical==v]
        P=int((part.target_price!='NONE').sum())
        T=int((part.target!='NONE').sum())
        C=int(((part.target_price!='NONE')&(part.target!='NONE')&(part.target_price==part.target)).sum())
        result[v]={'P':P,'T':T,'C':C,'F1':2*C/(P+T) if P+T else 0.0}
    result['macro_f1']=sum(x['F1'] for k,x in result.items() if k!='macro_f1')/4
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
