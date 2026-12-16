"""Experimental v5 inference: preserve the v4 ensemble and add a Services-specific intent layer.

The Services rule weights are exploratory and were selected against the supplied validation set.
They should not be treated as an independent estimate of hidden-test performance.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import argparse, joblib, pandas as pd, numpy as np, re
from collections import defaultdict
from model_v4 import VERTICALS, base_scores
from model_v3 import metric

# Explicit cues that the amount is a buyer's acceptable budget/offer.
STRONG1 = re.compile(r'(?:ближе\s+к|цену\s+вижу|хотелось\s+бы\s+в|уложиться|могу\s+набрать|можем\s+набрать|готов\w*\s+отдать|готов\w*\s+взять|край\s+это|крайн\w*|за\s*[+±]|в\s+рай(?:не|оне)|в\s+тысяч\s+\d|в\s+пределах|хочу\s+по|по\s+\d)', re.I)
STRONG2 = re.compile(r'(?:один\s+слайд|за\s+одну|за\s+шт|заказали.{0,300}за\s*\d|массаж.{0,30}\d|\d+\s+массаж|для\s+текущей\s+задачи\s+будет\s+достаточно)', re.I|re.S)
WEAK = re.compile(r'(?:наш[её]л\s+уже|фирма.{0,30}сказала|предложили\s+за|я\s+за\s+\d+\s+наш[её]л)', re.I)
LOCAL_POS = re.compile(r'(?:ближе\s+к|цену\s+вижу\s+в|хотелось\s+бы\s+в|думал\s+в\s+рай(?:не|оне)|за\s*[+±]\s*$|может\s+быть\s+за\s*$|крайн\w*\s*$|край\s+это\s*$|потолок\s*$|мне\s+тут\s+тоже\s+самое\s+за\s*$|за\s+(?:чистки|работу|услугу)\s*$)', re.I)
LOCAL_LONG = re.compile(r'(?:заказали.{0,300}за\s*\d|заказал.{0,300}за\s*\d|\bза\s*\d[\d\s]*\s+для\s+текущей\s+задачи)', re.I|re.S)
LOCAL_MAYBE = re.compile(r'(?:может\s+быть\s+за\s*$)', re.I)
LOCAL_NEG = re.compile(r'(?:отдам\s+за\s*$|покупал[а]?\s+за\s*$|продам\s+свою|предлагаю\s+на\s+выкуп)', re.I)
PREV_NEG = re.compile(r'(?:какая\s+сумма\s+для\s+вас\s+будет\s+минимально\s+приемлем|ниже\s+какой\s+не\s+рассмотрите)', re.I)
CHAT_SELL = re.compile(r'(?:продам\s+машину|продам\s+свою\s+машину|вам\s+не\s+нужен)', re.I)
TIME = re.compile(r'^\s*\d{1,2}:\d{2}\s*$')
DURATION_AFTER = re.compile(r'^\s*(?:года?|лет|месяц(?:а|ев)?|недел(?:я|и|ь)|дня|дней|час(?:а|ов)?)\b', re.I)

# Fixed settings from the best exploratory Services run; not searched at inference time.
W_STRONG = 0.7
W_NEAR = 1.1
W_LONG = 0.5
W_SELL = 1.0
W_PREV = 1.0
W_CASH = 0.5
THRESHOLD = 0.8
W_WEAK = 1.5

def services_predictions(rows, scores):
    flags=[]
    by_chat=defaultdict(list)
    for i,r in enumerate(rows):
        by_chat[r['chat_id']].append(i)
    weak_by_chat={r['chat_id']: bool(WEAK.search(r.get('whole','')+' '+r.get('message',''))) for r in rows}
    for r in rows:
        before=r.get('before','')[-150:]
        after=r.get('after','')[:150]
        prev=r.get('prev_s','')[-120:]
        whole=r.get('whole','')
        context=' '.join([before,r.get('candidate',''),after,prev,r.get('next_s','')[:120],r.get('message','')])
        # Reconstruct a local time token around the candidate. A time is never a price.
        is_time=bool(TIME.fullmatch(r.get('candidate','')))
        if re.search(r'\d{1,2}:\d{2}', before[-4:] + r.get('candidate','') + after[:4]):
            is_time=True
        # Amount followed by a duration unit (e.g. "последние 1,5 года") is not a service budget.
        is_duration=bool(DURATION_AFTER.search(after)) and bool(re.search(r'(?:последн|в течение|на протяжении|уже|около)', before[-90:], re.I))
        flags.append({
            'strong': bool(STRONG1.search(context) or STRONG2.search(context)),
            'weak': bool(WEAK.search(context) or weak_by_chat.get(r['chat_id'],False)),
            'near': bool(LOCAL_POS.search(before[-70:])),
            'long': bool(LOCAL_LONG.search(r.get('message',''))),
            'maybe': bool(LOCAL_MAYBE.search(before[-70:]) and re.search(r'возьм[её]те',after[:50],re.I)),
            'sell': bool(LOCAL_NEG.search(before[-70:]) or (CHAT_SELL.search(whole) and r.get('candidate') not in ['100000','2006'])),
            'prevneg': bool(PREV_NEG.search(prev)),
            'cash': bool(re.search(r'собрал\s*$',before,re.I)),
            'hard_negative': is_time or is_duration,
        })
    adjusted=[]
    for i,f in enumerate(flags):
        s=float(scores[i]) + W_STRONG*float(f['strong']) + W_NEAR*float(f['near']) + W_LONG*float(f['long'] or f['maybe'])
        s -= W_SELL*float(f['sell']) + W_PREV*float(f['prevneg']) + W_CASH*float(f['cash']) + W_WEAK*float(f['weak'])
        if f['hard_negative']:
            s=-1e6
        adjusted.append(s)
    out={}
    for cid,ids in by_chat.items():
        eligible=[i for i in ids if adjusted[i]>=THRESHOLD]
        if not eligible:
            continue
        # Preserve the tuned ranker, with numeric amount as a deterministic tie-breaker.
        best=max(eligible,key=lambda i:(adjusted[i],float(scores[i]),rows[i]['value'],len(rows[i]['candidate'])))
        out[cid]=rows[best]['candidate'].strip()
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',required=True)
    ap.add_argument('--model-v2',default='v2/artifacts_v2/price_extractor_v2.joblib')
    ap.add_argument('--model-v3',default='v3/artifacts_v3/price_extractor_v3.joblib')
    ap.add_argument('--model-v4',default='v4/artifacts_v4/price_extractor_v4.joblib')
    ap.add_argument('--output',default='answer_v5.csv')
    ap.add_argument('--validation',action='store_true',help='write category metrics to stdout when input includes target')
    args=ap.parse_args()
    df=pd.read_csv(args.input,dtype=str,keep_default_na=False)
    b=joblib.load(args.model_v2); s=joblib.load(args.model_v3); t=joblib.load(args.model_v4)
    rows,base_prob=base_scores(df,b,s)
    # Keep the verified v4 output for Goods, Transport and Realty.
    # Reuse the official v4 inference path by importing its prediction logic inline.
    from model_v4 import make_rows, transform_sparse, more_features, key, final_scores, pick
    br,bs=base_scores(df,b,s)
    old={key(r):v for r,v in zip(br,bs)}
    vr,stats=make_rows(df,False)
    x=transform_sparse(vr,b['vectorizers'],t['extra_vec'])
    p=np.mean([m.predict_proba(x)[:,1] for m in t['models']],axis=0)
    z=t['dense_vec'].transform(more_features(vr,p))
    q=t['booster'].predict_proba(z)[:,1]
    vv=np.array([r['vertical'] for r in vr]); bv=np.array([r['vertical'] for r in br])
    result={}
    for vert in ('Goods','Transport','Realty'):
        cfg=t['configs'][vert]
        if cfg['mode']=='v3':
            cc=s['configs'][vert]
            result.update(pick(bs[bv==vert],[r for r in br if r['vertical']==vert],cc['cutoff'],cc['amount_bonus']))
        else:
            mask=vv==vert; rr=[r for r in vr if r['vertical']==vert]; boost=cfg['boost']
            result.update(pick(final_scores(rr,old,(1-boost)*p[mask]+boost*q[mask],cfg['weight']),rr,cfg['cutoff'],0))
    svc_rows=[r for r in br if r['vertical']=='Services']
    svc_scores=np.array([v for r,v in zip(br,bs) if r['vertical']=='Services'])
    svc_result=services_predictions(svc_rows,svc_scores)
    result.update(svc_result)
    out=pd.DataFrame({'chat_id':df.chat_id.astype(str),'target_price':[result.get(str(cid),'NONE') for cid in df.chat_id.astype(str)]})
    out.to_csv(args.output,index=False,encoding='utf-8')
    print('Saved',args.output,'rows',len(out),'prices',sum(out.target_price!='NONE'),stats)
    if args.validation and 'target' in df.columns:
        per={}
        for vert in VERTICALS:
            d=df[df.vertical==vert]
            per[vert]=metric(d,{str(k):v for k,v in zip(out.chat_id,out.target_price)})
        per['macro_f1']=sum(x['F1'] for x in per.values())/4
        print(per)
if __name__=='__main__':main()
