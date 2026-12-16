"""Price span candidate extraction and ranking with dialog context."""
import re
import json
import math
from collections import defaultdict, Counter
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from candidate_extraction import extract_candidates, parse_amount, normalize_str

VERTICALS = ['Goods','Transport','Realty','Services']
# Explicit variants ensure that periods, nonbreaking spaces and currency
# suffixes remain exactly as they appeared in the buyer's message.
WS = r'[ \t\u00a0\u2009\u202f]'
NUM = r"(?:\d{1,4}(?:[ .,'’\u00a0\u2009\u202f]\d{3})+(?:[.,]\d+)?|\d+(?:[.,'’]\d+)?)"
SCALE = r'(?:тысяч\w*|тыщ\w*|тыс\.?|млрд\.?|миллиард\w*|миллион\w*|милли?\.?|млн\.?|мильон\w*|лям\w*|лимон\w*|т\.?р\.?|тр\.?|т\.?|к|k|мл|м|мр)'
CURR = r'(?:рубл\w*|руб\.?|р\.?|₽|доллар\w*|долл\.?|\$|евро|€|у\.?е\.?)'
BOUND = r'(?![\w])'
PATS = [
    re.compile(r'(?<!\d)'+NUM+WS+r'*'+SCALE+BOUND, re.I),
    re.compile(r'(?<!\d)'+NUM+WS+r'*'+CURR+BOUND, re.I),
    re.compile(r'(?<!\d)'+NUM+WS+r'*'+SCALE+WS+r'*'+CURR+BOUND, re.I),
    re.compile(r'(?<!\d)'+NUM+WS+r'*'+SCALE+WS+r'+'+NUM+BOUND, re.I),
    re.compile(r'(?<!\d)'+NUM+WS+r'*(?:'+SCALE+r')?'+WS+r'*(?:'+CURR+r')?'+WS+r'*(?:/\s*(?:мес\.?|месяц|сутки|час)|в\s+месяц|за\s+месяц|\+\s*(?:ку|к/у|коммунал\w*))'+BOUND,re.I),
    re.compile(r'(?<!\d)'+NUM+WS+r'*[-–—]'+WS+r'*'+NUM+WS+r'*(?:'+SCALE+r'|'+CURR+r')?'+BOUND,re.I),
    re.compile(r'(?<!\d)'+NUM+WS+r'*\+'+WS+r'*'+NUM+WS+r'*(?:'+SCALE+r'|'+CURR+r')?'+BOUND,re.I),
    re.compile(r'(?<!\d)'+NUM,re.I)
]
CUES_POS = ['бюджет','максимум','макс','готов','предлага','устро','соглас','заберу','забрать','куплю','купить','возьму','взять','отдад','отдашь','уступ','договор','торг','рассмотр','сдад','сним','снять','могу','располаг','на руках','не больше','не более','потянуть','потрачу','беру','подойд','возможно','реально','стоит','по цене','за сколько','за эту','скинуть','сделаете','можно','давайте']
CUES_NEG = ['доставка','скидка','доплата','доплат','обмен','рассроч','предоплат','аванс','номер','телефон','адрес','площад','кв.м','кв м','м²','км','размер','год выпуск','пробег','подъезд','этаж','метр','сантиметр','мм','объем','объём','количество','штук','страниц','часов','минут','дней','недел','фото','дат','руб/час','погон','за штуку','за метр','цена в объяв','цена указ','вы указ','у вас','продав','старая цена']
def tokenize_num(text):
    return re.sub(r'\d+', ' NUM ', text.lower())

def amnt(s):
    try: v=parse_amount(s)
    except (ValueError,TypeError,OverflowError): return None
    n=normalize_str(s)
    if re.match(r'^\d+(?:[.,]\d+)?\s*м$',n):
        return float(re.search(r'\d+(?:[.,]\d+)?',n).group().replace(',','.'))*1e6
    if re.search(r'[’\']',s):
        try: v=parse_amount(s.replace('’','').replace("'",''))
        except (ValueError,TypeError,OverflowError): return None
    return v

def candidate_spans(messages):
    buyers = [(i,str(m.get('text',''))) for i,m in enumerate(messages) if m.get('side') is False]
    base = extract_candidates(messages)
    items = defaultdict(dict)
    for r in base:
        j=r['msg_idx']; a=r['char_pos']; c=r['candidate']
        # Existing regexp span boundaries reflect the exact source text.
        items[j][(a,a+len(c))]=1
    for j,(idx,s) in enumerate(buyers):
        for pat in PATS:
            for m in pat.finditer(s):
                a,b=m.span()
                b0=a+len(s[a:b].rstrip())
                if b0>a:
                    items[j].setdefault((a,b0),0)
                    if s[b0-1]=='.' and b0>a+1:
                        items[j].setdefault((a,b0-1),0)
        # Also remove optional abbreviation dots from spans found by v1.
        for a,b in list(items[j]):
            if s[b-1:b]=='.' and b>a+1:
                items[j].setdefault((a,b-1),0)
    out=[]
    for j,(idx,s) in enumerate(buyers):
        for (a,b),baseflag in sorted(items[j].items()):
            # Strip only boundary whitespace, and maintain source offsets.
            orig=s[a:b]; raw=orig.strip()
            if not raw or raw=='NONE':continue
            a+=len(orig)-len(orig.lstrip());b=a+len(raw)
            # Ignore digits inside anonymization placeholders.
            if re.search(r'<[^<>]*$',s[:a]) and re.match(r'[^<>]*>',s[b:]):continue
            value=amnt(raw)
            if value is None or value<0:continue
            out.append((j,idx,a,b,raw,value,baseflag))
    return buyers,out

def clip(s,n=180):
    return s if len(s)<=n else s[:n//2]+' '+s[-n//2:]

def make_rows(df, with_target=False):
    rows=[]; skipped=0; positives=0; total_target=0
    for r in df.itertuples(index=False):
        msgs=json.loads(r.payload)
        buyers, spans=candidate_spans(msgs)
        target=r.target if with_target else None
        total_target+=int(target is not None and target!='NONE')
        if with_target and target!='NONE' and not any(x[4]==target for x in spans):
            skipped+=1
            continue
        if not spans:continue
        nums=[v[5] for v in spans]; maxv=max(nums); minv=min(nums)
        counts=Counter(x[4] for x in spans)
        seller_n = [str(m.get('text','')) for m in msgs if m.get('side') is True]
        buyer_all=' '.join(clip(t,160) for _,t in buyers)
        seller_all=' '.join(clip(t,160) for t in seller_n)
        # Seller amounts are contextual evidence only; never output their spans.
        sv=[]
        for t in seller_n:
            for mm in PATS[-1].finditer(t):
                p=amnt(mm.group())
                if p is not None and p>0:sv.append(p)
        seen=set()
        for j,idx,a,b,raw,val,baseflag in spans:
            if (j,a,b) in seen:continue
            seen.add((j,a,b))
            msg=buyers[j][1]; before=msg[max(0,a-120):a]; after=msg[b:b+120]
            prev=str(msgs[idx-1].get('text','')) if idx else ''
            nxt=str(msgs[idx+1].get('text','')) if idx+1<len(msgs) else ''
            prev_s=next((str(m.get('text','')) for m in reversed(msgs[:idx]) if m.get('side') is True),'')
            next_s=next((str(m.get('text','')) for m in msgs[idx+1:] if m.get('side') is True),'')
            low=raw.lower()
            shape=re.sub(r'\d','D',low)
            shape=re.sub(r'D{5,}','DDDDD',shape)
            localnum=tokenize_num(before+' '+after)
            feat={
                'vert':r.vertical, 'raw':low, 'shape':shape, 'first':low.split()[0], 'last':low.split()[-1],
                'nchar':min(len(raw),40)/10, 'ndigit':min(sum(c.isdigit() for c in raw),15)/4,
                'logamount':math.log1p(val)/4,'logmax':math.log1p(maxv)/4,
                'diffmax':(math.log1p(maxv)-math.log1p(val))/4,
                'diffmin':(math.log1p(val)-math.log1p(minv))/4,
                'ismax':int(val==maxv), 'rank':sum(z>val for z in nums)/max(1,len(nums)),
                'numcand':min(len(spans),100)/15,'freq':min(counts[raw],10)/3,
                'nmsgs':math.log1p(len(msgs)), 'buyerpos':j/max(1,len(buyers)-1),
                'msgpos':idx/max(1,len(msgs)-1),'charpos':a/max(1,len(msg)),
                'lenmsg':math.log1p(len(msg)),'standalone':int(msg.strip(' \t.!?')==raw),
                'endsdot':int(raw.endswith('.')),'currency':int(bool(re.search(CURR+r'$',raw,re.I))),
                'scale':int(bool(re.search(SCALE+r'$',raw,re.I))), 'space':int(any(c.isspace() for c in raw)),
                'range':int(bool(re.search(r'\d\s*[-–—]\s*\d',raw))),
                'comma':int(',' in raw),'digit':int(any(c.isdigit() for c in raw)),
                'firstword':int(not msg[:a].strip()),'lastword':int(not msg[b:].strip(' \t.,!?')),
                'orig':baseflag,
                'after_question':int('?' in after[:25]),'before_za':int(bool(re.search(r'\bза\s*$',before,re.I))),
                'before_do':int(bool(re.search(r'\bдо\s*$',before,re.I))),
                'seller_same':int(val in sv),'seller_nearest':min((abs(math.log1p(v)-math.log1p(val)) for v in sv),default=6)/3,
                'has_larger_span':int(any(k==j and aa<=a and bb>=b and (aa<a or bb>b) and vv==val for k,_,aa,bb,_,vv,_ in spans)),
                'has_smaller_span':int(any(k==j and aa>=a and bb<=b and (aa>a or bb<b) and vv==val for k,_,aa,bb,_,vv,_ in spans)),
                'left':msg[a-1:a] if a else '#','right':msg[b:b+1] if b<len(msg) else '#',
                'beforelast':' '.join(tokenize_num(before).split()[-2:]),
                'afterfirst':' '.join(tokenize_num(after).split()[:2]),
            }
            for ctxname,ctx in [('near',before[-70:]+' '+after[:70]),('message',msg),('prev_s',prev_s),('next_s',next_s)]:
                ctx=ctx.lower()
                for ci,cue in enumerate(CUES_POS):feat[f'{ctxname}_p{ci}']=int(cue in ctx)
                for ci,cue in enumerate(CUES_NEG):feat[f'{ctxname}_n{ci}']=int(cue in ctx)
            # Vertical-specific interactions for shared classifier.
            feat.update({f'{r.vertical}:{k}':v for k,v in list(feat.items()) if k not in ('raw','vert') and (isinstance(v,str) or v!=0)})
            marked=tokenize_num(before[-100:])+' CAND '+shape+' END '+tokenize_num(after[:100])
            adjacent= ' PREVSELLER '+tokenize_num(clip(prev_s,140))+' NEXTSELLER '+tokenize_num(clip(next_s,140))
            whole=' BUYER '+tokenize_num(clip(buyer_all,500))+' SELLER '+tokenize_num(clip(seller_all,400))
            feat={k:v for k,v in feat.items() if isinstance(v,str) or v!=0}
            rec={'chat_id':r.chat_id,'vertical':r.vertical,'candidate':raw,'value':val,'feat':feat,
                 'local':marked, 'context':marked+adjacent, 'whole':whole, 'label':int(raw==target),
                 'before':before,'after':after,'message':msg,'prev_s':prev_s,'next_s':next_s,
                 'prev':prev,'next':nxt,'msg_idx':idx,'span_start':a,'span_end':b}
            rows.append(rec);positives+=rec['label']
    return rows,{'rows':len(rows),'positive_candidates':positives,'unmatched_target':skipped,'total_price_dialogs':total_target}

def vectorize_fit(rows):
    specs = {
      'word':('context', TfidfVectorizer(analyzer='word',ngram_range=(1,3), min_df=3,max_features=140000,sublinear_tf=True,dtype=np.float32,token_pattern=r'(?u)\b\w+\b')),
      'char':('local', TfidfVectorizer(analyzer='char',ngram_range=(3,5), min_df=3,max_features=100000,sublinear_tf=True,dtype=np.float32)),
      'full':('whole', TfidfVectorizer(analyzer='word',ngram_range=(1,2),min_df=4,max_features=85000,sublinear_tf=True,dtype=np.float32,token_pattern=r'(?u)\b\w+\b'))
    }
    mats=[]
    for key,(field,vec) in specs.items():mats.append(vec.fit_transform([r[field] for r in rows]))
    dic=DictVectorizer(dtype=np.float32)
    mats.append(dic.fit_transform([r['feat'] for r in rows]))
    return hstack(mats,format='csr'),(specs,dic)

def vectorize_transform(rows,vectorizers):
    specs,dic=vectorizers
    mats=[vec.transform([r[field] for r in rows]) for field,vec in specs.values()]
    mats.append(dic.transform([r['feat'] for r in rows]))
    return hstack(mats,format='csr')

def select(rows,score,threshold,amount_bonus=0.0, gate=True):
    # Rank by confidence with small numerical preference, rather than taking
    # every threshold-crossing unrelated high number at face value.
    best={}
    for i,(r,p) in enumerate(zip(rows,score)):
        p=float(p)
        if p<threshold:continue
        rank=p+amount_bonus*math.log1p(r['value'])/10
        key=(rank,p,len(r['candidate']))
        cid=r['chat_id']
        if cid not in best or key>best[cid][0]:best[cid]=(key,r['candidate'])
    return {k:x[1] for k,x in best.items()}

def counts(df,pred):
    a=[pred.get(i,'NONE') for i in df.chat_id]
    P=sum(s!='NONE' for s in a); T=sum(s!='NONE' for s in df.target)
    C=sum(p==t and t!='NONE' for p,t in zip(a,df.target))
    return {'P':P,'T':T,'C':C,'F1':2*C/(P+T) if P+T else 0}
