"""Expanded exact spans and independent contextual classifier for price extraction."""
import re,math
from collections import defaultdict,Counter
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
import model_utils as base
from context_model import additional_features, transform_dense, pick, metric
from candidate_extraction import parse_amount

VERTICALS=base.VERTICALS
original_spans=base.candidate_spans
WS=r'[ \t\u00a0\u2009\u202f]'
NUM=r'(?:\d{1,4}(?:[ .,:/’\u00a0\u2009\u202f]+\d{3})+(?:[.,]\d+)?|\d+(?:\s*[.,]\s*\d+)?)'
MIL=r'(?:миллион\w*|милион\w*|мильон\w*|мил\.?|млн\.?|мл\.?|м\.?|кк|лям\w*|лямон\w*|л)'
TH=r'(?:тысяч\w*|тыщ\w*|тысч\.?|тыч\.?|тыс\.?|тсч\.?|тч\.?|тисяч\w*|тисич\w*|тис\.?|тиш\.?|тыр\.?|т\.?р\.?|тр\.?|т\.?|к|k)'
CUR=r'(?:рубл\w*|руб\.?|р\.?|рэ|₽|евро|доллар\w*|дирхам\w*|лур|\$|€)'
WORD=r'(?:миллион\w*|милион\w*|мильон\w*|лямон\w*|лям\w*|сотк[ауи]|сотку|сотн[яюи]|тысяч[ауи]|полтор[аы]|тр[её]хсот|двестиписят|двестипятьдесят|полмиллиона|полляма)'
BOUND=r'(?![\w])'
PATS=[
 re.compile(r'(?<!\d)'+NUM+WS+r'*(?:'+MIL+r'|'+TH+r')'+WS+r'*(?:'+CUR+r')?'+BOUND,re.I),
 re.compile(r'(?<!\d)'+NUM+WS+r'*'+MIL+WS+r'*[.,]*'+WS+r'*'+NUM+WS+r'*(?:'+TH+r')?'+WS+r'*(?:'+CUR+r')?'+BOUND,re.I),
 re.compile(r'(?<!\d)'+NUM+WS+r'*[.,]?'+WS+r'*'+CUR+BOUND,re.I),
 re.compile(r'(?<!\d)'+NUM+WS+r'*(?:нал(?:ом)?|с\s+НДС|ть|-ку|о|О|штук)'+BOUND,re.I),
 re.compile(r'(?<!\d)'+NUM+r'(?:\.)?(?=$|\s|[!?])',re.I),
 re.compile(r'(?<![а-яё])'+WORD+BOUND,re.I),
 re.compile(r'(?<![а-яё])(?:один|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|полтора|полторы)\s+(?:'+MIL+r'|'+TH+r')'+BOUND,re.I),
]
def val4(s):
 x=s.lower().strip()
 norm=re.sub(r'\b(?:мил\.?|милион\w*|мильон\w*|лямон\w*|кк)\b','млн',x)
 norm=re.sub(r'(?<=\d)\s*(мил\.?|кк|миль|милион)(?=\s|$|\d|\W)',' млн ',norm)
 norm=re.sub(r'(?<=\d)\s*(тысч|тыч|тсч|тч|тисич|тисяч|тиш|тыр|тис)(?=\s|$|\W)',' тыс ',norm)
 norm=re.sub(r'(?<=\d)\s*[.,:/]\s*(?=\d)',lambda m:'.' if '.' in m.group() else ',' if ',' in m.group() else '.',norm)
 if re.fullmatch(r'сотк[ауи]',x):return 100
 if re.fullmatch(r'тр[её]хсот',x):return 300
 if re.fullmatch(r'двестиписят',x):return 250
 if x in ('полтора','полторы'):return 1.5
 if re.match(r'^\d+(?:[.,]\d+)?\s*[мл]\.?\s*\d',norm):
  z=re.findall(r'\d+(?:[.,]\d+)?',norm)
  if len(z)>=2:return float(z[0].replace(',','.'))*1e6+float(z[1].replace(',','.'))*1000
 try:
  v=base.amnt(norm)
 except (ValueError,TypeError,OverflowError):v=None
 return v if v is not None and math.isfinite(v) else None

def expanded_spans(messages):
 buyers,old=original_spans(messages); seen={(i,a,b) for i,_,a,b,*_ in old};out=list(old)
 for j,(idx,text) in enumerate(buyers):
  for pat in PATS:
   for m in pat.finditer(text):
    a,b=m.span();raw=text[a:b].strip();b=a+len(raw)
    if not raw or (j,a,b) in seen:continue
    if re.search(r'<[^<>]*$',text[:a]) and re.match(r'[^<>]*>',text[b:]):continue
    v=val4(raw)
    if v is None or v<0:continue
    out.append((j,idx,a,b,raw,v,0));seen.add((j,a,b))
 return buyers,sorted(out,key=lambda o:(o[0],o[2],o[3]))

def make_rows(df,with_target=False):
 # Keep v2/v3 behavior separate and unchanged.
 saved=base.candidate_spans
 base.candidate_spans=expanded_spans
 try:return base.make_rows(df,with_target)
 finally:base.candidate_spans=saved

def extra_text(rows):
 def n(s):
  return re.sub(r'\s+',' ',base.tokenize_num(s))
 return [n(r['prev_s'][-90:])+' PREV '+n(r['before'][-40:])+' PRICE '+n(r['candidate'])+' END '+n(r['after'][:50])+' NEXT '+n(r['next_s'][:90]) for r in rows]

# Direct, directional signals for proposals vs rejected or quoted amounts.
PATTERNS=[
 (r'(?:не\s+(?:готов|могу|можем|буду|хочу)|нет\s+смысла|не\s+устроит|не\s+подходит|дорого|дороговато|многовато)', 'reject'),
 (r'(?:ошиб[сш]|опечат|имел\s+в\s+виду|хотел\s+сказать)', 'correct'),
 (r'(?:в\s+рай[онйн]+е|в\s+пред[её]лах|уложиться|рассчитыва|ориентир|бюджет|потолок|максимум|предел)', 'budget'),
 (r'(?:дал\s+бы|дам|дать|купил\s+бы|куплю|приобр[её]л\s+бы|забрал\s+бы|заберу|готов\w*|предлагаю|могу|возьму|сниму|снять|арендовать)', 'offer'),
 (r'(?:друг\w*\s+предлож|предложили|прода[её]тся|продаются|сто[ияи]т|наш[её]л|видел|купил|взял|брали|покупал|предлагают|дешевле|в\s+объявлении)', 'quote'),
 (r'(?:скидка|скинут|скинете|сбросить|уступить|доплат|залог|аванс|доставк|комисси|рассроч|обмен|взнос|ипотек|переплат)', 'extra'),
 (r'(?:\bкм\b|\bсм\b|\bмм\b|\bкв\b|метров|\bшт\b|штук|часов|минут|процент|%|год\w*|(?:\d{1,2}:\d{2})|пробег|размер|площад|этаж|объ[её]м|мощност)', 'nonprice'),
 (r'(?:торг|сколько\s+готов|предложите|на\s+какую\s+сумму|ваш\s+бюджет|сколько\s+можете|какая\s+цена)', 'ask'),
]
PATTERNS=[(re.compile(x,re.I),n) for x,n in PATTERNS]
def more_features(rows,probs):
 fs=additional_features(rows,probs)
 by=defaultdict(list)
 for i,r in enumerate(rows):by[r['chat_id']].append(i)
 for i,(r,f) in enumerate(zip(rows,fs)):
  raw=r['candidate'];before=r['before'];after=r['after']; v=r['value']
  f['v4_scale_million']=int(bool(re.search(MIL+BOUND,raw,re.I)))
  f['v4_scale_thousand']=int(bool(re.search(TH+BOUND,raw,re.I)))
  f['v4_numeric_dot']=int(bool(re.search(r'\d\.\d',raw)))
  f['v4_non_digit']=int(not any(c.isdigit() for c in raw))
  f['v4_dollar']=int('$' in raw or '€' in raw)
  f['v4_next_s_short']=len(r['next_s'])<30
  for pat,n in PATTERNS:
   for key,s in [('left',before[-40:]),('right',after[:40]),('prev_s',r['prev_s'][-160:]),('next_s',r['next_s'][:160]),('prev',r['prev'][-80:]),('next',r['next'][:80])]:
    f['v4_'+key+'_'+n]=int(bool(pat.search(s)))
  f['v4_direct_reject']=int(bool(re.match(r'^[\s.,]*(?:не\s+(?:готов|могу|буду|устроит|подойд)|дорог|много|нет)',after,re.I)))
  f['v4_direct_accept']=int(bool(re.match(r'^[\s.,]*(?:готов|заберу|куплю|возьму|подойд|устроит|даю|могу|дам|соглас)',after,re.I)))
  f['v4_bare_reply']=int(r['message'].strip(' ?!.,')==raw.strip(' ?!.,'))
  f['v4_price_question']=int(bool(re.search(r'(?:отдад|отдашь|уступ|продад|сдад|сдела|рассмотр|устроит|подойд|можно|реально|интересно|возможно)',after[:65],re.I)))
  f['v4_possible_time']=int(bool(re.search(r'\d:\d',raw)))
  f['v4_missing_space']=int(bool(re.search(r'\d[а-яё]',raw,re.I)))
  f['v4_price_per_unit']=int(bool(re.search(r'^(?:\s*(?:за\s+(?:шт|кг|квадрат|метр)|/\s*(?:шт|кг|м2|м²)))',after,re.I)))
  others=by[r['chat_id']]
  explicit=[j for j in others if j!=i and probs[j]>.45 and rows[j]['value']>0 and rows[j]['feat'].get('scale',0)]
  f['v4_explicit_max']=max([float(probs[j]) for j in explicit],default=0)
  earlier=[j for j in others if rows[j]['msg_idx']<r['msg_idx']]
  later=[j for j in others if rows[j]['msg_idx']>r['msg_idx']]
  f['v4_earlier_max']=max([float(probs[j]) for j in earlier],default=0)
  f['v4_later_max']=max([float(probs[j]) for j in later],default=0)
  f['v4_later_higher']=max([float(probs[j]) for j in later if rows[j]['value']>v],default=0)
  f['v4_earlier_higher']=max([float(probs[j]) for j in earlier if rows[j]['value']>v],default=0)
  f['v4_same_raw_count']=sum(rows[j]['candidate']==raw for j in others)
 return fs

def fit_sparse(rows,vecs):
 # Reuse the label-independent TF-IDF vocabulary and add tightly focused
 # character n-grams around candidate and immediate seller replies.
 x=base.vectorize_transform(rows,vecs)
 vec=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=3,max_features=85000,sublinear_tf=True,dtype=np.float32)
 z=vec.fit_transform(extra_text(rows))
 return hstack([x,z],format='csr'),vec
def transform_sparse(rows,vecs,extra):
 return hstack([base.vectorize_transform(rows,vecs),extra.transform(extra_text(rows))],format='csr')

def key(r):
 return (r['chat_id'],r['msg_idx'],r['span_start'],r['span_end'],r['candidate'])

def base_scores(df,bundle,stack):
 rows,_=base.make_rows(df,False)
 x=base.vectorize_transform(rows,bundle['vectorizers']);p=bundle['pooled'].predict_proba(x)[:,1]
 z=transform_dense(rows,p,stack['dense_vectorizer'])
 q=np.mean([m.predict_proba(z)[:,1] for m in stack['boosters']],axis=0)
 score=np.array([(1-stack['configs'][r['vertical']]['mix'])*p[i]+stack['configs'][r['vertical']]['mix']*q[i] for i,r in enumerate(rows)])
 return rows,score

def final_scores(rows,bases,score,weight):
 # Use base scores only for identical old spans. New exact spans use the
 # independent classifier, and must clear the same selected threshold.
 return np.array([weight*score[i]+(1-weight)*bases.get(key(r),score[i]) for i,r in enumerate(rows)])
