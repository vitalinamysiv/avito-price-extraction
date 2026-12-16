"""Additional numeric/context ranking layer for the exact price extractor."""
import math,re
from collections import defaultdict, Counter
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from model_utils import VERTICALS

# Short patterns adjacent to a candidate provide information not captured by a bag of words.
BEFORE = [
    r'\bза\s*$', r'\bдо\s*$',r'\bна\s*$',r'\bпо\s*$',r'\bот\s*$',
    r'(?:бюджет|предел|потолок|максимум|макс|крайняя)\W{0,6}$',
    r'(?:бюджет|предел|потолок|максимум|макс|крайняя)\D{0,20}$',
    r'(?:в районе|в райне|в пределах|ближе к|около|порядка)\s*$',
    r'(?:не более|не больше|не выше|не дороже|не свыше)\s*$',
    r'(?:готов|готовы|согласен|согласна|согласны|могу|можем)\D{0,20}$',
    r'(?:есть|имею|располагаю|имеется|на руках|собрал|накопил)\D{0,16}$',
    r'(?:цена|цену|сумма|сумму|по цене|предлагаю|предложить|стоимость)\D{0,16}$',
    r'(?:уложиться|рассчитываю|рассчитываем|позволить|планирую|хочу|хотел бы|хотела бы|хотели бы)\D{0,30}$',
    r'(?:купить|куплю|заберу|забрать|возьму|взять|снять|сниму|арендовать|заказать)\D{0,15}$',
    r'(?:возможно|можно|получится|сможем|сможете|сделаете|рассмотрите|рассмотрим|договоримся)\D{0,20}$',
    r'(?:скидка|скинуть|скинете|снизить|уступить|торг|убавить)\D{0,14}$',
    r'(?:доставка|доставку|доплата|доплатить|предоплата|аванс|задаток|залог)\D{0,15}$',
    r'(?:площадь|пробег|размер|длина|ширина|высота|диаметр|объем|объём|этаж|номер|год|дата|количество|вес|скорость|мощность)\D{0,10}$',
    r'(?:заказ|нужно|требуется|будет|понадобится)\D{0,12}$',
    r'(?:нашёл|нашел|нашли|предложили|видел|видела|стоил|стоило|нашла|продаю)\D{0,20}$',
    r'(?:\d[.,]?\d*\s*[-–—]\s*)$',
]
AFTER = [
   r'^\s*(?:заберу|забрать|куплю|купить|возьму|взять|сниму|снять|приеду|закажу)',
   r'^\s*(?:отдад|отдашь|уступ|сдад|сдашь|продад|возьмё|возьме|рассмотр|соглас|устро|подойд)',
   r'^\s*(?:могу|можем|готов|готовы|соглас|устраивает|потяну|предлож|дам|дать|отдам)',
   r'^\s*(?:максимум|макс|потолок|крайняя|край|предел|больше нет|минимум)',
   r'^\s*(?:в месяц|руб/мес|/мес|за месяц|\+\s*(?:ку|коммунал|счетчик|счётчик))',
   r'^\s*(?:тыс|тыщ|тысяч|млн|миллион|лям|руб|₽|р\b|к\b|тр\b)',
   r'^\s*(?:₽|рубл|руб\.|руб\s|р\.|р\s)',
   r'^\s*(?:штук|шт\b|кг\b|кил|метр|м²|кв\b|км\b|мм\b|см\b|час|минут|мес\b|дней|день|сут|год|лет|страниц|слайд|карточ|этаж|мест|человек|чел\b)',
   r'^\s*(?:год|года|г\.|г\s|выпуск|пробег|л\.|л\s|литр)',
   r'^\s*[-–—]\s*\d',r'^\s*\+\s*\d',
   r'^\s*\?',r'^\s*[.!?]?(?:\s*пожалуйста)?\s*$',
   r'^\s*(?:доставк|доплат|аванс|предоплат|скидк|за доставк)',
   r'^\s*(?:предложили|наш[её]л|нашла|видел|стоит|стоил)',
]
BUY_CUE = r'покуп|куп|забр|заберу|сним|аренд|возьм|бюджет|улож|рассчит|позвол|закаж|оплат|готов|могу|предлож|договор'
NONSUM_CUE = r'грузчик|метр|размер|штук|штуки|килограмм|этаж|площад|час|минут|дней|страниц|слайд|карточ|пробег|год|числ|дата|номер|телефон|адрес'
SELLER_COUNTER = r'цен|стоим|торг|скид|дорог|отдам|могу|будет|предлаг|уступ'
SELLER_REFUSE = r'\bнет\b|не могу|не получится|не готов|не устроит|не уступ|мало|минимум|крайн|дорого|дешевле'
SELLER_YES = r'соглас|можно|давайте|конечно|устроит|подойд|готовы|\bда\b|договорились'
B_PAT=[re.compile(x,re.I) for x in BEFORE]; A_PAT=[re.compile(x,re.I) for x in AFTER]
CU=[re.compile(x,re.I) for x in (BUY_CUE,NONSUM_CUE,SELLER_COUNTER,SELLER_REFUSE,SELLER_YES)]

def additional_features(rows, probs):
    """Text probabilities must be out-of-fold on training dialogs."""
    by_chat=defaultdict(list)
    for i,r in enumerate(rows):by_chat[r['chat_id']].append(i)
    output=[]
    for i,r in enumerate(rows):
        feat={k:float(v) for k,v in r['feat'].items() if isinstance(v,(int,float)) and ':' not in k}
        for vert in VERTICALS:feat['vertical_'+vert]=float(r['vertical']==vert)
        p=float(probs[i]); raw=r['candidate']; msg=r['message']; l=r['before']; a=r['after']; v=r['value']
        feat['text_probability']=p
        feat['text_log_odds']=math.log(max(p,1e-6)/max(1-p,1e-6))
        for j,pat in enumerate(B_PAT):feat['before_pat_'+str(j)]=float(bool(pat.search(l[-100:])))
        for j,pat in enumerate(A_PAT):feat['after_pat_'+str(j)]=float(bool(pat.search(a[:100])))
        for field in ('before','after','message','prev_s','next_s'):
            s=r[field]
            if field=='before':s=s[-50:]
            elif field=='after':s=s[:50]
            for j,pat in enumerate(CU):feat[f'{field}_pat_{j}']=float(bool(pat.search(s)))
        feat['is_bare_number']=float(bool(re.fullmatch(r'\d+(?:[.,]\d+)?',raw)))
        feat['has_words']=float(bool(re.search(r'[a-zа-яё]',raw,re.I)))
        feat['has_plus']=float('+' in raw)
        feat['has_abbrev_period']=float(raw.endswith('.'))
        feat['currency_ruble']=float(bool(re.search(r'₽|руб|\d\s*р\.?$',raw,re.I)))
        feat['scale_thousand']=float(bool(re.search(r'тыс|тыщ|[кk]\.?$|т\.?р\.?$',raw,re.I)))
        feat['scale_million']=float(bool(re.search(r'млн|миллион|лям|м\.?$',raw,re.I)))
        feat['time_suffix']=float(bool(re.search(r'/мес|месяц|сутки|час',raw,re.I)))
        feat['ends_number']=float(raw[-1].isdigit())
        feat['all_upper']=float(raw.isupper())
        feat['num_chars']=len(raw)
        feat['suffix_chars']=len(re.sub(r'^\d+[\d .,’\u00a0\u2009\u202f]*','',raw))
        feat['surrounded_by_letters']=float(bool(l and a and l[-1].isalpha() and a[0].isalpha()))
        feat['same_text_prev_s']=float(raw in r['prev_s'])
        feat['same_text_next_s']=float(raw in r['next_s'])
        # Compare with competing spans, ignoring duplicate mentions and nested
        # variants in the same numerical expression for relevant rank features.
        others=by_chat[r['chat_id']]
        scores=[float(probs[j]) for j in others]
        feat['chat_max_score']=max(scores)
        feat['to_chat_max_score']=max(scores)-p
        feat['rank_score']=sum(z>p for z in scores)
        feat['num_above_half']=sum(z>=.5 for z in scores)
        different=[float(probs[j]) for j in others if rows[j]['candidate']!=raw]
        feat['different_best']=max(different,default=0.)
        feat['to_different_best']=p-max(different,default=0.)
        comparable=[j for j in others if rows[j]['msg_idx']==r['msg_idx'] and rows[j]['span_start']<r['span_end'] and rows[j]['span_end']>r['span_start'] and j!=i]
        sameval=[j for j in comparable if abs(rows[j]['value']-v)<=max(.01,abs(v)*1e-6)]
        feat['same_val_max']=max((float(probs[j]) for j in sameval),default=0.)
        feat['overlap_larger_score']=max((float(probs[j]) for j in comparable if len(rows[j]['candidate'])>len(raw)),default=0.)
        feat['overlap_smaller_score']=max((float(probs[j]) for j in comparable if len(rows[j]['candidate'])<len(raw)),default=0.)
        feat['other_message_max']=max((float(probs[j]) for j in others if rows[j]['msg_idx']!=r['msg_idx']),default=0.)
        feat['higher_value_max_score']=max((float(probs[j]) for j in others if rows[j]['value']>v),default=0.)
        feat['lower_value_max_score']=max((float(probs[j]) for j in others if rows[j]['value']<v),default=0.)
        feat['candidate_is_last_message']=float(r['msg_idx']==max(rows[j]['msg_idx'] for j in others))
        feat['candidate_is_first_message']=float(r['msg_idx']==min(rows[j]['msg_idx'] for j in others))
        output.append(feat)
    return output

def fit_dense(rows,p):
    d=DictVectorizer(sparse=False,dtype=np.float32)
    return d.fit_transform(additional_features(rows,p)),d

def transform_dense(rows,p,d):
    return d.transform(additional_features(rows,p))

def pick(scores,rows,cut,bonus=0):
    best={}
    for i,(r,p) in enumerate(zip(rows,scores)):
        if p<cut:continue
        k=(float(p)+bonus*math.log1p(r['value'])/10,float(p),len(r['candidate']))
        cid=r['chat_id']
        if cid not in best or k>best[cid][0]:best[cid]=(k,r['candidate'])
    return {k:x[1] for k,x in best.items()}

def metric(df,pred):
    a=[pred.get(i,'NONE') for i in df.chat_id]
    P=sum(s!='NONE' for s in a); T=sum(s!='NONE' for s in df.target)
    C=sum(p==t and t!='NONE' for p,t in zip(a,df.target))
    return {'P':P,'T':T,'C':C,'F1':2*C/(P+T) if P+T else 0}
