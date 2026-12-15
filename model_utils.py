import json
import math
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer

from candidate_extraction import extract_candidates, normalize_str, parse_amount, target_matches

CURRENCY_RE = re.compile(r'руб|р\.?|₽|долл|\$|евро|€|у\.е', re.I)
SCALE_RE = re.compile(r'тыс|тыщ|тысяч|млн|миллион|млрд|миллиард|лям|лимон|\dк\b|\dт\b|косар', re.I)
POSITIVE_CUES = ['за ', 'до ', 'максимум', 'не больше', 'не более', 'готов', 'предлагаю', 'бюджет', 'заберу', 'куплю', 'возьму', 'отдадите', 'договоримся', 'устраивает', 'могу', 'располагаю', 'есть на руках', 'всего', 'только']
NEGATIVE_CUES = ['доставка', 'скидка', 'доплат', 'обмен', 'рассроч', 'предоплат', 'аванс', 'в месяц', 'за месяц', 'в год', 'кв.м', 'кв м', 'м²', 'км', 'размер', 'номер', 'адрес', 'телефон', 'дата', 'год выпуска']


def _cue_dict(text, prefix):
    low = text.lower()
    return {f'{prefix}_cue_{i}': int(cue in low) for i, cue in enumerate(POSITIVE_CUES)} | {
        f'{prefix}_neg_{i}': int(cue in low) for i, cue in enumerate(NEGATIVE_CUES)
    }


def build_features(candidate, vertical):
    local = candidate['local']
    before = candidate['before']
    after = candidate['after']
    full = candidate['buyer_text']
    raw = candidate['candidate']
    low = raw.lower()
    amount = parse_amount(raw)
    context = (before + ' ' + after).lower()
    feat = {
        'vertical': vertical,
        'candidate': low,
        'candidate_first': low.split()[0] if low.split() else '',
        'candidate_last': low.split()[-1] if low.split() else '',
        'has_digit': int(bool(re.search(r'\d', raw))),
        'has_currency': int(bool(CURRENCY_RE.search(raw))),
        'has_scale': int(bool(SCALE_RE.search(raw))),
        'has_space': int(' ' in raw),
        'has_decimal': int(bool(re.search(r'\d[.,]\d', raw))),
        'has_range': int(bool(re.search(r'\d\s*[-–—]\s*\d', raw))),
        'candidate_len': len(raw),
        'digit_count': sum(ch.isdigit() for ch in raw),
        'word_count': len(raw.split()),
        'log_amount': math.log1p(max(0, amount)) if amount is not None else -1.0,
        'amount_missing': int(amount is None),
        'msg_position': candidate['msg_idx'] / max(1, candidate['msg_count'] - 1),
        'char_position': candidate['char_pos'] / max(1, candidate['msg_len']),
        'message_length': min(candidate['msg_len'], 3000),
        'buyer_message_count': candidate['msg_count'],
        'local_length': len(local),
        'full_length': min(len(full), 10000),
        'before_has_за': int(bool(re.search(r'\bза\s*$', before.lower()))),
        'before_has_до': int(bool(re.search(r'\bдо\s*$', before.lower()))),
        'after_question': int('?' in after[:20]),
        'before_has_max': int(bool(re.search(r'максимум|макс\.?|крайняя|предел', before.lower()))),
        'before_has_budget': int(bool(re.search(r'бюджет|располагаю|на руках|могу потратить', before.lower()))),
        'before_has_price': int(bool(re.search(r'цен|стоим|дорого|торг', before.lower()))),
        'local_question': int('?' in local),
        'full_has_price_cue': int(bool(re.search(r'за\s+.{0,20}(?:отдадите|заберу|куплю)|бюджет|максимум|не больше|не более', full.lower()))),
    }
    feat.update(_cue_dict(context, 'near'))
    feat.update(_cue_dict(full[:4000], 'full'))
    return feat


def candidate_text(candidate, vertical):
    raw = candidate['candidate']
    local = candidate['local']
    # The local window is the most informative; a truncated full buyer context helps resolve references.
    full = candidate['buyer_text']
    if len(full) > 2500:
        full = full[:1200] + ' ' + full[-1200:]
    return f'ВЕРТИКАЛЬ {vertical} КАНДИДАТ {raw} КОНТЕКСТ {local} ПЕРЕПИСКА {full}'


def build_candidate_rows(df, with_target=True):
    rows=[]
    skipped_positive=0
    candidate_count=0
    for row in df.itertuples(index=False):
        try:
            messages=json.loads(row.payload)
        except Exception:
            messages=[]
        candidates=extract_candidates(messages)
        candidate_count += len(candidates)
        if not candidates:
            if with_target and row.target != 'NONE': skipped_positive += 1
            continue
        matches=[]
        if with_target and row.target != 'NONE':
            exact=[i for i,c in enumerate(candidates) if normalize_str(c['candidate']) == normalize_str(row.target)]
            if exact:
                matches=exact
            else:
                equivalent=[i for i,c in enumerate(candidates) if target_matches(c['candidate'], row.target)]
                # If several spans have the same value, prefer the longest expression.
                if equivalent:
                    best=max(len(candidates[i]['candidate']) for i in equivalent)
                    matches=[i for i in equivalent if len(candidates[i]['candidate']) == best]
                else:
                    skipped_positive += 1
                    continue
        for i,c in enumerate(candidates):
            rec={
                'chat_id': str(row.chat_id),
                'vertical': row.vertical,
                'candidate': c['candidate'],
                'msg_idx': c['msg_idx'], 'char_pos': c['char_pos'], 'candidate_end': c['char_pos'] + len(c['candidate']),
                'text': candidate_text(c, row.vertical),
                'local_text': c['local'],
                'features': build_features(c, row.vertical),
            }
            if with_target:
                rec['label']=int(i in matches)
                rec['target']=row.target
            rows.append(rec)
    return rows, {'candidate_count':candidate_count,'candidate_rows':len(rows),'skipped_positive':skipped_positive}


def vectorize_fit(rows):
    word=TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=90000, sublinear_tf=True,
                         strip_accents=None, token_pattern=r'(?u)\b\w+\b')
    char=TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), min_df=3, max_features=80000,
                         sublinear_tf=True, max_df=0.98)
    dict_vec=DictVectorizer(sparse=True)
    texts=[r['text'] for r in rows]
    locals_=[r['local_text'] for r in rows]
    feats=[r['features'] for r in rows]
    X=hstack([word.fit_transform(texts), char.fit_transform(locals_), dict_vec.fit_transform(feats)], format='csr')
    return X, {'word':word,'char':char,'dict':dict_vec}


def vectorize_transform(rows, vecs):
    texts=[r['text'] for r in rows]
    locals_=[r['local_text'] for r in rows]
    feats=[r['features'] for r in rows]
    return hstack([vecs['word'].transform(texts), vecs['char'].transform(locals_), vecs['dict'].transform(feats)], format='csr')


def make_output_mapping(rows):
    votes=defaultdict(Counter)
    for r in rows:
        if r.get('label') == 1:
            votes[normalize_str(r['candidate'])][r['target']] += 1
    return {k:v.most_common(1)[0][0] for k,v in votes.items()}


def output_for_candidate(candidate, mapping):
    return mapping.get(normalize_str(candidate), candidate.strip())


def macro_f1_exact(df, predictions):
    per={}
    for vertical in ['Goods','Transport','Realty','Services']:
        part=df[df.vertical==vertical]
        P=T=C=0
        for r in part.itertuples(index=False):
            pred=predictions.get(str(r.chat_id),'NONE')
            truth=r.target
            if truth!='NONE': T += 1
            if pred!='NONE': P += 1
            if pred!='NONE' and truth!='NONE' and pred==truth: C += 1
        f1=(2*C/(P+T)) if P+T else 0.0
        per[vertical]={'F1':f1,'P':P,'T':T,'C':C}
    return sum(x['F1'] for x in per.values())/4, per


def top_predictions(df, rows, probabilities, mapping):
    by_chat=defaultdict(list)
    for r,p in zip(rows, probabilities):
        by_chat[r['chat_id']].append((float(p),r))
    out={}
    for chat_id in df.chat_id.astype(str):
        vals=by_chat.get(chat_id,[])
        if not vals:
            out[chat_id]=('NONE',0.0)
            continue
        # Remove shorter overlapping spans when a longer candidate expresses the same amount
        # (e.g. keep "5 000 р" instead of its nested candidate "5 000").
        dropped=set()
        for i,(_,a) in enumerate(vals):
            for j,(_,b) in enumerate(vals):
                if i==j or a.get('msg_idx') != b.get('msg_idx'):
                    continue
                overlap = a.get('char_pos',0) < b.get('candidate_end',0) and b.get('char_pos',0) < a.get('candidate_end',0)
                if not overlap:
                    continue
                av=parse_amount(a['candidate']); bv=parse_amount(b['candidate'])
                same=(av is not None and bv is not None and abs(av-bv) <= max(0.01,abs(av)*1e-6))
                if same and len(a['candidate']) < len(b['candidate']):
                    dropped.add(i)
        kept=[v for i,v in enumerate(vals) if i not in dropped]
        prob,rec=max(kept,key=lambda z:z[0])
        cand=rec['candidate']
        out[chat_id]=(output_for_candidate(cand,mapping),prob)
    return out
