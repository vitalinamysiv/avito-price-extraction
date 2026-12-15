import re
import unicodedata

NUM = r'(?:\d{1,3}(?:[ .\u00a0]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?)'
SCALE = r'(?:тыс(?:\.?|яч\w*)?|тыщ\w*|т\.?р\.?|тр\.?|млн\.?|миллион\w*|млрд\.?|миллиард\w*|к|k|т|мл|лям\w*|лимон\w*|мильон\w*)(?=$|[ \t.,!?;:])'
CURR = r'(?:руб(?:\.?|л\w*)?|р\.?|₽|долл\w*|\$|евро|€|у\.?е\.?)(?=$|[ \t.,!?;:])'
NUM_PATTERNS = [
    re.compile(r'(?<!\d)(?P<x>'+NUM+r'[ \t]*'+SCALE+r'(?:[ \t]*'+NUM+r'(?:[ \t]*'+SCALE+r')?)?(?:[ \t]*'+CURR+r')?)(?!\d)', re.I),
    re.compile(r'(?<!\d)(?P<x>'+NUM+r'(?:[ \t]*'+CURR+r'))(?!\d)', re.I),
    re.compile(r'(?<!\d)(?P<x>'+NUM+r')(?!\d)', re.I),
]
WORDNUM = r'(?:ноль|нуль|один|одна|одно|одну|одного|одной|одним|две|два|двух|три|тр[её]х|тремя|четыре|четыр[её]х|пять|пяти|шесть|шести|семь|семи|восемь|восьми|девять|девяти|десять|десяти|одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|восемнадцать|девятнадцать|двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|тысяча|тысячи|тысяч|тысячу|миллион\w*|миллиард\w*|мильон\w*|сот\w*|лям\w*|лимон\w*|косарь|косар\w*|штука|штук\w*|полмиллиона|полляма|полтора|полторы|полутора|половина|половину|половиной|полтинник|полтинника|полтиннику|десятку|десятка|десяток|двадцатку|двадцатка|пятерку|пятёрку|единичку|единичка|тыщу|тыща|тыщ|пару|пол|трехсот|трёхсот|двестиписят|двестипятьдесят)'
WORD_PATTERN = re.compile(r'(?<![а-яё])(?P<x>'+WORDNUM+r'(?:[ \t-]+'+WORDNUM+r'){0,4}(?:[ \t]+(?:тыс\w*|тыщ\w*|т|к|руб\w*|р\.?|₽))?(?:[ \t]*'+CURR+r')?)(?![а-яё])', re.I)
RANGE_PATTERN = re.compile(r'(?<!\d)(?P<low>\d+(?:[.,]\d+)?)[ \t]*[-–—][ \t]*(?P<upper>\d+(?:[.,]\d+)?)(?P<unit>[ \t]*(?:тыс\w*|тыщ\w*|к|т|млн\w*|руб\w*|р\.?|₽)?)(?!\d)', re.I)
WORD_SCALE_NUM_PATTERN = re.compile(r'(?<![а-яё])(?P<x>(?:миллион\w*|мильон\w*|милион\w*|лям\w*|тысяч\w*)[ \t]+\d+(?:[.,]\d+)?(?:[ \t]*(?:тыс\w*|тыщ\w*|т|к))?)(?![а-яё])', re.I)


def clean_text(s):
    return str(s).replace('\u00a0',' ').replace('\u2009',' ').replace('\u202f',' ')


def extract_candidates(messages):
    """Extract possible price spans from buyer messages only."""
    buyer_msgs = [m for m in messages if m.get('side') is False]
    all_buyer = '\n'.join(clean_text(m.get('text','')) for m in buyer_msgs)
    out=[]
    for mi,m in enumerate(buyer_msgs):
        txt=clean_text(m.get('text',''))
        spans={}
        for pat in NUM_PATTERNS:
            for mt in pat.finditer(txt):
                a,b=mt.span('x'); raw=txt[a:b].strip()
                if raw: spans[(a,b)]=raw
        for mt in WORD_PATTERN.finditer(txt):
            a,b=mt.span('x'); raw=txt[a:b].strip()
            if raw.lower() not in {'пол','тысяч','тысяча','тыщи','тыщ','миллион','миллиона','млн','сотен'} and raw:
                spans[(a,b)]=raw
        for mt in WORD_SCALE_NUM_PATTERN.finditer(txt):
            a,b=mt.span('x'); raw=txt[a:b].strip()
            if raw: spans[(a,b)]=raw
        for mt in RANGE_PATTERN.finditer(txt):
            a=mt.start('upper'); b=mt.end('unit'); raw=txt[a:b].strip()
            if raw: spans[(a,b)]=raw
        for (a,b),raw in sorted(spans.items()):
            out.append({'candidate':raw,'message':txt,'before':txt[max(0,a-100):a],
                        'after':txt[b:min(len(txt),b+100)],
                        'local':txt[max(0,a-120):min(len(txt),b+120)],
                        'msg_idx':mi,'msg_count':len(buyer_msgs),'char_pos':a,
                        'msg_len':len(txt),'buyer_text':all_buyer})
    return out

SMALL={
'ноль':0,'нуль':0,'один':1,'одна':1,'одно':1,'одну':1,'одного':1,'одной':1,'одним':1,
'две':2,'два':2,'двух':2,'три':3,'трех':3,'трёх':3,'тремя':3,'четыре':4,'четырех':4,'четырёх':4,
'пять':5,'пяти':5,'шесть':6,'шести':6,'семь':7,'семи':7,'восемь':8,'восьми':8,'девять':9,'девяти':9,
'десять':10,'десяти':10,'одиннадцать':11,'двенадцать':12,'тринадцать':13,'четырнадцать':14,'пятнадцать':15,
'шестнадцать':16,'семнадцать':17,'восемнадцать':18,'девятнадцать':19,'двадцать':20,'тридцать':30,'сорок':40,
'пятьдесят':50,'шестьдесят':60,'семьдесят':70,'восемьдесят':80,'девяносто':90,'сто':100,'двести':200,'триста':300,
'четыреста':400,'пятьсот':500,'шестьсот':600,'семьсот':700,'восемьсот':800,'девятьсот':900,
'пару':2,
}
SCALES={'тысяча':1000,'тысячи':1000,'тысяч':1000,'тысячу':1000,
        'миллион':1e6,'миллиона':1e6,'миллионов':1e6,'миллиар':1e9,
        'лям':1e6,'ляма':1e6,'лямов':1e6,'лимон':1e6,'мильон':1e6,
        'косарь':1000,'штука':1,'штук':1,'сотен':100,'сотня':100,'т':1000,'тыщ':1000}
SPECIAL={'косарь':1000,'тыщу':1000,'тыща':1000,'полтинник':50000,'полтинника':50000,
         'полтиннику':50000,'десятку':10000,'десятка':10000,'десяток':10000,
         'двадцатку':20000,'двадцатка':20000,'пятерку':5000,'пятёрку':5000,
         'единичку':1000,'единичка':1000,'полмиллиона':500000,'полляма':500000,
         'мильон':1000000,'милион':1000000}


def normalize_str(s):
    s=unicodedata.normalize('NFKC',str(s)).lower().replace('ё','е').replace('\x1d','').strip()
    s=re.sub(r'[!?.,:;]+$','',s)
    return re.sub(r'\s+',' ',s)


def parse_amount(s):
    """Approximate numeric amount; returns None when no reliable parse exists."""
    x=normalize_str(s).replace('\u00a0',' ')
    if not x: return None
    word_scale_num=re.search(r'(миллион\w*|мильон\w*|милион\w*|лям\w*)[ \t]+(\d+(?:[.,]\d+)?)(?:[ \t]*(тыс\w*|тыщ\w*|т|к))?',x)
    if word_scale_num:
        tail=float(word_scale_num.group(2).replace(',','.'))
        if word_scale_num.group(1).startswith('тысяч'):
            return tail*1000
        return 1e6 + tail*1000
    words0=re.findall(r'[а-яё]+',x)
    for w in words0:
        if w in SPECIAL: return float(SPECIAL[w])
    range_m=re.search(r'(\d+(?:[.,]\d+)?)\s*[-–—]\s*(\d+(?:[.,]\d+)?)',x)
    if range_m:
        val=float(range_m.group(2).replace(',','.'))
        if re.search(r'тыс|тыщ|тысяч|к(?=\s|$|[.,!?])|к$|(?<=\d)т(?:\b|$)|\bт\b',x): val *= 1e3
        elif re.search(r'млн|миллион|лям|лимон|мл$',x): val *= 1e6
        return val
    nums=re.findall(r'\d{1,3}(?:[ .\u00a0,]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?',x)
    if nums:
        vals=[]
        for token in nums:
            token=token.replace(' ','').replace('\u00a0','')
            if re.fullmatch(r'\d{1,3}(?:[.,]\d{3})+',token): vals.append(float(token.replace('.','').replace(',','')))
            else: vals.append(float(token.replace(',','.')))
        val=vals[0]
        if re.search(r'млрд|миллиард',x):
            val *= 1e9
        elif re.search(r'млн|миллион|мильон|милион|лям|лимон|мл$',x):
            val *= 1e6
            if len(vals)>1:
                val += vals[1] * (1e3 if re.search(r'тыс|тыщ|тысяч',x) else 1)
        elif re.search(r'тыс|тыщ|тысяч|к(?=\s|$|[.,!?])|к$|(?<=\d)т(?:\b|$)|\bт\b',x):
            val *= 1e3
        return val
    total=0.0; current=0.0; found=False
    for w in words0:
        if w in SMALL: current += SMALL[w]; found=True
        elif w in SCALES:
            total += (current if current else 1)*SCALES[w]; current=0; found=True
    if found: return total+current
    return None


def target_matches(candidate, target):
    c=normalize_str(candidate); t=normalize_str(target)
    if not c or not t: return False
    if c==t: return True
    cv=parse_amount(candidate); tv=parse_amount(target)
    if cv is not None and tv is not None:
        return abs(cv-tv) <= max(0.01, abs(tv)*1e-6)
    return False
