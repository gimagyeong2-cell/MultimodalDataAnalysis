import sys,os
sys.dont_write_bytecode=True
os.environ['TOKENIZERS_PARALLELISM']='true'
os.environ['RAYON_NUM_THREADS']='4'
import json,csv,re,html,unicodedata,random,hashlib,zipfile,statistics
from pathlib import Path
from collections import Counter,defaultdict
from tokenizers import Tokenizer
P=Path(r'.')
A=Path('outputs/n24news_audit')
O=Path('outputs/n24news_final');O.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(P/'baseline/model'))
from prepare_official import clean_body
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
def write(name,d): (O/name).write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
def table(name,rows,fields=None):
 rows=list(rows)
 with (O/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
def norm(s):
 s=html.unescape(re.sub(r'<[^>]+>',' ',s or ''))
 s=''.join(c for c in unicodedata.normalize('NFKD',s) if not unicodedata.combining(c))
 s=s.translate(str.maketrans({'“':'"','”':'"','‘':"'",'’':"'"}))
 return re.sub(r'\s+',' ',s).strip().casefold()
def first(s):
 s=html.unescape(re.sub(r'<[^>]+>',' ',s or '')).strip()
 return re.split(r'(?<=[.!?])\s+(?=[\"\u201c\u2018\x27]*[A-Z0-9])',s,maxsplit=1)[0]
def overlap(body,cap):
 b,c=norm(first(body)),norm(first(cap))
 return bool(b and c and b==c and len(re.findall(r'\w+',c))>=4)
tok=Tokenizer.from_file(r'cache/huggingface/hub/models--FacebookAI--roberta-base/snapshots/e2da8e2f811d1448a5b465c236feacd80ffbac7b/tokenizer.json');tok.no_truncation();tok.no_padding()
metrics={}
with (A/'article_audit.jsonl').open(encoding='utf-8') as f:
 for line in f:
  d=json.loads(line);metrics[(d['split'],d['source_index'])]=d
exclusions={(d['split'],d['source_index']):d['reason'] for d in read(P/'baseline/data/exclusions.json')}
old={s:read(P/'baseline/data'/f'{s}.json') for s in ['train','val','test']}
oldids={s:{r['article_id'] for r in rows} for s,rows in old.items()}
reviews=read(A/'human_review_50.json')[:30]
notes={2:'캡션 필드에 HTML p 태그 있음. 본문에는 공연 안내와 연락처가 포함되며 기사 내용으로 유지.',8:'본문 전체가 Who is the Versace Woman? 한 문장 조각. 사진·제목은 패션 행사와 관련되나 본문 맥락 부족. 512토큰 필터로 제외.',13:'본문이 In Healing Wars로 시작해 앞 문맥이 생략되었을 가능성. 원문을 복원하지 않고 한계로 기록.',14:'인용문으로 시작. 앞 문맥 누락 가능성을 기록하되 자동 삭제하지 않음.',15:'도서 비평 문맥으로 시작하며 사진은 작가 초상. 제목·캡션 기준 관련.',22:'맨 앞 알려진 사진 캡션 제거 후 Broadway may be dark...로 시작. 삭제 범위 적절.',23:'연구 결과 설명의 인용문부터 시작. 기사 앞 문맥 누락 가능성 기록.',25:'맨 앞 반복 제목만 제거되어 LONDON 본문 유지. 삭제 범위 적절.',26:'스포일러 안내는 비평 내용의 일부로 유지.'}
for r in reviews:
 r['reviewer']='Codex AI';r['review_scope']='대표 사진 + 제목·캡션 + 본문 앞 900자 및 정제 전후 비교'
 r['ai_image_relation']='판단 유보(본문 조각)' if r['review_no']==8 else '주제/캡션 수준에서 관련'
 r['ai_cleaning_assessment']='변경 적절' if r['cleaning_actions'] else '앞부분에 추가 삭제 근거 없음'
 r['ai_notes']=notes.get(r['review_no'],'사진과 기사 주제·캡션이 부합. 검토한 본문 앞부분에서 명백한 광고·기자명·사진 출처 잔존을 확인하지 못함.')
 r['human_cleaning_judgment']=None
write('AI검수_30건.json',reviews)
table('AI검수_30건.csv',[{k:r[k] for k in ['review_no','article_id','label','headline','reviewer','review_scope','ai_image_relation','ai_cleaning_assessment','ai_notes']} for r in reviews])
stages=[];counts=[];ratios=[];pools={};all_selected=[];removed=[];lengths={}
for split,suffix in [('train','train'),('val','dev'),('test','test')]:
 data=read(P/'N24News/news'/f'nytimes_{suffix}.json')
 clean=[clean_body(r) for r in data]
 if split=='test':
  rawlens=[];clens=[]
  for start in range(0,len(data),256):
   raw=[r.get('article') if isinstance(r.get('article'),str) else '' for r in data[start:start+256]]
   enc=tok.encode_batch(raw,add_special_tokens=False)
   rawlens.extend(len(e.ids) for e in enc)
   clens.extend(len(e.ids) for e in tok.encode_batch([c[0] for c in clean[start:start+256]],add_special_tokens=False))
   if start%2048==0:print('TEST integrity/length only',start,flush=True)
 else:
  rawlens=[metrics[(split,i)]['raw_body_tokens'] for i in range(len(data))]
  clens=[metrics[(split,i)]['cleaned_body_tokens'] for i in range(len(data))]
 stages.append({'split':split,'stage':'原本','remaining':len(data),'removed_this_stage':0})
 active=list(range(len(data)))
 def filt(stage,pred):
  global active
  keep=[]
  for i in active:
   if pred(i):keep.append(i)
   else:removed.append({'split':split,'source_index':i,'article_id':data[i]['article_id'],'reason':stage})
  stages.append({'split':split,'stage':stage,'remaining':len(keep),'removed_this_stage':len(active)-len(keep)})
  active=keep
 filt('missing_body_label_or_empty_after_cleaning',lambda i:bool(clean[i][0]) and bool(data[i].get('section')))
 filt('invalid_image',lambda i:(P/'N24News/imgs'/f"{data[i]['image_id']}.jpg").is_file())
 filt('cleaned_tokens_below_512',lambda i:clens[i]>=512)
 filt('existing_global_duplicate_policy',lambda i:(split,i) not in exclusions)
 # All source image hashes/decoding checked in previous audit; test files selected below decoded again.
 if split!='test':
  denominator=[i for i,r in enumerate(data) if str(r.get('article') or '').strip() and str(r.get('caption') or '').strip()]
  ratios.append({'split':split,'denominator':len(denominator),'before_matches':sum(overlap(data[i]['article'],data[i]['caption']) for i in denominator),'after_matches':sum(overlap(clean[i][0],data[i]['caption']) for i in denominator)})
 lengths[split]={'all_n':len(data),'raw_median':statistics.median(rawlens),'clean_median':statistics.median(clens),'mean_removed_fraction':statistics.mean((a-b)/a for a,b in zip(rawlens,clens) if a),'eligible_n':len(active)}
 pool=defaultdict(list)
 for i in active:
  r=data[i];pool[r['section']].append({'article_id':r['article_id'],'label':r['section'],'split':split,'source_index':i,'headline':r['headline'],'caption':r['caption'],'body_raw':r['article'],'body_clean':clean[i][0],'image_id':r['image_id'],'image_path':'imgs/'+r['image_id']+'.jpg','tokens_raw':rawlens[i],'tokens_clean':clens[i],'cleaning_actions':'|'.join(clean[i][1])})
 rng=random.Random(42)
 selected=[]
 for label,rows in sorted(pool.items()):
  rng.shuffle(rows)
  rows.sort(key=lambda r:r['article_id'] not in oldids[split])
  target=300 if split=='train' else 100
  chosen=rows[:target];selected.extend(chosen)
  counts.append({'label':label,'split':split,'target':target,'available':len(rows),'selected':len(chosen),'shortfall':max(0,target-len(chosen)),'legacy_selected_retained':sum(r['article_id'] in oldids[split] for r in chosen)})
 selected.sort(key=lambda r:r['article_id'])
 pools[split]=selected;all_selected.extend(selected)
 print('SPLIT',split,'selected',len(selected),'eligible',len(active),flush=True)
 del data,clean,pool

from PIL import Image
imagecache=read(A/'image_audit.json');pixsets={s:set() for s in pools}
for s,rows in pools.items():
 for r in rows:
  p=P/'N24News'/r['image_path']
  if r['image_id'] in imagecache:
   assert imagecache[r['image_id']]['status']=='ok'
  else:
   with Image.open(p) as im:im.load()
  with Image.open(p) as im:
   im=im.convert('RGB');h=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
  pixsets[s].add(h)
for a,b in [('train','val'),('train','test'),('val','test')]:
 assert not ({r['article_id'] for r in pools[a]}&{r['article_id'] for r in pools[b]})
 assert not (pixsets[a]&pixsets[b]),'Pixel duplicate across splits'
 assert not ({norm(r['body_clean']) for r in pools[a]}&{norm(r['body_clean']) for r in pools[b]})
assert not (oldids['test']&{r['article_id'] for r in pools['train']+pools['val']})
table('split.csv',all_selected)
for s,rows in pools.items():
 table(s+'.csv',rows)
 write(s+'.json',rows)
table('stage_counts.csv',stages);table('class_counts.csv',counts);table('exclusions.csv',removed)
for d in ratios:
 d['before_percent']=100*d['before_matches']/d['denominator'];d['after_percent']=100*d['after_matches']/d['denominator']
table('caption_overlap.csv',ratios)
write('length_summary.json',lengths)
# Retain original 500 evaluation rows without filtering and without scoring.
write('legacy_test500_protected.json',old['test'])
write('verification.json',{'source_splits_preserved':True,'seed':42,'minimum_cleaned_body_tokens':512,'selected_counts':{s:len(r) for s,r in pools.items()},'article_body_and_pixel_cross_split_overlap':0,'protected_legacy_test_in_train_or_val':0,'legacy_test500_archived_unchanged':True,'model_scoring_performed':False,'human_review_completed':0,'ai_prefix_and_photo_reviews_completed':30,'shortfalls':[r for r in counts if r['shortfall']]})
rules='''# 정제 규칙 v1 및 사용 안내

원본은 보존하고 body_raw/body_clean을 함께 제공합니다. 기존 prepare_official.py의 규칙을 재사용했습니다. HTML 엔티티 복원, 바깥 공백 제거, 맨 앞 알려진 캡션/제목 전체가 4단어 이상이고 일치할 때만 제거(악센트·따옴표 차이 허용, 최대 6회), 제거한 캡션 직후 Credit... 행의 제한적 제거입니다. 본문에 등장하는 인물명, 장소·기자처럼 보이는 이름, 공연 연락처, 스포일러 안내는 근거 없이 삭제하지 않았습니다. 캡션 필드의 HTML은 겹침 비교에서만 제거합니다. 모든 HTML·광고·기자명 잔존을 제거했다고 보장하지 않습니다.

첫 문장 지표: HTML 표시 제거 및 엔티티 복원 후 .!? 뒤 공백과 대문자/숫자로 시작하는 다음 구절에서 문장 경계를 나눕니다. Unicode 악센트·따옴표·공백·대소문자 정규화 후 본문 첫 문장과 캡션 첫 문장의 완전 일치를 셉니다. 캡션 첫 문장 4단어 미만은 일치 판정에서 제외합니다. 분모는 정제 전 본문과 캡션이 모두 비어 있지 않은 기사이며 정제 전후 동일하게 유지합니다. 영문 약어·인용부호에서 문장 분리가 틀릴 수 있으며 부분 겹침과 의미적 동일성은 측정하지 않습니다. 평가 자료의 겹침 분석은 수행하지 않았습니다.

원본 train/dev/test 분할을 유지하고 dev를 val로 표시했습니다. 기존 전역 중복 제외 목록을 재사용했습니다(원본 파일 해시가 이전 점검과 같음을 확인). 주제별 300/100/100은 상한 목표이며 미달은 그대로 기록했습니다. 기존 실험용 기사 중 조건을 만족하는 기사를 먼저 포함하고 나머지를 seed 42로 선정했습니다. 기존 500개 평가는 별도 보존하며 새 필터 평가와 구별합니다. 이것은 원본 클래스 비율을 재현하는 비례 표집이 아닌 주제별 동일 상한 표집입니다.

image_path는 제공된 N24News 폴더 기준 상대 경로입니다. 실행 환경에서 DATA_ROOT / image_path로 연결하세요. 기사 파일에는 본문이 포함되지만 전체 이미지 파일은 포함하지 않습니다. 기존 baseline.py의 manifest 스키마와 다르므로 이 CSV/JSON을 기존 baseline.py에 그대로 넣으면 안 됩니다. 특징 추출 담당자는 body_clean을 주 입력으로, body_raw를 캡션 제거 전 비교 입력으로 사용하세요. raw 조건은 캡션을 인위적으로 덧붙인 조건이 아닙니다. 512토큰 이상은 본문 길이 필터이고 실제 모델 입력 상한은 특수 토큰 포함 512(본문 최대 510)입니다.

AI가 검토한 것은 30건의 사진·제목·캡션과 본문 앞 900자입니다. 사람 검수나 기사 전문 정독 완료로 기재하지 마세요. AI검수_30건.csv에 예외와 한계를 기록했습니다. 평가 자료는 사전 고정된 무결성·길이·분할 작업에만 사용했으며 모델 학습·평가·사례 분석에는 사용하지 않았습니다.
'''
(O/'README_정제와사용방법.md').write_text(rules,encoding='utf-8')
lines=['# 보고서 3. 데이터 (제출 전 팀 확인용 초안)','','N24News의 기사 본문과 대표 이미지를 사용하였다. 로컬 본문 배포본은 61,235개(학습 48,988, 검증 6,123, 평가 6,124)이며, 별도 61,218개 메타데이터와 구분하였다. 데이터·이미지 출처와 사용 조건은 N24News 논문 및 배포 안내를 참조하며, 추가 재배포 허용을 가정하지 않는다.','','학습 자료 30건의 대표 사진, 제목·캡션, 본문 앞 900자와 정제 전후를 AI로 검토하였다. 사람 검수는 아직 수행되지 않았다. 본문 조각만 남은 기사와 중간 문맥에서 시작하는 사례를 발견했으며, 전자는 길이 필터로 제외되고 후자는 데이터 한계로 기록하였다.','','## 전처리와 필터','','알려진 캡션·제목의 본문 맨 앞 중복을 조건부 제거하였다. 같은 규칙을 모든 입력 길이와 분할에 적용하였다. 본문 결측, 정상 이미지 여부, 정제 후 RoBERTa 본문 512토큰 이상, 기존 전역 중복 제외 정책의 순서로 후보를 제한하였다. 원문과 정제본을 함께 보존하였다. 따라서 연구 범위는 원래 512토큰 이상인 기사에서 제공하는 텍스트 길이를 줄였을 때의 이미지 기여도이며 짧은 원문 전체로 일반화하지 않는다.','','| 분할 | 단계 | 남은 수 | 제외 수 |','|---|---|---:|---:|']
for r in stages:lines.append(f"| {r['split']} | {r['stage']} | {r['remaining']:,} | {r['removed_this_stage']:,} |")
lines+=['','## 캡션 첫 문장 겹침','','동일 기사 집합에서 정규화 후 첫 문장 완전 일치율을 계산하였다. 짧은 캡션의 우연 일치를 줄이기 위해 캡션 첫 문장 4단어 이상을 일치 판정 조건으로 두었다. 문장 경계는 규칙 기반이며 부분 겹침이나 의미적 동일성을 측정하지 않는다.','','| 분할 | 분모 | 정제 전 | 정제 후 |','|---|---:|---:|---:|']
for r in ratios:lines.append(f"| {r['split']} | {r['denominator']} | {r['before_matches']} ({r['before_percent']:.2f}%) | {r['after_matches']} ({r['after_percent']:.2f}%) |")
lines+=['','## 표집과 분할','','원본 분할을 유지해 주제별 학습 300/검증 100/평가 100개를 상한으로 선정하였다. 가용 수가 부족한 주제는 복원 추출하지 않았다. 이는 원본 클래스 분포와 다른 표집이다. 기존 평가 500개는 별도 보존했으며 새 필터 평가 집합과 혼동하지 않는다. 신규 평가 자료에 대한 모델 성능은 측정하지 않았다.','','| 주제 | 학습 | 검증 | 평가 |','|---|---:|---:|---:|']
for label in sorted({r['label'] for r in counts}):
 lines.append('| '+label+' | '+' | '.join(str(next(r['selected'] for r in counts if r['split']==s and r['label']==label)) for s in ['train','val','test'])+' |')
lines+=['',f"최종 합계: {len(all_selected):,}개. 분할별: "+str({s:len(r) for s,r in pools.items()}), '','## 한계 및 검수','','파일 열림은 내용 관련성을 보장하지 않는다. 학습·검증의 이미지 열림 검사는 앞선 전체 점검을 재사용했으며, 최종 선정 이미지도 확인하였다. 자동 정제가 모든 광고·기자명을 찾아내는 것은 아니고 원문 수집 단계의 문맥 누락은 복구하지 않았다. 일부 사진의 NYTimes 로고·발행연도 오버레이는 그대로 유지하였다. 지표·표집 규칙은 README에 기록하였다. 사람이 최종 확인하기 전 AI 검수를 사람 검수로 보고하지 않는다.','','## AI Use','','Codex를 사진·본문 앞부분 검토, 정제 규칙 점검, 집계와 표집 코드 작성·실행 및 데이터 절 초안 작성에 사용하였다. 사용 요청은 “1~6까지 다 실행해줘” 및 앞선 대화의 데이터·전처리 점검 요구였다. 팀원은 제출 전에 코드와 선정 규칙을 확인하고 설명할 수 있어야 한다.','','## 부록: 정제 전후 사례']
examples=read(A/'human_review_50.json')
for r in [x for x in examples if x['cleaning_actions']][:3]:
 lines+=['',f"### {r['article_id']} ({r['label']})",'', '정제 전: '+r['original_prefix'][:450],'','정제 후: '+r['cleaned_prefix'][:450]]
(O/'보고서3_데이터와부록.md').write_text('\n'.join(lines),encoding='utf-8')
with zipfile.ZipFile(O/'하경_데이터전달자료.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in O.iterdir():
  if p.is_file() and p.suffix!='.zip':z.write(p,arcname='n24news_final/'+p.name)
print('FINISHED',len(all_selected),{s:len(r) for s,r in pools.items()},'shortfalls',[r for r in counts if r['shortfall']],flush=True)
