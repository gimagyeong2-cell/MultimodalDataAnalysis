from __future__ import annotations
import os
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import sys
sys.dont_write_bytecode = True
import base64, hashlib, html, importlib.util, io, json, random, re, statistics, zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
from tokenizers import Tokenizer

PROJECT = Path(r'.')
ROOT = PROJECT / 'N24News'
PREP = PROJECT / 'baseline/data'
OUT = Path(r'outputs/n24news_audit')
OUT.mkdir(parents=True, exist_ok=True)
TOK = Path(r'cache/huggingface/hub/models--FacebookAI--roberta-base/snapshots/e2da8e2f811d1448a5b465c236feacd80ffbac7b/tokenizer.json')
tokenizer = Tokenizer.from_file(str(TOK))
tokenizer.no_truncation()
tokenizer.no_padding()
sys.path.insert(0, str(PROJECT / 'baseline/model'))
spec = importlib.util.spec_from_file_location('existing_prepare', PROJECT / 'baseline/model/prepare_official.py')
existing = importlib.util.module_from_spec(spec)
spec.loader.exec_module(existing)

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def write(p, v):
    p.write_text(json.dumps(v, ensure_ascii=False, indent=2), encoding='utf-8')

def sha(v):
    return hashlib.sha256(v).hexdigest()

def body_hash(s):
    return sha(re.sub(r'\s+', ' ', s).strip().casefold().encode())

def percentile(values, q):
    a = sorted(values)
    if not a: return None
    z = (len(a)-1)*q
    i = int(z)
    return a[i] + (a[min(i+1,len(a)-1)]-a[i])*(z-i)

def length_summary(values):
    return {'n':len(values), 'min':min(values) if values else None,
            'p25':percentile(values,.25), 'median':percentile(values,.5),
            'p75':percentile(values,.75), 'p95':percentile(values,.95),
            'max':max(values) if values else None,
            'below':{str(l):sum(v<l for v in values) for l in [8,16,32,64,128,256,510]}}

prepared = {s:read(PREP/f'{s}.json') for s in ['train','val','test']}
old_report = read(PREP/'data_report.json')
selected_by_id = {r['article_id']: (s,r) for s,rows in prepared.items() for r in rows}
selected_image_ids = {r['image_id'] for rows in prepared.values() for r in rows}
source_checks = {}
source_class_counts = {}
source_records_selected = {}
source_identity = {s:{k:set() for k in ['article_id','article_url','body_hash','image_id']} for s in prepared}
source_lengths = {s:{'raw':[], 'cleaned':[]} for s in ['train','val']}
prefix_counts = {s:Counter() for s in ['train','val']}
image_refs = defaultdict(set)
detail_path = OUT/'article_audit.jsonl'
detail = detail_path.open('w', encoding='utf-8')
human_candidates = []

for split, suffix in [('train','train'),('val','dev'),('test','test')]:
    path = ROOT/'news'/f'nytimes_{suffix}.json'
    content = path.read_bytes()
    file_sha = sha(content)
    data = json.loads(content)
    del content
    source_class_counts[split] = dict(Counter(r.get('section','') for r in data))
    check = {'count':len(data), 'sha256':file_sha,
             'matches_existing_report':file_sha==old_report['source_file_sha256'][split],
             'empty_body':0,'empty_label':0,'missing_image_file':0,'missing_article_id':0,
             'duplicate_article_id_excess':0,'duplicate_body_excess':0}
    seen_id,seen_body=set(),set()
    for start in range(0,len(data),128):
        batch=data[start:start+128]
        if split != 'test':
            raw_texts=[r.get('article') if isinstance(r.get('article'),str) else '' for r in batch]
            cleaned=[existing.clean_body(r) for r in batch]
            raw_enc=tokenizer.encode_batch(raw_texts, add_special_tokens=False)
            changed=[j for j,(txt,act) in enumerate(cleaned) if txt!=raw_texts[j]]
            changed_enc=tokenizer.encode_batch([cleaned[j][0] for j in changed], add_special_tokens=False) if changed else []
            change_map=dict(zip(changed,changed_enc))
        for j,r in enumerate(batch):
            idx=start+j
            aid=str(r.get('article_id') or '')
            iid=str(r.get('image_id') or '')
            raw=r.get('article') if isinstance(r.get('article'),str) else ''
            bh=body_hash(raw) if raw.strip() else ''
            check['empty_body']+=not bool(raw.strip())
            check['empty_label']+=not bool(str(r.get('section') or '').strip())
            check['missing_article_id']+=not bool(aid)
            image=ROOT/'imgs'/f'{iid}.jpg'
            check['missing_image_file']+=not image.is_file()
            if aid:
                check['duplicate_article_id_excess']+=aid in seen_id
                seen_id.add(aid)
            if bh:
                check['duplicate_body_excess']+=bh in seen_body
                seen_body.add(bh)
            for k,v in [('article_id',aid),('article_url',str(r.get('article_url') or '')),('body_hash',bh),('image_id',iid)]:
                if v: source_identity[split][k].add(v)
            image_refs[iid].add(split)
            if aid in selected_by_id: source_records_selected[aid]=(split,idx,r)
            if split == 'test': continue
            clean,actions=cleaned[j]
            raw_n=len(raw_enc[j].ids)
            clean_encoding=change_map.get(j,raw_enc[j])
            clean_n=len(clean_encoding.ids)
            source_lengths[split]['raw'].append(raw_n)
            source_lengths[split]['cleaned'].append(clean_n)
            prefix_counts[split]['caption_articles']+=('leading_caption' in actions)
            prefix_counts[split]['headline_articles']+=('leading_headline' in actions)
            prefix_counts[split]['metadata_removed_articles']+=bool(actions)
            prefix_counts[split]['changed_articles']+=(clean!=raw.strip())
            prefix_counts[split]['empty_after_cleaning']+=not bool(clean)
            row={'split':split,'source_index':idx,'article_id':aid,'image_id':iid,
                 'label':r.get('section'),'image_exists':image.is_file(),
                 'raw_body_tokens':raw_n,'cleaned_body_tokens':clean_n,
                 'removed_tokens':raw_n-clean_n,
                 'removed_fraction':(raw_n-clean_n)/raw_n if raw_n else None,
                 'cleaning_actions':actions}
            detail.write(json.dumps(row,ensure_ascii=False)+'\n')
            if split=='train':
                # Deterministic reservoir independent of model predictions.
                rank=sha(('human-review-42:'+aid+':'+str(idx)).encode())
                if len(human_candidates)<150 or rank<human_candidates[-1]['rank']:
                    card={**row,'rank':rank,'headline':r.get('headline',''),
                          'caption':r.get('caption',''),'original_prefix':raw[:900],
                          'cleaned_prefix':clean[:900],
                          'original_32_tokens':tokenizer.decode(raw_enc[j].ids[:32],skip_special_tokens=False),
                          'cleaned_32_tokens':tokenizer.decode(clean_encoding.ids[:32],skip_special_tokens=False),
                          'human_cleaning_judgment':None,'human_image_relation_judgment':None,'human_notes':''}
                    human_candidates.append(card)
                    human_candidates.sort(key=lambda x:x['rank'])
                    human_candidates=human_candidates[:150]
                if actions:
                    # Separate random-priority reservoir for 20 changed examples.
                    card={**row,'rank':rank,'headline':r.get('headline',''),'caption':r.get('caption',''),
                          'original_prefix':raw[:900],'cleaned_prefix':clean[:900],
                          'original_32_tokens':tokenizer.decode(raw_enc[j].ids[:32],skip_special_tokens=False),
                          'cleaned_32_tokens':tokenizer.decode(clean_encoding.ids[:32],skip_special_tokens=False),
                          'human_cleaning_judgment':None,'human_image_relation_judgment':None,'human_notes':''}
                    if 'changed_pool' not in globals(): changed_pool=[]
                    changed_pool.append(card)
                    changed_pool.sort(key=lambda x:x['rank'])
                    changed_pool=changed_pool[:60]
        if (start//128)%64==0: print(f'TEXT {split} {min(start+128,len(data))}/{len(data)}',flush=True)
    source_checks[split]=check
    print('SOURCE_DONE',split,json.dumps(check),flush=True)
    del data
detail.close()
assert all(c['matches_existing_report'] for c in source_checks.values()), 'Source version differs from the preparation report.'

source_overlap={}
for a,b in [('train','val'),('train','test'),('val','test')]:
    source_overlap[a+'__'+b]={k:len(source_identity[a][k]&source_identity[b][k]) for k in source_identity[a]}

def inspect_image(iid):
    p=ROOT/'imgs'/f'{iid}.jpg'
    if not p.is_file(): return iid,{'status':'missing'}
    try:
        content=p.read_bytes()
        with Image.open(io.BytesIO(content)) as im:
            fmt=im.format
            im.load()
            result={'status':'ok','width':im.width,'height':im.height,'format':fmt,
                    'bytes':len(content),'file_sha256':sha(content)}
            if iid in selected_image_ids:
                rgb=im.convert('RGB')
                result['pixel_sha256']=sha(str(rgb.size).encode()+rgb.tobytes())
        return iid,result
    except Exception as e:
        return iid,{'status':'decode_error','error_type':type(e).__name__,'message':str(e)[:200]}

# Source train/dev are fully decoded; selected test images receive integrity checks only.
image_ids=sorted(i for i,splits in image_refs.items() if {'train','val'}&splits or i in selected_image_ids)
image_results={}
with ThreadPoolExecutor(max_workers=4) as pool:
    for n,(iid,result) in enumerate(pool.map(inspect_image,image_ids),1):
        image_results[iid]=result
        if n%5000==0: print(f'IMAGES {n}/{len(image_ids)}',flush=True)
write(OUT/'image_audit.json',image_results)

image_summary={}
for s in ['train','val']:
    ids=[i for i,refs in image_refs.items() if s in refs]
    vals=[image_results[i] for i in ids]
    image_summary[s]={'unique_images':len(ids),'statuses':dict(Counter(v['status'] for v in vals)),
                      'width':length_summary([v['width'] for v in vals if v['status']=='ok']),
                      'height':length_summary([v['height'] for v in vals if v['status']=='ok'])}

selected_checks={}
selected_lengths={}
repaired=OUT/'prepared_n24news_3000_paths_fixed'
repaired.mkdir(exist_ok=True)
all_selected_sets={s:{k:set() for k in ['article_id','article_url','body_hash','image_id','image_file_hash','image_hash']} for s in prepared}
for s,rows in prepared.items():
    check={'count':len(rows),'missing_stored_image_path':0,'missing_current_image_path':0,
           'decode_error':0,'image_file_hash_mismatch':0,'pixel_hash_mismatch':0,
           'body_hash_mismatch':0,'source_body_or_label_mismatch':0,'source_index_or_split_mismatch':0,
           'cleaning_action_counts':dict(Counter(a for r in rows for a in r.get('cleaning_actions',[])))}
    fixed=[]
    if s!='test': enc=tokenizer.encode_batch([r['body'] for r in rows],add_special_tokens=False)
    for idx,r in enumerate(rows):
        p=ROOT/'imgs'/f"{r['image_id']}.jpg"
        check['missing_stored_image_path']+=not Path(r['image']).is_file()
        check['missing_current_image_path']+=not p.is_file()
        result=image_results[r['image_id']]
        check['decode_error']+=result['status']!='ok'
        if result['status']=='ok':
            check['image_file_hash_mismatch']+=result['file_sha256']!=r['image_file_hash']
            check['pixel_hash_mismatch']+=result.get('pixel_sha256')!=r['image_hash']
        check['body_hash_mismatch']+=body_hash(r['body'])!=r['body_hash']
        src_split,src_index,src=source_records_selected[r['article_id']]
        check['source_index_or_split_mismatch']+=(src_split!=s or src_index!=r['source_index'])
        check['source_body_or_label_mismatch']+=(existing.clean_body(src)[0]!=r['body'] or src['section']!=r['label'])
        for k in all_selected_sets[s]:
            if r.get(k): all_selected_sets[s][k].add(r[k])
        mapped={**r,'image':str(p)}
        assert all(mapped[k]==r[k] for k in r if k!='image')
        fixed.append(mapped)
    if any(check[k] for k in ['missing_current_image_path','decode_error','image_file_hash_mismatch','pixel_hash_mismatch','body_hash_mismatch','source_body_or_label_mismatch','source_index_or_split_mismatch']):
        raise RuntimeError('Selected manifest is inconsistent: '+json.dumps(check))
    write(repaired/f'{s}.json',fixed)
    selected_checks[s]=check
    if s!='test': selected_lengths[s]=length_summary([len(e.ids) for e in enc])

selected_overlap={}
for a,b in [('train','val'),('train','test'),('val','test')]:
    selected_overlap[a+'__'+b]={k:len(all_selected_sets[a][k]&all_selected_sets[b][k]) for k in all_selected_sets[a]}
assert all(v==0 for checks in selected_overlap.values() for v in checks.values())
repair_report={**old_report,'audit_path_repair':{'performed_on':'2026-11-14','old_source_root':old_report['source_root'],
               'current_source_root':str(ROOT),'changed_fields':['image'],
               'verified':selected_checks,'notes':'Only image paths changed. Article bodies, classes, IDs, order and splits are unchanged. No model scoring.'}}
write(repaired/'data_report.json',repair_report)
write(repaired/'selected_ids.json',read(PREP/'selected_ids.json'))

human=human_candidates[:30]
human_ids={r['article_id'] for r in human}
human += [r for r in changed_pool if r['article_id'] not in human_ids][:20]
assert len(human)==50
for idx,r in enumerate(human,1):
    r['review_no']=idx
    r['selection_group']='random_train_30' if idx<=30 else 'changed_train_20'
    r.pop('rank',None)
write(OUT/'human_review_50.json',human)

cards=[]
for r in human:
    image_path=ROOT/'imgs'/f"{r['image_id']}.jpg"
    src=''
    try:
        with Image.open(image_path) as im:
            im=im.convert('RGB');im.thumbnail((480,320))
            buffer=io.BytesIO();im.save(buffer,format='JPEG',quality=75)
            src='data:image/jpeg;base64,'+base64.b64encode(buffer.getvalue()).decode()
    except Exception: pass
    e=lambda k:html.escape(str(r.get(k,'')))
    cards.append(f'''<article><h2>{r['review_no']:02d}. {e('label')} / {e('headline')}</h2>
    <p class="meta">{e('article_id')} · {e('selection_group')} · 정제: {e('cleaning_actions')} · 토큰 {r['raw_body_tokens']} → {r['cleaned_body_tokens']}</p>
    <div class="grid"><div><img src="{src}" alt="기사 대표 사진"><h3>캡션</h3><p>{e('caption')}</p></div><div>
    <h3>정제 전 첫 32토큰</h3><pre>{e('original_32_tokens')}</pre><h3>정제 후 첫 32토큰</h3><pre>{e('cleaned_32_tokens')}</pre>
    <h3>정제 전 본문 앞부분</h3><pre>{e('original_prefix')}</pre><h3>정제 후 본문 앞부분</h3><pre>{e('cleaned_prefix')}</pre></div></div>
    <p class="check">사람 검수: 정제 적절 / 부적절 / 판단 어려움　　사진 관련 / 무관 / 판단 어려움<br>확인자·메모: ________________________________________</p></article>''')
review_html='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>N24News 사람 검수 50건</title>
<style>body{font-family:Malgun Gothic,Arial,sans-serif;background:#f3f5f8;color:#182230;max-width:1200px;margin:auto;padding:28px;line-height:1.65}h1{font-size:28px}h2{font-size:19px}h3{font-size:14px;margin-bottom:5px}article{background:white;padding:24px;margin:24px 0;border:1px solid #dce2ea;border-radius:12px;break-inside:avoid}.grid{display:grid;grid-template-columns:1fr 1.6fr;gap:24px}img{max-width:100%;height:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.6 Arial;background:#f4f6fa;padding:12px}.meta{font-size:12px;overflow-wrap:anywhere;color:#536174}.check{border-top:1px solid #ccd5df;padding-top:14px}@media(max-width:750px){.grid{grid-template-columns:1fr}}@media print{body{background:white;padding:0}article{border:1px solid #ccc;page-break-before:always}}</style>
<h1>N24News 사람 검수: 50건</h1><p>자동 규칙의 결과를 사람이 확인하는 자료입니다. <b>사람 검수는 아직 수행되지 않았습니다.</b> 학습 자료에서 고정 우선순위 표집한 30건과, 중복을 제외한 정제 발생 20건입니다. 사진·본문의 의미상 연결과 정제 적절성을 확인하세요. 이 문서 자체는 입력 내용을 저장하지 않습니다. 인쇄하거나 검수 JSON에 기록하세요.</p>'''+''.join(cards)+'</html>'
(OUT/'human_review_50.html').write_text(review_html,encoding='utf-8')

stats={'audited_on':'2026-11-14','source_root':str(ROOT),'prepared_root':str(PREP),
       'source_counts_and_quality':source_checks,'source_class_counts':source_class_counts,
       'source_split_overlap':source_overlap,'source_token_lengths':{s:{k:length_summary(v) for k,v in d.items()} for s,d in source_lengths.items()},
       'source_prefix_cleaning':{s:dict(c) for s,c in prefix_counts.items()},
       'image_integrity_scope':{'source_train_and_dev':'all referenced images fully decoded','source_test':'file existence only; selected 500 fully decoded; no content analysis/model scoring',
                                'decoded_unique_images':len(image_results)},
       'image_summary':image_summary,'selected_checks':selected_checks,'selected_split_overlap':selected_overlap,
       'selected_token_lengths':selected_lengths,'selected_class_counts':{s:dict(Counter(r['label'] for r in rows)) for s,rows in prepared.items()},
       'human_review':{'count':50,'completed':0,'selection':'30 random-priority train +20 changed train excluding overlapping IDs; seed tag 42'},
       'limitations':['No model training or scoring','No human semantic verification yet','Metadata prefix rules are existing rules, not proof that all contamination is detected','Near-duplicates and recompressed image duplicates in full source are not comprehensively checked','Audit uses existing selected splits; does not enlarge training/validation sets']}
write(OUT/'audit_summary.json',stats)
print('AUDIT_COMPLETE',json.dumps({'source':source_checks,'selected':selected_checks,'prefix':stats['source_prefix_cleaning'],'image_summary':image_summary,'source_overlap':source_overlap},ensure_ascii=False),flush=True)

lines=['# N24News 데이터·전처리 점검 결과','', '점검일: 2026-11-14. 원본은 수정하지 않았고 모델 학습·성능 평가는 실행하지 않았습니다.','',
       '## 먼저 전달할 결론','',
       '- 제공 폴더의 원본은 CSV가 아니라 JSON입니다. 기사 본문 필드는 `article`, 주제는 `section`, 이미지 연결은 `image_id`입니다.',
       '- 실제 기존 실험용 자료는 형제 폴더 `baseline/data`의 3,000개입니다. 이 자료는 이미 캡션·제목 정제와 중복 제외를 거쳤습니다.',
       '- 원본 배포본 61,235개와 별도 메타데이터 61,218개를 구분해야 합니다. 두 숫자를 섞어 쓰지 마세요.',
       '- 기존 3,000개 manifest의 저장 이미지 경로는 모두 예전 폴더를 가리킵니다. 현재 위치에는 모두 존재하며 파일·픽셀 해시를 기존 기록과 대조했습니다.',
       '- 경로만 교정한 복사본을 제공합니다. 본문·주제·ID·순서·분할은 바꾸지 않았습니다.',
       '- 자동 점검과 사람이 사진·본문을 읽는 검수는 다릅니다. 사람 검수는 아직 0/50건입니다.','',
       '## 1. 데이터 규모','', '| 구분 | 학습 | 검증 | 최종 평가 | 합계 |','|---|---:|---:|---:|---:|',
       '| 원본 분할 | 48,988 | 6,123 | 6,124 | 61,235 |','| 기존 실험용 | 2,000 | 500 | 500 | 3,000 |','',
       '원본 train/dev/test JSON의 SHA256은 기존 데이터 준비 보고서의 해시와 모두 일치합니다. 아래의 과거 제외 집계는 일치하는 원본에 대해 기존 보고서가 기록한 결과이며, 이미지 파일 중복 그룹 전체를 이번에 다시 산출한 값은 아닙니다.','',
       '| 주제 | 원본 학습 | 원본 검증 | 기존 학습 | 기존 검증 | 기존 최종 평가 |','|---|---:|---:|---:|---:|---:|']
for label in sorted(source_class_counts['train']):
    lines.append(f"| {label} | {source_class_counts['train'][label]:,} | {source_class_counts['val'][label]:,} | {stats['selected_class_counts']['train'][label]} | {stats['selected_class_counts']['val'][label]} | {stats['selected_class_counts']['test'][label]} |")
lines += ['', '**검증 표본의 한계:** 기존 검증에서 Well 5개, Education 6개, Your Money 9개, Global Business 10개입니다. 주제별 F1과 기여도는 소수 예측 변화에 민감할 수 있습니다. 원본 검증 Well은 72개이며, 기존 정제·중복 제외 후 후보는 66개입니다. 검증 전체를 2,400개로 단순 비례 표집해도 모든 주제가 50개 이상이 되는 것은 아닙니다.','',
          '## 2. 이미지·결측·중복','', '| 구분 | 원본 빈 본문 | 원본 이미지 파일 누락 | 디코딩 실패(고유 이미지) |','|---|---:|---:|---:|']
for s,label in [('train','학습'),('val','검증')]:
    lines.append(f"| {label} | {source_checks[s]['empty_body']} | {source_checks[s]['missing_image_file']} | {image_summary[s]['statuses'].get('decode_error',0)} |")
lines += ['', '원본 학습·검증이 참조하는 모든 이미지를 끝까지 디코딩했습니다. 기존 실험용 train/val/test 3,000개도 모두 디코딩했고, 저장된 파일 SHA256·RGB 픽셀 해시와 모두 일치했습니다. 최종 평가는 무결성 확인만 했으며 예측·성능·사례 선택에 사용하지 않았습니다.','',
          '| 기존 실험용 분할 | 예전 경로에서 안 열림 | 현재 폴더에서 누락 | 해시 불일치 |','|---|---:|---:|---:|']
for s,label in [('train','학습'),('val','검증'),('test','최종 평가')]:
    c=selected_checks[s]
    lines.append(f"| {label} | {c['missing_stored_image_path']} | {c['missing_current_image_path']} | {c['image_file_hash_mismatch']+c['pixel_hash_mismatch']} |")
lines += ['', '사진 누락률은 실제 파일을 현재 경로에서 찾은 결과로 계산해야 합니다. 오래된 경로 3,000개 실패를 사진 누락 100%로 보고하면 안 됩니다.','',
          '원본 분할 사이의 중복된 값 수(동일 ID/본문/사진 ID별 집계이며, 기사 수를 더한 값이 아닙니다):','',
          '| 분할 쌍 | 기사 ID | URL | 공백·대소문자 정규화 본문 해시 | 이미지 ID |','|---|---:|---:|---:|---:|']
for pair,counts in source_overlap.items():
    lines.append(f"| {pair} | {counts['article_id']} | {counts['article_url']} | {counts['body_hash']} | {counts['image_id']} |")
lines += ['', '기존 실험용 3,000개에서는 분할 사이 ID·URL·본문 해시·이미지 ID·파일 해시·픽셀 해시의 중복된 값이 모두 0개임을 이번 점검에서 재확인했습니다. 재압축·부분 편집된 유사 사진이나 의미가 비슷한 기사의 중복까지 없다는 뜻은 아닙니다.','',
          '## 3. 본문 앞 캡션·제목 정제','',
          '기존 prepare_official.py의 clean_body 규칙을 그대로 사용해 진단했습니다. HTML 엔티티를 복원하고 바깥 공백을 정리합니다. 본문 맨 앞이 알려진 캡션/제목 전체와 일치하고 4단어 이상일 때만 제거합니다. 악센트·따옴표 차이를 허용하며 최대 6번 반복합니다. 캡션 바로 뒤의 Credit... 행은 제한적으로 제거합니다. 본문 중간에 있는 표현을 일괄 삭제하지 않습니다.','',
          '| 원본 분할 | 캡션 제거 발생 기사 | 제목 제거 발생 기사 | 둘 중 하나 이상 |','|---|---:|---:|---:|']
for s,label in [('train','학습'),('val','검증')]:
    c=prefix_counts[s]
    lines.append(f"| {label} | {c['caption_articles']} | {c['headline_articles']} | {c['metadata_removed_articles']} |")
lines += ['', '캡션·제목 두 조건이 모두 발생한 기사가 있으므로 각 열을 더하면 안 됩니다. 위 숫자는 기사 수이고, 기존 보고서의 leading_caption/headline은 규칙 실행 횟수이므로 다를 수 있습니다. 자동으로 매칭된 후보가 모두 올바른 삭제인지는 사람 검수가 필요합니다.','',
          '## 4. 본문 토큰 길이','',
          '기존 실험과 같은 FacebookAI/roberta-base 토크나이저(리비전 e2da8e2f811d1448a5b465c236feacd80ffbac7b)의 로컬 캐시를 사용했습니다. 자르지 않은 본문을 세었으며 특수 토큰은 제외합니다. 단어 수나 문자 수가 아닙니다.','',
          '| 자료 | 최소 | 중앙값 | 95백분위 | 최대 |','|---|---:|---:|---:|---:|']
for s,label in [('train','원본 학습'),('val','원본 검증')]:
    for mode,title in [('raw','정제 전'),('cleaned','정제 후')]:
        c=stats['source_token_lengths'][s][mode]
        lines.append(f"| {label} {title} | {c['min']:,} | {c['median']:,.1f} | {c['p95']:,.1f} | {c['max']:,} |")
for s,label in [('train','기존 실험용 학습'),('val','기존 실험용 검증')]:
    c=selected_lengths[s]
    lines.append(f"| {label} (이미 정제됨) | {c['min']:,} | {c['median']:,.1f} | {c['p95']:,.1f} | {c['max']:,} |")
lines += ['', '| 기존 실험용 자료 | 32토큰 미만 | 128토큰 미만 | 510토큰 미만 |','|---|---:|---:|---:|']
for s,label in [('train','학습'),('val','검증')]:
    c=selected_lengths[s]
    lines.append(f"| {label} | {c['below']['32']}/{c['n']} | {c['below']['128']}/{c['n']} | {c['below']['510']}/{c['n']} |")
lines += ['', '짧은 기사가 있으면 510토큰 조건에서도 실제로는 510토큰을 채우지 못합니다. 비교 기사 집합은 같게 유지하고 길이 미달 비율을 보고하세요.','',
          '## 5. 사용자가 마무리할 일','',
          '1. human_review_50.html을 브라우저에서 열고 50건의 사진과 정제 전후 본문을 직접 대조합니다. 30건은 학습 자료의 무작위 우선순위 표집, 20건은 정제가 발생한 기사 중 추가 표집입니다. 두 집합은 중복되지 않습니다.',
          '2. human_review_50.json의 human_cleaning_judgment, human_image_relation_judgment, human_notes에 판단과 확인자·날짜를 기록합니다. 정제 발생 표본을 의도적으로 추가했으므로 50건 전체 비율을 원본 전체의 오류율로 해석하지 마세요.',
          '3. 잘못 지운 문장이나 남아 있는 캡션이 발견되면 기사 ID와 이유를 팀원에게 공유합니다. 규칙 변경은 모든 길이에 똑같이 적용해야 합니다.',
          '4. 팀원에게 기존 실험용과 확대 실험용 중 어떤 목록을 사용할지 확인합니다. 이 점검은 새로운 8,000/2,400 분할을 만들거나 기존 500개 평가 세트를 확대하지 않았습니다.',
          '5. 기존 실험용을 그대로 실행할 경우 prepared_n24news_3000_paths_fixed 복사본을 --data-dir로 지정합니다. 기존 모델의 특징 캐시는 본문·이미지가 같으므로 내용상 동일하지만 경로 설정은 실행 전에 확인하세요.',
          '6. 슬라이드에는 클래스별 개수, 현재 경로 기준 사진 누락률, 정제 전후 예시 2개를 넣습니다. 사람이 완료하지 않은 검수를 완료했다고 쓰지 마세요.','',
          '## 파일 안내','',
          '- audit_summary.json: 집계 수치와 범위·한계',
          '- article_audit.jsonl: 원본 학습·검증 각 기사별 토큰 길이·정제 내역',
          '- image_audit.json: 점검한 이미지별 디코딩 상태·크기·파일 해시',
          '- human_review_50.html / human_review_50.json: 사람 검수용 자료, 아직 미완료',
          '- prepared_n24news_3000_paths_fixed/: 이미지 경로만 교정한 기존 실험용 복사본','',
          '## 재현·출처','',f'- 원본 기사 폴더: {ROOT / "news"}',f'- 원본 사진 폴더: {ROOT / "imgs"}',f'- 기존 실험용 자료: {PREP}',f'- 적용한 기존 정제 함수: {PROJECT / "baseline/model/prepare_official.py"}',
          '- 기존 준비 보고서와 원본 분할 파일 해시가 동일함을 확인했습니다. 이후 파일이 바뀌면 이 점검 결과를 그대로 재사용하지 마세요.']
(OUT/'데이터점검결과.md').write_text('\n'.join(lines),encoding='utf-8')
(repaired/'README.md').write_text('기존 3,000개 실험용 자료의 이미지 경로만 현재 N24News/imgs 위치로 수정한 복사본입니다. 본문·주제·ID·순서·분할은 그대로입니다. 원본 파일은 수정하지 않았습니다. 이미지 파일/픽셀 해시, 본문 해시, 원본 정제 결과 일치를 확인했습니다. 기존 baseline.py 실행 시 --data-dir에 이 폴더를 지정하세요. 이미지 원본은 포함하지 않습니다. 다른 컴퓨터로 옮기면 다시 경로를 맞춰야 합니다. 최종 평가는 무결성 검사만 했습니다.\n',encoding='utf-8')
with zipfile.ZipFile(OUT/'경로교정_기존3000개.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in repaired.iterdir(): z.write(p,arcname='prepared_n24news_3000_paths_fixed/'+p.name)
print('DELIVERABLES_WRITTEN',str(OUT),flush=True)
