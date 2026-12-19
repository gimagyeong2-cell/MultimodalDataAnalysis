import base64, hashlib, html, io, json, zipfile
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from PIL import Image
from tokenizers import Tokenizer

ROOT=Path(r'.')
OUT=Path(r'outputs/n24news_audit')
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
stats=read(OUT/'audit_summary.json')
assert all(c['matches_existing_report'] for c in stats['source_counts_and_quality'].values())
assert sum(c['count'] for c in stats['source_counts_and_quality'].values())==61235

canonical=read(ROOT/'N24News/news/nytimes_dataset.json')
canonical_ids={r['image_id'] for r in canonical}
all_ids=set()
first=None
for suffix in ['train','dev','test']:
    rows=read(ROOT/'N24News/news'/f'nytimes_{suffix}.json')
    all_ids.update(r['image_id'] for r in rows)
    if suffix=='train': first=rows[0]
    del rows
stats['metadata_version_comparison']={'metadata_records':len(canonical),'metadata_unique_image_ids':len(canonical_ids),
 'split_unique_image_ids':len(all_ids),'only_in_split_files':len(all_ids-canonical_ids),'only_in_metadata':len(canonical_ids-all_ids)}

for split in ['train','val','test']:
    old=read(ROOT/'baseline/data'/f'{split}.json')
    new=read(OUT/'prepared_n24news_3000_paths_fixed'/f'{split}.json')
    assert len(old)==len(new)
    assert len({r['label'] for r in new})==24
    for a,b in zip(old,new):
        assert set(a)==set(b)
        assert all(a[k]==b[k] for k in a if k!='image')
        assert Path(b['image']).is_file()

detail_count=0
class_counts=Counter()
source0=None
with (OUT/'article_audit.jsonl').open(encoding='utf-8') as f:
    for line in f:
        r=json.loads(line);detail_count+=1
        class_counts[(r['split'],r['label'])]+=1
        if r['split']=='train' and r['source_index']==0: source0=r
assert detail_count==48988+6123
for split in ['train','val']:
    assert {k[1]:v for k,v in class_counts.items() if k[0]==split}==stats['source_class_counts'][split]
assert source0['raw_body_tokens']==1590
assert source0['cleaned_body_tokens']==1562

cards=read(OUT/'human_review_50.json')
assert len(cards)==50
assert len({r['article_id'] for r in cards})==50
assert all(r['split']=='train' and r['human_cleaning_judgment'] is None for r in cards)
assert sum(r['selection_group']=='random_train_30' for r in cards)==30
assert sum(r['selection_group']=='changed_train_20' for r in cards)==20
assert all(r['cleaning_actions'] for r in cards[30:])

class Inspect(HTMLParser):
    def __init__(self): super().__init__();self.images=[];self.articles=0
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag=='article':self.articles+=1
        if tag=='img':self.images.append(a['src'])
parser=Inspect();parser.feed((OUT/'human_review_50.html').read_text(encoding='utf-8'))
assert parser.articles==50 and len(parser.images)==50
for src in parser.images:
    assert src.startswith('data:image/jpeg;base64,')
    with Image.open(io.BytesIO(base64.b64decode(src.split(',',1)[1]))) as im: im.load()

collage=Image.new('RGB',(960,640),'#f3f5f8')
for n,src in enumerate(parser.images[:4]):
    with Image.open(io.BytesIO(base64.b64decode(src.split(',',1)[1]))) as im:
        im.thumbnail((470,310));collage.paste(im,((n%2)*480,(n//2)*320))
collage.save('work/n24news_audit/review_image_check.jpg')

report_path=OUT/'데이터점검결과.md'
report=report_path.read_text(encoding='utf-8')
report=report.replace('인쇄하거나 검수 JSON에 기록하세요.','인쇄하거나 팀 노트에 기록하세요.')
report=report.replace('human_review_50.json의 human_cleaning_judgment, human_image_relation_judgment, human_notes에 판단과 확인자·날짜를 기록합니다.',
                      '팀 노트에 기사 ID, 정제 적절성, 사진 관련성, 확인자·날짜를 기록합니다. 구조화해 저장하려면 human_review_50.json의 빈 검수 필드를 사용할 수 있습니다.')
extra='\n## 추가 대조: 배포본 차이와 프로포절 예시\n\n'
v=stats['metadata_version_comparison']
extra+=f"61,218개 메타데이터의 고유 이미지 ID는 {v['metadata_unique_image_ids']:,}개입니다. 원본 분할 파일에만 있는 이미지 ID는 {v['only_in_split_files']}개, 메타데이터에만 있는 ID는 {v['only_in_metadata']}개입니다. 따라서 본문이 포함된 실제 분할을 쓴 이번 데이터 규모는 61,235개로 보고합니다. 추가 17개의 정확한 생성 경위까지 확인한 것은 아닙니다.\n\n"
extra+='프로포절에 사용한 첫 학습 기사의 원문은 1,590토큰이며, 기존 캡션 제거 규칙을 적용하면 1,562토큰입니다. 길이가 줄어든 만큼 첫 32토큰에 포함되는 내용도 바뀝니다. 발표 예시도 실제 실험에 사용한 정제본을 기준으로 보여주세요.\n\n'
tok=Tokenizer.from_file(r'cache/huggingface/hub/models--FacebookAI--roberta-base/snapshots/e2da8e2f811d1448a5b465c236feacd80ffbac7b/tokenizer.json')
tok.no_truncation();tok.no_padding()
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT/'baseline/model'))
from prepare_official import clean_body
clean=clean_body(first)[0]
for label,text in [('원문 첫 32토큰',first['article']),('정제본 첫 32토큰',clean)]:
    enc=tok.encode(text,add_special_tokens=False)
    extra+=f"**{label}**\n\n> "+tok.decode(enc.ids[:32],skip_special_tokens=False).replace('\n',' ')+'\n\n'
report_path.write_text(report+extra,encoding='utf-8')
review_path=OUT/'human_review_50.html'
review_path.write_text(review_path.read_text(encoding='utf-8').replace('인쇄하거나 검수 JSON에 기록하세요.','인쇄하거나 팀 노트에 기록하세요.'),encoding='utf-8')
(OUT/'audit_summary.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')

verification={'source_hashes_match_existing_preparation_report':True,
 'article_audit_rows':detail_count,'article_audit_counts_match_source_classes':True,
 'repaired_manifest_difference':'image field only; same order, IDs, bodies, labels, splits',
 'all_repaired_image_paths_exist':True,'review_cards':50,'all_review_images_embedded_and_decodable':True,
 'human_review_completed':0,'model_training_or_scoring_performed':False}
(OUT/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2),encoding='utf-8')
share=OUT/'데이터점검_공유자료.zip'
with zipfile.ZipFile(share,'w',zipfile.ZIP_DEFLATED) as z:
    for p in OUT.rglob('*'):
        if p.is_file() and p.suffix!='.zip': z.write(p,arcname='n24news_audit/'+str(p.relative_to(OUT)))
print(json.dumps({'verification':verification,'versions':v,'selected_lengths':stats['selected_token_lengths'],
                 'prefix':stats['source_prefix_cleaning'],'images':stats['image_summary'],
                 'source_overlap':stats['source_split_overlap'],'share_bytes':share.stat().st_size},ensure_ascii=False,indent=2))
