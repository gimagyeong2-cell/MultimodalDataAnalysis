# N24News 최종 실험

본문 앞 8·16·32·64·128·256·510토큰에서 이미지 기여도를 비교했다. 기여도(점)는 같은 기사와 같은 길이에서 결합 모델과 텍스트 단독 모델의 Macro-F1 차이에 100을 곱한 값이다.

## 결과 읽기

- [최종 성능](evaluation/final.csv)에서 split이 test인 행이 평가 결과다. R은 ResNet-50, L은 CLIP ViT-B/32다. 토큰 수가 비어 있는 R과 L은 사진 단독이다. [고정 설정](evaluation/lock.json)의 w_text는 검증 전체에서 고른 텍스트 가중치다.
- [반복 실험](evaluation/repeat.csv)의 seed 0은 원 학습 표본, 42~46은 주제별 복원추출이다. 검증에서는 두 절반에 서로 상대편에서 고른 가중치를 적용했다. [제로샷](evaluation/zero_val.csv)은 검증 기사만 사용했다.
- [검증 분석](analysis_1206/)과 [중간보고 결과](results_v2/)는 검증 2,324건 기준이다. 평가 2,288건과 구분한다.

- [DINOv2 추가 실험](evaluation/dinov2/)은 검증 2,324건에서 사진 단독과 본문 앞 8토큰 조건을 비교했다. 사진 단독 Macro-F1은 0.4273, 8토큰 이미지 기여도는 +14.91점(95% 신뢰구간 13.00~16.93점)이다. summary.csv의 minus 행은 점 단위 차이이며 나머지는 Macro-F1이다. settings.json은 실험 설정, predictions.csv는 검증 기사별 예측이다.

## 파일과 실행 조건

1. [data](data/)에 정제 코드, 집계표, 검수 기록과 기사 식별자 기준 분할표를 두었다. split_ids.csv는 학습 7,200건, 검증 2,324건, 평가 2,288건이다. 기존 정제 안내의 split.csv와 달리 본문, 캡션, 제목은 제외했다. 전체 입력은 원본 N24News와 baseline/model의 전처리 코드로 별도 준비해야 한다.
2. [features](features/)에는 RoBERTa·ResNet 특징 추출 코드와 CLIP 및 DINOv2 Colab 노트북이 있다. 실행 전 데이터 위치와 Drive 경로를 맞춘다. 원본 이미지, 대용량 특징 캐시와 모델 가중치는 포함하지 않는다.
3. [evaluation](evaluation/)은 최종 실험 실행 기록이다. 해당 폴더 기준 inputs에 기꾸_지훈_특징_1of2.zip, 기꾸_지훈_특징_2of2.zip 및 N24News.zip이 필요하며 clip_curve_outputs에는 별도 생성한 CLIP 특징 npz가 필요하다. 원본 특징 ZIP의 ids.csv를 사용한다. 저장된 예측으로 분석하고 최종 평가용 test.py를 다시 실행하지 않는다. [실험 설정 기록](evaluation/README.txt) 참고.
4. 분석 스크립트의 기기별 경로는 상대 경로로 바꿨다. 실행 시 원본 데이터, 중간 산출물 위치 및 라이브러리를 확인한다. 전체 환경의 재실행은 검증하지 않았다.

현재 보관본에 중간보고 evaluate.py, OCR 분석 코드와 결과, 블라인드 태깅 원본은 포함되어 있지 않다.
