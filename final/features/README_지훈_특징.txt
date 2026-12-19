기꾸 특징 파일 (지훈, 2026-11-18)

입력: 하경님 split.csv (11,812개 = train 7,200 / val 2,324 / test 2,288)
모든 .npy의 i번째 행 = ids.csv의 i번째 기사 (split 열로 train/val/test 나눠 쓰기)

text_front{8,16,32,64,128,256,510}.npy  (11812, 768)  body_clean 앞에서부터 N토큰 → RoBERTa-base
text_mid32.npy                          (11812, 768)  body_clean 가운데 32토큰 (위치 조건)
text_raw_front32.npy                    (11812, 768)  body_raw(정제 전) 앞 32토큰
                                                      ※ 캡션만이 아니라 제목·출처 제거까지 섞인 "정제 전후" 비교
img_resnet50.npy                        (11812, 2048) 대표 사진 → ResNet-50 (ImageNet1K_V1) avgpool

설정
- RoBERTa: roberta-base, <s>+본문토큰+</s>, 마지막 층 mean pooling (패딩 제외)
  → 프로포절 때 CLS였다면 알려주세요. 다시 뽑는 데 5분.
- 510 = 특수토큰 포함 512 상한. body_clean이 510토큰보다 짧은 기사 0개.
- 사진 11,812장 모두 존재 (N24News 원본에서 추출), 결측 0.
- 아직 표준화 안 함 (모델 쪽에서 train 기준으로 표준화).
- test 행도 들어 있지만 마지막 1회 평가 전에는 쓰지 않기.

그림_파이프라인.png : 발표·보고서용 파이프라인 그림
extract_features.py : 특징 추출 코드 (Colab T4, 전체 약 6분)
