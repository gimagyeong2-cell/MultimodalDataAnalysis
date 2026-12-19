기꾸 최종 비교 실험 | 2026-12-08
R = ResNet-50, L = CLIP ViT-B/32, 숫자만 있는 모델 = 앞 N토큰 텍스트 단독. tokens가 빈 R/L은 사진 단독.
OpenAI CLIP (openai-clip 1.0.1, pkg_resources 대신 packaging.version 직접 import), 공식 ViT-B-32.pt SHA256 40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af. 기존 학습·검증은 Colab GPU 캐시, 새 추출은 CPU float32.
topics.csv 순서의 a photo about {label} 24개를 encode_text 후 L2 정규화. 24 x 512. 검증 사진과 내적 최대값으로 분류(사진 노름은 순위에 영향 없음). 검증 839/2324, Macro-F1 0.34057 [0.32170,0.35706]. 지도학습과 달라 원인 입증은 불가.
repeat.csv: seed 0은 원 학습 7200건. 42~46은 주제별 300건 복원추출. 고유 기사 4526/4524/4519/4551/4547. 동일 표본으로 표준화와 로지스틱 회귀 재학습. 기존 검증 최적 C 유지. 검증 2324건의 두 절반에서 서로 반대쪽으로 w 선택. 첫 0 포함은 효과 소멸을 뜻하지 않음.
final.csv: 원 학습 모델로 전체 검증에서 텍스트 가중치 w를 길이별·모델별로 고정 후 테스트 2288건 1회 예측. 검증 수치는 가중치 선택에 쓴 점수여서 repeat와 다름. w=1이면 텍스트만 사용. points=100×(결합 Macro-F1−같은 길이 텍스트 Macro-F1), low/high는 1000회 paired bootstrap 95% 백분위 구간(seed 42). 설정 선택 불확실성은 미포함.
코드는 실행 기록용. 기존 ZIP·모델 가중치 별도 필요. test.py 재실행 금지. 저장 예측으로만 후속 분석.
