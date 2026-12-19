"""기꾸 중간보고 특징 추출 (손지훈). Colab GPU 런타임에서 실행.

Colab 셀 예시:
    from google.colab import drive; drive.mount('/content/drive')
    %cd /content/drive/MyDrive/기꾸          # split.csv, 이 파일, N24News/imgs 가 있는 곳
    !python extract_features.py --limit 1000  # 1) 시간 재기
    !python extract_features.py               # 2) 전체 (이미 만든 파일은 건너뜀 → 끊겨도 다시 실행)

출력 (features/):
    ids.csv                 행 순서 = 모든 .npy 행 순서 (split.csv에서 본문 열만 뺀 것)
    text_front{N}.npy       body_clean 앞 N토큰, N = 8,16,32,64,128,256,510   (n, 768)
    text_mid32.npy          body_clean 가운데 32토큰                          (n, 768)
    text_raw_front32.npy    캡션·제목 안 뺀 원문 앞 32토큰 (RAW_COL 있을 때)  (n, 768)
    img_resnet50.npy        대표 사진 ResNet-50 avgpool                       (n, 2048)
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.models import ResNet50_Weights, resnet50
from transformers import AutoModel, AutoTokenizer

# ---- 설정: split.csv 열 이름·경로가 다르면 여기만 고치기 ----
ID_COL = "image_id"
TEXT_COL = "body_clean"
RAW_COL = "body_raw"        # 정제 전 본문. 열이 없으면 이 조건은 건너뜀
IMG_DIR = "N24News/imgs"
IMG_EXT = ".jpg"
POOL = "mean"               # 프로포절 32토큰 실험과 같아야 함 → 보명님께 확인 (mean / cls)
TEXT_MODEL = "roberta-base"
IMG_WEIGHTS = ResNet50_Weights.IMAGENET1K_V1  # 이것도 프로포절 때와 같은지 확인
FRONT_LENS = [8, 16, 32, 64, 128, 256, 510]   # 510 + <s></s> = RoBERTa 최대 512

dev = "cuda" if torch.cuda.is_available() else "cpu"


def front(ids, n):
    return ids[:n]


def middle(ids, n):
    s = max(0, len(ids) // 2 - n // 2)
    return ids[s:s + n]


@torch.no_grad()
def encode_text(model, tok, id_lists):
    n_max = max(map(len, id_lists)) + 2
    bs = max(16, 16384 // n_max)  # 짧을수록 큰 배치
    out = []
    for i in range(0, len(id_lists), bs):
        batch = [[tok.cls_token_id] + x + [tok.sep_token_id] for x in id_lists[i:i + bs]]
        L = max(map(len, batch))
        ids = torch.full((len(batch), L), tok.pad_token_id)
        mask = torch.zeros_like(ids)
        for j, x in enumerate(batch):
            ids[j, :len(x)] = torch.tensor(x)
            mask[j, :len(x)] = 1
        ids, mask = ids.to(dev), mask.to(dev)
        with torch.autocast("cuda", enabled=dev == "cuda"):
            h = model(input_ids=ids, attention_mask=mask).last_hidden_state.float()
        if POOL == "cls":
            v = h[:, 0]
        else:
            m = mask.unsqueeze(-1).float()
            v = (h * m).sum(1) / m.sum(1)
        out.append(v.cpu().numpy())
    return np.concatenate(out).astype(np.float32)


@torch.no_grad()
def encode_images(paths, bs=64):
    model = resnet50(weights=IMG_WEIGHTS)
    model.fc = torch.nn.Identity()
    model = model.eval().to(dev)
    tf = IMG_WEIGHTS.transforms()
    out = []
    for i in range(0, len(paths), bs):
        x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i + bs]]).to(dev)
        with torch.autocast("cuda", enabled=dev == "cuda"):
            out.append(model(x).float().cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def save(path, fn):
    if os.path.exists(path):
        print(f"[skip] {path} 이미 있음")
        return
    t = time.time()
    arr = fn()
    np.save(path, arr)
    print(f"[done] {path} {arr.shape}  {time.time() - t:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="split.csv")
    ap.add_argument("--out", default="features")
    ap.add_argument("--limit", type=int, default=0, help="앞 N개만 (시간 재기용)")
    a = ap.parse_args()

    assert middle(list(range(100)), 32) == list(range(34, 66))  # 자르기 자체 점검

    df = pd.read_csv(a.csv)
    missing = [c for c in (ID_COL, TEXT_COL) if c not in df.columns]
    assert not missing, f"열 {missing} 없음. 실제 열: {list(df.columns)} → 위 설정 고치기"
    if a.limit:
        df = df.head(a.limit)
        a.out = f"{a.out}_limit{a.limit}"
    os.makedirs(a.out, exist_ok=True)
    print(f"{len(df)}개 기사, device={dev}, pool={POOL}")

    df.drop(columns=[c for c in (TEXT_COL, RAW_COL) if c in df.columns]).to_csv(
        f"{a.out}/ids.csv", index=False)

    tok = AutoTokenizer.from_pretrained(TEXT_MODEL)
    tok.model_max_length = 10**9  # 전체 본문을 한 번 토큰화한 뒤 직접 자르므로 경고 끔
    model = AutoModel.from_pretrained(TEXT_MODEL).eval().to(dev)

    toks = tok(df[TEXT_COL].fillna("").tolist(), add_special_tokens=False)["input_ids"]
    short = sum(len(t) < max(FRONT_LENS) for t in toks)
    print(f"body_clean이 {max(FRONT_LENS)}토큰보다 짧은 기사: {short}개 (0이어야 정상)")

    for n in FRONT_LENS:
        save(f"{a.out}/text_front{n}.npy", lambda: encode_text(model, tok, [front(t, n) for t in toks]))
    save(f"{a.out}/text_mid32.npy", lambda: encode_text(model, tok, [middle(t, 32) for t in toks]))

    if RAW_COL in df.columns:
        raw = tok(df[RAW_COL].fillna("").tolist(), add_special_tokens=False)["input_ids"]
        save(f"{a.out}/text_raw_front32.npy", lambda: encode_text(model, tok, [front(t, 32) for t in raw]))
    else:
        print(f"[skip] '{RAW_COL}' 열 없음 → 캡션 안 뺀 32토큰 조건 건너뜀")

    paths = [os.path.join(IMG_DIR, f"{i}{IMG_EXT}") for i in df[ID_COL]]
    lost = [p for p in paths if not os.path.exists(p)]
    assert not lost, f"사진 {len(lost)}개 없음, 예: {lost[:3]} → IMG_DIR/IMG_EXT 확인"
    save(f"{a.out}/img_resnet50.npy", lambda: encode_images(paths))


if __name__ == "__main__":
    main()
