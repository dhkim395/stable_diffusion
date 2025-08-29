# %pip -q install --upgrade torch torchvision
# %pip -q install scikit-learn

import os, random, math, gc, glob
from pathlib import Path
from typing import List, Tuple
import numpy as np
from PIL import Image
import io
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix, classification_report
from torchvision import transforms, models
from torchvision.transforms.functional import InterpolationMode
from torchvision.datasets import CelebA


SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark = True

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)


# 생성 400장 폴더
GEN_DIR = Path("/content/drive/MyDrive/AI활용 소프트웨어 개발/AI방범대/data/best_bald")

# CelebA 다운로드 루트 & 내보낼 자연머리 폴더
CELEBA_ROOT = "/content/drive/MyDrive/AI활용 소프트웨어 개발/AI방범대/data"
NAT_OUT_DIR = Path("/content/drive/MyDrive/AI활용 소프트웨어 개발/AI방범대/data/celeba_natural_400")

# 사용할 샘플 수(각 클래스)
N_PER_CLASS = 400

# 유효성 검사(생성 쪽은 다음 셀 조합 후 다시 검사함)
print("GEN_DIR (to set):", GEN_DIR)


for sp in ["train", "valid", "test"]:
    _ = CelebA(root=CELEBA_ROOT, split=sp, target_type="attr", download=True)
print("[OK] CelebA ready at:", CELEBA_ROOT)


# 드라이브 마운트 안했으면 먼저:
# from google.colab import drive; drive.mount('/content/drive')

from pathlib import Path
from torchvision.datasets import CelebA
from PIL import Image
import random, os

# 사용자 설정 (필요시 위에서 이미 정한 값 사용)
CELEBA_ROOT = CELEBA_ROOT  # 이미 설정한 문자열 경로를 그대로 사용
NAT_OUT_DIR = NAT_OUT_DIR  # 이미 Path로 설정했다면 그대로
N_PER_CLASS = N_PER_CLASS  # 목표 장수

# SEED 미정의 시 기본값
try:
    SEED
except NameError:
    SEED = 42

# 1) 루트 점검 + 필요시 다운로드/재추출
def ensure_celeba(root: str):
    # split 3개를 같은 root에 생성 → 없으면 자동 다운로드/추출
    for sp in ["train", "valid", "test"]:
        _ = CelebA(root=root, split=sp, target_type="attr", download=True, transform=None)
    img_dir = Path(root) / "celeba" / "img_align_celeba"
    print("[CHECK] img_dir:", img_dir, "| exists:", img_dir.is_dir())
    # 샘플 파일 몇 개 확인
    samples = ["000001.jpg", "071931.jpg", "202599.jpg"]
    print("[CHECK] sample exists:", {s:(img_dir/s).exists() for s in samples})
    if not img_dir.is_dir():
        raise FileNotFoundError(f"이미지 폴더가 없습니다: {img_dir}")
    return root

CELEBA_ROOT = ensure_celeba(CELEBA_ROOT)

# 2) 데이터셋 생성
ds_train = CelebA(root=CELEBA_ROOT, split="train", target_type="attr", download=False, transform=None)
ds_valid = CelebA(root=CELEBA_ROOT, split="valid", target_type="attr", download=False, transform=None)
ds_test  = CelebA(root=CELEBA_ROOT, split="test",  target_type="attr", download=False, transform=None)
datasets = [ds_train, ds_valid, ds_test]

# 3) 속성 인덱스
attr_names = ds_train.attr_names
i_bald     = attr_names.index("Bald")
i_recede   = attr_names.index("Receding_Hairline")
i_hat      = attr_names.index("Wearing_Hat")
i_straight = attr_names.index("Straight_Hair")
i_wavy     = attr_names.index("Wavy_Hair")

# 4) 후보 수집 (조건: 대머리X, 후퇴X, 모자X, 스트레이트 또는 웨이브)
candidates = []
for di, ds in enumerate(datasets):
    attr = ds.attr.clone()
    if attr.min() < 0:    # (-1/1) → (0/1)
        attr = (attr == 1)
    keep = ((attr[:, i_bald]==0) &
            (attr[:, i_recede]==0) &
            (attr[:, i_hat]==0) &
            ((attr[:, i_straight]==1) | (attr[:, i_wavy]==1))).nonzero(as_tuple=False).squeeze(1).tolist()
    candidates += [(di, idx) for idx in keep]

print(f"[INFO] 조건 통과 수: {len(candidates)}")

# 5) 저장 (읽기 실패 건너뛰면서 목표 개수 채우기)
random.seed(SEED); random.shuffle(candidates)
NAT_OUT_DIR.mkdir(parents=True, exist_ok=True)

saved = 0
skipped = 0
for (di, idx) in candidates:
    if saved >= N_PER_CLASS:
        break
    ds = datasets[di]
    try:
        img, _ = ds[idx]  # PIL 이미지
    except FileNotFoundError as e:
        # 루트가 엉켜 있거나 일부 파일만 빠진 경우 → 스킵하고 계속
        skipped += 1
        continue
    # 파일명 결정 (torchvision 버전에 따라 filename 속성 있음/없음)
    fname = getattr(ds, "filename", None)
    if fname is not None:
        name = ds.filename[idx]
    else:
        name = f"celeba_{di}_{idx:06d}.jpg"
    out = NAT_OUT_DIR / (Path(name).stem + ".png")
    try:
        img.save(out)
        saved += 1
    except Exception as e:
        skipped += 1
        continue

print(f"[DONE] 자연 머리 저장: {saved}장 (스킵:{skipped}) → {NAT_OUT_DIR}")
if saved < N_PER_CLASS:
    print("⚠️ 목표 개수에 못 미칩니다. 루트/추출 상태를 다시 확인하세요.")



def list_images(folder: Path) -> List[str]:
    exts = ("*.png","*.jpg","*.jpeg","*.webp","*.bmp")
    files=[]
    for e in exts: files += glob.glob(str(folder/e))
    return sorted(files)

assert GEN_DIR.exists(), f"생성 폴더가 없습니다: {GEN_DIR}"
gen_paths_all = list_images(GEN_DIR)
nat_paths_all = list_images(NAT_OUT_DIR)

assert len(gen_paths_all) >= N_PER_CLASS, f"생성 이미지가 부족합니다({len(gen_paths_all)}/{N_PER_CLASS})"
assert len(nat_paths_all) >= N_PER_CLASS, f"자연 이미지가 부족합니다({len(nat_paths_all)}/{N_PER_CLASS})"

random.seed(SEED)
gen_use = sorted(random.sample(gen_paths_all, N_PER_CLASS))
nat_use = sorted(random.sample(nat_paths_all, N_PER_CLASS))

# 라벨: 자연=0, 생성=1
all_paths = nat_use + gen_use
all_labels = [0]*len(nat_use) + [1]*len(gen_use)

# 계층(라벨) 보존 분할
def stratified_split(paths, labels, train_ratio=0.8, val_ratio=0.1, seed=SEED):
    idx_nat = [i for i,l in enumerate(labels) if l==0]
    idx_gen = [i for i,l in enumerate(labels) if l==1]
    for idx in (idx_nat, idx_gen):
        random.Random(seed).shuffle(idx)
    def split_indices(idx):
        n = len(idx)
        n_train = int(n*train_ratio)
        n_val   = int(n*val_ratio)
        train_i = idx[:n_train]
        val_i   = idx[n_train:n_train+n_val]
        test_i  = idx[n_train+n_val:]
        return train_i, val_i, test_i
    tr_n, va_n, te_n = split_indices(idx_nat)
    tr_g, va_g, te_g = split_indices(idx_gen)
    train_idx = tr_n + tr_g
    val_idx   = va_n + va_g
    test_idx  = te_n + te_g
    rng = random.Random(seed)
    rng.shuffle(train_idx); rng.shuffle(val_idx); rng.shuffle(test_idx)
    def gather(idxs):
        return [paths[i] for i in idxs], [labels[i] for i in idxs]
    return gather(train_idx), gather(val_idx), gather(test_idx)

(train_paths, train_labels), (val_paths, val_labels), (test_paths, test_labels) = stratified_split(all_paths, all_labels)

print(f"[분할] train:{len(train_paths)}  val:{len(val_paths)}  test:{len(test_paths)}")
print(f"  └ 클래스비(train) 자연:{sum(1 for y in train_labels if y==0)} 생성:{sum(1 for y in train_labels if y==1)}")



# 모델 선택: "b1" 또는 "b2"
MODEL_NAME = "b2"  # 필요 시 "b1"로 변경

if MODEL_NAME == "b1":
    weights = models.EfficientNet_B1_Weights.IMAGENET1K_V2
    image_size = 240
    backbone_fn = models.efficientnet_b1
elif MODEL_NAME == "b2":
    weights = models.EfficientNet_B2_Weights.IMAGENET1K_V1
    image_size = 260
    backbone_fn = models.efficientnet_b2
else:
    raise ValueError("MODEL_NAME은 'b1' 또는 'b2'만 지원합니다.")

# ✔ torchvision 버전 상관없이 고정: ImageNet 표준 평균/표준편차
mean = (0.485, 0.456, 0.406)
std  = (0.229, 0.224, 0.225)

# --- 도메인 차이 완화용 증강 ---
class RandomJPEG:
    def __init__(self, qmin=70, qmax=95):
        self.qmin = qmin; self.qmax = qmax
    def __call__(self, img: Image.Image) -> Image.Image:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=random.randint(self.qmin, self.qmax))
        buf.seek(0)
        return Image.open(buf).convert("RGB")

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(image_size, scale=(0.8,1.0), interpolation=InterpolationMode.BICUBIC),
    transforms.RandomHorizontalFlip(p=0.5),
    RandomJPEG(70,95),                                   # ← 압축/코덱 랜덤화
    transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),          # ← 색감 차이 완화
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
    transforms.RandomPerspective(distortion_scale=0.3, p=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

eval_tf = transforms.Compose([
    transforms.Resize(int(image_size*1.15), interpolation=InterpolationMode.BICUBIC),
    transforms.CenterCrop(image_size),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

class ImageListDataset(Dataset):
    def __init__(self, paths: List[str], labels: List[int], transform=None):
        self.paths = paths
        self.labels = labels
        self.transform = transform
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        p = self.paths[i]; y = self.labels[i]
        img = Image.open(p).convert("RGB")
        if self.transform: img = self.transform(img)
        return img, y

BATCH_SIZE = 64
NUM_WORKERS = min(os.cpu_count(), 8)

train_loader = DataLoader(ImageListDataset(train_paths, train_labels, train_tf),
                          batch_size=BATCH_SIZE, shuffle=True,  num_workers=NUM_WORKERS, pin_memory=True)
val_loader   = DataLoader(ImageListDataset(val_paths,   val_labels,   eval_tf),
                          batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
test_loader  = DataLoader(ImageListDataset(test_paths,  test_labels,  eval_tf),
                          batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

len(train_loader.dataset), len(val_loader.dataset), len(test_loader.dataset)



# 모델 로드 & 헤드 교체
model = backbone_fn(weights=weights)
in_features = model.classifier[-1].in_features
model.classifier[-1] = nn.Linear(in_features, 2)
model = model.to(device)

# 하이퍼
EPOCHS = 30
WARMUP_EPOCHS = 2
BASE_LR = 3e-4
WEIGHT_DECAY = 1e-4

optimizer = optim.AdamW(model.parameters(), lr=BASE_LR, weight_decay=WEIGHT_DECAY)

def lr_lambda(current_epoch):
    if current_epoch < WARMUP_EPOCHS:
        return float(current_epoch + 1) / float(max(1, WARMUP_EPOCHS))
    progress = (current_epoch - WARMUP_EPOCHS) / float(max(1, EPOCHS - WARMUP_EPOCHS))
    return 0.5 * (1.0 + math.cos(math.pi * progress))

scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
criterion_ce = nn.CrossEntropyLoss(label_smoothing=0.1)

# Mixup/CutMix
USE_MIXUP = True
USE_CUTMIX = True
ALPHA_MIXUP = 0.2
ALPHA_CUTMIX = 0.2
CUTMIX_PROB = 0.5

scaler = torch.cuda.amp.GradScaler(enabled=(device=="cuda"))

def mixup_data(x, y, alpha=ALPHA_MIXUP):
    if alpha <= 0: return x, y, y, 1.0
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1-lam) * x[idx], y, y[idx], lam

def rand_bbox(W, H, lam):
    cut_rat = np.sqrt(1. - lam)
    cut_w = (W * cut_rat)
    cut_h = (H * cut_rat)
    cx = np.random.randint(W); cy = np.random.randint(H)
    x1 = int(np.clip(cx - cut_w/2, 0, W)); x2 = int(np.clip(cx + cut_w/2, 0, W))
    y1 = int(np.clip(cy - cut_h/2, 0, H)); y2 = int(np.clip(cy + cut_h/2, 0, H))
    return x1, y1, x2, y2

def cutmix_data(x, y, alpha=ALPHA_CUTMIX):
    if alpha <= 0: return x, y, y, 1.0
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    bbx1, bby1, bbx2, bby2 = rand_bbox(x.size(3), x.size(2), lam)
    x[:, :, bby1:bby2, bbx1:bbx2] = x[idx, :, bby1:bby2, bbx1:bbx2]
    lam = 1 - ((bbx2 - bbx1)*(bby2 - bby1) / (x.size(-1)*x.size(-2)))
    return x, y, y[idx], lam

def mixed_criterion(logits, y_a, y_b, lam):
    return lam * criterion_ce(logits, y_a) + (1 - lam) * criterion_ce(logits, y_b)



from time import time

def metrics_from_logits(logits, targets):
    with torch.no_grad():
        probs = torch.softmax(logits, dim=1)[:,1]
        preds = (probs >= 0.5).long()
        tp = ((preds==1) & (targets==1)).sum().item()
        tn = ((preds==0) & (targets==0)).sum().item()
        fp = ((preds==1) & (targets==0)).sum().item()
        fn = ((preds==0) & (targets==1)).sum().item()
        acc = (tp+tn)/max(1,(tp+tn+fp+fn))
        prec = tp/max(1,(tp+fp))
        rec  = tp/max(1,(tp+fn))
        f1 = 2*prec*rec/max(1e-8,(prec+rec))
    return acc, f1

def evaluate(loader):
    model.eval()
    total_loss = tot_acc = tot_f1 = 0.0
    n_batches = 0
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=(device=="cuda")):
        for x,y in loader:
            x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
            logits = model(x)
            loss = criterion_ce(logits, y)
            acc, f1 = metrics_from_logits(logits, y)
            total_loss += loss.item(); tot_acc += acc; tot_f1 += f1; n_batches += 1
    return total_loss/n_batches, tot_acc/n_batches, tot_f1/n_batches

best_f1 = 0.0
best_path = f"best_efficientnet_{MODEL_NAME}.pth"
t0 = time()

for epoch in range(1, EPOCHS+1):
    model.train()
    running_loss = 0.0; n_batches = 0

    for x,y in train_loader:
        x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True)

        use_cm = USE_CUTMIX and (random.random() < CUTMIX_PROB)
        if use_cm:
            x, y_a, y_b, lam = cutmix_data(x, y, ALPHA_CUTMIX)
        elif USE_MIXUP:
            x, y_a, y_b, lam = mixup_data(x, y, ALPHA_MIXUP)
        else:
            y_a, y_b, lam = y, y, 1.0

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=(device=="cuda")):
            logits = model(x)
            loss = criterion_ce(logits, y_a) if lam==1.0 else mixed_criterion(logits, y_a, y_b, lam)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item(); n_batches += 1

    scheduler.step()
    val_loss, val_acc, val_f1 = evaluate(val_loader)

    print(f"[Epoch {epoch:02d}/{EPOCHS}] "
          f"train_loss={running_loss/max(1,n_batches):.4f} | "
          f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f}")

    if val_f1 > best_f1:
        best_f1 = val_f1
        torch.save({"model": model.state_dict(),
                    "epoch": epoch,
                    "val_f1": val_f1,
                    "model_name": MODEL_NAME}, best_path)
        print(f"  ↳ ✅ Best updated. Saved to {best_path}")

print(f"총 경과: {(time()-t0):.1f}s")



ckpt = torch.load(f"best_efficientnet_{MODEL_NAME}.pth", map_location="cpu")
model.load_state_dict(ckpt["model"])
model.eval()

def get_probs_labels(loader, model, device="cuda"):
    probs, labels = [], []
    use_amp = (device == "cuda")
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=use_amp):
        for x,y in loader:
            x = x.to(device, non_blocking=True)
            logits = model(x)
            p = torch.softmax(logits, dim=1)[:,1].detach().cpu().numpy()
            probs.append(p); labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels)

# 1) 기준(0.5) 평가
val_probs, val_labels = get_probs_labels(val_loader, model, device)
test_probs, test_labels = get_probs_labels(test_loader, model, device)

base_thr = 0.5
base_pred = (test_probs >= base_thr).astype(int)
print("[TEST @0.5] F1:", f1_score(test_labels, base_pred),
      "| ACC:", (base_pred==test_labels).mean(),
      "| ROC-AUC:", roc_auc_score(test_labels, test_probs))

# 2) 검증 F1 최대 임계값 탐색
thr_grid = np.linspace(0.05, 0.95, 181)
val_f1s = []
for t in thr_grid:
    val_pred = (val_probs >= t).astype(int)
    val_f1s.append(f1_score(val_labels, val_pred))
best_thr = float(thr_grid[int(np.argmax(val_f1s))])
print(f"[VAL] best threshold = {best_thr:.3f} (F1={max(val_f1s):.4f})")

# 3) 최적 임계값으로 테스트 재평가
test_pred = (test_probs >= best_thr).astype(int)
print("[TEST @best_thr] F1:", f1_score(test_labels, test_pred),
      "| ACC:", (test_pred==test_labels).mean(),
      "| ROC-AUC:", roc_auc_score(test_labels, test_probs))
print("Confusion matrix:\n", confusion_matrix(test_labels, test_pred))
print("Classification report:\n", classification_report(test_labels, test_pred, digits=4))


print("train/val/test:", len(train_loader.dataset), len(val_loader.dataset), len(test_loader.dataset))
n_val = len(val_loader.dataset)
print("val size:", n_val, "| acc step:", 1/n_val)

# --- 단일 이미지 추론 준비 셀 ---

import torch, torch.nn as nn
from torchvision import models, transforms
from torchvision.transforms.functional import InterpolationMode
from PIL import Image
from pathlib import Path

device = "cuda" if torch.cuda.is_available() else "cpu"

# ▶ 사용 중인 모델/체크포인트 경로를 맞춰주세요
MODEL_NAME   = "b2"                        # "b1" 또는 "b2"
CKPT_PATH    = "best_efficientnet_b2.pth"  # 학습할 때 저장된 ckpt 경로

# 모델 빌드(학습 때와 동일한 헤드 구조)
if MODEL_NAME == "b1":
    backbone_fn = models.efficientnet_b1
    image_size = 240
elif MODEL_NAME == "b2":
    backbone_fn = models.efficientnet_b2
    image_size = 260
else:
    raise ValueError("MODEL_NAME은 'b1' 또는 'b2'만 지원합니다.")

model = backbone_fn(weights=None)  # 체크포인트 로드할 거라 여기선 pretrained 불필요
in_features = model.classifier[-1].in_features
model.classifier[-1] = nn.Linear(in_features, 2)
state = torch.load(CKPT_PATH, map_location="cpu")
model.load_state_dict(state["model"])
model.to(device).eval()

# 평가용 변환(학습 때 eval_tf와 동일)
mean = (0.485, 0.456, 0.406)
std  = (0.229, 0.224, 0.225)
eval_tf = transforms.Compose([
    transforms.Resize(int(image_size*1.15), interpolation=InterpolationMode.BICUBIC),
    transforms.CenterCrop(image_size),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

# 임계값: 검증에서 튜닝한 best_thr가 세션에 있으면 사용, 없으면 0.5
THRESHOLD = globals().get("best_thr", 0.5)

def predict_image(img_path: str, threshold: float = THRESHOLD):
    """
    img_path 이미지를 불러 '자연(True)/생성(Fake)' 판정.
    반환: dict(prob_fake, prob_true, pred_label)
    """
    p = Path(img_path)
    assert p.exists(), f"파일 없음: {p}"
    with Image.open(p).convert("RGB") as img:
        x = eval_tf(img).unsqueeze(0).to(device)

    use_amp = (device == "cuda")
    with torch.no_grad(), torch.amp.autocast('cuda', enabled=use_amp):
        logits = model(x)
        probs = torch.softmax(logits, dim=1).squeeze(0).tolist()  # [p_true(=class0), p_fake(=class1)]

    prob_true, prob_fake = probs[0], probs[1]
    pred_fake = (prob_fake >= threshold)
    pred_label = "FAKE(생성)" if pred_fake else "TRUE(자연)"
    return {
        "path": str(p),
        "threshold": float(threshold),
        "prob_true": float(prob_true),
        "prob_fake": float(prob_fake),
        "pred_label": pred_label
    }



from pathlib import Path
from glob import glob

# ↙↙↙ 여기에 '파일'을 직접 넣어도 되고, '폴더'를 넣어도 됩니다.
IMG_INPUT = "/content/sample.png"  # or "/content/drive/MyDrive/.../to_check"

# 재귀 + 대소문자 확장자 지원 수집기
def collect_image_paths(input_path):
    p = Path(input_path)
    if not p.exists():
        print(f"❗ 경로가 없습니다: {p}")
        return []
    # 단일 파일이면 그대로 반환
    if p.is_file():
        return [str(p)]
    # 폴더면 재귀 탐색
    patterns = [
        "**/*.png","**/*.jpg","**/*.jpeg","**/*.webp","**/*.bmp",
        "**/*.PNG","**/*.JPG","**/*.JPEG","**/*.WEBP","**/*.BMP",
    ]
    paths = []
    for pat in patterns:
        paths += glob(str(p / pat), recursive=True)
    # 중복 제거 + 정렬
    paths = sorted(set(paths))
    return paths

paths = collect_image_paths(IMG_INPUT)
print(f"총 {len(paths)}장 판별 (입력: {IMG_INPUT})")

cnt_true = cnt_fake = 0
for p in paths:
    r = predict_image(p)  # 앞서 만든 단일 이미지 함수
    if r["pred_label"].startswith("TRUE"):
        cnt_true += 1
    else:
        cnt_fake += 1
    print(f"{Path(p).name:40s} → {r['pred_label']} | p_fake={r['prob_fake']:.3f} (thr={r['threshold']:.3f})")

print(f"\n요약: TRUE(자연) {cnt_true}장 | FAKE(생성) {cnt_fake}장 / 총 {len(paths)}장")

###########TEST##################
# ▶ 아래 IMGS에 "판별하고 싶은 5개 이미지 경로"를 넣으세요.
IMGS = [
    "/content/sample5.png",
    "/content/sample1.jpeg",
    "/content/sample3.png",
    "/content/sample2.jpeg",
    "/content/sample4.png",
]

import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

assert len(IMGS) == 5, f"IMGS에 5개 넣어주세요 (지금 {len(IMGS)}개)"

fig, axes = plt.subplots(1, len(IMGS), figsize=(4*len(IMGS), 4))
if len(IMGS) == 1:
    axes = [axes]

for ax, p in zip(axes, IMGS):
    ax.axis('off')
    pth = Path(p)
    if not pth.exists():
        ax.set_title("❗Not found", fontsize=10)
        continue
    ax.imshow(Image.open(pth).convert("RGB"))
    # ax.set_title(pth.name, fontsize=10)

plt.tight_layout(); plt.show()


# --- 5장 분류 + Matplotlib 시각화 ---
results = []
for p in IMGS:
    if Path(p).exists():
        results.append(predict_image(p))
    else:
        print(f"❗ 경로 없음: {p}")

import math
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

n = len(results)
if n == 0:
    print("판별할 이미지가 없습니다.")
else:
    # 그리드 배치 (최대 5열)
    cols = min(5, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 4*rows))
    if isinstance(axes, np.ndarray):
        axes = axes.ravel()
    else:
        axes = [axes]

    for ax, r in zip(axes, results):
        img = Image.open(r["path"]).convert("RGB")
        ax.imshow(img)
        ax.axis('off')
        # 색상: TRUE(자연)=초록, FAKE(생성)=빨강
        color = 'tab:red' if r["pred_label"].startswith("FAKE") else 'tab:green'
        title = f'{Path(r["path"]).name}\n{r["pred_label"]} | p_fake={r["prob_fake"]:.3f}'
        if r["threshold"] is not None:
            title += f' (thr={r["threshold"]:.3f})'
        ax.set_title(title, color=color, fontsize=10)

    # 남는 축 비우기
    for ax in axes[n:]:
        ax.axis('off')

    plt.tight_layout()
    plt.show()

    # 요약 출력
    n_true = sum(1 for r in results if r["pred_label"].startswith("TRUE"))
    n_fake = n - n_true
    print(f"\n요약: TRUE {n_true}장 | FAKE {n_fake}장 / 총 {n}장")

