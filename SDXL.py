# %pip -q install --upgrade diffusers transformers accelerate safetensors huggingface_hub
# %pip -q install mediapipe==0.10.14 opencv-python-headless==4.10.0.84
# %pip -q install insightface onnxruntime
# %pip -q install xformers
# %pip -q install "protobuf==4.25.3"  # (경고 완화용, 선택)

import os, sys, glob, random, math, gc, cv2, numpy as np, torch, warnings
from pathlib import Path
from typing import Optional, Tuple
from PIL import Image
import matplotlib.pyplot as plt

warnings.filterwarnings(
    "ignore",
    message=r"SymbolDatabase\.GetPrototype\(\) is deprecated",
    category=UserWarning,
    module="google.protobuf.symbol_database"
)

import mediapipe as mp
from transformers import CLIPVisionModelWithProjection
from diffusers import AutoPipelineForInpainting, DPMSolverMultistepScheduler

PROJECT_DIR = Path(os.environ.get("PROJECT_DIR", "/content/drive/MyDrive/AI활용 소프트웨어 개발/AI방범대/sd_inpaint_project"))
IMG_DIR  = PROJECT_DIR / "data" / "bald_only"
MASK_DIR = PROJECT_DIR / "masks"
OUT_DIR  = PROJECT_DIR / "outputs" / "inpainted"
for d in [MASK_DIR, OUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# 마스크(눈 위만 잡히도록 보수 설정)
mask_mode     = "wide"      # "scalp" | "wide" | "fullhead"
shape         = "ellipse"   # "ellipse" | "rect"
dilate_px     = 1           # 0~3 권장
face_cut_frac = 0.2        # 눈 바로 위에서 컷
ksize         = 31
thr_bin       = 20
min_conf      = 0.6
model_sel     = 0           # 0 근거리 / 1 원거리

# 생성 모델/하이퍼
model_id    = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
cfg         = 6.0
steps       = 32            # 28~36 권장
strength    = 0.92          # 0.85~0.96
resize_long = 896           # 896~1024
seeds       = [1000]        # 대량처리라면 1개 권장

# FaceID
faceid_scale = 0.6
REF_FACE_SRC = "self"       # "self" 또는 외부 이미지 경로

# 디바이스/데이터형
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype  = torch.float16 if device == "cuda" else torch.float32
print("[INFO] device:", device, "| dtype:", dtype)



def list_images(folder: Path):
    exts = ['*.jpg','*.jpeg','*.png','*.bmp','*.webp']
    files=[]
    for e in exts: files += glob.glob(str(folder / e))
    return sorted(set(files))

def ensure_mul8(x: int) -> int:
    return max(8, (x//8)*8)

def resize_pair(img: Image.Image, mask: Image.Image, long_side: int):
    if long_side <= 0: return img, mask
    w, h = img.size
    if w >= h:
        nw, nh = long_side, int(h * long_side / w)
    else:
        nh, nw = long_side, int(w * long_side / h)
    nw, nh = ensure_mul8(nw), ensure_mul8(nh)
    return img.resize((nw, nh), Image.LANCZOS), mask.resize((nw, nh), Image.LANCZOS)

mp_face = mp.solutions.face_detection

def largest_face_bbox(dets, w: int, h: int):
    if not dets: return None
    areas=[]
    for d in dets:
        bb = d.location_data.relative_bounding_box
        x,y = int(bb.xmin*w), int(bb.ymin*h)
        bw,bh= int(bb.width*w), int(bb.height*h)
        areas.append((bw*bh,(x,y,bw,bh)))
    areas.sort(reverse=True, key=lambda t:t[0])
    return areas[0][1] if areas and areas[0][0]>0 else None

def clamp_box(l,t,r,b,w,h):
    l=max(0,l); t=max(0,t); r=min(w,r); b=min(h,b)
    if r<=l or b<=t: return None
    return l,t,r,b

def make_mask(img_bgr: np.ndarray, bbox, mode='wide', shape='ellipse',
              ksize=31, dilate_px=2, face_cut_frac=0.50, thr: Optional[int]=24):
    h,w = img_bgr.shape[:2]
    mask = np.zeros((h,w), np.uint8)
    if bbox is not None:
        x,y,bw,bh = bbox
        if mode=='scalp':
            top, bottom = int(y - 0.50*bh), int(y + 0.60*bh)
            left,right  = int(x + 0.05*bw), int(x + 0.95*bw)
        elif mode=='wide':
            top, bottom = int(y - 0.80*bh), int(y + 1.00*bh)
            left,right  = int(x - 0.15*bw), int(x + 1.15*bw)
        else:
            top, bottom = int(y - 1.00*bh), int(y + 1.20*bh)
            left,right  = int(x - 0.20*bw), int(x + 1.20*bw)

        box = clamp_box(left,top,right,bottom,w,h)
        if box is not None:
            l,t,r,b = box
            if shape=='rect':
                cv2.rectangle(mask,(l,t),(r,b),255,-1)
            else:
                cx,cy=(l+r)//2,(t+b)//2; ax,ay=max(8,(r-l)//2),max(8,(b-t)//2)
                cv2.ellipse(mask, ((cx,cy),(2*ax,2*ay),0),255,-1, lineType=cv2.LINE_AA)
        else:
            bbox=None

    if bbox is None:
        cx,cy=w//2,int(0.30*h); ax,ay=int(0.45*w),int(0.35*h)
        if shape=='rect':
            l=max(0,cx-ax); r=min(w,cx+ax); t=max(0,cy-ay); b=min(h,cy+ay)
            cv2.rectangle(mask,(l,t),(r,b),255,-1)
        else:
            cv2.ellipse(mask, ((cx,cy),(2*ax,2*ay),0),255,-1, lineType=cv2.LINE_AA)

    if bbox is not None and face_cut_frac>=0 and mode in ('wide','fullhead'):
        x,y,bw,bh = bbox
        cut_y = int(y + face_cut_frac*bh)
        mask[cut_y:,:] = 0

    if dilate_px>0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*dilate_px+1,2*dilate_px+1))
        mask = cv2.dilate(mask,kernel,1)
    if ksize>1 and ksize%2==1:
        mask = cv2.GaussianBlur(mask,(ksize,ksize),0)

    if thr is not None and 0<=thr<=255:
        _, mask = cv2.threshold(mask, int(thr), 255, cv2.THRESH_BINARY)

    if bbox is not None and face_cut_frac>=0 and mode in ('wide','fullhead'):
        mask[cut_y:,:] = 0

    return mask

from contextlib import contextmanager
@contextmanager
def inference_ctx():
    try:
        with torch.inference_mode():
            yield
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

def choose_ref_face(img_pil: Image.Image) -> Image.Image:
    if isinstance(REF_FACE_SRC, str) and REF_FACE_SRC != "self":
        p = Path(REF_FACE_SRC)
        if p.exists():
            return Image.open(p).convert("RGB")
    return img_pil


img_paths = list_images(IMG_DIR)
if not img_paths:
    raise SystemExit(f"❗️이미지가 없습니다: {IMG_DIR}")

print(f"[INFO] 마스크 생성 대상: 총 {len(img_paths)}장 (기존 파일 포함 덮어쓰기)")
detector = mp_face.FaceDetection(model_selection=model_sel, min_detection_confidence=min_conf)

new_made = overwritten = 0
for p in img_paths:
    stem = Path(p).stem
    mask_path = MASK_DIR / f"{stem}_mask.png"
    existed = mask_path.exists()

    img = cv2.imread(str(p))
    if img is None:
        print("[WARN] cannot read:", p); continue

    h, w = img.shape[:2]
    res = detector.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    bbox = largest_face_bbox(res.detections, w, h) if res and res.detections else None

    m = make_mask(
        img, bbox,
        mode=mask_mode, shape=shape,
        ksize=ksize, dilate_px=dilate_px,
        face_cut_frac=face_cut_frac, thr=thr_bin
    )
    cv2.imwrite(str(mask_path), m)
    if existed: overwritten += 1
    else:       new_made += 1

detector.close()
print(f"[OK] 마스크 생성 완료 | 새로 생성: {new_made}개, 덮어쓴 파일: {overwritten}개")


prompt_style = "men_medium_sidepart_dense"  # 원하는 키로 바꾸세요.

PROMPTS = {
    # 남녀 공통: 중간 길이 + 높은 밀도 + 헤어라인/관자부 자연 채움
    "medium_dense_natural_v2": (
        "Ultra realistic portrait of the same person, medium-length natural hair, "
        "high density, thick hair, full hairline with subtle baby hairs, temple coverage, "
        "sideburns present, soft crown volume, individual hair strands, slight side part, "
        "no visible scalp, photorealistic, soft studio lighting, high detail"
    ),

    # 컬감/볼륨 강조(웨이브) — 스칼프 노출 방지 문구 포함
    "medium_wavy_dense_v2": (
        "Portrait of the same person, medium-length wavy hair, high density, thick hair, "
        "full hairline, temples covered, soft loose waves, natural volume around crown and sides, "
        "no visible scalp, fine strands, photoreal, high detail, soft lighting"
    ),

    # 남성 자연스러운 중간 길이 사이드 파트(짧은 컷 배제)
    "men_medium_sidepart_dense": (
        "Portrait of the same person, medium-length black hair with natural density and thickness, "
        "soft side part, hairline filled, temples covered, sideburns natural, subtle layering, "
        "no fade, no undercut, no visible scalp, photoreal, high detail"
    ),

    # 여성 보브 + 앞머리(이마 커버) — 풍성/볼륨 강조
    "women_bob_with_bangs_dense": (
        "Portrait of the same person, shoulder-length bob with light bangs, high density, thick hair, "
        "realistic hairline, natural temple coverage, soft volume, individual strands, "
        "no visible scalp, photoreal, soft lighting, high detail"
    ),
}

# 빡빡/짧은 컷/스칼프 노출을 강하게 금지하는 네거티브
NEGATIVE_COMMON = (
    "bald, shaved head, buzz cut, crew cut, skin fade, undercut, mohawk, "
    "receding hairline, thinning hair, high hairline, visible scalp, alopecia, patchy hair, "
    "hat, cap, helmet, wig, hairpiece, artificial hair, cartoon, painting, "
    "lowres, blurry, jpeg artifacts, watermark, text, extra face, deformed, duplicated face, "
    "overexposed, underexposed"
)

prompt = PROMPTS[prompt_style]
negative = NEGATIVE_COMMON



# A100 최적화
torch.backends.cuda.matmul.allow_tf32 = True
try:
    torch.set_float32_matmul_precision('high')
except Exception:
    pass

# CLIP 이미지 인코더 (ViT-H)
image_encoder = CLIPVisionModelWithProjection.from_pretrained(
    "h94/IP-Adapter",
    subfolder="models/image_encoder",
    torch_dtype=dtype,
)

# SDXL 인페인트 파이프라인
pipe = AutoPipelineForInpainting.from_pretrained(
    model_id,
    image_encoder=image_encoder,
    torch_dtype=dtype,
    use_safetensors=True,
).to(device)

# 스케줄러/옵션
pipe.scheduler = DPMSolverMultistepScheduler.from_config(
    pipe.scheduler.config, use_karras_sigmas=True
)
if hasattr(pipe, "enable_xformers_memory_efficient_attention"):
    try: pipe.enable_xformers_memory_efficient_attention()
    except: pass
if hasattr(pipe, "disable_attention_slicing"):
    try: pipe.disable_attention_slicing()
    except: pass
try:
    pipe.safety_checker = None
except:
    pass

# IP-Adapter Plus Face 가중치
pipe.load_ip_adapter(
    "h94/IP-Adapter",
    subfolder="sdxl_models",
    weight_name="ip-adapter-plus-face_sdxl_vit-h.safetensors",
)

# 어댑터 강도
try:
    pipe.set_ip_adapter_scale(faceid_scale)
except Exception:
    pipe.set_adapters(["ip_adapter"], [faceid_scale])

print("[READY] SDXL Inpaint + IP-Adapter Plus Face (ViT-H) loaded")


all_imgs = list_images(IMG_DIR)
if not all_imgs:
    raise SystemExit(f"❗️이미지가 없습니다: {IMG_DIR}")

OVERWRITE = False   # 이미 결과가 있으면 건너뛰기(False) / 항상 덮어쓰기(True)
PRINT_EVERY = 1     # 1=매 파일마다 로그
done = skipped = fail = 0

from time import time
t0 = time()
print(f"[INFO] 총 {len(all_imgs)}장 변환 시작")

with inference_ctx():
    for i, p in enumerate(all_imgs, 1):
        stem = Path(p).stem
        out_paths = [OUT_DIR / f"{stem}_hair_faceid_s{sd}.png" for sd in seeds]

        if (not OVERWRITE) and all(op.exists() for op in out_paths):
            skipped += 1
            if i % PRINT_EVERY == 0:
                elapsed = time() - t0
                print(f"[{i}/{len(all_imgs)}] {stem} -> SKIP | 완료:{done} 건너뜀:{skipped} 실패:{fail} | 경과:{elapsed:.1f}s", flush=True)
            continue

        status = "OK"
        try:
            img_p  = Image.open(p).convert("RGB")
            mpath  = MASK_DIR / f"{stem}_mask.png"
            if not mpath.exists():
                fail += 1
                status = "NO_MASK"
            else:
                mask_p = Image.open(mpath).convert("L")
                img_p, mask_p = resize_pair(img_p, mask_p, resize_long)
                ref_img = choose_ref_face(img_p)

                for sd in seeds:
                    rng = torch.Generator(device=device).manual_seed(sd)
                    out = pipe(
                        prompt=prompt,
                        negative_prompt=negative,
                        image=img_p,
                        mask_image=mask_p,
                        ip_adapter_image=ref_img,
                        guidance_scale=cfg,
                        num_inference_steps=steps,
                        strength=strength,
                        generator=rng
                    ).images[0]
                    out.save(OUT_DIR / f"{stem}_hair_faceid_s{sd}.png")
                done += 1
        except Exception as e:
            fail += 1
            status = f"ERR:{type(e).__name__}"

        if i % PRINT_EVERY == 0:
            elapsed = time() - t0
            print(f"[{i}/{len(all_imgs)}] {stem} -> {status} | 완료:{done} 건너뜀:{skipped} 실패:{fail} | 경과:{elapsed:.1f}s",
                  flush=True)

print(f"[DONE] 변환 종료 | 완료:{done} 건너뜀:{skipped} 실패:{fail}")



# 셀) 파일명에 'faceid' 포함 여부로 폴더 분할
from pathlib import Path
import shutil, os

# 원본 출력 폴더 (이전 셀에서 OUT_DIR을 쓰셨다면 그대로 사용)
try:
    SRC_DIR = OUT_DIR
except NameError:
    # OUT_DIR이 없다면 직접 지정하세요.
    SRC_DIR = Path("/content/drive/MyDrive/.../sd_inpaint_project/outputs/inpainted")

FACEID_DIR   = SRC_DIR / "faceid"
NOFACEID_DIR = SRC_DIR / "no_faceid"
FACEID_DIR.mkdir(parents=True, exist_ok=True)
NOFACEID_DIR.mkdir(parents=True, exist_ok=True)

OVERWRITE    = False   # True로 하면 대상 폴더에 같은 이름이 있을 때 덮어씀
PRINT_EVERY  = 50      # 진행 로그 주기

# SRC_DIR 최상위의 이미지 파일만 수집(하위 폴더 제외)
exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
files = [p for p in SRC_DIR.iterdir() if p.is_file() and p.suffix.lower() in exts]

moved_faceid = moved_plain = skipped = 0
for i, p in enumerate(files, 1):
    # 이미 faceid/no_faceid 폴더에 있는 건 건너뜀
    if p.parent in (FACEID_DIR, NOFACEID_DIR):
        skipped += 1
        continue

    dst_dir = FACEID_DIR if "faceid" in p.name.lower() else NOFACEID_DIR
    dst = dst_dir / p.name

    if dst.exists():
        if OVERWRITE:
            dst.unlink()
        else:
            # 이름 충돌 시 __dupN 접미사로 안전 이동
            base, ext = p.stem, p.suffix
            n = 1
            while True:
                cand = dst_dir / f"{base}__dup{n}{ext}"
                if not cand.exists():
                    dst = cand
                    break
                n += 1

    shutil.move(str(p), str(dst))

    if dst_dir is FACEID_DIR: moved_faceid += 1
    else: moved_plain += 1

    if i % PRINT_EVERY == 0:
        print(f"[{i}/{len(files)}] 진행… faceid:{moved_faceid}  plain:{moved_plain}  건너뜀:{skipped}", flush=True)

print(f"[DONE] 이동 완료 | faceid:{moved_faceid}  plain:{moved_plain}  건너뜀:{skipped} (총 처리:{len(files)})")
print(f"→ faceid 폴더:   {FACEID_DIR}")
print(f"→ no_faceid 폴더:{NOFACEID_DIR}")



# ⬇️ 최초 1회만 실행
# %pip install -q diffusers==0.29.2 transformers accelerate safetensors
# %pip install -q mediapipe==0.10.14 opencv-python pillow
# (선택) CUDA가 있다면 xformers 가속
# %pip install -q xformers


import os
from pathlib import Path
import random
import numpy as np
from PIL import Image, ImageDraw
import cv2

import torch
from diffusers import StableDiffusionXLInpaintPipeline

import mediapipe as mp


# 디바이스 자동 선택 (CUDA > MPS > CPU)
if torch.cuda.is_available():
    device = "cuda"
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print("Using device:", device)


# ✅ SDXL 인페인팅 (공개, 토큰 불필요) 로드용 교체 셀
from diffusers import StableDiffusionXLInpaintPipeline
import torch

# 디바이스 자동 선택 (이미 위에서 device가 있다면 재사용)
try:
    device
except NameError:
    if torch.cuda.is_available():
        device = "cuda"
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
print("Using device:", device)

# 🔁 공개 인페인트 가중치 (토큰 불필요) - 'diffusers' 조직 레포로 변경
MODEL_ID = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"

# CUDA면 float16, 그 외는 float32
dtype = torch.float16 if device == "cuda" else torch.float32

pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=dtype,
    use_safetensors=True,
)

# 디바이스 이동 + 메모리 세팅
if device == "cuda":
    pipe.to("cuda")
    pipe.enable_attention_slicing()
    # xformers 설치했다면 아래 주석 해제
    # pipe.enable_xformers_memory_efficient_attention()
elif device == "mps":
    pipe.to("mps")
else:
    pipe.to("cpu")

print("SDXL Inpaint loaded (public weights).")


img_path = "/content/bald_sample1.jpg"

# --- 프롬프트 ---
prompt = (
        "Portrait of the same person, medium-length black hair with natural density and thickness, "
        "soft side part, hairline filled, temples covered, sideburns natural, subtle layering, "
        "no fade, no undercut, no visible scalp, photoreal, high detail"
)
negative_prompt = (
    "bald, shaved head, buzz cut, crew cut, skin fade, undercut, mohawk, "
    "receding hairline, thinning hair, high hairline, visible scalp, alopecia, patchy hair, "
    "hat, cap, helmet, wig, hairpiece, artificial hair, cartoon, painting, "
    "lowres, blurry, jpeg artifacts, watermark, text, extra face, deformed, duplicated face, "
    "overexposed, underexposed"
)

# --- 하이퍼파라미터 ---
seed = 42
num_inference_steps = 30
guidance_scale = 5.0

# --- 입력 로드 & 마스크 생성 ---
os.makedirs("outputs", exist_ok=True)

orig_bgr = cv2.imread(img_path)
if orig_bgr is None:
    raise SystemExit(f"이미지를 찾을 수 없습니다: {img_path}")
h, w = orig_bgr.shape[:2]

bbox, eye_y = detect_face_and_eyes_bboxes(orig_bgr, min_conf=0.5, model_sel=1)
mask = make_hair_mask(
    orig_bgr,
    bbox=bbox,
    eye_center_y=eye_y,
    shape="ellipse",
    eye_guard_px=12,       # 눈 바로 위는 보호
    rect_scale=1.18,       # 좌우 확장 정도
    extend_top_ratio=0.38, # 두피쪽 위로 확장
    dilate_px=10,
    erode_px=3
)

# 디버그용 마스크 오버레이 저장
overlay = overlay_mask(orig_bgr, mask, alpha=0.45)
cv2.imwrite("outputs/debug_mask_overlay.jpg", overlay)

# Diffusers는 PIL 사용 & 8의 배수 크기 권장
input_pil = Image.fromarray(cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB))
mask_pil  = Image.fromarray(mask)  # 흰색=인페인트 영역

input_pil = to_multiple_of_8(input_pil, max_side=1024)
mask_pil  = mask_pil.resize(input_pil.size, Image.NEAREST)

# --- 생성 ---
generator = torch.Generator(device=device if device != "mps" else "cpu").manual_seed(seed)

result = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    image=input_pil,
    mask_image=mask_pil,
    guidance_scale=guidance_scale,
    num_inference_steps=num_inference_steps,
    generator=generator
)

out_img = result.images[0]
save_path = f"outputs/hair_result_seed{seed}.png"
out_img.save(save_path)

print("완료 ✅")
print("결과 이미지:", save_path)
print("마스크 확인:", "outputs/debug_mask_overlay.jpg")
display(out_img)



