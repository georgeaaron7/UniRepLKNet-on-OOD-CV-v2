# %% [markdown]
# # UniRepLKNet-P: controlled LarK activation ablation on OOD-CV-v2
#
# Faculty-requested extension: compare the original architecture with activation
# changes, using the same pretrained weights, splits, trainable layers, epochs,
# optimizer, head initialization, and three paired seeds. This is an exploratory
# final-stage architecture ablation, not a new activation function or SOTA claim.
# Model source: https://doi.org/10.1109/TPAMI.2025.3600702 (IEEE TPAMI 2025).
# Dataset source: https://doi.org/10.1109/TPAMI.2024.3462293 (IEEE TPAMI 2024).
#
# Only the two LarK blocks in stage 4 are modified and fine-tuned. Earlier stages
# and the final downsampling layer remain frozen in eval mode; their deterministic
# outputs are cached. This makes matched adaptation affordable on one Kaggle GPU.
# The original frozen-transfer study remains a separate experiment.
#
# Five conditions: original, SE ReLU→SiLU, SE sigmoid→hard-sigmoid, both SE changes,
# and FFN GELU→SiLU alone. Gate outputs stay within [0,1]. No other component is
# changed. SiLU and hard-sigmoid are existing functions, not newly invented here.
#
# Run All with Internet + GPU. About 1.5 GiB of cached activations is needed.
# All experiment computation is on Kaggle. Every result is generated from actual
# execution; negative results are retained. Selection uses validation only.

# %%
import subprocess
import sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "timm==1.0.31", "gdown==5.2.0"])

# %%
import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import random
import shutil
import time
import warnings
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import gdown
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import timm
import torch
from huggingface_hub import hf_hub_download
from IPython.display import FileLink, Markdown, display
from PIL import Image, ImageOps
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from tqdm.auto import tqdm

assert Path("/kaggle/working").is_dir(), "Execute on Kaggle."
assert torch.cuda.is_available(), "Enable the GPU setting, wait for it to apply, then start the session."
DEVICE = torch.device("cuda:0")
torch.set_num_threads(2)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

CFG = {"batch_size": 128, "cache_batch_size": 64, "num_workers": 2, "image_size": 224,
       "seeds": [42, 123, 2026], "epochs": 8, "backbone_lr": 1e-4, "head_lr": 1e-3,
       "weight_decay": 0.01, "clip_grad_norm": 1.0, "amp": True,
       "protocol": "stage4-activation-ablation-v1", "initial_probe_C": 1.0}
VARIANTS = {
    "original": {"se_hidden": "relu", "se_gate": "sigmoid", "ffn": "gelu"},
    "se_silu": {"se_hidden": "silu", "se_gate": "sigmoid", "ffn": "gelu"},
    "gate_hardsigmoid": {"se_hidden": "relu", "se_gate": "hardsigmoid", "ffn": "gelu"},
    "se_silu_gate_hardsigmoid": {"se_hidden": "silu", "se_gate": "hardsigmoid", "ffn": "gelu"},
    "ffn_silu": {"se_hidden": "relu", "se_gate": "sigmoid", "ffn": "silu"},
}
SOURCE = {
    "model_paper": "10.1109/TPAMI.2025.3600702",
    "dataset_paper": "10.1109/TPAMI.2024.3462293",
    "code_commit": "b5677d8fb0e7b8af61eac39c1bf02727f5afc1d5",
    "weight_repo": "DingXiaoH/UniRepLKNet",
    "weight_revision": "af190f72f79f02d3212ffacc6b1d221a1cb94632",
    "weight_file": "unireplknet_p_in1k_224_acc80.23.pth",
    "resnet_repo": "timm/resnet18.a1_in1k",
    "resnet_revision": "491b427b45c94c7fb0e78b5474cc919aff584bbf",
    "dataset_id": "1bOLZYmxw0H4oDBP_afdmsbMt5LRS_f17",
    "dataset_project": "https://genintel.de/ood-cv-v2.html",
}
CLASSES = ["aeroplane", "bicycle", "boat", "bus", "car", "chair", "diningtable", "motorbike", "sofa", "train"]
LABELS = np.arange(len(CLASSES))
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
OUT = Path("/kaggle/working/activation_study")
DATA = Path("/kaggle/temp/oodcv_tpami")
OUT.mkdir(exist_ok=True, parents=True)
DATA.mkdir(exist_ok=True, parents=True)
(OUT / "run_complete.json").unlink(missing_ok=True)
START = datetime.now(timezone.utc).isoformat()
T0 = time.perf_counter()
import copy
import math
import contextlib
import io
import torch.nn.functional as F
TEMP = Path("/kaggle/temp/activation_study")
TEMP.mkdir(parents=True, exist_ok=True)

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")

def stable_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()

ENV = {"started_utc": START, "python": sys.version, "gpu": torch.cuda.get_device_name(0),
       "gpu_memory_gib": torch.cuda.get_device_properties(0).total_memory / 2**30,
       "cuda": torch.version.cuda,
       "packages": {p: importlib.metadata.version(p) for p in
                    ["torch", "torchvision", "timm", "gdown", "numpy", "pandas", "scikit-learn", "Pillow"]}}
write_json(OUT / "config.json", {"experiment": CFG, "variants": VARIANTS, "sources": SOURCE, "classes": CLASSES})
write_json(OUT / "environment.json", ENV)
(OUT / "requirements-lock.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True))
display(pd.Series(ENV).to_frame("value"))


# %% [markdown]
# ## Fixed release audit and partitions
# Reuse the original exact-RGB audit, preserving test over validation over train.
# Training uses train; phase-1 labels select epoch and architecture. Phase-2 is
# used after selection. Shifted validation labels are available, so this is not
# source-only domain generalization. Phase-2 was already studied in the earlier
# project: this extension is exploratory, not a fresh confirmatory benchmark.

# %%
archive = DATA / "OOD-CV-Cls.zip"
if not all((DATA / p / "labels.csv").is_file() for p in ["train", "phase-1", "phase-2"]):
    if not archive.is_file() or not zipfile.is_zipfile(archive):
        archive.unlink(missing_ok=True)
        result = gdown.download(id=SOURCE["dataset_id"], output=str(archive), quiet=False)
        assert result and zipfile.is_zipfile(archive), "Download failed: attach the official OOD-CV-Cls release under /kaggle/input."
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            assert (DATA / item.filename).resolve().is_relative_to(DATA.resolve())
        z.extractall(DATA)
archive_hash = None
if archive.is_file():
    with archive.open("rb") as f:
        archive_hash = hashlib.file_digest(f, "sha256").hexdigest()

records, nuisance_map, duplicate_annotation_rows, unreferenced_image_files = [], {}, {}, {}
for phase, split in [("train", "train"), ("phase-1", "validation"), ("phase-2", "test")]:
    phase_root = DATA / phase
    labels_table = pd.read_csv(phase_root / "labels.csv")
    assert {"imgs", "labels"}.issubset(labels_table.columns)
    # The official train CSV repeats 39 identical annotation rows. Record these
    # and keep each filename once; conflicting filename labels still stop the run.
    assert labels_table.groupby("imgs").labels.nunique().max() == 1
    duplicate_annotation_rows[phase] = int(labels_table.duplicated("imgs").sum())
    labels_table[labels_table.duplicated("imgs", keep=False)].to_csv(OUT / f"duplicate_annotation_rows_{phase}.csv", index=False)
    labels_table = labels_table.drop_duplicates("imgs").reset_index(drop=True)
    assert set(labels_table.labels) == set(CLASSES)
    candidates = {}
    for path in phase_root.rglob("*"):
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            assert path.name not in candidates, f"Ambiguous duplicate filename in release: {path.name}"
            candidates[path.name] = path
    assert set(labels_table.imgs).issubset(candidates), f"Missing labeled images in {phase}"
    # Use only filenames explicitly listed by the authors' CSV. The train
    # archive also contains 92 image files not referenced by that CSV.
    unused = sorted(set(candidates) - set(labels_table.imgs))
    unreferenced_image_files[phase] = len(unused)
    write_json(OUT / f"unreferenced_image_files_{phase}.json", unused)
    nuisance_file = phase_root / "nuisance2filenames.json"
    if nuisance_file.exists():
        nuisance_map[split] = json.loads(nuisance_file.read_text())
    for row in tqdm(labels_table.itertuples(index=False), total=len(labels_table), desc=f"Audit {phase}"):
        path = candidates[row.imgs]
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
            pixel_hash = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
        records.append({"path": str(path), "relative_path": str(path.relative_to(DATA)),
                        "filename": path.name, "class_name": row.labels,
                        "label": CLASS_TO_IDX[row.labels], "split": split, "pixel_sha256": pixel_hash})

raw_manifest = pd.DataFrame(records)
ambiguous = raw_manifest.groupby("pixel_sha256").label.nunique()
bad_hashes = set(ambiguous[ambiguous > 1].index)
raw_manifest[raw_manifest.pixel_sha256.isin(bad_hashes)].to_csv(OUT / "ambiguous_exact_duplicates.csv", index=False)
raw_manifest[raw_manifest.duplicated("pixel_sha256", keep=False)].to_csv(OUT / "exact_duplicate_groups.csv", index=False)
clean = raw_manifest[~raw_manifest.pixel_sha256.isin(bad_hashes)].copy()
clean["priority"] = clean.split.map({"test": 0, "validation": 1, "train": 2})
manifest = clean.sort_values(["priority", "relative_path"]).drop_duplicates("pixel_sha256").drop(columns="priority")
manifest = manifest.sort_values(["split", "relative_path"]).reset_index(drop=True)
manifest["image_id"] = np.arange(len(manifest))
manifest.to_csv(OUT / "manifest.csv", index=False)
counts = pd.DataFrame({"released": raw_manifest.groupby("split").size(), "evaluated": manifest.groupby("split").size()})
counts.to_csv(OUT / "split_counts.csv")
MANIFEST_HASH = stable_hash(manifest[["relative_path", "label", "split", "pixel_sha256"]].to_dict("records"))
AUDIT = {"archive_sha256": archive_hash, "manifest_sha256": MANIFEST_HASH,
         "duplicate_annotation_rows": duplicate_annotation_rows,
         "unreferenced_image_files": unreferenced_image_files,
         "released_images": len(raw_manifest), "evaluated_images": len(manifest),
         "excluded_ambiguous_images": int(raw_manifest.pixel_sha256.isin(bad_hashes).sum()),
         "removed_total_images": len(raw_manifest) - len(manifest),
         "counts": counts.to_dict("index")}
write_json(OUT / "data_audit.json", AUDIT)
write_json(OUT / "nuisance_groups.json", nuisance_map)
y = manifest.label.to_numpy()
SPLIT = {s: manifest.index[manifest.split == s].to_numpy() for s in ["train", "validation", "test"]}
assert all(set(y[ids]) == set(LABELS) for ids in SPLIT.values())
display(counts)
print(AUDIT)

# %% [markdown]
# ## Model code, exact changes, and implementation checks
# The sigmoid is a functional call in the official SE forward method, so a
# recursive replacement of nn.Sigmoid would silently miss it. We replace the SE
# forward explicitly while preserving all convolution weights and state keys.
# GRN, residuals, kernel sizes, BN, and the stem GELU remain unchanged. Training
# uses the unfused checkpoint architecture; no irreversible inference fusion.

# %%
code_url = f"https://raw.githubusercontent.com/AILab-CVC/UniRepLKNet/{SOURCE['code_commit']}/unireplknet.py"
response = requests.get(code_url, timeout=30)
response.raise_for_status()
code_path = OUT / "official_unireplknet.py"
code_path.write_bytes(response.content)
SOURCE["code_sha256"] = hashlib.sha256(response.content).hexdigest()
spec = importlib.util.spec_from_file_location("official_activation_reference", code_path)
official = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = official
spec.loader.exec_module(official)
checkpoint_path = hf_hub_download(repo_id=SOURCE["weight_repo"], revision=SOURCE["weight_revision"],
                                  filename=SOURCE["weight_file"])
weights = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
with contextlib.redirect_stdout(io.StringIO()):
    reference = official.unireplknet_p(in_1k_pretrained=False, attempt_use_lk_impl=False)
reference.load_state_dict(weights.get("model", weights), strict=True)
reference.eval().requires_grad_(False)
del weights

class AblationSE(torch.nn.Module):
    def __init__(self, old, hidden, gate):
        super().__init__()
        self.down, self.up = copy.deepcopy(old.down), copy.deepcopy(old.up)
        self.input_channels = old.input_channels
        self.nonlinear = torch.nn.ReLU() if hidden == "relu" else torch.nn.SiLU()
        self.hidden_kind, self.gate_kind = hidden, gate
        self.collect = False
        self.observations = []

    def forward(self, inputs):
        hidden = self.down(F.adaptive_avg_pool2d(inputs, 1))
        logits = self.up(self.nonlinear(hidden))
        gates = torch.sigmoid(logits) if self.gate_kind == "sigmoid" else F.hardsigmoid(logits)
        if self.collect:
            h, z, g = hidden.detach().float(), logits.detach().float(), gates.detach().float()
            hs = torch.sigmoid(h)
            hd = (h > 0).float() if self.hidden_kind == "relu" else hs * (1 + h * (1 - hs))
            gd = g * (1 - g) if self.gate_kind == "sigmoid" else ((z > -3) & (z < 3)).float() / 6
            self.observations.append({"n_hidden": h.numel(), "n_gate": g.numel(),
                "hidden_nonpositive": (h <= 0).sum().item(),
                "hidden_abs_derivative_sum": hd.abs().sum().item(),
                "gate_sum": g.sum().item(), "gate_square_sum": g.square().sum().item(),
                "gate_low": (g < .05).sum().item(), "gate_high": (g > .95).sum().item(),
                "gate_abs_derivative_sum": gd.abs().sum().item()})
        return inputs * gates

class Tail(torch.nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.stage = copy.deepcopy(backbone.stages[3])
        self.norm = copy.deepcopy(backbone.norm)
        self.head = torch.nn.Linear(512, len(CLASSES))

    def features(self, x):
        return F.normalize(self.norm(self.stage(x).mean(dim=(-2, -1))).float(), dim=-1)

    def forward(self, x):
        return self.head(self.features(x))

seed_everything(42)
template = Tail(reference).eval()
assert len(template.stage) == 2
assert all(isinstance(b.dwconv, official.DilatedReparamBlock) for b in template.stage)

def make_tail(variant):
    model = copy.deepcopy(template)
    cfg = VARIANTS[variant]
    changed = []
    for i, block in enumerate(model.stage):
        block.se = AblationSE(block.se, cfg["se_hidden"], cfg["se_gate"])
        if cfg["ffn"] == "silu":
            block.act[0] = torch.nn.SiLU()
        changed.append({"block": f"stages.3.{i}", **cfg})
    model.requires_grad_(True)
    return model, changed

checks = {}
sample = torch.randn(2, 512, 7, 7)
original, _ = make_tail("original")
with torch.no_grad():
    torch.testing.assert_close(original.eval()(sample), template(sample), atol=1e-6, rtol=1e-5)
checks["original_wrapper_equivalent"] = True
parameter_count = sum(p.numel() for p in template.parameters())
for variant in VARIANTS:
    tail, changed = make_tail(variant)
    assert sum(p.numel() for p in tail.parameters()) == parameter_count
    assert tail.state_dict().keys() == template.state_dict().keys()
    assert all(torch.equal(tail.state_dict()[k], v) for k, v in template.state_dict().items())
    logits = tail(sample)
    F.cross_entropy(logits, torch.tensor([0, 1])).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in tail.parameters())
    checks[variant] = {"identical_initial_tensors": True, "finite_backward": True,
                       "trainable_parameters": parameter_count, "sites": changed}
gate_check = F.hardsigmoid(torch.tensor([-10., -3., 0., 3., 10.]))
torch.testing.assert_close(gate_check, torch.tensor([0., 0., .5, 1., 1.]))
write_json(OUT / "implementation_checks.json", checks)
print("ARCHITECTURE CHECKS PASSED", parameter_count, "trainable parameters per condition")
del original, tail, sample

# %% [markdown]
# ## Freeze and cache the common prefix
# Cache the output of downsample_layers[3], immediately before stage 4. Every
# condition sees identical deterministic crops and prefix activations. Caches
# use float16 and stay in temporary storage. No image augmentation is applied;
# this compute-saving choice is shared by all conditions and limits scope.

# %%
TRANSFORM = transforms.Compose([
    transforms.Resize(256, interpolation=InterpolationMode.BICUBIC),
    transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize(mean=(.485, .456, .406), std=(.229, .224, .225)),
])
PREPROCESSING = {"resize_shorter_side": 256, "center_crop": 224, "interpolation": "bicubic",
                 "mean": [.485, .456, .406], "std": [.229, .224, .225],
                 "prefix_dtype": "float16", "feature_normalization": "l2"}
class Images(Dataset):
    def __len__(self):
        return len(manifest)
    def __getitem__(self, index):
        with Image.open(manifest.iloc[index].path) as im:
            return TRANSFORM(ImageOps.exif_transpose(im).convert("RGB"))

def prefix_forward(model, x):
    for i in range(3):
        x = model.stages[i](model.downsample_layers[i](x))
    return model.downsample_layers[3](x)

cache_identity = {"source": SOURCE, "manifest": MANIFEST_HASH, "preprocessing": PREPROCESSING,
                  "packages": ENV["packages"]}
CACHE_HASH = stable_hash(cache_identity)
cache_file = TEMP / f"prefix_{CACHE_HASH[:16]}.npy"
cache_meta = cache_file.with_suffix(".json")
if not cache_file.exists() or not cache_meta.exists():
    reference.to(DEVICE)
    cache = np.lib.format.open_memmap(cache_file, mode="w+", dtype=np.float16,
                                     shape=(len(manifest), 512, 7, 7))
    loader = DataLoader(Images(), batch_size=CFG["cache_batch_size"], shuffle=False,
                        num_workers=CFG["num_workers"], pin_memory=True)
    began, offset = time.perf_counter(), 0
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for batch in tqdm(loader, desc="Common frozen prefix"):
            value = prefix_forward(reference, batch.to(DEVICE, non_blocking=True))
            cache[offset:offset + len(batch)] = value.cpu().numpy()
            offset += len(batch)
    cache.flush()
    assert offset == len(manifest)
    write_json(cache_meta, {"identity": cache_identity, "seconds": time.perf_counter() - began})
    del cache
assert json.loads(cache_meta.read_text())["identity"] == cache_identity
# At most ~1.5 GiB for this release; keep the common cache on GPU for fast repeats.
LATENTS = torch.from_numpy(np.load(cache_file)).to(DEVICE)
assert LATENTS.shape == (len(manifest), 512, 7, 7) and torch.isfinite(LATENTS).all()
reference.cpu()
gc.collect()
torch.cuda.empty_cache()
write_json(OUT / "prefix_cache.json", {"identity": cache_identity, "shape": list(LATENTS.shape),
                                      "seconds": json.loads(cache_meta.read_text())["seconds"]})
# Validate cached split execution against the unchanged network before adaptation.
reference.to(DEVICE)
one = Images()[0].unsqueeze(0).to(DEVICE)
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
    direct_prefix = prefix_forward(reference, one)
    torch.testing.assert_close(direct_prefix, LATENTS[:1].to(direct_prefix.dtype), atol=.02, rtol=.02)
    a = F.normalize(reference.norm(reference.stages[3](direct_prefix).mean((-2, -1))).float(), dim=-1)
    tail_check = copy.deepcopy(template).eval().to(DEVICE)
    b = tail_check.features(LATENTS[:1])
    torch.testing.assert_close(a, b, atol=.002, rtol=.02)
reference.cpu()
del reference, one, a, b, tail_check
gc.collect()
torch.cuda.empty_cache()
checks["cached_prefix_and_tail_equivalence"] = True
write_json(OUT / "implementation_checks.json", checks)
print("COMMON PREFIX READY", tuple(LATENTS.shape))

# %% [markdown]
# ## Shared head initialization and locked training protocol
# A balanced logistic regression (C=1) fitted only on original training features
# initializes the same normalized linear head for all variants and seeds. This
# avoids attributing recovery from an untrained classifier to an activation.
# C=1 matches the previous selected frozen probe; it is fixed for this extension.
# All last-stage weights, normalization, and head are fine-tuned for eight epochs
# with AdamW, identical paired batch orders, cosine decay, and clipped gradients.
# Earlier prefix parameters and running statistics are never trained.

# %%
@torch.inference_mode()
def feature_matrix(model, ids):
    chunks = []
    model.eval()
    for start in range(0, len(ids), CFG["batch_size"]):
        with torch.autocast("cuda", dtype=torch.float16):
            chunks.append(model.features(LATENTS[ids[start:start+CFG["batch_size"]]]).cpu().numpy())
    return np.concatenate(chunks)

base = copy.deepcopy(template).eval().to(DEVICE)
train_features = feature_matrix(base, SPLIT["train"])
probe = LogisticRegression(C=CFG["initial_probe_C"], class_weight="balanced", max_iter=3000, tol=1e-4)
with threadpool_limits(limits=2), warnings.catch_warnings():
    warnings.simplefilter("error", ConvergenceWarning)
    probe.fit(train_features, y[SPLIT["train"]])
with torch.no_grad():
    template.head.weight.copy_(torch.from_numpy(probe.coef_).float())
    template.head.bias.copy_(torch.from_numpy(probe.intercept_).float())
del base, probe, train_features
counts_train = np.bincount(y[SPLIT["train"]], minlength=len(CLASSES))
CLASS_WEIGHTS = torch.tensor(len(SPLIT["train"]) / (len(CLASSES) * counts_train),
                             dtype=torch.float32, device=DEVICE)
Y_GPU = torch.tensor(y, dtype=torch.long, device=DEVICE)
RUN_IDENTITY = {"config": CFG, "variants": VARIANTS, "source": SOURCE,
                "manifest": MANIFEST_HASH, "preprocessing": PREPROCESSING,
                "environment": ENV["packages"], "shared_head": stable_hash(template.head.weight.tolist())}
RUN_HASH = stable_hash(RUN_IDENTITY)
write_json(OUT / "locked_protocol.json", {"sha256": RUN_HASH, "identity": RUN_IDENTITY,
    "test_used_for_selection": False, "previous_test_results_known": True,
    "selection_rule": "highest mean best-epoch phase-1 macro-F1 across three seeds; ties keep earlier condition"})

def score_dict(truth, pred):
    return {"accuracy": float(accuracy_score(truth, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(truth, pred)),
            "macro_f1": float(f1_score(truth, pred, labels=LABELS, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(truth, pred, labels=LABELS, average="weighted", zero_division=0))}

@torch.inference_mode()
def predict_tail(model, ids):
    model.eval()
    chunks = []
    for start in range(0, len(ids), CFG["batch_size"]):
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(LATENTS[ids[start:start+CFG["batch_size"]]])
        chunks.append(logits.float().softmax(-1).cpu().numpy())
    prob = np.concatenate(chunks)
    assert np.isfinite(prob).all()
    return prob.argmax(-1), prob

def checkpoint_for(variant, seed):
    return TEMP / f"{RUN_HASH[:12]}_{variant}_{seed}.pt"

def train_condition(variant, seed):
    saved = checkpoint_for(variant, seed)
    meta_file = saved.with_suffix(".json")
    if saved.exists() and meta_file.exists():
        meta = json.loads(meta_file.read_text())
        assert meta["run_hash"] == RUN_HASH
        print("RESUMED", variant, seed, flush=True)
        return meta
    seed_everything(seed)
    model, sites = make_tail(variant)
    model.to(DEVICE)
    optimizer = torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters() if not n.startswith("head.")], "lr": CFG["backbone_lr"]},
        {"params": model.head.parameters(), "lr": CFG["head_lr"]}], weight_decay=CFG["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=CFG["amp"])
    rng = np.random.default_rng(seed)
    history, best, best_epoch = [], -np.inf, None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    began = time.perf_counter()
    for epoch in range(1, CFG["epochs"] + 1):
        model.train()
        order = rng.permutation(SPLIT["train"])
        loss_sum, gradient_sum, seen, steps = 0., 0., 0, 0
        epoch_start = time.perf_counter()
        for start in range(0, len(order), CFG["batch_size"]):
            ids = order[start:start+CFG["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=CFG["amp"]):
                logits = model(LATENTS[ids])
                loss = F.cross_entropy(logits.float(), Y_GPU[ids], weight=CLASS_WEIGHTS)
            assert torch.isfinite(loss)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["clip_grad_norm"], error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * len(ids)
            gradient_sum += grad.item()
            steps += 1
            seen += len(ids)
        pred, _ = predict_tail(model, SPLIT["validation"])
        validation = score_dict(y[SPLIT["validation"]], pred)
        item = {"variant": variant, "seed": seed, "epoch": epoch,
                "train_loss": loss_sum / seen, "mean_gradient_norm_before_clip": gradient_sum / steps,
                "validation_macro_f1": validation["macro_f1"], "validation_accuracy": validation["accuracy"],
                "seconds": time.perf_counter() - epoch_start, "backbone_lr": optimizer.param_groups[0]["lr"]}
        history.append(item)
        if validation["macro_f1"] > best:
            best, best_epoch = validation["macro_f1"], epoch
            torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "variant": variant, "seed": seed, "run_hash": RUN_HASH}, saved)
        scheduler.step()
        print(json.dumps(item), flush=True)
        pd.DataFrame(history).to_csv(OUT / f"history_{variant}_{seed}.csv", index=False)
    torch.cuda.synchronize()
    meta = {"variant": variant, "seed": seed, "run_hash": RUN_HASH, "best_epoch": best_epoch,
            "validation_macro_f1": best, "training_seconds": time.perf_counter() - began,
            "peak_allocated_gpu_gib": torch.cuda.max_memory_allocated() / 2**30,
            "trainable_parameters": sum(p.numel() for p in model.parameters()), "sites": sites}
    write_json(meta_file, meta)
    del model, optimizer, scaler
    gc.collect()
    torch.cuda.empty_cache()
    return meta

# %% [markdown]
# ## Matched training runs (test data is not scored here)
# The run order is rotated across seeds. Every condition within a seed starts
# from byte-identical parameter tensors and sees the same minibatch permutation.
# Epoch choice uses validation macro-F1. Interrupted completed runs can resume
# only with matching protocol/cache/source identities.

# %%
training_rows = []
variant_order = list(VARIANTS)
for position, seed in enumerate(CFG["seeds"]):
    order = variant_order[position:] + variant_order[:position]
    for variant in order:
        training_rows.append(train_condition(variant, seed))
        pd.DataFrame(training_rows).drop(columns="sites").to_csv(OUT / "training_runs.csv", index=False)
training = pd.DataFrame(training_rows)
assert len(training) == len(VARIANTS) * len(CFG["seeds"])
validation_summary = training.groupby("variant").validation_macro_f1.mean().reindex(variant_order)
recommended = validation_summary.idxmax()
write_json(OUT / "selection_locked_before_test.json", {
    "run_hash": RUN_HASH, "variant": recommended,
    "selected_by": "mean phase-1 validation macro-F1 only", "means": validation_summary.to_dict(),
    "locked_utc": datetime.now(timezone.utc).isoformat()})
print("VALIDATION SELECTION LOCKED:", recommended, flush=True)
display(validation_summary.to_frame("mean_validation_macro_f1"))

# %% [markdown]
# ## Held-out comparisons, gate diagnostics, and timing
# Score every predeclared condition after validation selection is locked. Report
# every result; do not choose a different architecture based on phase-2. Compute
# gate diagnostics on phase-1 validation, including derivative proxies rather
# than claiming that a curve alone establishes the cause of a score difference.

# %%
test_rows, prediction_rows, per_class_rows, nuisance_rows, diagnostic_rows, latency_rows = [], [], [], [], [], []
TEST_PREDICTIONS = {}
for item in training_rows:
    variant, seed = item["variant"], item["seed"]
    state = torch.load(checkpoint_for(variant, seed), map_location="cpu", weights_only=True)
    assert state["run_hash"] == RUN_HASH
    model, _ = make_tail(variant)
    model.load_state_dict(state["state_dict"], strict=True)
    model.eval().to(DEVICE)
    pred, prob = predict_tail(model, SPLIT["test"])
    TEST_PREDICTIONS[(variant, seed)] = pred
    row = {"variant": variant, "seed": seed, "best_epoch": item["best_epoch"],
           "validation_macro_f1": item["validation_macro_f1"], **score_dict(y[SPLIT["test"]], pred)}
    test_rows.append(row)
    frame = manifest.iloc[SPLIT["test"]][["image_id", "relative_path", "filename", "label", "class_name"]].copy()
    frame["variant"], frame["seed"], frame["prediction"] = variant, seed, pred
    frame["confidence"] = prob.max(-1)
    for c, name in enumerate(CLASSES):
        frame[f"prob_{name}"] = prob[:, c]
    prediction_rows.append(frame)
    report_class = classification_report(y[SPLIT["test"]], pred, labels=LABELS,
                                          target_names=CLASSES, output_dict=True, zero_division=0)
    for name in CLASSES:
        per_class_rows.append({"variant": variant, "seed": seed, "class": name, **report_class[name]})
    for nuisance, files in nuisance_map.get("test", {}).items():
        mask = frame.filename.isin(files).to_numpy()
        if mask.any():
            nuisance_rows.append({"variant": variant, "seed": seed, "nuisance": nuisance,
                                  "n_test": int(mask.sum()), "accuracy": float((pred[mask] == frame.label.to_numpy()[mask]).mean())})
    for block in model.stage:
        block.se.collect = True
        block.se.observations = []
    predict_tail(model, SPLIT["validation"])
    for i, block in enumerate(model.stage):
        obs = pd.DataFrame(block.se.observations).sum()
        mean = obs.gate_sum / obs.n_gate
        diagnostic_rows.append({"variant": variant, "seed": seed, "block": f"stage4.{i}",
            "gate_mean": mean, "gate_std": math.sqrt(max(0., obs.gate_square_sum / obs.n_gate - mean**2)),
            "gate_below_005": obs.gate_low / obs.n_gate, "gate_above_095": obs.gate_high / obs.n_gate,
            "gate_mean_abs_derivative": obs.gate_abs_derivative_sum / obs.n_gate,
            "hidden_nonpositive_fraction": obs.hidden_nonpositive / obs.n_hidden,
            "hidden_mean_abs_derivative": obs.hidden_abs_derivative_sum / obs.n_hidden})
        block.se.collect = False
        block.se.observations = []
    if seed == CFG["seeds"][0]:
        batch = LATENTS[SPLIT["validation"][:CFG["batch_size"]]]
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            for _ in range(5):
                model(batch)
            torch.cuda.synchronize()
            began = time.perf_counter()
            for _ in range(30):
                model(batch)
            torch.cuda.synchronize()
        latency_rows.append({"variant": variant, "stage4_ms_per_image": (time.perf_counter()-began)*1000/(30*len(batch)),
                             "batch_size": len(batch), "scope": "cached stage4 + norm + head; prefix and transfers excluded"})
        if variant == recommended:
            torch.save({**state, "sources": SOURCE, "preprocessing": PREPROCESSING,
                        "classes": CLASSES, "variant_config": VARIANTS[variant]}, OUT / "selected_stage4_seed42.pt")
    print("HELD-OUT", json.dumps(row), flush=True)
    del model, state
    gc.collect()
    torch.cuda.empty_cache()
metrics = pd.DataFrame(test_rows)
predictions = pd.concat(prediction_rows, ignore_index=True)
nuisances = pd.DataFrame(nuisance_rows)
diagnostics = pd.DataFrame(diagnostic_rows)
latencies = pd.DataFrame(latency_rows)
metrics.to_csv(OUT / "test_metrics.csv", index=False)
predictions.to_csv(OUT / "test_predictions.csv", index=False)
pd.DataFrame(per_class_rows).to_csv(OUT / "per_class_metrics.csv", index=False)
nuisances.to_csv(OUT / "nuisance_accuracy.csv", index=False)
diagnostics.to_csv(OUT / "validation_gate_diagnostics.csv", index=False)
latencies.to_csv(OUT / "stage4_latency.csv", index=False)
summary = metrics.groupby("variant")[["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"]].agg(["mean", "std"])
summary = summary.reindex(variant_order)
summary.to_csv(OUT / "test_summary.csv")
paired = metrics.pivot(index="seed", columns="variant", values="macro_f1")
differences = paired.subtract(paired.original, axis=0) * 100
differences.to_csv(OUT / "paired_macro_f1_differences_pp.csv")
# Conditional paired-image interval across the fixed three trained seed pairs.
# It does not cover capture-group dependence or training-population uncertainty.
rng = np.random.default_rng(2026)
bootstrap_rows = []
truth = y[SPLIT["test"]]
base_correct = np.stack([TEST_PREDICTIONS[("original", s)] == truth for s in CFG["seeds"]])
for variant in variant_order[1:]:
    correct = np.stack([TEST_PREDICTIONS[(variant, s)] == truth for s in CFG["seeds"]])
    image_delta = (correct.astype(float) - base_correct).mean(axis=0)
    draws = np.array([image_delta[rng.integers(len(truth), size=len(truth))].mean() for _ in range(2000)]) * 100
    bootstrap_rows.append({"variant": variant, "accuracy_gain_pp": image_delta.mean()*100,
        "conditional_image_ci_low_pp": float(np.quantile(draws, .025)),
        "conditional_image_ci_high_pp": float(np.quantile(draws, .975)),
        "macro_f1_gain_mean_pp": float(differences[variant].mean()),
        "macro_f1_gain_seed_sd_pp": float(differences[variant].std(ddof=1))})
bootstrap = pd.DataFrame(bootstrap_rows)
bootstrap.to_csv(OUT / "paired_comparisons.csv", index=False)
# A 2x2 SE factorial contrast distinguishes combined effects from single changes.
factorial = paired["se_silu_gate_hardsigmoid"] - paired.se_silu - paired.gate_hardsigmoid + paired.original
write_json(OUT / "se_interaction.json", {"macro_f1_interaction_pp_by_seed": (factorial*100).to_dict(),
                                       "mean_pp": float(factorial.mean()*100), "sd_pp": float(factorial.std()*100)})
display(summary * 100)
display(bootstrap)

# %% [markdown]
# ## Figures and measured report
# Existing activation functions do not guarantee improvement by being newer.
# SiLU has a smooth response and nonzero derivative for many negative inputs,
# unlike ReLU, but GELU already shares those properties. Hard-sigmoid is linear
# with slope 1/6 inside (-3,3) and flat outside; sigmoid has derivative g(1-g).
# These are hypotheses to compare with measured diagnostics and learning curves.

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
x = torch.linspace(-6, 6, 1000, requires_grad=True)
for name, fn in [("ReLU", F.relu), ("SiLU", F.silu), ("GELU", F.gelu),
                 ("sigmoid gate", torch.sigmoid), ("hard-sigmoid gate", F.hardsigmoid)]:
    value = fn(x)
    derivative = torch.autograd.grad(value.sum(), x)[0]
    axes[0].plot(x.detach(), value.detach(), label=name)
    axes[1].plot(x.detach(), derivative.detach(), label=name)
for ax, title in zip(axes, ["Activation responses", "Local derivatives"]):
    ax.set(xlabel="Input", title=title)
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "activation_curves.png", dpi=170)
plt.show()
plt.close(fig)

history = pd.concat([pd.read_csv(OUT / f"history_{v}_{s}.csv") for v in VARIANTS for s in CFG["seeds"]])
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for variant in variant_order:
    part = history[history.variant == variant].groupby("epoch")
    for ax, metric in zip(axes, ["validation_macro_f1", "train_loss"]):
        mean, sd = part[metric].mean(), part[metric].std()
        ax.plot(mean.index, mean, label=variant)
        ax.fill_between(mean.index, mean-sd, mean+sd, alpha=.1)
axes[0].set(ylabel="Validation macro-F1", xlabel="Epoch", title="Paired-seed learning curves (mean ± SD)")
axes[1].set(ylabel="Training cross-entropy", xlabel="Epoch")
axes[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "learning_curves.png", dpi=170)
plt.show()
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 4.5))
means = summary[("macro_f1", "mean")] * 100
sds = summary[("macro_f1", "std")] * 100
ax.bar(variant_order, means, yerr=sds, capsize=5)
ax.set(ylabel="Test macro-F1 (%)", title="Original vs activation variants: 3 paired seeds (mean ± SD)")
ax.tick_params(axis="x", rotation=20)
fig.tight_layout()
fig.savefig(OUT / "architecture_comparison.png", dpi=170)
plt.show()
plt.close(fig)

if len(nuisances):
    pivot = nuisances.groupby(["nuisance", "variant"]).accuracy.mean().unstack().reindex(columns=variant_order)*100
    ax = pivot.plot.bar(figsize=(12, 5), ylabel="Test accuracy (%)", title="Released nuisance groups: three-seed mean")
    ax.legend(fontsize=7)
    ax.figure.tight_layout()
    ax.figure.savefig(OUT / "nuisance_comparison.png", dpi=160)
    plt.show()
    plt.close(ax.figure)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, variant in zip(axes, ["original", recommended]):
    cm = sum(confusion_matrix(truth, TEST_PREDICTIONS[(variant, s)], labels=LABELS) for s in CFG["seeds"])
    ax.imshow(cm / cm.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(LABELS, CLASSES, rotation=70, ha="right", fontsize=8)
    ax.set_yticks(LABELS, CLASSES, fontsize=8)
    ax.set(title=variant + " (three-seed pooled counts)", xlabel="Predicted", ylabel="True")
fig.tight_layout()
fig.savefig(OUT / "confusion_comparison.png", dpi=160)
plt.show()
plt.close(fig)

def md_table(frame):
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |", "|" + "---|"*len(frame.columns)]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v) for v in row) + " |")
    return "\n".join(lines)

table = pd.DataFrame({"variant": variant_order,
    "accuracy_mean_pct": summary[("accuracy", "mean")].to_numpy()*100,
    "accuracy_sd_pp": summary[("accuracy", "std")].to_numpy()*100,
    "macro_f1_mean_pct": means.to_numpy(), "macro_f1_sd_pp": sds.to_numpy()})
selected_delta = float(differences[recommended].mean())
outcome = "improved" if selected_delta > 0 else "did not improve"
report = f"""# UniRepLKNet-P LarK activation ablation on OOD-CV-v2

Run started: {START}. Generated: {datetime.now(timezone.utc).isoformat()}.
Protocol hash: `{RUN_HASH}`. Manifest hash: `{MANIFEST_HASH}`.

## Faculty-requested contribution
We implement and test a controlled final-stage architecture modification of the
existing UniRepLKNet-P model on the existing OOD-CV-v2 classification release.
Model source: IEEE TPAMI 2025, https://doi.org/10.1109/TPAMI.2025.3600702.
Dataset source: IEEE TPAMI 2024, https://doi.org/10.1109/TPAMI.2024.3462293.
The contribution is the scoped architecture adaptation and ablation evidence,
not invention of SiLU, hard-sigmoid, SE, or a generally superior activation.
Targeted searches on 27 November 2026 identified no direct prior report of this
exact stage-4 ablation on OOD-CV-v2. This does not prove global novelty.

## Original and modified architecture
Each original LarK block contains dilated depthwise convolution, BN, SE with
ReLU and sigmoid gating, and an FFN with GELU followed by GRN. We modify only
the two final-stage LarK blocks. Earlier blocks and stem activations are unchanged.
The official sigmoid is functional (`F.sigmoid`), so explicit SE-forward
replacement is required. State keys and all learned tensor shapes are preserved.

{md_table(pd.DataFrame(VARIANTS).T.reset_index(names='variant'))}

All conditions have {parameter_count:,} trainable stage-4/norm/head parameters.
Implementation checks verify baseline equivalence, identical starting tensors,
equal parameter counts, bounded gates, finite backward gradients, and cached
prefix equivalence. These are saved in `implementation_checks.json`.

## Matched experimental protocol
The exact-duplicate audit retained {len(SPLIT['train'])} train, {len(SPLIT['validation'])}
validation and {len(SPLIT['test'])} test images. The same release handling as the
previous experiment is used: repeated CSV rows are counted once, unreferenced
images are unused, and exact RGB duplicates prioritize test, validation, train.
See saved manifests and audit logs. Near-duplicate crops are not fully removed.

Only the last stage, final norm, and head are trained. The common prefix is fixed
in eval mode and cached in float16 after resize-256/center-crop-224/ImageNet
normalization. Features are L2-normalized before the head. A train-only original
feature logistic regression (C=1) initializes the identical head in all conditions.
Training uses AdamW, backbone LR {CFG['backbone_lr']}, head LR {CFG['head_lr']},
weight decay {CFG['weight_decay']}, cosine decay, {CFG['epochs']} epochs, batch
{CFG['batch_size']}, gradient clipping {CFG['clip_grad_norm']}, and seeds {CFG['seeds']}.
All conditions within a seed see the same minibatch order. BN in the trainable
stage adapts identically by policy; prefix BN statistics stay fixed.

Best epoch is selected on phase-1 validation macro-F1. The architecture recommendation
is locked by mean validation macro-F1 across seeds before any new phase-2 scoring.
Recommendation: **{recommended}**. The previous frozen-transfer phase-2 results
were known, so this is exploratory rather than an untouched confirmatory study.
Labeled shifted validation is used; this is not source-only domain generalization.

## Actual held-out results
All variants and all seeds are reported, including unfavorable results. SD is the
sample SD across three training/batch-order seeds, not a confidence interval.

{md_table(table)}

The validation-selected condition **{outcome}** phase-2 macro-F1 relative to the
equally trained original by **{selected_delta:+.4f} percentage points** on average.
This wording reflects the measured result, not an assumed benefit.

{md_table(bootstrap)}

The paired-image intervals condition on these three fitted seed pairs and assume
independent images. They do not capture scene/crop dependence, training-population
uncertainty, or multiplicity across variants. They are descriptive, not proof of
statistical significance. Paired seed differences and the SE factorial interaction
are saved separately. No condition is selected based on these test comparisons.

![Architecture comparison](architecture_comparison.png)
![Learning curves](learning_curves.png)
![Confusion comparison](confusion_comparison.png)
![Nuisance comparison](nuisance_comparison.png)

## Mechanism: hypotheses and observations
SE computes pooled features, a channel bottleneck, then a bounded channel gate.
ReLU is max(0,x); its derivative is zero for negative x. SiLU is x*sigmoid(x),
with derivative s+x*s*(1-s). It can preserve small negative responses and gives
a smooth transition, but can also perturb pretrained feature statistics.
GELU is x*Phi(x) and is already smooth with nonzero negative-region derivatives;
there is no theoretical reason SiLU must outperform it.

Sigmoid has derivative g*(1-g), peaking at 0.25. PyTorch hard-sigmoid is
clip(x/6+0.5,0,1), with slope 1/6 inside (-3,3), and zero outside. It retains
the channel gate's [0,1] range but has exact saturation and derivative discontinuities.
It may be computationally cheaper; full-network speed gains must be measured.
These are existing activations: Swish/SiLU https://arxiv.org/abs/1710.05941;
hard nonlinearities in MobileNetV3 https://arxiv.org/abs/1905.02244;
GELU https://arxiv.org/abs/1606.08415.

![Activation functions and derivatives](activation_curves.png)

The following diagnostics are measured on validation images after adaptation,
averaged over the two LarK blocks and three seeds. Derivatives are local activation
proxies, not the total gradient through the network. Training gradient-norm curves
are in the history CSVs. Saturation fractions use gate <0.05 and >0.95.

{md_table(diagnostics.groupby('variant').mean(numeric_only=True).drop(columns='seed').reset_index())}

Differences in these diagnostics can suggest a mechanism; they cannot establish
causal mediation. A lower saturation fraction or larger derivative is not by
itself evidence of better generalization. The controlled single-site ablations
provide the direct evidence of the activation changes under this training recipe.

## Compute and limitations
Hardware: {ENV['gpu']}. One GPU. Cached-prefix storage is shared by all conditions.

{md_table(training.groupby('variant')[['training_seconds','peak_allocated_gpu_gib']].mean().reset_index())}

{md_table(latencies)}

Latency measures only the cached stage-4/norm/head with warmup, fixed batch, and
CUDA synchronization. It excludes prefix inference, CPU transforms, transfers,
and training. Peak memory includes the common GPU cache. This is not an end-to-end
speedup claim. Total elapsed after setup: {time.perf_counter()-T0:.1f} seconds.

Eight-epoch final-stage adaptation and deterministic crops limit conclusions;
these are not full-model ImageNet retraining or full fine-tuning experiments.
The two source papers remain the qualifying IEEE Transactions sources. Auxiliary
activation references are older published work and do not replace those sources.
Pretraining overlap, exact-hash limitations, small seed count, and domain-specific
validation limit generalization. The original frozen 77.69% macro-F1 experiment
uses a different training protocol and is context only, not the causal control.
The equally trained original in the table above is the correct control.

## Reproduction and artifacts
Run the self-contained Kaggle notebook. Keep Internet and a GPU enabled; one GPU
is used. Official code and pretrained weights are pinned. Saved artifacts include
every epoch/seed metric, validation selection lock, held-out probabilities,
per-class/group metrics, activation-site checks, diagnostics, figures, environment,
and the validation-selected seed-42 stage-4 checkpoint plus the other predeclared
candidate seed-42 checkpoints (exploratory comparison artifacts). Rebuild the same tail with `make_tail`,
load its state_dict, and combine with the pinned frozen prefix and preprocessing.
Raw dataset images, the common prefix cache, and pretrained weights are not bundled.
The selected checkpoint is one seed, not an ensemble or independently deployed model.
"""
(OUT / "activation_report.md").write_text(report, encoding="utf-8")
write_json(OUT / "source_pins.json", SOURCE)
write_json(OUT / "preprocessing.json", PREPROCESSING)
assert len(metrics) == 15 and metrics[["accuracy", "macro_f1"]].notna().all().all()
assert metrics.groupby("variant").size().eq(3).all()
assert ((metrics[["accuracy", "macro_f1"]] >= 0) & (metrics[["accuracy", "macro_f1"]] <= 1)).all().all()
assert json.loads((OUT / "selection_locked_before_test.json").read_text())["variant"] == recommended
write_json(OUT / "run_complete.json", {"status": "complete", "conditions": len(metrics), "run_hash": RUN_HASH,
                                      "selected": recommended, "completed_utc": datetime.now(timezone.utc).isoformat()})
for candidate in VARIANTS:
    if candidate != recommended:
        saved_state = torch.load(checkpoint_for(candidate, 42), map_location="cpu", weights_only=True)
        torch.save({**saved_state, "sources": SOURCE, "preprocessing": PREPROCESSING,
                    "classes": CLASSES, "variant_config": VARIANTS[candidate]},
                   OUT / f"{candidate}_stage4_seed42.pt")
bundle_path = shutil.make_archive(str(OUT), "zip", root_dir=OUT)
import base64
import re
def embed_report_image(match):
    data = base64.b64encode((OUT / match.group(2)).read_bytes()).decode("ascii")
    return f"![{match.group(1)}](data:image/png;base64,{data})"
display(Markdown(re.sub(r"!\[(.*?)\]\(([^)]+\.png)\)", embed_report_image, report)))
print("ACTIVATION ABLATION COMPLETE", flush=True)
display(FileLink(str(OUT / "activation_report.md")))
display(FileLink(bundle_path))

