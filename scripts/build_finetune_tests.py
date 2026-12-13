"""Genera un notebook Kaggle de FINE-TUNING autocontenido por cada modelo base.

Segunda etapa del banco base: las pruebas de backbone congelado midieron las
representaciones tal como son; estos notebooks ajustan de punta a punta los
MISMOS 8 backbones sobre datos médicos (cabeza lineal + backbone completo, CE
ponderada, AdamW, calendario coseno, AMP) e informan el MISMO conjunto de
métricas, para comparar ambos bancos celda por celda.

Salida:
  notebooks/finetune/<model>/finetune_<model>.ipynb              (HAM10000)
  notebooks/finetune_isic2020/<model>/finetune_<model>_isic2020.ipynb

Todo lo compartido con el banco congelado (lista de modelos, celdas de datos y
splits, cargadores de backbone, funciones de métricas, informe y MLflow) se
importa de build_baseline_tests.py: una única fuente de verdad del protocolo.

Ejecutar: python scripts/build_finetune_tests.py
"""

from __future__ import annotations

import json
from pathlib import Path

from build_baseline_tests import (
    BACKBONE_CODE,
    DATASETS,
    MLFLOW_CODE,
    MODELS,
    PROBES_CODE,
    REPORT_CODE,
    TITLES,
    make_cell,
)

HEADER_FT_MD = """\
# Fine-tuning de baseline: {title}

Segunda etapa del banco (Objetivo 2): el mismo backbone del test congelado,
ahora **fine-tuning end-to-end** sobre **{dataset_title}** (cabeza lineal +
backbone completo). Protocolo de split: {split_description}

Protocolo identico para los 8 modelos: AdamW (LR backbone 5e-5, LR cabeza
5e-4), weighted cross-entropy, coseno, AMP fp16, mejor epoca por balanced
accuracy de validacion.

**Como correr en Kaggle**
1. Add Input: {input_step}
2. Settings: GPU T4 + Internet ON (descarga de pesos).
3. Primero `SMOKE = True` (1 epoca con subconjunto; numeros NO validos).
4. Luego `SMOKE = False` -> Save & Run All (~1-2 h en T4 segun modelo).
5. Si hay OOM (vgg19 / vit_b16 / dinov2_vitb14): bajar `BATCH` a 16.

Resultado: `/kaggle/working/results_{model}{json_suffix}.json` +
checkpoint `ft_{model}{json_suffix}.pth` + tabla impresa.
"""

HAM_GROUPED_DATA_CODE = """\
# Fine-tuning HAM10000: official lesion_id groups, with unique image fallback.
from sklearn.model_selection import StratifiedGroupKFold

root = Path("/kaggle/input")
meta_files = list(root.glob("**/HAM10000_metadata.csv"))
assert len(meta_files) == 1, f"se esperaba un metadata HAM10000, encontrados: {len(meta_files)}"
meta = pd.read_csv(meta_files[0])
required = {"image_id", "dx", "lesion_id"}
assert required.issubset(meta.columns), f"metadata HAM10000 sin columnas requeridas: {sorted(required - set(meta.columns))}"
assert not meta.image_id.isna().any() and not meta.image_id.astype(str).str.strip().eq("").any(), \\
    "metadata HAM10000 contiene image_id vacío"
assert not meta.image_id.astype(str).duplicated().any(), "metadata HAM10000 contiene image_id duplicado"

paths = {}
for image_path in root.glob("**/*.jpg"):
    if image_path.stem in paths:
        raise ValueError(f"image_id HAM10000 ambiguo en archivos: {image_path.stem}")
    paths[image_path.stem] = image_path
meta = meta[meta.image_id.astype(str).isin(paths)].reset_index(drop=True)
classes = sorted(meta.dx.unique())
cls2idx = {c: i for i, c in enumerate(classes)}
ids = meta.image_id.astype(str).tolist()
id2label = {str(row.image_id): cls2idx[row.dx] for row in meta.itertuples()}
lesion_ids = meta.lesion_id
missing_lesion = lesion_ids.isna() | lesion_ids.astype(str).str.strip().eq("")
groups = np.array([
    f"ham10000:image:{image_id}" if missing else f"ham10000:lesion:{lesion_id}"
    for image_id, lesion_id, missing in zip(ids, lesion_ids, missing_lesion)
])
missing_lesion_count = int(missing_lesion.sum())
N = len(classes)
print("clases:", classes); print(meta.dx.value_counts().to_string())

y = np.array([id2label[i] for i in ids])
tr_idx, va_idx = next(StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
                      .split(ids, y, groups))
tr_ids = [ids[i] for i in tr_idx]; va_ids = [ids[i] for i in va_idx]
group_by_id = dict(zip(ids, groups))
assert not ({group_by_id[i] for i in tr_ids} & {group_by_id[i] for i in va_ids}), \\
    "LEAKAGE: grupos lesion_id compartidos"

if SMOKE:
    rng = np.random.default_rng(SEED)
    def subsample(id_list, frac, min_pc):
        yy = np.array([id2label[i] for i in id_list]); keep = []
        for c in range(N):
            idx = np.flatnonzero(yy == c)
            take = max(min_pc, int(len(idx) * frac))
            keep.extend(rng.choice(idx, size=min(take, len(idx)), replace=False))
        return [id_list[i] for i in sorted(keep)]
    tr_ids = subsample(tr_ids, 0.08, 12); va_ids = subsample(va_ids, 0.08, 6)

y_tr = np.array([id2label[i] for i in tr_ids])
y_va = np.array([id2label[i] for i in va_ids])
SPLIT_DESC = (
    f"StratifiedGroupKFold por lesion_id oficial cuando está presente; "
    f"{missing_lesion_count} filas sin lesion_id usan grupo único por imagen. "
    "El metadata oficial no aporta patient_id; no se afirma independencia a nivel de paciente."
)
print(f"train={len(tr_ids)} val={len(va_ids)} | lesion_id ausentes={missing_lesion_count}")
print(SPLIT_DESC)
"""

ISIC2019_GROUPED_DATA_CODE = """\
# Fine-tuning ISIC2019 only: exact-ID join to the official lesion metadata.
from hashlib import sha256
from urllib.request import urlretrieve
from sklearn.model_selection import StratifiedGroupKFold

root = Path("/kaggle/input")
gt_files = list(root.glob("**/ISIC_2019_Training_GroundTruth.csv"))
assert len(gt_files) == 1, f"se esperaba un ground truth ISIC2019, encontrados: {len(gt_files)}"
gt = pd.read_csv(gt_files[0], dtype={"image": str})
assert "image" in gt.columns, "el ground truth oficial debe incluir image"

challenge_url = "https://isic-archive.s3.amazonaws.com/challenges/2019/ISIC_2019_Training_Metadata.csv"
challenge_path = Path("/kaggle/working/ISIC_2019_Training_Metadata.csv")
if not challenge_path.exists():
    urlretrieve(challenge_url, challenge_path)
challenge_size = challenge_path.stat().st_size
challenge_sha = sha256(challenge_path.read_bytes()).hexdigest()
assert challenge_size == 1214351, f"tamaño inesperado del sidecar Challenge: {challenge_size}"
assert challenge_sha == "d93994a8ed201d474de9a7af7e17ec30929cbc4a5220659ecbde17cbe83e9316", \\
    f"SHA-256 inesperado del sidecar Challenge: {challenge_sha}"
official = pd.read_csv(challenge_path, dtype={"image": str})

gallery_url = "https://api.isic-archive.com/collections/65/metadata/"
gallery_path = Path("/kaggle/working/ISIC_2019_Gallery_Metadata.csv")
if not gallery_path.exists():
    urlretrieve(gallery_url, gallery_path)
gallery_size = gallery_path.stat().st_size
gallery_sha = sha256(gallery_path.read_bytes()).hexdigest()
assert gallery_size == 5589507, f"tamaño inesperado del sidecar Gallery: {gallery_size}"
assert gallery_sha == "4b371c0991c0cfedceb3e372eed34b65a3760e4519c9f6a75ba9e6017863915b", \\
    f"SHA-256 inesperado del sidecar Gallery: {gallery_sha}"
gallery = pd.read_csv(gallery_path, dtype={"isic_id": str})
assert {"image", "lesion_id"}.issubset(official.columns), "sidecar Challenge sin image/lesion_id"
assert {"isic_id", "lesion_id", "patient_id"}.issubset(gallery.columns), \\
    "sidecar Gallery sin isic_id/lesion_id/patient_id"

def normalize_isic_id(value):
    image_id = str(value)
    suffix = "_downsampled"
    return image_id[:-len(suffix)] if image_id.endswith(suffix) else image_id

def prepare_ids(frame, id_column, source):
    assert not frame[id_column].isna().any() and not frame[id_column].astype(str).str.strip().eq("").any(), \\
        f"{source}: hay image IDs vacíos"
    assert not frame[id_column].astype(str).duplicated().any(), f"{source}: IDs duplicados"
    result = frame.copy()
    result["_image_id_norm"] = result[id_column].map(normalize_isic_id)
    dup = result["_image_id_norm"].duplicated(keep=False)
    assert not dup.any(), f"{source}: colisión tras normalizar IDs"
    return result

gt = prepare_ids(gt, "image", "ground truth")
official = prepare_ids(official, "image", "Challenge metadata")
gallery = prepare_ids(gallery, "isic_id", "Gallery metadata")

onehot = gt.drop(columns=["image", "_image_id_norm", *[c for c in ("UNK",) if c in gt.columns]])
classes = list(onehot.columns)
ISIC2019_CLASSES = ("MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC")
assert tuple(classes) == ISIC2019_CLASSES, \\
    f"columnas de clase {tuple(classes)} != protocolo {ISIC2019_CLASSES}"
assert onehot.sum(axis=1).eq(1).all(), \\
    "ground truth ISIC2019 debe tener exactamente una clase activa por imagen"
N = len(classes)
labels = onehot.idxmax(axis=1)
paths = {}
for image_path in root.glob("**/*.jpg"):
    normalized_id = normalize_isic_id(image_path.stem)
    if normalized_id in paths:
        raise ValueError(f"image ID ambiguo tras normalizar: {normalized_id}")
    paths[normalized_id] = image_path

gt = gt.assign(_label=labels)
def nonempty(series):
    return series.notna() & series.astype(str).str.strip().ne("")

joined = gt.merge(official[["_image_id_norm", "lesion_id"]], on="_image_id_norm", how="left",
                           validate="one_to_one", indicator=True)
missing_rows = joined["_merge"].ne("both")
assert not missing_rows.any(), \\
    f"{int(missing_rows.sum())} imágenes con etiqueta no tienen fila de metadata Challenge"
joined = joined.drop(columns="_merge")
joined = joined.merge(
    gallery[["_image_id_norm", "lesion_id", "patient_id"]].rename(columns={
        "lesion_id": "_gallery_lesion_id", "patient_id": "_gallery_patient_id"}),
    on="_image_id_norm", how="left", validate="one_to_one", indicator=True)
missing_gallery = joined["_merge"].ne("both")
assert not missing_gallery.any(), \\
    f"{int(missing_gallery.sum())} imágenes no tienen fila Gallery tras normalizar IDs"
joined = joined.drop(columns="_merge").reset_index(drop=True)
assert len(gt) == 25331 and len(official) == 25331 and len(gallery) == 25331, \\
    f"conteos ISIC2019 inesperados: {len(gt)}, {len(official)}, {len(gallery)}"
source_patient = nonempty(gallery.patient_id)
source_gallery_lesion = nonempty(gallery.lesion_id)
source_challenge_lesion = nonempty(official.lesion_id)
source_coverage = (
    int(source_patient.sum()),
    int(gallery.loc[source_patient, "patient_id"].astype(str).nunique()),
    int(source_gallery_lesion.sum()),
    int(gallery.loc[source_gallery_lesion, "lesion_id"].astype(str).nunique()),
    int((source_patient & source_gallery_lesion).sum()),
)
assert source_coverage == (417, 369, 23664, 12264, 417), \\
    f"cobertura Gallery ISIC2019 distinta de la verificada: {source_coverage}"
challenge_lesion_missing = int((~source_challenge_lesion).sum())
assert challenge_lesion_missing == 2084, \\
    f"cantidad de Challenge lesion_id vacíos distinta de la verificada: {challenge_lesion_missing}"
joined = joined[joined._image_id_norm.isin(paths)].reset_index(drop=True)
cls2idx = {c: i for i, c in enumerate(classes)}
id2label = {str(image_id): cls2idx[label]
            for image_id, label in zip(joined._image_id_norm, joined._label)}
ids = joined._image_id_norm.astype(str).tolist()

challenge_has_lesion = nonempty(joined.lesion_id)
gallery_has_lesion = nonempty(joined._gallery_lesion_id)
gallery_has_patient = nonempty(joined._gallery_patient_id)
parent = {}
def find(node):
    parent.setdefault(node, node)
    while parent[node] != node:
        parent[node] = parent[parent[node]]
        node = parent[node]
    return node
def union(left, right):
    left_root, right_root = find(left), find(right)
    if left_root != right_root:
        parent[max(left_root, right_root)] = min(left_root, right_root)

identities_by_image = {}
for i, image_id in enumerate(ids):
    identities = []
    if challenge_has_lesion.iloc[i]: identities.append(f"challenge_lesion:{joined.lesion_id.iloc[i]}")
    if gallery_has_lesion.iloc[i]: identities.append(f"gallery_lesion:{joined._gallery_lesion_id.iloc[i]}")
    if gallery_has_patient.iloc[i]: identities.append(f"gallery_patient:{joined._gallery_patient_id.iloc[i]}")
    image_node = f"image:{image_id}"
    find(image_node)
    for identity in identities: union(image_node, identity)
    identities_by_image[image_id] = identities
component_nodes = {}
for node in parent: component_nodes.setdefault(find(node), []).append(node)
component_ids = {root_id: f"isic2019:component:{sha256(json.dumps(sorted(nodes), separators=(',', ':')).encode()).hexdigest()}"
                 for root_id, nodes in component_nodes.items()}
unidentified_count = 0
groups_list = []
for image_id in ids:
    if not identities_by_image[image_id]:
        unidentified_count += 1
        groups_list.append(f"isic2019:image:{image_id}")
    else:
        groups_list.append(component_ids[find(f"image:{image_id}")])
groups = np.asarray(groups_list)
patient_rows = int(gallery_has_patient.sum())
patient_distinct = int(joined.loc[gallery_has_patient, "_gallery_patient_id"].astype(str).nunique())
gallery_lesion_rows = int(gallery_has_lesion.sum())
gallery_lesion_distinct = int(joined.loc[gallery_has_lesion, "_gallery_lesion_id"].astype(str).nunique())
y = np.array([id2label[i] for i in ids])
tr_idx, va_idx = next(StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
                      .split(ids, y, groups))
tr_ids = [ids[i] for i in tr_idx]; va_ids = [ids[i] for i in va_idx]
group_by_id = dict(zip(ids, groups))
assert not ({group_by_id[i] for i in tr_ids} & {group_by_id[i] for i in va_ids}), \\
    "LEAKAGE: componentes de identidad compartidos"

if SMOKE:
    rng = np.random.default_rng(SEED)
    def subsample(id_list, frac, min_pc):
        yy = np.array([id2label[i] for i in id_list]); keep = []
        for c in range(N):
            idx = np.flatnonzero(yy == c)
            take = max(min_pc, int(len(idx) * frac))
            keep.extend(rng.choice(idx, size=min(take, len(idx)), replace=False))
        return [id_list[i] for i in sorted(keep)]
    tr_ids = subsample(tr_ids, 0.08, 12); va_ids = subsample(va_ids, 0.08, 6)

y_tr = np.array([id2label[i] for i in tr_ids])
y_va = np.array([id2label[i] for i in va_ids])
SPLIT_DESC = (
    f"StratifiedGroupKFold por componentes Challenge/Gallery: {patient_rows}/{len(joined)} "
    f"filas tienen patient_id ({patient_distinct} distintos), {gallery_lesion_rows} "
    f"tienen Gallery lesion_id ({gallery_lesion_distinct} distintos), {unidentified_count} "
    f"sin identidad conocida usan grupo único por imagen. {challenge_lesion_missing} "
    "Challenge lesion_id están vacíos y algunas filas pueden tener otra identidad Gallery. "
    "Independencia por paciente "
    "solo verificada para IDs representados; identidades desconocidas y equivalencia "
    "entre datasets no verificadas."
)
print(f"train={len(tr_ids)} val={len(va_ids)} | sin identidad conocida={unidentified_count}")
print(SPLIT_DESC)

def canonical_sha256(value):
    payload = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return sha256(payload.encode("utf-8")).hexdigest()

_assignments = sorted(
    [[image_id, str(group_by_id[image_id]), split]
     for split, split_ids in (("train", tr_ids), ("validation", va_ids))
     for image_id in split_ids],
    key=lambda row: row[0],
)
_image_id_inventory = sorted(str(image_id) for image_id in paths)
split_fingerprints = {
    "train_image_ids_sha256": canonical_sha256(sorted(tr_ids)),
    "validation_image_ids_sha256": canonical_sha256(sorted(va_ids)),
    "split_assignment_sha256": canonical_sha256(_assignments),
    "ground_truth_csv_sha256": sha256(gt_files[0].read_bytes()).hexdigest(),
    "official_metadata_csv_sha256": sha256(challenge_path.read_bytes()).hexdigest(),
    "gallery_metadata_csv_sha256": sha256(gallery_path.read_bytes()).hexdigest(),
    "image_id_inventory_sha256": canonical_sha256(_image_id_inventory),
    "image_id_inventory_count": len(_image_id_inventory),
    "image_inventory_hash_scope": "sorted normalized JPG filename stems; raw image bytes not hashed",
    "gallery_patient_id_rows": source_coverage[0],
    "gallery_patient_id_distinct": source_coverage[1],
    "gallery_patient_id_total_rows": len(gallery),
    "gallery_patient_id_with_lesion_rows": source_coverage[4],
    "gallery_lesion_id_rows": source_coverage[2],
    "gallery_lesion_id_distinct": source_coverage[3],
    "split_gallery_patient_id_rows": patient_rows,
    "split_gallery_lesion_id_rows": gallery_lesion_rows,
    "challenge_lesion_id_rows": int(challenge_has_lesion.sum()),
    "challenge_lesion_id_missing_rows": challenge_lesion_missing,
    "rows_without_known_identity": unidentified_count,
    "identity_namespace_policy": "source-namespaced; cross-dataset patient-ID equivalence unverified",
}
print("split membership and input fingerprints:", split_fingerprints)
"""

CONFIG_FT_CODE = """\
MODEL = "{model}"   # generado por scripts/build_finetune_tests.py - no editar a mano
DATASET = "{dataset}"
JSON_SUFFIX = "{json_suffix}"
SMOKE = True        # True = 1 epoca con subconjunto (numeros NO validos)
BATCH = 32          # fine-tuning necesita memoria para gradientes; OOM -> 16
EPOCHS = 8
LR_BACKBONE = 5e-5
LR_HEAD = 5e-4
SEED = 42
KNN_K = 20          # sin uso aqui; se mantiene por compatibilidad de celdas
import json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

torch.manual_seed(SEED); np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
print("modelo:", MODEL, "| device:", device, "| smoke:", SMOKE)
"""

TRAIN_FT_CODE = """\
# --- Fine-tuning end-to-end: se descongela el backbone y se agrega cabeza
# lineal. El assert de la celda anterior verifico el estado CONGELADO de
# carga; aqui empieza el entrenamiento real. ---
import copy
from sklearn.metrics import balanced_accuracy_score

EPOCHS_RUN = 1 if SMOKE else EPOCHS
for p in model.parameters():
    p.requires_grad = True

# La celda anterior imprime "entrenables=0" porque comparte codigo con el banco
# CONGELADO. Ese numero ya no vale aqui: se re-imprime despues de descongelar
# para que el log no haga dudar de si esto entreno de verdad.
_entrenables = sum(p.numel() for p in model.parameters() if p.requires_grad)
assert _entrenables > 0, "el backbone sigue congelado: esto NO es fine-tuning"
print(f"{{MODEL}}: backbone DESCONGELADO, entrenables={{_entrenables:,}}")

class FTNet(nn.Module):
    def __init__(self, backbone, dim, n_cls):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(dim, n_cls)
    def forward(self, x):
        return self.head(self.backbone(x))

net = FTNet(model, DIM, N).to(device)

tf_train = transforms.Compose([
    transforms.Resize(int(RES * 1.14), interpolation=INTERP),
    transforms.RandomCrop(RES),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ColorJitter(0.1, 0.1, 0.05),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
tf_eval = transforms.Compose([
    transforms.Resize(int(RES * 1.14), interpolation=INTERP),
    transforms.CenterCrop(RES),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

class FTDataset(Dataset):
    def __init__(self, id_list, tf_):
        self.ids, self.tf = id_list, tf_
    def __len__(self):
        return len(self.ids)
    def __getitem__(self, i):
        img = Image.open(paths[self.ids[i]]).convert("RGB")
        return self.tf(img), id2label[self.ids[i]]

dl_tr = DataLoader(FTDataset(tr_ids, tf_train), batch_size=BATCH, shuffle=True,
                   num_workers=2, pin_memory=True, drop_last=True)
dl_va = DataLoader(FTDataset(va_ids, tf_eval), batch_size=BATCH, shuffle=False,
                   num_workers=2, pin_memory=True)

counts = np.bincount(y_tr, minlength=N).astype(float)
class_w = torch.tensor(counts.sum() / (N * counts), dtype=torch.float32,
                       device=device)
criterion = nn.CrossEntropyLoss(weight=class_w)
optimizer = torch.optim.AdamW([
    {{"params": net.backbone.parameters(), "lr": LR_BACKBONE}},
    {{"params": net.head.parameters(), "lr": LR_HEAD}},
], weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=max(1, EPOCHS_RUN * len(dl_tr)))
use_amp = device.type == "cuda"
scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

# La curva viaja DENTRO del JSON, no solo en el log de Kaggle (que expira).
# Sin esto, una corrida truncada se ve igual que una convergida: dinov2_vitb14
# dio 0.533 en HAM10000, por debajo de su propio probe congelado, porque ocho
# epocas no le alcanzaron - y esa evidencia no estaba en ningun lado salvo el log.
HISTORIA = []
best_ba, best_sd, best_epoch = -1.0, None, 0
t0 = time.time()
for epoch in range(EPOCHS_RUN):
    net.train(); running, seen = 0.0, 0
    for xb, yb in dl_tr:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            loss = criterion(net(xb), yb)
        scaler.scale(loss).backward()
        scaler.step(optimizer); scaler.update(); scheduler.step()
        running += loss.item() * len(yb); seen += len(yb)
    net.eval(); preds = []
    with torch.no_grad():
        for xb, _ in dl_va:
            with torch.autocast(device_type=device.type, enabled=use_amp):
                out = net(xb.to(device, non_blocking=True))
            preds.append(out.float().argmax(1).cpu().numpy())
    ba = balanced_accuracy_score(y_va, np.concatenate(preds))
    train_loss = running / max(1, seen)
    HISTORIA.append({{"epoca": epoch + 1, "train_loss": float(train_loss),
                     "val_bal_acc": float(ba)}})
    if ba > best_ba:
        best_ba, best_sd, best_epoch = ba, copy.deepcopy(net.state_dict()), epoch + 1
    print(f"epoca {{epoch + 1}}/{{EPOCHS_RUN}} loss={{train_loss:.4f}} "
          f"val_bal_acc={{ba:.4f}} mejor={{best_ba:.4f}} ({{time.time() - t0:.0f}}s)")

net.load_state_dict(best_sd)  # evaluacion final sobre la MEJOR epoca
# Si la mejor epoca es la ultima, el entrenamiento se corto mientras todavia
# mejoraba: el numero es un piso, no un techo. Queda en el JSON para que
# cualquiera lo detecte sin leer logs.
TRUNCADA = best_epoch == EPOCHS_RUN
print(f"fine-tuning listo: mejor bal_acc={{best_ba:.4f}} en epoca {{best_epoch}}"
      f"/{{EPOCHS_RUN}} ({{time.time() - t0:.0f}}s)")
if TRUNCADA:
    print("AVISO: la mejor epoca es la ultima -> la corrida quedo TRUNCADA, "
          "el modelo seguia mejorando. NO comparable con una corrida convergida.")
"""

EVAL_FT_CODE = """\
# --- Evaluacion final del modelo fine-tuned (mismas metricas del banco) ---
net.eval(); probs = []
with torch.no_grad():
    for xb, _ in dl_va:
        out = net(xb.to(device, non_blocking=True))
        probs.append(torch.softmax(out.float(), 1).cpu().numpy())
proba_va = np.concatenate(probs)

results = {{}}
results["finetune"] = all_metrics(y_va, proba_va)

dest = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path(".")
ckpt = dest / f"ft_{{MODEL}}{{JSON_SUFFIX}}.pth"
torch.save({{"modelo": MODEL, "dataset": DATASET, "smoke": SMOKE,
            "clases": classes, "split": SPLIT_DESC,
            "split_fingerprints": split_fingerprints,
            "state_dict": net.state_dict()}}, ckpt)
print("checkpoint:", ckpt)
"""


def metrics_lib_code() -> str:
    """The metric-function half of the frozen bank's probes cell.

    Everything above the probe-fitting marker defines bootstrap_ci/ece/
    all_metrics; the fitting part (kNN/logreg/prototypes) does not apply to a
    fine-tuned classifier. Slicing keeps one source of truth for the metrics.
    """
    marker = "Xn_tr, Xn_va = normalize"
    assert marker in PROBES_CODE, "build_baseline_tests.PROBES_CODE cambio de forma"
    return PROBES_CODE.split(marker)[0].replace(
        "# --- 3 probes + todas las metricas de literatura ---",
        "# --- Metricas de literatura (identicas al banco congelado) ---",
    )


def mlflow_ft_code() -> str:
    """Same MLflow cell as the frozen bank, pointed at its own experiment."""
    assert 'f"baselines-{{DATASET}}"' in MLFLOW_CODE, "MLFLOW_CODE cambio de forma"
    code = MLFLOW_CODE.replace('f"baselines-{{DATASET}}"', 'f"finetune-{{DATASET}}"')
    params_line = '            "n_val": len(va_ids), "knn_k": KNN_K, "split": SPLIT_DESC,\n'
    assert params_line in code, "MLFLOW_CODE cambio el bloque de parametros"
    return code.replace(
        params_line,
        params_line + '            "split_fingerprints": json.dumps(split_fingerprints, sort_keys=True),\n',
    )


def generator_sha() -> str:
    """Content hash of the generator, not a git commit.

    Answers the question that came up twice today - was this run produced by
    code older than the fix? - without the chicken-and-egg a commit sha
    creates: stamping the last commit that touched the builder means the
    notebooks committed alongside a builder change carry the previous sha, so
    regenerating always yields a diff and the CI drift gate stays red. Hashing
    the source has no such cycle: same generator, same stamp, regardless of
    when it was committed.
    """
    import hashlib
    repo = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for rel in ("scripts/build_finetune_tests.py", "scripts/build_baseline_tests.py",
                "src/dermssl/finetune/protocol.py"):
        h.update((repo / rel).read_bytes())
    return h.hexdigest()[:16]


def report_ft_code() -> str:
    """Same report cell, but the CI line reads the finetune probe, not logreg."""
    assert 'results["logreg"]["ic95_bootstrap"]' in REPORT_CODE, (
        "REPORT_CODE cambio de forma")
    # La procedencia y la curva viajan DENTRO del JSON. Sin esto una corrida
    # truncada es indistinguible de una convergida para quien solo tiene el
    # archivo: el log de Kaggle expira y el mensaje de commit no lo acompana.
    assert '"probes": results,' in REPORT_CODE, "REPORT_CODE cambio de forma"
    procedencia = (
        '"probes": results,\n'
        '    "mejor_epoca": best_epoch, "epocas_corridas": EPOCHS_RUN,\n'
        '    "truncada": TRUNCADA,\n'
        '    "historia": HISTORIA,\n'
        '    "protocolo": {{"epocas": EPOCHS_RUN, "batch": BATCH,\n'
        '                  "lr_backbone": LR_BACKBONE, "lr_head": LR_HEAD,\n'
        '                  "amp": use_amp}},\n'
        '    "split_fingerprints": split_fingerprints,\n'
        f'    "generador_sha": "{generator_sha()}",\n'
    )
    return (REPORT_CODE
            .replace('results["logreg"]["ic95_bootstrap"]',
                     'results["finetune"]["ic95_bootstrap"]')
            .replace('print("logreg IC95 bootstrap:',
                     'print("finetune IC95 bootstrap:')
            .replace('"probes": results,\n', procedencia, 1))


def build(model: str, dataset: str) -> dict:
    spec = DATASETS[dataset]
    grouped_isic2019 = dataset == "isic2019"
    grouped_ham10000 = dataset == "ham10000"
    fmt = {"model": model, "title": TITLES[model], "dataset": dataset,
           "dataset_title": spec["dataset_title"],
           "input_step": (spec["input_step"] + " Los sidecars oficiales Challenge y "
                          "Gallery se descargan desde ISIC Archive y se verifican por SHA-256." if grouped_isic2019
                          else spec["input_step"]),
           "split_description": ("Componentes conectados de Challenge lesion_id, Gallery "
                                 "lesion_id y Gallery patient_id, enlazados por IDs de imagen "
                                 "normalizados; filas sin identidad conocida usan grupo único "
                                 "por imagen. Gallery patient_id cubre 417/25.331 filas: la "
                                 "independencia por paciente solo se verifica para IDs "
                                 "representados; identidades desconocidas y equivalencia con "
                                 "ISIC2020 no están verificadas." if grouped_isic2019
                                 else ("StratifiedGroupKFold por lesion_id oficial cuando está "
                                       "presente; filas sin lesion_id usan grupo único por imagen. "
                                       "HAM10000 no aporta patient_id oficial, así que no se afirma "
                                       "independencia a nivel de paciente." if grouped_ham10000
                                       else "el mismo split del banco congelado")),
           "json_suffix": ("_ft_isic2019_grouped" if grouped_isic2019
                           else "_ft" + spec["json_suffix"])}
    data_code = (ISIC2019_GROUPED_DATA_CODE if grouped_isic2019 else
                 HAM_GROUPED_DATA_CODE if grouped_ham10000 else
                 spec["data_code"](fmt))
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                    "name": "python3"},
                     "language_info": {"name": "python", "version": "3.11"}},
        "cells": [
            make_cell("markdown", HEADER_FT_MD.format(**fmt)),
            make_cell("code", CONFIG_FT_CODE.format(**fmt)),
            make_cell("code", data_code),
            make_cell("code", BACKBONE_CODE.format(**fmt)),
            make_cell("code", metrics_lib_code().format(**fmt)),
            make_cell("code", TRAIN_FT_CODE.format(**fmt)),
            make_cell("code", EVAL_FT_CODE.format(**fmt)),
            make_cell("code", report_ft_code().format(**fmt)),
            make_cell("code", mlflow_ft_code().format(**fmt)),
        ],
    }


def main() -> None:
    import py_compile
    import tempfile

    root = Path(__file__).resolve().parent.parent / "notebooks"
    # Variante de diagnostico: mismo protocolo salvo el LR del backbone.
    # Responde si el techo real de los DINOv2 esta arriba o abajo del ViT
    # supervisado, sin tocar el banco publicado - donde "8 epocas, ajustes
    # identicos para los ocho" tiene que seguir siendo literalmente cierto.
    LRPROBE = {"models": ("dinov2_vits14", "dinov2_vitb14"),
               "lr_backbone": "5e-6", "dataset": "ham10000"}
    for model in LRPROBE["models"]:
        nb = build(model, LRPROBE["dataset"])
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            cell["source"] = [
                ln.replace("LR_BACKBONE = 5e-5",
                           f"LR_BACKBONE = {LRPROBE['lr_backbone']}")
                  .replace('JSON_SUFFIX = "_ft"', 'JSON_SUFFIX = "_ft_lrprobe"')
                for ln in cell["source"]]
        out = (root / "finetune_lrprobe" / model
               / f"finetune_{model}_lrprobe.ipynb")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
        print(f"wrote {out.relative_to(root.parent)}")

    for dataset, spec in DATASETS.items():
        out_dir = spec["out_dir"].replace("baselines", "finetune")
        for model in MODELS:
            nb = build(model, dataset)
            for cell in nb["cells"]:
                if cell["cell_type"] != "code":
                    continue
                with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fh:
                    fh.write("".join(cell["source"]))
                    tmp = fh.name
                py_compile.compile(tmp, doraise=True)
            out = (root / out_dir / model
                   / f"finetune_{model}{spec['file_suffix']}.ipynb")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
            print("wrote", out.relative_to(root.parent))


if __name__ == "__main__":
    main()
