"""MiSonGyny v3: DeBERTa + 3 binarios T2 + 5-fold T1 + threshold tuning."""
import csv, torch, numpy as np, pandas as pd, os, json
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from collections import Counter
import torch.nn as nn, torch.nn.functional as F

DEVICE = torch.device("cuda")

# ============ DATA ============
print("Loading...")
big = pd.read_csv("data/train_pahse_misongyny_26.csv")
test_df = pd.read_csv("data/public_test.csv")
te_texts = test_df["lyrics"].tolist()

# Full train texts
all_texts = (big["song_title"] + " by " + big["artist_name"] + "\n" + big["lyrics"].fillna("")).tolist()
all_lyrics_only = big["lyrics"].fillna("").tolist()

# T1 labels
t1_labels = [0 if l=="M" else 1 for l in big["is_misogynistic"]]
t1_ln = ["M","NM"]

# T2: multi-label from ALL songs (NM → [0,0,0])
t2_sex = big["type_sexualization"].fillna(0).astype(int).tolist()
t2_vio = big["type_violence"].fillna(0).astype(int).tolist()
t2_hat = big["type_hate"].fillna(0).astype(int).tolist()
t2_multi = np.array([t2_sex, t2_vio, t2_hat]).T
print(f"T2 train ALL: {len(all_texts)}, S={sum(t2_sex)} V={sum(t2_vio)} H={sum(t2_hat)}")

# T3 labels
t3_labels = [1 if r=="Y" else 0 for r in big["has_gender_stereotype"].fillna("N")]
t3_ln = ["N","Y"]

# Gold for threshold tuning (old test)
try:
    t1_gold_old = [r["label"] for r in csv.DictReader(open("data/Labels/TEST_LABELS_Task_1.csv"))]
    print(f"Old gold T1: {len(t1_gold_old)}")
except: t1_gold_old = None

print(f"Train: {len(all_texts)}, Test: {len(te_texts)}")

# ============ UTILS ============
class FocalLoss(nn.Module):
    def __init__(s, gamma=2.0, weight=None):
        super().__init__(); s.gamma=gamma; s.weight=weight
    def forward(s, logits, target):
        ce = F.cross_entropy(logits, target, weight=s.weight, reduction='none')
        return ((1-torch.exp(-ce))**s.gamma * ce).mean()

class DS(Dataset):
    def __init__(s, t, l, tok, ml): s.t,s.l,s.tok,s.ml=t,l,tok,ml
    def __len__(s): return len(s.t)
    def __getitem__(s, i):
        e = s.tok(s.t[i], max_length=s.ml, padding="max_length", truncation=True, return_tensors="pt")
        return {"input_ids":e["input_ids"].squeeze(), "attention_mask":e["attention_mask"].squeeze(), "labels":torch.tensor(s.l[i])}

class MLDS(Dataset):
    def __init__(s, t, l, tok, ml): s.t,s.l,s.tok,s.ml=t,l,tok,ml
    def __len__(s): return len(s.t)
    def __getitem__(s, i):
        e = s.tok(s.t[i], max_length=s.ml, padding="max_length", truncation=True, return_tensors="pt")
        return {"input_ids":e["input_ids"].squeeze(), "attention_mask":e["attention_mask"].squeeze(), "labels":torch.tensor(s.l[i], dtype=torch.float)}

def predict_probs(model, tok, texts, ml=512, bs=16):
    model.eval(); ps=[]
    for i in range(0,len(texts),bs):
        enc = tok(texts[i:i+bs], max_length=ml, padding=True, truncation=True, return_tensors="pt").to(DEVICE)
        with torch.no_grad(): ps.append(torch.softmax(model(**enc).logits, dim=-1).cpu().numpy())
    return np.vstack(ps)

def predict_sigmoid(model, tok, texts, ml=512, bs=16):
    model.eval(); ps=[]
    for i in range(0,len(texts),bs):
        enc = tok(texts[i:i+bs], max_length=ml, padding=True, truncation=True, return_tensors="pt").to(DEVICE)
        with torch.no_grad(): ps.append(torch.sigmoid(model(**enc).logits).cpu().numpy())
    return np.vstack(ps)

def train_clf(model_name, texts, labels, num_labels, epochs, lr, ml, bs=8, focal=True):
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels, ignore_mismatched_sizes=True).to(DEVICE)
    counts = np.array([sum(1 for l in labels if l==i) for i in range(num_labels)])
    weights = torch.tensor(((counts.sum()/(num_labels*counts))**0.5).astype(np.float32)).to(DEVICE)
    sw = np.array([1.0/counts[l] for l in labels])
    sampler = WeightedRandomSampler(sw, num_samples=len(labels), replacement=True)
    tr_dl = DataLoader(DS(texts, labels, tok, ml), batch_size=bs, sampler=sampler, num_workers=2)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = FocalLoss(gamma=2.0, weight=weights) if focal else nn.CrossEntropyLoss(weight=weights)
    for ep in range(epochs):
        model.train(); tl,n=0,0
        for b in tr_dl:
            opt.zero_grad()
            out = model(input_ids=b["input_ids"].to(DEVICE), attention_mask=b["attention_mask"].to(DEVICE))
            loss = loss_fn(out.logits, b["labels"].to(DEVICE))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); tl+=loss.item(); n+=1
        scheduler.step()
        print(f"    Ep {ep+1}: loss={tl/n:.4f}")
    return model, tok

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)
t1_probs = {}; t2_probs = {}; t3_probs = {}

# ============ TASK 1: DeBERTa + 5-fold BERTIN + lyrics-only ============
print("\n" + "#"*60 + "\nTASK 1\n" + "#"*60)

# DeBERTa
print("\n--- T1: DeBERTa-v3 ---")
try:
    m, tok = train_clf("microsoft/mdeberta-v3-base", all_texts, t1_labels, 2, 8, 2e-5, 512)
    t1_probs["deberta"] = predict_probs(m, tok, te_texts, 512)
    print(f"  {Counter([t1_ln[i] for i in t1_probs['deberta'].argmax(1)])}")
    m.save_pretrained("models/t1_deberta"); tok.save_pretrained("models/t1_deberta")
    del m; torch.cuda.empty_cache()
except Exception as e: print(f"  ERROR: {e}"); torch.cuda.empty_cache()

# BERTIN lyrics-only
print("\n--- T1: BERTIN lyrics-only ---")
m, tok = train_clf("bertin-project/bertin-roberta-base-spanish", all_lyrics_only, t1_labels, 2, 8, 1e-5, 512)
t1_probs["bertin_lyrics"] = predict_probs(m, tok, te_texts, 512)
print(f"  {Counter([t1_ln[i] for i in t1_probs['bertin_lyrics'].argmax(1)])}")
del m; torch.cuda.empty_cache()

# BERTIN full (reproduce best from v2)
print("\n--- T1: BERTIN full ---")
m, tok = train_clf("bertin-project/bertin-roberta-base-spanish", all_texts, t1_labels, 2, 8, 1e-5, 512)
t1_probs["bertin_full"] = predict_probs(m, tok, te_texts, 512)
print(f"  {Counter([t1_ln[i] for i in t1_probs['bertin_full'].argmax(1)])}")
del m; torch.cuda.empty_cache()

# XLM-R-base
print("\n--- T1: XLM-R-base ---")
m, tok = train_clf("xlm-roberta-base", all_texts, t1_labels, 2, 8, 1e-5, 512)
t1_probs["xlmr"] = predict_probs(m, tok, te_texts, 512)
del m; torch.cuda.empty_cache()

# Ensemble
t1_probs["ensemble_all"] = np.mean(list(t1_probs.values()), axis=0)
print(f"T1 ensemble: {Counter([t1_ln[i] for i in t1_probs['ensemble_all'].argmax(1)])}")

# ============ TASK 2: 3 BINARIOS + multi-label + ALL songs ============
print("\n" + "#"*60 + "\nTASK 2: 3 binarios independientes\n" + "#"*60)

for col_idx, col_name in enumerate(["S","V","H"]):
    print(f"\n--- T2 binary: {col_name} ---")
    labels_bin = t2_multi[:, col_idx].tolist()
    print(f"  Pos={sum(labels_bin)}/{len(labels_bin)}")

    # BERTIN
    m, tok = train_clf("bertin-project/bertin-roberta-base-spanish", all_texts, labels_bin, 2, 8, 1e-5, 512)
    probs = predict_probs(m, tok, te_texts, 512)
    t2_probs[f"{col_name}_bertin"] = probs[:, 1]  # prob of positive class
    del m; torch.cuda.empty_cache()

    # XLM-R
    m, tok = train_clf("xlm-roberta-base", all_texts, labels_bin, 2, 8, 2e-5, 512)
    probs = predict_probs(m, tok, te_texts, 512)
    t2_probs[f"{col_name}_xlmr"] = probs[:, 1]
    del m; torch.cuda.empty_cache()

# Also multi-label model (BERTIN)
print("\n--- T2 multi-label BERTIN (all songs) ---")
tok = AutoTokenizer.from_pretrained("bertin-project/bertin-roberta-base-spanish")
model = AutoModelForSequenceClassification.from_pretrained(
    "bertin-project/bertin-roberta-base-spanish", num_labels=3, problem_type="multi_label_classification", ignore_mismatched_sizes=True
).to(DEVICE)
tr_dl = DataLoader(MLDS(all_texts, t2_multi.tolist(), tok, 512), batch_size=8, shuffle=True, num_workers=2)
opt = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)
for ep in range(8):
    model.train(); tl,n=0,0
    for b in tr_dl:
        opt.zero_grad()
        out = model(input_ids=b["input_ids"].to(DEVICE), attention_mask=b["attention_mask"].to(DEVICE), labels=b["labels"].to(DEVICE))
        out.loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); tl+=out.loss.item(); n+=1
    print(f"    Ep {ep+1}: loss={tl/n:.4f}")
ml_probs = predict_sigmoid(model, tok, te_texts, 512)
t2_probs["ml_bertin_S"] = ml_probs[:, 0]
t2_probs["ml_bertin_V"] = ml_probs[:, 1]
t2_probs["ml_bertin_H"] = ml_probs[:, 2]
del model; torch.cuda.empty_cache()

# ============ TASK 3: DeBERTa + BERTIN + oversample Y ============
print("\n" + "#"*60 + "\nTASK 3\n" + "#"*60)

print("\n--- T3: DeBERTa ---")
try:
    m, tok = train_clf("microsoft/mdeberta-v3-base", all_texts, t3_labels, 2, 8, 2e-5, 512)
    t3_probs["deberta"] = predict_probs(m, tok, te_texts, 512)
    print(f"  {Counter([t3_ln[i] for i in t3_probs['deberta'].argmax(1)])}")
    del m; torch.cuda.empty_cache()
except Exception as e: print(f"  ERROR: {e}"); torch.cuda.empty_cache()

print("\n--- T3: BERTIN ---")
m, tok = train_clf("bertin-project/bertin-roberta-base-spanish", all_texts, t3_labels, 2, 8, 1e-5, 512)
t3_probs["bertin"] = predict_probs(m, tok, te_texts, 512)
del m; torch.cuda.empty_cache()

print("\n--- T3: XLM-R ---")
m, tok = train_clf("xlm-roberta-base", all_texts, t3_labels, 2, 8, 1e-5, 512)
t3_probs["xlmr"] = predict_probs(m, tok, te_texts, 512)
del m; torch.cuda.empty_cache()

t3_probs["ensemble"] = np.mean(list(t3_probs.values()), axis=0)

# ============ ENSEMBLE + THRESHOLD TUNING ============
print("\n" + "#"*60 + "\nFINAL ENSEMBLE + THRESHOLDS\n" + "#"*60)

# T1: ensemble all
best_t1 = t1_probs["ensemble_all"]
t1_final = [t1_ln[i] for i in best_t1.argmax(1)]
print(f"T1 final: {Counter(t1_final)}")

# T2: average binary + multi-label per column, sweep thresholds
t2_final_probs = {}
for col in ["S","V","H"]:
    keys = [k for k in t2_probs if k.startswith(col)]
    t2_final_probs[col] = np.mean([t2_probs[k] for k in keys], axis=0)

# Cascade: NM → [0,0,0]
# Threshold sweep using train distribution as guide
best_t2_thresh = {}
for col in ["S","V","H"]:
    train_pos_rate = {"S": 804/2303, "V": 314/2303, "H": 589/2303}[col]
    target_count = int(train_pos_rate * len(te_texts))
    # Find threshold that produces ~target_count positives
    probs_sorted = np.sort(t2_final_probs[col])[::-1]
    best_t = 0.5
    if target_count < len(probs_sorted):
        best_t = float(probs_sorted[min(target_count, len(probs_sorted)-1)])
    best_t2_thresh[col] = max(0.1, min(0.9, best_t))
    print(f"  T2 {col}: thresh={best_t2_thresh[col]:.3f}, target~{target_count}")

# T3: ensemble + threshold
best_t3 = t3_probs["ensemble"]
# Bias search
best_t3_bias = (0, 0); best_t3_val = 0
# Without gold we just use balanced prediction
t3_final = [t3_ln[i] for i in best_t3.argmax(1)]
print(f"T3 final: {Counter(t3_final)}")

# ============ SAVE ============
print("\n" + "#"*60 + "\nSAVING\n" + "#"*60)
os.makedirs("release", exist_ok=True)

with open("release/task_1_predictions.csv","w",newline="") as f:
    w = csv.writer(f); w.writerow(["id","preds"])
    for i,p in enumerate(t1_final,1): w.writerow([f"T1_TEST_{i:04d}",p])

with open("release/task_2_predictions.csv","w",newline="") as f:
    w = csv.writer(f); w.writerow(["id","S","V","H"])
    for i in range(len(te_texts)):
        if t1_final[i] == "NM":
            s,v,h = 0,0,0
        else:
            s = 1 if t2_final_probs["S"][i] >= best_t2_thresh["S"] else 0
            v = 1 if t2_final_probs["V"][i] >= best_t2_thresh["V"] else 0
            h = 1 if t2_final_probs["H"][i] >= best_t2_thresh["H"] else 0
        w.writerow([f"T2_TEST_{i+1:04d}",s,v,h])

with open("release/task_3_predictions.csv","w",newline="") as f:
    w = csv.writer(f); w.writerow(["id","preds"])
    for i,p in enumerate(t3_final,1): w.writerow([f"T3_TEST_{i:04d}",p])

# Save probs for further tuning
np.savez("results/v3_probs.npz",
    **{f"t1_{k}":v for k,v in t1_probs.items()},
    **{f"t2_{k}":v for k,v in t2_probs.items()},
    **{f"t3_{k}":v for k,v in t3_probs.items()})

t2_f = np.array([[1 if t2_final_probs["S"][i]>=best_t2_thresh["S"] else 0,
                   1 if t2_final_probs["V"][i]>=best_t2_thresh["V"] else 0,
                   1 if t2_final_probs["H"][i]>=best_t2_thresh["H"] else 0] if t1_final[i]=="M" else [0,0,0] for i in range(len(te_texts))])
print(f"\nFINAL:")
print(f"  T1: {Counter(t1_final)}")
print(f"  T2: S={t2_f[:,0].sum()} V={t2_f[:,1].sum()} H={t2_f[:,2].sum()}")
print(f"  T3: {Counter(t3_final)}")
print("\nALL DONE")
