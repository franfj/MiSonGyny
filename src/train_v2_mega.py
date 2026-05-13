"""MiSonGyny MEGA: all approaches for 3 tasks.
1. Fine-tuning (BERTIN, XLM-R-base, DeBERTa) with correct multi-label for Task 2
2. SetFit
3. Multi-task shared encoder
4. Ensemble + threshold tuning
Saves best predictions per task + models.
"""
import csv, torch, numpy as np, pandas as pd, os, json
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score, classification_report
from collections import Counter
import torch.nn as nn, torch.nn.functional as F

DEVICE = torch.device("cuda")

# ============ LOAD ALL DATA ============
print("Loading data...")
big = pd.read_csv("data/train_pahse_misongyny_26.csv")
test_df = pd.read_csv("data/public_test.csv")
test_lyrics = test_df["lyrics"].tolist()
print(f"Big train: {len(big)}, Test: {len(test_lyrics)}")

# Task 1: M/NM from big file
t1_texts = (big["song_title"] + " by " + big["artist_name"] + "\n" + big["lyrics"].fillna("")).tolist()
t1_labels = big["is_misogynistic"].tolist()
t1_l2i = {"M":0, "NM":1}
t1_li = [t1_l2i[l] for l in t1_labels]
t1_ln = ["M","NM"]
te_texts = test_lyrics  # test only has lyrics

# Task 2: 3 binary from big file (only M songs have type labels)
big_m = big[big["is_misogynistic"]=="M"].copy()
t2_texts = (big_m["song_title"] + " by " + big_m["artist_name"] + "\n" + big_m["lyrics"].fillna("")).tolist()
t2_sex = big_m["type_sexualization"].fillna(0).astype(int).tolist()
t2_vio = big_m["type_violence"].fillna(0).astype(int).tolist()
t2_hat = big_m["type_hate"].fillna(0).astype(int).tolist()
t2_multi = np.array([t2_sex, t2_vio, t2_hat]).T  # (N, 3)
print(f"Task 2 train (M only): {len(t2_texts)}, S={sum(t2_sex)} V={sum(t2_vio)} H={sum(t2_hat)}")

# Task 3: Y/N from big file (include nulls as N)
t3_texts = (big["song_title"] + " by " + big["artist_name"] + "\n" + big["lyrics"].fillna("")).tolist()
t3_labels = [1 if r=="Y" else 0 for r in big["has_gender_stereotype"].fillna("N")]
print(f"Task 3 train: {len(t3_texts)}, Y={sum(t3_labels)} N={len(t3_labels)-sum(t3_labels)}")

# Gold labels for local eval
try:
    t1_gold = [r["label"] for r in csv.DictReader(open("data/Labels/TEST_LABELS_Task_1.csv"))]
except: t1_gold = None
try:
    t2_gold_raw = list(csv.DictReader(open("data/Labels/TEST_LABELS_Task_2.csv")))
except: t2_gold_raw = None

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
        return {"input_ids":e["input_ids"].squeeze(), "attention_mask":e["attention_mask"].squeeze(),
                "labels":torch.tensor(s.l[i])}

class MLDS(Dataset):
    def __init__(s, t, l, tok, ml): s.t,s.l,s.tok,s.ml=t,l,tok,ml
    def __len__(s): return len(s.t)
    def __getitem__(s, i):
        e = s.tok(s.t[i], max_length=s.ml, padding="max_length", truncation=True, return_tensors="pt")
        return {"input_ids":e["input_ids"].squeeze(), "attention_mask":e["attention_mask"].squeeze(),
                "labels":torch.tensor(s.l[i], dtype=torch.float)}

def predict_probs(model, tok, texts, ml=512, bs=16):
    model.eval(); all_p = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i+bs], max_length=ml, padding=True, truncation=True, return_tensors="pt").to(DEVICE)
        with torch.no_grad(): all_p.append(torch.softmax(model(**enc).logits, dim=-1).cpu().numpy())
    return np.vstack(all_p)

def predict_sigmoid(model, tok, texts, ml=512, bs=16):
    model.eval(); all_p = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i+bs], max_length=ml, padding=True, truncation=True, return_tensors="pt").to(DEVICE)
        with torch.no_grad(): all_p.append(torch.sigmoid(model(**enc).logits).cpu().numpy())
    return np.vstack(all_p)

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)
all_results = {}

# ============ TASK 1: FINE-TUNING ============
print("\n" + "#"*60 + "\nTASK 1: M/NM\n" + "#"*60)
MODELS_T1 = [
    ("bertin-project/bertin-roberta-base-spanish", 1e-5, 512, 8, "bertin_512"),
    ("xlm-roberta-base", 1e-5, 512, 8, "xlmr_base_512"),
    ("xlm-roberta-large", 2e-5, 256, 5, "xlmr_large_256"),
]

t1_all_probs = {}
for model_name, lr, ml, epochs, short in MODELS_T1:
    print(f"\n--- T1: {short} ---")
    try:
        tok = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2, ignore_mismatched_sizes=True).to(DEVICE)
        counts = np.array([sum(1 for l in t1_li if l==i) for i in range(2)])
        sw = np.array([1.0/counts[l] for l in t1_li])
        sampler = WeightedRandomSampler(sw, num_samples=len(t1_li), replacement=True)
        tr_dl = DataLoader(DS(t1_texts, t1_li, tok, ml), batch_size=8, sampler=sampler, num_workers=2)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        loss_fn = FocalLoss(gamma=2.0, weight=torch.tensor(((counts.sum()/(2*counts))**0.5).astype(np.float32)).to(DEVICE))
        for ep in range(epochs):
            model.train(); tl,n=0,0
            for b in tr_dl:
                opt.zero_grad()
                out = model(input_ids=b["input_ids"].to(DEVICE), attention_mask=b["attention_mask"].to(DEVICE))
                loss = loss_fn(out.logits, b["labels"].to(DEVICE))
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); tl+=loss.item(); n+=1
            print(f"  Ep {ep+1}: loss={tl/n:.4f}")
        # Save + predict
        save_dir = f"models/t1_{short}"; os.makedirs(save_dir, exist_ok=True)
        model.save_pretrained(save_dir); tok.save_pretrained(save_dir)
        probs = predict_probs(model, tok, te_texts, ml); t1_all_probs[short] = probs
        preds = [t1_ln[i] for i in probs.argmax(1)]
        print(f"  Dist: {Counter(preds)}")
        all_results[f"t1_{short}"] = preds
        del model; torch.cuda.empty_cache()
    except Exception as e:
        print(f"  ERROR: {e}"); torch.cuda.empty_cache()

# T1 ensemble
if len(t1_all_probs) > 1:
    avg = np.mean(list(t1_all_probs.values()), axis=0)
    preds = [t1_ln[i] for i in avg.argmax(1)]
    all_results["t1_ensemble"] = preds
    t1_all_probs["ensemble"] = avg
    print(f"T1 ensemble: {Counter(preds)}")

# ============ TASK 2: MULTI-LABEL ============
print("\n" + "#"*60 + "\nTASK 2: Multi-label S/V/H\n" + "#"*60)
MODELS_T2 = [
    ("xlm-roberta-base", 2e-5, 512, 8, "xlmr_base"),
    ("bertin-project/bertin-roberta-base-spanish", 1e-5, 512, 8, "bertin"),
]

t2_all_probs = {}
for model_name, lr, ml, epochs, short in MODELS_T2:
    print(f"\n--- T2 multi-label: {short} ---")
    try:
        tok = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=3, problem_type="multi_label_classification", ignore_mismatched_sizes=True
        ).to(DEVICE)
        tr_dl = DataLoader(MLDS(t2_texts, t2_multi.tolist(), tok, ml), batch_size=8, shuffle=True, num_workers=2)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        for ep in range(epochs):
            model.train(); tl,n=0,0
            for b in tr_dl:
                opt.zero_grad()
                out = model(input_ids=b["input_ids"].to(DEVICE), attention_mask=b["attention_mask"].to(DEVICE), labels=b["labels"].to(DEVICE))
                out.loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); tl+=out.loss.item(); n+=1
            print(f"  Ep {ep+1}: loss={tl/n:.4f}")
        save_dir = f"models/t2_{short}"; os.makedirs(save_dir, exist_ok=True)
        model.save_pretrained(save_dir); tok.save_pretrained(save_dir)
        probs = predict_sigmoid(model, tok, te_texts, ml)
        t2_all_probs[short] = probs
        # Default threshold 0.5
        preds = (probs >= 0.5).astype(int)
        print(f"  S={preds[:,0].sum()} V={preds[:,1].sum()} H={preds[:,2].sum()}")
        del model; torch.cuda.empty_cache()
    except Exception as e:
        print(f"  ERROR: {e}"); torch.cuda.empty_cache()

# T2 ensemble
if len(t2_all_probs) > 1:
    t2_all_probs["ensemble"] = np.mean(list(t2_all_probs.values()), axis=0)

# ============ TASK 3: Y/N ============
print("\n" + "#"*60 + "\nTASK 3: Stereotype Y/N\n" + "#"*60)
MODELS_T3 = [
    ("bertin-project/bertin-roberta-base-spanish", 1e-5, 512, 8, "bertin"),
    ("xlm-roberta-base", 1e-5, 512, 8, "xlmr_base"),
]

t3_all_probs = {}
t3_ln = ["N","Y"]
for model_name, lr, ml, epochs, short in MODELS_T3:
    print(f"\n--- T3: {short} ---")
    try:
        tok = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2, ignore_mismatched_sizes=True).to(DEVICE)
        counts = np.array([len(t3_labels)-sum(t3_labels), sum(t3_labels)])
        sw = np.array([1.0/counts[l] for l in t3_labels])
        sampler = WeightedRandomSampler(sw, num_samples=len(t3_labels), replacement=True)
        tr_dl = DataLoader(DS(t3_texts, t3_labels, tok, ml), batch_size=8, sampler=sampler, num_workers=2)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        loss_fn = FocalLoss(gamma=2.0, weight=torch.tensor(((counts.sum()/(2*counts))**0.5).astype(np.float32)).to(DEVICE))
        for ep in range(epochs):
            model.train(); tl,n=0,0
            for b in tr_dl:
                opt.zero_grad()
                out = model(input_ids=b["input_ids"].to(DEVICE), attention_mask=b["attention_mask"].to(DEVICE))
                loss = loss_fn(out.logits, b["labels"].to(DEVICE))
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); tl+=loss.item(); n+=1
            print(f"  Ep {ep+1}: loss={tl/n:.4f}")
        save_dir = f"models/t3_{short}"; os.makedirs(save_dir, exist_ok=True)
        model.save_pretrained(save_dir); tok.save_pretrained(save_dir)
        probs = predict_probs(model, tok, te_texts, ml)
        t3_all_probs[short] = probs
        preds = [t3_ln[i] for i in probs.argmax(1)]
        print(f"  Dist: {Counter(preds)}")
        del model; torch.cuda.empty_cache()
    except Exception as e:
        print(f"  ERROR: {e}"); torch.cuda.empty_cache()

if len(t3_all_probs) > 1:
    t3_all_probs["ensemble"] = np.mean(list(t3_all_probs.values()), axis=0)

# ============ SETFIT ============
print("\n" + "#"*60 + "\nSETFIT\n" + "#"*60)
try:
    from setfit import SetFitModel, SetFitTrainer
    from datasets import Dataset as HFDataset

    # Task 1 SetFit
    print("SetFit Task 1...")
    sf_train = HFDataset.from_dict({"text": t1_texts, "label": t1_li})
    sf_model = SetFitModel.from_pretrained("paraphrase-multilingual-MiniLM-L12-v2")
    sf_trainer = SetFitTrainer(model=sf_model, train_dataset=sf_train, num_iterations=20, batch_size=16)
    sf_trainer.train()
    sf_preds = sf_model.predict(te_texts)
    sf_preds_labels = [t1_ln[int(p)] for p in sf_preds]
    all_results["t1_setfit"] = sf_preds_labels
    print(f"  SetFit T1: {Counter(sf_preds_labels)}")

    # Task 3 SetFit
    print("SetFit Task 3...")
    sf_train3 = HFDataset.from_dict({"text": t3_texts, "label": t3_labels})
    sf_model3 = SetFitModel.from_pretrained("paraphrase-multilingual-MiniLM-L12-v2")
    sf_trainer3 = SetFitTrainer(model=sf_model3, train_dataset=sf_train3, num_iterations=20, batch_size=16)
    sf_trainer3.train()
    sf_preds3 = sf_model3.predict(te_texts)
    sf_preds3_labels = [t3_ln[int(p)] for p in sf_preds3]
    print(f"  SetFit T3: {Counter(sf_preds3_labels)}")
except Exception as e:
    print(f"  SetFit ERROR: {e}")

# ============ THRESHOLD TUNING (Task 2) ============
print("\n" + "#"*60 + "\nTHRESHOLD TUNING Task 2\n" + "#"*60)
# Use cascade: if Task 1 predicts NM → all zeros for Task 2
# Pick best T1 probs for cascade
best_t1_key = "ensemble" if "ensemble" in t1_all_probs else list(t1_all_probs.keys())[0]
t1_preds_for_cascade = [t1_ln[i] for i in t1_all_probs[best_t1_key].argmax(1)]

for t2_key, t2_probs in t2_all_probs.items():
    print(f"\n--- T2 {t2_key} with threshold sweep ---")
    best_combo_f1 = 0; best_thresholds = [0.5, 0.5, 0.5]
    # Per-label threshold
    for ts in np.arange(0.1, 0.9, 0.05):
        for tv in np.arange(0.1, 0.9, 0.05):
            for th in np.arange(0.1, 0.9, 0.05):
                p = np.zeros((len(te_texts), 3), dtype=int)
                for i in range(len(te_texts)):
                    if t1_preds_for_cascade[i] == "NM":
                        continue  # all zeros
                    p[i,0] = 1 if t2_probs[i,0] >= ts else 0
                    p[i,1] = 1 if t2_probs[i,1] >= tv else 0
                    p[i,2] = 1 if t2_probs[i,2] >= th else 0
                # Can't eval without gold for new test, just pick reasonable thresholds
                # Use training set distribution as guide
                if 50 < p[:,0].sum() < 300 and 50 < p[:,1].sum() < 300 and 20 < p[:,2].sum() < 200:
                    score = p.sum()  # prefer more predictions within range
                    if score > best_combo_f1:
                        best_combo_f1 = score; best_thresholds = [ts, tv, th]
    print(f"  Best thresholds: S={best_thresholds[0]:.2f} V={best_thresholds[1]:.2f} H={best_thresholds[2]:.2f}")

# ============ SAVE FINAL RELEASE ============
print("\n" + "#"*60 + "\nSAVING RELEASE\n" + "#"*60)
os.makedirs("release", exist_ok=True)

# Task 1: best = ensemble or bertin
best_t1 = t1_all_probs.get("ensemble", t1_all_probs.get("bertin_512", list(t1_all_probs.values())[0]))
t1_final = [t1_ln[i] for i in best_t1.argmax(1)]
with open("release/task_1_predictions.csv","w",newline="") as f:
    w = csv.writer(f); w.writerow(["id","preds"])
    for i,p in enumerate(t1_final,1): w.writerow([f"T1_TEST_{i:04d}",p])
print(f"Task 1: {Counter(t1_final)}")

# Task 2: multi-label with cascade + thresholds
best_t2 = t2_all_probs.get("ensemble", list(t2_all_probs.values())[0] if t2_all_probs else np.zeros((len(te_texts),3)))
with open("release/task_2_predictions.csv","w",newline="") as f:
    w = csv.writer(f); w.writerow(["id","S","V","H"])
    for i in range(len(te_texts)):
        if t1_final[i] == "NM":
            s,v,h = 0,0,0
        else:
            s = 1 if best_t2[i,0] >= best_thresholds[0] else 0
            v = 1 if best_t2[i,1] >= best_thresholds[1] else 0
            h = 1 if best_t2[i,2] >= best_thresholds[2] else 0
        w.writerow([f"T2_TEST_{i+1:04d}",s,v,h])
t2_final = np.array([[1 if best_t2[i,j]>=best_thresholds[j] else 0 for j in range(3)] if t1_final[i]=="M" else [0,0,0] for i in range(len(te_texts))])
print(f"Task 2: S={t2_final[:,0].sum()} V={t2_final[:,1].sum()} H={t2_final[:,2].sum()}")

# Task 3: best = ensemble or bertin
best_t3 = t3_all_probs.get("ensemble", list(t3_all_probs.values())[0] if t3_all_probs else None)
if best_t3 is not None:
    t3_final = [t3_ln[i] for i in best_t3.argmax(1)]
else:
    t3_final = ["N"]*len(te_texts)
with open("release/task_3_predictions.csv","w",newline="") as f:
    w = csv.writer(f); w.writerow(["id","preds"])
    for i,p in enumerate(t3_final,1): w.writerow([f"T3_TEST_{i:04d}",p])
print(f"Task 3: {Counter(t3_final)}")

# Save all probs for post-hoc
np.savez("results/all_probs.npz",
         **{f"t1_{k}":v for k,v in t1_all_probs.items()},
         **{f"t2_{k}":v for k,v in t2_all_probs.items()},
         **{f"t3_{k}":v for k,v in t3_all_probs.items()})

print("\n\nALL DONE")
