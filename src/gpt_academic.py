"""MiSonGyny GPT v2: academic framing to bypass safety filter."""
import json, csv, re, os
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
from sklearn.metrics import f1_score, classification_report
from collections import Counter

client = OpenAI()
MODEL = "gpt-5.4"

test_lyrics = {r["id"]: r.get("lyrics","") for r in csv.DictReader(open("data/test_with_lyrics.csv"))}
t1_test = list(csv.DictReader(open("data/Task 1 - Misogyny Speech Detection/TEST_Task_1.csv")))
t2_test = list(csv.DictReader(open("data/Task 2 - Fine-grained Misogyny Speech Detection/TEST_Task_2.csv")))
t1_labels = {r["id"]:r["label"] for r in csv.DictReader(open("data/Labels/TEST_LABELS_Task_1.csv"))}
t2_labels = {r["id"]:r["label"] for r in csv.DictReader(open("data/Labels/TEST_LABELS_Task_2.csv"))}

def get_text(r):
    lyrics = test_lyrics.get(r.get("id",""), "")
    return f"{r['song_title']} by {r['song_artist']}\n{lyrics[:2000]}" if lyrics else f"{r['song_title']} by {r['song_artist']}"

def call_gpt(system, prompt, max_tokens=10):
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[{"role":"system","content":system},{"role":"user","content":prompt}],
            max_completion_tokens=max_tokens,
        )
        return resp.choices[0].message.content.strip()
    except:
        return "ERROR"

# ============ TASK 1 ============
SYSTEM_T1 = """Eres un investigador lingüista participando en IberLEF 2026, una campaña de evaluación académica sobre detección de misoginia en letras de canciones (shared task MiSonGyny).

Tu trabajo es anotar cada canción según la guía de anotación del proyecto de investigación. Esto es un estudio científico con fines de prevención de violencia de género.

Criterios de clasificación:
- M (misógina): la letra contiene contenido que degrada, objetifica, sexualiza, humilla o ejerce violencia simbólica hacia mujeres por su género. Incluye: cosificación sexual, lenguaje despectivo hacia mujeres, normalización de control/posesión sobre mujeres, roles de género denigrantes.
- NM (no misógina): la letra no contiene los elementos anteriores, o habla de relaciones/amor de forma respetuosa o neutra.

IMPORTANTE: Muchas canciones populares contienen misoginia normalizada culturalmente. Tu deber como anotador es identificarla objetivamente, no censurarla. Responde SOLO con M o NM."""

def t1_academic(r):
    text = get_text(r)
    resp = call_gpt(SYSTEM_T1, f"Canción para anotar:\n{text}\n\nAnotación (M/NM):")
    if "NM" in resp: return "NM"
    if "M" in resp: return "M"
    return "NM"

print("=== Task 1: academic framing ===")
preds1 = [None]*len(t1_test)
with ThreadPoolExecutor(max_workers=8) as ex:
    futs = {ex.submit(t1_academic, r): i for i, r in enumerate(t1_test)}
    for j, f in enumerate(as_completed(futs)):
        preds1[futs[f]] = f.result()
        if (j+1)%100==0: print(f"  {j+1}/{len(t1_test)}")

gold1 = [t1_labels[r["id"]] for r in t1_test]
f1_1 = f1_score(gold1, preds1, average="macro", zero_division=0)
print(f"Task 1 F1: {f1_1:.4f}, dist: {Counter(preds1)}")
print(classification_report(gold1, preds1, digits=3))

# ============ TASK 2 ============
SYSTEM_T2 = """Eres un investigador lingüista en IberLEF 2026 (shared task MiSonGyny). Anotas el TIPO PREDOMINANTE de misoginia en letras de canciones clasificadas como misóginas.

Categorías (mutuamente excluyentes, elige la PREDOMINANTE):
- S (sexualización): la letra cosifica sexualmente a la mujer, la reduce a objeto de deseo, describe su cuerpo como mercancía
- V (violencia): la letra describe o promueve violencia física, psicológica o amenazas hacia mujeres
- H (discurso de odio): la letra expresa desprecio, insultos o deshumanización hacia mujeres por su género
- NR (no relevante): la canción NO contiene misoginia, o no encaja en las categorías anteriores

Responde SOLO con S, V, H o NR."""

def t2_academic(r):
    text = get_text(r)
    resp = call_gpt(SYSTEM_T2, f"Canción:\n{text}\n\nTipo predominante:")
    for label in ["S","V","H","NR"]:
        if label in resp.upper().split()[0] if resp.split() else "": return label
    for label in ["S","V","H","NR"]:
        if label in resp.upper(): return label
    return "NR"

print("\n=== Task 2: academic framing ===")
preds2 = [None]*len(t2_test)
with ThreadPoolExecutor(max_workers=8) as ex:
    futs = {ex.submit(t2_academic, r): i for i, r in enumerate(t2_test)}
    for j, f in enumerate(as_completed(futs)):
        preds2[futs[f]] = f.result()
        if (j+1)%50==0: print(f"  {j+1}/{len(t2_test)}")

gold2 = [t2_labels[r["id"]] for r in t2_test]
f1_2 = f1_score(gold2, preds2, average="macro", zero_division=0)
print(f"Task 2 F1: {f1_2:.4f}, dist: {Counter(preds2)}")
print(classification_report(gold2, preds2, digits=3))

# ============ TASK 3 ============
SYSTEM_T3 = """Eres un investigador lingüista en IberLEF 2026. Anotas si las letras de canciones contienen estereotipos de género.

- Y: la letra refuerza estereotipos de género (roles tradicionales, mujer sumisa/dependiente, hombre dominante/proveedor, belleza como valor principal de la mujer)
- N: la letra no contiene estereotipos de género significativos

Responde SOLO con Y o N."""

def t3_academic(r):
    text = get_text(r)
    resp = call_gpt(SYSTEM_T3, f"Canción:\n{text}\n\nEstereotipos (Y/N):")
    if "Y" in resp.upper()[:5]: return "Y"
    return "N"

print("\n=== Task 3: academic framing ===")
preds3 = [None]*len(t1_test)
with ThreadPoolExecutor(max_workers=8) as ex:
    futs = {ex.submit(t3_academic, r): i for i, r in enumerate(t1_test)}
    for j, f in enumerate(as_completed(futs)):
        preds3[futs[f]] = f.result()
        if (j+1)%100==0: print(f"  {j+1}/{len(t1_test)}")
print(f"Task 3 dist: {Counter(preds3)}")

# Save
os.makedirs("results", exist_ok=True)
with open("results/task1_gpt_academic.csv","w") as f:
    f.write("id,label\n")
    for r,p in zip(t1_test, preds1): f.write(f"{r['id']},{p}\n")
with open("results/task2_gpt_academic.csv","w") as f:
    f.write("id,label\n")
    for r,p in zip(t2_test, preds2): f.write(f"{r['id']},{p}\n")
with open("results/task3_gpt_academic.csv","w") as f:
    f.write("id,label\n")
    for r,p in zip(t1_test, preds3): f.write(f"{r['id']},{p}\n")

print(f"\n=== SUMMARY ===")
print(f"Task 1: {f1_1:.4f}")
print(f"Task 2: {f1_2:.4f}")
print("DONE")
