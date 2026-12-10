# =============================================================
# Substitui a seção 5.3 quando o conjunto vem do SAFELIFT com pseudo-rótulos.
# Rodar no notebook com: exec(open(BASE / "04_scripts/03_carregar_dataset.py").read())
#  - Baixa o SAFELIFT (Zenodo 18243098, ~160 MB) para BASE/02_brutos/safelift, se faltar
#  - Lê BASE/cvat/rotulos_pseudo.zip (labels/train|val|test, divididos por PESSOA)
#  - Extrai do vídeo exatamente os quadros que têm rótulo (nome: ..._fNNNNN = índice do quadro)
#  - Treino e validação: pseudo-rótulos do YOLO26x-pose (professor)
#  - Teste: se existir BASE/cvat/teste_corrigido/*.txt, esses rótulos (corrigidos pelo
#    aluno) substituem os pseudo-rótulos do teste
# =============================================================
import shutil, yaml, json, zipfile, urllib.request, re
from pathlib import Path
import cv2

SL = BASE / "02_brutos" / "safelift"
SL.mkdir(parents=True, exist_ok=True)
REC = "https://zenodo.org/api/records/18243098/files/{}/content"
for env in (1, 2, 3):
    for vista in ("", "_oblique"):
        nome = f"video_env_{env}{vista}_anonymized.zip"
        z = SL / nome
        if not z.exists():
            print("baixando", nome); urllib.request.urlretrieve(REC.format(nome), z)
        if not (SL / z.stem).exists():
            with zipfile.ZipFile(z) as zf: zf.extractall(SL / z.stem)
videos = {(re.search(r"video_env_(\d)", str(v)).group(1), "obl" if "oblique" in str(v.parent) else "lat", v.stem): v
          for v in SL.rglob("*.mp4")}

DS = LOCAL / "ergo_dataset"
shutil.rmtree(DS, ignore_errors=True)
with zipfile.ZipFile(BASE / "cvat/rotulos_pseudo.zip") as zf: zf.extractall(DS)

# quadros necessários, agrupados por vídeo
pedidos = {}
for lb in DS.glob("labels/*/*.txt"):
    m = re.match(r"sl_e(\d)(lat|obl)_[^_]+_(.+)_f(\d{5})$", lb.stem)
    env, vista, vstem, idx = m.group(1), m.group(2), m.group(3), int(m.group(4))
    pedidos.setdefault((env, vista, vstem), []).append((idx, lb))
faltando = 0
for chave, lista in pedidos.items():
    cap = cv2.VideoCapture(str(videos[chave])); alvo = {i: lb for i, lb in lista}; i = 0
    while alvo:
        ok, fr = cap.read()
        if not ok: break
        if i in alvo:
            lb = alvo.pop(i); d = DS / "images" / lb.parent.name; d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / (lb.stem + ".jpg")), fr)
        i += 1
    cap.release(); faltando += len(alvo)
print("quadros não encontrados:", faltando)

corr = BASE / "cvat/teste_corrigido"
testes = sorted((DS / "labels/test").glob("*.txt"))
n_corr = 0
if corr.exists():
    for t in testes:
        c = corr / t.name
        if c.exists():
            shutil.copy(c, t); n_corr += 1
print(f"Teste: {n_corr} de {len(testes)} rótulos corrigidos pelo aluno")
if n_corr < len(testes):
    print("ATENÇÃO: o teste ainda usa pseudo-rótulos em parte; as métricas do teste ficam otimistas.")

grupo = lambda p: Path(p).stem.rsplit("_f", 1)[0]
DATA_ERGO = str(DS / "ergo.yaml")
yaml.safe_dump({"path": str(DS), "train": "images/train", "val": "images/val", "test": "images/test",
                "kpt_shape": [17, 3], "flip_idx": ergo.FLIP_IDX, "names": {0: "person"}}, open(DATA_ERGO, "w"))
for s in ["train", "val", "test"]:
    print(f"{s:5s}: {len(list((DS / 'images' / s).glob('*')))} imagens")
json.dump({"teste_corrigidos": n_corr, "teste_total": len(testes)},
          open(BASE / "resultados/status_rotulos_teste.json", "w"))
