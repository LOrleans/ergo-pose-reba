# =============================================================
# Célula de Colab: baixa o SAFELIFT (Zenodo 18243098, CC BY-NC-SA 4.0)
# direto para o seu Drive e copia uma seleção de vídeos para ergo_bruto/videos.
# Tempo esperado: 1 a 3 min (cerca de 160 MB sem o ambiente 4).
# =============================================================
import os, json, zipfile, shutil, hashlib, random, urllib.request
from pathlib import Path

# --- 1. Caminhos (ajuste BASE se a pasta ergo-pose estiver em outro lugar) ---
try:
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError:
    pass  # fora do Colab (teste local)
BASE = Path(os.environ.get('ERGO_BASE', '/content/drive/MyDrive/ergo-pose'))
assert (BASE / 'ergo_bruto').exists(), f'Não achei {BASE}/ergo_bruto: ajuste BASE'

BRUTO = BASE / '02_brutos' / 'safelift'
DEST_VIDEOS = BASE / 'ergo_bruto' / 'videos'
BRUTO.mkdir(parents=True, exist_ok=True)
DEST_VIDEOS.mkdir(parents=True, exist_ok=True)

# --- 2. Arquivos (URLs e tamanhos conferidos na API do Zenodo em 10/12/2026) ---
REC = 'https://zenodo.org/api/records/18243098/files/{}/content'
ARQUIVOS = [
    'annotations.json', 'count_subjects.txt',
    'video_env_1_anonymized.zip',           # 25.7 MB, lateral, 1280x720
    'video_env_1_oblique_anonymized.zip',   # 25.5 MB, diagonal
    'video_env_2_anonymized.zip',           #  4.3 MB, lateral, 480x864 (retrato)
    'video_env_2_oblique_anonymized.zip',   #  4.4 MB
    'video_env_3_anonymized.zip',           # 45.1 MB, lateral, 1920x1088
    'video_env_3_oblique_anonymized.zip',   # 51.8 MB, diagonal
]
INCLUIR_ENV4 = False  # True baixa mais 354 MB (env 4: 49 vídeos, 4 pessoas)
if INCLUIR_ENV4:
    ARQUIVOS += ['video_env_4_anonymized.zip', 'video_env_4_oblique_anonymized.zip']

for nome in ARQUIVOS:
    alvo = BRUTO / nome
    if alvo.exists() and alvo.stat().st_size > 0:
        print('já existe:', nome); continue
    print('baixando', nome, '...')
    urllib.request.urlretrieve(REC.format(nome), alvo)

# --- 3. Descompacta ---
for z in sorted(BRUTO.glob('*.zip')):
    pasta = BRUTO / z.stem
    if not pasta.exists():
        with zipfile.ZipFile(z) as zf:
            zf.extractall(pasta)
videos = sorted(p for p in BRUTO.rglob('*.mp4'))
print(len(videos), 'vídeos no total')

# --- 4. Seleção para hoje: só câmera LATERAL (melhor para ângulos), poucos por pessoa ---
# O prefixo do nome do arquivo identifica a pessoa (ex.: gd_0006.mp4 -> 'gd').
POR_PESSOA = 1          # hoje: 1 vídeo por pessoa (~13 vídeos, ~70 quadros a 1 quadro/s). Para 15/12, use 3.
random.seed(0)
laterais = [v for v in videos if 'oblique' not in str(v.parent)]
grupos = {}
for v in laterais:
    pessoa = v.stem.split('_')[0].split('-')[0]
    grupos.setdefault((v.parent.name, pessoa), []).append(v)
copiados = 0
for (amb, pessoa), lista in sorted(grupos.items()):
    for v in random.sample(lista, min(POR_PESSOA, len(lista))):
        novo = DEST_VIDEOS / f'safelift_{amb.replace("video_","").replace("_anonymized","")}_{v.name}'
        if not novo.exists():
            shutil.copy2(v, novo); copiados += 1
print('copiados para ergo_bruto/videos:', copiados)
print('Dica: no notebook, divida treino/val/teste por PESSOA (prefixo do nome), não só por vídeo.')

# --- 5. Licença ao lado dos dados ---
(BRUTO / 'LICENCA.txt').write_text(
    'SAFELIFT Dataset (Zenodo 10.5281/zenodo.18243098, versão nova de "Lift It Up Right", 16743120)\n'
    'Autores: G. Dibenedetto, P. Lops, P. Lovreglio, M. Polignano, R. Ravallese, H. Torkamaan\n'
    'Licença: CC BY-NC-SA 4.0  https://creativecommons.org/licenses/by-nc-sa/4.0/\n'
    'Uso: acadêmico/não comercial, com atribuição; obras derivadas sob a mesma licença.\n'
    'Não publique os vídeos ou quadros brutos no GitHub; publique só o link e este script.\n',
    encoding='utf-8')
print('ok')
