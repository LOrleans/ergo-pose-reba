"""
ergo.py - Ângulos articulares e pontuação REBA a partir dos 17 pontos-chave COCO.

Convenções
----------
- Pontos-chave em pixels, formato (17, 2) ou (17, 3) com confiança/visibilidade na 3a coluna.
- Coordenadas de imagem: x para a direita, y para baixo.
- Os ângulos são medidos no plano da imagem (2D). Eles só se aproximam dos ângulos reais
  quando a câmera vê a pessoa de lado (plano sagital). Isso é uma limitação do método
  e deve aparecer no texto do trabalho.

Referência da REBA: Hignett, S.; McAtamney, L. Rapid Entire Body Assessment (REBA).
Applied Ergonomics, 31(2), 201-205, 2000.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# --------------------------------------------------------------------------------------
# Índices COCO
# --------------------------------------------------------------------------------------
KP = {
    "nose": 0, "l_eye": 1, "r_eye": 2, "l_ear": 3, "r_ear": 4,
    "l_shoulder": 5, "r_shoulder": 6, "l_elbow": 7, "r_elbow": 8,
    "l_wrist": 9, "r_wrist": 10, "l_hip": 11, "r_hip": 12,
    "l_knee": 13, "r_knee": 14, "l_ankle": 15, "r_ankle": 16,
}
FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
SKELETON = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6),
            (5, 7), (6, 8), (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6)]
# Desvios-padrão por ponto usados no OKS do COCO
COCO_SIGMAS = np.array([.26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62,
                        1.07, 1.07, .87, .87, .89, .89]) / 10.0

ANGLE_NAMES = ["tronco", "pescoco", "braco_E", "braco_D", "cotovelo_E", "cotovelo_D",
               "joelho_E", "joelho_D"]


# --------------------------------------------------------------------------------------
# Geometria
# --------------------------------------------------------------------------------------
def _signed_angle(v_ref: np.ndarray, v: np.ndarray) -> float:
    """Ângulo de v_ref até v, em graus, no intervalo (-180, 180]. Positivo = sentido horário
    na tela (com y para baixo)."""
    a = math.atan2(v[1], v[0]) - math.atan2(v_ref[1], v_ref[0])
    a = (a + math.pi) % (2 * math.pi) - math.pi
    return math.degrees(a)


def _interior_angle(a, b, c) -> float:
    """Ângulo interno no vértice b (graus, 0-180)."""
    v1, v2 = np.asarray(a) - np.asarray(b), np.asarray(c) - np.asarray(b)
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if n == 0:
        return float("nan")
    return math.degrees(math.acos(np.clip(np.dot(v1, v2) / n, -1.0, 1.0)))


def _split(kpts):
    k = np.asarray(kpts, dtype=float)
    xy = k[:, :2]
    conf = k[:, 2] if k.shape[1] > 2 else np.ones(len(k))
    return xy, conf


def facing_direction(kpts, min_conf: float = 0.3) -> int:
    """+1 se a pessoa olha para a direita da imagem, -1 se para a esquerda.
    Usa o nariz (ou as orelhas) em relação ao ponto médio dos ombros."""
    xy, c = _split(kpts)
    sh = [i for i in (5, 6) if c[i] >= min_conf]
    if not sh:
        return 1
    sx = xy[sh, 0].mean()
    if c[0] >= min_conf:
        return 1 if xy[0, 0] >= sx else -1
    # Sem nariz: a orelha visível fica do lado oposto ao rosto em vista lateral
    ears = [i for i in (3, 4) if c[i] >= min_conf]
    if ears:
        return 1 if xy[ears, 0].mean() >= sx else -1
    return 1


def joint_angles(kpts, min_conf: float = 0.3) -> dict:
    """Calcula os ângulos usados pela REBA. Retorna NaN quando faltam pontos.

    Sinais (relativos à direção para onde a pessoa olha):
      tronco   > 0 = flexão (inclinação para frente), < 0 = extensão
      pescoco  > 0 = flexão em relação ao tronco,      < 0 = extensão
      braco_*  > 0 = flexão do ombro (braço à frente), < 0 = extensão
      cotovelo_* e joelho_* = flexão (0 = estendido)
    """
    xy, c = _split(kpts)
    ok = lambda *ids: all(c[i] >= min_conf for i in ids)
    s = facing_direction(kpts, min_conf)
    out = {k: float("nan") for k in ANGLE_NAMES}

    def mid(i, j):
        if ok(i, j):
            return (xy[i] + xy[j]) / 2
        if ok(i):
            return xy[i]
        if ok(j):
            return xy[j]
        return None

    sh_mid, hip_mid = mid(5, 6), mid(11, 12)
    up = np.array([0.0, -1.0])

    if sh_mid is not None and hip_mid is not None:
        trunk_v = sh_mid - hip_mid
        out["tronco"] = s * _signed_angle(up, trunk_v)
        head = mid(3, 4)
        if head is None and ok(0):
            head = xy[0]
        if head is not None:
            out["pescoco"] = s * _signed_angle(trunk_v, head - sh_mid)

    for side, (sh, el, wr, hp, kn, an) in {"E": (5, 7, 9, 11, 13, 15),
                                            "D": (6, 8, 10, 12, 14, 16)}.items():
        if ok(sh, el, hp):
            down_trunk = xy[hp] - xy[sh]
            a = -s * _signed_angle(down_trunk, xy[el] - xy[sh])
            # Braço acima da cabeça e levemente para trás ainda é flexão alta, não extensão
            out[f"braco_{side}"] = a + 360.0 if a < -135.0 else a
        if ok(sh, el, wr):
            out[f"cotovelo_{side}"] = 180.0 - _interior_angle(xy[sh], xy[el], xy[wr])
        if ok(hp, kn, an):
            out[f"joelho_{side}"] = 180.0 - _interior_angle(xy[hp], xy[kn], xy[an])
    return out


# --------------------------------------------------------------------------------------
# REBA
# --------------------------------------------------------------------------------------
# Tabela A [pescoço 1-3][tronco 1-5][pernas 1-4]
REBA_TABLE_A = np.array([
    [[1, 2, 3, 4], [2, 3, 4, 5], [2, 4, 5, 6], [3, 5, 6, 7], [4, 6, 7, 8]],
    [[1, 2, 3, 4], [3, 4, 5, 6], [4, 5, 6, 7], [5, 6, 7, 8], [6, 7, 8, 9]],
    [[3, 3, 5, 6], [4, 5, 6, 7], [5, 6, 7, 8], [6, 7, 8, 9], [7, 8, 9, 9]],
])
# Tabela B [braço 1-6][antebraço 1-2][punho 1-3]
REBA_TABLE_B = np.array([
    [[1, 2, 2], [1, 2, 3]],
    [[1, 2, 3], [2, 3, 4]],
    [[3, 4, 5], [4, 5, 5]],
    [[4, 5, 5], [5, 6, 7]],
    [[6, 7, 8], [7, 8, 8]],
    [[7, 8, 8], [8, 9, 9]],
])
# Tabela C [escore A 1-12][escore B 1-12]
REBA_TABLE_C = np.array([
    [1, 1, 1, 2, 3, 3, 4, 5, 6, 7, 7, 7],
    [1, 2, 2, 3, 4, 4, 5, 6, 6, 7, 7, 8],
    [2, 3, 3, 3, 4, 5, 6, 7, 7, 8, 8, 8],
    [3, 4, 4, 4, 5, 6, 7, 8, 8, 9, 9, 9],
    [4, 4, 4, 5, 6, 7, 8, 8, 9, 9, 9, 9],
    [6, 6, 6, 7, 8, 8, 9, 9, 10, 10, 10, 10],
    [7, 7, 7, 8, 9, 9, 9, 10, 10, 11, 11, 11],
    [8, 8, 8, 9, 10, 10, 10, 10, 10, 11, 11, 11],
    [9, 9, 9, 10, 10, 10, 11, 11, 11, 12, 12, 12],
    [10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 12],
    [11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12],
    [12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12],
])

RISK_LEVELS = [  # (mínimo, rótulo)
    (1, "insignificante"), (2, "baixo"), (4, "medio"), (8, "alto"), (11, "muito alto"),
]
RISK3 = ["baixo", "medio", "alto"]  # versão agrupada para conjuntos pequenos


def risk_level(score: int) -> str:
    label = RISK_LEVELS[0][1]
    for lo, name in RISK_LEVELS:
        if score >= lo:
            label = name
    return label


def risk3(score: int) -> str:
    """Agrupa em 3 classes: baixo (1-3), medio (4-7), alto (>=8)."""
    return "baixo" if score <= 3 else ("medio" if score <= 7 else "alto")


@dataclass
class RebaParams:
    """Fatores que não dá para medir com 17 pontos 2D. Preencha conforme a tarefa observada."""
    carga_kg: float = 0.0
    choque_ou_forca_rapida: bool = False
    pega: int = 0                 # 0 boa, 1 razoável, 2 ruim, 3 inaceitável
    atividade: int = 0            # +1 estático >1 min, +1 repetição >4x/min, +1 mudança brusca (0-3)
    punho: int = 1                # 1: 0-15°, 2: >15° (sem pontos de mão no COCO)
    pescoco_torcido: bool = False
    tronco_torcido: bool = False
    apoio_unilateral: bool = False  # pernas: apoio em um pé / instável
    braco_abduzido: bool = False
    ombro_elevado: bool = False
    braco_apoiado: bool = False
    tolerancia_neutro: float = 5.0  # graus considerados "ereto" para o tronco


def _score_neck(a, p):
    s = 1 if -p.tolerancia_neutro <= a <= 20 else 2
    return s + int(p.pescoco_torcido)


def _score_trunk(a, p):
    if abs(a) <= p.tolerancia_neutro:
        s = 1
    elif abs(a) <= 20:
        s = 2
    elif a <= 60:  # flexão 20-60 ou extensão > 20
        s = 3
    else:
        s = 4
    return s + int(p.tronco_torcido)


def _score_legs(knee, p):
    s = 2 if p.apoio_unilateral else 1
    if not math.isnan(knee):
        if 30 <= knee <= 60:
            s += 1
        elif knee > 60:
            s += 2
    return min(s, 4)


def _score_upper_arm(a, p):
    if -20 <= a <= 20:
        s = 1
    elif a < -20 or a <= 45:
        s = 2
    elif a <= 90:
        s = 3
    else:
        s = 4
    s += int(p.braco_abduzido) + int(p.ombro_elevado) - int(p.braco_apoiado)
    return int(np.clip(s, 1, 6))


def _score_lower_arm(elbow_flex):
    return 1 if 60 <= elbow_flex <= 100 else 2


def _nan_to(x, default):
    return default if (x is None or math.isnan(x)) else x


def reba(angles: dict, params: RebaParams | None = None) -> dict:
    """Calcula a REBA a partir de joint_angles(). Os dois lados do corpo são avaliados
    e o pior lado é reportado, como recomenda o método. Ângulos ausentes (NaN) recebem
    o valor neutro e são listados em 'faltando'."""
    p = params or RebaParams()
    faltando = [k for k, v in angles.items() if v is None or math.isnan(v)]

    neck = _score_neck(_nan_to(angles["pescoco"], 10.0), p)
    trunk = _score_trunk(_nan_to(angles["tronco"], 0.0), p)
    knee = max(_nan_to(angles["joelho_E"], -1), _nan_to(angles["joelho_D"], -1))
    legs = _score_legs(float("nan") if knee < 0 else knee, p)
    neck, trunk = min(neck, 3), min(trunk, 5)

    load = 0 if p.carga_kg < 5 else (1 if p.carga_kg <= 10 else 2)
    load += int(p.choque_ou_forca_rapida)
    score_a = int(REBA_TABLE_A[neck - 1, trunk - 1, legs - 1]) + load

    sides = {}
    for side in ("E", "D"):
        ua = _score_upper_arm(_nan_to(angles[f"braco_{side}"], 0.0), p)
        la = _score_lower_arm(_nan_to(angles[f"cotovelo_{side}"], 80.0))
        wr = int(np.clip(p.punho, 1, 3))
        b = int(REBA_TABLE_B[ua - 1, la - 1, wr - 1]) + int(np.clip(p.pega, 0, 3))
        sides[side] = {"braco": ua, "antebraco": la, "punho": wr, "escore_b": b}
    worst = max(sides, key=lambda k: sides[k]["escore_b"])
    score_b = sides[worst]["escore_b"]

    score_c = int(REBA_TABLE_C[min(score_a, 12) - 1, min(score_b, 12) - 1])
    final = score_c + int(np.clip(p.atividade, 0, 3))
    return {
        "pescoco": neck, "tronco": trunk, "pernas": legs, "escore_a": score_a,
        "lado_pior": worst, **{f"{k}_{worst}": v for k, v in sides[worst].items() if k != "escore_b"},
        "escore_b": score_b, "escore_c": score_c, "reba": final,
        "risco": risk_level(final), "risco3": risk3(final), "faltando": faltando,
        # Sem tronco ou sem nenhum braço visível, a pontuação não é confiável
        "completo": not (math.isnan(angles["tronco"]) or
                         (math.isnan(angles["braco_E"]) and math.isnan(angles["braco_D"]))),
    }


def reba_from_keypoints(kpts, params: RebaParams | None = None, min_conf: float = 0.3) -> dict:
    ang = joint_angles(kpts, min_conf=min_conf)
    return {"angulos": ang, **reba(ang, params)}


# --------------------------------------------------------------------------------------
# Avaliação
# --------------------------------------------------------------------------------------
def oks(pred, gt, area: float, sigmas: np.ndarray = COCO_SIGMAS) -> float:
    """Object Keypoint Similarity entre uma predição e um GT (pontos com v>0 no GT)."""
    p, g = np.asarray(pred, float), np.asarray(gt, float)
    vis = g[:, 2] > 0 if g.shape[1] > 2 else np.ones(len(g), bool)
    if vis.sum() == 0 or area <= 0:
        return 0.0
    d2 = ((p[:, :2] - g[:, :2]) ** 2).sum(1)
    e = d2 / (2 * (area + np.spacing(1)) * (2 * sigmas) ** 2)
    return float(np.exp(-e)[vis].mean())


def match_people(preds: list, gts: list, areas: list, thr: float = 0.5):
    """Casamento guloso por OKS. Retorna lista de (i_pred, i_gt, oks)."""
    pairs = sorted(((oks(p, g, a), i, j) for i, p in enumerate(preds)
                    for j, (g, a) in enumerate(zip(gts, areas))), reverse=True)
    used_p, used_g, out = set(), set(), []
    for s, i, j in pairs:
        if s < thr or i in used_p or j in used_g:
            continue
        used_p.add(i); used_g.add(j); out.append((i, j, s))
    return out


def angle_abs_errors(pred_angles: dict, gt_angles: dict) -> dict:
    """Erro absoluto em graus para cada ângulo disponível nos dois lados."""
    out = {}
    for k in ANGLE_NAMES:
        a, b = pred_angles.get(k, float("nan")), gt_angles.get(k, float("nan"))
        if not (math.isnan(a) or math.isnan(b)):
            out[k] = abs(a - b)
    return out


# --------------------------------------------------------------------------------------
# Privacidade e desenho
# --------------------------------------------------------------------------------------
def blur_faces(img: np.ndarray, kpts_list, min_conf: float = 0.3, scale: float = 1.6):
    """Desfoca a região da cabeça estimada pelos pontos do rosto (0-4)."""
    import cv2
    out = img.copy()
    h, w = out.shape[:2]
    for k in kpts_list:
        xy, c = _split(k)
        face = [i for i in range(5) if c[i] >= min_conf]
        if not face:
            continue
        pts = xy[face]
        cx, cy = pts.mean(0)
        sh = [i for i in (5, 6) if c[i] >= min_conf]
        r = np.linalg.norm(xy[5] - xy[6]) * 0.5 if len(sh) == 2 else max(np.ptp(pts[:, 0]), 20)
        r = max(r, 15) * scale / 1.2
        x0, x1 = int(max(cx - r, 0)), int(min(cx + r, w))
        y0, y1 = int(max(cy - r * 1.2, 0)), int(min(cy + r, h))
        if x1 > x0 and y1 > y0:
            roi = out[y0:y1, x0:x1]
            kz = max(3, (min(roi.shape[:2]) // 3) | 1)
            out[y0:y1, x0:x1] = cv2.GaussianBlur(roi, (kz, kz), 0)
    return out


RISK_COLORS = {"insignificante": (80, 180, 80), "baixo": (80, 200, 80), "medio": (0, 200, 255),
               "alto": (0, 120, 255), "muito alto": (0, 0, 230)}  # BGR


def draw_reba(img: np.ndarray, kpts, result: dict, min_conf: float = 0.3):
    """Desenha esqueleto, ângulos principais e a pontuação REBA."""
    import cv2
    out = img.copy()
    xy, c = _split(kpts)
    color = RISK_COLORS.get(result["risco"], (255, 255, 255))
    for a, b in SKELETON:
        if c[a] >= min_conf and c[b] >= min_conf:
            cv2.line(out, tuple(map(int, xy[a])), tuple(map(int, xy[b])), color, 2)
    for i in range(17):
        if c[i] >= min_conf:
            cv2.circle(out, tuple(map(int, xy[i])), 3, (255, 255, 255), -1)
    vis = xy[c >= min_conf]
    x0, y0 = (vis.min(0) if len(vis) else (10, 30)).astype(int)
    ang = result["angulos"]
    f = lambda v: "?" if math.isnan(v) else f"{v:.0f}"
    if result.get("completo", True):
        txt = [f"REBA {result['reba']} ({result['risco']})"]
    else:
        txt = ["REBA incompleta"]
        color = (180, 180, 180)
    txt.append(f"tronco {f(ang['tronco'])}  pescoco {f(ang['pescoco'])}")
    for k, t in enumerate(txt):
        y = max(y0 - 10 - 20 * (len(txt) - 1 - k), 15)
        cv2.putText(out, t, (int(x0), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
        cv2.putText(out, t, (int(x0), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
    return out