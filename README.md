# Estimativa de poses para avaliação ergonômica (REBA) com YOLO26-pose

Trabalho final individual da disciplina **Aprendizado Profundo 2026.2** (UFRN), categoria *estimativa de poses*.
Autor: Lucas Maia.

O projeto usa o **YOLO26-pose** (Ultralytics, pré-treinado no COCO-Pose) para estimar os 17 pontos-chave de uma pessoa
levantando uma caixa. Com os pontos, calcula os ângulos de tronco, pescoço, braço, cotovelo e joelho e, com eles,
a pontuação **REBA** (Hignett e McAtamney, 2000) e o nível de risco postural. Depois testa se um ajuste fino
(*fine-tuning*) com vídeos de levantamento de carga melhora o modelo pré-treinado.

```
vídeo lateral → quadros (1 por segundo) → YOLO26-pose (17 pontos COCO) → ângulos 2D → tabelas REBA → nota 1-15 e nível de risco
```

## Resultados

### Baseline no COCO-Pose val2017 (2.346 imagens com pessoas, GPU T4)

| Modelo | mAP pose 50-95 | mAP pose 50 | ms por imagem | Parâmetros |
|---|---:|---:|---:|---:|
| YOLO26n-pose | 0,570 | 0,831 | 6,5 | 3,7 M |
| **YOLO26s-pose** (base do ajuste) | **0,629** | **0,867** | **9,2** | **11,8 M** |
| YOLO26m-pose | 0,688 | 0,896 | 20,1 | 24,2 M |

### Teste no SAFELIFT: original × ajustado (19 quadros de 3 pessoas, vista lateral)

| Métrica | YOLO26s-pose original | Ajustado |
|---|---:|---:|
| mAP pose 50-95 | **0,864** | 0,824 |
| mAP pose 50 | 1,000 | 1,000 |
| Erro médio dos ângulos | **3,7°** | 5,0° |
| Classe de risco certa (5 níveis) | 17 de 19 (89,5%) | **19 de 19 (100%)** |
| Classe de risco certa (3 níveis) | 17 de 19 (89,5%) | **19 de 19 (100%)** |
| Erro médio da nota REBA | **0,32 ponto** | 0,42 ponto |

### Esquecimento: o modelo ajustado no COCO-Pose val2017

| | Original | Ajustado |
|---|---:|---:|
| mAP pose 50-95 | 0,629 | 0,075 |
| mAP caixa 50-95 | 0,558 | 0,242 |

### Leitura

- **Pontos:** o modelo original é melhor no teste. Ele erra menos em quase todas as articulações, e só o pescoço
  melhora com o ajuste (de 7,9° para 6,5°). Veja `figuras/erro_angulos.png`.
- **Risco:** o ajustado acerta 2 quadros a mais. Os 2 erros do original são REBA 4 em vez de 3, na fronteira
  entre baixo e médio. O ajustado erra a nota por 2 pontos em 4 quadros, mas sem mudar de classe (todos dentro de
  "médio", 4 a 7). Veja `figuras/confusao_risco.png`.
- **Esquecimento:** treinado só com pessoas inteiras vistas de lado, num único cenário, o modelo ajustado perde
  quase todo o desempenho no COCO (esquecimento catastrófico).
- **Conclusão:** para avaliar REBA com câmera lateral, o YOLO26s-pose pré-treinado já basta. O ajuste fino com
  pseudo-rótulos não melhorou os pontos e custou a generalização. Com 19 quadros de teste, os resultados são
  indicativos.

## Método

1. **Baseline.** YOLO26 n, s e m avaliados no COCO-Pose val2017 com o `val` da Ultralytics (mAP pelo pycocotools).
   Os números batem com os publicados pela Ultralytics.
2. **Dados.** [SAFELIFT](https://doi.org/10.5281/zenodo.18243098): vídeos de 13 pessoas levantando caixas, com
   câmera lateral e diagonal e rostos desfocados. Quadros extraídos a 1 por segundo.
3. **Divisão por pessoa** (nenhuma pessoa em mais de uma divisão, para evitar vazamento):
   treino com 8 pessoas (266 quadros, vistas lateral e diagonal), validação com 2 pessoas (48 quadros) e
   teste com 3 pessoas (19 quadros, só vista lateral).
4. **Rótulos.** Treino e validação: pseudo-rótulos do YOLO26x-pose (destilação do modelo maior para o menor).
   Teste: revisado à mão pelo autor (6 quadros ajustados e 13 aprovados sem alteração).
5. **Ajuste fino.** A partir do `yolo26s-pose.pt`: `freeze=10` (backbone congelado), até 80 épocas,
   `patience=20` (parada antecipada; o treino parou na época 48), `imgsz=640`, `batch=16`, `close_mosaic=10`,
   `seed=42`. Curvas em `figuras/curvas_treino.png`.
6. **Avaliação.** Cada pose prevista é casada com a anotada por OKS. Nas duas, os mesmos ângulos e a mesma REBA
   são calculados (`ergo.py`) e comparados: erro absoluto médio dos ângulos, acerto da classe de risco
   (5 níveis e agrupada em 3) e erro da nota REBA.

### REBA a partir de 17 pontos 2D (`ergo.py`)

- **Ângulos:** tronco em relação à vertical; pescoço em relação ao tronco; braço entre tronco e segmento
  ombro-cotovelo; cotovelo e joelho como 180° menos o ângulo interno. A direção (frente ou trás) vem da posição
  do nariz em relação aos ombros.
- **Pontuação:** Tabela A (tronco, pescoço, pernas) + carga; Tabela B (braço, antebraço, punho) + pega;
  Tabela C + atividade = nota de 1 a 15. Os dois lados são avaliados e vale o pior.
- **Níveis:** 1 insignificante, 2-3 baixo, 4-7 médio, 8-10 alto, 11-15 muito alto. Agrupado em 3:
  baixo (≤3), médio (4-7) e alto (≥8).
- **O que a câmera não mede** (fica no padrão de `RebaParams`): carga (0 kg), pega (boa), atividade (0),
  torções e punho (nota 1; o COCO não tem pontos da mão).

## Limitações

- Teste pequeno: 19 quadros de 3 pessoas. Dos 19, 13 foram aprovados sem ajuste e coincidem com o professor
  (YOLO26x-pose), o que pode deixar o teste otimista.
- Uma tarefa só (levantar caixa em escritório) e um cenário só.
- Ângulos em 2D: só valem com a câmera de lado (plano sagital); torção do tronco e punho não são medidos.
- A REBA de referência é calculada dos pontos revisados, não por um ergonomista.
- O treino herda os erros dos pseudo-rótulos.

**Próximos passos:** teste maior com REBA de especialista (por exemplo, UW-IOM, que tem REBA quadro a quadro);
ajuste mais leve (taxa de aprendizado menor, menos épocas, imagens do COCO misturadas ao treino); registro da carga.

## Como reproduzir

1. Abra `notebook/estimativa_poses_ergonomia.ipynb` no Google Colab e escolha a GPU T4.
2. Rode a seção 1. Com `MODO_TESTE = True`, tudo roda com o COCO8-Pose em poucos minutos, para conferir o pipeline.
3. Mude para `MODO_TESTE = False` e siga as seções na ordem. A seção 4 baixa o COCO-Pose val2017 (cerca de 1 GB).
4. Para os dados: `scripts/01_baixar_safelift.py` baixa o SAFELIFT do Zenodo, e `scripts/03_carregar_dataset.py`
   (célula 5.3b) monta o conjunto a partir dos rótulos. Os rótulos (pseudo-rótulos e teste revisado) não estão
   neste repositório.

Tudo é salvo no Google Drive em `MyDrive/ergo-pose` (pesos, tabelas e figuras).

## Estrutura

```
ergo.py                     ângulos, REBA, OKS e desenho (gerado pela seção 2 do notebook)
notebook/                   notebook do Colab, com as saídas da execução final
scripts/                    download do SAFELIFT e montagem do conjunto
resultados/
  baseline_coco.csv         baseline n, s e m no COCO-Pose val2017
  comparacao.csv            original × ajustado no teste
  detalhe_baseline.csv      métricas por quadro, modelo original
  detalhe_finetuned.csv     métricas por quadro, modelo ajustado
  treino_por_epoca.csv      perdas e métricas de validação por época
  resumo.md                 tabelas geradas pelo notebook
figuras/
  erro_angulos.png          erro médio por ângulo
  confusao_risco.png        matriz de confusão do risco (3 níveis)
  curvas_treino.png         curvas do ajuste fino
```

Os vídeos e quadros do SAFELIFT não são publicados aqui, conforme a licença dos dados.

## Dados e atribuição

- **SAFELIFT Dataset**: G. Dibenedetto, P. Lops, P. Lovreglio, M. Polignano, R. Ravallese e H. Torkamaan.
  Zenodo, doi [10.5281/zenodo.18243098](https://doi.org/10.5281/zenodo.18243098).
  Licença [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): uso não comercial, com atribuição.
- **COCO-Pose**: Lin et al., *Microsoft COCO: Common Objects in Context*, ECCV 2014.
- **YOLO26**: Ultralytics, <https://docs.ultralytics.com/models/yolo26/>.

## Referências

- Hignett, S.; McAtamney, L. Rapid Entire Body Assessment (REBA). *Applied Ergonomics*, 31(2), 201-205, 2000.
- Jocher, G. et al. Ultralytics YOLO26. <https://github.com/ultralytics/ultralytics>.
