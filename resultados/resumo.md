### Baseline no COCO-Pose val2017

| modelo | mAP_pose_50_95 | mAP_pose_50 | ms_por_img |
|---|---|---|---|
| yolo26n-pose.pt | 0.570 | 0.831 | 6.475 |
| yolo26s-pose.pt | 0.629 | 0.867 | 9.198 |
| yolo26m-pose.pt | 0.688 | 0.896 | 20.120 |

### Conjunto ergonômico (teste)

|  | yolo26s-pose.pt | fine-tuned |
|---|---|---|
| mAP_pose_50_95 | 0.864 | 0.824 |
| mAP_pose_50 | 1.000 | 1.000 |
| pessoas_anotadas | 19.000 | 19.000 |
| taxa_deteccao | 1.000 | 1.000 |
| MAE_angulos_graus | 3.709 | 4.960 |
| MAE_tronco | 1.546 | 2.578 |
| MAE_pescoco | 7.877 | 6.518 |
| MAE_braco_E | 3.360 | 4.772 |
| MAE_cotovelo_E | 4.164 | 4.657 |
| MAE_joelho_E | 2.889 | 5.361 |
| MAE_joelho_D | 2.403 | 3.528 |
| MAE_braco_D | 3.464 | 5.282 |
| MAE_cotovelo_D | 4.015 | 6.857 |
| pessoas_reba | 19.000 | 19.000 |
| acc_risco_5 | 0.895 | 1.000 |
| acc_risco_3 | 0.895 | 1.000 |
| MAE_reba_pontos | 0.316 | 0.421 |