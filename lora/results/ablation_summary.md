# LoRA ablation summary

Generated: 2026-12-09 05:30:34  
Runs: 26  |  metrics are mean over seeds, ± is std

## baseline — Frozen head vs full fine-tuning vs LoRA on Q+V

| experiment | mode | place | r | alpha | α/r | init | budget | test acc | test F1 | trainable | adapter KB | VRAM MB | train s |
|:--|:--|:--|--:|--:|--:|:--|--:|--:|--:|--:|--:|--:|--:|
| baseline_full_ft | full_ft | - | - | 0.000 | 0.000 | n/a | - | 92.51 ±1.26 | 92.50 ±1.27 | 109,483,778 | 0.0 | 3195 | 422.5 |
| baseline_lora_qv_r8 | lora | qv | 8 | 16.000 | 2.000 | b_zero | - | 91.44 ±0.93 | 91.43 ±0.93 | 296,450 | 1168.8 | 1609 | 334.2 |
| baseline_frozen | frozen | - | - | 0.000 | 0.000 | n/a | - | 76.30 ±3.34 | 76.12 ±3.48 | 1,538 | 0.0 | 598 | 131.6 |

## rank — r in {2,4,8,16,32} with alpha = 2r (scaling held at 2.0)

| experiment | mode | place | r | alpha | α/r | init | budget | test acc | test F1 | trainable | adapter KB | VRAM MB | train s |
|:--|:--|:--|--:|--:|--:|:--|--:|--:|--:|--:|--:|--:|--:|
| rank_r32 | lora | qv | 32 | 64.000 | 2.000 | b_zero | - | 92.13 ±1.08 | 92.12 ±1.09 | 1,181,186 | 4624.8 | 1627 | 327.5 |
| rank_r8 | lora | qv | 8 | 16.000 | 2.000 | b_zero | - | 91.44 ±0.93 | 91.43 ±0.93 | 296,450 | 1168.8 | 1609 | 330.7 |
| rank_r16 | lora | qv | 16 | 32.000 | 2.000 | b_zero | - | 91.13 ±2.13 | 91.12 ±2.13 | 591,362 | 2320.8 | 1615 | 330.6 |
| rank_r4 | lora | qv | 4 | 8.000 | 2.000 | b_zero | - | 90.83 ±1.21 | 90.82 ±1.21 | 148,994 | 592.8 | 1606 | 331.6 |
| rank_r2 | lora | qv | 2 | 4.000 | 2.000 | b_zero | - | 90.60 ±1.82 | 90.59 ±1.83 | 75,266 | 304.8 | 1605 | 329.0 |

## init

| experiment | mode | place | r | alpha | α/r | init | budget | test acc | test F1 | trainable | adapter KB | VRAM MB | train s |
|:--|:--|:--|--:|--:|--:|:--|--:|--:|--:|--:|--:|--:|--:|
| init_a_zero | lora | qv | 8 | 16.000 | 2.000 | a_zero | - | 92.43 | 92.43 | 296,450 | 1168.8 | 1609 | 327.4 |
| init_b_zero | lora | qv | 8 | 16.000 | 2.000 | b_zero | - | 92.43 | 92.43 | 296,450 | 1168.8 | 1609 | 329.3 |
| init_both_random | lora | qv | 8 | 16.000 | 2.000 | both_random | - | 91.28 | 91.28 | 296,450 | 1168.8 | 1609 | 330.5 |

## placement

| experiment | mode | place | r | alpha | α/r | init | budget | test acc | test F1 | trainable | adapter KB | VRAM MB | train s |
|:--|:--|:--|--:|--:|--:|:--|--:|--:|--:|--:|--:|--:|--:|
| place_qkvo_r8 | lora | qkvo | 8 | 16.000 | 2.000 | b_zero | - | 94.27 | 94.26 | 591,362 | 2337.2 | 1806 | 431.0 |
| place_all_r8 | lora | all | 8 | 16.000 | 2.000 | b_zero | - | 93.35 | 93.34 | 1,328,642 | 5233.3 | 2288 | 523.4 |
| place_mlp_r8 | lora | mlp | 8 | 16.000 | 2.000 | b_zero | - | 92.66 | 92.65 | 738,818 | 2896.4 | 1867 | 329.1 |
| matched_qv_r8 | lora | qv | 8 | 16.000 | 2.000 | b_zero | 100% | 92.43 | 92.43 | 296,450 | 1168.8 | 1609 | 332.1 |
| place_qv_r8 | lora | qv | 8 | 16.000 | 2.000 | b_zero | - | 92.43 | 92.43 | 296,450 | 1168.8 | 1609 | 329.9 |
| matched_all_r2 | lora | all | 2 | 4.000 | 2.000 | b_zero | 112% | 92.20 | 92.20 | 333,314 | 1345.3 | 2269 | 529.8 |
| matched_qkvo_r4 | lora | qkvo | 4 | 8.000 | 2.000 | b_zero | 100% | 92.20 | 92.20 | 296,450 | 1185.2 | 1800 | 430.8 |
| place_v_r8 | lora | v | 8 | 16.000 | 2.000 | b_zero | - | 91.97 | 91.97 | 148,994 | 584.7 | 1495 | 282.6 |
| matched_q_r16 | lora | q | 16 | 32.000 | 2.000 | b_zero | 100% | 91.28 | 91.28 | 296,450 | 1160.7 | 1512 | 288.1 |
| matched_mlp_r3 | lora | mlp | 3 | 6.000 | 2.000 | b_zero | 94% | 90.83 | 90.82 | 278,018 | 1096.4 | 1859 | 336.0 |
| place_q_r8 | lora | q | 8 | 16.000 | 2.000 | b_zero | - | 90.60 | 90.59 | 148,994 | 584.7 | 1509 | 284.5 |

## scaling

| experiment | mode | place | r | alpha | α/r | init | budget | test acc | test F1 | trainable | adapter KB | VRAM MB | train s |
|:--|:--|:--|--:|--:|--:|:--|--:|--:|--:|--:|--:|--:|--:|
| scaling_0p5 | lora | qv | 8 | 4.000 | 0.500 | b_zero | - | 93.12 | 93.12 | 296,450 | 1168.8 | 1609 | 331.8 |
| scaling_1 | lora | qv | 8 | 8.000 | 1.000 | b_zero | - | 93.12 | 93.12 | 296,450 | 1168.8 | 1609 | 333.7 |
| scaling_2 | lora | qv | 8 | 16.000 | 2.000 | b_zero | - | 92.43 | 92.43 | 296,450 | 1168.8 | 1609 | 333.4 |
| scaling_4 | lora | qv | 8 | 32.000 | 4.000 | b_zero | - | 92.20 | 92.20 | 296,450 | 1168.8 | 1609 | 334.5 |
