# SST-2 Ablation Summary

Best group by validation accuracy: **B4**

| group | exp_name | pooling | random_init | freeze | trainable_params | total_params | trainable_ratio | val_accuracy | val_macro_f1 | train_time_s | peak_memory_mb | n_train | epochs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | B0_tfidf_lr | tfidf | False | n/a | 50001 | 50001 | 1.0 | 0.8096 | 0.8089 | 2.07 | 94.1 | 67349 | 1 |
| B1 | B1_random_init | cls | True | none | 108893186 | 108893186 | 1.0 | 0.7959 | 0.7957 | 634.79 | 2639.7 | 67349 | 3 |
| B2 | B2_frozen_head | cls | False | head | 1538 | 108893186 | 1.4e-05 | 0.8589 | 0.8587 | 204.26 | 717.7 | 67349 | 3 |
| B3 | B3_last2 | cls | False | last_k | 14177282 | 108893186 | 0.130194 | 0.914 | 0.9139 | 244.78 | 905.6 | 67349 | 3 |
| B4 | B4_full_ft | cls | False | all | 108893186 | 108893186 | 1.0 | 0.9323 | 0.9323 | 517.44 | 2635.9 | 67349 | 3 |
| B5 | B5_mean | mean | False | all | 108893186 | 108893186 | 1.0 | 0.9278 | 0.9277 | 516.91 | 2635.9 | 67349 | 3 |

## Group legend

| Group | Method |
| --- | --- |
| B0 | TF-IDF (1-2 gram) + Logistic Regression |
| B1 | Random-init BERT + Head (full training) |
| B2 | Frozen BERT, Head only |
| B3 | Last 2 layers + Head |
| B4 | Full fine-tuning, [CLS] pooling |
| B5 | Full fine-tuning, Mean pooling |
