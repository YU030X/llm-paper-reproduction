# 大模型核心论文复现

| 论文 | 年份 | 本仓库做法 | 数据集 | 实验规模 |
| :--- | :--- | :--- | :--- | ---: |
| [Attention Is All You Need](https://arxiv.org/pdf/1706.03762) | 2017 | 禁用 `nn.Transformer` / `nn.MultiheadAttention` / `F.scaled_dot_product_attention`，从基础张量算子手写 Encoder-Decoder | Multi30k En-De | 8 组 |
| [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805) | 2019 | 手写 embedding / pooling / 分类头 / 冻结策略 / 训练循环，主干复用 `bert-base-uncased` | SST-2 全量 | 6 组 |
| [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) | 2021 | 手写 `MiniLoRA`，与 HF `peft` 做数值对拍，`src/` 不依赖 `peft` | SST-2 全量 | 26 组 |
