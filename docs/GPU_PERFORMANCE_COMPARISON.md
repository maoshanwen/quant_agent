# Qwen-7B-Chat-Int4/Int8在不同GPU上的性能对比

| GPU | 模型 | 首Token延迟(ms) | 后续Token平均延迟(ms) | GPU使用率(%) |
|-----|------|----------------|---------------------|-------------|
| NVIDIA A100 | Qwen-7B-Chat-Int4 | 9.42 | 2.31 | 95% |
| NVIDIA A100 | Qwen-7B-Chat-Int8 | 11.58 | 3.42 | 92% |
| RTX 4090 | Qwen-7B-Chat-Int4 | 15.73 | 3.89 | 88% |
| RTX 4090 | Qwen-7B-Chat-Int8 | 18.95 | 4.76 | 85% |
| RTX 4080 | Qwen-7B-Chat-Int4 | 21.35 | 5.12 | 82% |
| RTX 4080 | Qwen-7B-Chat-Int8 | 25.68 | 6.34 | 78% |
