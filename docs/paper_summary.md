# Paper Summary

This repository reproduces the course paper:

`面向资源受限物联网的分层轻量级入侵检测与响应策略研究`

Core experimental pipeline:

1. Terminal layer:
   lightweight Benign/Attack screening with threshold control.
2. Gateway / edge layer:
   defense action classification over five response actions.
3. Cloud review layer:
   low-confidence or high-cost cases are counted as `Cloud_Review`; no cloud model is trained.

The paper uses one unified processed dataset split:

- `multiclass_10000`

The final cascade combinations are:

- C1: LR top20 + LightGBM-base all
- C2: Shallow DT depth5 top20 + LightGBM-base all
- C3: Shallow DT depth8 top20 + LightGBM-base all
- C4: Small RF top20 + LightGBM-base all
- C5: Shallow DT depth5 top20 + Shallow DT depth8 top20
- C6: Shallow DT depth5 top20 + LightGBM-base top20
