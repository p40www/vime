# PR542 迁移：暂缓（skip）的 3 个稀疏 HCCL 文件 —— 待恢复

> 状态：**TEMP SKIPPED / 开回来待办**
> 分支：`feat/542-migrate-to-gpu`（基于 `main`，用于把 PR #542 迁到 GPU 侧）
> 参考分支：`feat/542-ascend`（`4d490699`，ascend 原始实现）

## 为什么跳过

PR #542（`4d490699`）在 ascend 分支上是**基于包含 #541（稀疏 HCCL，`4687bf08`）的历史**做的。
下面这 3 个文件是 **#541 引入的 ascend 专有文件**，`main` 上根本没有它们：

- `vime/backends/megatron_utils/update_weight/update_weight_from_sparse_hccl.py`
- `tests/test_sparse_hccl.py`
- `tests/test_qwen3_30B_A3B_sparse_hccl_npu.py`

`cherry-pick 4d490699` 到 main 时，这 3 个文件是 **modify/delete 冲突**（main 上 deleted，542 上 modified）。

**关键结论（已读源码确认）：542 的核心 weight-checker 功能不依赖 #541。**
542 对这 3 个文件的改动，只是“给所有 weight updater 统一加 `resume_generation` 参数、延迟恢复生成”这条改动的顺带结果：

- `update_weight_from_sparse_hccl.py`：只有约 17 行，全是 `resume_generation` 透传 + `if resume_generation:` 门控；
- 两个测试：把桩函数改成接受 `**_` / `resume_generation`。

所以跳过它们**不影响 542 的初始权重校验功能**；main 上也没有 `UpdateWeightFromSparseHCCL` 的调用方，不会留下悬空引用。

## 什么时候“开回来”

等 **#541（稀疏 HCCL，`4687bf08` 及其后续）合入到本分支的基线（main）之后**，这 3 个文件会出现在 main 上，届时再把这部分改动补回：

1. 先确认这 3 个文件已存在（`#541` 已合入）：
   ```bash
   ls vime/backends/megatron_utils/update_weight/update_weight_from_sparse_hccl.py
   ls tests/test_sparse_hccl.py
   ls tests/test_qwen3_30B_A3B_sparse_hccl_npu.py
   ```
2. 重放本目录下的 patch：
   ```bash
   git apply --check migration/542-sparse-hccl-resume_generation.patch   # 先检查
   git apply         migration/542-sparse-hccl-resume_generation.patch
   ```
3. 跑对应测试：
   ```bash
   pytest -q tests/test_sparse_hccl.py
   # NPU E2E：tests/test_qwen3_30B_A3B_sparse_hccl_npu.py（需 NPU）
   ```

> 若 #541 落地后这些文件上下文已变，`git apply` 可能对不上；此时改为从 `feat/542-ascend` 或上游重新 cherry-pick 这几个文件的 `resume_generation` 改动，人工套用同样的透传即可。

## 备注

- 本文件与 patch 仅作迁移追踪用途，正式合并前可删掉或移到 PR 描述里。
- 原始改动可用如下命令再生成（本仓库有 `4d490699` 时）：
  ```bash
  git diff 4d490699^ 4d490699 -- \
    vime/backends/megatron_utils/update_weight/update_weight_from_sparse_hccl.py \
    tests/test_sparse_hccl.py \
    tests/test_qwen3_30B_A3B_sparse_hccl_npu.py \
    > migration/542-sparse-hccl-resume_generation.patch
  ```
