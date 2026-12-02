#!/usr/bin/env bash
# RIG-04 建模批 LOBO × 单通道共用测次重排误差增量 —— 一键复现（可安全重复执行）。
# 顺序即任务口径：先复现数据 → 锁定安排 → 逐批续跑（幂等）→ 回读汇总 → 校验 → 台账自测 → 敏感性附录。
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
echo "== [1/7] 复现种子 CSV 与数据清单 =="
"$PY" -I prepare_data.py

echo "== [2/7] 锁定 12 折逐批留出安排（含共用测次置换） =="
"$PY" -I lock_schedule.py

echo "== [3/7] 逐批执行（中断后照原安排续跑；同单重试不新增检验） =="
"$PY" -I run_batches.py

echo "== [4/7] 回读各批结果，按批等权汇总误差增量 =="
"$PY" -I aggregate.py

echo "== [5/7] 不变量校验并打印最终账 =="
"$PY" -I verify.py

echo "== [6/7] 台账续跑/重做/迟回语义自测（临时目录，不污染正式账） =="
"$PY" -I selftest.py

echo "== [7/7] 多置换敏感性附录 =="
"$PY" -I robustness_check.py 200

echo
echo "全部完成。最终答案：out/channel_equal_weight_summary.csv 与 out/result.json；人读报告：out/report.md"
