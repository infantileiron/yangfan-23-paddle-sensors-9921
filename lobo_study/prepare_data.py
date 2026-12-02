"""阶段 1a：从仓库种子生成器复现规范 CSV 并写数据清单。

用法：python3 -I prepare_data.py
重复执行幂等：CSV 字节与清单关键字段必须保持不变。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import study_common as C  # noqa: E402


def main() -> int:
    manifest = C.ensure_data_files()
    print(f"[prepare] CSV: {C.CSV_PATH}")
    print(f"[prepare] csv_sha256={manifest['csv_sha256']}")
    print(f"[prepare] app_row_digest_sha256={manifest['app_row_digest_sha256']}")
    print(f"[prepare] rows={manifest['total_rows']} "
          f"建模={manifest['modeling_rows']} {manifest['modeling_lots']}")
    print(f"[prepare] 盲测={manifest['blind_rows']} {manifest['blind_lots']}（本研究不使用）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
