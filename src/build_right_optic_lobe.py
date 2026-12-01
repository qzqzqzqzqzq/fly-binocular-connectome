"""按任务书阶段 1 构建右侧视觉子网，直接运行本文件即可复现。"""

from collections import Counter
from datetime import datetime
from pathlib import Path
import csv
import hashlib
import json
import platform
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as feather
import pyarrow.parquet as parquet
import scipy
from scipy import sparse


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
SUPERCLASSES = ("ol_sensory", "ol_intrinsic", "visual_projection", "visual_centrifugal")
INHIBITORY = {"gaba", "glutamate", "histamine"}
KNOWN_NT = INHIBITORY | {"acetylcholine", "dopamine", "serotonin", "octopamine", "unclear"}
ANNOTATIONS = RAW / "body-annotations-male-cns-v1.0-minconf-0.5.feather"
TRANSMITTERS = RAW / "body-neurotransmitters-male-cns-v1.0.feather"
CONNECTIONS = RAW / "connectome-weights-male-cns-v1.0-minconf-0.5.feather"


def file_fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return {"name": path.name, "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def percentage(part, total):
    return f"{part / total:.4%}" if total else "0.0000%"


def main():
    started = time.perf_counter()
    paths = (ANNOTATIONS, TRANSMITTERS, CONNECTIONS)
    before = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in paths}
    annotations = feather.read_table(ANNOTATIONS)
    mask = pc.and_(
        pc.is_in(annotations["superclass"], value_set=pa.array(SUPERCLASSES)),
        pc.and_(pc.equal(annotations["status"], "Traced"), pc.equal(annotations["somaSide"], "R")),
    )
    nodes = annotations.filter(mask).sort_by([("bodyId", "ascending")])
    ids = nodes["bodyId"].combine_chunks()
    ids_np = ids.to_numpy()
    n = len(nodes)
    if not n or len(np.unique(ids_np)) != n:
        raise ValueError("筛选节点为空或 bodyId 不唯一")
    nodes = nodes.add_column(0, "node_index", pa.array(np.arange(n, dtype=np.int64)))
    nt_by_body = {}
    nt_rows = 0
    with pa.memory_map(str(TRANSMITTERS), "r") as source:
        reader = pa.ipc.open_file(source)
        for batch_index in range(reader.num_record_batches):
            batch = reader.get_batch(batch_index)
            nt_rows += batch.num_rows
            selected = batch.filter(pc.is_in(batch["body"], value_set=ids))
            for row in selected.select(["body", "consensus_nt"]).to_pylist():
                body = row["body"]
                if body in nt_by_body:
                    raise ValueError(f"递质表 body 重复，无法唯一关联 {body}")
                nt_by_body[body] = row["consensus_nt"]
    nts = [nt_by_body.get(int(body)) for body in ids_np]
    labels = [nt if nt else "missing" for nt in nts]
    unexpected = set(labels) - KNOWN_NT - {"missing"}
    if unexpected:
        raise ValueError(f"任务书未定义的递质类别 {unexpected}")
    signs = np.array([-1 if nt in INHIBITORY else 1 for nt in nts], dtype=np.int8)
    nodes = nodes.append_column("consensus_nt", pa.array(nts, type=pa.string()))
    nodes = nodes.append_column("nt_sign", pa.array(signs))
    nodes = nodes.append_column("nt_fallback", pa.array([nt != "acetylcholine" and nt not in INHIBITORY for nt in nts]))
    print(f"筛选节点 {n:,}，递质关联 {len(nt_by_body):,}", flush=True)

    row_parts, col_parts, weight_parts = [], [], []
    scanned_rows = 0
    with pa.memory_map(str(CONNECTIONS), "r") as source:
        reader = pa.ipc.open_file(source)
        batches = reader.num_record_batches
        for batch_index in range(batches):
            batch = reader.get_batch(batch_index)
            scanned_rows += batch.num_rows
            selected = batch.filter(pc.and_(
                pc.is_in(batch["body_pre"], value_set=ids),
                pc.is_in(batch["body_post"], value_set=ids),
            ))
            if selected.num_rows:
                pre = selected["body_pre"].to_numpy()
                post = selected["body_post"].to_numpy()
                weights = selected["weight"].to_numpy()
                if np.any(weights <= 0):
                    raise ValueError("保留连接存在非正突触数量")
                col_parts.append(np.searchsorted(ids_np, pre).astype(np.int32))
                row_parts.append(np.searchsorted(ids_np, post).astype(np.int32))
                weight_parts.append(weights)
            if (batch_index + 1) % 200 == 0 or batch_index + 1 == batches:
                print(f"扫描 {batch_index + 1}/{batches} 批，原始行 {scanned_rows:,}", flush=True)
    if not weight_parts:
        raise ValueError("子网无连接")
    rows = np.concatenate(row_parts)
    cols = np.concatenate(col_parts)
    weights = np.concatenate(weight_parts)
    del row_parts, col_parts, weight_parts
    retained_rows = len(weights)
    matrix = sparse.coo_matrix((weights * signs[cols], (rows, cols)), shape=(n, n), dtype=np.int64).tocsr()
    matrix.sum_duplicates()
    matrix.sort_indices()
    if matrix.nnz == 0 or np.any(matrix.data == 0):
        raise ValueError("构建矩阵存在空连接或零权重")
    positive = int(np.count_nonzero(matrix.data > 0))
    negative = int(np.count_nonzero(matrix.data < 0))
    indegree = np.diff(matrix.indptr)
    outdegree = np.bincount(matrix.indices, minlength=n)
    isolated = (indegree == 0) & (outdegree == 0)
    nodes = nodes.append_column("in_degree", pa.array(indegree))
    nodes = nodes.append_column("out_degree", pa.array(outdegree))
    nodes = nodes.append_column("is_isolated", pa.array(isolated))

    # 逐行核验原始保留连接在聚合矩阵中的方向、符号和突触数。
    # 重复有向边先聚合，再以另一个 COO 表示比较，避免以单行权重比较聚合结果。
    reference = sparse.coo_matrix((weights, (rows, cols)), shape=(n, n)).tocsr()
    expected_absolute = matrix.copy()
    expected_absolute.data = np.abs(expected_absolute.data)
    assert (reference != expected_absolute).nnz == 0
    assert np.all(np.sign(matrix.data) == signs[matrix.indices])
    assert int(np.abs(matrix.data).sum()) == int(weights.sum())
    del reference, expected_absolute, rows, cols, weights

    PROCESSED.mkdir(parents=True, exist_ok=True)
    matrix_path = PROCESSED / "right_optic_lobe.npz"
    sparse.save_npz(matrix_path, matrix, compressed=True)
    parquet.write_table(nodes, PROCESSED / "nodes.parquet", compression="zstd")
    # CSV 保留全部注释字段，列表字段使用 JSON 文本。
    with (PROCESSED / "nodes.csv").open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(nodes.column_names)
        for row in nodes.to_pylist():
            writer.writerow([json.dumps(value, ensure_ascii=False) if isinstance(value, list) else value for value in row.values()])
    restored = sparse.load_npz(matrix_path)
    assert restored.shape == (n, n) and (restored != matrix).nnz == 0
    restored_nodes = parquet.read_table(PROCESSED / "nodes.parquet")
    assert restored_nodes.equals(nodes)
    with (PROCESSED / "nodes.csv").open(encoding="utf-8-sig", newline="") as source:
        csv_rows = csv.DictReader(source)
        count = 0
        for count, row in enumerate(csv_rows, 1):
            assert int(row["node_index"]) == count - 1
            assert int(row["bodyId"]) == int(ids_np[count - 1])
        assert count == n

    classes = Counter(nodes["superclass"].to_pylist())
    nt_counts = Counter(labels)
    edge_nt = Counter()
    synapse_nt = Counter()
    # CSR 按发送端列统计每类递质的有向边数和突触总数。
    for nt in sorted(nt_counts):
        membership = np.array([value == nt for value in labels])
        edge_mask = membership[matrix.indices]
        edge_nt[nt] = int(np.count_nonzero(edge_mask))
        synapse_nt[nt] = int(np.abs(matrix.data[edge_mask]).sum())
    complete_hex = np.isfinite(nodes["assignedOlHex1"].to_numpy()) & np.isfinite(nodes["assignedOlHex2"].to_numpy())
    types = nodes["type"].to_pylist()
    type_counts = Counter(types)
    coordinate_counts = Counter(t for t, valid in zip(types, complete_hex) if valid)
    candidates = []
    for cell_type in ("L1", "L2", "L3", "L4", "L5", "R1-6", "R7", "R8"):
        selected = np.array([t == cell_type for t in types]) & complete_hex
        h1 = nodes["assignedOlHex1"].to_numpy()[selected]
        h2 = nodes["assignedOlHex2"].to_numpy()[selected]
        pairs = set(zip(h1.tolist(), h2.tolist()))
        candidates.append({"type": cell_type, "total": type_counts[cell_type], "with_hex": coordinate_counts[cell_type],
                           "unique_hex": len(pairs), "hex1_range": [float(h1.min()), float(h1.max())] if len(h1) else None,
                           "hex2_range": [float(h2.min()), float(h2.max())] if len(h2) else None})
    stats = {
        "created_at": datetime.now().astimezone().isoformat(),
        "annotation_rows": len(annotations), "nt_rows": nt_rows,
        "nodes": n, "scanned_connection_rows": scanned_rows, "connection_batches": batches,
        "retained_connection_rows": retained_rows, "directed_edges": int(matrix.nnz),
        "merged_duplicate_rows": retained_rows - int(matrix.nnz),
        "positive_edges": positive, "negative_edges": negative,
        "synapses": int(np.abs(matrix.data).sum()),
        "positive_synapses": int(matrix.data[matrix.data > 0].sum()),
        "negative_synapses": int(-matrix.data[matrix.data < 0].sum()),
        "isolated_nodes": int(isolated.sum()), "zero_in_degree": int((indegree == 0).sum()),
        "zero_out_degree": int((outdegree == 0).sum()), "self_edges": int(np.count_nonzero(matrix.diagonal())),
        "superclasses": dict(classes), "neurotransmitter_nodes": dict(nt_counts),
        "neurotransmitter_edges": dict(edge_nt), "neurotransmitter_synapses": dict(synapse_nt),
        "nt_missing_join": n - len(nt_by_body),
        "nt_missing_body_ids": [int(body) for body in ids_np if int(body) not in nt_by_body],
        "isolated_body_ids": ids_np[isolated].tolist(),
        "fallback_nodes": int(np.count_nonzero(nodes["nt_fallback"].to_numpy())),
        "nodes_with_hex": int(complete_hex.sum()), "input_candidates": candidates,
        "output_candidates": classes["visual_projection"],
        "matrix_convention": "M[post_index, pre_index] = nt_sign[pre_index] * synapse_count",
        "node_order": "bodyId ascending, zero-based node_index",
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "pyarrow": pa.__version__},
        "raw_files": [file_fingerprint(p) for p in paths],
        "validation": {"matrix_round_trip": True, "parquet_round_trip": True, "csv_index_round_trip": True,
                       "edge_direction_and_absolute_weights": True, "presynaptic_signs": True},
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    for path in paths:
        assert before[path] == (path.stat().st_size, path.stat().st_mtime_ns), f"原始文件发生变化 {path}"
    (PROCESSED / "stage1_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(stats, candidates, coordinate_counts)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


def write_report(s, candidates, coordinate_counts):
    lines = [
        "# 阶段 1 数据筛选与右半脑视觉子网构建", "",
        f"生成时间为 {s['created_at']}。统计来自完整原始连接表的实际运行。", "",
        "## 筛选与索引", "",
        "同时满足 `superclass ∈ {ol_sensory, ol_intrinsic, visual_projection, visual_centrifugal}`、"
        "`status == Traced`、`somaSide == R`。按 `bodyId` 升序建立从 0 开始的 `node_index`。保留全部满足条件的节点，包括孤立节点。", "",
        f"注释表 {s['annotation_rows']:,} 行，递质表 {s['nt_rows']:,} 行。连接表按 {s['connection_batches']:,} 批扫描，共 {s['scanned_connection_rows']:,} 行。"
        "每批只保留发送端和接收端都在节点名单中的连接。未另设突触数阈值。", "",
        "| 指标 | 实际值 |", "| --- | ---: |",
        f"| 节点数 | {s['nodes']:,} |", f"| 有向边数（唯一 pre/post 对） | {s['directed_edges']:,} |",
        f"| 保留的原始连接行 | {s['retained_connection_rows']:,} |",
        f"| 合并的重复同向边行 | {s['merged_duplicate_rows']:,} |",
        f"| 突触总数 | {s['synapses']:,} |",
        f"| 孤立节点（入度和出度均为 0） | {s['isolated_nodes']:,} |",
        f"| 入度为 0 的节点 | {s['zero_in_degree']:,} |", f"| 出度为 0 的节点 | {s['zero_out_degree']:,} |",
        f"| 自连接边 | {s['self_edges']:,} |", "",
        "| superclass | 节点数 | 节点占比 |", "| --- | ---: | ---: |",
    ]
    for name in SUPERCLASSES:
        lines.append(f"| {name} | {s['superclasses'].get(name, 0):,} | {percentage(s['superclasses'].get(name, 0), s['nodes'])} |")
    lines.extend(["", "## 递质与连接符号", "",
                  "按发送端 `consensus_nt` 赋号。`gaba`、`glutamate`、`histamine` 为 −1，`acetylcholine` 为 +1。"
                  "`dopamine`、`serotonin`、`octopamine`、`unclear` 及缺失值回退为 +1。这是任务书指定的建模规则。", "",
                  f"未关联递质记录的节点 {s['nt_missing_join']:,} 个，采用回退符号的节点共 {s['fallback_nodes']:,} 个"
                  f"（{percentage(s['fallback_nodes'], s['nodes'])}）。", "",
                  f"缺少递质记录的 bodyId 为 `{s['nt_missing_body_ids']}`。孤立节点 bodyId 为 `{s['isolated_body_ids']}`。", "",
                  "| consensus_nt | 符号 | 节点数 | 节点占比 | 发送端有向边数 | 边占比 | 突触总数 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for nt in sorted(KNOWN_NT | set(s['neurotransmitter_nodes'])):
        count = s['neurotransmitter_nodes'].get(nt, 0)
        edges = s['neurotransmitter_edges'].get(nt, 0)
        lines.append(f"| {nt} | {'−1' if nt in INHIBITORY else '+1'} | {count:,} | {percentage(count, s['nodes'])} | {edges:,} | {percentage(edges, s['directed_edges'])} | {s['neurotransmitter_synapses'].get(nt, 0):,} |")
    lines.extend(["", "| 连接符号 | 有向边数 | 边占比 | 突触数 | 突触占比 |", "| --- | ---: | ---: | ---: | ---: |"])
    for label, key in [("正", "positive"), ("负", "negative")]:
        edges = s[f'{key}_edges']
        synapses = s[f'{key}_synapses']
        lines.append(f"| {label} | {edges:,} | {percentage(edges, s['directed_edges'])} | {synapses:,} | {percentage(synapses, s['synapses'])} |")
    lines.extend(["", "## 输入与输出候选", "",
                  f"同时具有有限 `assignedOlHex1` 与 `assignedOlHex2` 坐标的节点共 {s['nodes_with_hex']:,} 个。下表按 `type` 精确匹配统计。", "",
                  "| type | 总节点数 | 双坐标完整节点数 | 唯一坐标对数 | Hex1 范围 | Hex2 范围 |",
                  "| --- | ---: | ---: | ---: | --- | --- |"])
    for candidate in candidates:
        lines.append(f"| {candidate['type']} | {candidate['total']:,} | {candidate['with_hex']:,} | {candidate['unique_hex']:,} | {candidate['hex1_range']} | {candidate['hex2_range']} |")
    lines.extend(["", "L2 存在多个神经元共享同一坐标的情况，节点映射保留这些神经元。坐标完整节点数与唯一坐标对数分别统计。"])
    lines.extend(["", "其他坐标完整节点较多的类型如下。", "", "| type | 双坐标完整节点数 |", "| --- | ---: |"])
    for name, count in coordinate_counts.most_common(12):
        lines.append(f"| {name} | {count:,} |")
    lines.extend(["", f"输出候选为全部 `visual_projection` 节点，共 {s['output_candidates']:,} 个。", "",
                  "## 数据格式与复现", "",
                  "- `data/processed/right_optic_lobe.npz` 为 SciPy CSR 稀疏矩阵，int64 保存有符号突触数。",
                  "- `M[post_index, pre_index] = nt_sign[pre_index] × N_pre→post`，可直接用于 `M @ activity` 的传播。重复同向边按突触数求和，自连接保留。",
                  "- `data/processed/nodes.parquet` 和 `nodes.csv` 保存相同节点顺序及全部原始注释，附加 `node_index`、`consensus_nt`、`nt_sign`、`nt_fallback`、`in_degree`、`out_degree`、`is_isolated`。CSV 使用 UTF-8 BOM，列表字段使用 JSON 文本。",
                  "- `data/processed/stage1_stats.json` 保存统计数值、输入文件 SHA-256 和依赖版本。", "",
                  "在项目目录用 PowerShell 运行。", "", "```powershell",
                  "& './连接组数据阅读/.venv/Scripts/python.exe' -m pip install --no-cache-dir -r requirements-stage1.txt",
                  "& './连接组数据阅读/.venv/Scripts/python.exe' './src/build_right_optic_lobe.py'", "```", "",
                  "读取矩阵和映射的示例。", "", "```python", "from scipy.sparse import load_npz",
                  "import pyarrow.parquet as pq", "M = load_npz('data/processed/right_optic_lobe.npz')",
                  "nodes = pq.read_table('data/processed/nodes.parquet')", "```", "",
                  "## 核验", "",
                  "完整检查了保留连接聚合后的绝对突触数、发送端列的符号和矩阵方向。NPZ 与 Parquet 已重新载入核对，CSV 已逐行核对索引和 bodyId。"
                  "原始文件读取前后的大小和修改时间一致。", "",
                  f"运行耗时 {s['elapsed_seconds']} 秒。依赖版本为 " + "、".join(f"{k} {v}" for k, v in s['versions'].items()) + "。", "",
                  "| 原始文件 | 字节数 | SHA-256 |", "| --- | ---: | --- |"])
    for info in s['raw_files']:
        lines.append(f"| {info['name']} | {info['bytes']:,} | `{info['sha256']}` |")
    (ROOT / "docs" / "stage1_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
