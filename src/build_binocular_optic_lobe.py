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
        pc.and_(pc.equal(annotations["status"], "Traced"), pc.is_in(annotations["somaSide"], value_set=pa.array(["L", "R"]))),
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
    matrix_path = PROCESSED / "binocular_optic_lobe.npz"
    sparse.save_npz(matrix_path, matrix, compressed=True)
    parquet.write_table(nodes, PROCESSED / "binocular_nodes.parquet", compression="zstd")
    # CSV 保留全部注释字段，列表字段使用 JSON 文本。
    with (PROCESSED / "binocular_nodes.csv").open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(nodes.column_names)
        for row in nodes.to_pylist():
            writer.writerow([json.dumps(value, ensure_ascii=False) if isinstance(value, list) else value for value in row.values()])
    restored = sparse.load_npz(matrix_path)
    assert restored.shape == (n, n) and (restored != matrix).nnz == 0
    restored_nodes = parquet.read_table(PROCESSED / "binocular_nodes.parquet")
    import pandas as pd
    pd.testing.assert_frame_equal(restored_nodes.to_pandas(), nodes.to_pandas())
    with (PROCESSED / "binocular_nodes.csv").open(encoding="utf-8-sig", newline="") as source:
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
    (PROCESSED / "binocular_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    build_mapping(nodes, matrix, stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


def build_mapping(nodes, matrix, stats):
    from visual_dynamics import build_input_mapping
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    side = np.asarray(nodes['somaSide'].to_pylist())
    rows = np.repeat(np.arange(len(nodes)), np.diff(matrix.indptr))
    stats['hemisphere_edges'] = {}
    for pre in ['L', 'R']:
        for post in ['L', 'R']:
            mask = (side[matrix.indices] == pre) & (side[rows] == post)
            stats['hemisphere_edges'][pre+post] = {'edges': int(mask.sum()), 'synapses': int(abs(matrix.data[mask]).sum())}
    maps=[]
    fig, axes=plt.subplots(1,2,figsize=(10,5))
    for ax, hemisphere in zip(axes,['L','R']):
        selected=np.flatnonzero(side==hemisphere)
        sub=nodes.take(pa.array(selected))
        sub=sub.set_column(0,'node_index',pa.array(np.arange(len(sub))))
        mapping=build_input_mapping(sub)
        mapping=mapping.set_column(0,'node_index',pa.array(selected[mapping['node_index'].to_numpy()]))
        mapping=mapping.append_column('somaSide',pa.array([hemisphere]*len(mapping)))
        maps.append(mapping)
        ax.scatter(mapping['image_col'].to_numpy(),mapping['image_row'].to_numpy(),c=mapping['hex1'].to_numpy(),s=8)
        ax.set(title=f'{hemisphere}: {len(mapping)} inputs',xlabel='image column',ylabel='image row',xlim=(-1,28),ylim=(28,-1))
        ax.set_aspect('equal')
    out=ROOT/'results'/'stage5a'
    out.mkdir(parents=True,exist_ok=True)
    fig.savefig(out/'binocular_mapping_check.png',dpi=180)
    plt.close(fig)
    parquet.write_table(pa.concat_tables(maps),PROCESSED/'binocular_input_mapping.parquet')
    stats['mapping_orientation']='Both eyes use x=q-r/2, y=sqrt(3)*r/2 independently; anatomical mirror equivalence is not established from hex coordinates alone.'
    (PROCESSED/'binocular_stats.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':
    main()
