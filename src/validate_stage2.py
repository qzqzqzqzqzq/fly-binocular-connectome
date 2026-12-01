"""运行阶段 2 的 MNIST 映射、谱标定和十张图片传播验收。"""

from datetime import datetime
from pathlib import Path
import csv
import gzip
import hashlib
import json
import platform
import struct
import time
import urllib.request

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
from scipy import sparse
from scipy.sparse.linalg import eigs

from visual_dynamics import build_input_mapping, estimate_spectral_radius, map_images, propagate


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / 'data' / 'processed'
RESULTS = ROOT / 'results' / 'stage2'
SEED = 42
ALPHA = 0.5
STEPS = 10
TARGET_RADIUS = 0.95
MNIST_FILES = {
    't10k-images-idx3-ubyte.gz': '9fb629c4189551a2d022fa330f9573f3',
    't10k-labels-idx1-ubyte.gz': 'ec29112dd5afa0611ce80d1b7f02629c',
}


def load_mnist():
    cache = ROOT / 'data' / 'mnist'
    cache.mkdir(parents=True, exist_ok=True)
    provenance = []
    contents = []
    for name, expected_md5 in MNIST_FILES.items():
        path = cache / name
        url = 'https://storage.googleapis.com/cvdf-datasets/mnist/' + name
        if not path.exists():
            print(f'Downloading {name}', flush=True)
            with urllib.request.urlopen(url, timeout=60) as response:
                downloaded = response.read()
            if hashlib.md5(downloaded).hexdigest() != expected_md5:
                raise ValueError(f'MNIST 下载校验失败 {name}')
            temporary = path.with_suffix('.tmp')
            temporary.write_bytes(downloaded)
            temporary.replace(path)
        data = path.read_bytes()
        if hashlib.md5(data).hexdigest() != expected_md5:
            raise ValueError(f'MNIST 缓存校验失败 {name}')
        provenance.append({'file': name, 'url': url, 'md5': expected_md5,
                           'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)})
        contents.append(gzip.decompress(data))
    image_data, label_data = contents
    if struct.unpack('>IIII', image_data[:16]) != (2051, 10000, 28, 28):
        raise ValueError('MNIST 图像 IDX 头异常')
    if struct.unpack('>II', label_data[:8]) != (2049, 10000):
        raise ValueError('MNIST 标签 IDX 头异常')
    if len(image_data) != 16 + 10000 * 28 * 28 or len(label_data) != 10008:
        raise ValueError('MNIST IDX 长度异常')
    images = np.frombuffer(image_data, dtype=np.uint8, offset=16).reshape(10000, 28, 28)
    labels = np.frombuffer(label_data, dtype=np.uint8, offset=8)
    return images, labels, provenance


def check_engine():
    # 含正边、负边和循环的微型图，逐神经元求和交叉核验同步更新。
    matrix = sparse.csr_matrix([[0, -2, 0], [3, 0, 1], [0, 4, 0]], dtype=float)
    current = np.array([[1., 0.], [0., 1.], [0., 0.]])
    actual = propagate(matrix, current, 0.1, steps=5)
    reference = np.zeros_like(actual)
    for step in range(5):
        for post in range(3):
            for sample in range(2):
                drive = sum(matrix[post, pre] * max(reference[step, pre, sample], 0)
                            for pre in range(3))
                reference[step + 1, post, sample] = 0.5 * reference[step, post, sample] + 0.5 * (
                    0.1 * drive + current[post, sample])
    np.testing.assert_allclose(actual, reference, atol=1e-14)
    np.testing.assert_array_equal(propagate(matrix, np.zeros_like(current), 0.1), 0)
    np.testing.assert_array_equal(actual, propagate(matrix, current, 0.1, steps=5))
    for sample in range(2):
        np.testing.assert_allclose(actual[:, :, sample],
                                   propagate(matrix, current[:, sample:sample + 1], 0.1, steps=5)[:, :, 0])


def plot_mappings(images, labels, mapping, currents):
    # 同一小眼的 L1/L2 采样值相同，绘图按坐标去重，保存表保留全部节点。
    coords = np.column_stack([mapping['hex1'].to_numpy(), mapping['hex2'].to_numpy()])
    _, unique = np.unique(coords, axis=0, return_index=True)
    node_indices = mapping['node_index'].to_numpy()[unique]
    x = mapping['pixel_x'].to_numpy()[unique]
    y = mapping['pixel_y'].to_numpy()[unique]
    for sample in range(3):
        fig, axes = plt.subplots(1, 2, figsize=(8, 4), constrained_layout=True)
        axes[0].imshow(images[sample], cmap='gray', vmin=0, vmax=1, origin='upper')
        axes[0].set_title(f'MNIST test digit {labels[sample]}')
        axes[1].scatter(x, y, c=currents[node_indices, sample], cmap='gray', vmin=0, vmax=1,
                        marker='h', s=28, edgecolors='#777777', linewidths=0.15)
        axes[1].set_title(f'Right-eye sampling ({len(unique)} ommatidia)')
        for ax in axes:
            ax.set(xlim=(-1, 28), ylim=(28, -1), aspect='equal')
            ax.set_axis_off()
        fig.savefig(RESULTS / f'mapping_{sample + 1}.png', dpi=180)
        plt.close(fig)


def collect_metrics(states, output_mask, sample_indices, labels):
    records = []
    for step, state in enumerate(states):
        for sample, test_index in enumerate(sample_indices):
            for name, values in [('all', state[:, sample]), ('visual_projection', state[output_mask, sample])]:
                records.append({
                    'sample': sample, 'mnist_test_index': int(test_index), 'label': int(labels[sample]),
                    'step': step, 'population': name, 'mean': float(values.mean()),
                    'max': float(values.max()), 'min': float(values.min()),
                    'mean_abs': float(np.abs(values).mean()), 'max_abs': float(np.abs(values).max()),
                    'relu_mean': float(np.maximum(values, 0).mean()),
                    'positive_nodes': int(np.count_nonzero(values > 0)),
                    'nonzero_nodes': int(np.count_nonzero(np.abs(values) > 1e-12)),
                })
    with (RESULTS / 'activity_metrics.csv').open('w', encoding='utf-8-sig', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    for row, population in enumerate(['all', 'visual_projection']):
        for col, metric in enumerate(['mean', 'max', 'max_abs']):
            for sample in range(10):
                selected = [r for r in records if r['sample'] == sample and r['population'] == population]
                axes[row, col].plot(range(STEPS + 1), [r[metric] for r in selected], marker='.',
                                    label=f"#{sample_indices[sample]} ({labels[sample]})")
            axes[row, col].set(title=f'{population} / {metric}', xlabel='Time step', ylabel='Activity')
            axes[row, col].grid(alpha=0.2)
    axes[0, 2].legend(fontsize=7, ncol=2)
    fig.savefig(RESULTS / 'activity_curves.png', dpi=180)
    plt.close(fig)
    return records


def write_report(stats):
    spectral = stats['spectral']
    lines = [
        '# 阶段 2 复眼空间映射与动力学传播验证', '',
        f"运行时间为 {stats['created_at']}。全部指标来自本次实际运行。", '',
        '## 复眼输入映射', '',
        '采用坐标完整的全部 L1/L2，两个类型均注入相同的 [0,1] 灰度值。黑色背景为 0，白色笔画为 1。', '',
        f"共 {stats['input_nodes']} 个输入节点，L1 为 {stats['input_type_counts']['L1']} 个，"
        f"L2 为 {stats['input_type_counts']['L2']} 个，覆盖 {stats['unique_hex']} 个唯一小眼。"
        '共享小眼的节点分别接收相同电流，保留各自连接。', '',
        f"Hex1 范围为 {stats['hex1_range']}，Hex2 范围为 {stats['hex2_range']}。", '',
        '将 (q,r)=(Hex1,Hex2) 视为轴坐标，使用 x=q−r/2、y=√3·r/2 的基向量。'
        '约定 x 向右、y 向下。按坐标包围盒居中、等比缩放到图像像素中心范围 [0,27]，'
        '最近邻取 floor(pixel+0.5)，保留复眼轮廓和六边形点阵。此朝向是本阶段采用的建模约定。'
        '图像四角可能位于复眼轮廓之外。', '',
        f"离散采样覆盖 {stats['sampled_image_pixels']} 个不同图像像素。完整映射保存于 "
        '`data/processed/input_mapping.parquet`。', '',
    ]
    for index in range(1, 4):
        lines.extend([f'![原图和复眼采样对比 {index}](../results/stage2/mapping_{index}.png)', ''])
    lines.extend([
        '## 谱半径与动力学', '',
        '沿用阶段 1 的 M[post,pre] 有符号突触矩阵，使用 float64 稀疏乘法。'
        '采用 6 向量分块幂迭代，每 10 次迭代通过 Rayleigh–Ritz 提取主特征对，'
        '同时要求谱半径相对变化和主特征对相对残差低于 1e-8。', '',
        f"主特征值约为 {spectral['dominant_eigenvalue_real']:.9f} ± "
        f"{abs(spectral['dominant_eigenvalue_imag']):.9f}i。主特征值为复共轭对，普通实单向量幂迭代会振荡。", '',
        '| 指标 | 实测值 |', '| --- | ---: |',
        f"| 原始 M 谱半径 | {stats['radius']:.12f} |",
        f"| 分块幂迭代次数 | {spectral['iterations']} |",
        f"| 主特征对相对残差 | {spectral['relative_residual']:.3e} |",
        f"| 独立 ARPACK 最大模特征值估计 | {stats['arpack_radius']:.12f} |",
        f"| 两种估计相对差 | {stats['spectral_relative_difference']:.3e} |",
        f"| g=0.95/λ_max | {stats['gain']:.15g} |",
        f"| 缩放后谱半径 | {stats['gain'] * stats['arpack_radius']:.12f} |", '',
        '每张图片从 V(0)=0 开始，α=0.5，T=10。每一步持续注入同一张图片电流，'
        '同步更新 V(t+1)=0.5V(t)+0.5[gM ReLU(V(t))+I]。保留有符号的 V，'
        'ReLU 作用于发送活动。内部连接和 g 在十张图片间固定。', '',
        '## 十张 MNIST 图片验收', '',
        '使用 MNIST 测试集，NumPy default_rng(42) 从 10,000 张图中无放回随机抽取 10 张。'
        '下载文件验证标准 MD5、IDX 头和数据长度，来源及 SHA-256 见结果 JSON。', '',
        '![活动均值、最大值和绝对最大值曲线](../results/stage2/activity_curves.png)', '',
        '| 测试集索引 | 数字 | 输出首次非零步 | t=10 输出均值 | 输出最大值 | 输出非零节点 | 输出正值节点 |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for sample in stats['samples']:
        lines.append(f"| {sample['mnist_test_index']} | {sample['label']} | {sample['first_output_step']} | "
                     f"{sample['mean']:.8g} | {sample['max']:.8g} | {sample['nonzero_nodes']} | {sample['positive_nodes']} |")
    lines.extend([
        '', f"输出层共 {stats['output_nodes']} 个 visual_projection 节点。十张图片均在 t=10 产生非零且含正值的输出。"
        f"t=0…10 全网最大绝对活动为 {stats['max_abs_activity']:.9g}，输入最大值为 1。"
        '所有状态均为有限数值，本次十步验证通过。', '',
        '谱半径标定作用于有符号线性连接矩阵。ReLU 系统具有状态依赖性，'
        '这里的数值稳定结论适用于本次十张图片的十步观测。', '',
        '本次幅度核验采用最大绝对活动低于单位输入十倍的工程门限，并结合全部时间步曲线核查。', '',
        '## 核验与复现', '',
        '已核验微型正负循环图的逐节点同步更新、零输入、批量与单张一致性、重复调用状态重置。'
        '真实图核验 t=0 全零、t=1=0.5I、零输入响应和重复调用一致性。'
        '映射核验全黑、全白、单像素脉冲和共享坐标采样。NPZ 与 Parquet 已重新读取核对。', '',
        '在项目根目录运行。', '', '```powershell',
        "& './连接组数据阅读/.venv/Scripts/python.exe' -m pip install --no-cache-dir -r requirements-stage2.txt",
        "$env:OPENBLAS_NUM_THREADS='1'",
        "& './连接组数据阅读/.venv/Scripts/python.exe' './src/validate_stage2.py'", '```', '',
        '- `src/visual_dynamics.py` 提供映射、谱标定和传播函数。',
        '- `results/stage2/activity_metrics.csv` 保存每张图、每步、两个群体的均值、最大值、最小值、绝对活动及响应节点数。',
        '- `results/stage2/validation_arrays.npz` 保存输入图像、标签、测试集索引、电流、全部 t=0…10 状态和输出节点索引。',
        '- `results/stage2/stage2_stats.json` 保存参数、幂迭代历史、数据来源、版本和核验结果。',
        '- `data/processed/dynamics_config.json` 保存后续阶段可复用的固定动力学参数。', '',
        f"总耗时 {stats['elapsed_seconds']:.2f} 秒。依赖版本为 " + '、'.join(f'{k} {v}' for k, v in stats['versions'].items()) + '。',
    ])
    (ROOT / 'docs' / 'stage2_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    started = time.perf_counter()
    RESULTS.mkdir(parents=True, exist_ok=True)
    check_engine()
    matrix = sparse.load_npz(PROCESSED / 'right_optic_lobe.npz').astype(np.float64)
    nodes = pq.read_table(PROCESSED / 'nodes.parquet')
    if matrix.shape != (len(nodes), len(nodes)):
        raise ValueError('矩阵与节点表尺寸不匹配')
    mapping = build_input_mapping(nodes)
    pq.write_table(mapping, PROCESSED / 'input_mapping.parquet')
    assert pq.read_table(PROCESSED / 'input_mapping.parquet').equals(mapping)
    print('Estimating spectral radius', flush=True)
    radius, spectral = estimate_spectral_radius(matrix)
    # ARPACK 独立核验最大模特征对，以确定幂迭代主模选择正确。
    eigenvalues = eigs(matrix, k=6, which='LM', return_eigenvectors=False,
                      v0=np.random.default_rng(SEED + 1).normal(size=len(nodes)), tol=1e-10)
    arpack_radius = float(np.abs(eigenvalues).max())
    difference = abs(radius - arpack_radius) / arpack_radius
    assert difference < 1e-7
    gain = TARGET_RADIUS / radius
    print(f'Radius={radius:.12f}, gain={gain:.12g}', flush=True)
    images, labels, provenance = load_mnist()
    sample_indices = np.random.default_rng(SEED).choice(len(images), size=10, replace=False)
    images = images[sample_indices].astype(np.float64) / 255
    labels = labels[sample_indices]
    current = map_images(images, mapping, len(nodes))
    coordinate_values = {}
    for index, q, r in zip(mapping['node_index'].to_pylist(),
                           mapping['hex1'].to_pylist(), mapping['hex2'].to_pylist()):
        if (q, r) in coordinate_values:
            np.testing.assert_array_equal(current[index], coordinate_values[q, r])
        coordinate_values[q, r] = current[index]
    input_indices = mapping['node_index'].to_numpy()
    np.testing.assert_array_equal(map_images(np.zeros((1, 28, 28)), mapping, len(nodes)), 0)
    white = map_images(np.ones((1, 28, 28)), mapping, len(nodes))[:, 0]
    assert np.count_nonzero(white) == len(mapping) and np.all(white[input_indices] == 1)
    impulse = np.zeros((1, 28, 28))
    test_row, test_col = mapping['image_row'][0].as_py(), mapping['image_col'][0].as_py()
    impulse[0, test_row, test_col] = 1
    expected = (mapping['image_row'].to_numpy() == test_row) & (mapping['image_col'].to_numpy() == test_col)
    np.testing.assert_array_equal(map_images(impulse, mapping, len(nodes))[input_indices, 0], expected)
    states = propagate(matrix, current, gain, alpha=ALPHA, steps=STEPS)
    np.testing.assert_array_equal(states[0], 0)
    np.testing.assert_allclose(states[1], ALPHA * current, atol=1e-14)
    np.testing.assert_array_equal(states[:, :, :1], propagate(matrix, current[:, :1], gain))
    np.testing.assert_array_equal(propagate(matrix, np.zeros((len(nodes), 1)), gain), 0)
    output_mask = np.asarray(nodes['superclass'].to_pylist()) == 'visual_projection'
    output_indices = np.flatnonzero(output_mask)
    plot_mappings(images, labels, mapping, current)
    records = collect_metrics(states, output_mask, sample_indices, labels)
    samples = []
    for sample in range(10):
        response = [r for r in records if r['sample'] == sample and r['population'] == 'visual_projection']
        final = response[-1].copy()
        final['first_output_step'] = next(r['step'] for r in response if r['nonzero_nodes'] > 0)
        assert final['nonzero_nodes'] > 0 and final['positive_nodes'] > 0
        samples.append(final)
    # 明确可复现的十步幅度验收门限，活动绝对值须低于单位输入的十倍。
    maximum = float(np.abs(states).max())
    assert maximum < 10 * float(current.max()), f'活动幅度超过验收门限 {maximum}'
    arrays_path = RESULTS / 'validation_arrays.npz'
    np.savez_compressed(arrays_path, images=images, labels=labels, mnist_test_indices=sample_indices,
                        current=current, states=states, output_indices=output_indices)
    with np.load(arrays_path) as restored:
        np.testing.assert_array_equal(restored['states'], states)
        np.testing.assert_array_equal(restored['current'], current)
    config = {'alpha': ALPHA, 'steps': STEPS, 'rho_target': TARGET_RADIUS,
              'unscaled_spectral_radius': radius, 'gain': gain, 'dtype': 'float64',
              'input_types': ['L1', 'L2'], 'encoding': 'shared grayscale in [0,1]',
              'matrix_convention': 'M[post, pre]', 'initial_state': 'zeros per image'}
    (PROCESSED / 'dynamics_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    counts = {name: mapping['type'].to_pylist().count(name) for name in ['L1', 'L2']}
    stats = {
        'created_at': datetime.now().astimezone().isoformat(), 'seed': SEED, **config,
        'nodes': len(nodes), 'edges': matrix.nnz, 'input_nodes': len(mapping),
        'input_type_counts': counts, 'output_nodes': len(output_indices),
        'unique_hex': len(set(zip(mapping['hex1'].to_pylist(), mapping['hex2'].to_pylist()))),
        'hex1_range': [min(mapping['hex1'].to_pylist()), max(mapping['hex1'].to_pylist())],
        'hex2_range': [min(mapping['hex2'].to_pylist()), max(mapping['hex2'].to_pylist())],
        'sampled_image_pixels': len(set(zip(mapping['image_row'].to_pylist(), mapping['image_col'].to_pylist()))),
        'radius': radius, 'spectral': spectral, 'arpack_radius': arpack_radius,
        'spectral_relative_difference': difference, 'mnist_files': provenance,
        'max_abs_activity': maximum, 'finite_horizon_amplitude_limit': 10.0,
        'samples': samples,
        'validation': {'scalar_reference': True, 'zero_input': True, 'initial_state_zero': True,
                       'first_step_equals_alpha_input': True, 'batch_matches_single': True,
                       'state_reset': True, 'black_white_impulse_mapping': True,
                       'all_finite': bool(np.isfinite(states).all()), 'all_outputs_nonzero': True,
                       'spectral_crosscheck': True, 'saved_arrays_roundtrip': True},
        'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                     'scipy': scipy.__version__, 'pyarrow': pa.__version__, 'matplotlib': matplotlib.__version__},
        'elapsed_seconds': time.perf_counter() - started,
    }
    (RESULTS / 'stage2_stats.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding='utf-8')
    write_report(stats)
    print(json.dumps({k: stats[k] for k in ['radius', 'gain', 'max_abs_activity', 'samples', 'validation']},
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
