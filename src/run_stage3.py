"""完整 MNIST 固定连接组实验。以验证集选择参数，最后用完整训练集拟合。"""

import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

from datetime import datetime
from pathlib import Path
import csv
import gzip
import hashlib
import inspect
import json
import platform
import struct
import time
import urllib.request

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
from scipy import sparse
from scipy.sparse.linalg import eigs
import sklearn
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer, StandardScaler
import torch
from threadpoolctl import threadpool_limits

from visual_dynamics import estimate_spectral_radius, map_images, propagate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'stage3'
CACHE = ROOT / 'data' / 'processed' / 'stage3_features'
SEED = 42
RHOS = [0.5, 0.8, 0.95, 1.1, 1.5]
RIDGE_ALPHAS = [0.1, 1., 10., 100., 1000.]
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def mnist():
    files = [
        ('train-images-idx3-ubyte.gz', 'f68b3c2dcbeaaa9fbdd348bbdeb94873', 60000, True),
        ('train-labels-idx1-ubyte.gz', 'd53e105ee54ea40749a09fcbcd1e9432', 60000, False),
        ('t10k-images-idx3-ubyte.gz', '9fb629c4189551a2d022fa330f9573f3', 10000, True),
        ('t10k-labels-idx1-ubyte.gz', 'ec29112dd5afa0611ce80d1b7f02629c', 10000, False),
    ]
    arrays, provenance = [], []
    for name, md5, count, image in files:
        path = ROOT / 'data' / 'mnist' / name
        url = 'https://storage.googleapis.com/cvdf-datasets/mnist/' + name
        if not path.exists():
            print('Downloading', name, flush=True)
            with urllib.request.urlopen(url, timeout=60) as response:
                content = response.read()
            assert hashlib.md5(content).hexdigest() == md5
            temporary = path.with_suffix('.tmp')
            temporary.write_bytes(content)
            temporary.replace(path)
        content = path.read_bytes()
        assert hashlib.md5(content).hexdigest() == md5
        raw = gzip.decompress(content)
        header = (2051, count, 28, 28) if image else (2049, count)
        offset = 16 if image else 8
        assert struct.unpack('>' + 'I' * len(header), raw[:offset]) == header
        assert len(raw) == offset + count * (784 if image else 1)
        array = np.frombuffer(raw, np.uint8, offset=offset)
        arrays.append(array.reshape(count, 28, 28) if image else array)
        provenance.append({'file': name, 'url': url, 'md5': md5, 'sha256': digest(path)})
    return np.concatenate([arrays[0], arrays[2]]), np.concatenate([arrays[1], arrays[3]]).astype(np.int64), provenance


def shuffled_matrix(matrix):
    """均匀采样互异有向节点对，无自环，保持有符号权重多重集合。"""
    rng = np.random.default_rng(SEED)
    n, edges = matrix.shape[0], matrix.nnz
    keys = np.empty(0, dtype=np.int64)
    while len(keys) < edges:
        new = rng.integers(0, n * n, size=edges - len(keys) + 20000)
        new = new[new // n != new % n]
        keys = np.unique(np.concatenate([keys, new]))
    # 去掉过采样时随机选择，避免排序后截断带来的节点偏置。
    keys = rng.choice(keys, size=edges, replace=False)
    weights = rng.permutation(matrix.data)
    result = sparse.csr_matrix((weights, (keys // n, keys % n)), shape=matrix.shape)
    assert result.nnz == edges
    np.testing.assert_array_equal(np.sort(result.data), np.sort(matrix.data))
    assert np.count_nonzero(result.diagonal()) == 0
    return result


def gpu_matrix(matrix):
    return torch.sparse_csr_tensor(
        torch.from_numpy(matrix.indptr.astype(np.int64)),
        torch.from_numpy(matrix.indices.astype(np.int64)),
        torch.from_numpy(matrix.data.astype(np.float32)),
        size=matrix.shape, device=DEVICE)


def extract(name, matrix, radius, rho, images, mapping, output_indices, fingerprint):
    path = CACHE / f'{name}.npy'
    meta_path = CACHE / f'{name}.json'
    spec = {'fingerprint': fingerprint, 'rho': rho, 'radius': radius, 'name': name,
            'shape': [len(images), len(output_indices)], 'dtype': 'float32', 'steps': 10}
    if path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        if meta['spec'] == spec and digest(path) == meta['sha256']:
            print('Reuse features', name, flush=True)
            return np.load(path, mmap_mode='r'), meta
    started = time.perf_counter()
    weights = gpu_matrix(matrix)
    gain = rho / radius
    input_indices = mapping['node_index'].to_numpy()
    rows, cols = mapping['image_row'].to_numpy(), mapping['image_col'].to_numpy()
    # 与阶段 2 float64 实现逐节点核对，涵盖非零输出和正负状态。
    current = map_images(images[:3].astype(np.float64) / 255, mapping, matrix.shape[0])
    reference = propagate(matrix, current, gain)[-1, output_indices].T
    probe = torch.tensor(current, dtype=torch.float32, device=DEVICE)
    state = torch.zeros_like(probe)
    for _ in range(10):
        state = 0.5 * state + 0.5 * (gain * torch.sparse.mm(weights, state.relu()) + probe)
    actual = state[output_indices].T.cpu().numpy()
    np.testing.assert_allclose(actual, reference, atol=2e-7, rtol=2e-4)
    temporary = path.with_suffix('.partial.npy')
    features = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.float32, shape=tuple(spec['shape']))
    maximum, output_maximum = 0., 0.
    batch_size = 512
    for start in range(0, len(images), batch_size):
        batch = images[start:start + batch_size, rows, cols].astype(np.float32) / 255
        current_gpu = torch.zeros((matrix.shape[0], len(batch)), device=DEVICE)
        current_gpu[input_indices] = torch.from_numpy(batch.T.copy()).to(DEVICE)
        state = torch.zeros_like(current_gpu)
        for _ in range(10):
            state = 0.5 * state + 0.5 * (gain * torch.sparse.mm(weights, state.relu()) + current_gpu)
            step_maximum = float(state.abs().max())
            if not np.isfinite(step_maximum):
                raise FloatingPointError(f'Nonfinite state in {name}')
            maximum = max(maximum, step_maximum)
        values = state[output_indices].T.cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError(f'Nonfinite features in {name}')
        output_maximum = max(output_maximum, float(np.abs(values).max()))
        features[start:start + len(batch)] = values
        if start % (batch_size * 20) == 0:
            print(f'{name} {start}/{len(images)} {time.perf_counter()-started:.1f}s', flush=True)
    features.flush()
    del features, weights, state, current_gpu
    torch.cuda.empty_cache() if DEVICE == 'cuda' else None
    temporary.replace(path)
    meta = {'spec': spec, 'sha256': digest(path), 'max_abs_state': maximum,
            'max_abs_output': output_maximum, 'reference_max_error': float(np.abs(actual-reference).max()),
            'elapsed_seconds': time.perf_counter() - started}
    write_json(meta_path, meta)
    return np.load(path, mmap_mode='r'), meta


def tune_ridge(train, labels, val, validation_labels):
    """共享 GPU 正规方程，在 float64 下计算 RidgeClassifier 的同一 OVR 解。"""
    if DEVICE == 'cpu':
        return [{'alpha': alpha, 'validation_accuracy': float(
            RidgeClassifier(alpha=alpha, solver='cholesky').fit(train, labels).score(val, validation_labels))}
            for alpha in RIDGE_ALPHAS]
    x = torch.tensor(train, dtype=torch.float64, device=DEVICE)
    y = 2 * torch.nn.functional.one_hot(torch.tensor(labels, dtype=torch.int64, device=DEVICE), num_classes=10).to(torch.float64) - 1
    x_mean, y_mean = x.mean(0), y.mean(0)
    x -= x_mean
    y -= y_mean
    gram, target = x.T @ x, x.T @ y
    del x, y
    val_gpu = torch.tensor(val, dtype=torch.float64, device=DEVICE) - x_mean
    identity = torch.eye(gram.shape[0], dtype=torch.float64, device=DEVICE)
    tuning = []
    for alpha in RIDGE_ALPHAS:
        coefficients = torch.linalg.solve(gram + alpha * identity, target)
        prediction = (val_gpu @ coefficients + y_mean).argmax(1).cpu().numpy()
        tuning.append({'alpha': alpha, 'validation_accuracy': float(accuracy_score(validation_labels, prediction))})
    return tuning


def ridge_experiment(name, features, labels, train_indices, val_indices):
    result_path = OUT / f'{name}_ridge_result.json'
    if result_path.exists():
        cached = json.loads(result_path.read_text(encoding='utf-8'))
        if cached.get('label_dtype') == 'int64':
            return cached
    started = time.perf_counter()
    scaler = StandardScaler()
    train = scaler.fit_transform(features[train_indices].astype(np.float64))
    val = scaler.transform(features[val_indices].astype(np.float64))
    tuning = tune_ridge(train, labels[train_indices], val, labels[val_indices])
    best = max(tuning, key=lambda row: row['validation_accuracy'])
    del train, val
    scaler = StandardScaler()
    train = scaler.fit_transform(features[:60000].astype(np.float64))
    model = RidgeClassifier(alpha=best['alpha'], solver='cholesky').fit(train, labels[:60000])
    prediction = model.predict(scaler.transform(features[60000:]))
    artifact = {'scaler': scaler, 'classifier': model, 'feature_name': name,
                'output_indices': np.load(OUT / 'indices.npz')['output_indices']}
    joblib.dump(artifact, OUT / f'{name}_ridge.joblib')
    # 持久化回读核验推理结果。
    restored = joblib.load(OUT / f'{name}_ridge.joblib')
    np.testing.assert_array_equal(prediction, restored['classifier'].predict(restored['scaler'].transform(features[60000:])))
    np.savez_compressed(OUT / f'{name}_ridge_predictions.npz', labels=labels[60000:], prediction=prediction,
                        confusion_matrix=confusion_matrix(labels[60000:], prediction, labels=np.arange(10)))
    result = {'name': name, 'features': features.shape[1], 'alpha': best['alpha'], 'label_dtype': str(labels.dtype),
              'validation_accuracy': best['validation_accuracy'], 'test_accuracy': float(accuracy_score(labels[60000:], prediction)),
              'tuning': tuning, 'elapsed_seconds': time.perf_counter() - started}
    print('RIDGE', json.dumps(result), flush=True)
    write_json(result_path, result)
    return result


def linear_preconditioner(x, floor=1e-4):
    """固定协方差预条件，改善相关神经元特征的优化条件数。"""
    if DEVICE == 'cpu':
        return None
    double_x = x.to(torch.float64)
    covariance = double_x.T @ double_x / len(x)
    del double_x
    values, vectors = torch.linalg.eigh(covariance)
    basis = (vectors * (values.clamp_min(0) + floor).rsqrt()) @ vectors.T
    return basis.to(torch.float32)


def fit_linear(x, y, penalty, basis=None):
    torch.manual_seed(SEED)
    model = torch.nn.Linear(x.shape[1], 10, device=DEVICE)
    torch.nn.init.zeros_(model.weight)
    torch.nn.init.zeros_(model.bias)
    fit_features = x if basis is None else x @ basis
    optimizer = torch.optim.LBFGS(model.parameters(), lr=1, max_iter=1000,
                                 tolerance_grad=1e-6, tolerance_change=1e-8, line_search_fn='strong_wolfe')
    def closure():
        optimizer.zero_grad()
        weight = model.weight if basis is None else model.weight @ basis.T
        loss = torch.nn.functional.cross_entropy(model(fit_features), y) + 0.5 * penalty * weight.square().sum()
        loss.backward()
        return loss
    optimizer.step(closure)
    details = optimizer.state[model.weight]
    objective = float(closure().detach())
    gradient_max = max(float(parameter.grad.abs().max()) for parameter in model.parameters())
    with torch.no_grad():
        if basis is not None:
            # 还原到原始标准化特征坐标，导出仍是单层 nn.Linear。
            model.weight.copy_(model.weight @ basis.T)
    return model, {'iterations': details['n_iter'], 'function_evaluations': details['func_evals'] + 1,
                   'objective': objective, 'gradient_max_abs': gradient_max,
                   'hit_iteration_limit': details['n_iter'] >= 1000}


def plot_confusion(name, cm, accuracy, decoder='linear softmax'):
    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    plot = ax.imshow(cm, cmap='Blues')
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=7,
                    color='white' if cm[i, j] > cm.max()/2 else 'black')
    ax.set(xticks=range(10), yticks=range(10), xlabel='Predicted digit', ylabel='True digit',
           title=f'{name} / {decoder} / accuracy {accuracy:.2%}')
    fig.colorbar(plot, ax=ax)
    fig.savefig(OUT / f'{name}_confusion.png', dpi=180)
    plt.close(fig)


def probability_experiment(name, features, labels, train_indices, val_indices):
    result_path = OUT / f'{name}_linear_result.json'
    if result_path.exists():
        cached = json.loads(result_path.read_text(encoding='utf-8'))
        if cached.get('optimizer_protocol') == 'preconditioned_lbfgs_v1' and not any(
                row['hit_iteration_limit'] for row in [*cached['tuning'], cached['refit']]):
            return cached
    scaler = StandardScaler().fit(features[train_indices])
    x = torch.tensor(scaler.transform(features[train_indices]), device=DEVICE)
    y = torch.tensor(labels[train_indices].astype(np.int64), device=DEVICE)
    val = torch.tensor(scaler.transform(features[val_indices]), device=DEVICE)
    basis = linear_preconditioner(x)
    tuning = []
    for penalty in [0.000001, 0.00001, 0.0001, 0.001, 0.01]:
        model, optimization = fit_linear(x, y, penalty, basis)
        if optimization['hit_iteration_limit']:
            retry_basis = linear_preconditioner(x, floor=max(1e-4, penalty))
            model, optimization = fit_linear(x, y, penalty, retry_basis)
            optimization['preconditioner_floor'] = max(1e-4, penalty)
            del retry_basis
        with torch.no_grad():
            probs = model(val).softmax(dim=1).cpu().numpy()
        tuning.append({'l2': penalty, 'validation_accuracy': float(accuracy_score(labels[val_indices], probs.argmax(1))),
                       'validation_log_loss': float(log_loss(labels[val_indices], probs)), **optimization})
    best = max(tuning, key=lambda row: (row['validation_accuracy'], -row['validation_log_loss']))
    del x, y, val, basis
    scaler = StandardScaler().fit(features[:60000])
    x = torch.tensor(scaler.transform(features[:60000]), device=DEVICE)
    y = torch.tensor(labels[:60000].astype(np.int64), device=DEVICE)
    basis = linear_preconditioner(x)
    model, optimization = fit_linear(x, y, best['l2'], basis)
    if optimization['hit_iteration_limit']:
        retry_basis = linear_preconditioner(x, floor=max(1e-4, best['l2']))
        model, optimization = fit_linear(x, y, best['l2'], retry_basis)
        optimization['preconditioner_floor'] = max(1e-4, best['l2'])
        del retry_basis
    with torch.no_grad():
        probs = model(torch.tensor(scaler.transform(features[60000:]), device=DEVICE)).softmax(dim=1).cpu().numpy()
    path = OUT / f'{name}_linear.npz'
    np.savez_compressed(path, weight=model.weight.detach().cpu().numpy(), bias=model.bias.detach().cpu().numpy(),
                        mean=scaler.mean_, scale=scaler.scale_, classes=np.arange(10),
                        output_indices=np.load(OUT / 'indices.npz')['output_indices'])
    with np.load(path) as saved:
        logits = ((features[60000:].astype(np.float64) - saved['mean']) / saved['scale']) @ saved['weight'].T + saved['bias']
    restored = scipy.special.softmax(logits, axis=1)
    np.testing.assert_allclose(probs, restored, atol=2e-4, rtol=2e-3)
    export_probability_max_error = float(np.abs(probs - restored).max())
    gpu_probabilities = probs
    # 交付文件的 float64 NumPy 推理作为最终评估入口。
    probs = restored
    prediction = probs.argmax(1)
    cm = confusion_matrix(labels[60000:], prediction, labels=np.arange(10))
    np.savez_compressed(OUT / f'{name}_linear_predictions.npz', labels=labels[60000:],
                        prediction=prediction, probabilities=probs, gpu_probabilities=gpu_probabilities,
                        confusion_matrix=cm)
    plot_confusion(name, cm, accuracy_score(labels[60000:], prediction))
    result = {'name': name, 'optimizer_protocol': 'preconditioned_lbfgs_v1',
              'l2': best['l2'], 'validation_accuracy': best['validation_accuracy'],
              'test_accuracy': float(accuracy_score(labels[60000:], prediction)),
              'test_log_loss': float(log_loss(labels[60000:], probs)), 'tuning': tuning, 'refit': optimization,
              'weights': path.name, 'export_probability_max_error': export_probability_max_error,
              'test_inference': 'exported weights / numpy float64 softmax'}
    print('LINEAR', json.dumps(result), flush=True)
    write_json(result_path, result)
    return result


def report(stats):
    rows = stats['ridge']
    by_name = {row['name']: row for row in rows}
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for prefix, label in [('real_signed', 'Signed neurotransmitters'), ('real_excitatory', 'All excitatory')]:
        ax.plot(RHOS, [by_name[f'{prefix}_rho{rho:g}']['test_accuracy'] * 100 for rho in RHOS], marker='o', label=label)
    ax.set(xticks=RHOS, xlabel='Target spectral radius', ylabel='MNIST test accuracy (%)', title='Real connectome / T=10 / RidgeClassifier')
    ax.grid(alpha=.25)
    ax.legend()
    fig.savefig(OUT / 'rho_sweep.png', dpi=180)
    plt.close(fig)
    best_ridge = by_name[stats['best_ridge']]
    with np.load(OUT / f"{best_ridge['name']}_ridge_predictions.npz") as saved:
        plot_confusion('best_ridge', saved['confusion_matrix'], best_ridge['test_accuracy'], decoder='RidgeClassifier')
    lines = ['# 阶段 3 线性解码训练与核心对照实验', '',
             f"运行完成时间为 {stats['completed_at']}。MNIST 使用全部 60,000 张训练图像和 10,000 张测试图像。", '',
             '## 实验设置', '',
             '沿用阶段 2 的复眼灰度映射，1,785 个 L1/L2 输入节点，4,612 个 visual_projection 输出节点。'
             '每张图片从零状态开始，α=0.5，每步持续注入同一图像。T=10 读取带符号的原始 V(T)，ReLU 作用于发送活动。', '',
             '训练集按类别分层划分为 50,000 张拟合样本和 10,000 张验证样本，随机种子为 42。'
             'StandardScaler 仅在拟合样本上估计均值与标准差。所有配置使用相同划分。'
             'RidgeClassifier 的 alpha 从 [0.1,1,10,100,1000] 按验证准确率选择。'
             '参数确定后，用完整 60,000 张训练集重新拟合标准化器和分类器，测试集仅用于最终评估。', '',
             'Ridge 调参使用 float64 GPU 正规方程，共享 XᵀX 和 XᵀY，目标采用 −1/+1 的一对其余编码。'
             '小型合成数据已交叉核验 GPU 求解与 RidgeClassifier 的全部候选准确率一致。'
             '最终模型使用 scikit-learn RidgeClassifier 原生 cholesky 求解器重新拟合。'
             'MNIST 原始 uint8 标签统一转为 int64，并检查负类编码为 −1。', '',
             '随机结构使用种子 42，在全部互异、无自环的有向节点对中均匀随机重连，保持节点数、边数与有符号权重多重集合完全一致。'
             '该对照重新分配发送端，节点度数及发送端递质符号一致性随之改变。'
             '随机图使用一次固定随机实现。真实有符号图、随机图和真实纯兴奋图分别估计原始谱半径，再按各自 g=ρ/λ 缩放。', '',
             '## 谱半径标定', '', '| 矩阵 | 原始谱半径 | ARPACK 复核相对差 | 边数 |', '| --- | ---: | ---: | ---: |']
    for name, item in stats['spectra'].items():
        lines.append(f"| {name} | {item['radius']:.9f} | {item['relative_difference']:.3e} | {item['edges']} |")
    lines += ['', '## 全部 Ridge 对照', '',
              '| 配置 | 特征维数 | alpha | 验证准确率 | 测试准确率 |', '| --- | ---: | ---: | ---: | ---: |']
    for row in rows:
        lines.append(f"| {row['name']} | {row['features']} | {row['alpha']:g} | {row['validation_accuracy']:.2%} | {row['test_accuracy']:.2%} |")
    lines += ['', 'real_signed 表示真实有符号连接，real_excitatory 表示真实连接全部取正。random_signed 使用随机重连的有符号连接。'
              'input_pixels 直接读取全部 L1/L2 采样值，保留共享像素的重复输入维度。', '',
              'T=1 时 V(1)=0.5I，输入节点与 visual_projection 节点互斥，因此输出特征严格全零。'
              '表中 T=1 结果来自零特征训练的截距分类器。该结果由输入到输出的传播延迟决定。', '',
              '![谱半径扫参曲线](../results/stage3/rho_sweep.png)', '',
              '![验证集最优 Ridge 的测试混淆矩阵](../results/stage3/best_ridge_confusion.png)', '',
              '## 概率线性解码器', '',
              '使用 PyTorch nn.Linear(D,10) 和 softmax，优化平均交叉熵加 0.5×L2×权重平方和，偏置免正则。'
              '全批量 L-BFGS 使用强 Wolfe 线搜索，最多 1,000 次迭代，L2 在 [0.000001,0.00001,0.0001,0.001,0.01] 中按验证准确率选择。'
              '验证准确率相同时按验证交叉熵选择。真实基准、随机基准、输入像素及验证集最优 Ridge 配置均训练概率解码器。', '',
              'GPU 优化使用训练特征协方差加 1e-4I 的逆平方根作为固定预条件，协方差分解使用 float64。'
              'L2 作用于原标准化特征坐标中的权重，优化结束后将权重还原到该坐标并保存为单层线性解码器。'
              '预条件在每次训练划分内独立估计。梯度容差为 1e-6，目标变化容差为 1e-8。', '',
              '高正则候选触及迭代上限时，预条件对角增量提升至 max(1e-4,L2) 后重算，并保留最终停止指标。', '',
              '验证集用 GPU float32 概率选择参数。最终测试指标用导出权重的 NumPy float64 推理计算，'
              '保存的测试预测与交付权重逐样本核对。GPU 与导出推理的概率按绝对误差 2e-4、相对误差 2e-3 核验。', '',
              '| 配置 | L2 | 验证准确率 | 测试准确率 | 测试交叉熵 | 最终拟合迭代 | 优化坐标最大梯度 |', '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in stats['linear']:
        lines.append(f"| {row['name']} | {row['l2']:g} | {row['validation_accuracy']:.2%} | {row['test_accuracy']:.2%} | {row['test_log_loss']:.5f} | {row['refit']['iterations']} | {row['refit']['gradient_max_abs']:.3e} |")
    for row in stats['linear']:
        lines += ['', f"![{row['name']} 混淆矩阵](../results/stage3/{row['name']}_confusion.png)"]
    real = by_name['real_signed_rho0.95']['test_accuracy']
    random = by_name['random_signed_rho0.95']['test_accuracy']
    pixels = by_name['input_pixels']['test_accuracy']
    signed_best = max((row for row in rows if row['name'].startswith('real_signed_rho')),
                      key=lambda row: row['validation_accuracy'])
    excitatory_best = max((row for row in rows if row['name'].startswith('real_excitatory_rho')),
                          key=lambda row: row['validation_accuracy'])
    lines += ['', '## 实测结果解读', '',
              f'ρ=0.95、T=10 时，真实有符号连接 Ridge 测试准确率为 {real:.2%}，随机重连为 {random:.2%}，'
              f'直接复眼采样为 {pixels:.2%}。真实连接相对随机连接差值为 {(real-random)*100:+.2f} 个百分点，'
              f'相对直接输入差值为 {(real-pixels)*100:+.2f} 个百分点。', '',
              f"真实有符号图按验证集选择的谱半径配置为 `{signed_best['name']}`，"
              f"对应测试准确率 {signed_best['test_accuracy']:.2%}。"
              f"纯兴奋图按验证集选择的配置为 `{excitatory_best['name']}`，"
              f"对应测试准确率 {excitatory_best['test_accuracy']:.2%}。"
              '纯兴奋图的权重和输入均非负，传播状态始终非负，ReLU 在此条件下保持恒等，'
              '因此十步传播等价于输入的线性变换。带符号传播通过 ReLU 产生状态依赖的非线性特征。', '',
              f"以验证准确率选择的 Ridge 配置为 `{stats['best_ridge']}`，概率解码器为 `{stats['best_linear']}`。"
              '各配置的测试结果用于上述对照展示，最佳权重按验证集表现选择。'
              '当前结论对应固定空间映射、十步传播及一次随机图实现，随机结构方差可通过重复重连实验进一步测量。', '',
              '## 数值核验与交付文件', '',
              f"传播使用 {DEVICE} float32 CSR 稀疏矩阵，mini-batch 大小为 512，逐配置与阶段 2 float64 传播核对三张图。"
              '全部特征检查有限值，记录十步内全网及输出绝对最大活动。缓存包含 SHA-256、参数与数据指纹，完成后原子写入。'
              '最佳权重与所有 Ridge 模型均重新加载核对预测。', '',
              '| 配置 | 全网最大绝对活动 | 输出最大绝对活动 | float64 核对最大误差 |', '| --- | ---: | ---: | ---: |']
    for name, meta in stats['features'].items():
        error = stats.get('feature_verification', {}).get(name, {}).get('batch_reference_max_error', meta['reference_max_error'])
        lines.append(f"| {name} | {meta['max_abs_state']:.6g} | {meta['max_abs_output']:.6g} | {error:.3e} |")
    lines += ['', '- `results/stage3/summary.json` 保存完整调参结果、谱半径迭代、数据来源、版本与耗时。',
              '- `results/stage3/accuracies.csv` 保存全部 Ridge 对照准确率。',
              '- `results/stage3/best_linear.npz` 保存验证集最优概率解码器，`best_ridge.joblib` 保存验证集最优 Ridge。',
              '- `results/stage3/best_decoder.json` 保存最佳模型的特征配置与推理约定。',
              '- `results/stage3/*_linear.npz` 保存各概率解码器的 weight、bias、mean、scale、classes 和输出索引。',
              '- `results/stage3/*_predictions.npz` 保存测试标签、预测与混淆矩阵，概率解码器同时保存十类概率。',
              '- `results/stage3/random_signed_matrix.npz` 保存固定随机图，`indices.npz` 保存训练验证划分与节点索引。',
              '- `results/stage3/feature_verification.json` 保存全部 11 组缓存的独立 SHA-256 与 batch-512 特征交叉核验。',
              '- `results/stage3/artifact_verification.json` 保存 13 个 Ridge 与 4 个概率解码器的权重回读、逐样本预测、混淆矩阵和停止准则核验。',
              '- `data/processed/stage3_features/` 保存完整训练与测试特征缓存，顺序为 60,000 训练图像后接 10,000 测试图像。', '',
              '推理时先按 best_decoder.json 的 feature_name 构造特征，再计算 z=(feature−mean)/scale，logits=z@weight.T+bias，最后 softmax。', '',
              '## 复现', '', '在项目目录运行以下命令。', '', '```powershell',
              "py -3.11 -m venv .venv-stage3",
              "& './.venv-stage3/Scripts/python.exe' -m pip install --no-cache-dir -r requirements-stage3.txt",
              "& './.venv-stage3/Scripts/python.exe' './src/run_stage3.py'", '```', '',
              'CUDA 环境可从 PyTorch CUDA wheel 源安装 torch。无 CUDA 时自动使用 CPU。'
              '本机 .venv-stage3 使用 Python 3.11 并通过 system-site-packages 复用基础解释器已有的 torch 2.5.1+cu121，'
              '科学计算依赖安装在项目环境内。脚本复用已完成的特征缓存及分类器结果，删除对应结果 JSON 可重新训练该分类器。', '',
              f"本次主脚本运行耗时 {stats['elapsed_seconds']/60:.2f} 分钟，包含已完成特征缓存的复用。版本信息为 " + '、'.join(f'{key} {value}' for key, value in stats['versions'].items()) + '。']
    (ROOT / 'docs' / 'stage3_experiments.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def main():
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    print('Device', DEVICE, torch.__version__, flush=True)
    images, labels, provenance = mnist()
    np.testing.assert_array_equal(np.unique(LabelBinarizer(neg_label=-1, pos_label=1).fit_transform(labels)), [-1, 1])
    matrix_path = ROOT / 'data' / 'processed' / 'right_optic_lobe.npz'
    matrix = sparse.load_npz(matrix_path).astype(np.float64)
    mapping = pq.read_table(ROOT / 'data' / 'processed' / 'input_mapping.parquet')
    nodes = pq.read_table(ROOT / 'data' / 'processed' / 'nodes.parquet')
    outputs = np.flatnonzero(np.asarray(nodes['superclass'].to_pylist()) == 'visual_projection')
    assert len(outputs) == 4612 and len(mapping) == 1785
    assert not np.intersect1d(outputs, mapping['node_index'].to_numpy()).size
    train_indices, val_indices = train_test_split(np.arange(60000), test_size=10000, stratify=labels[:60000], random_state=SEED)
    np.savez_compressed(OUT / 'indices.npz', train_indices=train_indices, validation_indices=val_indices,
                        output_indices=outputs, input_indices=mapping['node_index'].to_numpy())
    fingerprint = {'matrix': digest(matrix_path), 'mapping': digest(ROOT / 'data' / 'processed' / 'input_mapping.parquet'),
                   'mnist': provenance, 'extract_source': hashlib.sha256(inspect.getsource(extract).encode()).hexdigest(),
                   'dynamics_source': digest(ROOT / 'src' / 'visual_dynamics.py')}
    stats = {'seed': SEED, 'device': DEVICE, 'alpha': .5, 'train_count': 60000, 'test_count': 10000,
             'mnist': provenance, 'fingerprint': fingerprint, 'spectra': {}, 'features': {}, 'ridge': [], 'linear': []}
    feature_paths = {}
    for kind in ['real_signed', 'random_signed', 'real_excitatory']:
        if kind == 'real_signed':
            current_matrix = matrix
        elif kind == 'random_signed':
            current_matrix = shuffled_matrix(matrix)
            sparse.save_npz(OUT / 'random_signed_matrix.npz', current_matrix)
        else:
            current_matrix = abs(matrix)
        print('Spectrum', kind, flush=True)
        radius, details = estimate_spectral_radius(current_matrix)
        arpack = float(np.abs(eigs(current_matrix, k=6, which='LM', return_eigenvectors=False,
                                   v0=np.random.default_rng(SEED+1).normal(size=len(nodes)), tol=1e-9)).max())
        difference = abs(arpack-radius)/arpack
        assert difference < 1e-6
        stats['spectra'][kind] = {'radius': radius, 'arpack_radius': arpack, 'relative_difference': difference,
                                  'edges': current_matrix.nnz, 'power_iteration': details}
        for rho in ([.95] if kind == 'random_signed' else RHOS):
            name = f'{kind}_rho{rho:g}'
            features, meta = extract(name, current_matrix, radius, rho, images, mapping, outputs, fingerprint)
            stats['features'][name] = meta
            feature_paths[name] = CACHE / f'{name}.npy'
            stats['ridge'].append(ridge_experiment(name, features, labels, train_indices, val_indices))
            write_json(OUT / 'progress.json', stats)
    pixels = images[:, mapping['image_row'].to_numpy(), mapping['image_col'].to_numpy()].astype(np.float32)/255
    np.save(CACHE / 'input_pixels.npy', pixels)
    feature_paths['input_pixels'] = CACHE / 'input_pixels.npy'
    stats['ridge'].append(ridge_experiment('input_pixels', pixels, labels, train_indices, val_indices))
    # T=1 的投射输出为精确零，仍通过同一分类器入口完成实测。
    zeros = np.zeros((len(images), len(outputs)), dtype=np.float32)
    stats['ridge'].append(ridge_experiment('real_signed_T1', zeros, labels, train_indices, val_indices))
    del pixels, zeros
    best_ridge = max(stats['ridge'], key=lambda row: row['validation_accuracy'])['name']
    stats['best_ridge'] = best_ridge
    joblib.dump(joblib.load(OUT / f'{best_ridge}_ridge.joblib'), OUT / 'best_ridge.joblib')
    probability_names = list(dict.fromkeys(['real_signed_rho0.95', 'random_signed_rho0.95', 'input_pixels', best_ridge]))
    for name in probability_names:
        features = np.load(feature_paths[name], mmap_mode='r')
        stats['linear'].append(probability_experiment(name, features, labels, train_indices, val_indices))
        write_json(OUT / 'progress.json', stats)
    best = max(stats['linear'], key=lambda row: row['validation_accuracy'])
    stats['best_linear'] = best['name']
    (OUT / 'best_linear.npz').write_bytes((OUT / best['weights']).read_bytes())
    best_spec = stats['features'].get(best['name'], {}).get('spec', {})
    write_json(OUT / 'best_decoder.json', {'feature_name': best['name'], 'model': 'best_linear.npz',
               'validation_accuracy': best['validation_accuracy'], 'test_accuracy': best['test_accuracy'],
               'l2': best['l2'], 'alpha': .5, 'steps': best_spec.get('steps', 0),
               'rho_target': best_spec.get('rho'), 'unscaled_spectral_radius': best_spec.get('radius'),
               'gain': best_spec['rho']/best_spec['radius'] if best_spec else None,
               'batch_size': 512, 'dtype': 'float32', 'encoding': 'stage2 shared L1/L2 grayscale',
               'readout': 'signed V(T) at all visual_projection nodes',
               'spectra': stats['spectra'], 'seed': SEED})
    with (OUT / 'accuracies.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        fields = ['name', 'features', 'alpha', 'validation_accuracy', 'test_accuracy', 'elapsed_seconds']
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(stats['ridge'])
    stats['completed_at'] = datetime.now().astimezone().isoformat()
    stats['elapsed_seconds'] = time.perf_counter()-started
    stats['versions'] = {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__,
                         'sklearn': sklearn.__version__, 'torch': torch.__version__, 'matplotlib': matplotlib.__version__,
                         'pyarrow': pa.__version__}
    write_json(OUT / 'summary.json', stats)
    report(stats)
    print('COMPLETE', stats['best_linear'], stats['elapsed_seconds'], flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
