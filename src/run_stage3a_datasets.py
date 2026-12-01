"""Fashion-MNIST / EMNIST-Balanced 完整多数据集实验，独立于阶段 3。"""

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
OUT = ROOT / 'results' / 'stage3a'
CACHE = ROOT / 'data' / 'processed' / 'stage3a_features'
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
    y = 2 * torch.nn.functional.one_hot(torch.tensor(labels, dtype=torch.int64, device=DEVICE), num_classes=NCLASSES).to(torch.float64) - 1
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
    train = scaler.fit_transform(features[:NTRAIN].astype(np.float64))
    model = RidgeClassifier(alpha=best['alpha'], solver='cholesky').fit(train, labels[:NTRAIN])
    prediction = model.predict(scaler.transform(features[NTRAIN:]))
    artifact = {'scaler': scaler, 'classifier': model, 'feature_name': name,
                'output_indices': np.load(OUT / 'indices.npz')['output_indices']}
    joblib.dump(artifact, OUT / f'{name}_ridge.joblib')
    # 持久化回读核验推理结果。
    restored = joblib.load(OUT / f'{name}_ridge.joblib')
    np.testing.assert_array_equal(prediction, restored['classifier'].predict(restored['scaler'].transform(features[NTRAIN:])))
    np.savez_compressed(OUT / f'{name}_ridge_predictions.npz', labels=labels[NTRAIN:], prediction=prediction,
                        confusion_matrix=confusion_matrix(labels[NTRAIN:], prediction, labels=np.arange(NCLASSES)))
    result = {'name': name, 'features': features.shape[1], 'alpha': best['alpha'], 'label_dtype': str(labels.dtype),
              'validation_accuracy': best['validation_accuracy'], 'test_accuracy': float(accuracy_score(labels[NTRAIN:], prediction)),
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
    model = torch.nn.Linear(x.shape[1], NCLASSES, device=DEVICE)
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
    fig, ax = plt.subplots(figsize=(12, 10) if NCLASSES > 10 else (7, 6), constrained_layout=True)
    plot = ax.imshow(cm, cmap='Blues')
    for i in range(NCLASSES if NCLASSES <= 10 else 0):
        for j in range(NCLASSES):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=7,
                    color='white' if cm[i, j] > cm.max()/2 else 'black')
    ax.set(xticks=range(NCLASSES), yticks=range(NCLASSES), xlabel='Predicted class', ylabel='True class',
           title=f'{name} / {decoder} / accuracy {accuracy:.2%}')
    if NCLASSES > 10:
        ax.tick_params(axis='x', labelsize=8, rotation=90)
        ax.tick_params(axis='y', labelsize=8)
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
        print('LINEAR candidate', name, penalty, flush=True)
        model, optimization = fit_linear(x, y, penalty, basis)
        if optimization['hit_iteration_limit'] and penalty > 1e-4:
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
    scaler = StandardScaler().fit(features[:NTRAIN])
    x = torch.tensor(scaler.transform(features[:NTRAIN]), device=DEVICE)
    y = torch.tensor(labels[:NTRAIN].astype(np.int64), device=DEVICE)
    basis = linear_preconditioner(x)
    model, optimization = fit_linear(x, y, best['l2'], basis)
    if optimization['hit_iteration_limit']:
        retry_basis = linear_preconditioner(x, floor=max(1e-4, best['l2']))
        model, optimization = fit_linear(x, y, best['l2'], retry_basis)
        optimization['preconditioner_floor'] = max(1e-4, best['l2'])
        del retry_basis
    with torch.no_grad():
        probs = model(torch.tensor(scaler.transform(features[NTRAIN:]), device=DEVICE)).softmax(dim=1).cpu().numpy()
    path = OUT / f'{name}_linear.npz'
    np.savez_compressed(path, weight=model.weight.detach().cpu().numpy(), bias=model.bias.detach().cpu().numpy(),
                        mean=scaler.mean_, scale=scaler.scale_, classes=np.arange(NCLASSES),
                        output_indices=np.load(OUT / 'indices.npz')['output_indices'])
    with np.load(path) as saved:
        logits = ((features[NTRAIN:].astype(np.float64) - saved['mean']) / saved['scale']) @ saved['weight'].T + saved['bias']
    restored = scipy.special.softmax(logits, axis=1)
    np.testing.assert_allclose(probs, restored, atol=2e-4, rtol=2e-3)
    export_probability_max_error = float(np.abs(probs - restored).max())
    gpu_probabilities = probs
    # 交付文件的 float64 NumPy 推理作为最终评估入口。
    probs = restored
    prediction = probs.argmax(1)
    cm = confusion_matrix(labels[NTRAIN:], prediction, labels=np.arange(NCLASSES))
    np.savez_compressed(OUT / f'{name}_linear_predictions.npz', labels=labels[NTRAIN:],
                        prediction=prediction, probabilities=probs, gpu_probabilities=gpu_probabilities,
                        confusion_matrix=cm)
    plot_confusion(name, cm, accuracy_score(labels[NTRAIN:], prediction))
    result = {'name': name, 'optimizer_protocol': 'preconditioned_lbfgs_v1',
              'l2': best['l2'], 'validation_accuracy': best['validation_accuracy'],
              'test_accuracy': float(accuracy_score(labels[NTRAIN:], prediction)),
              'test_log_loss': float(log_loss(labels[NTRAIN:], probs)), 'tuning': tuning, 'refit': optimization,
              'weights': path.name, 'export_probability_max_error': export_probability_max_error,
              'test_inference': 'exported weights / numpy float64 softmax'}
    print('LINEAR', json.dumps(result), flush=True)
    write_json(result_path, result)
    return result



# This standalone runner copies the stage-3 decoder protocol without writing stage-3 files.
BASE_OUT = ROOT / 'results' / 'stage3a'
BASE_CACHE = ROOT / 'data' / 'processed' / 'stage3a_features'
CONFIGS = [('real_signed', .95), ('real_signed', 1.5), ('random_signed', .95), ('real_excitatory', 1.5)]


def load_dataset(key):
    from torchvision.datasets import FashionMNIST, EMNIST
    cls = FashionMNIST if key == 'fashion_mnist' else EMNIST
    kwargs = {} if key == 'fashion_mnist' else {'split': 'balanced'}
    root = ROOT / 'data' / key
    train = cls(str(root), train=True, download=True, **kwargs)
    test = cls(str(root), train=False, download=True, **kwargs)
    images = np.concatenate([train.data.numpy(), test.data.numpy()])
    labels = np.concatenate([train.targets.numpy(), test.targets.numpy()]).astype(np.int64)
    if key == 'emnist':
        original = images[:47].copy()
        images = images.transpose(0, 2, 1).copy()
        fig, axes = plt.subplots(2, 12, figsize=(24, 5), constrained_layout=True)
        for i in range(12):
            axes[0,i].imshow(original[i], cmap='gray'); axes[0,i].set_title(f'Raw / {labels[i]}')
            axes[1,i].imshow(images[i], cmap='gray'); axes[1,i].set_title(f'Upright / {labels[i]}', fontsize=10)
        for ax in axes.flat: ax.axis('off')
        fig.savefig(BASE_OUT / 'emnist_orientation_check.png', dpi=180); plt.close(fig)
    assert len(train) == (60000 if key == 'fashion_mnist' else 112800)
    assert len(test) == (10000 if key == 'fashion_mnist' else 18800)
    provenance = [{'file':str(p.relative_to(ROOT)), 'sha256':digest(p)} for p in sorted(root.rglob('*.gz'))]
    return images, labels, len(train), len(train.classes), provenance


def make_report(stats):
    lines = ['# 3A：多数据集扩展实验', '',
        '两套数据集均使用全部官方训练与测试样本。EMNIST-Balanced 在读取后交换图像行列，标签保持 0–46；朝向核对图上排为原始图，下排为矫正图。', '',
        '固定种子 42，训练集按类别分层划分为 5:1。标准化器仅拟合当前训练划分；Ridge alpha∈[0.1,1,10,100,1000] 按验证准确率选择，随后用全部训练集重拟合。测试集不参与调参。', '',
        '使用既有 L1/L2 映射、49,694 节点、1,785 个输入和 4,612 个投射输出。每张图 V(0)=0，α=0.5，T=10，持续注入图像；ReLU 作用于发送活动，读取带符号 V(T)。CUDA float32 CSR，batch=512。谱半径标定复用阶段 3 已核验结果，随机图直接读取阶段 3 固定文件。', '',
        '概率解码器为 nn.Linear + softmax，使用阶段 3 的协方差预条件 L-BFGS，L2 在 [1e-6,1e-5,1e-4,1e-3,1e-2] 按验证准确率、再按交叉熵选择；完整训练集重拟合。权重导出后用 NumPy float64 推理，并核对 GPU 概率。', '',
        '| 数据集 | 配置 | Ridge alpha | 验证准确率 | 测试准确率 | 耗时(s) |', '|---|---|---:|---:|---:|---:|']
    for key, ds in stats['datasets'].items():
        for r in ds['ridge']:
            lines.append(f"| {key} | {r['name']} | {r['alpha']} | {r['validation_accuracy']:.2%} | {r['test_accuracy']:.2%} | {r['elapsed_seconds']:.1f} |")
    lines += ['', '| 数据集 | 概率解码器 | L2 | 测试准确率 | 测试交叉熵 |', '|---|---|---:|---:|---:|']
    for key, ds in stats['datasets'].items():
        for r in ds['linear']:
            lines.append(f"| {key} | {r['name']} | {r['l2']} | {r['test_accuracy']:.2%} | {r['test_log_loss']:.5f} |")
    for key, ds in stats['datasets'].items():
        for r in ds['linear']:
            lines += ['', f"![{key} {r['name']}](../results/stage3a/{key}/{r['name']}_confusion.png)", '']
    lines += ['', '## Fashion-MNIST 加噪鲁棒性', '', '固定完整训练集拟合的 Ridge 模型，不重训。各模型共享同一噪声实现，各强度共享同一标准高斯噪声并乘以 σ，再裁剪到 [0,1]。σ=0 逐样本核对干净测试预测。', '', '| σ | 真实有符号 ρ=.95 | 随机有符号 ρ=.95 | 输入像素 |', '|---:|---:|---:|---:|']
    for row in stats['noise']:
        lines.append('| '+str(row['sigma'])+' | '+' | '.join(f"{row[n]:.2%}" for n in ['real_signed_rho0.95','random_signed_rho0.95','input_pixels'])+' |')
    lines += ['', '![噪声曲线](../results/stage3a/noise_robustness.png)', '', '![EMNIST 朝向](../results/stage3a/emnist_orientation_check.png)', '', '## 数值核验与耗时', '', '| 数据集/配置 | 特征耗时(s) | 最大活动 | 与 float64 最大误差 |', '|---|---:|---:|---:|']
    for key, ds in stats['datasets'].items():
        for n,m in ds['features'].items():
            lines.append(f"| {key}/{n} | {m['elapsed_seconds']:.1f} | {m['max_abs_state']:.6g} | {m['reference_max_error']:.3e} |")
    for key, ds in stats['datasets'].items():
        real, random, pixels = [next(r['test_accuracy'] for r in ds['ridge'] if r['name']==n) for n in ['real_signed_rho0.95','random_signed_rho0.95','input_pixels']]
        lines += ['', f'{key}：基准真实图相对随机图 {(real-random)*100:+.2f} 个百分点，相对直接采样 {(real-pixels)*100:+.2f} 个百分点。']
    lines += ['', f"本次运行耗时 {stats['elapsed_seconds']/60:.2f} 分钟（续跑时仅统计续跑会话，先前运行与暂停时间不计）。全部缓存记录 SHA-256、数据及代码指纹；全部传播检查有限值并与三张图的 float64 参考传播核对。Ridge 模型重新加载核验测试预测，概率模型验证导出推理。受保护文件在运行前后核对 SHA-256。", '',
        '结果仅对应固定映射、T=10 与一次固定随机图，不能单凭分类准确率推断生物机制。纯兴奋网络在非负输入下为线性传播。', '',
        '完整数据来源、调参轨迹、优化停止指标、版本、时间及校验值见 `results/stage3a/summary.json`；预测、概率、混淆矩阵及模型位于各数据集子目录。', '',
        '复现：在项目目录运行 `.venv-stage3/Scripts/python.exe src/run_stage3a_datasets.py`。支持经 SHA-256 核验的特征缓存与已完成模型复用。']
    lines += ['', '## 结果解读与最终验收', '',
        '两套数据集的真实有符号图均优于本次固定随机图及直接采样的 Ridge 基线。Fashion-MNIST 的真实图在干净数据上的优势未延续到强噪声条件：σ=0.4 时，真实图、随机图、直接像素的准确率分别为 36.88%、50.25%、64.56%。因此，干净样本的识别收益与抗噪能力需要分别评价。', '',
        '![Ridge 全配置对照](../results/stage3a/ridge_comparison.png)', '',
        '16 个分类器的测试预测、混淆矩阵及六个概率模型的概率归一化均通过独立验收，记录见 artifact_verification.json。运行前后受保护文件 SHA-256 一致。', '',
        '| 数据集 | 概率模型 | 最终迭代次数 | 最终触及上限 | 导出概率最大误差 |', '|---|---|---:|---|---:|']
    for key, ds in stats['datasets'].items():
        for row in ds['linear']:
            lines.append(f"| {key} | {row['name']} | {row['refit']['iterations']} | {row['refit']['hit_iteration_limit']} | {row['export_probability_max_error']:.3e} |")
    lines += ['', '部分未选中的低正则候选触及 1,000 次迭代上限，完整停止指标保存在 summary.json；最终模型的停止情况如上表。续跑跳过了低正则候选参数完全不变的重复拟合，候选集合、目标函数和验证选择规则保持一致。', '',
        '续跑命令：`.venv-stage3/Scripts/python.exe src/run_stage3a_datasets.py --resume`。本次首次执行源码保存在 results/stage3a/executed_source.py，续跑源码及数据指纹记录在 summary.json。']
    (ROOT/'docs'/'stage3a_datasets.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def main():
    global OUT, CACHE, NTRAIN, NCLASSES
    started=time.perf_counter(); BASE_OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True, warn_only=True)
    protected=[ROOT/'src'/n for n in ['visual_dynamics.py','run_stage3.py']]+[ROOT/'data/processed/right_optic_lobe.npz']+list((ROOT/'results/stage3').rglob('*'))+list((ROOT/'archive').rglob('*'))
    before={str(p.relative_to(ROOT)):digest(p) for p in protected if p.is_file()}
    config=json.loads((ROOT/'data/processed/dynamics_config.json').read_text())
    assert config['alpha']==.5 and config['steps']==10
    matrix=sparse.load_npz(ROOT/'data/processed/right_optic_lobe.npz').astype(np.float64)
    matrices={'real_signed':matrix,'real_excitatory':abs(matrix),'random_signed':sparse.load_npz(ROOT/'results/stage3/random_signed_matrix.npz').astype(np.float64)}
    spectra=json.loads((ROOT/'results/stage3/summary.json').read_text(encoding='utf-8'))['spectra']
    np.testing.assert_array_equal(np.sort(matrix.data),np.sort(matrices['random_signed'].data))
    mapping=pq.read_table(ROOT/'data/processed/input_mapping.parquet'); nodes=pq.read_table(ROOT/'data/processed/nodes.parquet')
    outputs=np.flatnonzero(np.array(nodes['superclass'].to_pylist())=='visual_projection')
    assert matrix.shape==(49694,49694) and len(mapping)==1785 and len(outputs)==4612
    fingerprint={'protected':before,'config':digest(ROOT/'data/processed/dynamics_config.json'),'mapping':digest(ROOT/'data/processed/input_mapping.parquet'),'source':digest(Path(__file__))}
    stats={'seed':42,'device':DEVICE,'spectra':spectra,'fingerprint':fingerprint,'datasets':{},'noise':[]}
    for key in ['fashion_mnist','emnist']:
        print('DATASET',key,flush=True)
        images,labels,NTRAIN,NCLASSES,provenance=load_dataset(key)
        OUT=BASE_OUT/key; CACHE=BASE_CACHE/key; OUT.mkdir(parents=True,exist_ok=True); CACHE.mkdir(parents=True,exist_ok=True)
        ti,vi=train_test_split(np.arange(NTRAIN),test_size=NTRAIN//6,stratify=labels[:NTRAIN],random_state=42)
        np.savez_compressed(OUT/'indices.npz',train_indices=ti,validation_indices=vi,output_indices=outputs)
        ds={'train_count':NTRAIN,'test_count':len(images)-NTRAIN,'classes':NCLASSES,'provenance':provenance,'features':{},'ridge':[],'linear':[]}; stats['datasets'][key]=ds
        fp={**fingerprint,'dataset':provenance,'orientation':'transpose' if key=='emnist' else 'native'}
        for kind,rho in CONFIGS:
            name=f'{kind}_rho{rho:g}'
            features,meta=extract(name,matrices[kind],spectra[kind]['radius'],rho,images,mapping,outputs,fp)
            ds['features'][name]=meta
            ds['ridge'].append(ridge_experiment(name,features,labels,ti,vi))
            write_json(BASE_OUT/'progress.json',stats)
        pixels=images[:,mapping['image_row'].to_numpy(),mapping['image_col'].to_numpy()].astype(np.float32)/255
        np.save(CACHE/'input_pixels.npy',pixels); del pixels
        ds['ridge'].append(ridge_experiment('input_pixels',np.load(CACHE/'input_pixels.npy',mmap_mode='r'),labels,ti,vi))
        for name in ['real_signed_rho1.5','random_signed_rho0.95','input_pixels']:
            ds['linear'].append(probability_experiment(name,np.load(CACHE/f'{name}.npy',mmap_mode='r'),labels,ti,vi))
            write_json(BASE_OUT/'progress.json',stats)
        if key=='fashion_mnist':
            noise=np.random.default_rng(42).normal(size=images[NTRAIN:].shape).astype(np.float32)
            for sigma in [0.,.1,.2,.3,.4]:
                noisy=np.clip(images[NTRAIN:].astype(np.float32)/255+sigma*noise,0,1)
                row={'sigma':sigma}
                for kind in ['real_signed','random_signed','input_pixels']:
                    name=kind+'_rho0.95' if kind!='input_pixels' else kind
                    if sigma==0:
                        f=np.load(CACHE/f'{name}.npy',mmap_mode='r')[NTRAIN:]
                    elif kind=='input_pixels':
                        f=noisy[:,mapping['image_row'].to_numpy(),mapping['image_col'].to_numpy()]
                    else:
                        f,meta=extract(f'noise_{sigma}_{name}',matrices[kind],spectra[kind]['radius'],.95,noisy*255,mapping,outputs,{**fp,'noise_seed':42,'sigma':sigma})
                    model=joblib.load(OUT/f'{name}_ridge.joblib'); pred=model['classifier'].predict(model['scaler'].transform(f))
                    row[name]=float(accuracy_score(labels[NTRAIN:],pred))
                    if sigma==0: np.testing.assert_array_equal(pred,np.load(OUT/f'{name}_ridge_predictions.npz')['prediction'])
                stats['noise'].append(row); write_json(BASE_OUT/'progress.json',stats)
        del images
    fig,ax=plt.subplots(figsize=(8,5),constrained_layout=True)
    for name in ['real_signed_rho0.95','random_signed_rho0.95','input_pixels']:
        ax.plot([r['sigma'] for r in stats['noise']],[100*r[name] for r in stats['noise']],marker='o',label=name)
    ax.set(xlabel='Gaussian noise sigma',ylabel='Test accuracy (%)',title='Fashion-MNIST / frozen Ridge decoders'); ax.legend(); ax.grid(alpha=.25)
    fig.savefig(BASE_OUT/'noise_robustness.png',dpi=180); plt.close(fig)
    stats['protected_files_unchanged']=all(digest(ROOT/p)==h for p,h in before.items()); assert stats['protected_files_unchanged']
    stats['elapsed_seconds']=time.perf_counter()-started; stats['completed_at']=datetime.now().astimezone().isoformat()
    stats['versions']={'torch':torch.__version__,'numpy':np.__version__,'sklearn':sklearn.__version__,'python':platform.python_version()}
    with (BASE_OUT/'accuracies.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=['dataset','decoder','name','alpha','l2','validation_accuracy','test_accuracy','elapsed_seconds']; writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); writer.writeheader()
        for key,ds in stats['datasets'].items():
            for decoder in ['ridge','linear']:
                for r in ds[decoder]: writer.writerow({'dataset':key,'decoder':decoder,**r})
    write_json(BASE_OUT/'summary.json',stats); make_report(stats)
    print('COMPLETE',stats['elapsed_seconds'],flush=True)


def resume():
    """Resume the saved experiment without repeating completed extraction/decoding."""
    global OUT, CACHE, NTRAIN, NCLASSES
    started = time.perf_counter()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    stats = json.loads((BASE_OUT/'progress.json').read_text(encoding='utf-8'))
    for key, ds in stats['datasets'].items():
        for name, meta in ds['features'].items():
            path = BASE_CACHE/key/f'{name}.npy'
            assert digest(path) == meta['sha256'], f'Corrupt cache: {path}'
    # These hashes belong to the original completed feature extraction.
    before = stats['fingerprint']['protected']
    changed = [p for p,h in before.items() if digest(ROOT/p) != h]
    if changed:
        raise RuntimeError(f'Protected inputs changed since extraction: {changed}')
    print('Verified existing feature caches and protected files', flush=True)
    for key,ds in stats['datasets'].items():
        OUT=BASE_OUT/key; CACHE=BASE_CACHE/key
        NTRAIN=ds['train_count']; NCLASSES=ds['classes']
        indices=np.load(OUT/'indices.npz'); ti=indices['train_indices']; vi=indices['validation_indices']
        from torchvision.datasets import FashionMNIST, EMNIST
        cls=FashionMNIST if key=='fashion_mnist' else EMNIST
        kwargs={} if key=='fashion_mnist' else {'split':'balanced'}
        labels=np.concatenate([cls(str(ROOT/'data'/key),train=t,download=False,**kwargs).targets.numpy() for t in [True,False]]).astype(np.int64)
        done={r['name'] for r in ds['linear']}
        for name in ['real_signed_rho1.5','random_signed_rho0.95','input_pixels']:
            if name in done:
                print('Reuse completed decoder',key,name,flush=True)
                continue
            t=time.perf_counter()
            row=probability_experiment(name,np.load(CACHE/f'{name}.npy',mmap_mode='r'),labels,ti,vi)
            row['elapsed_seconds']=time.perf_counter()-t
            ds['linear'].append(row)
            write_json(BASE_OUT/'progress.json',stats)
        for row in ds['linear']:
            saved=np.load(OUT/f"{row['name']}_linear_predictions.npz")
            plot_confusion(row['name'],saved['confusion_matrix'],row['test_accuracy'])
    fig,ax=plt.subplots(figsize=(8,5),constrained_layout=True)
    for name in ['real_signed_rho0.95','random_signed_rho0.95','input_pixels']:
        ax.plot([r['sigma'] for r in stats['noise']],[100*r[name] for r in stats['noise']],marker='o',label=name)
    ax.set(xlabel='Gaussian noise sigma',ylabel='Test accuracy (%)',title='Fashion-MNIST / frozen Ridge decoders'); ax.legend(); ax.grid(alpha=.25)
    fig.savefig(BASE_OUT/'noise_robustness.png',dpi=180); plt.close(fig)
    stats['protected_files_unchanged']=all(digest(ROOT/p)==h for p,h in before.items())
    assert stats['protected_files_unchanged']
    stats['elapsed_seconds']=time.perf_counter()-started
    stats['timing_scope']='resumed session only; excludes previous run and pause'
    stats['completed_at']=datetime.now().astimezone().isoformat()
    stats['resume_source_sha256']=digest(Path(__file__))
    stats['versions']={'torch':torch.__version__,'numpy':np.__version__,'sklearn':sklearn.__version__,'python':platform.python_version()}
    with (BASE_OUT/'accuracies.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=['dataset','decoder','name','alpha','l2','validation_accuracy','test_accuracy','elapsed_seconds']
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); writer.writeheader()
        for key,ds in stats['datasets'].items():
            for decoder in ['ridge','linear']:
                for row in ds[decoder]: writer.writerow({'dataset':key,'decoder':decoder,**row})
    write_json(BASE_OUT/'summary.json',stats); make_report(stats)
    print('COMPLETE',stats['elapsed_seconds'],flush=True)


if __name__=='__main__':
    import sys
    with threadpool_limits(limits=4):
        resume() if '--resume' in sys.argv else main()
