"""复眼最近邻采样和固定权重同步传播。矩阵约定为 M[post, pre]。"""

import numpy as np
import pyarrow as pa


def build_input_mapping(nodes):
    """采用轴坐标的 60 度基向量，居中等比放入 28×28 像素中心范围。"""
    indices = nodes['node_index'].to_numpy()
    if not np.array_equal(indices, np.arange(len(nodes))):
        raise ValueError('节点必须按连续 node_index 排序')
    types = np.asarray(nodes['type'].to_pylist())
    q = nodes['assignedOlHex1'].to_numpy()
    r = nodes['assignedOlHex2'].to_numpy()
    selected = np.isin(types, ['L1', 'L2']) & np.isfinite(q) & np.isfinite(r)
    if not selected.any():
        raise ValueError('没有坐标完整的 L1/L2')
    q, r = q[selected], r[selected]
    # x 右向，y 下向。此处是明确的建模朝向约定。
    x, y = q - 0.5 * r, np.sqrt(3) * 0.5 * r
    scale = 27.0 / max(np.ptp(x), np.ptp(y))
    pixel_x = (x - (x.min() + x.max()) / 2) * scale + 13.5
    pixel_y = (y - (y.min() + y.max()) / 2) * scale + 13.5
    cols = np.clip(np.floor(pixel_x + 0.5), 0, 27).astype(np.int64)
    rows = np.clip(np.floor(pixel_y + 0.5), 0, 27).astype(np.int64)
    return pa.table({
        'node_index': indices[selected], 'bodyId': nodes['bodyId'].to_numpy()[selected],
        'type': types[selected], 'hex1': q, 'hex2': r, 'x': x, 'y': y,
        'pixel_x': pixel_x, 'pixel_y': pixel_y, 'image_row': rows, 'image_col': cols,
    })


def map_images(images, mapping, node_count):
    """输入为 (batch, 28, 28) 的 [0,1] 灰度数组，输出 (node, batch)。"""
    images = np.asarray(images, dtype=np.float64)
    if images.ndim != 3 or images.shape[1:] != (28, 28):
        raise ValueError('图像形状须为 (batch, 28, 28)')
    if not np.isfinite(images).all() or np.any((images < 0) | (images > 1)):
        raise ValueError('灰度值须为有限的 [0,1] 数值')
    current = np.zeros((node_count, len(images)), dtype=np.float64)
    current[mapping['node_index'].to_numpy()] = images[
        :, mapping['image_row'].to_numpy(), mapping['image_col'].to_numpy()
    ].T
    return current


def estimate_spectral_radius(matrix, seed=42, tolerance=1e-8, max_iterations=2000):
    """分块幂迭代，Rayleigh–Ritz 提取复共轭主特征对，保存真实相对残差。"""
    if matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < 6:
        raise ValueError('谱估计需要至少 6 阶方阵')
    rng = np.random.default_rng(seed)
    basis, _ = np.linalg.qr(rng.normal(size=(matrix.shape[0], 6)))
    history = []
    previous = None
    for iteration in range(1, max_iterations + 1):
        basis, _ = np.linalg.qr(matrix @ basis)
        if iteration % 10:
            continue
        product = matrix @ basis
        values, vectors = np.linalg.eig(basis.T @ product)
        leading = np.argmax(np.abs(values))
        value = values[leading]
        vector = vectors[:, leading]
        residual = np.linalg.norm(product @ vector - value * (basis @ vector))
        residual /= abs(value) * np.linalg.norm(basis @ vector)
        radius = float(abs(value))
        history.append({'iteration': iteration, 'radius': radius, 'relative_residual': float(residual)})
        change = abs(radius - previous) / radius if previous is not None else np.inf
        if residual < tolerance and change < tolerance:
            return radius, {
                'method': '6-vector block power iteration with Rayleigh-Ritz extraction',
                'seed': seed, 'iterations': iteration, 'tolerance': tolerance,
                'dominant_eigenvalue_real': float(value.real),
                'dominant_eigenvalue_imag': float(value.imag),
                'relative_residual': float(residual), 'history': history,
            }
        previous = radius
    raise RuntimeError(f'分块幂迭代未收敛，最后记录 {history[-1]}')


def propagate(matrix, current, gain, alpha=0.5, steps=10):
    """每次调用从全零开始，返回含 t=0 的 (time, node, batch) 状态。"""
    current = np.asarray(current, dtype=np.float64)
    if current.ndim != 2 or current.shape[0] != matrix.shape[0]:
        raise ValueError('输入电流形状须为 (node, batch)')
    if not np.isfinite(current).all() or not np.isfinite(gain) or gain < 0:
        raise ValueError('电流和增益须为有限值，增益须非负')
    if not 0 < alpha <= 1 or not isinstance(steps, int) or steps < 0:
        raise ValueError('alpha 须属于 (0,1]，steps 须为非负整数')
    states = np.zeros((steps + 1, *current.shape), dtype=np.float64)
    for step in range(steps):
        previous = states[step]
        states[step + 1] = (1 - alpha) * previous + alpha * (
            gain * (matrix @ np.maximum(previous, 0)) + current
        )
        if not np.isfinite(states[step + 1]).all():
            raise FloatingPointError(f't={step + 1} 出现非有限状态')
    return states
