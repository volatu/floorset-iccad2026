"""打包器等价性模糊测试：向量化 _bl_place / _bl_place_guided vs git HEAD 纯 Python 版。

从 HEAD 提取旧实现（ast 抽取函数体，避免整模块导入副作用），与当前实现
在随机输入上逐位比对输出字典。任何不等 → 非零退出。

用法（仓库根）：.venv/bin/python experiments/packer_equiv.py [--trials 200]
"""
import argparse
import ast
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "iccad2026contest"))

import my_optimizer as v1          # noqa: E402  当前（向量化）实现
import my_optimizer_v2 as v2       # noqa: E402


def extract_func(path_in_repo: str, func_name: str, class_name=None):
    """从 git HEAD 的源文件抽取单个函数源码并返回可调用对象。"""
    src = subprocess.run(
        ["git", "show", f"HEAD:{path_in_repo}"],
        capture_output=True, text=True, cwd=REPO, check=True).stdout
    tree = ast.parse(src)
    target = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and node.name == func_name:
            if class_name is None or any(
                    isinstance(p, ast.Name) and p.id == class_name
                    for p in getattr(node, "decorator_list", [])):
                # 限定类内方法：直接检查父链不可行，用行号粗筛
                pass
            target = node
            if class_name is None:
                break
    if target is None:
        raise RuntimeError(f"HEAD 中未找到函数 {func_name}")
    seg = ast.get_source_segment(src, target)
    ns = {"np": np, "math": __import__("math")}
    exec(seg, ns)  # noqa: S102
    return ns[func_name]


def extract_method(path_in_repo: str, class_name: str, method_name: str):
    """从 git HEAD 抽取类内的 @staticmethod 方法。"""
    src = subprocess.run(
        ["git", "show", f"HEAD:{path_in_repo}"],
        capture_output=True, text=True, cwd=REPO, check=True).stdout
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    seg = ast.get_source_segment(src, item)
                    ns = {"np": np, "math": __import__("math")}
                    exec(seg, ns)  # noqa: S102
                    return ns[method_name]
    raise RuntimeError(f"HEAD 中未找到 {class_name}.{method_name}")


def rand_case(rng, n, n_fixed):
    """生成一个随机打包实例。"""
    w = rng.uniform(1.0, 12.0, n)
    h = rng.uniform(1.0, 12.0, n)
    fixed = [(rng.uniform(-5, 20), rng.uniform(-5, 20), float(w[i]), float(h[i]))
             for i in range(n_fixed)]
    tx = rng.uniform(-10, 30, n)
    ty = rng.uniform(-10, 30, n)
    order = list(rng.permutation(n))
    return order, w, h, fixed, tx, ty


def close(a, b, tol=0.0):
    fa = np.asarray(a, dtype=float)
    fb = np.asarray(b, dtype=float)
    return fa.shape == fb.shape and bool(np.all(np.abs(fa - fb) <= tol))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=200)
    args = ap.parse_args()

    old_bl = extract_func("iccad2026contest/my_optimizer.py", "_bl_place")
    old_guided = extract_method("iccad2026contest/my_optimizer_v2.py",
                                "MyOptimizer", "_bl_place_guided")

    rng = np.random.default_rng(20261028)
    bad = 0
    for t in range(args.trials):
        n = int(rng.integers(1, 40))
        nf = int(rng.integers(0, min(5, n) + 1))
        order, w, h, fixed, tx, ty = rand_case(rng, n, nf)
        W = float(rng.uniform(10, 60))

        # ---- v1._bl_place：W=None 与 W=值 两种模式 ----
        for Wv in (None, W):
            a = old_bl(order, w, h, fixed, tx, ty, Wv)
            b = v1._bl_place(order, w, h, fixed, tx, ty, Wv)
            for key in a:
                if not close(a[key], b[key]):
                    print(f"[trial {t}] _bl_place W={Wv} 块 {key}: "
                          f"{a[key]} != {b[key]}")
                    bad += 1

        # ---- v2._bl_place_guided：多种 lam ----
        for lam in (0.0, 0.3, 1.0):
            a = old_guided(order, w, h, fixed, tx, ty, W, lam)
            b = v2.MyOptimizer._bl_place_guided(order, w, h, fixed, tx, ty, W, lam)
            for key in a:
                if not close(a[key], b[key]):
                    print(f"[trial {t}] guided lam={lam} 块 {key}: "
                          f"{a[key]} != {b[key]}")
                    bad += 1

    print(f"共 {args.trials} 轮模糊比对，不一致 {bad} 处")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
