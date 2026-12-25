"""Portable copy of the six operational workstation gates used by ChronoSpec. Scientific assertions remain in callers."""
import os, sys, time, functools
GATE_FILE = ".gate_passed"
GATE_TTL = 1800

def gate(script_path=None, required_checks=None):
    """
    主入口: 验证 gate 标记存在且未过期
    如果提供了 required_checks, 也一并验证
    """
    gate_file = os.path.join(os.path.dirname(os.path.abspath(script_path or ".")), GATE_FILE)

    if not os.path.exists(gate_file):
        print(f"❌ GATE BLOCKED: {GATE_FILE} 不存在")
        print(f"   先运行 preflight 脚本: python preflight_check.py --task <任务名>")
        sys.exit(1)

    age = time.time() - os.path.getmtime(gate_file)
    if age > GATE_TTL:
        print(f"❌ GATE EXPIRED: 标记已过期 ({age/60:.0f} 分钟前)")
        print(f"   重新运行 preflight")
        sys.exit(1)

    # 额外检查
    if required_checks:
        for name, fn in required_checks.items():
            if not fn():
                print(f"❌ GATE CHECK FAILED: {name}")
                sys.exit(1)

    print(f"✅ GATE PASSED ({age/60:.0f}分钟前验证)")

def pass_gate(directory="."):
    """preflight 脚本调用: 写入标记"""
    with open(os.path.join(directory, GATE_FILE), "w") as f:
        f.write(str(time.time()))
    print(f"✅ Gate passed: {GATE_FILE} 已写入")

def gpu_gate():
    """GPU 专用检查: 不在 GPU 上就立刻退出"""
    import torch
    if not torch.cuda.is_available():
        print("❌ GPU GATE: torch.cuda.is_available() = False")
        print("   如果任务需要 GPU, 检查:")
        print("   - Kaggle: kernel-metadata.json 是否有 machine_shape 字段")
        print("   - 本地: nvidia-smi 检查驱动")
        sys.exit(1)
    print(f"✅ GPU GATE: {torch.cuda.get_device_name(0)}")

def canary_gate(fn, description="canary", min_output_size=1):
    """Canary 专用: 跑一个最小单元, 验证输出"""
    try:
        result = fn()
        if result is None or (hasattr(result, '__len__') and len(result) < min_output_size):
            print(f"❌ CANARY GATE: {description} 输出为空或过小")
            sys.exit(1)
        print(f"✅ CANARY GATE: {description} 通过")
        return result
    except Exception as e:
        print(f"❌ CANARY GATE: {description} 异常: {e}")
        sys.exit(1)

def retry_limit(max_retries=2):
    """装饰器: 限制重试次数, 超限强制退出"""
    def decorator(fn):
        counter = {'n': 0}
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            counter['n'] += 1
            if counter['n'] > max_retries:
                print(f"❌ RETRY LIMIT: {fn.__name__} 已重试 {counter['n']-1} 次 (上限 {max_retries})")
                print("   → 停止重试, 换策略: 搜索已知Issue / 换方法 / 问PI")
                sys.exit(1)
            return fn(*args, **kwargs)
        return wrapper
    return decorator

def time_estimate_gate(sample_fn, total_units, threshold_min=60, device="auto", unit_name="unit"):
    """
    费米估算门禁: 跑 1 单位实测时间 → 估算总量 → 超阈值报警或阻止

    参数:
        sample_fn:      可调用对象, 执行 1 个工作单元 (如: 1 个 batch 的前向推理)
        total_units:    总工作单元数 (如: 200 批 × 19 KO = 3800)
        threshold_min:  估算总时间超过此分钟数 → 阻止 (默认 60 分钟)
        device:         "auto" 自动检测 / "cpu" / "cuda"
        unit_name:      单位名 (用于日志, 如 "batch", "样本", "KO")

    返回:
        通过 → 不返回 (继续执行)
        超时 → 打印警告并 sys.exit(1)
    """
    import time as _time

    # 设备检测
    if device == "auto":
        try:
            import torch
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        except:
            dev = "cpu"
    else:
        dev = device

    # 跑 1 单位, 实测时间
    t0 = _time.perf_counter()
    sample_fn()
    t_per_unit = _time.perf_counter() - t0

    # 估算总量
    total_sec = t_per_unit * total_units
    total_min = total_sec / 60
    total_hr = total_min / 60

    # 判断
    print(f"⏱️  费米估算 ({dev}):")
    print(f"   1 {unit_name} = {t_per_unit:.2f}s (实测)")
    print(f"   {total_units:,} {unit_name}s × {t_per_unit:.2f}s = {total_min:.0f} 分钟 ({total_hr:.1f} 小时)")

    if total_min > threshold_min:
        print(f"❌ TIME GATE BLOCKED: 预计 {total_hr:.1f} 小时 > 阈值 {threshold_min} 分钟")
        if dev == "cpu":
            print(f"   💡 当前在 CPU 上. 这个工作量的合理选择:")
            print(f"      - Kaggle T4 GPU (kaggle kernels push, machine_shape=NvidiaTeslaT4)")
            print(f"      - 或减少 total_units / 降低模型复杂度")
        sys.exit(1)

    print(f"✅ TIME GATE PASSED: {total_min:.0f} 分钟 < {threshold_min} 分钟阈值")
    return total_min
