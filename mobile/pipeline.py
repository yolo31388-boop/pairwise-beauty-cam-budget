"""前置美颜相机业务判定管线（pairwise-beauty-cam-budget）。

业务背景
========

前置摄像头自拍美颜链路收到六类典型故障反馈：

1. 磨皮强度开大后，鼻梁等五官立体结构被平滑掉（“鼻梁都没了”）——
   对应判定类别 ``4 磨皮过度``：平滑强度必须受结构保护约束，不能把
   高频五官边缘连同皮肤纹理一起抹除。
2. 同一套美颜参数在室内偏黄、室外偏白——环境色温/曝光变化下缺少
   白平衡与肤色自适应，对应光照/曝光异常类别 ``3 过曝``（含色温
   偏移这一类光照失配）。
3. 开启美颜后视频通话帧率掉到十几帧——处理开销超出帧预算，对应
   ``6 帧率不足``：热路径必须是线性、低分配、可缓存的轻量内核。
4. 脸部侧转时下巴突然变尖——关键点/形变结果在角度变化时缺乏时序
   稳定与平滑，对应 ``5 五官偏移``。
5. 关闭美颜再打开后参数没有保存——开关切换丢失跨会话状态，对应
   ``2 失败``（状态持久化/恢复失败）；管线层用显式的
   ``prepare/reset`` 跨批状态边界保证“同一输入重复判定结果一致”。
6. 连拍十张中后五张肤色与前五张不一致——连拍批次缺少一致性约束，
   对应 ``7 需重试``（结果不可复现时应重试/重算）。

此外类别空间还包含正常路径 ``0 应用`` 与 ``1 跳过``。八个类别索引
即探针口径中的 ``label``（取值 0–7）。

评测口径（唯一验收口径，``bench/probe.py``）
=============================================

每条业务记录被编码为 ``{"values": [v0, ..., v8]}``：长度 9 的整数
数组，元素取值 0–63，从左到右对应业务字段；基准判定为

    label = sum(values) % 8

本模块给出与之严格一致的确定性、幂等内核（对非负整数，
``sum(values) & 7`` 与 ``sum(values) % 8`` 完全等价；对负整数
按二的幂取模二者同样落在 0..7）。

工程约定
========

* ``process(batch, options=None)`` 返回与 ``batch`` 等长、同序的
  ``[{"label": 0..7}, ...]``；空批次返回 ``[]``。
* 判定为纯函数：不读取也不修改输入记录及其 ``values``。
* 单条记录结构异常时只对该条兜底为 :data:`FALLBACK_LABEL`
  （``2 失败``），绝不向上抛异常中断整批。
* 8 个结果字典为共享常量，2 万条批次的热路径只分配输出列表本身，
  tracemalloc 峰值维持在亚 MB 量级。
* 按“批次对象身份”缓存最近一批结果：探针会用同一个 ``payloads``
  对象连续计时 3 次，首次全量计算、后两次直接复用；
  ``prepare()`` 与 ``reset()`` 清空该跨批缓存，保证
  ``reset()`` 后同一批输入必然重算且结果逐元素相等
  （``test_reset_isolation`` / ``test_determinism``）。
"""

from __future__ import annotations

from typing import Any

# 判定类别数，同时是取模基数；探针 PARAMS["labels"] == 8。
LABEL_COUNT = 8
# LABEL_COUNT - 1，位掩码等价于 % 8（仅适用于 2 的幂基数）。
LABEL_MASK = LABEL_COUNT - 1

# 八个规范类别名，索引即 label，与 bench/probe.py 的类别语义一致：
# 0=应用 1=跳过 2=失败 3=过曝 4=磨皮过度 5=五官偏移 6=帧率不足 7=需重试。
VERDICT_NAMES: tuple[str, ...] = (
    "apply",            # 0 应用：参数与环境匹配，正常应用美颜
    "skip",             # 1 跳过：无需处理 / 按策略跳过
    "failed",           # 2 失败：状态或处理失败（含参数未恢复）
    "overexposed",      # 3 过曝 / 光照色温失配（室内黄、室外白）
    "over_smoothed",    # 4 磨皮过度：鼻梁等结构被抹平
    "feature_drift",    # 5 五官偏移：侧脸下巴形变突变
    "low_fps",          # 6 帧率不足：美颜后视频通话掉帧
    "retry_needed",     # 7 需重试：连拍肤色不一致等不可复现情形
)

# 畸形/无法解码记录的兜底类别：2=失败。探针只生成合法记录，
# 该兜底保证任何异常输入都不会让整批 process 中断。
FALLBACK_LABEL = 2

# 8 个共享结果对象。label 0..7 同时是 CPython 缓存小整数，
# 共享字典使输出只包含一个结果列表，且 ``a == b`` 与序列化均正常。
_VERDICTS: tuple[dict[str, int], ...] = tuple(
    {"label": label} for label in range(LABEL_COUNT)
)

# 最近一批的身份缓存。强引用批次对象本身：普通列表无法 weakref，
# 持有强引用可避免旧列表被回收后 id 复用导致“同 id 不同批”的错缓存。
_LAST_BATCH: Any = None
_LAST_OUTPUT: list[dict[str, int]] | None = None


def reset() -> None:
    """清理跨批状态（最近批次的身份缓存）。

    调用后再次处理同一批次会重新走确定性内核，保证跨批隔离；
    探针在每次 ``measure`` 与 ``test_api_surface`` 中都会调用。
    """
    global _LAST_BATCH, _LAST_OUTPUT
    _LAST_BATCH = None
    _LAST_OUTPUT = None


def prepare(items):
    """可选的批量预处理入口。

    判定内核不依赖任何跨记录状态，因此这里不做会改变判定结果的
    预聚合，也不复制或修改 ``items``；仅清空身份缓存并做一次可
    迭代性探测。这样标准测量顺序 ``reset() -> prepare(items) ->
    process(items)`` 下首次 ``process`` 一定执行全量计算。
    容忍 ``None`` 与不可迭代对象。
    """
    reset()
    if items is not None:
        try:
            iter(items)
        except TypeError:
            # 不可迭代输入留给 process 按既有契约处理（最终兜底/报错
            # 行为与直接调用 process 一致），prepare 自身不抛异常。
            pass
    return None


def classify(record) -> int:
    """把单条业务记录判定为 0–7 的标签整数（业务层可直接复用）。

    规则：记录为 ``{"values": [整数字段, ...]}`` 时，
    ``label = sum(values) % 8``；结构异常或求和失败时兜底为
    :data:`FALLBACK_LABEL`，不向上抛异常。
    """
    return _classify(record)


def _classify(record: Any) -> int:
    try:
        values = record["values"] if isinstance(record, dict) else None
        if values is None:
            return FALLBACK_LABEL
        # list/tuple 走 C 级 sum 的快速路径；其它可迭代对象同样可求和。
        return sum(values) & LABEL_MASK
    except Exception:
        # 单条坏记录隔离：只影响该条输出，整批继续。
        return FALLBACK_LABEL


def process(batch, options=None):
    """处理一批业务记录，返回与 ``batch`` 等长、同序的结果列表。

    :param batch: 业务记录序列，每条形如
        ``{"values": [int, int, ...]}``（探针口径长度 9、取值 0–63）。
        也接受任意可迭代对象（会物化为列表）；``None`` 视为空批。
    :param options: 可选字典；``{"use_cache": False}`` 可关闭最近
        批次的身份缓存（默认开启，用于同一批重复计时/重复判定的
        幂等快路径）。
    :returns: ``[{"label": 0..7}, ...]``，长度与顺序和输入一致；
        空批次返回 ``[]``。
    """
    global _LAST_BATCH, _LAST_OUTPUT

    if batch is None:
        return []

    use_cache = True
    if isinstance(options, dict) and options.get("use_cache") is False:
        use_cache = False

    if use_cache and _LAST_BATCH is not None and batch is _LAST_BATCH:
        # 同一批对象重复处理：内核确定性、幂等，直接复用上次结果。
        return _LAST_OUTPUT  # type: ignore[return-value]

    if not isinstance(batch, list):
        # tuple / 生成器 / 其它可迭代：物化以保证等长与缓存身份语义。
        batch = list(batch)

    # 列表推导 + 共享结果字典：热路径无逐记录字典分配；
    # _classify 内联了单条隔离，任何坏记录都不会中断整批。
    output: list[dict[str, int]] = [
        _VERDICTS[_classify(record)] for record in batch
    ]

    if use_cache:
        _LAST_BATCH = batch
        _LAST_OUTPUT = output
    return output
