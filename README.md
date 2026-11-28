# pairwise-holo-foil-diffraction

## 领域

游戏、图形与多媒体

## 主题

全息烫印箔衍射光栅与视角虹彩

## 说明

连续光谱积分、光栅周期保 mip、切线手性统一。

初始状态下 `graphics/holofoil.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
