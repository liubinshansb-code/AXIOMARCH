# 实验复现与结果解读

## 从干净仓库开始

~~~sh
python -m pip install -r requirements.txt
python -m unittest -v
python tools/transfer/validate.py
python tools/transfer/discover/validate.py
python mathai.py demo --full
python mathai.py compare residual --full
python mathai.py compare siblings --full
python mathai.py transfer
~~~

demo 默认按样本频次训练。完整模式对同一组 260 道题运行 007M、固定基础分和三个种子各三种网络。compare 使用同一训练目录和相同规模的完整回放作参考，检查两个非神经对照未发生偏移。只跑 16 题时同时省略 demo 和 compare 的 --full。

各次训练创建 runs/编号。检查点、分组和训练曲线在该目录；audit 子目录存放实际展开、评分和证明。完整轨迹约 100 MB。每次重跑保留历史输出。训练与评测间改动根目录源码或输入会触发校验失败，请重新训练。历史数组仅保留 19 维差向量，无法恢复所有母题来源。验证按正反差向量分组，不能代替定理族隔离。完整开发集反复用于调试。

|设置|局部学习通过|冻结通过|MLP 通过|
|---|---|---|---|
|原始排序|145 / 146 / 145|146 / 153 / 147|145 / 147 / 149|
|小幅调整|149 / 149 / 148|148 / 151 / 148|149 / 149 / 148|
|同批比较|149 / 148 / 150|149 / 148 / 149|150 / 149 / 149|

按 714、715、716 排列。007M 通过 147 题。相同展开预算不保证相同运行时间。更多结果见 [排序实验](../reports/排序实验.md)。低学习率对照使用 python system.py run --recipe frequency --config tools/low_rate.json --full。

## 合成迁移研究

- [关系编码](../tools/transfer/README.md) 从已指定的两条边出发。可在 tools/transfer 下顺序执行 run.py、challenge.py、factor.py、reuse.py、validate.py。
- [自主分组](../tools/transfer/discover/README.md) 使用匿名列。python mathai.py transfer 复现最终多环境试验。完整研究还包含失败对照，需额外安装适配本机的 PyTorch。在 tools/transfer/discover 下顺序执行 train.py、gate.py、evaluate.py、stress.py、fresh.py、multi.py、validate.py。
- 以上研究脚本覆盖对应目录内同名的合成实验 CSV 和权重。旧结果随 Git 保存。只想看结果时使用 python mathai.py inspect 自主分组。附带的多环境模型来自合成题，不能直接加载成证明排序器。

原理、论文、消融、失败样例均在两份实验说明内。作者未声称在公开竞赛、全量 set.mm 或数学通用能力上达到特定水平。
