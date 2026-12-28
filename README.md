# AXIOMARCH

> Beyond Transformers, Back to Human

**由刘斌山（华南理工大学百步梯创新学院大一学生）独立研制开发。**

AXIOMARCH 是一个数学推理研究系统。它研究两个问题：神经元能否从不同问题中发现可复用的数学关系？学到的排序策略能否帮助形式化求解器在有限步数内找到更多证明？

Developed independently by **刘斌山**, a first-year student at 百步梯创新学院, South China University of Technology. A research system for verified Metamath proof search, local neural learning, and discovery of reusable Boolean relations. [English guide](docs/EN.md)

[快速开始](#快速开始) · [研究结果](#研究结果) · [架构与边界](docs/ARCHITECTURE.md) · [实验复现](docs/RESEARCH.md) · [作者与来源](AUTHORS.md)

## 研究方向与索引

**形式化数学 · 自动定理证明 · 神经符号推理 · 跨环境泛化**

AXIOMARCH combines Metamath automated theorem proving, neural proof search, local plasticity and Boolean function decomposition. The Python and NumPy core runs on CPU without a Transformer or LLM. Optional Qwen integration only classifies replay queries.

[AI 阅读入口](llms.txt) · [引用信息](CITATION.cff) · [复现实验](docs/RESEARCH.md) · [English overview](docs/EN.md)

## 快速开始

在仓库根目录执行。建议使用 Python 3.11 或更高版本。核心只依赖 NumPy，可在 CPU 上运行。无需 API 密钥、云服务或大语言模型。

~~~sh
python -m venv .venv
~~~

Windows PowerShell 使用以下命令激活环境。

~~~powershell
.\.venv\Scripts\Activate.ps1
~~~

Linux 和 macOS 使用以下命令。

~~~sh
source .venv/bin/activate
~~~

安装依赖并运行第一个实验。

~~~sh
python -m pip install -r requirements.txt
python mathai.py discover examples/relations.json
~~~

示例把 5 列匿名输入和两个环境的输出交给模型。预期返回 consistent，选中第 0 和第 3 列。完整编码和权重保存在命令打印的 result.json 中。可以修改 [示例数据](examples/relations.json) 测试自己的关系表。

### 训练和求解

~~~sh
python mathai.py demo
python mathai.py solve --label simp11 --model local
python mathai.py inspect "比较 simp11"
~~~

第一条命令训练三个种子并回放 16 道开发题。第二条让局部学习网络参与搜索，成功时独立调用 mmverify 复核证明。第三条查看实际搜索分叉。在 Windows 上也可运行 [start.cmd](start.cmd)。

|想做什么|命令|
|---|---|
|提交按空格分词的 Metamath 命题|执行下方 solve 示例|
|只训练，不评测|python mathai.py train|
|重放最近一次训练|python mathai.py replay|
|完整开发评测|python mathai.py demo --full|
|测试同批候选排序|python mathai.py compare siblings --full|
|重做跨环境分组与迁移|python mathai.py transfer|
|检查模型与数据|python -m unittest -v|
|查看全部子命令|python mathai.py --help|

~~~sh
python mathai.py solve --statement "|- ( ph -> ph )"
~~~

直接输入命题使用所附完整前置库，可能命中已有结论。用 --label 测试开发题时按历史截断。verified 表示证明已通过验证；unknown 表示搜索未找到证明，不能据此判定命题为假。

## 研究结果

|实验|基线|结果|如何理解|
|---|---:|---:|---|
|260 道开发题，每题 12 次展开|007M 通过 147 题|同批比较通过 149、148、150 题|三个种子均无基线回退，冻结网络同样有提升|
|100 个新生成的四输入布尔函数|单环境恢复 64 个|三环境恢复 100 个|给定完整真值表和相同变量语义，使用符号搜索与神经拟合|
|纯神经门控分组|五类规则、五个种子|0/25 次完整选对|仅凭预测目标不足以可靠确定分组|

[排序逐题记录](reports/排序分歧.csv) · [跨环境复测](tools/transfer/discover/replication.csv) · [失败与修正记录](tools/transfer/discover/README.md)

证明搜索与自主分组是两条独立研究线。分组实验尚未验证能提升 Metamath 证明能力。费马小定理的历史无提示测试在两种前置库下均用完 180 次展开，未找到证明。仓库不包含该题的测试记录和解题提示。

## 权利说明

原创部分保留全部权利，当前没有授予开源许可证。第三方验证器和数据遵循各自的授权。详见 [LICENSE](LICENSE) 和 [第三方声明](THIRD_PARTY.md)。
