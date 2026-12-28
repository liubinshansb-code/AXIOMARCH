# 第三方组件与数据

|材料|来源与处理|许可|
|---|---|---|
|mmverify.py|Raph Levien、David A. Wheeler 和贡献者的 [Metamath 验证器](https://github.com/david-a-wheeler/mmverify.py)。随项目提供本地版本，文件头调整了许可证相对路径。|[MIT 原文](third_party/mmverify.LICENSE)|
|data/train.mm|Norman Megill 及贡献者维护的 [set.mm](https://github.com/metamath/set.mm/blob/develop/set.mm) 历史前缀。原始快照提交号未留存。|上游文件头列明 [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)。|
|data/ 其他材料|在本项目历史实验中生成的特征差、轨迹、策略、方法、引理和开发题索引。其所含数学数据库材料保留原来源。|上游材料按其原有条款处理。|

[NumPy](https://numpy.org/) 是核心依赖，[PyTorch](https://pytorch.org/) 仅用于可选门控实验。它们由使用者安装，仓库不打包依赖二进制文件。[Ollama](https://ollama.com/) 与 Qwen3 是可选的本地查询分类服务，仓库不分发模型权重。

参考研究的链接、采用的方法及差异见 [关系迁移](tools/transfer/README.md) 和 [自主分组](tools/transfer/discover/README.md)。文献引用不代表本项目为相关论文的官方实现。
