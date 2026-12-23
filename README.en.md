# skill-ml-purged-cv

[简体中文](README.md)

审计任意金融特征、可训练时序模型或候选策略收益，并执行防泄漏的 Purged K-Fold、Embargo、CPCV、Causal Walk-Forward、PBO、DSR、Governed Holdout 与 Temporal Forward Evidence。用于检查未来函数、信息区间重叠、特征可用时间和血缘、Fold-Local 预处理、CPCV Path 稳健性、策略选择过拟合、预测是否在标签成熟前登记，以及在接受金融模型或策略前生成结构化验证证据。

## Usage

Read the [SKILL.md](SKILL.md) for the input schema, parameter choices, commands and expected outputs. Follow the examples in the [project guide](README.md) with data you are authorized to use. Verify timestamps, coverage, units and missing values before interpreting a result.

## Limitations

This community project supports research and education. Its results depend on data availability, assumptions and sample selection. Historical results cannot establish future returns. This is not investment advice.

## Distribution and maintenance

This distribution uses [GPL-3.0-only](LICENSE). The original [MIT](LICENSE-MIT) terms and attribution remain in effect for the upstream material. Third-party data and dependencies retain their own terms. The QuantSkills release is maintained by [abgyjaguo](https://github.com/abgyjaguo).

[Runtime instructions for Cursor, Claude Code, Codex, Hermes and OpenClaw](agents/portable-loader.md)
