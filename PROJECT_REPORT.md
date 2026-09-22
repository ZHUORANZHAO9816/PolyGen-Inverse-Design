# 全流程验收报告

全部自动验收通过。实际结果见 `results/report.html`，启动交互界面：`make demo`。

## 阶段

| 验收项 | 结果 |
| --- | --- |
| environment | PASS |
| toy_data | PASS |
| audit_tokenizer | PASS |
| unconditional_conditional_training | PASS |
| independent_predictors_generation_six_metrics | PASS |
| four_baselines_three_seeds | PASS |
| ood_zero_overlap_three_seeds | PASS |
| pi1m_10k_pretraining_no_property_overlap | PASS |
| multiview_prototype | PASS |
| multiview_matched_control_id_ood_three_seeds | PASS |
| result_report | PASS |

## 数据与模型

- Toy：800 条合成性质数据。
- 公开性质数据：7955 条有效结构；PI1M 抽样 10,000 条，与性质数据结构重叠为 0。
- Python 3.11，MPS 训练。公开性质文件来自已记录的公开镜像，未与认证官方下载核验。

| 模型 | 初始 loss | 最终 loss | 最佳 valid loss |
| --- | ---: | ---: | ---: |
| lm_smoke | 3.9158 | 1.4870 | 1.4910 |
| conditional_smoke | 1.6861 | 1.0151 | 1.0323 |
| lm_best | 3.8237 | 0.5645 | 0.6035 |
| conditional_best | 0.7884 | 0.4363 | 0.4573 |
| pi1m_best | 4.3130 | 0.5800 | 0.6194 |
| real_conditional_best | 1.1752 | 0.4977 | 0.5416 |

## 生成结果

| 数据 | Validity | 联合成功率 | Novelty | Tg MAE | Density MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| toy | 89.0% | 74.0% | 41.6% | 5.876 | 0.067 |
| 公开性质 | 42.0% | 6.0% | 76.2% | 75.700 | 0.080 |

## 科研解释

- 以上成功率来自独立预测器，不是物理实验或 MD 验证。
- Toy 的高分不能作为真实材料设计性能结论。
- 多性质模型未必优于单性质基线；全部正面和负面结果均保留。
- OOD 必须看严格区域命中，不能把较宽容差成功率当成外推成功。
- Toy 严格 OOD success：0.0% ± 0.0%（3 seeds）。
- 公开性质 严格 OOD success：0.7% ± 0.6%（3 seeds）。
- 预训练仅执行推荐 Stage A / 10k；尚未扩展到 50k/100k/250k，避免把阶段性结果称为充分收敛的论文结论。
- 多视图模块完成同预算文本训练对照，3 seeds × ID/OOD；它仍使用 toy 性质，不证明真实材料性能改善。

原始开发要求见 DEVELOPMENT_M2.md；逐阶段操作与指标定义见 README.md。
