"""Verify completed phase artifacts, then write a factual acceptance report."""
from pathlib import Path
import numpy as np
import pandas as pd

from polygen.common import PROPERTIES, read_json, write_json
from polygen.chemistry.features import canonical
from polygen.data.processing import read_frame
from polygen.data.tokenizer import PolymerTokenizer
from polygen.data.ood import check_ood


def main():
    gates = {}
    env = read_json("artifacts/environment.json")
    assert env["tensor_finite"] and (env["mps_available"] or env["cpu_reason"])
    gates["environment"] = "PASS"
    toy = read_frame("data/toy/toy_polymers.csv", True)
    assert len(toy) >= 500 and len(toy.columns) == 6
    assert toy.smiles.map(canonical).notna().all()
    gates["toy_data"] = "PASS"
    assert read_json("results/tables/toy_audit.json")["invalid"] == 0
    assert Path("results/tables/property_coverage.csv").exists()
    tok = PolymerTokenizer.load("artifacts/tokenizer.json")
    assert all(tok.decode(tok.encode(s)) == s for s in read_frame("data/toy/train.csv").smiles)
    gates["audit_tokenizer"] = "PASS"
    training = {}
    for name in ["lm_smoke", "conditional_smoke", "lm_best", "conditional_best", "pi1m_best", "real_conditional_best"]:
        r = read_json(f"results/experiments/{name}/training.json")
        assert r["passed"] and r["final_loss"] < r["initial_loss"]
        assert np.isfinite(r["final_valid_loss"]) and Path(r["checkpoint"]).exists()
        training[name] = r
    gates["unconditional_conditional_training"] = "PASS"
    for prefix in ["", "real_"]:
        eligible = read_json(f"checkpoints/{prefix}property_predictors/manifest.json")["eligible_properties"]
        assert len(eligible) >= 2
        pred = pd.read_csv(f"results/tables/{prefix}property_prediction.csv")
        scores = pred.loc[pred.split == "valid"].set_index("property").R2.reindex(eligible)
        assert np.isfinite(scores).all() and (scores > 0).all()
        gen_path = "real_001" if prefix else "run_001"
        frame = pd.read_csv(f"results/generations/{gen_path}.csv")
        metrics = read_json(f"results/generations/{gen_path}.metadata.json")["metrics"]
        assert len(frame) == 100 and metrics["samples"] == 100
        assert abs(frame.valid.mean()-metrics["Validity"]) < 1e-9
        assert {"Validity", "Uniqueness", "Novelty", "Property_MAE", "Success_Rate", "Diversity"} <= metrics.keys()
        raw = pd.read_csv(f"results/experiments/{prefix}baselines/all_runs.csv")
        assert set(raw.seed) == {42, 123, 2026} and len(raw) == 36
        assert raw.groupby(["baseline", "seed"]).size().eq(3).all()
        check_ood(f"data/processed/{prefix}ood")
        ood = pd.read_csv(f"results/experiments/{prefix}ood/metrics.csv")
        assert set(ood.seed) == {42, 123, 2026}
        assert ood.OOD_success_rate.between(0, 1).all()
    gates["independent_predictors_generation_six_metrics"] = "PASS"
    gates["four_baselines_three_seeds"] = "PASS"
    gates["ood_zero_overlap_three_seeds"] = "PASS"
    real = read_frame("data/processed/real/properties.csv")
    prior = read_frame("data/processed/pi1m/pi1m.csv")
    assert len(prior) == 10000
    assert not set(real.smiles.map(canonical)) & set(prior.smiles.map(canonical))
    gates["pi1m_10k_pretraining_no_property_overlap"] = "PASS"
    assert read_json("results/experiments/multiview/training.json")["passed"]
    gates["multiview_prototype"] = "PASS"
    mv = pd.read_csv("results/experiments/multiview_comparison/metrics.csv")
    assert len(mv) == 12 and set(mv.seed) == {42, 123, 2026}
    assert mv.groupby(["domain", "method"]).size().eq(3).all()
    gates["multiview_matched_control_id_ood_three_seeds"] = "PASS"
    assert Path("results/report.html").exists()
    gates["result_report"] = "PASS"
    write_json("artifacts/acceptance.json", {"gates": gates, "passed": True,
        "scope": "MVP + public-data Stage A/10k + 3-seed baselines/OOD + V2 representation prototype",
        "not_claimed": "Physical validation, improved OOD generalization, or converged large-scale research results"})
    lines = ["# 全流程验收报告", "", "全部自动验收通过。实际结果见 `results/report.html`，启动交互界面：`make demo`。", "",
             "## 阶段", "", "| 验收项 | 结果 |", "| --- | --- |"]
    lines += [f"| {name} | {value} |" for name, value in gates.items()]
    lines += ["", "## 数据与模型", "", f"- Toy：{len(toy)} 条合成性质数据。", f"- 公开性质数据：{len(real)} 条有效结构；PI1M 抽样 10,000 条，与性质数据结构重叠为 0。", "- Python 3.11，MPS 训练。公开性质文件来自已记录的公开镜像，未与认证官方下载核验。", "", "| 模型 | 初始 loss | 最终 loss | 最佳 valid loss |", "| --- | ---: | ---: | ---: |"]
    lines += [f"| {n} | {r['initial_loss']:.4f} | {r['final_loss']:.4f} | {r['best_valid_loss']:.4f} |" for n, r in training.items()]
    lines += ["", "## 生成结果", "", "| 数据 | Validity | 联合成功率 | Novelty | Tg MAE | Density MAE |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for kind, run in [("toy", "run_001"), ("公开性质", "real_001")]:
        m = read_json(f"results/generations/{run}.metadata.json")["metrics"]
        lines.append(f"| {kind} | {m['Validity']:.1%} | {m['Success_Rate']:.1%} | {m['Novelty']:.1%} | {m['MAE_Tg']:.3f} | {m['MAE_Density']:.3f} |")
    lines += ["", "## 科研解释", "", "- 以上成功率来自独立预测器，不是物理实验或 MD 验证。", "- Toy 的高分不能作为真实材料设计性能结论。", "- 多性质模型未必优于单性质基线；全部正面和负面结果均保留。", "- OOD 必须看严格区域命中，不能把较宽容差成功率当成外推成功。"]
    for prefix, name in [("", "Toy"), ("real_", "公开性质")]:
        ood = pd.read_csv(f"results/experiments/{prefix}ood/metrics.csv")
        lines.append(f"- {name} 严格 OOD success：{ood.OOD_success_rate.mean():.1%} ± {ood.OOD_success_rate.std():.1%}（3 seeds）。")
    lines += ["- 本报告覆盖 Stage A / 10k。50k 预训练对照和多目标解码实验见 README.md。", "- 多视图模块完成同预算文本训练对照，3 seeds × ID/OOD；它仍使用 toy 性质，不证明真实材料性能改善。", "", "原始开发要求见 DEVELOPMENT_M2.md；逐阶段操作与指标定义见 README.md。"]
    Path("PROJECT_REPORT.md").write_text("\n".join(lines)+"\n")
    print("All project artifact gates PASS", flush=True)


if __name__ == "__main__":
    main()
