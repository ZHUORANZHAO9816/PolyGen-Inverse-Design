"""Standalone scientific report and molecule depictions from actual artifacts."""
import base64
import html
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(".cache").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd
from rdkit.Chem.Draw import rdMolDraw2D

from polygen.common import read_json, TOLERANCES
from polygen.chemistry.features import polymer_mol


def molecule_svg(smiles):
    mol = polymer_mol(smiles)
    if mol is None:
        return "<p>无有效结构</p>"
    drawer = rdMolDraw2D.MolDraw2DSVG(330, 145)
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return drawer.GetDrawingText().split("?>")[-1]


STYLE = """
:root{--ink:#183c42;--muted:#6b7d80;--accent:#007c78;--line:#dce6e5;--paper:#f4f7f5}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.7 -apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif}
header{background:#163c42;color:#fff;padding:46px max(5vw,24px)}header small{color:#acd5cc;letter-spacing:3px}h1{font-size:38px;line-height:1.25;margin:12px 0}header p{color:#c7dbda;max-width:850px}
main{max-width:1240px;margin:auto;padding:30px 24px 70px}h2{font-size:25px;margin:0 0 15px}h3{margin:0 0 10px;font-size:17px}.section{background:white;border:1px solid var(--line);border-radius:15px;padding:26px;margin-bottom:24px}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:20px 0}.stat{background:#edf5f2;padding:18px;border-radius:10px}.stat strong{display:block;font-size:30px;color:var(--accent)}.stat small,.muted{color:var(--muted)}
.badge{display:inline-block;border-radius:20px;background:#dceee7;color:#17604d;padding:3px 12px;font-size:12px}.notice{background:#fff7e7;border-left:4px solid #cfab60;padding:12px 16px;margin:16px 0;color:#6c5937}
.charts{width:100%;height:auto}.gallery{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}.molecule{border:1px solid var(--line);border-radius:12px;padding:14px;overflow:hidden}.molecule svg{width:100%;height:145px}.molecule code{font-size:11px;overflow-wrap:anywhere;display:block;color:#697a7b}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:10px;border-bottom:1px solid var(--line);text-align:left}th{color:var(--muted)}.scroll{overflow:auto}summary{cursor:pointer;font-weight:600}a{color:var(--accent)}button{background:var(--accent);color:#fff;border:0;border-radius:7px;padding:11px 22px;font-size:14px;cursor:pointer}button:disabled{opacity:.5}input,select{font:inherit;border:1px solid #bfd2cf;border-radius:7px;padding:9px;background:white;max-width:150px}form{display:flex;align-items:end;flex-wrap:wrap;gap:14px}label{display:grid;gap:4px;font-size:13px}.code{background:#edf2f1;padding:15px;border-radius:8px;overflow:auto}footer{color:var(--muted);font-size:12px}.resultline{margin:15px 0;color:var(--accent)}
@media(max-width:800px){.stats{grid-template-columns:repeat(2,1fr)}.gallery{grid-template-columns:1fr}header h1{font-size:28px}.section{padding:18px}}
"""


def fmt(value, percent=False):
    if value is None or pd.isna(value):
        return "—"
    return f"{value:.1%}" if percent else f"{value:.3f}"


def training_chart(kind):
    names = ["lm_best", "conditional_best"] if kind == "toy" else ["pi1m_best", "real_conditional_best"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
    for ax, name in zip(axes, names):
        path = Path(f"results/experiments/{name}/loss.csv")
        if path.exists():
            df = pd.read_csv(path)
            ax.plot(df.epoch, df.train_loss, label="Train", color="#007c78", lw=2)
            ax.plot(df.epoch, df.valid_loss, label="Validation", color="#d9944b", lw=2)
        ax.set(title=name.replace("_", " "), xlabel="Epoch", ylabel="Cross entropy")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return save_figure(fig, f"{kind}_training.png")


def save_figure(fig, filename):
    root = Path("results/figures")
    root.mkdir(parents=True, exist_ok=True)
    path = root / filename
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return '<img class="charts" alt="Scientific result chart" src="data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode() + '">'


def property_chart(df, meta, kind):
    ps = list(meta["targets"])
    if len(ps) < 2:
        return ""
    a, b = ps[:2]
    fig, ax = plt.subplots(figsize=(10, 4))
    valid = df.loc[df.valid]
    ax.scatter(valid[f"pred_{a}"], valid[f"pred_{b}"], s=35, c="#007c78", alpha=.6, label="Valid generated candidates")
    ta, tb = meta["targets"][a], meta["targets"][b]
    da, db = TOLERANCES[a], TOLERANCES[b]
    ax.add_patch(Rectangle((ta-da, tb-db), 2*da, 2*db, fill=False, edgecolor="#cc8b40", lw=2, linestyle="--", label="Target tolerances"))
    ax.scatter([ta], [tb], marker="*", s=220, c="#cf8032", label="Target", zorder=5)
    units = {"Tg": "°C", "Density": "g/cm³", "Rg": "Å", "Tc": "W/(m K)", "FFV": "dimensionless"}
    ax.set(xlabel=f"Predicted {a} ({units[a]})", ylabel=f"Predicted {b} ({units[b]})", title="Independent oracle predictions; invalid outputs excluded from scatter only")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return save_figure(fig, f"{kind}_properties.png")


def baseline_chart(path, kind):
    frame = pd.read_csv(path)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric in zip(axes, ["Success_Rate", "Property_MAE"]):
        ax.bar(frame.baseline, frame[f"{metric}_mean"], yerr=frame[f"{metric}_std"].fillna(0), capsize=4,
               color=["#007c78", "#bbc7c7", "#d9944b", "#4b7787"])
        ax.set_title(metric.replace("_", " ") + " · mean ± std (3 seeds)")
        ax.tick_params(axis="x", labelrotation=15, labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return save_figure(fig, f"{kind}_baselines.png")


def gallery(frame, limit=9):
    valid = frame.loc[frame.valid].copy()
    if valid.empty:
        return '<p class="notice">本次未生成有效结构。所有原始输出已保留在 CSV 中。</p>'
    order = [p for p in ["success", "novel"] if p in valid]
    if order:
        valid = valid.sort_values(order, ascending=False, kind="stable")
    valid = valid.drop_duplicates("smiles").head(limit)
    cards = []
    for _, row in valid.iterrows():
        props = " · ".join(f"{p[5:]} {row[p]:.3f}" for p in valid.columns if p.startswith("pred_") and pd.notna(row[p]))
        badges = ("预测达标" if row.get("success", False) else "有效结构") + (" / 新颖" if row.get("novel", False) else " / 训练中出现")
        cards.append(f'<article class="molecule"><span class="badge">{badges}</span>{molecule_svg(row.smiles)}<small>{html.escape(props)}</small><code>{html.escape(row.smiles)}</code></article>')
    return '<div class="gallery">' + "".join(cards) + '</div>'


def build_report(output="results/report.html"):
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.labelcolor": "#23494d", "axes.titleweight": "normal"})
    sections = []
    for kind, file, title in [("toy", "run_001", "01 / Toy 数据 · 端到端工程验证"), ("real", "real_001", "02 / 公开性质数据 · PI1M 迁移学习")]:
        path = Path(f"results/generations/{file}.csv")
        if not path.exists():
            continue
        meta = read_json(path.with_suffix(".metadata.json"))
        df = pd.read_csv(path)
        metrics = meta["metrics"]
        targets = " / ".join(f"{p} = {v:g}" for p, v in meta["targets"].items())
        cells = [("结构有效率", "Validity"), ("联合成功率 / 全部输出", "Success_Rate"), ("新颖率 / 有效输出", "Novelty"), ("唯一率 / 有效输出", "Uniqueness")]
        stats = '<div class="stats">'+''.join(f'<div class="stat"><small>{label}</small><strong>{fmt(metrics.get(key), True)}</strong></div>' for label, key in cells)+'</div>'
        note = "性质标签由描述符构造，仅验证工程与学习流程，不代表真实材料性能。" if kind == "toy" else "性质来源于公开竞赛数据的模拟标签。当前使用公开镜像；未对照官方认证下载校验。生成性质由独立模型估计，不等于实测。"
        props = " · ".join(f'{p}: MAE {fmt(metrics.get("MAE_"+p))}，容差 ±{TOLERANCES[p]:g}' for p in meta["targets"])
        table_name = "baseline_comparison.csv" if kind == "toy" else "real_baseline_comparison.csv"
        baseline = Path("results/tables") / table_name
        baseline_section = ""
        if baseline.exists():
            bd = read_json(f"results/experiments/{'baselines' if kind == 'toy' else 'real_baselines'}/design.json")
            baseline_section = f'<h3>双性质基线：{" + ".join(bd["pair"])}</h3><p class="muted">每个 seed 使用该性质对的三组训练分位目标，各生成 100 条。图中为跨三种子均值与标准差。</p>' + baseline_chart(baseline, kind)
        experiments = "ood" if kind == "toy" else "real_ood"
        ood = Path(f"results/experiments/{experiments}/summary.csv")
        ood_section = ""
        if ood.exists():
            od = pd.read_csv(ood, index_col=0)
            od_design = read_json(f"results/experiments/{experiments}/design.json")
            mean, std = od.loc["mean", "OOD_success_rate"], od.loc["std", "OOD_success_rate"]
            ood_section = f'<h3>严格 OOD：{" + ".join(od_design["pair"])} / {od_design["holdout"]}</h3><p><strong>{mean:.1%} ± {std:.1%}</strong>（3 seeds）。结构划分重叠为 0。严格 OOD 指标额外要求预测性质位于留出区域；不能用普通容差成功率替代。</p>'
        sections.append(f'<section class="section"><h2>{title}</h2><span class="badge">{len(df)} 条原始输出 · {html.escape(targets)}</span><div class="notice">{note}</div>{stats}<p>{props} · Diversity {fmt(metrics.get("Diversity"))}</p>{training_chart(kind)}{property_chart(df, meta, kind)}<h3>候选结构预览</h3><p class="muted">展示有效候选，优先显示成功且新颖的结构；有效率和成功率仍按全部原始输出计算。</p>{gallery(df)}<details style="margin-top:22px"><summary>查看全部 {len(df)} 条原始结果</summary><div class="scroll">{df.to_html(index=False, escape=True, float_format=lambda x: f"{x:.3f}")}</div></details>{baseline_section}{ood_section}</section>')
    mv = Path("results/tables/multiview_comparison.csv")
    if mv.exists():
        table = pd.read_csv(mv)
        display = table[["domain", "method"]].copy()
        for key in ["Validity", "Success_Rate", "OOD_success_rate"]:
            display[key + " (mean ± std)"] = [f"{fmt(a, True)} ± {fmt(b, True)}" for a, b in zip(table[key+"_mean"], table[key+"_std"])]
        sections.append('<section class="section"><h2>03 / Graph + p-SMILES · 多视图对照</h2><p>相同初始模型、额外训练轮数、优化器和数据；仅改变 graph/text InfoNCE 权重。每种方法均经过条件微调，分别评估 ID 与严格 OOD，采用三个随机种子。</p><div class="notice">此对照使用 toy 合成性质，不能外推为真实聚合物性能提升。</div><div class="scroll">'+display.to_html(index=False, escape=True)+'</div></section>')
    demo = """<section class="section"><h2>试一组新目标</h2><p class="muted">运行 <code>make demo</code> 后可在此生成新候选。默认报告中的数据为已经完成的实验。</p>
<form id="generateForm"><label>模型<select id="mode"><option value="toy">Toy 条件模型</option><option value="real">公开数据条件模型</option></select></label><label>Tg / °C<input id="tg" type="number" value="150" step="1"></label><label>Density / g·cm⁻³<input id="density" type="number" value="1.1" step="0.01"></label><label>数量<input id="count" type="number" value="100" min="1" max="300"></label><button id="generateButton">生成并评估</button></form><div id="liveStatus" class="resultline"></div><div id="liveResults"></div></section>"""
    script = """<script>
document.getElementById('generateForm').addEventListener('submit',async e=>{e.preventDefault();const s=document.getElementById('liveStatus'),b=document.getElementById('generateButton');if(!/^https?:$/.test(location.protocol)){s.textContent='请先在项目目录运行 make demo，再打开 http://127.0.0.1:8765';return;}b.disabled=true;document.getElementById('liveResults').innerHTML='';const runLabel=document.getElementById('mode').value==='toy'?'Toy 模型':'公开数据模型';s.textContent='正在生成并由独立预测器评估…';try{let r=await fetch('/api/generate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({mode:document.getElementById('mode').value,n:Number(document.getElementById('count').value),targets:{Tg:Number(document.getElementById('tg').value),Density:Number(document.getElementById('density').value)}})});let d=await r.json();if(!r.ok)throw Error(d.error);s.textContent=`${runLabel}完成 ${d.metrics.samples} 条：有效率 ${(d.metrics.Validity*100).toFixed(1)}%，联合成功率 ${(d.metrics.Success_Rate*100).toFixed(1)}%`;document.getElementById('liveResults').innerHTML=d.gallery+'<p><a href="'+d.download+'">下载全部原始结果 CSV</a></p>';}catch(err){s.textContent=err.message}finally{b.disabled=false}});
</script>"""
    body = '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PolyGen · 实验结果</title><style>'+STYLE+'</style></head><body><header><small>POLYGEN / INVERSE DESIGN</small><h1>从目标性质，到聚合物候选</h1><p>轻量条件 Transformer · Apple MPS · 独立性质预测器<br>所有图表读取实际训练与生成产物。保留无效输出、负面结果和数据来源限制。</p></header><main>'+demo+''.join(sections)+'<section class="section"><h2>如何理解这些结果</h2><p>Success Rate 的分母为全部原始生成数；Uniqueness 与 Novelty 的分母为有效结构数。性质误差只对有效结构计算。未生成有效结构时，MAE 与 Diversity 记为未定义，不能解释为零误差。</p><p>结构新颖性使用 RDKit 规范化图身份，包含模型可追踪的预训练结构；它不保证不同重复单元表示的周期聚合物等价性已完全消除。OOD 外推仍需可靠的外域验证，独立预测器的估计不能替代实验。</p><p>数据来源：<a href="https://github.com/RUIMINMA1996/PI1M">PI1M 作者仓库</a>；<a href="https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025/data">Open Polymer Prediction 官方数据说明</a>。项目内 data/raw/sources.json 保存下载来源与校验值。</p></section><footer>PolyGen Inverse Design · 完整日志、模型、配置与 CSV 均保存在项目目录。第二版 graph/text 对比学习采用 toy 对照，真实数据收益尚待验证。</footer></main>'+script+'</body></html>'
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(body)
    print(f"Report: {Path(output).resolve()}")
    return output
