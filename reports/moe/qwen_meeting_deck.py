#!/usr/bin/env python3
"""Build a standalone Chinese meeting deck from explicit archived evidence."""
import argparse
import base64
import csv
import hashlib
from html import escape
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();assets=[]
    def figure(relative,caption):
        path=ROOT/relative;data=path.read_bytes()
        assets.append(dict(path=relative,sha256=hashlib.sha256(data).hexdigest(),bytes=len(data)))
        return f'<figure><img src="data:image/png;base64,{base64.b64encode(data).decode()}" alt="{escape(caption)}"><figcaption>{escape(caption)}</figcaption></figure>'
    def table(headers,rows):
        return '<table><thead><tr>'+''.join('<th>'+escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table>'
    def read(relative):
        path=ROOT/relative;data=path.read_bytes();assets.append(dict(path=relative,sha256=hashlib.sha256(data).hexdigest(),bytes=len(data)))
        with path.open() as f:return list(csv.DictReader(f))
    slides=[]
    def slide(title,body,note):slides.append((title,body,note))
    slide('真实 MoE 路由如何影响 HBF？','<p class="lead">局部性 → 缓存过滤 → 物理服务 → 受控验证</p><p>Qwen3-235B-A22B-FP8 · 阶段实验汇报 · 2026-12-06</p><p class="claim">已验证缓存与顺序收益；尚未得到新调度或新准入的原生加速。</p>', '先讲已观察到的现象与对照，不把观测接口开发当成新算法收益。')
    slide('先限定结论适用范围',table(['层次','输入与规模'],[
        ['离线画像','3 任务 × 2 请求；94 层；128 Decode 步；Prefill 20–102'],
        ['存储主实验','代数 / 安全 / 代码各一请求；前16层；完整 Prefill + 128 Decode'],
        ['固定配置','128 GiB HBM + 512 GiB HBF；8 GiB 权重缓存；1 MiB 块'],
        ['时间边界','无真实到达/消费 Deadline；计算采用 Roofline 假设'],
        ['统计边界','多个种子 ≠ 多个请求；深度截取批次时间 ≠ 完整 GPU TPOT']]),'完整模型对象约220.25 GiB，128 GiB HBM放不下。原代数容量组另比较4/8/16 GiB。')
    rows=read('out/moe-multirequest-20261205/task_summary.csv')
    metrics=['top10_activation_share','adjacent_overlap_recall','prefill_recall16']
    tasks=['mmlu/abstract_algebra','mmlu/computer_security','livecodebench/execution']
    slide('六请求：偏斜和复用都可观测',table(['任务','Top 10% 激活','相邻重叠召回','Prefill Top16 覆盖'],
        [[task]+[f"{float(next(r['mean'] for r in rows if r['task']==task and r['metric']==metric)):.2%}" for metric in metrics] for task in tasks])+
        '<p>Derived from trace。每层专家独立统计；各任务仅两请求，报告均值与范围，不做总体显著性结论。</p>', '共激活也已统计，但未使用保持边际热度的随机基线证明额外亲和性。')
    slide('容量决定统计复用能否兑现',figure('out/moe-patterns-128-20261205/analysis/fig_h2_cache_capacity.png','原代数请求：16层、128步，4/8/16 GiB LRU 容量对照')+
        '<p class="claim">4 GiB 零命中不代表没有复用。专家命中率：0% → 51.64% → 82.25%。</p>', '图中 Weight byte hit 是所有权重，不是专家独立命中率；Prefill状态保留。只改容量，不称新策略优化。')
    route_rows=[]
    for label,path in [('代数','out/moe-patterns-128-20261205/analysis/comparison.csv'),('安全','out/moe-task0-multiseed-20261206/comparison.csv'),('代码','out/moe-task1-multiseed-20261206/comparison.csv')]:
        rows=read(path);real=next(r for r in rows if r['route']=='real' and int(r['cache_bytes'])==8*1024**3)
        shuffled=[int(r['hbf_weight_fill_bytes'])/1024**3 for r in rows if r['route']=='shuffled']
        route_rows.append([label,f"{int(real['hbf_weight_fill_bytes'])/1024**3:.2f}",f'{min(shuffled):.2f}–{max(shuffled):.2f}',len(shuffled)])
    slide('打乱时间顺序后，HBF读取更多',table(['请求','Real GiB','Shuffled GiB','种子数'],route_rows)+
        '<p>固定16层、128步、8 GiB；同请求同层打乱完整专家集合。</p><p class="claim">总热度与同 Token 共激活保持，原始顺序收益在三个请求的所有种子上出现。</p>', 'Decode汇总，Prefill保留。跨任务保留不同提示长度，不能只归因任务标签。Fixed-route是人工重复路由，不是Dense。')
    slide('累计流量均匀，不代表没有瞬时等待',figure('out/moe-h1-default-20261205/plane-analysis/fig_h1_plane_bytes.png','所有物理HBF读取（含元数据）；不是专家独立热度或忙碌率')+
        '<p>Decode 最大/平均读取字节比：Channel 1.010，Plane 1.012。</p>', '每批热图字节守恒，热图开关不改变结果。资源事件用于进一步区分等待与服务。没有布局反事实实验。')
    slide('减少排队，不等于缩短关键路径',table(['两层第4步','默认并发','保守串行','Miss-only','窗口2/4'],[
        ['模拟批次 ms','0.3564','0.4018','0.3886','0.3564'],
        ['HBF读取字节','相同','相同','相同','相同']])+
        '<p class="claim">窗口2排队工作量下降约71.6%，完成时间没有改善。</p><p>等待工作量可跨请求重叠，不能当成GPU Stall或可消除的关键路径。</p>', '保守串行等HBM消费，miss-only等实际miss安装；窗口为固定通道，并非Ready-Plane。选定小探针，不推广为所有调度策略无效。')
    slide('可预测性是机会，还不是预取收益',table(['原请求 Top16 留出评估','条件候选覆盖','训练热度基线'],[
        ['跨层（前64步训练、后64步评估）','71.54%','51.77%'],
        ['跨Token（严格转移边界）','61.79%','51.68%']])+
        '<p>候选不使用评估期目标。六请求都分别内部训练/评估，不是条件模型的跨请求泛化。</p><p class="claim">没有可信消费 Deadline，只报告覆盖率，不报告 Timely Recall。</p>', 'Prefill热度候选及源专家冷启动/并列边界均有明确口径。未构建在线预取控制器。')
    slide('热集合迁移依赖请求与任务',figure('out/moe-task-transfer-20261205/plots/fig_task_transfer.png','源请求完整Decode热度选Top16，评估其他请求；对角线也排除自身请求')+
        '<p>30个有向独立请求配对；部分跨任务方向低于均匀候选12.5%期望。</p>', '每任务仅两请求，源完整Decode在目标之前可用是部署假设。不能直接称缓存驻留收益。')
    slide('离线新准入有收益，也有退化',table(['请求','估计读取量相对LRU'],[
        ['代数','减少3.30%'],['安全','减少3.32%'],['代码','增加7.93%']])+
        '<p>固定8 GiB、1 MiB；第二次访问才准入，驻留仍LRU。</p><p class="claim">尚未模拟实际旁路、DMA、槽位时序及额外历史成本，不宣称性能改进。</p>', 'LRU每批计数与原生回执匹配。不同请求方向不一致，不选择性报告前两条。')
    slide('本轮结论与下一步', '<ol><li>真实路由有规律，且时间顺序能影响当前系统的HBF读取。</li><li>容量与缓存过滤决定哪些专家真正参与HBF竞争。</li><li>竞争存在，但当前干预未得到关键路径加速。</li><li>下一阶段优先公平预算的原生准入；布局必须先有瓶颈依据。</li></ol><p>未完成：布局对照、原生新准入收益、条件模型跨请求泛化、请求P95重采集、Ready-Plane、及时预取。</p>', 'Patterns behind Chaos是画像参考。HBFWeave主要稀疏KV，当前权重装入和固定窗口不等价。不要声称战胜已有机制。')
    slides_html=[]
    for i,(title,body,note) in enumerate(slides,1):
        slides_html.append(f'<section class="slide" id="s{i}"><header><span>HBF × MoE / {i:02d}</span><h1>{escape(title)}</h1></header><main>{body}</main><aside><b>讲述提示：</b>{escape(note)}</aside><footer>{i} / {len(slides)} · 模拟与推导证据，不是硬件测量</footer></section>')
    html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>HBF × MoE 组会</title><style>
body{margin:0;background:#e9eef4;color:#15253b;font-family:system-ui,"Noto Sans CJK SC",sans-serif} .slide{background:white;max-width:1120px;margin:28px auto;padding:34px 48px;min-height:650px;box-sizing:border-box;position:relative;box-shadow:0 4px 24px #0001}header span{font-size:13px;color:#466e9c}h1{font-size:32px;margin:12px 0 24px}p,li{font-size:20px;line-height:1.65}table{width:100%;border-collapse:collapse;font-size:18px}td,th{padding:13px;text-align:left;border-bottom:1px solid #d7e1ed}th{background:#edf4fc}figure{margin:10px 0}img{display:block;max-width:100%;max-height:370px;margin:auto}figcaption{font-size:13px;color:#536678;text-align:center}.claim{padding:14px 18px;background:#eaf5f0;border-left:4px solid #2b7e60}.lead{font-size:32px}aside{font-size:14px;line-height:1.6;background:#f4f6f8;padding:12px;margin-top:20px}footer{font-size:12px;color:#62748b;margin-top:22px}nav{position:fixed;right:12px;bottom:12px;z-index:2;background:#15253b;padding:10px;border-radius:8px;color:white}button{padding:8px;margin:0 4px;cursor:pointer}@media print{body{background:white}.slide{margin:0;box-shadow:none;page-break-after:always;min-height:0}nav{display:none}aside{font-size:11px}p,li{font-size:17px}h1{font-size:27px}}@page{size:A4 landscape;margin:8mm}
</style><nav><button onclick="step(-1)">上一页</button><button onclick="step(1)">下一页</button><button onclick="window.print()">打印 / PDF</button></nav>'''+''.join(slides_html)+'''<script>const slides=[...document.querySelectorAll('.slide')];let current=0;function step(delta){current=Math.max(0,Math.min(slides.length-1,current+delta));slides[current].scrollIntoView({behavior:'smooth'});}document.addEventListener('keydown',e=>{if(['ArrowRight','PageDown','ArrowLeft','PageUp'].includes(e.key)){e.preventDefault();step(['ArrowRight','PageDown'].includes(e.key)?1:-1);}});const observer=new IntersectionObserver(entries=>{for(const e of entries)if(e.isIntersecting)current=slides.indexOf(e.target);},{threshold:.6});slides.forEach(s=>observer.observe(s));</script></html>'''
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'meeting.html').write_text(html)
    with (args.out/'sources.json').open('x') as f:json.dump(dict(slides=len(slides),sources=assets,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scope='standalone HTML; figures embedded, no external JS/fonts; descriptive claims and limitations retained'),f,indent=2)
    print(f'{len(slides)} slides; {len(assets)} evidence assets')


if __name__=='__main__':main()
