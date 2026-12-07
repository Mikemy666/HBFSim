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
    slide('真实 MoE 路由如何影响 HBF？','<p class="lead">访问规律 → 缓存过滤 → 物理服务 → 受控验证</p><p>四模型356请求 · 原始整体目标实验 · 2026-12-07</p><p class="claim">复现保证准确性；多模型限定适用范围；HBF对照检验实际影响。</p>','不以提出新算法或获得正收益作为完成条件。')
    slide('数据、样本与计时范围',table(['层次','实际范围'],[
        ['画像','Qwen90 / R1-AWQ86 / Llama4 90 / Kimi90，共356请求'],
        ['数据边界','固定代数0–29、安全1471–1500、代码0–29；4缺层排除，9短Decode保留'],
        ['原生主样本','30请求Real/Shuffled；16层、128步、8GiB统一LRU、1MiB槽'],
        ['新布局对照','3固定评估请求×3布局；16层/128步；训练另取固定请求Prefill'],
        ['计时边界','依赖与Roofline假设；不是完整GPU TPOT，没有真实消费deadline']]),'Token、层、随机种子不是独立请求；布局3请求不能代替任务总体。')
    slide('时间顺序贡献不全由热度造成',figure('out/moe-four-model-temporal-order-20261206/fig_order_grouped_bars.png','四模型12组相邻复用：真实与保持完整专家集合的置乱参考')+
        '<p>相邻Token复用超出精确热度保持随机期望约12.9–18.1百分点；距离增加后贡献减弱。</p>','完整专家集合置乱保持热度与同Token共激活；固定ID经验区间不保证任务总体覆盖。')
    slide('高条件CDF不等于额外跨请求信息',figure('out/moe-stage3-final-figures-20261207/fig_conditional_heldout_extra_mass.png','独立请求训练条件排名，与同候选数目标边际热度比较')+
        '<p>条件信息明显缩小；Llama/Kimi部分任务为负。专家对集中保留额外证据，但有限链与区间校准仍有边界。</p>','不把描述性集中直接称可部署预测收益；Top1没有同Token专家对。')
    slide('短距复用与窗口热点变化可以并存',figure('out/moe-hbf-impact-final-figures-20261207/fig_window_hotspot_persistence.png','32Token完整窗口，真实相邻热点重叠低于保持热度的置乱')+
        '<p>352请求可定义窗口关系；Top20%重叠低约4.06–10.11百分点。尾部和零计数并列单列。</p>','只置乱参与比较的完整前缀，剩余尾部不混入；单一窗口长度不能证明语义漂移。')
    slide('容量决定复用能否兑现为HBF收益',figure('out/moe-order-30request-population-20261206/fig_native_order_request_effects.png','原生30请求Real/Shuffled受控对照')+
        '<p>8GiB：Real相对Shuffled平均装入少约25.70%/25.87%/31.48%，Decode时间少19.26%/19.77%/23.98%。</p>','代数/安全/代码顺序。4GiB专家驻留受容量限制；Fixed为人工重复路由，不能当Dense。')
    slide('先核验变量只改变地址',table(['不变项','已检查内容'],[
        ['逻辑工作负载','9条件1161批，操作、依赖、对象身份/字节一致'],
        ['缓存','每批LRU状态、命中、装入、逐出与槽身份一致'],
        ['地址','非专家不变，等尺寸专家extent集合完全守恒'],
        ['训练','另一条固定请求Prefill，不用测试Decode'],
        ['物理测量','第16步7704父读取逐事务/Plane页事件精确匹配']]),'专家共激活布局只优化静态同Plane页对代理分数，既非最优解，也非关键路径目标。')
    slide('条带布局使每个专家覆盖全部Plane',figure('out/moe-hbf-impact-final-figures-20261207/fig_layout_physical_load_and_busy.png','累计读取max/mean与实际服务忙碌并集分开')+
        '<p>单专家横跨1024Plane；静态专家容量max/mean约1.000434。仍有瞬时Subarray等待，不能由累计均匀推出无竞争。</p>','Channel与array是不同资源日历；忙碌占窗不是GPU stall或带宽瓶颈份额。')
    slide('地址改变，整体时间效应很小',figure('out/moe-hbf-impact-final-figures-20261207/fig_layout_time_and_read_latency.png','三布局对照；完整父读取finish−arrival P95')+
        '<p>完整128步Decode时间差−0.1311%至+0.0603%；共激活布局3例均轻微减少，不能称通用或实用加速。</p>','9条件约122万父读取逐批对账原生时延和。过去start→finish不含入口排队，不补造旧P95。')
    pair_rows=read('out/moe-layout-pair-impact-20261207/pair_competition_summary.csv')
    selected=[r for r in pair_rows if r['run'].endswith('-default') and r['scope']=='both_hbf_miss_pairs']
    slide('共激活频率不能跳过缓存过滤',table(['默认第16步','双方miss专家对','有等待/服务重叠对','层内平均Spearman'],
        [[r['run'].removesuffix('-default'),r['pairs'],r['pairs_with_wait_overlap'],f"{float(r['mean_within_layer_spearman']):+.3f}"] for r in selected])+
        '<p>全active对相关为负，双方miss子集方向因任务而变；两者不能混用。共享Plane不等于同时间占用，累加等待不等于关键路径。</p>','每例448active对；只观测一个Token，无p值/总体/因果主张。发行时序与元数据局部性也影响结果。')
    slide('候选覆盖与补读成本一起报告',figure('out/moe-hbf-impact-final-figures-20261207/fig_prefill_candidate_coverage_and_cost.png','90请求×4/8/16GiB×每层5/10/20候选，810离线条件')+
        '<p>8GiB全部270条件未减少总读取；16GiB有94条件/38不同请求减少。16层N20占5.94GiB槽，94层同N静态权重约33.06GiB。</p>','一次性边界插入的离线LRU，不是原生预取；无deadline，无TimelyRecall或时间收益。')
    slide('结论与下一步实验依据','<ol><li>复用能降低HBF搬运，但必须满足容量/间隔约束。</li><li>默认页条带已分散容量与流量；extent重排效应很小。</li><li>共激活竞争存在，须联合缓存过滤、发行时序和关键完成边界。</li><li>预测覆盖必须付补读和驻留成本，尚不足以支持新预取方案。</li></ol><p>未知：同语义跨语言、作者精确聚合、真实GPU时序、Ready-Plane/及时预取等价直接比较。</p>','原始整体任务是画像与受控HBF实验；新优化算法不是必须交付。后续优先核验深度/实际预算/测量时间，而不是盲目搜索正收益。')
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


if __name__ == "__main__":
    main()
