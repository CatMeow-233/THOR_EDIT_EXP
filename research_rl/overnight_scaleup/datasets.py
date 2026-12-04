"""Strict zero-overlap scaled-up dataset builders and programmatic verifiers for Item #32 Tracks A-D."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import re
import unicodedata
from typing import Callable, Sequence

from research_rl.blackbox_tlc_nsr.real_tasks import (
    build_tasks as build_predecessor_tasks,
    interpret as ast_interpret,
    normalize_content,
)
from research_rl.rsi_rl_loop.tasks import RSITask, audit_task_partitions, build_rsi_tasks
from research_rl.staged_apex_pipeline.data_mix import ApexTask, MixedDatasetBundle

from .guards import verify_zero_overlap_splits

_INT_RE = re.compile(r"(-?(?:0|[1-9][0-9]{0,6}))", re.ASCII)
_STATE_RE = re.compile(r"([ABCD])", re.ASCII)
_BOOL_RE = re.compile(r"(TRUE|FALSE)", re.ASCII)


@dataclass(frozen=True, slots=True)
class ScaleupTask:
    """Unified deterministic task/LM item for Track A and Track C."""

    id: str
    domain: str           # "arith", "code", "bool", "fsm", "lm"
    split: str            # "train", "val", "test"
    prompt: str
    answer: str
    answer_style: str     # "int", "state", "bool", "lm"
    content: str
    source: str
    kind: str = "task"    # "task" or "lm"


def verify_scaleup_answer(task: ScaleupTask | ApexTask | RSITask, text: str) -> dict[str, object]:
    """Strict deterministic verifier: exact ASCII grammar, zero garbled chars, exact match."""
    garbled = any(
        ch == "\ufffd" or (unicodedata.category(ch).startswith("C") and ch not in "\r\n\t")
        for ch in text
    )
    stripped = text.strip(" \t\r\n.")
    if task.answer_style == "int":
        match = _INT_RE.fullmatch(stripped) if not garbled else None
        parsed: object = int(match.group(1)) if match else None
        correct = bool(match is not None and parsed == int(task.answer))
    elif task.answer_style == "state":
        up = stripped.upper()
        match = _STATE_RE.fullmatch(up) if not garbled else None
        parsed = match.group(1) if match else None
        correct = bool(match is not None and parsed == task.answer)
    elif task.answer_style == "bool":
        up = stripped.upper()
        match = _BOOL_RE.fullmatch(up) if not garbled else None
        parsed = match.group(1) if match else None
        correct = bool(match is not None and parsed == task.answer)
    else:
        return {"correct": False, "format_ok": not garbled, "garbled": garbled, "parsed": stripped}
    return {
        "correct": correct,
        "format_ok": match is not None,
        "garbled": garbled,
        "parsed": parsed,
    }


def _split_manifest(splits: dict[str, tuple]) -> dict[str, dict[str, object]]:
    manifest: dict[str, dict[str, object]] = {}
    for name, items in splits.items():
        rows = [asdict(it) for it in items]
        blob = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        manifest[name] = {
            "count": len(rows),
            "sha256": sha256(blob).hexdigest(),
            "domains": sorted({str(getattr(it, "domain", "unknown")) for it in items}),
        }
    return manifest


def _unique_items(
    maker: Callable[[int, str], object],
    split: str,
    count: int,
    start_index: int,
    used_keys: set[str],
    *,
    stride: int = 1,
) -> tuple:
    items = []
    idx = start_index
    attempts = 0
    max_attempts = max(count * 40, 2000)
    while len(items) < count:
        if attempts >= max_attempts:
            raise RuntimeError(f"Could not generate {count} unique items for split={split} after {attempts} attempts")
        attempts += 1
        item = maker(idx, split)
        idx += stride
        key_p = normalize_text_key(getattr(item, "prompt"))
        key_c = normalize_text_key(getattr(item, "content"))
        if key_p in used_keys or key_c in used_keys:
            continue
        used_keys.add(key_p)
        used_keys.add(key_c)
        items.append(item)
    return tuple(items)


def normalize_text_key(text: str) -> str:
    return normalize_content(text)


# ---------------------------------------------------------------------------
# Curated authentic EN & ZH prose corpus (strictly disjoint from the 4 locked .md docs)
# ---------------------------------------------------------------------------

_CURATED_PROSE_BANK: tuple[tuple[str, str], ...] = (
    # English scientific & classical prose (32 paragraphs)
    ("en_lit_01", "It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of foolishness, it was the epoch of belief, it was the epoch of incredulity."),
    ("en_lit_02", "Call me Ishmael. Some years ago, never mind how long precisely, having little or no money in my purse, I thought I would sail about a little and see the watery part of the world."),
    ("en_lit_03", "You will rejoice to hear that no disaster has accompanied the commencement of an enterprise which you have regarded with such evil forebodings across the northern sea."),
    ("en_lit_04", "The lighthouse keeper trimmed the brass wick before sunset so the rotating lens could throw a steady golden beam across the rocky harbor channel until dawn."),
    ("en_lit_05", "In the old observatory on the ridge, brass astrolabes and leather notebooks recorded three centuries of lunar eclipses, comet trajectories, and seasonal winds."),
    ("en_lit_06", "When autumn rain swept through the valley, the cedar footbridge glistened with fallen needles while trout gathered quietly beneath the mossy stone arches."),
    ("en_sci_01", "Sound waves travel faster through liquid water than through dry air because closely packed water molecules transfer mechanical vibrations with far smaller spatial gaps."),
    ("en_sci_02", "Photosynthesis converts solar radiation, atmospheric carbon dioxide, and liquid water into glucose molecules while releasing molecular oxygen through microscopic leaf stomata."),
    ("en_sci_03", "Ocean tides rise and fall twice daily mainly because the gravitational pull of the Moon varies slightly between the near side and the far side of Earth."),
    ("en_sci_04", "A gyroscope resists sudden tilts because spinning mass carries angular momentum, so an external torque produces perpendicular precession rather than immediate collapse."),
    ("en_sci_05", "Volcanic basalt forms when low-viscosity magma reaches Earth's surface and cools rapidly, leaving fine-grained dark crystals rich in iron and magnesium silicates."),
    ("en_sci_06", "Superconducting coils carry electric current with virtually zero electrical resistance once cooled below their critical temperature, allowing intense steady magnetic fields."),
    ("en_sci_07", "Migratory songbirds combine geomagnetic reception, star patterns, and twilight polarization cues to cross thousands of kilometers between breeding grounds and wintering forests."),
    ("en_sci_08", "Glaciers carve broad U-shaped valleys over millennia as basal ice plucks fractured bedrock and grinds loose boulders into pale glacial flour carried downstream."),
    ("en_sci_09", "Atmospheric refraction bends starlight slightly toward the zenith as rays enter denser lower air layers, causing the setting Sun to appear above the geometric horizon."),
    ("en_sci_10", "Catalysts accelerate chemical reactions by offering an alternative pathway with lower activation energy while emerging chemically unchanged at the end of each cycle."),
    ("en_sci_11", "Coral reefs thrive in clear tropical waters through a mutualistic partnership between stony polyps and photosynthetic dinoflagellates living inside their tissues."),
    ("en_sci_12", "Thermoelectric junctions convert a steady temperature difference directly into electrical voltage because charge carriers diffuse faster from the hot end toward the cold end."),
    ("en_sci_13", "Tree rings record annual climate history because warm wet springs produce wide pale xylem cells whereas dry summers and harsh frosts leave narrow dense bands."),
    ("en_sci_14", "Antibiotic resistance spreads rapidly when bacterial populations face incomplete courses of treatment, allowing rare mutant cells with efflux pumps to dominate."),
    ("en_sci_15", "Continental plates drift several centimeters each year driven by slab pull at subduction trenches and slow thermal convection inside the silicate mantle."),
    ("en_sci_16", "Fiber-optic cables guide infrared laser pulses over transoceanic distances using total internal reflection between a high-index glass core and a lower-index cladding."),
    ("en_sci_17", "Bats map cluttered forest trails in total darkness by emitting ultrasonic chirps and comparing tiny interaural time and spectral shifts in returning echoes."),
    ("en_sci_18", "Deep-sea hydrothermal vents sustain ecosystems independent of sunlight because chemosynthetic microbes oxidize dissolved hydrogen sulfide to fix organic carbon."),
    ("en_sci_19", "Ferromagnetic materials retain permanent magnetization after an external field vanishes because microscopic magnetic domains remain partially aligned along crystal axes."),
    ("en_sci_20", "Honeybees communicate floral direction and distance through a waggle dance on vertical combs, encoding the angle relative to the Sun and energetic flight effort."),
    ("en_sci_21", "Jet streams meander around the upper troposphere wherever steep north-south temperature gradients interact with the Coriolis deflection of Earth's rotation."),
    ("en_sci_22", "Enzymes achieve remarkable substrate specificity through flexible active sites that stabilize transition-state geometry via hydrogen bonds and electrostatic complementarity."),
    ("en_sci_23", "Neutron stars pack more than a solar mass into a sphere roughly twenty kilometers wide, rotating hundreds of times per second while sweeping narrow radio beams."),
    ("en_sci_24", "Salt lowers the freezing point of water because dissolved sodium and chloride ions disrupt the regular hexagonal crystal lattice required for ice formation."),
    ("en_sci_25", "Acoustic echo chambers in ancient amphitheaters used stepped limestone rows as acoustic filters that suppressed low-frequency crowd murmur while carrying speech."),
    ("en_sci_26", "Precision atomic clocks measure time by locking microwave or optical oscillators to hyperfine electronic transitions in isolated cesium or strontium atoms."),
    # Chinese literary, scientific & historical prose (32 paragraphs)
    ("zh_lit_01", "道可道，非常道；名可名，非常名。无名天地之始，有名万物之母。故常无欲，以观其妙；常有欲，以观其徼。"),
    ("zh_lit_02", "予观夫巴陵胜状，在洞庭一湖。衔远山，吞长江，浩浩汤汤，横无际涯；朝晖夕阴，气象万千。"),
    ("zh_lit_03", "清晨薄雾尚未散尽，山谷里的松针挂满细密露珠，溪水沿着青灰石阶缓缓流向竹林深处的木桥。"),
    ("zh_lit_04", "老钟表匠坐在临窗的木桌前，借着午后柔和的自然光，用细镊子仔细校准每一枚黄铜齿轮的咬合间隙。"),
    ("zh_lit_05", "秋分过后，北方草原上的候鸟陆续结队南飞，它们在晴朗的高空中排成清晰的人字形，借着气流节省体力。"),
    ("zh_lit_06", "古籍修复师在恒温恒湿的阅览室内展平泛黄宣纸，用极淡的浆糊小心补全虫蛀边缘，使百年刻本重现清晰字迹。"),
    ("zh_sci_01", "声音在海水中的传播速度远高于在空气中，因为水分子排列更加紧密，机械振动能够以更小延迟向四周传递。"),
    ("zh_sci_02", "植物叶片中的叶绿体吸收太阳光能，将空气中的二氧化碳与根系吸收的水分转化为葡萄糖，同时向大气释放氧气。"),
    ("zh_sci_03", "海洋潮汐每天周期性涨落，主要源于月球引力在地球近月面与远月面之间产生的微小引力差以及地球自转效应。"),
    ("zh_sci_04", "高速旋转的陀螺仪具有显著的角动量守恒特性，因此当外力试图倾倒转轴时，它往往表现为垂直方向的缓慢进动。"),
    ("zh_sci_05", "海底热液喷口附近虽终年不见阳光，但化能自养细菌能够氧化硫化氢获取能量，从而支撑起独特的深海生物群落。"),
    ("zh_sci_06", "光纤通信依靠高折射率纤芯与低折射率包层之间的全反射原理，将红外激光脉冲低损耗地传输数千公里。"),
    ("zh_sci_07", "树木年轮的宽窄忠实记录了历年气候变迁：雨水充沛且温暖的年份木质部生长宽厚，干旱寒冷年份则致密狭窄。"),
    ("zh_sci_08", "催化剂能够通过开辟活化能更低的反应路径大幅加快化学反应速率，而其自身的化学组成与质量在反应前后保持不变。"),
    ("zh_sci_09", "在冬季路面撒盐可以降低冰雪熔点，因为溶解后的钠离子和氯离子破坏了水分子形成规则冰晶点阵所需的热力学平衡。"),
    ("zh_sci_10", "板块构造学说指出，地球岩石圈由若干缓慢漂移的板块组成，洋壳俯冲拖拽与地幔热对流共同塑造了山脉与海沟。"),
    ("zh_sci_11", "蝙蝠在漆黑洞穴和密林中飞行时，会不断发出高频超声波，并通过解析回波的时间差与频率偏移精准定位障碍物。"),
    ("zh_sci_12", "原子钟利用铯原子或锶原子极其稳定的能级跃迁频率作为基准，使现代卫星导航系统的授时精度达到纳秒级别。"),
    ("zh_sci_13", "超导材料在冷却到临界温度以下后电阻突然消失，同时会将内部磁力线排出体外，这一现象被称为迈斯纳效应。"),
    ("zh_sci_14", "蜜蜂返回蜂巢后通过摆尾舞向同伴传递蜜源信息，舞动轴线相对重力的夹角对应太阳方位，摆尾时长反映飞行距离。"),
    ("zh_sci_15", "高空急流常出现在对流层顶部南北温差剧烈的区域，受到地球自转偏向力影响，形成自西向东蜿蜒奔腾的强风带。"),
    ("zh_sci_16", "热带珊瑚礁依赖珊瑚虫与体内共生虫黄藻的互利关系维持高生产力，海水持续异常升温会导致共生藻流失并引发白化。"),
    ("zh_sci_17", "大气折射会使靠近地平线的星光略微向上弯曲，因此在日落瞬间，即使太阳几何中心已经沉入地平线之下，人眼仍可见其圆盘。"),
    ("zh_sci_18", "铁磁体在撤去外部磁场后之所以仍能保留剩磁，是因为材料内部大量微小的磁畴沿晶体易磁化轴保持了择优取向。"),
    ("zh_sci_19", "冰川在重力作用下沿山谷缓慢移动，底部冰层夹带碎石不断磨蚀基岩，历经数万年雕刻出宽阔陡峭的U形冰蚀谷。"),
    ("zh_sci_20", "中子星是大质量恒星超新星爆发后留下的致密遗迹，直径仅约二十公里却聚集了超过太阳的质量，并伴随高速自转。"),
    ("zh_sci_21", "酶分子通过高度匹配的三维活性口袋结合特定底物，借助氢键与静电作用稳定过渡态，使细胞内生化反应温和高效进行。"),
    ("zh_sci_22", "热电偶由两种不同金属导体焊接而成，当两端存在温差时，载流子自热端向冷端扩散并在回路中产生可测量的电动势。"),
    ("zh_sci_23", "沙漠夜晚气温骤降是因为干燥空气中水汽含量极低，地表在夜间向外辐射的长波热量难以被大气逆辐射有效截留。"),
    ("zh_sci_24", "河流进入平坦三角洲后流速减缓，携带能力随之下降，较粗的砂粒率先沉积在河口附近，细小黏土颗粒则漂移至更远浅海。"),
    ("zh_sci_25", "声学音乐厅在设计墙面扩散体时，会精确计算不同频段声波的反射路径与混响时间，避免产生刺耳的颤动回声。"),
    ("zh_sci_26", "高山湖泊在深秋降温时表层冷水密度增大并下沉，促使上下水层发生季节性翻转，将表层溶解氧输送至湖底生态区。"),
)


def _generate_extra_lm_paragraphs(count: int, used_keys: set[str]) -> tuple[tuple[str, str], ...]:
    """Generate deterministic, unique natural EN & ZH explanatory prose paragraphs for Track C training."""
    en_subjects = [
        ("coastal estuaries", "brackish water mixing", "migratory fish nurseries", "tidal sediment balance"),
        ("alpine meadows", "short frost-free summers", "cushion-shaped wildflowers", "pollinator resilience"),
        ("ceramic kilns", "controlled oxygen reduction", "iron-oxide glaze color", "thermal shock resistance"),
        ("suspension bridges", "parabolic steel cables", "aerodynamic deck girders", "wind-induced oscillation"),
        ("solar observatories", "narrowband hydrogen filters", "magnetic sunspot filaments", "coronal mass ejections"),
        ("mechanical looms", "punched card patterns", "warp tension consistency", "interwoven twill geometry"),
        ("river aquifers", "porous sandstone strata", "seasonal recharge rates", "subsurface mineral filtration"),
        ("botanical herbaria", "pressed voucher specimens", "morphological trait records", "regional flora comparisons"),
        ("wind turbines", "pitched fiberglass blades", "variable-speed generators", "grid frequency stability"),
        ("sailing chronometers", "temperature-compensated springs", "accurate longitude fixes", "open-ocean navigation"),
        ("volcanic calderas", "magma chamber deflation", "crater lake chemistry", "geothermal fumarole vents"),
        ("acoustic violins", "spruce soundboard grain", "maple bridge transmission", "harmonic overtone warmth"),
        ("orbital telescopes", "cryogenic infrared detectors", "dust-obscured star nurseries", "exoplanet transit spectra"),
        ("fermentation vats", "wild yeast metabolism", "organic acid complexity", "steady cellar temperature"),
        ("tidal marshes", "salt-tolerant cordgrass", "storm surge attenuation", "blue carbon burial"),
        ("geodesic domes", "triangulated aluminum struts", "uniform load distribution", "minimal enclosure mass"),
        ("karst caverns", "weakly acidic rainwater", "dissolved limestone fissures", "calcite stalactite rings"),
        ("microfluidic chips", "laminar capillary channels", "nanoliter reagent mixing", "rapid diagnostic assays"),
        ("polar sea ice", "high surface albedo", "brine rejection currents", "deep ocean circulation"),
        ("stained glass windows", "metallic oxide pigments", "lead came frameworks", "shifting cathedral daylight"),
    ]
    en_verbs = [
        ("Scientists studying", "observe how", "directly governs", "while sustaining"),
        ("Field engineers inspecting", "document how", "shapes", "and safeguards"),
        ("Historians examining", "highlight how", "enabled", "without compromising"),
        ("Researchers modeling", "measure how", "regulates", "across shifting cycles of"),
        ("Curators analyzing", "trace how", "influences", "and clarifies long-term patterns in"),
        ("Specialists testing", "demonstrate how", "improves", "while stabilizing"),
        ("Observers comparing", "note how", "balances", "under changing conditions of"),
        ("Practitioners refining", "show how", "strengthens", "and extends reliable"),
    ]
    zh_subjects = [
        ("江南水乡的石拱桥", "半圆形拱券受力结构", "舟楫通航净空", "百年风雨侵蚀下的稳固性"),
        ("高原气象观测站", "高空探空气球数据", "西风槽演变轨迹", "下游流域降水预报精度"),
        ("传统宣纸作坊", "青檀树皮与沙田稻草配比", "纤维交织均匀度", "书画墨韵层次与保存年限"),
        ("深海科考潜水器", "钛合金耐压球壳工艺", "极高静水压力承载", "海底地形声呐测绘清晰度"),
        ("山地梯田灌溉网", "山顶林地涵养水源", "逐级自流分水沟渠", "旱季稻田水位与土壤肥力"),
        ("天文射电望远镜阵列", "多天线干涉基线校准", "微弱脉冲星信号灵敏度", "河外星系氢气分布成像"),
        ("现代高铁轨道系统", "无砟轨道弹性扣件", "轮轨接触平顺度", "高速运行时的低噪声与舒适性"),
        ("湿地红树林生态系统", "盘根错节的支柱根系", "风暴潮波浪消能", "河口底栖生物栖息多样性"),
        ("精密光学显微镜", "消色差物镜镀膜技术", "高数值孔径分辨极限", "活体细胞亚微米结构观测"),
        ("古代丝绸织造工坊", "提花机经纬纹板编排", "复杂云纹循环精度", "丝织品光泽与垂坠质感"),
        ("城市地下综合管廊", "分布式光纤测温传感", "供电供水协同巡检", "极端天气下的市政韧性"),
        ("干旱区绿洲防护林", "多层乔灌草带状配置", "近地表风速削减", "农田蒸发抑制与防沙固土"),
        ("青铜器范铸遗址", "泥范分型与浇道设计", "铜锡合金充型流动性", "礼器铭文与饕餮纹清晰度"),
        ("锂电池热管理系统", "相变导热材料耦合液冷", "电芯间温差均衡", "高倍率充放电循环寿命"),
        ("候鸟迁徙环志站", "轻量卫星定位追踪器", "停歇湿地食物补给", "跨洲际迁徙路线保护评估"),
        ("风电光伏储能微网", "毫秒级逆变器构网控制", "波动功率平滑输出", "偏远海岛全天候稳定供电"),
        ("喀斯特地下暗河", "碳酸岩溶蚀裂隙网络", "雨季洪峰滞后调蓄", "洞穴盲鱼独特演化环境"),
        ("古建筑榫卯木构", "燕尾榫与斗拱柔性连接", "地震能量摩擦耗散", "大跨度屋檐的长期抗变形力"),
        ("农业温室环境控制", "光温水肥协同反馈算法", "作物蒸腾效率调节", "反季节蔬果品质与节水表现"),
        ("极地冰芯钻探项目", "封存微气泡气体成分", "古大气二氧化碳浓度", "数十万年气候冷暖旋回重建"),
    ]
    zh_verbs = [
        ("研究人员在长期观测", "时发现，", "不仅直接决定了", "，而且显著提升了"),
        ("工程团队在系统分析", "后指出，", "能够持续优化", "，并有效保障"),
        ("学者们通过对比不同年代的", "证实，", "在关键环节深刻影响着", "，同时维系了"),
        ("一线技术员在调试", "的过程中总结，", "有助于精准平衡", "，从而稳步改善"),
        ("科普考察队深入记录", "时注意到，", "以微妙而稳定的方式调控着", "，并支撑起"),
        ("实验团队围绕", "开展定量测试表明，", "可以大幅增强", "，进而促进"),
        ("历史与技术研究者共同审视", "认为，", "巧妙兼顾了", "，使系统长期保持"),
        ("跨学科工作组在建模评估", "时验证，", "在多变环境下依然维持着", "，并强化了"),
    ]

    out: list[tuple[str, str]] = []
    idx = 0
    while len(out) < count:
        if idx % 2 == 0:
            k = idx // 2
            s = en_subjects[k % len(en_subjects)]
            v = en_verbs[(k // len(en_subjects)) % len(en_verbs)]
            tail_id = (k // (len(en_subjects) * len(en_verbs))) % 4
            tails = (
                "across coastal and inland stations throughout the year.",
                "even when seasonal temperatures swing sharply between months.",
                "according to multi-decade measurements gathered by independent teams.",
                "as verified by careful laboratory calibration and field repetition.",
            )
            text = f"{v[0]} {s[0]} {v[1]} {s[1]} {v[2]} {s[2]} {v[3]} {s[3]} {tails[tail_id]}"
            label = f"gen_en_{k:04d}"
        else:
            k = idx // 2
            s = zh_subjects[k % len(zh_subjects)]
            v = zh_verbs[(k // len(zh_subjects)) % len(zh_verbs)]
            tail_id = (k // (len(zh_subjects) * len(zh_verbs))) % 4
            tails = (
                "，这一规律在多年实地复核中得到反复印证。",
                "，为后续跨区域工程设计与生态维护提供了可靠依据。",
                "，即便面对显著的季节波动依然展现出良好稳定性。",
                "，在高精度仪器监测下呈现出清晰可重复的变化曲线。",
            )
            text = f"{v[0]}{s[0]}{v[1]}{s[1]}{v[2]}{s[2]}{v[3]}{s[3]}{tails[tail_id]}"
            label = f"gen_zh_{k:04d}"
        idx += 1
        key = normalize_text_key(text)
        if key in used_keys:
            continue
        used_keys.add(key)
        out.append((label, text))
    return tuple(out)


# ---------------------------------------------------------------------------
# Parametric Task Generators (Arithmetic, Code Trace, Boolean, Cyclic FSM)
# ---------------------------------------------------------------------------

def _make_arith_task(index: int, split: str, *, prefix: str = "su") -> ScaleupTask:
    a = 6 + (index * 17 + 5) % 43
    b = 3 + (index * 13 + 7) % 29
    c = 2 + (index * 11 + 3) % 13
    style = index % 5
    if style == 0:
        prompt = f"What is {a} + {b}? Reply with ONLY the integer."
        ans = str(a + b)
        content = f"{prefix}_a0:{a}+{b}"
    elif style == 1:
        prompt = f"What is {a} + {b} - {c}? Reply with ONLY the integer."
        ans = str(a + b - c)
        content = f"{prefix}_a1:{a}+{b}-{c}"
    elif style == 2:
        mod = 4 + (c % 7)
        prompt = f"What is ({a} + {b}) % {mod}? Reply with ONLY the integer."
        ans = str((a + b) % mod)
        content = f"{prefix}_a2:({a}+{b})%{mod}"
    elif style == 3:
        k = 2 + (index % 5)
        prompt = f"What is ({k} * {b}) - {c}? Reply with ONLY the integer."
        ans = str(k * b - c)
        content = f"{prefix}_a3:({k}*{b})-{c}"
    else:
        prompt = f"What is {a} - {c} + {b}? Reply with ONLY the integer."
        ans = str(a - c + b)
        content = f"{prefix}_a4:{a}-{c}+{b}"
    return ScaleupTask(
        id=f"{prefix}-arith-{split}-{index:04d}",
        domain="arith",
        split=split,
        prompt=prompt,
        answer=ans,
        answer_style="int",
        content=content,
        source="Deterministic multi-step integer arithmetic and modular reasoning.",
        kind="task",
    )


def _make_code_task(index: int, split: str, *, prefix: str = "su") -> ScaleupTask:
    x = 3 + (index * 13 + 4) % 31
    d = 2 + (index * 7 + 3) % 13
    y = 1 + (index * 5 + 2) % 9
    style = index % 5
    if style == 0:
        src = f"x = {x}\nx = x + {d}"
    elif style == 1:
        src = f"x = {x}\ny = {d}\nx = x - y"
    elif style == 2:
        thresh = 10 + (index % 9)
        src = f"x = {x}\nif x > {thresh}:\n    x = x - {d}\nelse:\n    x = x + {d}"
    elif style == 3:
        src = f"x = {x}\nif x % 2 == 0:\n    x = x // 2\nelse:\n    x = x + {d}"
    else:
        src = f"x = {x}\ny = {y}\nx = x + y\nx = x + {d}"
    state = ast_interpret(src)
    ans = str(state["x"])
    prompt = f"Trace the Python code and reply with ONLY the final integer x:\n{src}"
    return ScaleupTask(
        id=f"{prefix}-code-{split}-{index:04d}",
        domain="code",
        split=split,
        prompt=prompt,
        answer=ans,
        answer_style="int",
        content=f"{prefix}_code:{src}",
        source="Deterministic Python code state traces labeled by bounded AST interpreter.",
        kind="task",
    )


def _make_bool_task(index: int, split: str, *, prefix: str = "su") -> ScaleupTask:
    # 3-var and 4-var diverse boolean rules (>400 unique instances)
    p = bool((index >> 0) & 1)
    q = bool((index >> 1) & 1)
    r = bool((index >> 2) & 1)
    s = bool((index >> 3) & 1)
    rule = (index >> 4) % 24

    if rule < 8:
        # 3-var rules with distinct phrasing/operators
        rules_3 = [
            ("(P AND (NOT Q)) OR (Q AND R)", (p and (not q)) or (q and r)),
            ("(P OR Q) AND (NOT R)", (p or q) and (not r)),
            ("(NOT P) OR (Q AND (NOT R))", (not p) or (q and (not r))),
            ("(P AND R) OR ((NOT P) AND Q)", (p and r) or ((not p) and q)),
            ("(P XOR Q) AND R", (p ^ q) and r),
            ("(P XOR R) OR (NOT Q)", (p ^ r) or (not q)),
            ("(NOT (P AND Q)) AND R", (not (p and q)) and r),
            ("(P OR (NOT Q)) XOR R", (p or (not q)) ^ r),
        ]
        expr, out = rules_3[rule]
        prompt = (
            f"Evaluate the boolean rule: {expr}.\n"
            f"Given P={str(p).upper()}, Q={str(q).upper()}, R={str(r).upper()}.\n"
            f"Reply with ONLY TRUE or FALSE."
        )
        content = f"{prefix}_bool3:{rule}:{int(p)}{int(q)}{int(r)}"
    else:
        r4 = rule - 8
        rules_4 = [
            ("((P AND Q) OR (NOT R)) AND S", ((p and q) or (not r)) and s),
            ("(P XOR Q) OR (R AND (NOT S))", (p ^ q) or (r and (not s))),
            ("((NOT P) AND R) OR (Q XOR S)", ((not p) and r) or (q ^ s)),
            ("(P OR S) AND (NOT (Q AND R))", (p or s) and (not (q and r))),
            ("((P XOR R) AND Q) OR (NOT S)", ((p ^ r) and q) or (not s)),
            ("(P AND (NOT S)) XOR (Q OR R)", (p and (not s)) ^ (q or r)),
            ("(NOT P) AND ((Q OR R) XOR S)", (not p) and ((q or r) ^ s)),
            ("((P OR Q) AND (R OR S)) XOR P", ((p or q) and (r or s)) ^ p),
            ("(P AND Q) XOR (R AND S)", (p and q) ^ (r and s)),
            ("((NOT Q) OR S) AND (P XOR R)", ((not q) or s) and (p ^ r)),
            ("(P AND R) OR ((NOT Q) AND (NOT S))", (p and r) or ((not q) and (not s))),
            ("(Q XOR R) AND ((NOT P) OR S)", (q ^ r) and ((not p) or s)),
            ("((P OR (NOT R)) AND Q) XOR S", ((p or (not r)) and q) ^ s),
            ("(NOT (P OR S)) OR (Q AND R)", (not (p or s)) or (q and r)),
            ("(P XOR S) AND (Q OR (NOT R))", (p ^ s) and (q or (not r))),
            ("((Q AND S) OR P) AND (NOT R)", ((q and s) or p) and (not r)),
        ]
        expr, out = rules_4[r4]
        prompt = (
            f"Evaluate the boolean rule: {expr}.\n"
            f"Given P={str(p).upper()}, Q={str(q).upper()}, R={str(r).upper()}, S={str(s).upper()}.\n"
            f"Reply with ONLY TRUE or FALSE."
        )
        content = f"{prefix}_bool4:{r4}:{int(p)}{int(q)}{int(r)}{int(s)}"
    return ScaleupTask(
        id=f"{prefix}-bool-{split}-{index:04d}",
        domain="bool",
        split=split,
        prompt=prompt,
        answer="TRUE" if out else "FALSE",
        answer_style="bool",
        content=content,
        source="Deterministic propositional boolean logic evaluation.",
        kind="task",
    )


def _make_fsm_task(index: int, split: str, *, prefix: str = "su") -> ScaleupTask:
    states = ("A", "B", "C", "D")
    s0 = states[index % 4]
    sig1 = (index // 4) % 2
    sig2 = (index // 8) % 2
    sig3 = (index // 16) % 2
    mode = (index // 32) % 6
    step_pairs = ((1, 2), (1, 3), (2, 1), (2, 3), (3, 1), (3, 2))
    step1, step0 = step_pairs[mode]
    use_three = (index // 192) % 2 == 1
    sigs = [sig1, sig2, sig3] if use_three else [sig1, sig2]
    idx = states.index(s0)
    for g in sigs:
        idx = (idx + (step1 if g == 1 else step0)) % 4
    ans = states[idx]
    sig_str = ", ".join(str(g) for g in sigs)
    prompt = (
        f"State cycle: A -> B -> C -> D -> A.\n"
        f"Rule: signal 1 moves +{step1} steps; signal 0 moves +{step0} steps.\n"
        f"Start at {s0}. Apply signals [{sig_str}] in order.\n"
        f"Reply with ONLY the final state letter (A, B, C, or D)."
    )
    content = f"{prefix}_fsm:{s0}:{step1}:{step0}:{''.join(str(g) for g in sigs)}"
    return ScaleupTask(
        id=f"{prefix}-fsm-{split}-{index:04d}",
        domain="fsm",
        split=split,
        prompt=prompt,
        answer=ans,
        answer_style="state",
        content=content,
        source="Deterministic 4-state cyclic finite state machine transitions.",
        kind="task",
    )


# ---------------------------------------------------------------------------
# Track A Dataset: 320 train / 64 val / 96 held-out test (plus 48 overfit subset)
# ---------------------------------------------------------------------------

def build_track_a_dataset(*, quick: bool = False) -> tuple[dict[str, tuple[ScaleupTask, ...]], dict[str, object]]:
    """Build strictly 0-overlap Track A splits: 320 train / 64 val / 96 test (+ 48 overfit subset)."""
    used: set[str] = set()
    if quick:
        n_tr_a, n_tr_c, n_tr_b, n_tr_f = 10, 10, 6, 6      # 32 train
        n_va_a, n_va_c, n_va_b, n_va_f = 4, 4, 2, 2        # 12 val
        n_te_a, n_te_c, n_te_b, n_te_f = 4, 4, 4, 4        # 16 test
        overfit_n = 12
    else:
        n_tr_a, n_tr_c, n_tr_b, n_tr_f = 100, 100, 60, 60  # 320 train
        n_va_a, n_va_c, n_va_b, n_va_f = 20, 20, 12, 12    # 64 val
        n_te_a, n_te_c, n_te_b, n_te_f = 30, 30, 18, 18    # 96 test
        overfit_n = 48

    tr_a = _unique_items(lambda i, s: _make_arith_task(i, s, prefix="ta"), "train", n_tr_a, 0, used)
    va_a = _unique_items(lambda i, s: _make_arith_task(i, s, prefix="ta"), "val", n_va_a, 500, used)
    te_a = _unique_items(lambda i, s: _make_arith_task(i, s, prefix="ta"), "test", n_te_a, 1000, used)

    tr_c = _unique_items(lambda i, s: _make_code_task(i, s, prefix="ta"), "train", n_tr_c, 0, used)
    va_c = _unique_items(lambda i, s: _make_code_task(i, s, prefix="ta"), "val", n_va_c, 500, used)
    te_c = _unique_items(lambda i, s: _make_code_task(i, s, prefix="ta"), "test", n_te_c, 1000, used)

    tr_b = _unique_items(lambda i, s: _make_bool_task(i, s, prefix="ta"), "train", n_tr_b, 0, used)
    va_b = _unique_items(lambda i, s: _make_bool_task(i, s, prefix="ta"), "val", n_va_b, 160, used)
    te_b = _unique_items(lambda i, s: _make_bool_task(i, s, prefix="ta"), "test", n_te_b, 260, used)

    tr_f = _unique_items(lambda i, s: _make_fsm_task(i, s, prefix="ta"), "train", n_tr_f, 0, used)
    va_f = _unique_items(lambda i, s: _make_fsm_task(i, s, prefix="ta"), "val", n_va_f, 160, used)
    te_f = _unique_items(lambda i, s: _make_fsm_task(i, s, prefix="ta"), "test", n_te_f, 260, used)

    def _interleave(*groups: tuple) -> tuple[ScaleupTask, ...]:
        max_len = max(len(g) for g in groups)
        res = []
        for idx in range(max_len):
            for g in groups:
                if idx < len(g):
                    res.append(g[idx])
        return tuple(res)

    train_all = _interleave(tr_a, tr_c, tr_b, tr_f)
    val_all = _interleave(va_a, va_c, va_b, va_f)
    test_all = _interleave(te_a, te_c, te_b, te_f)

    overlap_audit = verify_zero_overlap_splits({"train": train_all, "val": val_all, "test": test_all})
    audit = {
        **overlap_audit,
        "manifest": _split_manifest({"train": train_all, "val": val_all, "test": test_all}),
        "overfit_train_count": overfit_n,
    }
    return {
        "train": train_all,
        "overfit_train": train_all[:overfit_n],
        "val": val_all,
        "test": test_all,
    }, audit


# ---------------------------------------------------------------------------
# Track B Dataset: 240 train / 48 val / 96 ID test / 96 OOD C / 24 LM train / 24 LM test
# ---------------------------------------------------------------------------

def _to_apex(t: ScaleupTask, *, domain: str, split: str, initial_hint: str = "") -> ApexTask:
    return ApexTask(
        id=t.id,
        domain=domain,
        split=split,
        prompt=t.prompt,
        answer=t.answer,
        answer_style=t.answer_style,
        content=t.content,
        source=t.source,
        initial_hint=initial_hint,
    )


def build_track_b_dataset(*, anchor_ratio: float = 0.20, quick: bool = False) -> MixedDatasetBundle:
    """Build 4x scaled MixedDatasetBundle: 240 train / 48 val / 96 ID / 96 OOD C / 24 LM train / 24 LM test."""
    used: set[str] = set()
    if quick:
        n_tr_each, n_va_each, n_id_each, n_ood_each, n_lm_tr, n_lm_te = 12, 6, 8, 8, 6, 6
    else:
        n_tr_each, n_va_each, n_id_each, n_ood_each, n_lm_tr, n_lm_te = 120, 24, 48, 48, 24, 24

    tr_a = tuple(
        _to_apex(t, domain="a", split="train_tasks")
        for t in _unique_items(lambda i, s: _make_arith_task(i, s, prefix="tb"), "train_tasks", n_tr_each, 0, used)
    )
    va_a = tuple(
        _to_apex(t, domain="a", split="val_tasks")
        for t in _unique_items(lambda i, s: _make_arith_task(i, s, prefix="tb"), "val_tasks", n_va_each, 600, used)
    )
    id_a = tuple(
        _to_apex(t, domain="a", split="heldout_id_test")
        for t in _unique_items(lambda i, s: _make_arith_task(i, s, prefix="tb"), "heldout_id_test", n_id_each, 1200, used)
    )

    tr_b = tuple(
        _to_apex(t, domain="b", split="train_tasks")
        for t in _unique_items(lambda i, s: _make_code_task(i, s, prefix="tb"), "train_tasks", n_tr_each, 0, used)
    )
    va_b = tuple(
        _to_apex(t, domain="b", split="val_tasks")
        for t in _unique_items(lambda i, s: _make_code_task(i, s, prefix="tb"), "val_tasks", n_va_each, 600, used)
    )
    id_b = tuple(
        _to_apex(t, domain="b", split="heldout_id_test")
        for t in _unique_items(lambda i, s: _make_code_task(i, s, prefix="tb"), "heldout_id_test", n_id_each, 1200, used)
    )

    train_tasks = tuple(x for pair in zip(tr_a, tr_b, strict=True) for x in pair)
    val_tasks = tuple(x for pair in zip(va_a, va_b, strict=True) for x in pair)
    heldout_id_test = tuple(x for pair in zip(id_a, id_b, strict=True) for x in pair)

    # Unseen OOD Domain C: 48 FSM + 48 Boolean = 96 tasks (strictly isolated from Domain A & B!)
    ood_fsm = tuple(
        _to_apex(t, domain="c", split="heldout_ood_test")
        for t in _unique_items(lambda i, s: _make_fsm_task(i, s, prefix="tb"), "heldout_ood_test", n_ood_each, 0, used)
    )
    ood_bool = tuple(
        _to_apex(t, domain="c", split="heldout_ood_test")
        for t in _unique_items(lambda i, s: _make_bool_task(i, s, prefix="tb"), "heldout_ood_test", n_ood_each, 0, used)
    )
    heldout_ood_test = tuple(x for pair in zip(ood_fsm, ood_bool, strict=True) for x in pair)

    # Disjoint EN+ZH LM anchors (24 train / 24 test) from _CURATED_PROSE_BANK (64 unique paragraphs).
    # Split EN (indices 0..31) and ZH (indices 32..63) evenly: 12 EN + 12 ZH per split.
    en_bank = _CURATED_PROSE_BANK[:32]
    zh_bank = _CURATED_PROSE_BANK[32:64]
    lm_train_raw = en_bank[: n_lm_tr // 2] + zh_bank[: n_lm_tr - (n_lm_tr // 2)]
    lm_test_raw = en_bank[16 : 16 + (n_lm_te // 2)] + zh_bank[16 : 16 + (n_lm_te - (n_lm_te // 2))]

    lm_anchor_train = tuple(
        ApexTask(
            id=f"tb-lm-train-{i:02d}-{lbl}",
            domain="lm",
            split="lm_anchor_train",
            prompt=txt,
            answer="",
            answer_style="lm",
            content=txt,
            source="Curated EN/ZH public-domain & scientific prose (disjoint from 4 locked .md docs).",
        )
        for i, (lbl, txt) in enumerate(lm_train_raw)
    )
    lm_anchor_test = tuple(
        ApexTask(
            id=f"tb-lm-test-{i:02d}-{lbl}",
            domain="lm",
            split="lm_anchor_test",
            prompt=txt,
            answer="",
            answer_style="lm",
            content=txt,
            source="Curated EN/ZH public-domain & scientific prose (disjoint from 4 locked .md docs).",
        )
        for i, (lbl, txt) in enumerate(lm_test_raw)
    )

    splits = {
        "train_tasks": train_tasks,
        "val_tasks": val_tasks,
        "heldout_id_test": heldout_id_test,
        "heldout_ood_test": heldout_ood_test,
        "lm_anchor_train": lm_anchor_train,
        "lm_anchor_test": lm_anchor_test,
    }
    overlap_audit = verify_zero_overlap_splits(splits)
    manifest = _split_manifest(splits)
    return MixedDatasetBundle(
        train_tasks=train_tasks,
        val_tasks=val_tasks,
        heldout_id_test=heldout_id_test,
        heldout_ood_test=heldout_ood_test,
        lm_anchor_train=lm_anchor_train,
        lm_anchor_test=lm_anchor_test,
        anchor_ratio=float(anchor_ratio),
        overlap_audit=overlap_audit,
        split_manifest=manifest,
    )


# ---------------------------------------------------------------------------
# Track C Dataset: 1,024 train (716 task + 308 LM) / 128 val / 128 test (96 task + 32 LM)
# ---------------------------------------------------------------------------

def _make_student_friendly_arith(index: int, split: str) -> ScaleupTask:
    # Clean, systematic small-to-medium integer arithmetic so 13.71M scratch student can learn true rules!
    style = index % 4
    k = index // 4
    if style == 0:
        a = 1 + (k * 7 + 3) % 25
        b = 1 + (k * 11 + 5) % 19
        prompt = f"What is {a} + {b}? Reply with ONLY the integer."
        ans = str(a + b)
        content = f"tc_a0:{a}+{b}"
    elif style == 1:
        a = 10 + (k * 9 + 2) % 30
        b = 1 + (k * 5 + 1) % 15
        prompt = f"What is {a} - {b}? Reply with ONLY the integer."
        ans = str(a - b)
        content = f"tc_a1:{a}-{b}"
    elif style == 2:
        a = 5 + (k * 13 + 1) % 41
        mod = 3 + (k % 7)
        prompt = f"What is {a} % {mod}? Reply with ONLY the integer."
        ans = str(a % mod)
        content = f"tc_a2:{a}%{mod}"
    else:
        a = 2 + (k * 3 + 1) % 11
        b = 2 + (k * 7 + 2) % 9
        prompt = f"What is {a} * {b}? Reply with ONLY the integer."
        ans = str(a * b)
        content = f"tc_a3:{a}*{b}"
    return ScaleupTask(
        id=f"tc-arith-{split}-{index:04d}",
        domain="arith",
        split=split,
        prompt=prompt,
        answer=ans,
        answer_style="int",
        content=content,
        source="Deterministic integer arithmetic for distillation scale-up.",
        kind="task",
    )


def build_track_c_dataset(*, quick: bool = False) -> tuple[dict[str, tuple[ScaleupTask, ...]], dict[str, object]]:
    """Build strictly 0-overlap Track C splits: 1,024 train (716 task + 308 LM), 128 val, 128 test (96 task + 32 LM)."""
    used: set[str] = set()
    if quick:
        n_tr_task_each = 11  # 44 tasks
        n_tr_lm = 20         # 64 train total
        n_va_task_each = 3   # 12 tasks
        n_va_lm = 4          # 16 val total
        n_te_task_each = 3   # 12 tasks
        n_te_lm = 4          # 16 test total
    else:
        n_tr_task_each = 179  # 179 * 4 = 716 tasks (~70%)
        n_tr_lm = 308         # 716 + 308 = 1,024 train total
        n_va_task_each = 24   # 24 * 4 = 96 tasks
        n_va_lm = 32          # 96 + 32 = 128 val total
        n_te_task_each = 24   # 24 * 4 = 96 tasks
        n_te_lm = 32          # 96 + 32 = 128 test total

    # Tasks across 4 families (strictly disjoint start indices + global `used` dedup set)
    tr_a = _unique_items(_make_student_friendly_arith, "train", n_tr_task_each, 0, used)
    va_a = _unique_items(_make_student_friendly_arith, "val", n_va_task_each, 1000, used)
    te_a = _unique_items(_make_student_friendly_arith, "test", n_te_task_each, 2000, used)

    tr_c = _unique_items(lambda i, s: _make_code_task(i, s, prefix="tc"), "train", n_tr_task_each, 0, used)
    va_c = _unique_items(lambda i, s: _make_code_task(i, s, prefix="tc"), "val", n_va_task_each, 1000, used)
    te_c = _unique_items(lambda i, s: _make_code_task(i, s, prefix="tc"), "test", n_te_task_each, 2000, used)

    tr_b = _unique_items(lambda i, s: _make_bool_task(i, s, prefix="tc"), "train", n_tr_task_each, 0, used)
    va_b = _unique_items(lambda i, s: _make_bool_task(i, s, prefix="tc"), "val", n_va_task_each, 220, used)
    te_b = _unique_items(lambda i, s: _make_bool_task(i, s, prefix="tc"), "test", n_te_task_each, 280, used)

    tr_f = _unique_items(lambda i, s: _make_fsm_task(i, s, prefix="tc"), "train", n_tr_task_each, 0, used)
    va_f = _unique_items(lambda i, s: _make_fsm_task(i, s, prefix="tc"), "val", n_va_task_each, 220, used)
    te_f = _unique_items(lambda i, s: _make_fsm_task(i, s, prefix="tc"), "test", n_te_task_each, 280, used)

    def _interleave(*groups: tuple) -> tuple[ScaleupTask, ...]:
        max_len = max(len(g) for g in groups)
        out = []
        for i in range(max_len):
            for g in groups:
                if i < len(g):
                    out.append(g[i])
        return tuple(out)

    train_tasks = _interleave(tr_a, tr_c, tr_b, tr_f)
    val_tasks = _interleave(va_a, va_c, va_b, va_f)
    test_tasks = _interleave(te_a, te_c, te_b, te_f)

    # Curated 64 prose paragraphs -> 32 val_lm (16 EN + 16 ZH) and 32 test_lm (16 EN + 16 ZH)
    en_bank = _CURATED_PROSE_BANK[:32]
    zh_bank = _CURATED_PROSE_BANK[32:64]
    val_lm_pairs = en_bank[: n_va_lm // 2] + zh_bank[: n_va_lm - (n_va_lm // 2)]
    test_lm_pairs = en_bank[16 : 16 + (n_te_lm // 2)] + zh_bank[16 : 16 + (n_te_lm - (n_te_lm // 2))]

    val_lm_list: list[ScaleupTask] = []
    for i, (lbl, txt) in enumerate(val_lm_pairs):
        used.add(normalize_text_key(txt))
        val_lm_list.append(
            ScaleupTask(
                id=f"tc-lm-val-{i:03d}-{lbl}",
                domain="lm",
                split="val",
                prompt=txt,
                answer="",
                answer_style="lm",
                content=txt,
                source="Curated EN/ZH prose (disjoint from train & 4 locked .md docs).",
                kind="lm",
            )
        )
    test_lm_list: list[ScaleupTask] = []
    for i, (lbl, txt) in enumerate(test_lm_pairs):
        used.add(normalize_text_key(txt))
        test_lm_list.append(
            ScaleupTask(
                id=f"tc-lm-test-{i:03d}-{lbl}",
                domain="lm",
                split="test",
                prompt=txt,
                answer="",
                answer_style="lm",
                content=txt,
                source="Curated EN/ZH prose (disjoint from train & 4 locked .md docs).",
                kind="lm",
            )
        )

    # 308 unique natural EN & ZH prose paragraphs for train_lm (strictly disjoint from val_lm & test_lm!)
    train_lm_raw = _generate_extra_lm_paragraphs(n_tr_lm, used)
    train_lm = tuple(
        ScaleupTask(
            id=f"tc-lm-train-{i:03d}-{lbl}",
            domain="lm",
            split="train",
            prompt=txt,
            answer="",
            answer_style="lm",
            content=txt,
            source="Deterministic EN/ZH scientific & engineering prose (disjoint from val/test & 4 locked .md docs).",
            kind="lm",
        )
        for i, (lbl, txt) in enumerate(train_lm_raw)
    )
    val_lm = tuple(val_lm_list)
    test_lm = tuple(test_lm_list)

    train_all = train_tasks + train_lm
    val_all = val_tasks + val_lm
    test_all = test_tasks + test_lm

    overlap_audit = verify_zero_overlap_splits({"train": train_all, "val": val_all, "test": test_all})
    audit = {
        **overlap_audit,
        "breakdown": {
            "train_tasks": len(train_tasks),
            "train_lm": len(train_lm),
            "val_tasks": len(val_tasks),
            "val_lm": len(val_lm),
            "test_tasks": len(test_tasks),
            "test_lm": len(test_lm),
        },
        "manifest": _split_manifest({"train": train_all, "val": val_all, "test": test_all}),
    }
    return {
        "train": train_all,
        "train_tasks": train_tasks,
        "train_lm": train_lm,
        "val": val_all,
        "val_tasks": val_tasks,
        "val_lm": val_lm,
        "test": test_all,
        "test_tasks": test_tasks,
        "test_lm": test_lm,
    }, audit


# ---------------------------------------------------------------------------
# Track D Dataset: Reuse #28 Domain A/B/LM + 5x Larger Harder Unseen Domain C
# ---------------------------------------------------------------------------

def _make_harder_domain_c(index: int, split: str) -> RSITask:
    """Harder unseen OOD Domain C: 3-step FSM + 4-var compound boolean + 2-step modular recurrence."""
    family = index % 3
    k = index // 3
    if family == 0:
        # 3-step 4-state cyclic FSM with dual-mode steps + optional reflection
        states = ("A", "B", "C", "D")
        s0 = states[k % 4]
        g1 = (k // 4) % 2
        g2 = (k // 8) % 2
        g3 = (k // 16) % 2
        step_pairs = ((1, 2), (1, 3), (2, 1), (2, 3), (3, 1), (3, 2))
        step1, step0 = step_pairs[(k // 32) % len(step_pairs)]
        idx = states.index(s0)
        for g in (g1, g2, g3):
            idx = (idx + (step1 if g == 1 else step0)) % 4
        ans = states[idx]
        prompt = (
            f"State cycle: A -> B -> C -> D -> A.\n"
            f"Rule: signal 1 moves +{step1} steps; signal 0 moves +{step0} steps.\n"
            f"Start at {s0}. Apply 3 signals [{g1}, {g2}, {g3}] in order.\n"
            f"Reply with ONLY the final state letter (A, B, C, or D)."
        )
        content = f"hard_c_fsm3:{s0}:{step1}:{step0}:{g1}{g2}{g3}"
        style = "state"
    elif family == 1:
        # 4-variable compound boolean logic with XOR / AND / OR / NOT
        p = bool((k >> 0) & 1)
        q = bool((k >> 1) & 1)
        r = bool((k >> 2) & 1)
        s = bool((k >> 3) & 1)
        rule_id = (k >> 4) % 12
        rules = [
            ("((P XOR Q) AND (NOT R)) OR (Q AND S)", ((p ^ q) and (not r)) or (q and s)),
            ("(P AND (NOT Q)) XOR (R OR S)", (p and (not q)) ^ (r or s)),
            ("((P OR R) AND (NOT S)) XOR Q", ((p or r) and (not s)) ^ q),
            ("(NOT (P AND Q)) AND (R XOR S)", (not (p and q)) and (r ^ s)),
            ("((P XOR S) OR Q) AND (NOT R)", ((p ^ s) or q) and (not r)),
            ("(P AND R) XOR ((NOT Q) AND S)", (p and r) ^ ((not q) and s)),
            ("((NOT P) OR (Q AND R)) XOR S", ((not p) or (q and r)) ^ s),
            ("(P OR (Q XOR R)) AND (NOT S)", (p or (q ^ r)) and (not s)),
            ("((P AND S) XOR Q) OR (NOT R)", ((p and s) ^ q) or (not r)),
            ("(NOT (Q OR R)) XOR (P AND S)", (not (q or r)) ^ (p and s)),
            ("((P XOR Q) AND (R XOR S))", (p ^ q) and (r ^ s)),
            ("((P OR Q) XOR (R AND S))", (p or q) ^ (r and s)),
        ]
        expr, out = rules[rule_id]
        ans = "TRUE" if out else "FALSE"
        prompt = (
            f"Evaluate the 4-variable boolean formula: {expr}.\n"
            f"Given P={str(p).upper()}, Q={str(q).upper()}, R={str(r).upper()}, S={str(s).upper()}.\n"
            f"Reply with ONLY TRUE or FALSE."
        )
        content = f"hard_c_bool4:{rule_id}:{int(p)}{int(q)}{int(r)}{int(s)}"
        style = "bool"
    else:
        # 2-step modular state arithmetic recurrence
        primes = (7, 9, 11, 13)
        p_mod = primes[k % len(primes)]
        v0 = 2 + (k * 5 + 1) % (p_mod - 1)
        m1 = 2 + (k // 4) % 3
        c1 = 1 + (k * 3 + 2) % 5
        c2 = 2 + (k * 7 + 1) % 6
        v1 = (v0 * m1 + c1) % p_mod
        v2 = (v1 * 2 + c2) % p_mod
        ans = str(v2)
        prompt = (
            f"Compute the 2-step modular recurrence:\n"
            f"Start v = {v0}.\n"
            f"Step 1: v = (v * {m1} + {c1}) % {p_mod}.\n"
            f"Step 2: v = (v * 2 + {c2}) % {p_mod}.\n"
            f"Reply with ONLY the final integer v."
        )
        content = f"hard_c_mod2:{v0}:{m1}:{c1}:{c2}:{p_mod}"
        style = "int"

    return RSITask(
        id=f"hardc-{split}-{index:03d}",
        domain="c",
        split=split,
        prompt=prompt,
        answer=ans,
        answer_style=style,
        content=content,
        source="Harder 5x unseen OOD Domain C: 3-step FSM, 4-var compound boolean, and 2-step modular recurrence.",
    )


def build_track_d_harder_c_dataset(*, quick: bool = False) -> tuple[dict[str, tuple[RSITask, ...]], dict[str, object]]:
    """Reuse #28 Domain A/B/LM splits and replace Domain C with 5x larger harder OOD Domain C (24/24/60)."""
    base = build_rsi_tasks(quick=quick)
    used: set[str] = set()
    # Reserve all non-Domain-C normalized strings to guarantee global zero overlap
    for name, tasks in base.items():
        if name.startswith("domain_c_"):
            continue
        for t in tasks:
            used.add(normalize_text_key(t.prompt))
            used.add(normalize_text_key(t.content))

    if quick:
        n_sup, n_ver, n_test = 6, 6, 12
    else:
        n_sup, n_ver, n_test = 24, 24, 60

    splits = dict(base)
    splits["domain_c_support"] = _unique_items(_make_harder_domain_c, "domain_c_support", n_sup, 0, used)
    splits["domain_c_verify"] = _unique_items(_make_harder_domain_c, "domain_c_verify", n_ver, 300, used)
    splits["domain_c_test"] = _unique_items(_make_harder_domain_c, "domain_c_test", n_test, 700, used)

    audit = audit_task_partitions(splits)
    return splits, audit
