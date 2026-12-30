# -*- coding: utf-8 -*-
"""小说简介的写作手法特征提取。

设计原则：只使用简介正文文本，不使用阅读量、榜单、字数、作者等任何事后信息，
因此同一套特征可直接用于训练与预测新简介。
"""
import re
import numpy as np
import jieba
from scipy.sparse import hstack, csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

jieba.setLogLevel(20)

LABEL_NAMES = {0: "小火", 1: "中火", 2: "大火"}

# 各类写作手法词典（按出现次数 / 每百字归一化）
LEXICONS = {
    "冲突危机": [
        "杀", "死", "血", "战", "灭", "追杀", "背叛", "陷害", "惨", "危", "绝境",
        "复仇", "报仇", "抢夺", "逼", "囚", "屠", "尸", "鬼", "诡异", "恐怖",
        "惊悚", "灭门", "失踪", "阴谋", "暗杀", "覆灭", "厮杀", "屠杀", "灾难",
        "危机", "悬赏", "围剿", "失手", "遇害", "被害", "坠", "废物", "欺辱",
    ],
    "情绪张力": [
        "怒", "恨", "痛", "绝望", "疯狂", "咆哮", "颤抖", "冰冷", "惊恐", "不甘",
        "屈辱", "恐惧", "悲愤", "狠", "怨", "悔", "泪", "嘶吼", "凄",
        "咬牙", "暴怒", "心碎", "窒息",
    ],
    "悬念反转": [
        "秘密", "真相", "竟然", "原来", "却不知", "谁也没想到", "谁也不知道",
        "幕后", "身份", "隐藏", "揭开", "谜", "未知", "谜底", "竟是", "居然",
        "本以为", "看似", "实则", "其实", "表面", "反常", "离奇", "莫名",
        "不知道", "并非", "直到", "突然", "忽然", "意想不到", "大跌眼镜",
    ],
    "爽点承诺": [
        "系统", "金手指", "无敌", "打脸", "逆袭", "崛起", "碾压", "反杀", "升级",
        "变强", "横扫", "称霸", "神级", "开局", "觉醒", "天赋", "外挂", "暴富",
        "巅峰", "最强", "第一", "吊打", "秒杀", "披荆斩棘", "步步登高", "权倾",
        "独霸", "无敌流", "爽", "疯涨", "连连", "财务自由", "踩", "翻盘",
    ],
    "世界观设定": [
        "世界", "大陆", "都市", "星际", "末世", "修仙", "武道", "宗门", "家族",
        "朝廷", "王朝", "异能", "灵气", "复苏", "副本", "游戏", "舰队", "学院",
        "帝国", "星球", "妖", "魔", "神明", "法则", "境界", "古人", "现代",
        "古代", "民国", "娱乐圈", "职场", "校园", "宫廷", "江湖",
    ],
    "人设身份": [
        "主角", "宿主", "穿越者", "重生", "少女", "少年", "总裁", "王爷",
        "将军", "局长", "医生", "老师", "女儿", "儿子", "太子", "反派",
        "炮灰", "赘婿", "老公", "妻子", "千金", "小姐", "少爷", "兵王",
        "特种兵", "董事长", "律师", "侦探", "学生", "公主",
        "皇后", "妖王", "师尊", "掌门", "凡人", "废柴", "普通人",
    ],
    "叙事转折": [
        "于是", "从此", "当", "然而", "可就", "就在", "此时", "下一刻",
        "随后", "一步步", "逐渐", "终于", "拉开序幕", "就此", "卷入", "掀起",
        "将", "即将", "便", "竟", "却", "直到有一天", "从这一刻起", "一场",
    ],
    "目标动机": [
        "为了", "想要", "决定", "必须", "发誓", "立誓", "夺回", "寻找",
        "保护", "活下去", "生存", "登顶", "查明", "查出", "逆天改命", "改写",
        "不再", "誓要", "目标", "计划", "守护",
    ],
    "题材标签": [
        "重生", "穿越", "系统", "无CP", "1v1", "单女主", "多女主", "无女主",
        "爽文", "悬疑", "灵异", "脑洞", "搞笑轻松", "甜宠", "虐恋", "群像",
        "升级流", "开局", "无敌", "末世", "盗墓", "无限流", "基建", "种田",
        "宫斗", "宅斗", "职场", "复仇", "真假千金", "团宠", "马甲", "反派",
        "病娇", "冰山", "魂穿", "玄幻", "都市", "言情", "科幻", "女强",
        "年代", "穿书", "修仙", "系统流", "幕后", "领主", "侦探", "推理",
    ],
    "读者话术": [
        "且看", "敬请期待", "欢迎", "收藏", "书友", "各位", "请看", "本书",
        "本故事纯属虚构", "如有雷同", "作者", "日更", "稳定", "更新", "包涵",
        "勿喷", "ps", "PS", "注：", "温馨提示", "新人",
    ],
}

# 手动构建，避免词典顺序变化
CRAFT_FEATURE_NAMES = [
    "字数", "字数对数", "行数", "平均行字数", "最长行字数", "短行比例",
    "方括号数", "方括号字数占比", "以方括号开头", "首个方括号长度",
    "叹号每百字", "问号每百字", "省略号每百字", "句号每百字", "逗号每百字",
    "冒号每百字", "引号每百字", "数字每百字",
    "首行字数", "首段独特字比例", "首60字冲突悬念密度", "首60字有问号",
    "首60字有叹号", "首60字有转折", "首60字有系统/金手指",
    "句数", "平均句长", "行字数标准差", "独特字比例", "独特词比例",
    "有对话行", "有作者附注", "有免责声明", "有方括号题材标签", "有明确目标",
    "有反差设定", "有升级路径词", "有数字承诺",
] + [f"{name}_每百字" for name in LEXICONS] + [f"{name}_出现" for name in LEXICONS]

# 用于给预测结果提供人类可读解读的重点手法
HUMAN_READABLE = [
    "首60字冲突悬念密度", "首60字有转折", "首60字有系统/金手指",
    "有方括号题材标签", "有明确目标", "有反差设定", "有升级路径词",
    "有作者附注", "字数", "独特词比例", "短行比例",
] + [f"{name}_每百字" for name in ["冲突危机", "情绪张力", "悬念反转", "爽点承诺", "世界观设定", "叙事转折", "题材标签", "读者话术"]]


def clean_text(text: str) -> str:
    text = "" if text is None else str(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\u3000]+", " ", text)
    return text.strip()


def words_for_tfidf(text: str) -> str:
    """中文分词后供词级 TF-IDF 使用。"""
    return " ".join(jieba.lcut(clean_text(text)))


def _count_lexicon(text: str, words: list[str]) -> int:
    total = 0
    for w in words:
        if re.fullmatch(r"[\u4e00-\u9fff]+", w):
            total += text.count(w)
        else:
            total += len(re.findall(re.escape(w), text, flags=re.IGNORECASE))
    return total


def craft_features(text: str) -> dict[str, float]:
    t = clean_text(text)
    n = max(len(t), 1)
    per100 = lambda x: 100.0 * x / n
    lines = [ln.strip() for ln in t.split("\n") if ln.strip()]
    line_lens = np.array([len(ln) for ln in lines], dtype=float) if lines else np.array([0.0])
    first60 = t[:60]
    first_line = lines[0] if lines else ""
    brackets = re.findall(r"【(.*?)】", t, flags=re.S)
    sentences = [s for s in re.split(r"[。！？!?…]+", t) if s.strip()]
    sent_lens = np.array([len(s) for s in sentences], dtype=float) if sentences else np.array([0.0])
    tokens = [w for w in jieba.lcut(t) if re.search(r"[\u4e00-\u9fffA-Za-z0-9]", w)]
    unique_chars = len(set(re.findall(r"[\u4e00-\u9fff]", t)))
    cjk_chars = len(re.findall(r"[\u4e00-\u9fff]", t)) or 1

    lex_counts = {name: _count_lexicon(t, words) for name, words in LEXICONS.items()}
    f = {
        "字数": len(t),
        "字数对数": np.log1p(len(t)),
        "行数": len(lines),
        "平均行字数": float(line_lens.mean()),
        "最长行字数": float(line_lens.max()),
        "短行比例": float((line_lens <= 15).mean()),
        "方括号数": len(brackets),
        "方括号字数占比": sum(len(b) for b in brackets) / n,
        "以方括号开头": float(t.startswith("【")),
        "首个方括号长度": len(brackets[0]) if brackets else 0,
        "叹号每百字": per100(t.count("！") + t.count("!")),
        "问号每百字": per100(t.count("？") + t.count("?")),
        "省略号每百字": per100(t.count("……") * 2 + t.count("...")),
        "句号每百字": per100(t.count("。")),
        "逗号每百字": per100(t.count("，") + t.count(",")),
        "冒号每百字": per100(t.count("：") + t.count(":")),
        "引号每百字": per100(t.count("“") + t.count("”") + t.count('"')),
        "数字每百字": per100(len(re.findall(r"\d", t))),
        "首行字数": len(first_line),
        "首段独特字比例": len(set(first_line)) / max(len(first_line), 1),
        "首60字冲突悬念密度": (_count_lexicon(first60, LEXICONS["冲突危机"])
                          + _count_lexicon(first60, LEXICONS["悬念反转"])
                          + _count_lexicon(first60, LEXICONS["爽点承诺"])) / 10.0,
        "首60字有问号": float("？" in first60 or "?" in first60),
        "首60字有叹号": float("！" in first60 or "!" in first60),
        "首60字有转折": float(any(k in first60 for k in ["然而", "可就", "却", "但", "本以为", "直到", "突然", "没想到", "谁知"])),
        "首60字有系统/金手指": float(any(k in first60 for k in ["系统", "金手指", "外挂", "觉醒", "重生", "穿越", "开局"])),
        "句数": len(sentences),
        "平均句长": float(sent_lens.mean()),
        "行字数标准差": float(line_lens.std()),
        "独特字比例": unique_chars / cjk_chars,
        "独特词比例": len(set(tokens)) / max(len(tokens), 1),
        "有对话行": float(any("“" in ln or '"' in ln for ln in lines)),
        "有作者附注": float(bool(re.search(r"(ps|PS|作者有话|本书|日更|稳定更新|包涵|勿喷|请多包涵|不太会|新书)", t))),
        "有免责声明": float("纯属虚构" in t or "如有雷同" in t),
        "有方括号题材标签": float(any(x in " ".join(brackets) for x in LEXICONS["题材标签"])),
        "有明确目标": float(any(k in t for k in ["为了", "发誓", "夺回", "查明", "保护", "活下去", "报仇", "复仇", "登顶", "改命"])),
        "有反差设定": float(any(k in t for k in ["本以为", "看似", "实则", "其实", "表面", "谁也没想到", "谁也不知道", "却不知", "竟然"])),
        "有升级路径词": float(any(k in t for k in ["一步步", "逐渐", "不断", "获得", "叠加", "升级", "变强", "进化", "觉醒", "晋升"])),
        "有数字承诺": float(bool(re.search(r"[一二三四五六七八九十百千万\d]+年|[一二三四五六七八九十百千万\d]+天|三年|五年|十年", t))),
    }
    for name, cnt in lex_counts.items():
        f[f"{name}_每百字"] = per100(cnt)
        f[f"{name}_出现"] = float(cnt > 0)

    return {k: float(f.get(k, 0.0)) for k in CRAFT_FEATURE_NAMES}


def craft_matrix(texts) -> np.ndarray:
    return np.array([list(craft_features(t).values()) for t in texts], dtype=float)


class SynopsisFeatures(BaseEstimator, TransformerMixin):
    """把词级 TF-IDF、字级 n-gram TF-IDF 与写作手法特征拼成统一矩阵。"""

    def __init__(self, craft_weight=0.3, word_weight=1.0, char_weight=1.0,
                 tag_weight=0.5, word_max_features=12000, char_max_features=25000):
        self.craft_weight = craft_weight
        self.word_weight = word_weight
        self.char_weight = char_weight
        self.tag_weight = tag_weight
        self.word_max_features = word_max_features
        self.char_max_features = char_max_features

    def fit(self, X, y=None):
        texts = [clean_text(t) for t in X]
        self.word_vec_ = TfidfVectorizer(
            analyzer="word", tokenizer=str.split, token_pattern=None,
            preprocessor=None, lowercase=False, ngram_range=(1, 2), min_df=2,
            max_features=self.word_max_features, sublinear_tf=True,
        )
        self.char_vec_ = TfidfVectorizer(
            analyzer="char", ngram_range=(2, 4), min_df=3,
            max_features=self.char_max_features, sublinear_tf=True,
        )
        self.tag_vec_ = TfidfVectorizer(
            analyzer="char", ngram_range=(2, 3), min_df=2,
            max_features=3000, sublinear_tf=True,
        )
        self.word_vec_.fit([words_for_tfidf(t) for t in texts])
        self.char_vec_.fit(texts)
        self.tag_vec_.fit([" ".join(re.findall(r"【(.*?)】", t, flags=re.S)) for t in texts])
        self.scaler_ = StandardScaler().fit(craft_matrix(texts))
        return self

    def transform(self, X):
        texts = [clean_text(t) for t in X]
        parts = []
        if self.word_weight > 0:
            parts.append(self.word_vec_.transform([words_for_tfidf(t) for t in texts]) * self.word_weight)
        if self.char_weight > 0:
            parts.append(self.char_vec_.transform(texts) * self.char_weight)
        if self.tag_weight > 0:
            parts.append(self.tag_vec_.transform([" ".join(re.findall(r"【(.*?)】", t, flags=re.S)) for t in texts]) * self.tag_weight)
        if self.craft_weight > 0:
            craft = csr_matrix(self.scaler_.transform(craft_matrix(texts)) * self.craft_weight)
            parts.append(craft)
        return hstack(parts, format="csr")

    def feature_blocks(self):
        """返回各特征块的名称与列范围，用于解释预测结果。"""
        blocks = []
        offset = 0
        if self.word_weight > 0:
            names = list(self.word_vec_.get_feature_names_out())
            blocks.append(("word", names, offset, offset + len(names)))
            offset += len(names)
        if self.char_weight > 0:
            names = list(self.char_vec_.get_feature_names_out())
            blocks.append(("char", names, offset, offset + len(names)))
            offset += len(names)
        if self.tag_weight > 0:
            names = list(self.tag_vec_.get_feature_names_out())
            blocks.append(("tag", names, offset, offset + len(names)))
            offset += len(names)
        if self.craft_weight > 0:
            blocks.append(("craft", list(CRAFT_FEATURE_NAMES), offset, offset + len(CRAFT_FEATURE_NAMES)))
            offset += len(CRAFT_FEATURE_NAMES)
        return blocks
