"""Prompts, language names and output guards for HY-MT1.5.

Tencent publishes the prompts (https://github.com/Tencent-Hunyuan/HY-MT): the
Chinese instruction for any pair with Chinese on either side, the English one
otherwise, and no system prompt. Zero Qt, no I/O.
"""

from __future__ import annotations

import re

from vrcc.core.languages import Language

# VRCC display name -> (English name, Chinese name) as the model card lists
# them. Swedish, Norwegian, Danish, Finnish, Greek and Romanian are not among
# the model's 33 languages, so they are absent here.
HY_MT_LANGUAGES: dict[str, tuple[str, str]] = {
    "English": ("English", "英语"),
    "Japanese": ("Japanese", "日语"),
    "Korean": ("Korean", "韩语"),
    "Chinese Simplified": ("Chinese", "中文"),
    "Chinese Traditional": ("Traditional Chinese", "繁体中文"),
    "Spanish": ("Spanish", "西班牙语"),
    "French": ("French", "法语"),
    "German": ("German", "德语"),
    "Portuguese": ("Portuguese", "葡萄牙语"),
    "Russian": ("Russian", "俄语"),
    "Italian": ("Italian", "意大利语"),
    "Indonesian": ("Indonesian", "印尼语"),
    "Thai": ("Thai", "泰语"),
    "Vietnamese": ("Vietnamese", "越南语"),
    "Arabic": ("Arabic", "阿拉伯语"),
    "Hindi": ("Hindi", "印地语"),
    "Turkish": ("Turkish", "土耳其语"),
    "Polish": ("Polish", "波兰语"),
    "Dutch": ("Dutch", "荷兰语"),
    "Ukrainian": ("Ukrainian", "乌克兰语"),
    "Filipino": ("Filipino", "菲律宾语"),
    "Malay": ("Malay", "马来语"),
    "Czech": ("Czech", "捷克语"),
    "Hebrew": ("Hebrew", "希伯来语"),
}

_ZH_TEMPLATE = "将以下文本翻译为{target}，注意只需要输出翻译后的结果，不要额外解释：\n\n{text}"
_XX_TEMPLATE = (
    "Translate the following segment into {target}, without additional "
    "explanation.\n\n{text}"
)

# Greedy: the same input always gives the same line, and Tencent's published
# sampling arm scored slightly worse on the bench
# (benchmarks/MT.md on branch bench-hy-mt-nemotron).
SAMPLING = {"temperature": 0.0, "top_k": 1, "top_p": 1.0, "repeat_penalty": 1.0}

# A unit of up to 8 characters repeated five or more times in a row. Greedy
# decoding turns repeated interjections into one runaway word; three copies is
# what a real laugh or stutter keeps.
_RUNAWAY = re.compile(r"(.{1,8}?)\1{4,}", re.DOTALL)


def supports(lang: Language) -> bool:
    return lang.display in HY_MT_LANGUAGES


def _is_chinese(lang: Language) -> bool:
    return lang.display.startswith("Chinese")


def render_prompt(text: str, src: Language, tgt: Language) -> str:
    english, chinese = HY_MT_LANGUAGES[tgt.display]
    if _is_chinese(src) or _is_chinese(tgt):
        return _ZH_TEMPLATE.format(target=chinese, text=text)
    return _XX_TEMPLATE.format(target=english, text=text)


def max_tokens_for(text: str) -> int:
    """Output cap that leaves a faithful translation room but stops a model
    that answers instead of translating, or loops, within a caption's budget."""
    return min(256, 32 + 3 * len(text))


def _shrink(match: re.Match[str]) -> str:
    unit = match.group(1)
    # A repeated digit is a number such as 100000, not a loop.
    if any(ch.isdigit() for ch in unit):
        return match.group(0)
    return unit * 3


def collapse_runaway(text: str) -> str:
    return _RUNAWAY.sub(_shrink, text)
