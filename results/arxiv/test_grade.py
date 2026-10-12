# -*- coding: utf-8 -*-
# 直接加载仓库里 bench.py 的 grade/norm/extract 函数，用原始字符串避免转义干扰
import warnings
warnings.filterwarnings("ignore")

src = open(r"C:\20260909_Repositories\20260909_Local_LLM\code\bench.py", encoding="utf-8").read()
src = src.replace("import requests", "")
mod = {}
exec(compile(src, "bench.py", "exec"), mod)
grade, norm = mod["grade"], mod["norm"]
extract_boxed, last_number = mod["extract_boxed"], mod["last_number"]

FRAC = r"\frac{1}{2}"      # LaTeX 分数
DFRAC = r"\dfrac{3}{4}"
TEXTEVEN = r"\text{even}"
CIRC = r"90^\circ"
BOXED_FRAC = r"所以答案是 \boxed{\frac{1}{2}}。"
BOXED_TWICE = r"先试 \boxed{7}，不对，应该是 \boxed{9}"
BOXED_BROKEN = r"最终 \boxed{42"   # 少了右括号的残缺输出

print("== 归一化 norm() ==")
for s in [FRAC, TEXTEVEN, "$1,234$", "5.", "0.5", CIRC]:
    print(f"  {s!r:20} -> {norm(s)!r}")

print("== grade() 四层对比，逐层实测 ==")
cases = [
    ("0.5", "1/2", "第2层数值: 小数 vs 斜杠分数"),
    ("1/2", "0.5", "第3层Fraction: 反方向"),
    (FRAC, "0.5", "LaTeX分数 vs 小数"),
    (FRAC, FRAC, "两边同格式(第1层字符串)"),
    ("2,000", "2000", "第1层: 千分位逗号已在norm去掉"),
    (TEXTEVEN, "even", r"\text{} 包裹应在norm剥掉"),
    ("0.3333", "1/3", "近似值不应算对"),
    ("3.1415926", "3.14159265", "1e-6容差内的近似"),
    ("5.", "5", "尾随句点"),
    ("90", CIRC, "答案不带单位 vs 标准答案带单位"),
    (DFRAC, "0.75", r"\dfrac 变体"),
    ("x=5", "5", "带 x= 前缀"),
    ("7/4", "1.75", "假分数"),
    ("-3", "-3.0", "负数整型/浮点"),
]
for p, g, note in cases:
    print(f"  {p!r:16} vs {g!r:14} -> {str(grade(p, g)):5} | {note}")

print("== 提取 extract_boxed / last_number ==")
print(f"  boxed里嵌套分数: {extract_boxed(BOXED_FRAC)!r}")
print(f"  多个boxed取最后: {extract_boxed(BOXED_TWICE)!r}")
print(f"  残缺boxed:       {extract_boxed(BOXED_BROKEN)!r}")
print(f"  完全没有boxed:   {extract_boxed('所以答案就是 42')!r}  (None,由last_number兜底)")
print(f"  last_number兜底残缺boxed: {last_number(BOXED_BROKEN.split(chr(92)+'boxed')[-1])!r}")

print("== sympy 层健康检查 ==")
try:
    from sympy.parsing.latex import parse_latex
    r = parse_latex(FRAC)
    print(f"  parse_latex({FRAC!r}) = {r}")
    print("  equals 测试:", parse_latex("1/2").equals(parse_latex("0.5")))
except Exception as e:
    print(f"  parse_latex 不可用: {type(e).__name__}: {str(e)[:120]}")
