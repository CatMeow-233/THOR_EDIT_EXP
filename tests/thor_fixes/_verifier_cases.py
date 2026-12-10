# -*- coding: utf-8 -*-
"""
兩支判定器（verl 與 inference）共用的回歸案例；兩支的 is_equiv 必須逐組給出相同結果。
(pred, gt)；gt 可以是整數（標準答案是整數 6 的情形）。
"""

# 必須判「不相等」：原本的開頭整數假陽性、甲的字母分支假陽性、乙的字母重排假陽性、空字串
FALSE_POSITIVES = [
    ("2\\sqrt{3}", "2\\sqrt{2}"),
    ("2", "2\\sqrt{2}"),
    ("10^{5}", "10^{3}"),
    ("2^{10}", "2^{11}"),
    ("3\\pi", "3"),
    ("1.5\\times10^{3}", "1.5\\times10^{4}"),
    ("5x", "5"),
    # 甲第 190／295 行字母分支重新打開的開頭整數假陽性
    ("2ab", "2ac"),
    ("3xy", "3xz"),
    ("2xy", "2xy+1"),
    ("2\\sqrt{3}\\text{ ft}", "2\\sqrt{2}"),
    ("2\\sqrt{3}\\text{ apples}", "2\\sqrt{2}"),
    ("5", "5\\sqrt{2}\\text{ ft}"),
    ("10^{5}\\text{ mm}", "10^{3}"),
    # normalize 把 \sqrt[3] 弄壞後 LaTeX 抽取失敗；若不限 LatexExtractionConfig，Expr 抽取只抓到開頭整數
    ("2\\sqrt[3]{3}", "2\\sqrt[3]{2}"),
    ("6\\sqrt[3]{2}", "6\\sqrt[3]{3}"),
    # 乙把純字母答案當成可交換乘積
    ("\\text{east}", "\\text{seat}"),
    ("east", "seat"),
    ("abc", "cab"),
    ("ABCD", "DCBA"),
    ("CAB", "ABC"),
    ("\\text{NO}", "\\text{ON}"),
    # 字串備援兩邊都被剝成空字串
    ("hours", "minutes"),
    ("\\$", "\\%"),
    ("", "\\text{ }"),
]

# 必須判「相等」：原本的假陰性（排版不同、parse 為空時沒走備援）與合併版新增的案例
FALSE_NEGATIVES = [
    ("\\dfrac{\\sqrt{3}}{2}", "\\frac{\\sqrt{3}}{2}"),
    ("\\sqrt3", "\\sqrt{3}"),
    ("\\sqrt{2}", "\\sqrt 2"),
    ("\\left(1,2\\right)", "(1,2)"),
    ("[-2,7]", "[-2, 7]"),
    ("\\{1,2\\}", "\\{1, 2\\}"),
    ("x^2+1", "x^2 + 1"),
    ("p-q", "p - q"),
    ("(-\\infty,3]", "(-\\infty, 3]"),
    ("\\frac{\\pi}{4}", "\\dfrac{\\pi}{4}"),
    ("(3,\\frac{\\pi}{2})", "\\left( 3, \\frac{\\pi}{2} \\right)"),
    # 字母分支的假陰性（審查 rv-tests-a）
    ("ab+c", "ab + c"),
    ("\\frac{ab}{2}", "\\frac{a b}{2}"),
    # 單一字母選項、純字母大小寫、矩陣字串結果、整數標準答案
    ("\\text{(A)}", "A"),
    ("\\text{East}", "east"),
    ("\\begin{pmatrix}1\\\\2\\end{pmatrix}", "\\begin{pmatrix} 1 \\\\ 2 \\end{pmatrix}"),
    ("6", 6),
    # verify(標準答案, 預測) 的參數順序：預測是區間、標準答案是不等式時判相等
    ("(-\\infty,2)", "x<2"),
    ("[2,\\infty)", "x\\ge2"),
]

# 必須維持的常見判定
UNCHANGED = [
    ("\\frac{1}{2}", "\\dfrac12", True),
    ("\\frac{1}{2}", "0.5", True),
    ("3", "3.0", True),
    ("100000", "100,000", True),
    ("12", "13", False),
    ("\\frac{1}{2}", "\\frac{1}{3}", False),
    ("\\sqrt{3}", "\\sqrt{2}", False),
    ("3 apples", "3", True),
    ("(1,2)", "(2,1)", False),
    ("(1,2]", "[1,2)", False),
    ("A", "B", False),
    ("2\\sqrt{3}", "\\sqrt{12}", True),
    ("10^{5}", "100000", True),
    ("x+1", "1+x", True),
    # 百分比：靠「字串備援先比原字串」（strip_string 去掉 \%）判對
    ("50\\%", "50", True),
    ("10\\%", "10", True),
]
