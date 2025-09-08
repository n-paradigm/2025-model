# -*- coding: utf-8 -*-
"""
用法一（最简单）：直接改 INPUT_PATH / OUTPUT_PATH 后运行
用法二（命令行）：python preprocess_nipt.py --input 附件.xlsx --output result.csv
"""

import re
import math
import argparse
from typing import Optional, Tuple, List
import pandas as pd

# === 1) 可能的列名映射（尽量兼容不同表头写法） ===
CANDIDATES = {
    "y_frac": [
        "Y染色体浓度", "Y 染色体浓度", "Y-染色体浓度", "Y染色体游离DNA片段的比例",
        "Y_fraction", "Y_fetal_fraction", "V", "y浓度", "Y浓度"
    ],
    "gest_age": [
        "孕妇本次检测时的孕周（周数+天数）", "孕妇本次检测时的孕周", "孕周（周数+天数）", "孕周",
        "孕周数", "孕周(周+天)", "J", "gestational_age", "gest_age"
    ],
    "bmi": [
        "孕妇BMI指标", "孕妇 BMI 指标", "BMI", "K", "bmi"
    ],
    # 可选：如果你希望保留样本ID，可打开以下映射
    "sample_id": [
        "样本序号", "样本ID", "样本编号", "A", "sample_id", "id"
    ],
}

# === 2) 孕周解析：支持 "12+3"、"12周3天"、"12w3d"、"12.5"（按0.5周=3.5天近似）等 ===
WEEK_PATTERNS = [
    re.compile(r"^\s*(\d+)\s*\+\s*(\d+)\s*$"),              # 12+3
    re.compile(r"^\s*(\d+)\s*周\s*(\d+)\s*天\s*$"),          # 12周3天
    re.compile(r"^\s*(\d+)\s*[wW]\s*(\d+)\s*[dD]?\s*$"),     # 12w3d / 12W3D / 12w3
    re.compile(r"^\s*(\d+)\s*周\s*$"),                       # 12周
    re.compile(r"^\s*(\d+)\s*[wW]\s*$"),                     # 12w
]

def parse_gestational_age(value) -> Tuple[Optional[float], Optional[int]]:
    """
    输入任意孕周表达，输出：(周数(小数), 总天数)
    失败返回 (None, None)
    """
    if value is None:
        return None, None

    # 直接数字：可能是周（小数），比如 12.5
    if isinstance(value, (int, float)) and not pd.isna(value):
        weeks = float(value)
        days_total = int(round(weeks * 7))
        return weeks, days_total

    s = str(value).strip()
    if not s:
        return None, None

    # 尝试几种常见格式
    for pat in WEEK_PATTERNS:
        m = pat.match(s)
        if m:
            if len(m.groups()) == 2:
                w = int(m.group(1))
                d = int(m.group(2))
            else:
                w = int(m.group(1))
                d = 0
            weeks = w + d / 7.0
            days_total = w * 7 + d
            return weeks, days_total

    # 兜底：小数周（如 "12.5周"）
    m = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*周?\s*$", s)
    if m:
        weeks = float(m.group(1))
        days_total = int(round(weeks * 7))
        return weeks, days_total

    # 兜底：像 "12/3" 或 "12-3"
    m = re.match(r"^\s*(\d+)\s*[/\-]\s*(\d+)\s*$", s)
    if m:
        w = int(m.group(1))
        d = int(m.group(2))
        weeks = w + d / 7.0
        days_total = w * 7 + d
        return weeks, days_total

    return None, None


def first_existing_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    """返回 df 中第一个存在的候选列名（大小写/空格不敏感匹配）"""
    # 预处理：建立不区分空格和大小写的映射
    norm = {re.sub(r"\s+", "", str(c)).lower(): c for c in df.columns}
    for c in candidates:
        key = re.sub(r"\s+", "", c).lower()
        if key in norm:
            return norm[key]
    return None


def extract_core_columns(df: pd.DataFrame) -> pd.DataFrame:
    """从单个 DataFrame 中提取核心列，返回标准化 DataFrame"""
    col_y = first_existing_column(df, CANDIDATES["y_frac"])
    col_g = first_existing_column(df, CANDIDATES["gest_age"])
    col_b = first_existing_column(df, CANDIDATES["bmi"])
    col_id = first_existing_column(df, CANDIDATES.get("sample_id", []))  # 可选

    # 如果关键列都没有，返回空
    if not any([col_y, col_g, col_b]):
        return pd.DataFrame()

    out = pd.DataFrame()

    if col_id:
        out["sample_id"] = df[col_id]
    elif "样本序号" in df.columns:
        out["sample_id"] = df["样本序号"]

    if col_y:
        out["y_fraction"] = pd.to_numeric(df[col_y], errors="coerce")

    if col_b:
        out["BMI"] = pd.to_numeric(df[col_b], errors="coerce")

    if col_g:
        weeks, days = [], []
        for v in df[col_g]:
            w, d = parse_gestational_age(v)
            weeks.append(w)
            days.append(d)
        out["gest_weeks"] = weeks
        out["gest_days_total"] = days
        out["gest_raw"] = df[col_g]  # 保留原始文本，便于核对

    # 丢弃全空行
    out = out.dropna(how="all")

    # 如果存在样本id且重复，保留首条
    if "sample_id" in out.columns:
        out = out.drop_duplicates(subset=["sample_id"])

    return out


def preprocess_excel(input_path: str) -> pd.DataFrame:
    """读取 Excel（支持多工作表），汇总提取后的数据"""
    xls = pd.ExcelFile(input_path)
    frames = []
    for sheet in xls.sheet_names:
        df = pd.read_excel(input_path, sheet_name=sheet)
        core = extract_core_columns(df)
        if not core.empty:
            core.insert(0, "sheet", sheet)
            frames.append(core)
    if frames:
        result = pd.concat(frames, ignore_index=True)
        # 可选：删除完全缺失关键字段的行
        if {"y_fraction", "gest_weeks", "BMI"}.issubset(result.columns):
            result = result.dropna(subset=["y_fraction", "gest_weeks", "BMI"], how="all")
        return result
    return pd.DataFrame(columns=["sheet", "sample_id", "y_fraction", "gest_weeks", "gest_days_total", "gest_raw", "BMI"])


def main():
    parser = argparse.ArgumentParser(description="从NIPT Excel中提取 Y浓度 / 孕周 / BMI")
    parser.add_argument("--input", "-i", default="附件.xlsx", help="输入Excel路径（默认：附件.xlsx）")
    parser.add_argument("--output", "-o", default="nipt_core_fields.csv", help="输出CSV路径（默认：nipt_core_fields.csv）")
    args = parser.parse_args()

    df = preprocess_excel(args.input)
    if df.empty:
        print("⚠️ 未从文件中识别到目标列，请检查表头命名是否与脚本候选一致。")
        print("可将表头改为包含：'Y染色体浓度'、'孕周'（周+天）或 '孕妇BMI指标' 等关键字。")
        return

    # 统一列顺序，存在则输出
    preferred_order = ["sheet", "sample_id", "y_fraction", "gest_weeks", "gest_days_total", "gest_raw", "BMI"]
    cols = [c for c in preferred_order if c in df.columns] + [c for c in df.columns if c not in preferred_order]
    df = df[cols]

    df.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"✅ 已导出：{args.output}，共 {len(df)} 条记录。")


if __name__ == "__main__":
    main()
