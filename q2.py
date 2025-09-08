import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score
import re
from itertools import combinations

# ==== 数据读取和预处理 ====
file_path = 'annex.xlsx'
sheet_name = '男胎检测数据'
data = pd.read_excel(file_path, sheet_name=sheet_name)
data = data[['孕妇代码', '体重', '身高', 'Y染色体浓度', '检测孕周']].dropna(subset=['体重', '身高', 'Y染色体浓度', '检测孕周'])

def week_str_to_float(week_str):
    match = re.match(r"(\d+)w\+(\d+)", str(week_str))
    if match:
        week = int(match.group(1))
        day = int(match.group(2))
        return week + day / 7.0    else:
        try:
            return float(week_str)
        except:
            return None

data['孕周数值'] = data['检测孕周'].apply(week_str_to_float)
data = data.dropna(subset=['孕周数值'])
data['BMI'] = data['体重'] / (data['身高'] / 100) ** 2
data['label'] = (data['Y染色体浓度'] >= 0.04).astype(int)

# ==== 稳健分割点搜索 ====
bmi_start = 20
bmi_end = 48
step = 1   # 你可以粗调大一点，比如2、4，再细调为1

candidate_points = list(range(bmi_start, bmi_end + 1, step))

best_acc = 0
best_cuts = None
combos = list(combinations(candidate_points, 4))  # 自动保证递增

print(f'将要搜索的分割点组合总数：{len(combos)}')

for idx, (c1, c2, c3, c4) in enumerate(combos):
    bins = [data['BMI'].min() - 1, c1, c2, c3, c4, data['BMI'].max() + 1]
    # 强保险：检查是否严格递增
    if not all(bins[i] < bins[i+1] for i in range(len(bins) - 1)):
        continue
    labels = [f'{bins[i]:.1f}≤BMI<{bins[i+1]:.1f}' for i in range(len(bins)-1)]
    data['BMI_group'] = pd.cut(data['BMI'], bins=bins, labels=labels, include_lowest=True, right=False)

    total_correct = 0
    total_samples = 0
    for group in labels:
        sub = data[data['BMI_group'] == group]
        if len(sub) < 5 or len(set(sub['label'])) < 2:
            continue
        X = sub[['BMI', '孕周数值']]
        y = sub['label']
        model = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42)
        model.fit(X, y)
        pred = model.predict(X)
        acc = accuracy_score(y, pred)
        total_correct += acc * len(y)
        total_samples += len(y)
    if total_samples > 0:
        weighted_acc = total_correct / total_samples
        if weighted_acc > best_acc:
            best_acc = weighted_acc
            best_cuts = (c1, c2, c3, c4)
    if idx % 5000 == 0:
        print(f"已搜索{idx}/{len(combos)}组, 当前最优分割点{best_cuts}, accuracy={best_acc:.4f}")

print(f"\n最佳分割点为：{best_cuts}, 对应加权全局accuracy为：{best_acc:.4f}")
