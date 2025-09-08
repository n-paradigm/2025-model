import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import re


# 读取Excel数据
def load_data(file_path):
    """加载男胎检测数据"""
    df = pd.read_excel(file_path, sheet_name='男胎检测数据')
    return df


# 解析孕周函数
def parse_gestation_week(week_str):
    """解析 '11w+6' 格式的孕周为数值（周）"""
    if pd.isna(week_str) or not isinstance(week_str, str):
        return None

    match = re.match(r'(\d+)w\+?(\d*)', week_str)
    if not match:
        return None

    weeks = int(match.group(1))
    days = int(match.group(2)) if match.group(2) else 0
    return weeks + days / 7


# 数据预处理
def preprocess_data(df):
    """数据预处理和清洗"""
    # 解析孕周
    df['gestationWeeks'] = df['检测孕周'].apply(parse_gestation_week)

    # 筛选有效数据
    valid_data = df[
        (df['Y染色体浓度'].notna()) &
        (df['孕妇BMI'].notna()) &
        (df['gestationWeeks'].notna())
        ].copy()

    return valid_data


# 分析每个孕妇的达标情况
def analyze_qualification_time(df):
    """分析每个孕妇的Y染色体浓度达标时间"""
    # 按孕妇代码分组
    women_data = []

    for code, group in df.groupby('孕妇代码'):
        # 按孕周排序
        group_sorted = group.sort_values('gestationWeeks')

        # 找到第一次达标的记录（≥4%）
        qualified_records = group_sorted[group_sorted['Y染色体浓度'] >= 0.04]

        if len(qualified_records) > 0:
            first_qualified_week = qualified_records.iloc[0]['gestationWeeks']
            first_qualified_concentration = qualified_records.iloc[0]['Y染色体浓度']
        else:
            first_qualified_week = None
            first_qualified_concentration = None

        # 获取基本信息
        first_record = group_sorted.iloc[0]

        women_data.append({
            'code': code,
            'bmi': first_record['孕妇BMI'],
            'age': first_record['年龄'],
            'height': first_record['身高'],
            'weight': first_record['体重'],
            'total_tests': len(group),
            'first_qualified_week': first_qualified_week,
            'first_qualified_concentration': first_qualified_concentration,
            'earliest_test_week': group_sorted['gestationWeeks'].min(),
            'latest_test_week': group_sorted['gestationWeeks'].max()
        })

    return pd.DataFrame(women_data)


# BMI分组
def create_bmi_groups(women_df):
    """按指定的BMI区间分组"""
    # 定义BMI分组
    bmi_groups = [
        {'name': 'BMI 20-30', 'min': 20, 'max': 30},
        {'name': 'BMI 30-31', 'min': 30, 'max': 31},
        {'name': 'BMI 31-33', 'min': 31, 'max': 33},
        {'name': 'BMI 33-35', 'min': 33, 'max': 35},
        {'name': 'BMI 35-48', 'min': 35, 'max': 48}
    ]

    # 只保留有达标记录的孕妇
    qualified_women = women_df[women_df['first_qualified_week'].notna()].copy()

    grouped_results = []

    for group in bmi_groups:
        # 筛选该BMI组的孕妇
        group_women = qualified_women[
            (qualified_women['bmi'] >= group['min']) &
            (qualified_women['bmi'] < group['max'])
            ]

        if len(group_women) > 0:
            qualification_weeks = group_women['first_qualified_week'].values

            group_stats = {
                'group_name': group['name'],
                'bmi_range': f"[{group['min']}, {group['max']})",
                'count': len(group_women),
                'avg_bmi': group_women['bmi'].mean(),
                'avg_qualification_week': qualification_weeks.mean(),
                'min_qualification_week': qualification_weeks.min(),
                'max_qualification_week': qualification_weeks.max(),
                'std_qualification_week': qualification_weeks.std(),
                'women_data': group_women
            }
            grouped_results.append(group_stats)

    return grouped_results


# 风险评估函数
def get_risk_score(week):
    """根据检测周数计算风险得分"""
    if week <= 12:
        return 1  # 低风险
    elif week <= 27:
        return 2  # 中风险
    else:
        return 3  # 高风险


# 计算最佳NIPT时点
def calculate_optimal_nipt_timing(grouped_results):
    """为每个BMI组计算最佳NIPT时点"""
    optimal_results = []

    for group in grouped_results:
        if group['count'] == 0:
            continue

        women_data = group['women_data']
        qualification_weeks = women_data['first_qualified_week'].values

        # 分析不同检测时点的效果
        time_points = []

        # 测试11-20周的不同时点（每0.5周一个点）
        for test_week in np.arange(11, 20.5, 0.5):
            # 计算在此时点能检出的孕妇数量
            detected_count = np.sum(qualification_weeks <= test_week)
            coverage_rate = detected_count / len(qualification_weeks)

            # 计算风险得分
            detection_risk = get_risk_score(test_week)

            # 综合风险：检出的按检测时点风险计算，未检出的按最高风险计算
            total_risk_score = (coverage_rate * detection_risk +
                                (1 - coverage_rate) * 3)

            time_points.append({
                'test_week': test_week,
                'coverage_rate': coverage_rate,
                'detected_count': detected_count,
                'total_count': len(qualification_weeks),
                'risk_level': '低风险' if detection_risk == 1 else ('中风险' if detection_risk == 2 else '高风险'),
                'risk_score': detection_risk,
                'total_risk_score': total_risk_score
            })

        # 找到总风险最小的时点
        optimal_point = min(time_points, key=lambda x: x['total_risk_score'])

        # 计算12周时点的情况作为对比
        week_12_point = next((p for p in time_points if p['test_week'] == 12), None)

        optimal_results.append({
            **group,
            'optimal_week': optimal_point['test_week'],
            'optimal_coverage': optimal_point['coverage_rate'],
            'optimal_risk_score': optimal_point['total_risk_score'],
            'optimal_risk_level': optimal_point['risk_level'],
            'week_12_coverage': week_12_point['coverage_rate'] if week_12_point else None,
            'week_12_risk_score': week_12_point['total_risk_score'] if week_12_point else None,
            'time_analysis': time_points
        })

    return optimal_results


# 主分析函数
def main_analysis(file_path):
    """主分析流程"""
    print("=== NIPT时点选择分析 ===")
    print("BMI分组方案：20-30, 30-31, 31-33, 33-35, 35-48")
    print()

    # 1. 数据加载和预处理
    df = load_data(file_path)
    df_clean = preprocess_data(df)
    print(f"有效数据条数: {len(df_clean)}")

    # 2. 分析孕妇达标情况
    women_analysis = analyze_qualification_time(df_clean)
    qualified_women = women_analysis[women_analysis['first_qualified_week'].notna()]
    print(f"孕妇总数: {len(women_analysis)}")
    print(f"有达标记录的孕妇: {len(qualified_women)}")
    print(f"达标率: {len(qualified_women) / len(women_analysis) * 100:.1f}%")
    print()

    # 3. BMI分组
    grouped_results = create_bmi_groups(women_analysis)

    # 4. 计算最佳时点
    optimal_results = calculate_optimal_nipt_timing(grouped_results)

    # 5. 输出结果
    print("=== 各BMI组最佳NIPT时点分析结果 ===")
    print()

    for result in optimal_results:
        print(f"{result['group_name']} {result['bmi_range']}:")
        print(f"  样本数量: {result['count']}")
        print(f"  平均BMI: {result['avg_bmi']:.2f}")
        print(f"  平均达标时间: {result['avg_qualification_week']:.1f}周")
        print(f"  达标时间范围: {result['min_qualification_week']:.1f}-{result['max_qualification_week']:.1f}周")
        print(f"  建议最佳检测时点: {result['optimal_week']:.1f}周")
        print(f"  该时点覆盖率: {result['optimal_coverage'] * 100:.1f}%")
        print(f"  该时点风险等级: {result['optimal_risk_level']}")
        print(f"  综合风险得分: {result['optimal_risk_score']:.3f}")

        if result['week_12_coverage'] is not None:
            print(f"  12周时点覆盖率: {result['week_12_coverage'] * 100:.1f}%")
            print(f"  12周时点风险得分: {result['week_12_risk_score']:.3f}")
        print()

    # 6. 绘制可视化图表
    plot_results(optimal_results)

    return optimal_results


# 可视化函数
def plot_results(optimal_results):
    """绘制分析结果图表"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # 1. 各组最佳检测时点
    groups = [r['group_name'] for r in optimal_results]
    optimal_weeks = [r['optimal_week'] for r in optimal_results]

    axes[0, 0].bar(groups, optimal_weeks, color='skyblue')
    axes[0, 0].set_title('各BMI组最佳NIPT检测时点')
    axes[0, 0].set_ylabel('检测时点（周）')
    axes[0, 0].tick_params(axis='x', rotation=45)

    # 2. 覆盖率对比
    coverages = [r['optimal_coverage'] * 100 for r in optimal_results]
    week12_coverages = [r['week_12_coverage'] * 100 if r['week_12_coverage'] else 0 for r in optimal_results]

    x = np.arange(len(groups))
    width = 0.35

    axes[0, 1].bar(x - width / 2, coverages, width, label='最佳时点', color='lightgreen')
    axes[0, 1].bar(x + width / 2, week12_coverages, width, label='12周时点', color='lightcoral')
    axes[0, 1].set_title('覆盖率对比')
    axes[0, 1].set_ylabel('覆盖率（%）')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(groups, rotation=45)
    axes[0, 1].legend()

    # 3. 样本分布
    counts = [r['count'] for r in optimal_results]
    axes[1, 0].bar(groups, counts, color='orange')
    axes[1, 0].set_title('各BMI组样本数量')
    axes[1, 0].set_ylabel('样本数')
    axes[1, 0].tick_params(axis='x', rotation=45)

    # 4. 风险得分对比
    risk_scores = [r['optimal_risk_score'] for r in optimal_results]
    week12_risks = [r['week_12_risk_score'] if r['week_12_risk_score'] else 0 for r in optimal_results]

    axes[1, 1].bar(x - width / 2, risk_scores, width, label='最佳时点', color='lightblue')
    axes[1, 1].bar(x + width / 2, week12_risks, width, label='12周时点', color='salmon')
    axes[1, 1].set_title('风险得分对比（越低越好）')
    axes[1, 1].set_ylabel('风险得分')
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(groups, rotation=45)
    axes[1, 1].legend()

    plt.tight_layout()
    plt.show()


# 使用示例
if __name__ == "__main__":
    # 实际的文件路径
    file_path = r"F:\CUMCM2025Problems\C题\附件.xlsx"

    try:
        results = main_analysis(file_path)

        # 输出简要总结
        print("=== 总结与建议 ===")
        print("基于最小风险原则的BMI分组NIPT时点建议：")
        for result in results:
            print(f"{result['group_name']}: {result['optimal_week']:.1f}周 "
                  f"(覆盖率{result['optimal_coverage'] * 100:.1f}%)")

    except FileNotFoundError:
        print("错误：找不到数据文件'附件.xlsx'，请确保文件在当前目录下")
    except Exception as e:
        print(f"分析过程中出现错误: {e}")