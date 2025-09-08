import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings('ignore')

# 设置中文字体显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def load_and_explore_data(file_path):
    """
    加载并初步探索数据
    """
    print("=== 1. 数据加载与基本信息 ===")

    # 读取Excel文件
    df = pd.read_excel(file_path)

    print(f"数据维度: {df.shape}")
    print(f"\n列名: {list(df.columns)}")
    print(f"\n数据类型:")
    print(df.dtypes)

    # 显示前几行数据
    print(f"\n前5行数据:")
    print(df.head())

    # 基本统计信息
    print(f"\n数值型变量统计信息:")
    print(df.describe())

    # 缺失值检查
    print(f"\n缺失值统计:")
    missing_stats = df.isnull().sum()
    print(missing_stats[missing_stats > 0])

    return df


def data_preprocessing(df):
    """
    数据预处理
    """
    print("\n=== 2. 数据预处理 ===")

    # 直接使用中文列名，无需映射
    key_columns = ['年龄', '身高', '体重', '检测孕周', '孕妇BMI', 'Y染色体浓度', 'X染色体浓度',
                   'Y染色体的Z值', 'X染色体的Z值', '13号染色体的Z值', '18号染色体的Z值',
                   '21号染色体的Z值', '染色体的非整倍体']

    # 选择存在的列
    existing_cols = [col for col in key_columns if col in df.columns]
    df_selected = df[existing_cols].copy()

    # 重命名列以便后续分析（统一命名）
    column_rename = {
        '年龄': '孕妇年龄',
        '身高': '孕妇身高',
        '体重': '孕妇体重',
        '检测孕周': '孕周数',
        '孕妇BMI': 'BMI',
        'Y染色体浓度': 'Y染色体浓度',
        'X染色体浓度': 'X染色体浓度',
        'Y染色体的Z值': 'Y染色体Z值',
        'X染色体的Z值': 'X染色体Z值',
        '13号染色体的Z值': '13号染色体Z值',
        '18号染色体的Z值': '18号染色体Z值',
        '21号染色体的Z值': '21号染色体Z值',
        '染色体的非整倍体': '染色体异常检测结果'
    }

    df_renamed = df_selected.rename(columns=column_rename)

    # 计算BMI（如果身高体重存在但BMI不存在）
    if 'BMI' not in df_renamed.columns and '孕妇身高' in df_renamed.columns and '孕妇体重' in df_renamed.columns:
        df_renamed['BMI'] = df_renamed['孕妇体重'] / (df_renamed['孕妇身高'] / 100) ** 2

    # 处理孕周数格式（可能是"12周+3天"的格式）
    if '孕周数' in df_renamed.columns:
        def parse_gestational_week(week_str):
            if pd.isna(week_str):
                return np.nan
            try:
                if isinstance(week_str, (int, float)):
                    return float(week_str)

                week_str = str(week_str)
                if '周' in week_str:
                    # 处理"12周+3天"格式
                    if '+' in week_str:
                        parts = week_str.split('+')
                        weeks = float(parts[0].replace('周', ''))
                        if '天' in parts[1]:
                            days = float(parts[1].replace('天', ''))
                            return weeks + days / 7
                        return weeks
                    else:
                        # 处理"12周"格式
                        return float(week_str.replace('周', ''))
                else:
                    # 如果没有"周"字符，尝试直接转换为数字
                    return float(week_str)
            except:
                return np.nan

        df_renamed['孕周数'] = df_renamed['孕周数'].apply(parse_gestational_week)

    # 筛选男胎数据（Y染色体浓度不为空的数据）
    if 'Y染色体浓度' in df_renamed.columns:
        male_data = df_renamed[df_renamed['Y染色体浓度'].notna()].copy()
        print(f"男胎样本数量: {len(male_data)}")

        # 显示Y染色体浓度的基本信息
        print(f"Y染色体浓度范围: {male_data['Y染色体浓度'].min():.4f} - {male_data['Y染色体浓度'].max():.4f}")
        print(f"Y染色体浓度均值: {male_data['Y染色体浓度'].mean():.4f}")
    else:
        print("未找到Y染色体浓度列")
        print("可用的列名:", df_renamed.columns.tolist())
        male_data = df_renamed.copy()

    # 异常值处理
    numeric_cols = male_data.select_dtypes(include=[np.number]).columns

    print(f"\n异常值检测与处理:")
    for col in numeric_cols:
        if col in male_data.columns and len(male_data[col].dropna()) > 0:
            Q1 = male_data[col].quantile(0.25)
            Q3 = male_data[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR

            outliers_count = len(male_data[(male_data[col] < lower_bound) | (male_data[col] > upper_bound)])
            print(f"{col}: 异常值数量 = {outliers_count}")

    print(f"预处理后数据维度: {male_data.shape}")
    print(f"预处理后列名: {male_data.columns.tolist()}")

    return male_data


def exploratory_data_analysis(df):
    """
    探索性数据分析
    """
    print("\n=== 3. 探索性数据分析 ===")

    # 主要变量的分布可视化
    key_vars = ['孕周数', 'BMI', 'Y染色体浓度']
    existing_vars = [var for var in key_vars if var in df.columns]

    if len(existing_vars) > 0:
        fig, axes = plt.subplots(1, len(existing_vars), figsize=(5 * len(existing_vars), 4))
        if len(existing_vars) == 1:
            axes = [axes]

        for i, var in enumerate(existing_vars):
            data_to_plot = df[var].dropna()
            if len(data_to_plot) > 0:
                axes[i].hist(data_to_plot, bins=30, alpha=0.7, edgecolor='black')
                axes[i].set_title(f'{var}分布')
                axes[i].set_xlabel(var)
                axes[i].set_ylabel('频数')

                # 添加统计信息
                mean_val = data_to_plot.mean()
                std_val = data_to_plot.std()
                axes[i].axvline(mean_val, color='red', linestyle='--', label=f'均值: {mean_val:.2f}')
                axes[i].legend()

        plt.tight_layout()
        plt.savefig('variables_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()

    # 相关变量散点图
    if all(var in df.columns for var in ['Y染色体浓度', 'BMI', '孕周数']):
        plt.figure(figsize=(12, 4))

        plt.subplot(1, 2, 1)
        valid_data = df[['孕周数', 'Y染色体浓度']].dropna()
        if len(valid_data) > 0:
            plt.scatter(valid_data['孕周数'], valid_data['Y染色体浓度'], alpha=0.6)
            plt.xlabel('孕周数')
            plt.ylabel('Y染色体浓度')
            plt.title('Y染色体浓度 vs 孕周数')

            # 添加趋势线
            slope, intercept, r_value, p_value, std_err = stats.linregress(valid_data['孕周数'],
                                                                           valid_data['Y染色体浓度'])
            line = slope * valid_data['孕周数'] + intercept
            plt.plot(valid_data['孕周数'], line, 'r', label=f'R²={r_value ** 2:.3f}')
            plt.legend()

        plt.subplot(1, 2, 2)
        valid_data = df[['BMI', 'Y染色体浓度']].dropna()
        if len(valid_data) > 0:
            plt.scatter(valid_data['BMI'], valid_data['Y染色体浓度'], alpha=0.6)
            plt.xlabel('BMI')
            plt.ylabel('Y染色体浓度')
            plt.title('Y染色体浓度 vs BMI')

            # 添加趋势线
            slope, intercept, r_value, p_value, std_err = stats.linregress(valid_data['BMI'], valid_data['Y染色体浓度'])
            line = slope * valid_data['BMI'] + intercept
            plt.plot(valid_data['BMI'], line, 'r', label=f'R²={r_value ** 2:.3f}')
            plt.legend()

        plt.tight_layout()
        plt.savefig('scatter_plots.png', dpi=300, bbox_inches='tight')
        plt.show()

    print(f"数据概况:")
    for var in ['Y染色体浓度', 'BMI', '孕周数', '孕妇年龄']:
        if var in df.columns:
            data = df[var].dropna()
            if len(data) > 0:
                print(f"{var}: 样本数={len(data)}, 均值={data.mean():.3f}, 标准差={data.std():.3f}")


def correlation_analysis(df):
    """
    相关性分析
    """
    print("\n=== 4. 相关性分析 ===")

    # 选择数值型变量
    numeric_vars = df.select_dtypes(include=[np.number]).columns
    correlation_vars = [var for var in ['孕周数', 'BMI', 'Y染色体浓度', '孕妇年龄', '孕妇身高', '孕妇体重']
                        if var in numeric_vars]

    if len(correlation_vars) >= 2:
        # Pearson相关系数
        pearson_corr = df[correlation_vars].corr(method='pearson')
        print("Pearson相关系数矩阵:")
        print(pearson_corr)

        # Spearman相关系数
        spearman_corr = df[correlation_vars].corr(method='spearman')
        print("\nSpearman相关系数矩阵:")
        print(spearman_corr)

        # 相关性热力图
        plt.figure(figsize=(10, 8))
        sns.heatmap(pearson_corr, annot=True, cmap='coolwarm', center=0, square=True, fmt='.3f')
        plt.title('变量间Pearson相关系数热力图')
        plt.tight_layout()
        plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.show()

        # 显著性检验
        if 'Y染色体浓度' in df.columns:
            for var in ['孕周数', 'BMI', '孕妇年龄']:
                if var in df.columns:
                    valid_data = df[[var, 'Y染色体浓度']].dropna()
                    if len(valid_data) > 2:
                        corr_coef, p_value = stats.pearsonr(valid_data[var], valid_data['Y染色体浓度'])
                        print(f"\n{var} vs Y染色体浓度:")
                        print(f"  Pearson相关系数: {corr_coef:.4f}")
                        print(f"  p值: {p_value:.4f}")
                        print(f"  显著性: {'显著' if p_value < 0.05 else '不显著'}")

        return pearson_corr, spearman_corr
    else:
        print("可用于相关性分析的变量不足")
        return None, None


def regression_analysis(df):
    """
    回归分析
    """
    print("\n=== 5. 回归分析 ===")

    if 'Y染色体浓度' not in df.columns:
        print("未找到Y染色体浓度数据，无法进行回归分析")
        return None, None, None, None

    # 准备回归数据
    # 选择自变量
    X_vars = []
    if '孕周数' in df.columns:
        X_vars.append('孕周数')
    if 'BMI' in df.columns:
        X_vars.append('BMI')
    if '孕妇年龄' in df.columns:
        X_vars.append('孕妇年龄')

    if len(X_vars) == 0:
        print("未找到合适的自变量")
        return None, None, None, None

    # 获取完整数据
    complete_data = df[X_vars + ['Y染色体浓度']].dropna()
    if len(complete_data) < 10:
        print(f"有效样本数过少({len(complete_data)})，无法进行可靠的回归分析")
        return None, None, None, None

    X = complete_data[X_vars]
    y = complete_data['Y染色体浓度']

    print(f"回归分析样本数: {len(X)}")
    print(f"自变量: {X_vars}")

    # 多元线性回归
    model = LinearRegression()
    model.fit(X, y)

    y_pred = model.predict(X)
    r2 = r2_score(y, y_pred)

    print(f"\n=== 回归结果 ===")
    print(f"R²: {r2:.4f}")
    print(f"截距: {model.intercept_:.4f}")

    for i, var in enumerate(X_vars):
        print(f"{var}的系数: {model.coef_[i]:.4f}")

    # 回归方程
    equation = f"Y染色体浓度 = {model.intercept_:.4f}"
    for i, var in enumerate(X_vars):
        sign = "+" if model.coef_[i] >= 0 else ""
        equation += f" {sign}{model.coef_[i]:.4f}*{var}"
    print(f"\n回归方程: {equation}")

    # F检验和t检验
    n = len(X)
    k = len(X_vars)

    # 计算F统计量
    mse = np.sum((y - y_pred) ** 2) / (n - k - 1)
    msr = np.sum((y_pred - np.mean(y)) ** 2) / k
    f_stat = msr / mse if mse > 0 else 0
    f_p_value = 1 - stats.f.cdf(f_stat, k, n - k - 1) if f_stat > 0 else 1

    print(f"\nF统计量: {f_stat:.4f}")
    print(f"F检验p值: {f_p_value:.4f}")
    print(f"模型显著性: {'显著' if f_p_value < 0.05 else '不显著'}")

    # 残差分析
    residuals = y - y_pred

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.scatter(y_pred, residuals, alpha=0.6)
    plt.axhline(y=0, color='red', linestyle='--')
    plt.xlabel('预测值')
    plt.ylabel('残差')
    plt.title('残差vs预测值')

    plt.subplot(1, 3, 2)
    stats.probplot(residuals, dist="norm", plot=plt)
    plt.title('残差Q-Q图')

    plt.subplot(1, 3, 3)
    plt.scatter(y, y_pred, alpha=0.6)
    plt.plot([y.min(), y.max()], [y.min(), y.max()], 'red', lw=2)
    plt.xlabel('实际值')
    plt.ylabel('预测值')
    plt.title('实际值vs预测值')

    plt.tight_layout()
    plt.savefig('regression_diagnostics.png', dpi=300, bbox_inches='tight')
    plt.show()

    return model, r2, f_stat, f_p_value


def save_results(df, model=None, correlations=None):
    """
    保存分析结果
    """
    print("\n=== 6. 结果保存 ===")

    results = {}

    # 基本统计信息
    if 'Y染色体浓度' in df.columns:
        y_data = df['Y染色体浓度'].dropna()
        results['样本总数'] = len(df)
        results['男胎样本数'] = len(y_data)
        results['Y染色体浓度_均值'] = y_data.mean()
        results['Y染色体浓度_标准差'] = y_data.std()
        results['Y染色体浓度_最小值'] = y_data.min()
        results['Y染色体浓度_最大值'] = y_data.max()

    if 'BMI' in df.columns:
        bmi_data = df['BMI'].dropna()
        results['BMI_均值'] = bmi_data.mean()
        results['BMI_标准差'] = bmi_data.std()
        results['BMI_最小值'] = bmi_data.min()
        results['BMI_最大值'] = bmi_data.max()

    if '孕周数' in df.columns:
        week_data = df['孕周数'].dropna()
        results['孕周数_均值'] = week_data.mean()
        results['孕周数_标准差'] = week_data.std()
        results['孕周数_最小值'] = week_data.min()
        results['孕周数_最大值'] = week_data.max()

    # 相关性结果
    if correlations is not None and 'Y染色体浓度' in df.columns:
        if '孕周数' in correlations.columns:
            results['孕周数_Y染色体浓度_相关系数'] = correlations.loc['孕周数', 'Y染色体浓度']
        if 'BMI' in correlations.columns:
            results['BMI_Y染色体浓度_相关系数'] = correlations.loc['BMI', 'Y染色体浓度']
        if '孕妇年龄' in correlations.columns:
            results['孕妇年龄_Y染色体浓度_相关系数'] = correlations.loc['孕妇年龄', 'Y染色体浓度']

    # 回归结果
    if model is not None:
        results['回归_截距'] = model.intercept_
        X_vars = ['孕周数', 'BMI', '孕妇年龄']
        for i, var in enumerate(X_vars):
            if var in df.columns and i < len(model.coef_):
                results[f'回归_{var}_系数'] = model.coef_[i]

    # 保存到文件
    import json
    with open('nipt_analysis_results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)

    print("分析结果已保存到 nipt_analysis_results.json")
    print("\n主要结果:")
    for key, value in results.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    return results


def main():
    """
    主函数
    """
    print("NIPT数据分析开始...")

    # 文件路径 - 请修改为您的实际文件路径
    file_path = "附件.xlsx"

    try:
        # 1. 加载数据
        df = load_and_explore_data(file_path)

        # 2. 数据预处理
        processed_df = data_preprocessing(df)

        # 3. 探索性数据分析
        exploratory_data_analysis(processed_df)

        # 4. 相关性分析
        pearson_corr, spearman_corr = correlation_analysis(processed_df)

        # 5. 回归分析
        model, r2, f_stat, f_p_value = regression_analysis(processed_df)

        # 6. 保存结果
        results = save_results(processed_df, model, pearson_corr)

        print("\n=== 分析完成 ===")
        print("生成的文件:")
        print("- variables_distribution.png: 变量分布图")
        print("- scatter_plots.png: 散点图")
        print("- correlation_heatmap.png: 相关性热力图")
        print("- regression_diagnostics.png: 回归诊断图")
        print("- nipt_analysis_results.json: 数值结果")

    except Exception as e:
        print(f"分析过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        print("请检查文件路径和数据格式")


if __name__ == "__main__":
    main()