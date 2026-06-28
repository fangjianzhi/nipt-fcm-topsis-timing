import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
import argparse
from pathlib import Path
from scipy.spatial.distance import cdist
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler

# 忽略警告信息
warnings.filterwarnings('ignore')

# 设置中文显示
sns.set(style="whitegrid", palette="tab10")
plt.rcParams['font.sans-serif'] = ['SimHei']  # 支持中文显示
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
plt.rcParams['figure.dpi'] = 100  # 提高图表分辨率


class NIPTDataProcessor:
    """数据预处理类：负责数据加载和核心指标计算"""

    def __init__(self):
        self.male_data = None
        self.female_data = None

    def load_data(self, file_path):
        """加载Excel数据"""
        try:
            # 使用openpyxl引擎确保兼容xlsx格式
            self.male_data = pd.read_excel(file_path, sheet_name='男胎检测数据', engine='openpyxl')
            self.female_data = pd.read_excel(file_path, sheet_name='女胎检测数据', engine='openpyxl')

            # 统一列名（A-Z, AA-AE）
            columns = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P',
                       'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 'AA', 'AB', 'AC', 'AD', 'AE']
            self.male_data.columns = columns[:len(self.male_data.columns)]
            self.female_data.columns = columns[:len(self.female_data.columns)]

            print(f"数据加载完成: 男胎 {len(self.male_data)} 条, 女胎 {len(self.female_data)} 条")
            return True
        except Exception as e:
            print(f"数据加载失败: {e}")
            return False

    def parse_gestational_week(self, week_str):
        """解析孕周字符串（如"12w+3"转换为12.43周）"""
        if pd.isna(week_str) or str(week_str).strip() == '':
            return np.nan
        try:
            week_str = str(week_str).strip().lower()
            if 'w' in week_str:
                parts = week_str.split('w')
                weeks = float(parts[0])
                days = 0.0
                if len(parts) > 1 and '+' in parts[1]:
                    days = float(parts[1].replace('+', ''))
                return weeks + days / 7.0
            return float(week_str)
        except:
            return np.nan

    def calculate_risk_level(self, week):
        """根据孕周计算风险等级（12周内=1，13-27周=3，28周后=10）"""
        if pd.isna(week):
            return np.nan
        if week <= 12:
            return 1
        elif week <= 27:
            return 3
        else:
            return 10

    def calculate_detection_cost(self, week):
        """计算检测成本（孕周越早成本越低）"""
        if pd.isna(week):
            return np.nan
        # 成本函数：10周成本最低，25周成本最高，线性分布在0.1-0.9之间
        return 0.1 + (week - 10) * (0.8 / 15)

    def preprocess_male_data(self):
        """预处理男胎数据，提取核心指标"""
        if self.male_data is None:
            print("未加载男胎数据，无法进行预处理")
            return None

        df = self.male_data.copy()

        # 解析核心列
        df['孕周'] = df['J'].apply(self.parse_gestational_week)  # J列：孕周
        df['BMI'] = df['K']  # K列：BMI
        df['Y染色体浓度'] = df['V']  # V列：Y染色体浓度

        # 计算衍生指标
        df['风险等级'] = df['孕周'].apply(self.calculate_risk_level)
        df['检测成本'] = df['孕周'].apply(self.calculate_detection_cost)
        df['是否达标'] = df['Y染色体浓度'] >= 0.04  # 达标标准：Y≥4%

        # 数据清洗与筛选
        original_len = len(df)
        filters = [
            (df['P'] >= 0.35) & (df['P'] <= 0.65),  # 质量控制指标P
            df['L'] >= 1000000,  # 有效读数L
            df['AA'] <= 0.5,  # 干扰指标AA
            (df['Y染色体浓度'] >= 0) & (df['Y染色体浓度'] <= 1),  # 浓度范围
            (df['BMI'] >= 15) & (df['BMI'] <= 50),  # BMI合理范围
            (df['孕周'] >= 10) & (df['孕周'] <= 25),  # 分析10-25周数据
            df['风险等级'].notna(),
            df['检测成本'].notna()
        ]

        # 应用筛选条件
        for f in filters:
            df = df[f]

        # 移除关键列缺失的样本
        df = df.dropna(subset=['BMI', '孕周', '是否达标', 'B'])  # B列：患者ID

        print(f"数据预处理完成: 原始 {original_len} 条 → 有效 {len(df)} 条")
        return df.reset_index(drop=True)


class FCMClustering:
    """模糊C均值聚类（FCM）：实现BMI的模糊分组"""

    def __init__(self, n_clusters=2, m=2.0, max_iter=500, tol=1e-4, random_state=42):
        self.n_clusters = n_clusters
        self.m = m  # 模糊系数
        self.max_iter = max_iter  # 最大迭代次数
        self.tol = tol  # 收敛阈值
        self.centers = None  # 聚类中心
        self.u = None  # 隶属度矩阵
        self.random_state = random_state

    def fit(self, X):
        """训练FCM模型"""
        # 确保输入为二维数组 (n_samples, 1)
        X = np.array(X).reshape(-1, 1)
        n_samples = X.shape[0]

        # 初始化隶属度矩阵（每行和为1）
        rng = np.random.default_rng(self.random_state)
        self.u = rng.random((n_samples, self.n_clusters))
        self.u = self.u / np.sum(self.u, axis=1, keepdims=True)

        for iter_idx in range(self.max_iter):
            # 保存上一轮的聚类中心
            centers_prev = self.centers.copy() if self.centers is not None else None

            # 计算聚类中心（修复维度错误的核心步骤）
            u_power = self.u ** self.m  # 隶属度的m次方
            # 正确的矩阵乘法：(c×n) × (n×1) → (c×1)
            numerator = np.dot(u_power.T, X)
            denominator = np.sum(u_power, axis=0, keepdims=True).T  # 按列求和
            self.centers = numerator / denominator  # 聚类中心

            # 计算距离（样本到各中心的欧氏距离）
            distances = cdist(X, self.centers)
            distances[distances < 1e-10] = 1e-10  # 避免除以0

            # 更新隶属度矩阵
            # u_ij = 1 / sum_k((d_ij / d_ik) ** (2 / (m - 1))).
            # The legacy competition script had the two distance axes reversed,
            # which assigned samples to the farthest rather than nearest center.
            ratios = distances[:, :, np.newaxis] / distances[:, np.newaxis, :]
            self.u = 1 / np.sum(ratios ** (2 / (self.m - 1)), axis=2)

            # 收敛判断
            if centers_prev is not None:
                if np.linalg.norm(self.centers - centers_prev) < self.tol:
                    print(f"FCM聚类在第{iter_idx + 1}次迭代收敛")
                    break
        else:
            print(f"FCM聚类达到最大迭代次数 {self.max_iter}")

        return self

    def get_membership(self):
        """获取隶属度矩阵"""
        return self.u

    def get_centers(self):
        """获取聚类中心"""
        return self.centers.flatten()

    def get_cluster_label(self):
        """获取每个样本的主聚类标签"""
        return np.argmax(self.u, axis=1)


class TOPSISSelector:
    """TOPSIS方法：选择最佳NIPT检测时点"""

    def __init__(self):
        self.scaler = MinMaxScaler(feature_range=(0.1, 0.9))  # 标准化到0.1-0.9范围
        self.closeness = None  # 贴近度
        self.ideal_best = None  # 理想解
        self.ideal_worst = None  # 负理想解

    def fit(self, decision_matrix, indicator_types):
        """
        决策矩阵: 每行代表一个孕周，每列代表一个指标
        indicator_types: 指标类型列表，'benefit'表示正向指标，'cost'表示负向指标
        """
        # 标准化决策矩阵
        normalized_matrix = self.scaler.fit_transform(decision_matrix)

        # 处理负向指标（转为正向）
        for col_idx, typ in enumerate(indicator_types):
            if typ == 'cost':
                normalized_matrix[:, col_idx] = 1 - normalized_matrix[:, col_idx]

        # 确定理想解和负理想解
        self.ideal_best = np.max(normalized_matrix, axis=0)
        self.ideal_worst = np.min(normalized_matrix, axis=0)

        # 计算距离
        dist_best = np.sqrt(np.sum((normalized_matrix - self.ideal_best) ** 2, axis=1))
        dist_worst = np.sqrt(np.sum((normalized_matrix - self.ideal_worst) ** 2, axis=1))

        # 计算贴近度
        self.closeness = dist_worst / (dist_best + dist_worst + 1e-10)  # 避免除以0

        return self

    def get_best_index(self):
        """获取最佳方案的索引"""
        return np.argmax(self.closeness)

    def get_closeness(self):
        """获取所有方案的贴近度"""
        return self.closeness


class NIPTAnalyzer:
    """NIPT数据分析主类：整合FCM和TOPSIS进行分析"""

    def __init__(self):
        self.processor = NIPTDataProcessor()
        self.fcm = None
        self.cluster_data = None
        self.optimal_results = None
        self.group_indicators = {}  # 存储各组的指标数据

    def select_optimal_clusters(self, bmi_data, max_clusters=8):
        """通过轮廓系数选择最佳聚类数（扩大范围到8组）"""
        print("\n=== 确定最佳聚类数 ===")
        silhouette_scores = []
        bmi_data = np.array(bmi_data).reshape(-1, 1)

        for n in range(2, max_clusters + 1):
            fcm = FCMClustering(n_clusters=n)
            fcm.fit(bmi_data)
            labels = fcm.get_cluster_label()
            score = silhouette_score(bmi_data, labels)
            silhouette_scores.append((n, score))
            print(f"聚类数 {n} → 轮廓系数 {score:.4f}")

        best_n, best_score = max(silhouette_scores, key=lambda x: x[1])
        print(f"最佳聚类数: {best_n} (轮廓系数 {best_score:.4f})")
        return best_n

    def perform_clustering(self, df, n_clusters=None):
        """执行FCM聚类"""
        print("\n=== 执行FCM模糊聚类 ===")
        bmi_data = df['BMI'].values

        # 确定聚类数
        if n_clusters is None:
            n_clusters = self.select_optimal_clusters(bmi_data)

        # 执行聚类
        self.fcm = FCMClustering(n_clusters=n_clusters)
        self.fcm.fit(bmi_data)

        # 为数据添加聚类标签
        self.cluster_data = df.copy()
        self.cluster_data['聚类标签'] = self.fcm.get_cluster_label()

        # 添加隶属度列
        membership = self.fcm.get_membership()
        # 按聚类中心排序（确保组别按BMI从小到大）
        centers = self.fcm.get_centers()
        sorted_indices = np.argsort(centers)
        cluster_mapping = {old: new for new, old in enumerate(sorted_indices)}
        self.cluster_data['聚类标签'] = self.cluster_data['聚类标签'].map(cluster_mapping)
        for new, old in enumerate(sorted_indices):
            self.cluster_data[f'隶属度_组{new + 1}'] = membership[:, old]

        # 输出详细聚类结果统计
        print("\n===== 聚类结果详细统计 =====")
        cluster_stats = []
        for cluster in sorted(self.cluster_data['聚类标签'].unique()):
            cluster_samples = self.cluster_data[self.cluster_data['聚类标签'] == cluster]
            bmi_min = cluster_samples['BMI'].min()
            bmi_max = cluster_samples['BMI'].max()
            bmi_mean = cluster_samples['BMI'].mean()
            bmi_std = cluster_samples['BMI'].std()
            sample_count = len(cluster_samples)
            center_val = centers[sorted_indices[cluster]]

            cluster_stats.append({
                '聚类组': cluster + 1,
                '样本数': sample_count,
                '样本占比': f"{sample_count / len(self.cluster_data):.2%}",
                'BMI最小值': f"{bmi_min:.1f}",
                'BMI最大值': f"{bmi_max:.1f}",
                'BMI平均值': f"{bmi_mean:.1f} ± {bmi_std:.1f}",
                '聚类中心值': f"{center_val:.1f}"
            })

        # 打印聚类统计表格
        stats_df = pd.DataFrame(cluster_stats)
        print(stats_df.to_string(index=False))

        return self.cluster_data

    def calculate_group_indicators(self, cluster_id):
        """计算特定聚类组在各孕周的指标"""
        group_data = self.cluster_data[self.cluster_data['聚类标签'] == cluster_id]
        weeks = np.arange(10, 26)  # 10-25周
        indicators = []

        for week in weeks:
            # 筛选该孕周±0.5周的数据
            week_data = group_data[
                (group_data['孕周'] >= week - 0.5) &
                (group_data['孕周'] <= week + 0.5)
                ]

            if len(week_data) < 3:  # 样本数过少则跳过
                continue

            # 计算指标
            达标率 = week_data['是否达标'].mean()
            风险等级 = week_data['风险等级'].mean()
            检测成本 = week_data['检测成本'].mean()

            indicators.append({
                '孕周': week,
                '达标率': 达标率,
                '风险等级': 风险等级,
                '检测成本': 检测成本,
                '样本数': len(week_data)
            })

        indicators_df = pd.DataFrame(indicators)
        self.group_indicators[cluster_id] = indicators_df
        return indicators_df

    def find_best_timepoint(self, group_indicators):
        """为聚类组选择最佳检测时点"""
        eligible = group_indicators[group_indicators['达标率'] >= 0.85].copy()
        if eligible.empty:
            eligible = group_indicators.copy()

        # 构建决策矩阵
        decision_matrix = eligible[['达标率', '风险等级', '检测成本']].values
        # 达标率越高越好；风险和检测成本越低越好。
        indicator_types = ['benefit', 'cost', 'cost']

        # 应用TOPSIS
        topsis = TOPSISSelector()
        topsis.fit(decision_matrix, indicator_types)

        # 提取最佳时点
        best_idx = topsis.get_best_index()
        best_time = eligible.iloc[best_idx]['孕周']
        best_metrics = {
            '达标率': eligible.iloc[best_idx]['达标率'],
            '风险等级': eligible.iloc[best_idx]['风险等级'],
            '检测成本': eligible.iloc[best_idx]['检测成本'],
            '贴近度': topsis.get_closeness()[best_idx],
            '理想解': topsis.ideal_best,
            '负理想解': topsis.ideal_worst
        }

        return best_time, best_metrics, topsis.get_closeness()

    def analyze(self, data_path, n_clusters=2):
        """完整分析流程（默认按论文结论使用2组）"""
        # 1. 加载和预处理数据
        if not self.processor.load_data(data_path):
            return None

        male_df = self.processor.preprocess_male_data()
        if male_df is None or len(male_df) == 0:
            return None

        # 2. 执行聚类
        self.perform_clustering(male_df, n_clusters)

        # 3. 为每个聚类组选择最佳时点
        clusters = sorted(self.cluster_data['聚类标签'].unique())
        optimal_list = []

        print("\n=== 最佳检测时点分析 ===")
        for cluster in clusters:
            print(f"\n----- 分析组{cluster + 1} -----")
            # 计算该组各孕周指标
            indicators = self.calculate_group_indicators(cluster)
            if len(indicators) == 0:
                print("  无足够数据进行分析")
                continue

            # 选择最佳时点
            best_time, best_metrics, closeness = self.find_best_timepoint(indicators)

            # 保存结果
            cluster_info = self.cluster_data[self.cluster_data['聚类标签'] == cluster]['BMI']
            optimal_list.append({
                '聚类组': cluster + 1,
                'BMI范围': f"[{cluster_info.min():.1f}, {cluster_info.max():.1f}]",
                'BMI中心值': self.fcm.get_centers()[np.argsort(self.fcm.get_centers())[cluster]],
                '样本数': len(cluster_info),
                '最佳检测时点(周)': best_time,
                '达标率': best_metrics['达标率'],
                '风险等级': best_metrics['风险等级'],
                '检测成本': best_metrics['检测成本'],
                '贴近度': best_metrics['贴近度'],
                '有效分析时点数量': len(indicators)
            })

            # 详细输出该组结果
            print(f"  BMI范围: [{cluster_info.min():.1f}, {cluster_info.max():.1f}]")
            print(f"  样本数量: {len(cluster_info)} 例")
            print(f"  有效分析时点: {len(indicators)} 个")
            print(f"  最佳检测时点: {best_time}周")
            print(f"  该时点指标:")
            print(f"    达标率: {best_metrics['达标率']:.2%}")
            print(f"    风险等级: {best_metrics['风险等级']:.1f}")
            print(f"    检测成本: {best_metrics['检测成本']:.2f}")
            print(f"    贴近度(越接近1越优): {best_metrics['贴近度']:.4f}")

        # 整理结果
        self.optimal_results = pd.DataFrame(optimal_list)
        return self.optimal_results

    def visualize(self):
        """增强可视化分析结果"""
        if self.cluster_data is None or self.optimal_results is None:
            print("无数据可可视化")
            return

        # 创建结果可视化子目录
        try:
            os.makedirs('results/visualizations', exist_ok=True)
        except:
            pass

        # 1. 绘制BMI分布与聚类中心图
        plt.figure(figsize=(12, 6))
        sns.histplot(data=self.cluster_data, x='BMI', hue='聚类标签', multiple='stack', bins=30, palette='tab10')

        # 标记聚类中心
        centers = self.fcm.get_centers()
        sorted_centers = centers[np.argsort(centers)]
        for i, center in enumerate(sorted_centers):
            plt.axvline(x=center, color=f'C{i}', linestyle='--', alpha=0.7)
            plt.text(center, plt.ylim()[1] * 0.95, f'组{i + 1}中心: {center:.1f}',
                     rotation=90, va='top', ha='center', fontweight='bold', color=f'C{i}')

        plt.xlabel('BMI值')
        plt.ylabel('样本数量')
        plt.title('各BMI聚类组的分布与中心值')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig('results/visualizations/1_BMI分布与聚类中心.png', dpi=300)
        plt.show()

        # 2. 绘制隶属度分布图
        plt.figure(figsize=(12, 6))
        plot_data = self.cluster_data.sort_values('BMI')
        clusters = sorted(plot_data['聚类标签'].unique())

        for cluster in clusters:
            plt.plot(plot_data['BMI'], plot_data[f'隶属度_组{cluster + 1}'],
                     label=f'组{cluster + 1}', linewidth=2, alpha=0.8)

        # 标记聚类中心
        for i, center in enumerate(sorted_centers):
            plt.axvline(x=center, color=f'C{i}', linestyle='--', alpha=0.7)

        plt.xlabel('BMI值')
        plt.ylabel('隶属度')
        plt.title('FCM聚类隶属度分布（体现模糊分组特性）')
        plt.legend(title='聚类组', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig('results/visualizations/2_隶属度分布图.png', dpi=300)
        plt.show()

        # 3. 为每个聚类组绘制指标趋势图
        clusters = sorted(self.cluster_data['聚类标签'].unique())
        for cluster in clusters:
            if cluster not in self.group_indicators or len(self.group_indicators[cluster]) == 0:
                continue

            indicators = self.group_indicators[cluster]
            best_time = self.optimal_results[
                self.optimal_results['聚类组'] == cluster + 1
                ]['最佳检测时点(周)'].values[0]

            fig, ax1 = plt.subplots(figsize=(10, 5))

            # 达标率（左侧轴）
            ax1.plot(indicators['孕周'], indicators['达标率'] * 100, 'o-',
                     color='green', label='达标率(%)', alpha=0.8)
            ax1.set_xlabel('孕周')
            ax1.set_ylabel('达标率 (%)', color='green')
            ax1.tick_params(axis='y', labelcolor='green')
            ax1.set_ylim(0, 100)

            # 风险等级（右侧轴）
            ax2 = ax1.twinx()
            ax2.plot(indicators['孕周'], indicators['风险等级'], 's-',
                     color='red', label='风险等级', alpha=0.8)
            ax2.set_ylabel('风险等级', color='red')
            ax2.tick_params(axis='y', labelcolor='red')
            ax2.set_ylim(0, max(indicators['风险等级']) * 1.1)

            # 标记最佳时点
            ax1.axvline(x=best_time, color='blue', linestyle='--',
                        label=f'最佳时点: {best_time}周')

            # 标题和图例
            bmi_range = self.optimal_results[
                self.optimal_results['聚类组'] == cluster + 1
                ]['BMI范围'].values[0]
            plt.title(f'组{cluster + 1} (BMI范围: {bmi_range}) 各指标趋势')

            # 合并图例
            lines1, labels1 = ax1.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax1.legend(lines1 + lines2, labels1 + labels2, loc='best')

            plt.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(f'results/visualizations/3_组{cluster + 1}_指标趋势图.png', dpi=300)
            plt.show()

        # 4. 绘制最佳时点对比图
        plt.figure(figsize=(14, 7))
        ax1 = plt.gca()

        # 柱状图：最佳时点
        clusters = self.optimal_results['聚类组']
        best_times = self.optimal_results['最佳检测时点(周)']
        bars = ax1.bar(clusters, best_times, color='skyblue', edgecolor='black', alpha=0.8)

        # 添加数值标签
        for bar, time in zip(bars, best_times):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                     f'{time}', ha='center', va='bottom', fontweight='bold')

        # 折线图：达标率
        ax2 = ax1.twinx()
        rates = self.optimal_results['达标率'] * 100
        ax2.plot(clusters, rates, 'ro-', linewidth=2, markersize=8, label='达标率(%)')
        ax2.set_ylabel('达标率 (%)', color='red')
        ax2.tick_params(axis='y', labelcolor='red')
        ax2.set_ylim(0, 100)

        ax1.set_xlabel('聚类组')
        ax1.set_ylabel('最佳检测时点(周)')
        ax1.set_title('各BMI组最佳检测时点与达标率对比')
        ax1.set_xticks(clusters)
        ax1.set_xticklabels([f'组{c}\nBMI{self.optimal_results[self.optimal_results["聚类组"] == c]["BMI范围"].iloc[0]}'
                             for c in clusters], rotation=30)
        ax1.grid(axis='y', alpha=0.3)
        ax2.legend(loc='upper right')

        plt.tight_layout()
        plt.savefig('results/visualizations/4_最佳时点对比图.png', dpi=300)
        plt.show()

    def generate_conclusion(self):
        """生成清晰的结论摘要"""
        if self.optimal_results is None:
            print("无结果可生成结论")
            return

        print("\n" + "=" * 80)
        print("                      分析结论摘要                      ")
        print("=" * 80)

        # 1. 总体结论
        print("\n1. 总体结论:")
        print(f"   本研究通过FCM模糊聚类将{len(self.cluster_data)}例男胎样本的BMI分为"
              f"{len(self.optimal_results)}个组别，每组根据TOPSIS方法选择了最佳NIPT检测时点。")
        print(f"   最佳检测时点范围为{self.optimal_results['最佳检测时点(周)'].min():.1f}周至"
              f"{self.optimal_results['最佳检测时点(周)'].max():.1f}周。")

        # 2. 各组详细结论
        print("\n2. 各组最佳检测时点建议:")
        for _, row in self.optimal_results.iterrows():
            print(f"   组{row['聚类组']} (BMI {row['BMI范围']}):")
            print(f"      - 最佳检测时点: {row['最佳检测时点(周)']}周")
            print(f"      - 该时点特性: 达标率{row['达标率']:.2%}，风险等级{row['风险等级']:.1f}，"
                  f"检测成本{row['检测成本']:.2f}")
            print(f"      - 样本量: {row['样本数']}例，占总样本{row['样本数'] / len(self.cluster_data):.2%}")

        # 3. 趋势分析
        print("\n3. 趋势分析:")
        bmi_centers = self.optimal_results['BMI中心值']
        best_weeks = self.optimal_results['最佳检测时点(周)']
        if bmi_centers.nunique() < 2 or best_weeks.nunique() < 2:
            print("   各组最佳检测时点相同，相关系数无定义。")
            print("\n" + "=" * 80)
            return

        correlation = np.corrcoef(bmi_centers, best_weeks)[0, 1]

        if correlation > 0.3:
            print(f"   正相关趋势: BMI值与最佳检测时点呈正相关(r={correlation:.2f})，"
                  "BMI越高，建议检测时间越晚。")
        elif correlation < -0.3:
            print(f"   负相关趋势: BMI值与最佳检测时点呈负相关(r={correlation:.2f})，"
                  "BMI越高，建议检测时间越早。")
        else:
            print(f"   无明显相关: BMI值与最佳检测时点相关性较弱(r={correlation:.2f})。")

        print("\n" + "=" * 80)

    def save_results(self):
        """保存分析结果"""
        # 创建结果目录
        try:
            os.makedirs('results/data', exist_ok=True)
        except:
            pass

        if self.optimal_results is not None:
            # 保存最佳时点结果（增加可读性）
            result_df = self.optimal_results.copy()
            result_df['达标率'] = result_df['达标率'].apply(lambda x: f"{x:.2%}")
            result_df['风险等级'] = result_df['风险等级'].apply(lambda x: f"{x:.1f}")
            result_df['检测成本'] = result_df['检测成本'].apply(lambda x: f"{x:.2f}")
            result_df['贴近度'] = result_df['贴近度'].apply(lambda x: f"{x:.4f}")
            result_df['BMI中心值'] = result_df['BMI中心值'].apply(lambda x: f"{x:.1f}")

            result_df.to_csv('results/data/最佳时点分析结果.csv', index=False, encoding='utf-8-sig')
            self.cluster_data.to_csv('results/data/聚类结果数据.csv', index=False, encoding='utf-8-sig')

            # 保存各组指标数据
            for cluster_id, indicators in self.group_indicators.items():
                indicators.to_csv(f'results/data/组{cluster_id + 1}_各孕周指标.csv',
                                  index=False, encoding='utf-8-sig')

            print("\n分析结果已保存至 'results' 目录:")
            print("  - data/最佳时点分析结果.csv: 各组最佳检测时间及指标")
            print("  - data/聚类结果数据.csv: 所有样本的聚类标签和隶属度")
            print("  - data/组X_各孕周指标.csv: 每组在不同孕周的详细指标")
            print("  - visualizations/: 所有可视化图表")


def main(data_path, n_clusters=2):
    """主函数"""
    print("=" * 80)
    print("          男胎BMI分组与最佳NIPT时点分析（FCM+TOPSIS）          ")
    print("=" * 80)

    # 创建分析器并运行分析
    analyzer = NIPTAnalyzer()
    results = analyzer.analyze(str(data_path), n_clusters=n_clusters)

    if results is not None:
        # 可视化结果
        analyzer.visualize()
        # 保存结果
        analyzer.save_results()
        # 生成结论摘要
        analyzer.generate_conclusion()

    print("\n分析完成")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FCM + TOPSIS NIPT timing analysis")
    parser.add_argument("--data", type=Path, required=True,
                        help="Path to the competition workbook (附件.xlsx)")
    parser.add_argument("--clusters", type=int, default=2,
                        help="Number of FCM clusters (default: 2, matching the paper conclusion)")
    args = parser.parse_args()
    main(args.data.resolve(), args.clusters)
