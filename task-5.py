import matplotlib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
import warnings

matplotlib.use('Agg')
warnings.filterwarnings('ignore')

print("КЛАСТЕРИЗАЦИЯ СУБЪЕКТОВ РФ")
print("=" * 50)

# Загрузка данных из задания 3
print("\n1. ЗАГРУЗКА ДАННЫХ")
try:
    data_files = {
        'Численность_населения': '2.2-population.csv',
        'Городское_население': '2.3-specific-urban-opulation.csv',
        'Соотношение_полов': '2.4-male.csv',
        'Доля_трудоспособного': '2.5.1-less-work.csv',
        'Доля_моложе_трудоспособного': '2.5.2-in-work.csv',
        'Доля_старше_трудоспособного': '2.5.3-more-work.csv',
        'Демографическая_нагрузка': '2.6-demograph-load.csv',
        'Обучающиеся': '5.3-current-students.csv',
        'Выпуск_вузов': '5.18-graduate.csv',
        'Компьютеры_учебные': '5.19-pc-count.csv'
    }

    all_data = []
    for var_name, file_path in data_files.items():
        df = pd.read_csv(file_path, sep=';', encoding='cp1251')
        df['2022'] = df['2022'].apply(lambda x: float(str(x).replace(',', '.').replace('\xa0', '').replace(' ', ''))
        if pd.notna(x) and str(x) not in ['…', '', 'nan', 'NaN'] else np.nan)
        temp_df = df[['Субъект РФ', '2022']].dropna().rename(columns={'2022': var_name})
        all_data.append(temp_df)

    merged_data = all_data[0]
    for i in range(1, len(all_data)):
        merged_data = pd.merge(merged_data, all_data[i], on='Субъект РФ', how='inner')

    print(f"Загружено {len(merged_data)} регионов")

except Exception as e:
    print(f"Ошибка загрузки: {e}")
    exit()

# Подготовка данных
X = merged_data.drop('Субъект РФ', axis=1)
regions = merged_data['Субъект РФ']

# Нормировка данных
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n2. ОПРЕДЕЛЕНИЕ ОПТИМАЛЬНОГО ЧИСЛА КЛАСТЕРОВ")
print("-" * 40)

# Метод локтя для определения оптимального k
inertia = []
k_range = range(1, 8)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

# Анализ метода локтя
print("Значения инерции:")
for k, i in zip(k_range, inertia):
    print(f"  k={k}: inertia={i:.1f}")

# Автоматическое определение "локтя"
optimal_k = 3
for k in range(1, len(inertia) - 2):
    improvement_ratio = (inertia[k - 1] - inertia[k]) / (inertia[k] - inertia[k + 1])
    if improvement_ratio > 1.5:
        optimal_k = k + 1
        break

print(f"Оптимальное число кластеров: {optimal_k}")

print("\n3. КЛАСТЕРИЗАЦИЯ K-MEANS")
print("-" * 40)

# K-means кластеризация с оптимальным k
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(X_scaled)

data_kmeans = merged_data.copy()
data_kmeans['Кластер_Kmeans'] = kmeans_labels

print("Распределение по кластерам (K-means):")
for cluster in range(optimal_k):
    count = (data_kmeans['Кластер_Kmeans'] == cluster).sum()
    print(f"  Кластер {cluster}: {count} регионов")

print("\n4. ИЕРАРХИЧЕСКАЯ КЛАСТЕРИЗАЦИЯ")
print("-" * 40)

# Иерархическая кластеризация
Z = linkage(X_scaled, method='ward')
hierarchical_labels = fcluster(Z, t=optimal_k, criterion='maxclust') - 1

data_hierarchical = merged_data.copy()
data_hierarchical['Кластер_Hierarchical'] = hierarchical_labels

print("Распределение по кластерам (Иерархическая):")
for cluster in range(optimal_k):
    count = (data_hierarchical['Кластер_Hierarchical'] == cluster).sum()
    print(f"  Кластер {cluster}: {count} регионов")

print("\n5. СРАВНЕНИЕ РЕЗУЛЬТАТОВ")
print("-" * 40)

# Сравнение методов
comparison = pd.crosstab(data_kmeans['Кластер_Kmeans'],
                         data_hierarchical['Кластер_Hierarchical'])
print("Таблица сопряженности:")
print(comparison)

agreement = np.sum(np.diag(comparison)) / len(data_kmeans)
print(f"Согласованность методов: {agreement:.1%}")

print("\n6. ВИЗУАЛИЗАЦИЯ")
print("-" * 40)

# График 1: K-means кластеризация
plt.figure(figsize=(10, 6))
scatter = plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=kmeans_labels, cmap='viridis', alpha=0.7, s=60)
plt.xlabel('Первая компонента')
plt.ylabel('Вторая компонента')
plt.title(f'K-means кластеризация ({optimal_k} кластера)')
plt.colorbar(scatter, label='Кластер')
plt.grid(True, alpha=0.3)
plt.savefig('kmeans_clusters.png', dpi=300, bbox_inches='tight')
plt.close()
print("K-means кластеризация сохранена в 'kmeans_clusters.png'")

# График 2: Дендрограмма
plt.figure(figsize=(12, 6))
dendrogram(Z, truncate_mode='lastp', p=20)
plt.title('Дендрограмма иерархической кластеризации')
plt.xlabel('Регионы')
plt.ylabel('Расстояние')
plt.savefig('dendrogram.png', dpi=300, bbox_inches='tight')
plt.close()
print("Дендрограмма сохранена в 'dendrogram.png'")

print("\n7. ВЫВОДЫ")
print("-" * 40)

print("1. Результаты кластеризации:")
print(f"   - Оптимальное количество кластеров: {optimal_k}")
print(f"   - Согласованность методов: {agreement:.1%}")

print("\n2. Распределение регионов по кластерам:")
for cluster in range(optimal_k):
    cluster_data = data_kmeans[data_kmeans['Кластер_Kmeans'] == cluster]
    sample_regions = cluster_data['Субъект РФ'].head(3).tolist()
    print(f"   - Кластер {cluster}: {len(cluster_data)} регионов")
    print(f"     Примеры: {', '.join(sample_regions)}")

print("\n3. Практическое значение:")
print("   - Выявлены типы регионов со схожими социально-экономическими показателями")
print("   - Результаты могут использоваться для дифференцированной региональной политики")

# Сохранение результатов
data_kmeans.to_csv('clustering_results.csv', index=False, encoding='utf-8-sig')
print("\nРезультаты сохранены в 'clustering_results.csv'")

print(f"\nСозданы файлы:")
print("  - kmeans_clusters.png (K-means кластеризация)")
print("  - dendrogram.png (дендрограмма)")
print("  - clustering_results.csv (табличные результаты)")