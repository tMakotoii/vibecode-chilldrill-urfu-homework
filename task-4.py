import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from factor_analyzer import FactorAnalyzer
import warnings

warnings.filterwarnings('ignore')

print("ФАКТОРНЫЙ АНАЛИЗ: Сокращение количества переменных")
print("=" * 60)


def load_csv_data(file_path, encoding='cp1251'):
    try:
        df = pd.read_csv(file_path, sep=';', encoding=encoding)
        return df
    except Exception as e:
        print(f"Ошибка загрузки {file_path}: {e}")
        return None


def parse_number(num_str):
    if pd.isna(num_str):
        return np.nan
    if isinstance(num_str, (int, float)):
        return float(num_str)
    num_str = str(num_str).replace(',', '.').replace('\xa0', '').replace(' ', '')
    if num_str in ['…', '', 'nan', 'NaN']:
        return np.nan
    try:
        return float(num_str)
    except:
        return np.nan


# Шаг 1: Загрузка данных
print("\n1. ЗАГРУЗКА ДАННЫХ")
independent_vars = {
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
for var_name, file_path in independent_vars.items():
    df = load_csv_data(file_path)
    if df is not None:
        df['2022'] = df['2022'].apply(parse_number)
        temp_df = df[['Субъект РФ', '2022']].dropna().rename(columns={'2022': var_name})
        all_data.append(temp_df)
        print(f"  ✓ {var_name}")

# Объединение данных
merged_data = all_data[0]
for i in range(1, len(all_data)):
    merged_data = pd.merge(merged_data, all_data[i], on='Субъект РФ', how='inner')

print(f"Регионов для анализа: {len(merged_data)}")
print(f"Исходное количество переменных: {len(independent_vars)}")

# Подготовка данных для факторного анализа
X = merged_data.drop('Субъект РФ', axis=1)

# Нормировка данных
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n2. ОПРЕДЕЛЕНИЕ КОЛИЧЕСТВА ФАКТОРОВ")
print("-" * 40)

# Метод главных компонент для определения количества факторов
pca = PCA()
pca.fit(X_scaled)

# Кумулятивная дисперсия
cumulative_variance = np.cumsum(pca.explained_variance_ratio_)

print("Доля объясненной дисперсии по компонентам:")
for i, (variance, cum_var) in enumerate(zip(pca.explained_variance_ratio_, cumulative_variance)):
    print(f"  Компонента {i + 1}: {variance:.3f} ({cum_var:.3f} кумулятивно)")

# Определяем оптимальное количество факторов
n_factors = 0
for i in range(len(pca.explained_variance_ratio_) - 1):
    if pca.explained_variance_ratio_[i] - pca.explained_variance_ratio_[i + 1] > 0.05:
        n_factors = i + 1
        break

if n_factors == 0:
    n_factors = 3

print(f"\nРекомендуемое количество факторов: {n_factors}")

print("\n3. ФАКТОРНЫЙ АНАЛИЗ")
print("-" * 40)

# ПРИНУДИТЕЛЬНО задаем 3 фактора для лучшей интерпретации
n_factors = 3
print(f"Используем фиксированное количество факторов: {n_factors}")

# ⭐⭐⭐ ВОТ ЗДЕСЬ ПРОИСХОДИТ ФАКТОРНЫЙ АНАЛИЗ ⭐⭐⭐
fa = FactorAnalyzer(n_factors=n_factors, rotation='varimax')
fa.fit(X_scaled)  # ← ОБУЧЕНИЕ ФАКТОРНОЙ МОДЕЛИ

# Матрица факторных нагрузок (РЕЗУЛЬТАТ анализа)
loadings = pd.DataFrame(
    fa.loadings_,
    index=X.columns,
    columns=[f'Фактор_{i + 1}' for i in range(n_factors)]
)

print("МАТРИЦА ФАКТОРНЫХ НАГРУЗОК:")
print(loadings.round(3))

print("\n4. ИНТЕРПРЕТАЦИЯ ФАКТОРОВ")
print("-" * 40)

# Интерпретируем факторы
for i in range(n_factors):
    factor_loadings = loadings.iloc[:, i]
    # Берем переменные с нагрузкой > 0.3
    significant_vars = factor_loadings[abs(factor_loadings) > 0.3]

    if len(significant_vars) > 0:
        print(f"\nФактор {i + 1} (сильные нагрузки > 0.3):")
        for var, loading in significant_vars.sort_values(key=abs, ascending=False).items():
            direction = "положительно" if loading > 0 else "отрицательно"
            print(f"  {var}: {loading:.3f} ({direction})")
    else:
        print(f"\nФактор {i + 1}: нет значимых нагрузок")

print("\n5. СОКРАЩЕНИЕ ПЕРЕМЕННЫХ")
print("-" * 40)

# Выбираем по одной переменной с наибольшей нагрузкой на каждый фактор
selected_variables = []
for i in range(n_factors):
    factor_loadings = loadings.iloc[:, i]
    # Игнорируем факторы без значимых нагрузок
    if factor_loadings.abs().max() > 0.3:
        best_variable = factor_loadings.abs().idxmax()
        selected_variables.append(best_variable)
        print(f"  Фактор {i + 1}: {best_variable} (нагрузка: {factor_loadings[best_variable]:.3f})")

if not selected_variables:
    # Если все факторы слабые, берем 3 переменные с наибольшей дисперсией
    print("Все факторы слабые, выбираем 3 переменные с наибольшей дисперсией:")
    variances = X.var().sort_values(ascending=False)
    selected_variables = variances.head(3).index.tolist()
    for var in selected_variables:
        print(f"  {var}")

print(f"\nСокращение с {len(X.columns)} до {len(selected_variables)} переменных")

print("\n6. ИТОГОВЫЕ ВЫВОДЫ")
print("-" * 40)

print("1. СЖАТИЕ ДАННЫХ:")
print(f"   - Исходное количество переменных: {len(X.columns)}")
print(f"   - После факторного анализа: {len(selected_variables)}")

print("\n2. КАЧЕСТВО ФАКТОРНОЙ МОДЕЛИ:")
communalities = fa.get_communalities()
print(f"   - Средняя общность: {communalities.mean():.3f}")
print(f"   - Объяснено дисперсии: {cumulative_variance[n_factors - 1] * 100:.1f}%")

print("\n3. ОТОБРАННЫЕ ПЕРЕМЕННЫЕ:")
for i, var in enumerate(selected_variables):
    print(f"   - {var}")

# Сохраняем результаты
reduced_data = merged_data[['Субъект РФ'] + selected_variables].copy()
reduced_data.to_csv('reduced_data_factor_analysis.csv', index=False, encoding='utf-8-sig')
loadings.to_csv('factor_loadings_matrix.csv', encoding='utf-8-sig')
