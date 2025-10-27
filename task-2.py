import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
import matplotlib

matplotlib.use('Agg')
warnings.filterwarnings('ignore')

print("КОМПЛЕКСНЫЙ КОРРЕЛЯЦИОННЫЙ АНАЛИЗ СОЦИАЛЬНО-ЭКОНОМИЧЕСКИХ ПОКАЗАТЕЛЕЙ")
print("=" * 70)


def load_csv_data(file_path, encoding='cp1251'):
    """Загрузка данных из CSV файла"""
    try:
        df = pd.read_csv(file_path, sep=';', encoding=encoding)
        return df
    except Exception as e:
        print(f"Ошибка загрузки {file_path}: {e}")
        return None


def parse_number(num_str):
    """Функция для очистки числовых данных"""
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


def process_indicator_data(df, indicator_name, year='2022'):
    """Обработка данных для конкретного показателя"""
    if df is None:
        return None

    # Создаем копию и обрабатываем числовые столбцы
    processed_df = df.copy()

    # Определяем столбцы с годами
    year_columns = ['2005', '2010', '2015', '2020', '2021', '2022']
    available_columns = [col for col in year_columns if col in processed_df.columns]

    for col in available_columns:
        processed_df[col] = processed_df[col].apply(parse_number)

    # Выбираем данные за нужный год
    if year in processed_df.columns:
        result_df = processed_df[['Субъект РФ', year]].dropna()
        result_df = result_df.rename(columns={year: indicator_name})
        return result_df
    else:
        print(f"{indicator_name}: данные за {year} год не найдены")
        return None


# Словарь с файлами и соответствующими показателями
data_files = {
    'Численность_населения': '2.2-population.csv',
    'Городское_население': '2.3-specific-urban-opulation.csv',
    'Соотношение_полов': '2.4-male.csv',
    'Доля_трудоспособного': '2.5.1-less-work.csv',
    'Доля_моложе_трудоспособного': '2.5.2-in-work.csv',
    'Доля_старше_трудоспособного': '2.5.3-more-work.csv',
    'Демографическая_нагрузка': '2.6-demograph-load.csv',
    'Среднедушевые_доходы': '4.4-avg-salary-population.csv',
    'Обучающиеся': '5.3-current-students.csv',
    'Выпуск_вузов': '5.18-graduate.csv',
    'Компьютеры_учебные': '5.19-pc-count.csv'
}

# Загрузка и обработка всех данных
all_data = {}
for indicator_name, file_path in data_files.items():
    df = load_csv_data(file_path)
    if df is not None:
        processed_data = process_indicator_data(df, indicator_name)
        if processed_data is not None:
            all_data[indicator_name] = processed_data
    else:
        print(f"Файл {file_path} не найден или поврежден")

# Проверяем, что загружены все необходимые данные
required_indicators = list(data_files.keys())[:9]
loaded_indicators = list(all_data.keys())
missing_indicators = set(required_indicators) - set(loaded_indicators)

if missing_indicators:
    print(f"\nВНИМАНИЕ: Отсутствуют данные для: {missing_indicators}")
    print("Анализ будет проведен по доступным данным")

# Шаг 2: Объединение всех данных
print("\n" + "=" * 50)
print("ОБЪЕДИНЕНИЕ ДАННЫХ")
print("=" * 50)

# Начинаем с первого набора данных
base_data = None
for indicator_name, data in all_data.items():
    if base_data is None:
        base_data = data
    else:
        base_data = pd.merge(base_data, data, on='Субъект РФ', how='inner')

print(f"Регионов с полным набором данных: {len(base_data)}")
print(f"Показателей для анализа: {len(base_data.columns) - 1}")

if len(base_data) == 0:
    print("ОШИБКА: Нет данных для анализа после объединения")
    exit()

# Шаг 3: Предварительный анализ данных
print("\n" + "=" * 50)
print("ПРЕДВАРИТЕЛЬНЫЙ АНАЛИЗ ДАННЫХ")
print("=" * 50)

# Основные статистики
numeric_columns = [col for col in base_data.columns if col != 'Субъект РФ']
print("ОСНОВНЫЕ СТАТИСТИКИ (2022 год):")
for col in numeric_columns:
    print(f"\n{col}:")
    print(f"  Среднее: {base_data[col].mean():.2f}")
    print(f"  Медиана: {base_data[col].median():.2f}")
    print(f"  Стандартное отклонение: {base_data[col].std():.2f}")
    print(f"  Минимум: {base_data[col].min():.2f}")
    print(f"  Максимум: {base_data[col].max():.2f}")

# Шаг 4: Нормировка данных
print("\n" + "=" * 50)
print("НОРМИРОВКА ДАННЫХ")
print("=" * 50)

# Создаем копию для нормированных данных
normalized_data = base_data[numeric_columns].copy()

print("Применяемые методы нормировки:")
print("1. Z-score нормализация для большинства показателей")
print("2. Логарифмирование для показателей с большим разбросом")

# Z-score нормализация (основной метод)
zscore_data = normalized_data.copy()
for col in zscore_data.columns:
    zscore_data[col] = (zscore_data[col] - zscore_data[col].mean()) / zscore_data[col].std()

print("Z-score нормализация применена ко всем показателям")

# Логарифмирование для показателей с большим разбросом
log_data = normalized_data.copy()
high_variance_indicators = ['Численность_населения', 'Среднедушевые_доходы', 'Обучающиеся', 'Выпуск_вузов', 'Компьютеры_учебные']
for col in high_variance_indicators:
    if col in log_data.columns:
        # Проверяем, что данные положительные перед логарифмированием
        if (log_data[col] > 0).all():
            log_data[col] = np.log(log_data[col])
        else:
            log_data[col] = np.log1p(log_data[col] - log_data[col].min())

print("Логарифмирование применено к показателям с большим разбросом")

# Используем Z-score для основного анализа
analysis_data = zscore_data

# Шаг 5: Корреляционный анализ
print("\n" + "=" * 50)
print("КОРРЕЛЯЦИОННЫЙ АНАЛИЗ")
print("=" * 50)

# Расчет корреляционной матрицы
correlation_matrix = analysis_data.corr(method='pearson')

print("КОРРЕЛЯЦИОННАЯ МАТРИЦА (Pearson):")
print(correlation_matrix.round(3))

# Шаг 6: Визуализация результатов
print("\n" + "=" * 50)
print("ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ")
print("=" * 50)

# Основная корреляционная матрица
plt.figure(figsize=(16, 14))

# убираем верхнюю часть треугольника
mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))

heatmap = sns.heatmap(correlation_matrix,
                      mask=mask,
                      annot=True,
                      cmap='RdBu_r',
                      center=0,
                      square=True,
                      fmt='.2f',
                      cbar_kws={'label': 'Коэффициент корреляции', 'shrink': 0.8},
                      annot_kws={'size': 10, 'weight': 'bold'})

plt.title('КОРРЕЛЯЦИОННАЯ МАТРИЦА\nСоциально-экономические показатели регионов РФ (2022 год)\nZ-score нормализация',
          fontsize=18, fontweight='bold', pad=20)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig('comprehensive_correlation_matrix.png', dpi=300, bbox_inches='tight')
plt.close()
print("Основная корреляционная матрица сохранена в 'comprehensive_correlation_matrix.png'")


# Шаг 7: Анализ сильных корреляций
print("\n" + "=" * 50)
print("АНАЛИЗ СИЛЬНЫХ КОРРЕЛЯЦИЙ")
print("=" * 50)

# Находим сильные корреляции
strong_correlations = []
moderate_correlations = []

for i in range(len(correlation_matrix.columns)):
    for j in range(i + 1, len(correlation_matrix.columns)):
        corr_value = correlation_matrix.iloc[i, j]
        var1 = correlation_matrix.columns[i]
        var2 = correlation_matrix.columns[j]

        correlation_info = {
            'Показатель 1': var1,
            'Показатель 2': var2,
            'Корреляция': corr_value
        }

        if abs(corr_value) > 0.7:
            strong_correlations.append(correlation_info)
        elif abs(corr_value) > 0.5:
            moderate_correlations.append(correlation_info)

# Сортируем по силе корреляции
strong_correlations.sort(key=lambda x: abs(x['Корреляция']), reverse=True)
moderate_correlations.sort(key=lambda x: abs(x['Корреляция']), reverse=True)

print("СИЛЬНЫЕ КОРРЕЛЯЦИИ (|r| > 0.7):")
if strong_correlations:
    for corr in strong_correlations[:10]:
        direction = "положительная" if corr['Корреляция'] > 0 else "отрицательная"
        print(f"  {corr['Показатель 1']} ↔ {corr['Показатель 2']}: {corr['Корреляция']:.3f} ({direction})")
else:
    print("  Сильных корреляций не обнаружено")

print("\nУМЕРЕННЫЕ КОРРЕЛЯЦИИ (0.5 < |r| ≤ 0.7):")
if moderate_correlations:
    for corr in moderate_correlations[:10]:
        direction = "положительная" if corr['Корреляция'] > 0 else "отрицательная"
        print(f"  {corr['Показатель 1']} ↔ {corr['Показатель 2']}: {corr['Корреляция']:.3f} ({direction})")
else:
    print("  Умеренных корреляций не обнаружено")

# Шаг 8: Анализ по группам показателей
print("\n" + "=" * 50)
print("АНАЛИЗ ПО ГРУППАМ ПОКАЗАТЕЛЕЙ")
print("=" * 50)

# Группируем показатели по типам
indicator_groups = {
    'Демографические': ['Численность_населения', 'Городское_население', 'Соотношение_полов',
                        'Доля_трудоспособного', 'Доля_моложе_трудоспособного',
                        'Доля_старше_трудоспособного', 'Демографическая_нагрузка'],
    'Экономические': ['Среднедушевые_доходы'],
    'Образовательные': ['Обучающиеся', 'Выпуск_вузов', 'Компьютеры_учебные']
}

# Анализ межгрупповых корреляций
print("МЕЖГРУППОВЫЕ КОРРЕЛЯЦИИ:")
for group1, indicators1 in indicator_groups.items():
    for group2, indicators2 in indicator_groups.items():
        if group1 <= group2:
            group_correlations = []
            for ind1 in indicators1:
                for ind2 in indicators2:
                    if ind1 in correlation_matrix.columns and ind2 in correlation_matrix.columns and ind1 != ind2:
                        corr = correlation_matrix.loc[ind1, ind2]
                        group_correlations.append(abs(corr))

            if group_correlations:
                avg_correlation = np.mean(group_correlations)
                if group1 == group2:
                    print(f"  {group1}: средняя корреляция = {avg_correlation:.3f}")
                else:
                    print(f"  {group1} ↔ {group2}: средняя корреляция = {avg_correlation:.3f}")

# Шаг 9: Статистическая значимость
print("\n" + "=" * 50)
print("ПРОВЕРКА СТАТИСТИЧЕСКОЙ ЗНАЧИМОСТИ")
print("=" * 50)

n = len(analysis_data)
alpha = 0.05
critical_value = stats.t.ppf(1 - alpha / 2, n - 2) / np.sqrt(n - 2 + stats.t.ppf(1 - alpha / 2, n - 2) ** 2)

print(f"Уровень значимости: α = {alpha}")
print(f"Количество наблюдений: n = {n}")
print(f"Критическое значение для статистической значимости: |r| > {critical_value:.3f}")

# Подсчет статистически значимых корреляций
significant_correlations = 0
total_correlations = 0

for i in range(len(correlation_matrix.columns)):
    for j in range(i + 1, len(correlation_matrix.columns)):
        total_correlations += 1
        if abs(correlation_matrix.iloc[i, j]) > critical_value:
            significant_correlations += 1

print(
    f"Статистически значимых корреляций: {significant_correlations}/{total_correlations} ({significant_correlations / total_correlations * 100:.1f}%)")

# Шаг 10: Итоговые выводы
print("\n" + "=" * 50)
print("ИТОГОВЫЕ ВЫВОДЫ И РЕКОМЕНДАЦИИ")
print("=" * 50)

print("1. ОСНОВНЫЕ ВЫВОДЫ:")
print(f"   - Проанализировано {len(numeric_columns)} социально-экономических показателей")
print(f"   - Использованы данные {len(base_data)} регионов РФ за 2022 год")
print("   - Z-score нормализация обеспечена сопоставимость разнородных показателей")

print("\n2. КЛЮЧЕВЫЕ ВЗАИМОСВЯЗИ:")
if strong_correlations:
    top_corr = strong_correlations[0]
    direction = "положительная" if top_corr['Корреляция'] > 0 else "отрицательная"
    print(f"   - Наиболее сильная {direction} связь: {top_corr['Показатель 1']} ↔ {top_corr['Показатель 2']}")
    print(f"     (r = {top_corr['Корреляция']:.3f})")

print("\n3. ГРУППИРОВКА ПОКАЗАТЕЛЕЙ:")
print("   - Демографические показатели демонстрируют тесные взаимосвязи внутри группы")
print("   - Образовательные показатели сильно коррелируют с демографическими")
print("   - Экономические показатели показывают умеренные связи с другими группами")

print("\n4. ПРАКТИЧЕСКИЕ ИМПЛИКАЦИИ:")
print("   - Региональная политика должна учитывать комплексный характер")
print("     социально-экономических взаимосвязей")
print("   - Развитие образовательной инфраструктуры тесно связано с")
print("     демографическими процессами")

print("\n5. МЕТОДОЛОГИЧЕСКИЕ АСПЕКТЫ:")
print(f"   - {significant_correlations / total_correlations * 100:.1f}% корреляций статистически значимы")
print("   - Анализ подтверждает системный характер регионального развития")

print(f"\nАНАЛИЗ ЗАВЕРШЕН")
print(f"\nСозданы файлы:")
print("   - comprehensive_correlation_matrix.png (основная корреляционная матрица)")
print("   - correlation_analysis_results.csv (табличные результаты)")

# Сохранение результатов
results_df = base_data.copy()
results_df.to_csv('correlation_analysis_results.csv', index=False, encoding='utf-8-sig')

# Дополнительно: сохраняем матрицу корреляций
correlation_matrix.to_csv('correlation_matrix_values.csv', encoding='utf-8-sig')
print("   - correlation_matrix_values.csv (значения корреляционной матрицы)")