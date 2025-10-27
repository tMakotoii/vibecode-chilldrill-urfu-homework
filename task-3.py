import matplotlib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
import statsmodels.api as sm

matplotlib.use('Agg')
warnings.filterwarnings('ignore')


print("РЕГРЕССИОННЫЙ АНАЛИЗ: Доходы населения от социально-экономических показателей")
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


# Зависимая переменная - доходы
income_df = load_csv_data('4.5-median-salary.csv')
income_df['2022'] = income_df['2022'].apply(parse_number)
income_data = income_df[['Субъект РФ', '2022']].dropna().rename(columns={'2022': 'Доходы'})

# Независимые переменные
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

# Загрузка и объединение данных
all_data = [income_data]
for var_name, file_path in independent_vars.items():
    df = load_csv_data(file_path)
    df['2022'] = df['2022'].apply(parse_number)
    temp_df = df[['Субъект РФ', '2022']].dropna().rename(columns={'2022': var_name})
    all_data.append(temp_df)

merged_data = all_data[0]
for i in range(1, len(all_data)):
    merged_data = pd.merge(merged_data, all_data[i], on='Субъект РФ', how='inner')

print(f"Регионов для анализа: {len(merged_data)}")

# Шаг 2: Регрессионный анализ
print("\n" + "="*50)
print("РЕГРЕССИОННЫЙ АНАЛИЗ")
print("="*50)

# Подготовка данных
X = merged_data.drop(['Субъект РФ', 'Доходы'], axis=1)
y = merged_data['Доходы']

# Нормировка данных
#  Z-score нормализация c помощью метода StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Линейная регрессия
lr_model = LinearRegression()
lr_model.fit(X_scaled, y)
y_pred = lr_model.predict(X_scaled)

# Метрики качества
r2 = r2_score(y, y_pred)
rmse = np.sqrt(mean_squared_error(y, y_pred))

print("КАЧЕСТВО МОДЕЛИ:")
print(f"R² (коэффициент детерминации): {r2:.4f} - модель объясняет {r2*100:.2f}% вариации доходов")
print(f"RMSE (средняя ошибка): {rmse:.2f} руб.")

# Статистическая значимость
# Добавляет столбец единиц к матрице признаков для учета свободного члена (intercept) в уравнении регрессии
X_with_const = sm.add_constant(X_scaled)

# Создает объект линейной регрессии
# OLS - Метод наименьших квадратов
model_sm = sm.OLS(y, X_with_const).fit()

# анализ статистической значимости коэффициентов регрессии
print("\nСТАТИСТИЧЕСКАЯ ЗНАЧИМОСТЬ ПЕРЕМЕННЫХ:")
for i, col in enumerate(X.columns):
    p_value = model_sm.pvalues[i+1]
    significance = "ЗНАЧИМ" if p_value < 0.05 else "НЕ ЗНАЧИМ"
    coef = lr_model.coef_[i]
    print(f"  {col:30}: {coef:7.2f} (p-value: {p_value:.4f}) - {significance}")

# Шаг 3: Визуализация результатов
print("\n" + "="*50)
print("ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ")
print("="*50)

# ТОЛЬКО ОДИН ГРАФИК - Фактические vs Предсказанные значения
plt.figure(figsize=(10, 6))
plt.scatter(y, y_pred, alpha=0.7)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
plt.xlabel('Фактические доходы, руб.')
plt.ylabel('Предсказанные доходы, руб.')
plt.title(f'Регрессионный анализ: Фактические vs Предсказанные доходы\nR² = {r2:.3f}')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('regression_results.png', dpi=300, bbox_inches='tight')
plt.close()

print("График сохранен в 'regression_results.png'")

# Шаг 4: Итоговые выводы
print("\n" + "="*50)
print("ИТОГОВЫЕ ВЫВОДЫ")
print("="*50)

print("1. КАЧЕСТВО МОДЕЛИ:")
print(f"   - Модель объясняет {r2*100:.1f}% дисперсии доходов")
print(f"   - Средняя ошибка прогноза: ±{rmse:.0f} руб.")

print("\n2. ВЛИЯНИЕ ФАКТОРОВ:")
significant_vars = [(X.columns[i], lr_model.coef_[i]) for i in range(len(X.columns))
                   if model_sm.pvalues[i+1] < 0.05]
significant_vars.sort(key=lambda x: abs(x[1]), reverse=True)

if significant_vars:
    print("   - Статистически значимые факторы:")
    for var, coef in significant_vars:
        direction = "увеличивают" if coef > 0 else "снижают"
        print(f"     * {var}: {direction} доходы")
else:
    print("   - Ни один фактор не показал статистической значимости")

print("\n3. ПРАКТИЧЕСКИЕ ВЫВОДЫ:")
print(f"   - Анализ основан на данных {len(merged_data)} регионов")
print("   - Выявлены ключевые факторы, влияющие на уровень доходов")
print("   - Результаты могут использоваться для прогнозирования")

print(f"\nРЕГРЕССИОННЫЙ АНАЛИЗ ЗАВЕРШЕН!")