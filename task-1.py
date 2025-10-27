import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
import matplotlib

matplotlib.use('Agg')
warnings.filterwarnings('ignore')


def analyze_distribution(data_file, indicator_name):
    """
    Анализирует распределение показателя за 2005 и 2022 годы
    Если данных за 2005 нет - анализирует только 2022 год
    """
    print(f"\n{'=' * 60}")
    print(f"АНАЛИЗ: {indicator_name}")
    print(f"{'=' * 60}")

    # Загрузка данных
    df = pd.read_csv(data_file, sep=';', encoding='cp1251')

    # Функция для очистки числовых данных
    def parse_number(num_str):
        if pd.isna(num_str):
            return np.nan
        if isinstance(num_str, (int, float)):
            return float(num_str)
        num_str = str(num_str).replace(',', '.').replace('\xa0', '').replace(' ', '')
        try:
            return float(num_str)
        except:
            return np.nan

    # Обрабатываем столбцы с годами
    year_columns = ['2005', '2010', '2015', '2020', '2021', '2022']
    for col in year_columns:
        if col in df.columns:
            df[col] = df[col].apply(parse_number)

    # Проверяем наличие данных за 2005 и 2022 годы
    has_2005 = '2005' in df.columns and df['2005'].notna().sum() > 0
    has_2022 = '2022' in df.columns and df['2022'].notna().sum() > 0

    if not has_2022:
        print("ОШИБКА: Нет данных за 2022 год")
        return

    # Подготовка данных для анализа
    if has_2005:
        # Есть данные за оба года
        analysis_df = df.dropna(subset=['2005', '2022']).copy()
        comparison_possible = True
        print(f"Регионов с данными за ОБА года: {len(analysis_df)}")
    else:
        # Данные только за 2022 год
        analysis_df = df.dropna(subset=['2022']).copy()
        comparison_possible = False
        print(f"Регионов с данными за 2022 год: {len(analysis_df)}")
        print("Данные за 2005 год отсутствуют - анализируем только 2022 год")

    # Шаг 1: Построение функций плотности распределения
    plt.style.use('default')

    if comparison_possible:
        # Случай 1: Есть данные за оба года - ОДИН график с двумя кривыми
        fig, ax = plt.subplots(figsize=(12, 8))

        # KDE распределения для обоих годов на одном графике
        sns.kdeplot(analysis_df['2005'], label='2005 год', fill=True, alpha=0.5, ax=ax, color='blue')
        sns.kdeplot(analysis_df['2022'], label='2022 год', fill=True, alpha=0.5, ax=ax, color='orange')
        ax.set_title(f'Функции плотности распределения\n{indicator_name}', fontsize=16, fontweight='bold')
        ax.set_xlabel(indicator_name)
        ax.set_ylabel('Плотность вероятности')
        ax.legend(fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.7)

        plt.tight_layout()
        plt.savefig(f'{indicator_name.replace(" ", "_").lower()}_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()

        print("Построен 1 график с распределениями за 2005 и 2022 годы")

    else:
        # Случай 2: Только 2022 год - ОДИН график с одной кривой
        fig, ax = plt.subplots(figsize=(12, 8))

        sns.kdeplot(analysis_df['2022'], label='2022 год', fill=True, alpha=0.7, ax=ax, color='green')
        ax.set_title(f'Функция плотности распределения\n{indicator_name}', fontsize=16, fontweight='bold')
        ax.set_xlabel(indicator_name)
        ax.set_ylabel('Плотность вероятности')
        ax.legend(fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.7)

        plt.tight_layout()
        plt.savefig(f'{indicator_name.replace(" ", "_").lower()}_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()

        print("Построен 1 график с распределением за 2022 год")

    print(f"График сохранен: {indicator_name.replace(' ', '_').lower()}_distribution.png")

    # Шаг 2: Статистический анализ (остается без изменений)
    print(f"\nСТАТИСТИЧЕСКИЙ АНАЛИЗ:")
    print(f"{'-' * 40}")

    if comparison_possible:
        # Анализ для обоих годов
        print("2022 год:")
        print(f"  Среднее: {analysis_df['2022'].mean():.2f}")
        print(f"  Медиана: {analysis_df['2022'].median():.2f}")
        print(f"  Стандартное отклонение: {analysis_df['2022'].std():.2f}")
        print(f"  Минимум: {analysis_df['2022'].min():.2f}")
        print(f"  Максимум: {analysis_df['2022'].max():.2f}")

        print("\n2005 год:")
        print(f"  Среднее: {analysis_df['2005'].mean():.2f}")
        print(f"  Медиана: {analysis_df['2005'].median():.2f}")
        print(f"  Стандартное отклонение: {analysis_df['2005'].std():.2f}")
        print(f"  Минимум: {analysis_df['2005'].min():.2f}")
        print(f"  Максимум: {analysis_df['2005'].max():.2f}")

        # Критерий Колмогорова-Смирнова
        # stats.ks_2samp() - выполняет тест Колмогорова-Смирнова
        # статистический тест для проверки гипотезы о том, что две выборки происходят из одного и того же распределения.
        ks_statistic, p_value = stats.ks_2samp(analysis_df['2005'], analysis_df['2022'])

        print(f"\nКРИТЕРИЙ КОЛМОГОРОВА-СМИРНОВА:")
        print(f"Статистика KS: {ks_statistic:.4f}")
        print(f"p-value: {p_value:.6f}")

        # Проверка гипотез
        alpha = 0.05 # уровень значимости 5%
        print(f"\nУровень значимости α = {alpha}:")
        if p_value < alpha:
            print("  ✓ Распределения СТАТИСТИЧЕСКИ ЗНАЧИМО РАЗЛИЧАЮТСЯ")
        else:
            print("  × Статистически значимых различий НЕ ОБНАРУЖЕНО")

    else:
        # Анализ только для 2022 года
        print("2022 год (единственный доступный):")
        print(f"  Среднее: {analysis_df['2022'].mean():.2f}")
        print(f"  Медиана: {analysis_df['2022'].median():.2f}")
        print(f"  Стандартное отклонение: {analysis_df['2022'].std():.2f}")
        print(f"  Минимум: {analysis_df['2022'].min():.2f}")
        print(f"  Максимум: {analysis_df['2022'].max():.2f}")
        print(f"  Коэффициент вариации: {(analysis_df['2022'].std() / analysis_df['2022'].mean() * 100):.1f}%")

        # Анализ асимметрии и эксцесса
        skewness = stats.skew(analysis_df['2022'].dropna())
        kurtosis = stats.kurtosis(analysis_df['2022'].dropna())

        print(f"\nФОРМА РАСПРЕДЕЛЕНИЯ:")
        print(f"  Асимметрия: {skewness:.3f}")
        print(f"  Эксцесс: {kurtosis:.3f}")

        # Интерпретация асимметрии
        if abs(skewness) > 1:
            shape = "сильная асимметрия"
        elif abs(skewness) > 0.5:
            shape = "умеренная асимметрия"
        else:
            shape = "слабая асимметрия"

        direction = "правосторонняя" if skewness > 0 else "левосторонняя"
        print(f"  Характер: {shape}, {direction}")

    # Дополнительная информация
    print(f"\nДОПОЛНИТЕЛЬНАЯ ИНФОРМАЦИЯ:")
    print(f"  Всего регионов в данных: {len(df)}")
    print(f"  Регионов в анализе: {len(analysis_df)}")

    if comparison_possible:
        # Анализ изменений
        changes = analysis_df['2022'] - analysis_df['2005']
        print(f"  Среднее изменение: {changes.mean():.2f}")
        print(f"  Регионов с ростом: {(changes > 0).sum()}")
        print(f"  Регионов с сокращением: {(changes < 0).sum()}")


if __name__ == "__main__":

    # есть 2005 и 2022
    analyze_distribution('2.2-population.csv', 'Численность населения')
    analyze_distribution('2.3-specific-urban-opulation.csv', 'Удельный вес городского населения')
    analyze_distribution('2.4-male.csv', 'Соотношение мужчин и женщин')

    analyze_distribution('2.5.1-less-work.csv', 'Доля населения трудоспособного возраста')
    analyze_distribution('2.5.2-in-work.csv', 'Доля населения моложе трудоспособного возраста')
    analyze_distribution('2.5.3-more-work.csv', 'Доля населения старше трудоспособного возраста')

    analyze_distribution('2.6-demograph-load.csv', 'Коэффициент демографической нагрузки')
    analyze_distribution('4.4-avg-salary-population.csv', 'Среднедушевые доходы населения')

    # только 2022
    analyze_distribution('5.3-current-students.csv', 'Обучающиеся по образовательным программам')
    analyze_distribution('5.18-graduate.csv', 'ВЫПУСК БАКАЛАВРОВ, СПЕЦИАЛИСТОВ, МАГИСТРОВ')
    analyze_distribution('5.19-pc-count.csv', 'ЧИСЛО ПЕРСОНАЛЬНЫХ КОМПЬЮТЕРОВ, ИСПОЛЬЗУЕМЫХ В УЧЕБНЫХ ЦЕЛЯХ(всего)')