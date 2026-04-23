import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score

# ==========================================
# 1. Генерация синтетических данных (демо)
# ==========================================
np.random.seed(42)
n_machines = 1000

data = {
    'operating_hours': np.random.uniform(200, 6000, n_machines),       # Часы наработки
    'temperature_bearing': np.random.normal(65, 12, n_machines),       # Температура подшипников, °C
    'vibration_level': np.random.exponential(2.5, n_machines),         # Вибрация, мм/с
    'load_percent': np.random.uniform(40, 100, n_machines),            # Текущая нагрузка, %
    'days_since_maintenance': np.random.uniform(1, 120, n_machines)    # Дней с последнего ТО
}
df = pd.DataFrame(data)

# Имитация физико-технической зависимости: чем выше параметры, тем выше риск
risk_score = (
    0.30 * (df['operating_hours'] / 6000) +
    0.25 * ((df['temperature_bearing'] - 50) / 35) +
    0.25 * (df['vibration_level'] / 6.0) +
    0.10 * (df['load_percent'] / 100) +
    0.10 * (df['days_since_maintenance'] / 120)
) + np.random.normal(0, 0.08, n_machines)

# Порог отсечки ~15% поломок (типично для промышленных систем)
df['breakdown_next_24h'] = (risk_score > np.percentile(risk_score, 85)).astype(int)

# ==========================================
# 2. Подготовка данных
# ==========================================
X = df.drop('breakdown_next_24h', axis=1)
y = df['breakdown_next_24h']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================================
# 3. Обучение модели
# ==========================================
model = RandomForestClassifier(
    n_estimators=150,
    max_depth=10,
    class_weight='balanced',  # Учёт несбалансированности классов
    random_state=42
)
model.fit(X_train_scaled, y_train)

# ==========================================
# 4. Оценка качества
# ==========================================
y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

print("📊 ОТЧЁТ КЛАССИФИКАЦИИ:")
print(classification_report(y_test, y_pred, target_names=['Норма (0)', 'Поломка (1)']))
print(f"🎯 ROC-AUC: {roc_auc_score(y_test, y_prob):.3f}")

# ==========================================
# 5. Функция предсказания для новых данных
# ==========================================
def predict_breakdown_probability(machine_params: dict) -> float:
    """
    Возвращает вероятность поломки станка в ближайшие 24 часа.
    machine_params: dict с ключами: operating_hours, temperature_bearing,
                    vibration_level, load_percent, days_since_maintenance
    """
    df_new = pd.DataFrame([machine_params])
    df_new_scaled = scaler.transform(df_new)
    prob = model.predict_proba(df_new_scaled)[0][1]
    return prob

# 🟢 Пример использования
new_machine = {
    'operating_hours': 3400,
    'temperature_bearing': 84,
    'vibration_level': 4.7,
    'load_percent': 92,
    'days_since_maintenance': 38
}

prob = predict_breakdown_probability(new_machine)
print(f"\n🔍 Вероятность поломки станка: {prob:.2%}")
if prob > 0.65:
    print("⚠️ РЕКОМЕНДАЦИЯ: Срочное внеплановое ТО или остановка оборудования.")
elif prob > 0.40:
    print("🔶 РЕКОМЕНДАЦИЯ: Запланировать ТО в ближайшие 48 часов.")
else:
    print("✅ Состояние в норме. Продолжать работу в штатном режиме.")

# ==========================================
# 6. Важность признаков (опционально)
# ==========================================
feature_importance = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\n📈 Влияние параметров на риск поломки:")
for feat, imp in feature_importance.items():
    print(f"  {feat}: {imp:.3f}")
