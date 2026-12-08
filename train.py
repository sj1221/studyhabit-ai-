import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# 1. 데이터 수집 및 로드
df = pd.read_csv("student_habits_performance.csv")

# 2. 데이터 전처리 (식별자 제거 및 피처/레이블 분리)
if "student_id" in df.columns:
    df = df.drop(columns=["student_id"])

# 결측치가 있는 타겟 행 제거
df = df.dropna(subset=["exam_score"])

X = df.drop(columns=["exam_score"])
y = df["exam_score"]

# 수치형 컬럼과 범주형 컬럼 자동 구분
numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

# 전처리 파이프라인 (결측치 대체 + 스케일링 / 원-핫 인코딩)
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# 학습(80%) / 평가(20%) 데이터 분할
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. 여러 회귀 알고리즘 비교
models = {
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge(),
    "RandomForest": RandomForestRegressor(random_state=42, n_jobs=-1),
    "GradientBoosting": GradientBoostingRegressor(random_state=42)
}

print("=== [1단계] 기본 모델 성능 비교 (R² Score) ===")
best_base_name = None
best_base_r2 = -999

for name, regressor in models.items():
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", regressor)
    ])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    r2 = r2_score(y_test, preds)
    print(f"- {name}: R² = {r2:.4f} ({r2*100:.2f}%)")
    if r2 > best_base_r2:
        best_base_r2 = r2
        best_base_name = name

# 4. 최고 성능 모델 기반 하이퍼파라미터 튜닝 (교차검증)
print(f"\n=== [2단계] {best_base_name} 하이퍼파라미터 튜닝 진행 중... ===")
if best_base_name in ["LinearRegression", "Ridge"]:
    tune_pipe = Pipeline([("preprocessor", preprocessor), ("model", Ridge())])
    param_grid = {"model__alpha": [0.01, 0.1, 1.0, 10.0]}
elif best_base_name == "GradientBoosting":
    tune_pipe = Pipeline([("preprocessor", preprocessor), ("model", GradientBoostingRegressor(random_state=42))])
    param_grid = {
        "model__n_estimators": [100, 200],
        "model__learning_rate": [0.05, 0.1],
        "model__max_depth": [3, 4]
    }
else:
    tune_pipe = Pipeline([("preprocessor", preprocessor), ("model", RandomForestRegressor(random_state=42, n_jobs=-1))])
    param_grid = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [10, None]
    }

grid_search = GridSearchCV(tune_pipe, param_grid, cv=5, scoring="r2", n_jobs=-1)
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)

final_r2 = r2_score(y_test, y_pred)
final_mae = mean_absolute_error(y_test, y_pred)
final_rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"\n=== [3단계] 최종 튜닝 모델 평가 결과 ===")
print(f"최적 파라미터: {grid_search.best_params_}")
print(f"최종 정확도(R²): {final_r2:.4f} ({final_r2*100:.2f}%)")
print(f"평균절대오차(MAE): {final_mae:.2f}점")
print(f"평균제곱근오차(RMSE): {final_rmse:.2f}점")

# 5. 모델 및 통계 정보 저장 (joblib 활용)
artifact = {
    "model": best_model,
    "feature_columns": list(X.columns),
    "score_stats": {
        "q25": float(y.quantile(0.25)),
        "median": float(y.median()),
        "q75": float(y.quantile(0.75)),
        "mean": float(y.mean())
    }
}

joblib.dump(artifact, "student_score_model.joblib")
print("\n[완료] 'student_score_model.joblib' 파일로 저장되었습니다!")