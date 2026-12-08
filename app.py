import joblib
import pandas as pd

def load_artifact():
    return joblib.load("student_score_model.joblib")

def score_to_gpa_grade(score):
    if score >= 95: return "A+ (4.5)"
    elif score >= 90: return "A0 (4.0)"
    elif score >= 85: return "B+ (3.5)"
    elif score >= 80: return "B0 (3.0)"
    elif score >= 75: return "C+ (2.5)"
    elif score >= 70: return "C0 (2.0)"
    elif score >= 60: return "D0 (1.0)"
    else: return "F (0.0 - 재수강 주의)"

def get_student_habits():
    print("\n--- 대학생 생활 및 학습 습관 입력 (Enter 시 기본값 적용) ---")
    def in_float(msg, default):
        val = input(f"{msg} [기본값: {default}]: ").strip()
        return float(val) if val else default
    def in_str(msg, default):
        val = input(f"{msg} [기본값: {default}]: ").strip()
        return val if val else default

    return pd.DataFrame([{
        "age": int(in_float("1. 나이 (세)", 21)),
        "gender": in_str("2. 성별 (Male / Female / Other)", "Male"),
        "study_hours_per_day": in_float("3. 하루 순수 공부 시간 (시간)", 3.5),
        "social_media_hours": in_float("4. 하루 SNS 사용 시간 (시간)", 2.5),
        "netflix_hours": in_float("5. 하루 넷플릭스/유튜브 시청 시간 (시간)", 1.5),
        "part_time_job": in_str("6. 아르바이트 여부 (Yes / No)", "No"),
        "attendance_percentage": in_float("7. 강의 출석률 (%)", 90.0),
        "sleep_hours": in_float("8. 하루 평균 수면 시간 (시간)", 7.0),
        "diet_quality": in_str("9. 식습관 수준 (Poor / Fair / Good)", "Fair"),
        "exercise_frequency": int(in_float("10. 주당 운동 횟수 (0~7회)", 2)),
        "parental_education_level": in_str("11. 부모님 최종학력 (High School / Bachelor / Master)", "Bachelor"),
        "internet_quality": in_str("12. 인터넷/학습환경 품질 (Poor / Average / Good)", "Good"),
        "mental_health_rating": int(in_float("13. 정신건강·스트레스 관리 지수 (1~10점)", 6)),
        "extracurricular_participation": in_str("14. 동아리/대외활동 참여 여부 (Yes / No)", "Yes")
    }])

# 기능 A: 예상 시험 점수 및 대학 학점 예측
def feature_a_predict_score(model):
    user_df = get_student_habits()
    pred = max(0.0, min(100.0, float(model.predict(user_df)[0])))
    print(f"\n[기능 A 결과] 예상 시험 점수: {pred:.1f}점 / 환산 학점: {score_to_gpa_grade(pred)}")
    return user_df, pred

# 기능 B: 목표 학점 달성을 위한 추가 공부시간 시뮬레이션
def feature_b_target_simulation(model, user_df, current_pred):
    if user_df is None:
        user_df, current_pred = feature_a_predict_score(model)
    val = input("\n목표 시험 점수를 입력하세요 [기본값: 90]: ").strip()
    target = float(val) if val else 90.0
    if current_pred >= target:
        print(f" ▶ 현재 습관({current_pred:.1f}점)만 유지해도 목표 달성 가능합니다!")
        return user_df, current_pred
    sim_df = user_df.copy()
    orig_study = float(sim_df["study_hours_per_day"].iloc[0])
    for add_h in [x * 0.5 for x in range(1, 17)]:
        sim_df["study_hours_per_day"] = orig_study + add_h
        new_pred = float(model.predict(sim_df)[0])
        if new_pred >= target:
            print(f" ▶ 매일 +{add_h:.1f}시간 추가 공부(총 {orig_study + add_h:.1f}시간) 시 {min(100.0, new_pred):.1f}점으로 목표 달성!")
            return user_df, current_pred
    print(" ▶ 공부 시간 외에 SNS/OTT 단축 및 출석률 향상을 병행하세요.")
    return user_df, current_pred

def main():
    model = load_artifact()["model"]
    last_user_df, last_pred = None, None
    while True:
        print("\n=== StudyHabit AI ===")
        print("1. [기능 A] 예상 시험 점수 및 학점 예측")
        print("2. [기능 B] 목표 점수 달성을 위한 필요 공부시간 시뮬레이션")
        print("0. 종료")
        c = input("선택: ").strip()
        if c == "1": last_user_df, last_pred = feature_a_predict_score(model)
        elif c == "2": last_user_df, last_pred = feature_b_target_simulation(model, last_user_df, last_pred)
        elif c == "0": break

if __name__ == "__main__":
    main()
