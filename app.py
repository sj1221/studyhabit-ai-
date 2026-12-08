import joblib
import pandas as pd

def load_artifact():
    try:
        return joblib.load("student_score_model.joblib")
    except FileNotFoundError:
        print("[오류] 'student_score_model.joblib' 파일이 없습니다. 먼저 train.py를 실행해주세요.")
        exit()

def score_to_gpa_grade(score):
    if score >= 95:
        return "A+ (4.5)"
    elif score >= 90:
        return "A0 (4.0)"
    elif score >= 85:
        return "B+ (3.5)"
    elif score >= 80:
        return "B0 (3.0)"
    elif score >= 75:
        return "C+ (2.5)"
    elif score >= 70:
        return "C0 (2.0)"
    elif score >= 60:
        return "D0 (1.0)"
    else:
        return "F (0.0 - 재수강 주의)"

def get_student_habits():
    print("\n--- 대학생 생활 및 학습 습관 입력 (Enter 시 기본값 적용) ---")
    def in_float(msg, default):
        val = input(f"{msg} [기본값: {default}]: ").strip()
        return float(val) if val else default

    def in_str(msg, default):
        val = input(f"{msg} [기본값: {default}]: ").strip()
        return val if val else default

    age = int(in_float("1. 나이 (세)", 21))
    gender = in_str("2. 성별 (Male / Female / Other)", "Male")
    study_hours = in_float("3. 하루 순수 공부 시간 (시간, 예: 3.5)", 3.5)
    social_media = in_float("4. 하루 SNS 사용 시간 (시간, 예: 2.5)", 2.5)
    netflix = in_float("5. 하루 넷플릭스/유튜브 시청 시간 (시간, 예: 1.5)", 1.5)
    part_time = in_str("6. 아르바이트 여부 (Yes / No)", "No")
    attendance = in_float("7. 강의 출석률 (%, 예: 90.0)", 90.0)
    sleep_hours = in_float("8. 하루 평균 수면 시간 (시간, 예: 7.0)", 7.0)
    diet = in_str("9. 식습관 수준 (Poor / Fair / Good)", "Fair")
    exercise = int(in_float("10. 주당 운동 횟수 (0~7회)", 2))
    parent_edu = in_str("11. 부모님 최종학력 (High School / Bachelor / Master)", "Bachelor")
    internet = in_str("12. 인터넷/학습환경 품질 (Poor / Average / Good)", "Good")
    mental_health = int(in_float("13. 정신건강·스트레스 관리 지수 (1~10점)", 6))
    extracurricular = in_str("14. 동아리/대외활동 참여 여부 (Yes / No)", "Yes")

    return pd.DataFrame([{
        "age": age,
        "gender": gender,
        "study_hours_per_day": study_hours,
        "social_media_hours": social_media,
        "netflix_hours": netflix,
        "part_time_job": part_time,
        "attendance_percentage": attendance,
        "sleep_hours": sleep_hours,
        "diet_quality": diet,
        "exercise_frequency": exercise,
        "parental_education_level": parent_edu,
        "internet_quality": internet,
        "mental_health_rating": mental_health,
        "extracurricular_participation": extracurricular
    }])

# 기능 A: 예상 시험 점수 및 대학 학점 예측
def feature_a_predict_score(model):
    user_df = get_student_habits()
    pred = float(model.predict(user_df)[0])
    pred = max(0.0, min(100.0, pred))
    grade = score_to_gpa_grade(pred)

    print("\n[기능 A 결과] AI 기반 학업 성취도 예측")
    print(f" ▶ 예상 시험 점수: {pred:.1f}점 / 100점")
    print(f" ▶ 환산 예상 학점: {grade}")
    return user_df, pred

# 기능 B: 목표 학점 달성을 위한 추가 공부시간 시뮬레이션
def feature_b_target_simulation(model, user_df, current_pred):
    if user_df is None:
        print("\n[안내] 현재 습관 정보가 없어 먼저 생활 습관을 입력받습니다.")
        user_df, current_pred = feature_a_predict_score(model)

    val = input("\n목표 시험 점수를 입력하세요 (예: A+ 목표 시 95, A0 목표 시 90) [기본값: 90]: ").strip()
    target = float(val) if val else 90.0
    print(f"\n[기능 B 결과] 목표 점수({target:.1f}점) 달성 시뮬레이션")

    if current_pred >= target:
        print(f" ▶ 현재 습관(예상 {current_pred:.1f}점)만 유지해도 목표 점수를 달성할 수 있습니다!")
        return user_df, current_pred

    sim_df = user_df.copy()
    orig_study = float(sim_df["study_hours_per_day"].iloc[0])
    achieved = False

    for add_h in [x * 0.5 for x in range(1, 17)]:
        sim_df["study_hours_per_day"] = orig_study + add_h
        new_pred = float(model.predict(sim_df)[0])
        if new_pred >= target:
            print(f" ▶ 현재 하루 공부 시간({orig_study}시간)에서 매일 +{add_h:.1f}시간 추가(총 {orig_study + add_h:.1f}시간) 시")
            print(f" ▶ 예상 점수가 {current_pred:.1f}점 → {min(100.0, new_pred):.1f}점으로 상승하여 목표를 달성합니다!")
            achieved = True
            break

    if not achieved:
        print(" ▶ 공부 시간만으로는 목표 도달이 어렵습니다. SNS/OTT 시청 시간 단축 및 출석률 95% 이상 유지를 병행하세요.")
    return user_df, current_pred

# 기능 C: 전체 대학생 대비 성적 포지션 및 습관 개선 진단
def feature_c_habit_diagnosis(model, user_df, current_pred, stats):
    if user_df is None or current_pred is None:
        print("\n[안내] 현재 습관 정보가 없어 먼저 생활 습관을 입력받습니다.")
        user_df, current_pred = feature_a_predict_score(model)

    q25 = stats.get("q25", 60.0)
    median = stats.get("median", 70.0)
    mean = stats.get("mean", 70.0)
    q75 = stats.get("q75", 80.0)

    print("\n[기능 C 결과] 전체 학생 대비 성적 위치 및 생활 습관 진단")
    print(f" ▶ 하위 25%: {q25:.1f}점 | 전체 평균: {mean:.1f}점 | 상위 25%: {q75:.1f}점")
    print(f" ▶ 나의 예상 점수: {current_pred:.1f}점 ({score_to_gpa_grade(current_pred)})")

    if current_pred >= q75:
        tier = "★ 상위권 (Top 25% 우수 학습자)"
    elif current_pred >= median:
        tier = "● 중상위권 (평균 이상 안정권)"
    else:
        tier = "▲ 분발 필요 (평균 미만 - 학습 루틴 교정 권장)"

    print(f" ▶ 성적 포지션: {tier}")
    print(" ▶ AI 맞춤 생활 습관 피드백:")
    row = user_df.iloc[0]
    has_warning = False

    media_hours = float(row["social_media_hours"]) + float(row["netflix_hours"])
    if media_hours >= 4.0:
        print(f"   - [미디어 과다] 하루 SNS+OTT 시간이 {media_hours:.1f}시간입니다. 1시간만 줄여도 성적이 크게 오릅니다.")
        has_warning = True
    if float(row["attendance_percentage"]) < 85.0:
        print(f"   - [출석률 경고] 현재 출석률({row['attendance_percentage']}%)이 낮습니다. 출석률 90% 이상 확보가 우선입니다.")
        has_warning = True
    if float(row["sleep_hours"]) < 6.0:
        print(f"   - [수면 부족] 수면 시간({row['sleep_hours']}시간)이 부족합니다. 최소 6.5~7시간 수면을 권장합니다.")
        has_warning = True
    if str(row["part_time_job"]).strip().lower() == "yes" and float(row["study_hours_per_day"]) < 3.0:
        print("   - [알바-학업 병행 주의] 알바 병행으로 순수 공부 시간이 부족합니다. 자투리 시간 확보가 필요합니다.")
        has_warning = True
    if not has_warning:
        print("   - 전반적인 생활 밸런스가 매우 우수합니다! 현재 루틴을 꾸준히 유지하세요.")

    return user_df, current_pred

def main():
    artifact = load_artifact()
    model = artifact["model"]
    stats = artifact.get("score_stats", {})
    last_user_df = None
    last_pred = None

    while True:
        print("\n=======================================================")
        print("   🎓 StudyHabit AI : 대학생 생활습관 기반 학점 예측 SW")
        print("=======================================================")
        print(" 1. [기능 A] 생활·학습 습관 기반 예상 시험 점수 및 학점 예측")
        print(" 2. [기능 B] 목표 학점 달성을 위한 필요 공부시간 시뮬레이션")
        print(" 3. [기능 C] 전체 학생 대비 성적 포지션 및 습관 개선 진단")
        print(" 0. 프로그램 종료")
        print("=======================================================")
        choice = input("메뉴 번호를 선택하세요: ").strip()

        if choice == "1":
            last_user_df, last_pred = feature_a_predict_score(model)
        elif choice == "2":
            last_user_df, last_pred = feature_b_target_simulation(model, last_user_df, last_pred)
        elif choice == "3":
            last_user_df, last_pred = feature_c_habit_diagnosis(model, last_user_df, last_pred, stats)
        elif choice == "0":
            print("StudyHabit AI를 종료합니다. 좋은 성적 거두세요!")
            break
        else:
            print("[오류] 0~3 사이의 번호를 입력해주세요.")

if __name__ == "__main__":
    main()
