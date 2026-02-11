import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ================= PAGE =================
st.set_page_config(layout="wide")

# ================= DATA =================
df = pd.read_csv("data/KaggleV2-May-2016.csv")
df = df[df["Age"] >= 0]
df["No-show"] = df["No-show"].map({"Yes":1,"No":0})

df["ScheduledDay"] = pd.to_datetime(df["ScheduledDay"])
df["AppointmentDay"] = pd.to_datetime(df["AppointmentDay"])
df["WaitingDays"] = (df["AppointmentDay"] - df["ScheduledDay"]).dt.days
df["Weekday"] = df["AppointmentDay"].dt.day_name()

# ================= SIDEBAR =================
st.sidebar.title("Filters")
gender = st.sidebar.multiselect("Gender", df["Gender"].unique(), df["Gender"].unique())
age = st.sidebar.slider("Age",0,100,(0,100))
df = df[(df["Gender"].isin(gender)) & (df["Age"].between(age[0],age[1]))]

# ================= ML =================
X = df[["Age","Scholarship","Hipertension","Diabetes",
        "Alcoholism","Handcap","SMS_received","WaitingDays"]]
y = df["No-show"]

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

model = RandomForestClassifier(n_estimators=200,max_depth=10,class_weight="balanced")
model.fit(X_train,y_train)

acc = round(accuracy_score(y_test,model.predict(X_test))*100,2)

# ================= HEADER =================
st.markdown("<h1 style='text-align:center;'>🏥 Hospital Appointment Decision System</h1>",unsafe_allow_html=True)

# ================= KPI =================
k1,k2,k3,k4 = st.columns(4)
k1.metric("Patients",len(df))
k2.metric("ML Accuracy",f"{acc}%")
k3.metric("High Risk %",round((df["WaitingDays"]>7).mean()*100,2))
k4.metric("Avg Wait",round(df["WaitingDays"].mean(),1))

st.divider()

# ================= PIE + OPERATIONS =================
left,right = st.columns([1,2])

with left:
    st.markdown("### Attendance")

    fig, ax = plt.subplots(figsize=(2.5,2.5))  # FORCE SMALL

    counts = df["No-show"].value_counts()

    ax.pie(
        counts,
        autopct="%1.1f%%",
        startangle=90,
        colors=["#4ade80","#f87171"],
        textprops={"fontsize":8}
    )

    ax.axis("equal")
    ax.legend(["Show","No Show"], loc="lower center", fontsize=8)

    st.pyplot(fig, use_container_width=False)  # DO NOT REMOVE

with right:
    st.markdown("### 🏥 Clinical Operations Panel")

    high_risk = df[df["WaitingDays"]>7]
    sms_rate = round(df["SMS_received"].mean()*100,1)

    r1,r2,r3 = st.columns(3)
    r1.metric("High Risk Patients",len(high_risk))
    r2.metric("SMS Coverage %",sms_rate)
    r3.metric("Avg Waiting Days",round(df["WaitingDays"].mean(),1))

    st.markdown("#### 🔴 Top 5 High Risk Patients")
    st.dataframe(high_risk[["Age","WaitingDays","SMS_received"]].head(5))

    st.markdown("""
### Doctor Actions

✔ Call high-risk patients  
✔ Send SMS reminders  
✔ Reduce waiting days  
✔ Prioritize elderly  
""")

st.divider()

# ================= ANALYTICS =================
a,b = st.columns(2)

with a:
    st.subheader("Age vs No-Show")
    st.line_chart(df.groupby("Age")["No-show"].mean())

with b:
    st.subheader("SMS Impact")
    st.bar_chart(df.groupby("SMS_received")["No-show"].mean())

c,d = st.columns(2)

with c:
    st.subheader("Weekday Trend")
    st.bar_chart(df.groupby("Weekday")["No-show"].mean())

with d:
    st.subheader("Waiting Days")
    st.bar_chart(df["WaitingDays"].value_counts().head(10))

st.divider()

# ================= RISK PREDICTION =================
st.subheader("Patient Risk Assessment")

p1,p2,p3 = st.columns(3)
age_i = p1.slider("Age",0,100,30)
sms = p2.selectbox("SMS Sent",[0,1])
wait = p3.slider("Waiting Days",0,60,5)

input_data = [[age_i,0,0,0,0,0,sms,wait]]

if st.button("Assess Risk"):
    prob = model.predict_proba(input_data)[0][1]
    risk = round(prob*100,2)
    st.progress(int(risk))

    if prob>0.6:
        st.error(f"HIGH RISK — {risk}%")
    elif prob>0.4:
        st.warning(f"MEDIUM RISK — {risk}%")
    else:
        st.success(f"LOW RISK — {risk}%")

# ================= EXPORT =================
df.to_csv("cleaned_data.csv",index=False)
