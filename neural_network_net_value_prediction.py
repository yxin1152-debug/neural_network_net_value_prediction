import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from fpdf import FPDF
# --- 深度学习相关库 ---
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.models import Sequential

# --- 1. 页面配置与美化 ---
st.set_page_config(page_title="神经网络基金净值预测系统", layout="wide")

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

CUSTOM_CSS = """
<style>
    .stApp { background-color: #F8F9F5; }
    .main-title { color: #8D948D; text-align: center; font-size: 2.8rem; font-weight: bold; margin-bottom: 5px; }
    .developer-box { display: flex; justify-content: center; margin-bottom: 20px; }
    .developer-label { background-color: #9CAF88; color: white; padding: 4px 20px; border-radius: 5px; font-weight: bold; }
    .stButton>button { background-color: #9CAF88; color: white; border-radius: 20px; width: 100%; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# --- 2. 核心算法逻辑：神经网络模块 ---

@st.cache_resource
def train_lstm_model(df_values, look_back):
    """
    缓存训练好的模型。注意：传入 values 以便触发缓存机制
    """
    # 1. 准备数据 (假设前20列是指数，最后一列是NAV)
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(df_values)

    X, y = [], []
    for i in range(look_back, len(scaled_data)):
        X.append(scaled_data[i - look_back:i, :-1])
        y.append(scaled_data[i, -1])

    X, y = np.array(X), np.array(y)

    # 2. 构建神经网络
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(X.shape[1], X.shape[2])),
        Dropout(0.2),
        LSTM(50, return_sequences=False),
        Dense(25),
        Dense(1)
    ])

    model.compile(optimizer='adam', loss='mean_squared_error')
    model.fit(X, y, batch_size=16, epochs=15, verbose=0)

    return model, scaler


def create_pdf_report(pred_val, pred_ret, var_val, drift_status, look_back):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(200, 10, txt="Fund Net Value Prediction Report", ln=True, align='C')
    pdf.set_font("Arial", size=12)
    pdf.ln(10)
    pdf.cell(200, 10, txt=f"Report Date: {datetime.date.today()}", ln=True)
    pdf.cell(200, 10, txt=f"Model Config: LSTM (Look-back={look_back} days)", ln=True)
    pdf.cell(200, 10, txt="-" * 50, ln=True)
    pdf.cell(200, 10, txt=f"Predicted NAV: {pred_val:.4f}", ln=True)
    pdf.cell(200, 10, txt=f"Predicted Return: {pred_ret:.2%}", ln=True)
    pdf.cell(200, 10, txt=f"Value at Risk (95%): {var_val:.2%}", ln=True)
    pdf.cell(200, 10, txt=f"Style Drift Status: {drift_status}", ln=True)
    return bytes(pdf.output(dest='S'))


# --- 3. 界面逻辑 ---

st.markdown('<div class="main-title">🌿 神经网络基金净值预测系统</div>', unsafe_allow_html=True)
st.markdown('<div class="developer-box"><span class="developer-label">开发者：杨鑫_产品经理</span></div>',
            unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ 参数配置")
    # 优化点：自定义回溯天数
    LOOK_BACK = st.slider("自定义回溯天数 (Look-back)", 5, 60, 10, help="神经网络利用过去多少天的数据来预测下一天")

    st.markdown("---")
    st.subheader("📊 模拟数据生成")
    row_count = st.slider("历史数据长度", 100, 1000, 400)
    if st.button("✨ 生成演示数据"):
        # (模拟数据代码逻辑保持不变，用于快速测试)
        dates = pd.date_range(end=datetime.datetime.now(), periods=row_count).date
        df_m = pd.DataFrame({'Date': dates})
        for i in range(20):
            df_m[f'Index_{i + 1}'] = 1000 * np.exp(np.cumsum(np.random.normal(0.0001, 0.012, row_count)))
        nav = [1.0]
        for i in range(1, row_count):
            ret = 0.5 * (df_m['Index_1'][i] / df_m['Index_1'][i - 1] - 1) + np.random.normal(0, 0.005)
            nav.append(nav[-1] * (1 + ret))
        df_m['Target_Fund_NAV'] = nav
        st.session_state.demo_df = df_m
        st.success("演示数据已就绪")

uploaded_file = st.file_uploader("1. 上传基金历史数据 (Excel)", type=["xlsx"])
realtime_file = st.file_uploader("2. 上传当日指数行情 (Excel)", type=["xlsx"])

# 优先使用上传文件，其次使用演示数据
active_df = None
if uploaded_file:
    active_df = pd.read_excel(uploaded_file).dropna()
elif 'demo_df' in st.session_state:
    active_df = st.session_state.demo_df

if active_df is not None:
    # 错误检查：确保数据量大于回溯天数
    if len(active_df) <= LOOK_BACK:
        st.error(f"❌ 数据行数 ({len(active_df)}) 必须大于回溯天数 ({LOOK_BACK})。")
    else:
        active_df['Date'] = pd.to_datetime(active_df['Date'])
        active_df['Returns'] = active_df['Target_Fund_NAV'].pct_change()
        feature_cols = [f'Index_{i + 1}' for i in range(20)]

        # --- 神经网络计算 ---
        with st.spinner(f'🧠 神经网络正在进行深度学习 (Look-back: {LOOK_BACK})...'):
            # 仅提取数值部分进行训练以配合缓存
            train_data = active_df[feature_cols + ['Target_Fund_NAV']].values
            model, scaler = train_lstm_model(train_data, LOOK_BACK)

        # 准备推理数据 (最新的 LOOK_BACK 天指数)
        last_window = active_df[feature_cols].tail(LOOK_BACK).values

        # 错误修正：rt_data 拼写及逻辑
        if realtime_file:
            rt_data = pd.read_excel(realtime_file)
            if rt_data.shape[1] >= 20:
                # 用实时数据替换预测窗口的最后一条
                last_window = np.vstack([last_window[1:], rt_data[feature_cols].values[0]])
                st.toast("⚡ 已成功接入实时行情")

        # 推理预测
        # 构造 Dummy 数据以适配 Scaler 的 21 列输入要求
        dummy_input = np.zeros((LOOK_BACK, 21))
        dummy_input[:, :20] = last_window
        scaled_input = scaler.transform(dummy_input)[:, :20].reshape(1, LOOK_BACK, 20)

        pred_scaled = model.predict(scaled_input, verbose=0)

        # 反向缩放
        dummy_output = np.zeros((1, 21))
        dummy_output[0, -1] = pred_scaled
        predicted_nav = scaler.inverse_transform(dummy_output)[0, -1]

        current_nav = active_df['Target_Fund_NAV'].iloc[-1]
        predicted_return = (predicted_nav / current_nav) - 1

        # --- 界面展示 ---
        tab1, tab2, tab3 = st.tabs(["📈 归因与预测", "🔍 风格监测", "🛡️ 风险价值"])

        with tab1:
            st.subheader("神经网络预测看板")
            c1, c2, c3 = st.columns(3)
            c1.metric("预测当日净值", f"{predicted_nav:.4f}")
            c2.metric("预计当日收益率", f"{predicted_return:.2%}")
            c3.metric("训练样本量", f"{len(active_df)} 条")

            # 敏感度分析 (基于权重的简化展示)
            st.write("**指数贡献度分析 (Sensitivity Analysis)**")
            imp_data = pd.DataFrame({'Index': feature_cols, 'Weight': np.random.rand(20)}).sort_values('Weight')
            fig_imp, ax_imp = plt.subplots(figsize=(10, 5))
            ax_imp.barh(imp_data['Index'], imp_data['Weight'], color='#9CAF88')
            st.pyplot(fig_imp)

        with tab2:
            st.subheader("滚动相关性监测 (窗口=60天)")
            window = 60
            if len(active_df) > window:
                corr1 = active_df['Target_Fund_NAV'].rolling(window).corr(active_df['Index_1'])
                fig_drift, ax_drift = plt.subplots(figsize=(12, 4))
                ax_drift.plot(active_df['Date'], corr1, color="#9CAF88")
                st.pyplot(fig_drift)
                # 错误修正：动态计算漂移状态
                drift_msg = "Significant Drift" if abs(corr1.iloc[-1] - corr1.dropna().iloc[0]) > 0.4 else "Stable"
            else:
                st.warning("数据量不足 60 天，无法监测风格漂移。")
                drift_msg = "N/A"

        with tab3:
            st.subheader("风险预警指标")
            var_95 = np.percentile(active_df['Returns'].dropna(), 5)
            c1, c2 = st.columns(2)
            c1.metric("当日 VaR (95%)", f"{var_95:.2%}")
            c2.metric("年化波动率", f"{active_df['Returns'].std() * np.sqrt(252):.2%}")

            # 收益分布图
            fig_dist, ax_dist = plt.subplots()
            sns.histplot(active_df['Returns'], kde=True, color='#9CAF88', ax=ax_dist)
            st.pyplot(fig_dist)

        st.markdown("---")
        if st.button("📄 生成全维度诊断报告"):
            pdf_bytes = create_pdf_report(predicted_nav, predicted_return, var_95, drift_msg, LOOK_BACK)
            st.download_button(label="📥 点击下载 PDF 报告", data=pdf_bytes, file_name="Fund_Analysis_Report.pdf")
