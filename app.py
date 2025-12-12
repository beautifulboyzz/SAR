import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import os
import warnings
from datetime import timedelta

# 忽略警告
warnings.filterwarnings('ignore')

# ==========================================
# 1. 页面配置 (暗黑专业版)
# ==========================================
st.set_page_config(
    page_title="Pro Quant Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 注入 CSS 样式：优化按钮对齐和卡片质感
st.markdown("""
<style>
    .stApp {background-color: #0E1117;}

    /* 指标卡片 */
    div[data-testid="stMetric"] {
        background-color: #262730;
        border: 1px solid #464B5C;
        padding: 15px;
        border-radius: 8px;
        color: white;
    }
    div[data-testid="stMetricLabel"] {color: #B2B5C1; font-size: 14px;}
    div[data-testid="stMetricValue"] {color: #FFFFFF; font-size: 26px; font-weight: bold;}

    /* 侧边栏背景 */
    section[data-testid="stSidebar"] {background-color: #262730;}

    /* 侧边栏按钮美化 (对齐 & 悬停效果) */
    div.stButton > button {
        width: 100%;
        border-radius: 6px;
        border: 1px solid #464B5C;
        color: #E6E6E6;
        background-color: #363945;
        font-size: 12px;
        height: 38px;
    }
    div.stButton > button:hover {
        border-color: #00B4D8;
        color: #00B4D8;
        background-color: #262730;
    }
    div.stButton > button:active {
        background-color: #00B4D8;
        color: white;
    }

    /* 调整分割线间距 */
    hr {margin-top: 1em; margin-bottom: 1em;}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. 核心数据与逻辑
# ==========================================

FILE_LIST = ['农产品.csv', '有色板块.csv', '黑链指数.csv', '化工板块.csv']
REAL_PARAMS = {'农产品': (4, 0.02, 0.2), '有色板块': (4, 0.02, 0.2), '黑链指数': (4, 0.02, 0.2),
               '化工板块': (4, 0.02, 0.2)}
OPT_PARAMS = {'农产品': (3, 0.02, 0.25), '有色板块': (3, 0.02, 0.2), '黑链指数': (3, 0.02, 0.25),
              '化工板块': (3, 0.015, 0.15)}
VOL_REF_CONFIG = {'农产品': 12, '有色板块': 18, '黑链指数': 20, '化工板块': 15}


def calculate_weekly_volatility(df, window=10):
    df['log_ret'] = np.log(df['close'] / df['close'].shift(1).replace(0, np.nan))
    vol = df['log_ret'].rolling(window=window, min_periods=1).std() * np.sqrt(52) * 100
    return vol.fillna(15)


def cal_sar_logic(df, N, base_increment, max_af, mode='standard', ref_vol=None):
    close = df['close'].tolist();
    high = df['high'].tolist();
    low = df['low'].tolist()
    if mode == 'adaptive': vol_list = df['vol'].shift(1).fillna(ref_vol).tolist()

    af = 0.02
    sar_list = [np.nan] * (N + 1)
    if len(close) <= N: return sar_list

    if close[N] - close[0] > 0:
        trend = 'up'; ep = high[N - 1]; sar = low[0]
    else:
        trend = 'down'; ep = low[N - 1]; sar = high[0]

    last_sar = sar;
    last_trend = trend;
    last_ep = ep
    max_high = high[0];
    min_low = low[0]

    for i in range(N + 1, len(close)):
        sar = round(last_sar + af * (last_ep - last_sar), 2)
        current_increment = base_increment
        if mode == 'adaptive':
            current_vol = max(vol_list[i], 5.0)
            dynamic_factor = ref_vol / current_vol
            current_increment = max(0.005, min(base_increment * dynamic_factor, 0.06))

        current_low = low[i];
        current_high = high[i];
        current_close = close[i]

        if last_trend == "up" and sar <= current_close:
            if current_high > max_high: max_high = current_high
            af = min(af + current_increment, max_af)
            if sar > current_low: sar = current_low
            ep = current_high
            last_sar = sar;
            last_ep = ep
            sar_list.append(sar)
        elif last_trend == 'down' and sar >= current_close:
            if current_low < min_low: min_low = current_low
            af = min(af + current_increment, max_af)
            if sar < current_high: sar = current_high
            ep = current_low
            last_sar = sar;
            last_ep = ep
            sar_list.append(-sar)
        elif last_trend == "up" and sar > current_close:
            last_trend = 'down';
            sar = max_high;
            ep = current_low
            last_sar = sar;
            last_ep = ep;
            af = 0.02
            max_high = current_high;
            min_low = current_low
            sar_list.append(-sar)
        elif last_trend == "down" and sar < current_close:
            last_trend = 'up';
            sar = min_low;
            ep = current_high
            last_sar = sar;
            last_ep = ep;
            af = 0.02
            max_high = current_high;
            min_low = current_low
            sar_list.append(sar)

    return sar_list[:len(close)]


def get_pnl_series(df, sar_series):
    temp = df.copy()
    temp['sar'] = sar_series
    temp['sig'] = temp['sar'].apply(lambda x: 1 if x > 0 else -1)

    opens = temp['open'].tolist()
    sigs = temp['sig'].tolist()
    dates = temp['date'].tolist()
    pnl_data = []
    idx_data = []

    for i in range(1, len(opens) - 1):
        pos = sigs[i - 1]
        ret = (opens[i + 1] / opens[i]) - 1
        pnl_data.append(ret if pos == 1 else -ret)
        idx_data.append(dates[i])

    return pd.Series(pnl_data, index=idx_data)


@st.cache_data
def load_data_robust():
    returns_storage = {'real': [], 'opt': [], 'vol': []}
    base_dir = os.path.dirname(os.path.abspath(__file__))
    possible_paths = [os.path.join(base_dir, "周线"), os.path.join(os.path.dirname(base_dir), "周线"), "周线"]

    found_any = False
    for fname in FILE_LIST:
        name = fname.split('.')[0]
        file_path = None
        for p in possible_paths:
            candidate = os.path.join(p, fname)
            if os.path.exists(candidate):
                file_path = candidate
                break

        if not file_path: continue
        found_any = True

        try:
            df = pd.read_csv(file_path, encoding='gbk')
            df.rename(
                columns={'日期/时间': 'date', '开盘价': 'open', '最高价': 'high', '最低价': 'low', '收盘价': 'close'},
                inplace=True)
            df['date'] = pd.to_datetime(df['date'].str.split(' ').str[0], errors='coerce')
            df = df.dropna(subset=['date']).drop_duplicates(subset=['date'], keep='last').sort_values('date')
            df['vol'] = calculate_weekly_volatility(df)

            if name in REAL_PARAMS:
                N, inc, max_af = REAL_PARAMS[name]
                returns_storage['real'].append(get_pnl_series(df, cal_sar_logic(df, N, inc, max_af, 'standard')))
            if name in OPT_PARAMS:
                N, inc, max_af = OPT_PARAMS[name]
                returns_storage['opt'].append(get_pnl_series(df, cal_sar_logic(df, N, inc, max_af, 'standard')))
            if name in REAL_PARAMS:
                ref = VOL_REF_CONFIG.get(name, 15)
                N, inc, max_af = REAL_PARAMS[name]
                returns_storage['vol'].append(get_pnl_series(df, cal_sar_logic(df, N, inc, max_af, 'adaptive', ref)))

        except Exception as e:
            st.error(f"处理 {fname} 时出错: {e}")

    if not found_any: return pd.DataFrame()

    res_df = pd.DataFrame()
    if returns_storage['real']: res_df['实盘参数'] = pd.concat(returns_storage['real'], axis=1).fillna(0).mean(axis=1)
    if returns_storage['opt']: res_df['优化参数'] = pd.concat(returns_storage['opt'], axis=1).fillna(0).mean(axis=1)
    if returns_storage['vol']: res_df['实盘+波动率'] = pd.concat(returns_storage['vol'], axis=1).fillna(0).mean(axis=1)

    return res_df.sort_index().fillna(0)


# ==========================================
# 3. 交互控制台 (双向绑定逻辑)
# ==========================================

with st.spinner('正在初始化量化引擎...'):
    df_all = load_data_robust()

if df_all.empty:
    st.error("❌ 无法找到数据文件。")
    st.stop()

# 数据边界
min_dt = df_all.index.min().date()
max_dt = df_all.index.max().date()

# --- 状态管理 (Session State) ---
# 使用 'analysis_start' 和 'analysis_end' 作为全局唯一真值
if 'analysis_start' not in st.session_state:
    st.session_state['analysis_start'] = pd.Timestamp(max_dt.year, 1, 1).date()  # 默认今年
if 'analysis_end' not in st.session_state:
    st.session_state['analysis_end'] = max_dt


# --- 回调函数：处理不同组件的输入 ---

def update_from_buttons(years=None, ytd=False):
    """点击快捷按钮时调用"""
    if ytd:
        new_start = pd.Timestamp(max_dt.year, 1, 1).date()
    else:
        new_start = max_dt - pd.DateOffset(years=years)
        new_start = new_start.date()

    if new_start < min_dt: new_start = min_dt
    st.session_state['analysis_start'] = new_start
    st.session_state['analysis_end'] = max_dt


def update_from_slider():
    """拖动滑块时调用"""
    # 从滑块组件取值 (key='slider_widget') 同步到全局状态
    s_val = st.session_state['slider_widget']
    st.session_state['analysis_start'] = s_val[0]
    st.session_state['analysis_end'] = s_val[1]


def update_from_date_input():
    """修改日期框时调用"""
    # 从日期框组件取值 (key='date_start_widget' / 'date_end_widget')
    d_start = st.session_state['date_start_widget']
    d_end = st.session_state['date_end_widget']

    # 简单的校验：如果不合法则不更新或重置
    if d_start > d_end:
        st.toast("⚠️ 开始日期不能晚于结束日期", icon="🚫")
        # 这里可以选择不更新，或者交换
    else:
        st.session_state['analysis_start'] = d_start
        st.session_state['analysis_end'] = d_end


# --- 侧边栏 UI 构建 ---
st.sidebar.title("🎛️ 回测控制台")

# 1. 快捷按钮区
st.sidebar.markdown("### ⏱️ 快捷周期")
col1, col2, col3, col4 = st.sidebar.columns(4)
with col1:
    st.button("今年", on_click=update_from_buttons, kwargs={'ytd': True}, help="今年以来 (YTD)")
with col2:
    st.button("3年", on_click=update_from_buttons, kwargs={'years': 3}, help="最近3年")
with col3:
    st.button("5年", on_click=update_from_buttons, kwargs={'years': 5}, help="最近5年")
with col4:
    st.button("10年", on_click=update_from_buttons, kwargs={'years': 10}, help="最近10年")

st.sidebar.markdown("---")

# 2. 滑块区 (双向绑定)
st.sidebar.markdown("### 🎞️ 区间滑块")
st.sidebar.slider(
    "粗略调整",
    min_value=min_dt,
    max_value=max_dt,
    value=(st.session_state['analysis_start'], st.session_state['analysis_end']),
    format="YYYY-MM-DD",
    key='slider_widget',  # 组件ID
    on_change=update_from_slider,  # 回调
    label_visibility="collapsed"  # 隐藏标题更简洁
)

# 3. 精确日期选择区 (双向绑定)
st.sidebar.markdown("### 🛠️ 精确选择")
c1, c2 = st.sidebar.columns(2)
with c1:
    st.date_input(
        "开始日期",
        value=st.session_state['analysis_start'],
        min_value=min_dt,
        max_value=max_dt,
        key='date_start_widget',
        on_change=update_from_date_input
    )
with c2:
    st.date_input(
        "结束日期",
        value=st.session_state['analysis_end'],
        min_value=min_dt,
        max_value=max_dt,
        key='date_end_widget',
        on_change=update_from_date_input
    )

# --- 最终取值进行计算 ---
final_start = st.session_state['analysis_start']
final_end = st.session_state['analysis_end']

# 校验防止用户选反
if final_start > final_end:
    st.sidebar.error("错误：开始日期晚于结束日期，请重新调整。")
    st.stop()

st.sidebar.success(f"🗓️ 分析区间: {final_start} -> {final_end}")

# --- 数据切片与归一化 ---
mask = (df_all.index.date >= final_start) & (df_all.index.date <= final_end)
df_slice = df_all.loc[mask]

if df_slice.empty:
    st.warning(f"⚠️ {final_start} 至 {final_end} 期间无有效交易数据。")
    st.stop()

# Rebase 计算
df_cumulative = df_slice.cumsum() * 100

# --- 顶部指标卡片 ---
st.subheader(f"📈 策略表现概览")
col_cards = st.columns(3)
strategies = ['实盘参数', '优化参数', '实盘+波动率']
colors_map = {'实盘参数': '#808080', '优化参数': '#00B4D8', '实盘+波动率': '#FF4B4B'}

for idx, strat in enumerate(strategies):
    if strat in df_cumulative.columns:
        total_ret = df_cumulative[strat].iloc[-1]
        cum_series = df_cumulative[strat]
        max_dd = (cum_series - cum_series.cummax()).min()

        with col_cards[idx]:
            st.metric(
                label=f"🔷 {strat}",
                value=f"{total_ret:.2f}%",
                delta=f"区间回撤: {max_dd:.2f}%",
                delta_color="inverse"
            )

# --- 主图表绘制 ---
st.markdown("### 📊 累计收益率走势")
df_plot = df_cumulative.reset_index().melt(id_vars='index', var_name='策略', value_name='累计收益')
df_plot.rename(columns={'index': '日期'}, inplace=True)

fig = px.line(
    df_plot, x="日期", y="累计收益", color="策略",
    color_discrete_map=colors_map, template="plotly_dark"
)
fig.update_layout(
    xaxis_title=None, yaxis_title="累计收益 (%)", height=550,
    legend=dict(orientation="h", y=1.02, x=1, xanchor="right"),
    hovermode="x unified", margin=dict(l=0, r=0, t=30, b=0),
    plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)'
)
fig.update_traces(line=dict(width=2.5))

st.plotly_chart(fig, use_container_width=True)

# --- 数据详情 ---
with st.expander("📋 查看详细数据表"):
    st.dataframe(df_cumulative.style.format("{:.2f}%"), use_container_width=True)