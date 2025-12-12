import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from io import BytesIO

st.set_page_config(page_title="Phân tích giá xăng Việt Nam", layout="wide")

# ----------------- Helpers -----------------
@st.cache_data
def generate_sample_data(start='2020-01-01', end=None):  # Bắt đầu từ 2020
    if end is None:
        end = pd.Timestamp.today().strftime('%Y-%m-%d')
    rng = pd.date_range(start=start, end=end, freq='D')
    np.random.seed(42)
    t = np.arange(len(rng))
    brent = 50 + 0.005 * t + 8 * np.sin(2 * np.pi * t / 365) + np.random.normal(scale=3, size=len(t))
    # Add a few shocks
    def add_shock(series, date_str, magnitude):
        idx = (rng >= pd.to_datetime(date_str)) & (rng < pd.to_datetime(date_str) + pd.Timedelta(days=60))
        series[idx] += magnitude
    add_shock(brent, '2020-03-01', -30)  # covid drop
    add_shock(brent, '2020-06-01', 20)   # covid impact tăng giá xăng
    add_shock(brent, '2022-02-15', 40)   # geo-political spike

    usd_vnd = 23000 + 0.5 * t + 200 * np.sin(2 * np.pi * t / 365) + np.random.normal(scale=50, size=len(t))
    base_local = brent * usd_vnd / 158.987
    policy_buffer = 3000 + 200 * np.sin(2 * np.pi * t / 180)
    retail_markup = 2000 + np.random.normal(scale=300, size=len(t))
    price_vnd = base_local + policy_buffer + retail_markup
    df = pd.DataFrame({
        'date': rng,
        'brent_usd': np.round(brent, 2),
        'usd_vnd': np.round(usd_vnd, 2),
        'price_vnd': np.round(price_vnd, 0)
    })
    return df

@st.cache_data
def load_csv(file) -> pd.DataFrame:
    df = pd.read_csv(file)
    colnames = [c.lower() for c in df.columns]
    date_col = None
    for c in df.columns:
        if 'date' in c.lower() or 'ngay' in c.lower():
            date_col = c
            break
    if date_col is None:
        date_col = df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    price_col = None
    for c in df.columns:
        if any(k in c.lower() for k in ['price', 'gia', 'vnd']) and 'brent' not in c.lower():
            price_col = c
            break
    if price_col is None:
        possible = [c for c in df.columns if c != date_col]
        price_col = possible[0] if possible else None
    df = df.rename(columns={date_col: 'date', price_col: 'price_vnd'})
    if 'brent' in colnames:
        for c in df.columns:
            if 'brent' in c.lower():
                df = df.rename(columns={c: 'brent_usd'})
                break
    if 'usd' in colnames or 'vnd' in colnames:
        for c in df.columns:
            if 'usd' in c.lower() and 'vnd' in c.lower():
                df = df.rename(columns={c: 'usd_vnd'})
                break
    df = df[['date'] + [c for c in ['price_vnd', 'brent_usd', 'usd_vnd'] if c in df.columns]]
    return df

def resample_df(df: pd.DataFrame, freq: str):
    df2 = df.copy()
    df2 = df2.set_index('date').sort_index()
    agg = {'price_vnd': 'mean'}
    if 'brent_usd' in df2.columns:
        agg['brent_usd'] = 'mean'
    if 'usd_vnd' in df2.columns:
        agg['usd_vnd'] = 'mean'
    df_resampled = df2.resample(freq).agg(agg).reset_index()
    return df_resampled

def to_excel_download(df: pd.DataFrame) -> bytes:
    buffer = BytesIO()
    df.to_excel(buffer, index=False)
    return buffer.getvalue()

# ----------------- App Layout -----------------
st.title('Phân tích & trực quan hoá xu hướng giá xăng Việt Nam')

with st.sidebar:
    st.header('Dữ liệu & Cài đặt')
    uploaded = st.file_uploader('Upload CSV (columns: date, price_vnd, optional: brent_usd, usd_vnd)', type=['csv'])
    sample = st.button('Tải dữ liệu mẫu (mặc định)')
    freq = st.selectbox('Tần suất resample', options=['D', 'W', 'M', 'Q', 'Y'], index=2,
                        format_func=lambda x: {'D':'Hàng ngày','W':'Hàng tuần','M':'Hàng tháng','Q':'Hàng quý','Y':'Hàng năm'}[x])
    smooth = st.slider('Rolling window (số kỳ để làm mượt)', min_value=0, max_value=365, value=30)
    show_brent = st.checkbox('Hiện giá Brent (nếu có trong dữ liệu)', value=True)
    show_heatmap = st.checkbox('Hiện heatmap trung bình theo tháng', value=True)
    corr_show = st.checkbox('Phân tích tương quan với Brent', value=True)
    download_data = st.checkbox('Hiển thị nút tải xuống dữ liệu đã xử lý', value=True)

# Load or generate data
if uploaded is not None and not sample:
    try:
        df = load_csv(uploaded)
        st.sidebar.success('Đã tải dữ liệu từ file')
    except Exception as e:
        st.sidebar.error(f'Lỗi khi đọc file: {e}')
        df = generate_sample_data()
elif sample or uploaded is None:
    df = generate_sample_data()
    if uploaded is not None:
        st.sidebar.info('Dữ liệu mẫu được dùng vì nút sample được bấm hoặc file không hợp lệ')

# Basic cleaning
df = df.dropna(subset=['date'])
df['date'] = pd.to_datetime(df['date'])
if 'price_vnd' not in df.columns:
    st.error('Không tìm thấy cột giá trong dữ liệu. Vui lòng đặt tên cột chứa giá là price_vnd hoặc price/gia/...')

# Lọc dữ liệu từ 2020
df = df[df['date'] >= '2020-01-01']

# Resample
df_resampled = resample_df(df, freq)
if smooth > 0:
    df_resampled['price_ma'] = df_resampled['price_vnd'].rolling(window=smooth, min_periods=1, center=True).mean()
else:
    df_resampled['price_ma'] = df_resampled['price_vnd']

# Top metrics
col1, col2, col3 = st.columns(3)
with col1:
    st.metric('Giá hiện tại (latest)', f"{int(df_resampled['price_vnd'].dropna().iloc[-1]):,} VND/l")
with col2:
    st.metric('Giá trung bình (giai đoạn)', f"{int(df_resampled['price_vnd'].mean()):,} VND/l")
with col3:
    if 'brent_usd' in df_resampled.columns:
        st.metric('Giá Brent (latest)', f"{df_resampled['brent_usd'].dropna().iloc[-1]:.2f} USD/bbl")

# Time series chart
st.subheader('Xu hướng giá theo thời gian')
fig = go.Figure()
fig.add_trace(go.Scatter(x=df_resampled['date'], y=df_resampled['price_vnd'], mode='lines', name='Giá (mean)'))
fig.add_trace(go.Scatter(x=df_resampled['date'], y=df_resampled['price_ma'], mode='lines', name=f'Rolling MA ({smooth})'))
if show_brent and 'brent_usd' in df_resampled.columns:
    scale = df_resampled['price_vnd'].median() / (df_resampled['brent_usd'].median() if df_resampled['brent_usd'].median() else 1)
    fig.add_trace(go.Scatter(x=df_resampled['date'], y=df_resampled['brent_usd'] * scale, mode='lines', name='Brent (scaled)'))
    fig.update_layout(yaxis_title='VND / l (giả)', yaxis2=dict(overlaying='y', side='right', title='Brent (USD/bbl)'), legend=dict(x=0.01, y=0.99))
else:
    fig.update_layout(yaxis_title='VND / l', legend=dict(x=0.01, y=0.99))

st.plotly_chart(fig, use_container_width=True)

# Yearly average bar chart
st.subheader('Giá trung bình theo năm')
df_resampled['year'] = df_resampled['date'].dt.year
year_avg = df_resampled.groupby('year')['price_vnd'].mean().reset_index()
fig2 = px.bar(year_avg, x='year', y='price_vnd', labels={'price_vnd':'Giá trung bình (VND/l)'}, title='Giá trung bình theo năm')
st.plotly_chart(fig2, use_container_width=True)

# Heatmap monthly
if show_heatmap:
    st.subheader('Heatmap: trung bình theo tháng (theo năm)')
    df_resampled['month'] = df_resampled['date'].dt.month
    pivot = df_resampled.pivot_table(index='month', columns='year', values='price_vnd', aggfunc='mean')
    pivot = pivot.reindex(index=range(1,13))
    fig3 = px.imshow(pivot, labels=dict(x='Năm', y='Tháng', color='Giá trung bình (VND/l)'),
                     x=pivot.columns.astype(str), y=[str(m) for m in pivot.index], aspect='auto')
    st.plotly_chart(fig3, use_container_width=True)

# Correlation / regression with Brent
if corr_show and 'brent_usd' in df_resampled.columns:
    st.subheader('Phân tích tương quan: Giá xăng vs. Giá Brent')
    valid = df_resampled.dropna(subset=['price_vnd', 'brent_usd'])
    corr = valid['price_vnd'].corr(valid['brent_usd'])
    st.write(f'Hệ số tương quan Pearson: **{corr:.3f}**')
    fig4 = px.scatter(valid, x='brent_usd', y='price_vnd', trendline='ols', labels={'brent_usd':'Brent (USD/bbl)', 'price_vnd':'Giá xăng (VND/l)'} , title='Scatter và hồi quy tuyến tính')
    st.plotly_chart(fig4, use_container_width=True)

# Event annotations (manual)
st.subheader('Ghi chú / Sự kiện nổi bật (tuỳ chọn)')
events_input = st.text_area(
    'Nhập các sự kiện theo dạng: YYYY-MM-DD | Tên sự kiện (mỗi dòng một sự kiện). Ví dụ:\n2020-03-20 | Covid-19: Dịch bùng phát'
)
# Thêm sự kiện Covid-19 tự động
default_events = [('2020-03-20', 'Covid-19: Giá xăng tăng')]
if events_input.strip():
    events = []
    for line in events_input.splitlines():
        if '|' in line:
            d, txt = line.split('|', 1)
            try:
                d = pd.to_datetime(d.strip())
                events.append((d, txt.strip()))
            except:
                continue
else:
    events = [(pd.to_datetime(d), txt) for d, txt in default_events]

if events:
    ann_fig = go.Figure()
    ann_fig.add_trace(go.Scatter(x=df_resampled['date'], y=df_resampled['price_vnd'], mode='lines', name='Giá'))
    for d, txt in events:
        ann_fig.add_vline(x=d, line_dash='dash', line_color='red')
        ann_fig.add_annotation(x=d, y=df_resampled['price_vnd'].max(), text=txt, showarrow=True, arrowhead=1)
    st.plotly_chart(ann_fig, use_container_width=True)

# Data table and download
st.subheader('Dữ liệu đã xử lý')
st.dataframe(df_resampled.head(200))
if download_data:
    xlsx = to_excel_download(df_resampled)
    st.download_button('Tải dữ liệu (Excel)', data=xlsx, file_name='gas_price_processed.xlsx', mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')

# ---------------- Insight nhận xét ----------------
st.subheader('Insight & nhận xét')
if not df_resampled.empty:
    max_price = df_resampled['price_vnd'].max()
    min_price = df_resampled['price_vnd'].min()
    max_date = df_resampled[df_resampled['price_vnd'] == max_price]['date'].dt.date.values[0]
    min_date = df_resampled[df_resampled['price_vnd'] == min_price]['date'].dt.date.values[0]
    st.write(f"- Giá xăng **cao nhất toàn kỳ**: {int(max_price):,} VND/l vào ngày {max_date}")
    st.write(f"- Giá xăng **thấp nhất toàn kỳ**: {int(min_price):,} VND/l vào ngày {min_date}")

st.markdown('---')
st.caption('Ứng dụng demo: Bạn có thể chỉnh sửa logic xử lý dữ liệu để khớp với định dạng dữ liệu thực tế từ Bộ Công Thương hoặc nhà cung cấp.')
