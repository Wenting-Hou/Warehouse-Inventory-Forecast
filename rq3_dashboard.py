"""Run from repository root: python -m streamlit run rq3_dashboard.py"""
import pandas as pd
import streamlit as st
import pyarrow.dataset as ds
from src.rq3_engine import MODELS, evaluate_calibration, evaluate_test

st.set_page_config(page_title='Warehouse Inventory Simulator', layout='wide')
st.title('Warehouse Inventory Simulator')
st.caption('Forecast-driven inventory comparison for 3,000 series | DSBA 6156 | Team 1 | Corporación Favorita')

@st.cache_data
def sample_data():
    return pd.read_csv('data/processed/chosen_series_3000.csv')

@st.cache_data
def series_data(store, item):
    dataset = ds.dataset('data/processed/panel', format='parquet')
    table = dataset.to_table(filter=((ds.field('store_nbr') == store) & (ds.field('item_nbr') == item)),
                             columns=['store_nbr','item_nbr','wk','units','split','exclude_week'])
    df = table.to_pandas().sort_values('wk')
    df['exclude_week'] = df['exclude_week'].fillna(False).astype(bool)
    return df

sample = sample_data()
segment = st.sidebar.selectbox('Demand segment', ['All','smooth','erratic','intermittent','lumpy'])
subset = sample if segment == 'All' else sample.loc[sample.segment.eq(segment)]
st.sidebar.write(f'Available series: {len(subset):,}')
store = st.sidebar.selectbox('Store', sorted(subset.store_nbr.unique()))
items = sorted(subset.loc[subset.store_nbr.eq(store),'item_nbr'].unique())
item = st.sidebar.selectbox('Item', items)
lead_time = st.sidebar.selectbox('Supplier lead time (weeks)', [1,2,3])
selected = subset.loc[subset.store_nbr.eq(store) & subset.item_nbr.eq(item)].iloc[0]

# DEMAND SEGMENT DESCRIPTION

segment_descriptions = {
    "smooth": "Frequent and relatively stable demand.",
    "erratic": "Frequent demand with highly variable quantities.",
    "intermittent": "Infrequent demand with relatively stable quantities.",
    "lumpy": "Infrequent and highly variable demand.",
}

if segment == "All":
    st.info(
        "**All demand segments** — "
        "Showing products across Smooth, Erratic, "
        "Intermittent, and Lumpy demand segments."
    )
else:
    st.info(
        f"**{segment.capitalize()} demand** — "
        f"{segment_descriptions[segment]}"
    )

st.subheader(
    f"Store {store} | Item {item} | "
    f"{selected['segment'].capitalize()}"
)

series = series_data(int(store), int(item))

@st.cache_data
def compare(store, item, lead_time):
    s = series_data(store,item)
    calib, calib_traces = evaluate_calibration(s, lead_time)
    test, test_traces = evaluate_test(s, calib, lead_time)
    return calib, calib_traces, test, test_traces

calib, calib_traces, test, test_traces = compare(int(store), int(item), lead_time)
period = st.radio('Evaluation period', ['Calibration', 'Test'], horizontal=True)
summary, traces = (calib, calib_traces) if period == 'Calibration' else (test, test_traces)
st.subheader(f'{period} inventory outcomes')
st.dataframe(summary.style.format({'fill_rate':'{:.1%}', 'average_stock':'{:.1f}', 'lost_units':'{:.1f}', 'total_ordered':'{:.1f}'}), use_container_width=True)
st.caption('Safety multipliers are selected on calibration only. Test uses frozen parameters. Both periods restart with a common initial stock and an empty delivery pipeline.')
model = st.selectbox('Inspect model', list(MODELS))
trace = traces[model]
st.line_chart(trace.set_index('wk')[['demand','fulfilled','ending_stock','forecast_next']])
st.dataframe(trace, use_container_width=True)
st.caption('Forecast shown is for NEXT week, made after the current week closes. Sales are a proxy for demand; excluded weeks stay in the inventory timeline but not the metrics. This is a prototype; confirm Croston initialization and rolling validation definitions with Wenya before claiming identical forecasts.')
