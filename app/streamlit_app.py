# Planetary Defence Analytics - Streamlit app (Step 10)
# Type in one asteroid's orbit and brightness and see:
#   Case 1 - is it potentially hazardous (PHA)?  + SHAP explanation
#   Case 2 - how big is it?                      + SHAP explanation
#   Case 3 - which asteroid family does it belong to? + chart among 20,000 real asteroids
# The app only LOADS models made in notebooks 11 and 12; it never retrains.

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import shap
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR.parent / 'models'
DATA_DIR = APP_DIR / 'data'

st.set_page_config(page_title='Planetary Defence Analytics', page_icon='☄️', layout='wide')


# ---------------------------------------------------------------- loading (cached: done once, not on every click)
@st.cache_resource
def load_models():
    case1 = joblib.load(MODEL_DIR / 'case1_pha_random_forest.joblib')
    case2 = joblib.load(MODEL_DIR / 'case2_diameter_random_forest.joblib')
    kmeans = joblib.load(MODEL_DIR / 'case3_kmeans.joblib')
    dbscan = joblib.load(MODEL_DIR / 'case3_dbscan.joblib')
    explainer1 = shap.TreeExplainer(case1['model'])
    explainer2 = shap.TreeExplainer(case2['model'])
    return case1, case2, kmeans, dbscan, explainer1, explainer2


@st.cache_data
def load_tables():
    tables = {}
    for name in ['cluster_sample', 'cluster_names', 'case2_error_by_size', 'case1_probability_check', 'presets']:
        tables[name] = pd.read_csv(DATA_DIR / (name + '.csv'))
    tables['input_ranges'] = pd.read_csv(DATA_DIR / 'input_ranges.csv', index_col=0)
    return tables


case1, case2, kmeans, dbscan, explainer1, explainer2 = load_models()
tables = load_tables()
presets = tables['presets']
ranges = tables['input_ranges']
names = tables['cluster_names']

CASE1_FEATURES = ['log_a', 'e', 'i', 'H']        # order used in training (notebook 06)
CASE2_FEATURES = ['H', 'log_a', 'e', 'i']        # order used in training (notebook 07)
LABELS = {'log_a': 'a – distance from Sun', 'e': 'e – orbit stretch', 'i': 'i – orbit tilt', 'H': 'H – brightness'}


# ---------------------------------------------------------------- sidebar: inputs
def apply_preset():
    choice = st.session_state['preset']
    if choice != 'Custom asteroid':
        row = presets[presets['full_name'] == choice].iloc[0]
        st.session_state['a'] = float(row['a'])
        st.session_state['e'] = float(row['e'])
        st.session_state['i'] = float(row['i'])
        st.session_state['H'] = float(row['H'])


for key, default in {'a': 1.3, 'e': 0.55, 'i': 8.0, 'H': 20.5}.items():
    st.session_state.setdefault(key, default)

st.sidebar.title('☄️ Your asteroid')
st.sidebar.selectbox('Start from a famous asteroid', ['Custom asteroid'] + presets['full_name'].tolist(),
                     key='preset', on_change=apply_preset)
st.sidebar.caption('Or type your own values below.')

a = st.sidebar.number_input('a – average distance from the Sun (AU)', min_value=0.3, max_value=100.0, step=0.05,
                            format='%.3f', key='a', help='Earth = 1 AU. Main belt ≈ 2.2–3.3 AU. Jupiter = 5.2 AU.')
e = st.sidebar.slider('e – how stretched the orbit is', 0.0, 0.99, step=0.01, key='e',
                      help='0 = perfect circle, close to 1 = long thin ellipse.')
i = st.sidebar.slider('i – tilt of the orbit (degrees)', 0.0, 90.0, step=0.5, key='i',
                      help='Tilt compared with the plane Earth orbits in.')
H = st.sidebar.slider('H – brightness (absolute magnitude)', 3.0, 30.0, step=0.1, key='H',
                      help='LOWER H = brighter = usually BIGGER. H 22 ≈ 140 m wide.')

st.sidebar.divider()
know_albedo = st.sidebar.checkbox('I know its albedo (reflectivity)')
albedo = None
if know_albedo:
    albedo = st.sidebar.slider('Albedo', 0.02, 0.60, 0.14, 0.01, help='Dark carbon-rich ≈ 0.05, stony ≈ 0.25.')

# ---------------------------------------------------------------- the three predictions
row1 = pd.DataFrame({'log_a': [np.log10(a)], 'e': [e], 'i': [i], 'H': [H]})

probability = case1.predict_proba(row1[CASE1_FEATURES])[0, 1]
is_flagged = probability >= 0.5                                   # cut-off used throughout Steps 6–9

log_diameter = case2.predict(row1[CASE2_FEATURES])[0]
diameter_km = 10 ** log_diameter

kmeans_label = int(kmeans.predict(row1[['log_a', 'e', 'i']])[0])
scaled = dbscan['scaler'].transform(row1[['log_a', 'e', 'i']])[0]
distances = np.sqrt(((dbscan['core_points'] - scaled) ** 2).sum(axis=1))
dbscan_label = int(dbscan['core_labels'][distances.argmin()]) if distances.min() <= dbscan['eps'] else -1
kmeans_name = names[(names['algorithm'] == 'kmeans') & (names['label'] == kmeans_label)].iloc[0]
dbscan_name = names[(names['algorithm'] == 'dbscan') & (names['label'] == dbscan_label)].iloc[0]

band = tables['case1_probability_check']
band_row = band[band['upper'] >= probability].iloc[0]
size_band = tables['case2_error_by_size']
size_row = size_band[size_band['upper_km'] >= diameter_km].iloc[0]
low_km, high_km = diameter_km * size_row['low_ratio'], diameter_km * size_row['high_ratio']

# ---------------------------------------------------------------- header + summary cards
st.title('Planetary Defence Analytics')
st.write('A **screening tool** trained on 958,524 NASA/JPL asteroids. It looks at an orbit and a brightness and answers '
         'three questions. It does not replace the exact orbit calculation astronomers use to confirm a hazard.')

outside = [col for col, value in {'a': a, 'e': e, 'i': i, 'H': H}.items()
           if value < ranges.loc[col, 'min'] or value > ranges.loc[col, 'max']]
if outside:
    st.warning('Outside anything the models were trained on: ' + ', '.join(outside) +
               '. The answers below are a guess from the nearest known case.')

c1, c2, c3 = st.columns(3)
with c1:
    st.subheader('1 · Hazard')
    if is_flagged:
        st.error('**Flag: potentially hazardous**  \nNeeds a precise orbit check.')
    else:
        st.success('**Not flagged**')
    st.metric('Model score', str(round(probability, 3)))
    st.caption('Among test asteroids with a score in ' + band_row['band'] + ', **' +
               str(round(band_row['real_pha_percent'], 1)) + '%** were real PHAs.')
with c2:
    st.subheader('2 · Size')
    st.metric('Estimated diameter', str(round(diameter_km, 2)) + ' km')
    st.caption('For asteroids predicted at this size, 8 in 10 real sizes fell between **' + str(round(low_km, 2)) +
               '** and **' + str(round(high_km, 2)) + ' km**.')
    if H < 6:
        st.warning('Very bright asteroid (H < 6): only a handful of giants like this exist, and a Random Forest cannot '
                   'predict beyond the sizes it has seen, so it **under-estimates** them (Ceres: 470 km predicted, '
                   '939 km real). Use the physics formula in the "Why this size?" tab instead.')
with c3:
    st.subheader('3 · Family')
    st.caption('DBSCAN family')
    st.markdown('#### ' + dbscan_name['name'])
    st.caption('K-Means group: **' + kmeans_name['name'] + '**. ' + dbscan_name['note'][0].upper() + dbscan_name['note'][1:] + '.')

chosen = st.session_state['preset']
if chosen != 'Custom asteroid':
    truth = presets[presets['full_name'] == chosen].iloc[0]
    st.info('**Real values for ' + chosen + ':** PHA = ' + ('yes' if truth['pha'] == 'Y' else 'no') +
            ', measured diameter = ' + str(truth['diameter']) + ' km, class = ' + truth['class'] +
            '. Note: this asteroid was in the training data, so this is a demo, not a fair test.')

st.divider()
tab1, tab2, tab3, tab4 = st.tabs(['Why this hazard score?', 'Why this size?', 'Where does it sit?', 'About the models'])

# ---------------------------------------------------------------- Case 1: SHAP
with tab1:
    scaled1 = case1['scaler'].transform(row1[CASE1_FEATURES])
    values1 = explainer1.shap_values(scaled1)
    values1 = np.array(values1)[0, :, 1] if np.array(values1).ndim == 3 else np.array(values1[1])[0]
    base1 = np.ravel(explainer1.expected_value)[1]
    shown1 = [round(a, 3), round(e, 3), round(i, 2), round(H, 2)]
    explanation1 = shap.Explanation(values=values1, base_values=base1, data=shown1,
                                    feature_names=[LABELS[f] for f in CASE1_FEATURES])
    left, right = st.columns([1, 1])
    with left:
        shap.plots.waterfall(explanation1, show=False)
        plt.gcf().set_size_inches(6, 3)
        st.pyplot(plt.gcf(), clear_figure=True)
    with right:
        st.markdown('**How to read it**')
        st.write('The model starts from **' + str(round(base1, 2)) + '** (an average asteroid, after balancing the classes). '
                 'Each bar pushes the score up (red) or down (blue). The bars add up to the final score of **' +
                 str(round(probability, 3)) + '**.')
        top = int(np.argmax(np.abs(values1)))
        st.write('**Biggest reason:** ' + LABELS[CASE1_FEATURES[top]] + ' = ' + str(shown1[top]) + ' moved the score ' +
                 ('up' if values1[top] > 0 else 'down') + ' by ' + str(round(abs(values1[top]), 2)) + '.')
        if H > 22:
            st.write('ℹ️ NASA counts an asteroid as a PHA only if H ≤ 22 (about 140 m or bigger). With H = ' + str(H) +
                     ', it is too small to count, whatever its orbit.')
        st.caption('Step 9 found: orbit stretch (e) matters most overall, then distance (a), then brightness (H).')

# ---------------------------------------------------------------- Case 2: SHAP
with tab2:
    scaled2 = case2['scaler'].transform(row1[CASE2_FEATURES])
    values2 = np.array(explainer2.shap_values(scaled2))[0]
    base2 = np.ravel(explainer2.expected_value)[0]
    shown2 = [round(H, 2), round(a, 3), round(e, 3), round(i, 2)]
    explanation2 = shap.Explanation(values=values2, base_values=base2, data=shown2,
                                    feature_names=[LABELS[f] for f in CASE2_FEATURES])
    left, right = st.columns([1, 1])
    with left:
        shap.plots.waterfall(explanation2, show=False)
        plt.gcf().set_size_inches(6, 3)
        st.pyplot(plt.gcf(), clear_figure=True)
    with right:
        st.markdown('**How to read it**')
        st.write('The model works in **log₁₀(km)**: 0 = 1 km, 1 = 10 km, −1 = 0.1 km. It starts from the average, **' +
                 str(round(10 ** base2, 2)) + ' km**. Every +0.1 on a bar makes the asteroid about 26% bigger.')
        for position in np.argsort(-np.abs(values2))[:2]:
            st.write('• ' + LABELS[CASE2_FEATURES[position]] + ' = ' + str(shown2[position]) + ' → size × ' +
                     str(round(10 ** values2[position], 2)))
        st.markdown('**Cross-check with the physics formula**')
        st.latex(r'D = \frac{1329}{\sqrt{albedo}} \times 10^{-H/5}')
        dark, bright = 1329 / np.sqrt(0.05) * 10 ** (-H / 5), 1329 / np.sqrt(0.25) * 10 ** (-H / 5)
        st.write('Same brightness, dark surface (0.05): **' + str(round(dark, 2)) + ' km**; bright surface (0.25): **' +
                 str(round(bright, 2)) + ' km**. Without the albedo, size is uncertain by about 2×. That is why the model '
                 'reaches R² 0.847, not 0.97.')
        if albedo is not None:
            st.write('With your albedo ' + str(albedo) + ': **' + str(round(1329 / np.sqrt(albedo) * 10 ** (-H / 5), 2)) +
                     ' km**.')

# ---------------------------------------------------------------- Case 3: where it sits
with tab3:
    background = tables['cluster_sample']
    method = st.radio('Colour the asteroids by', ['DBSCAN families', 'K-Means groups'], horizontal=True)
    column = 'dbscan' if method == 'DBSCAN families' else 'kmeans'
    lookup = names[names['algorithm'] == column].set_index('label')['name']
    plot_data = background.assign(family=background[column].map(lookup))
    your_family = dbscan_name['name'] if column == 'dbscan' else kmeans_name['name']
    left, right = st.columns(2)
    for holder, y_col, y_title in [(left, 'e', 'e – orbit stretch'), (right, 'i', 'i – orbit tilt (degrees)')]:
        figure = px.scatter(plot_data, x='a', y=y_col, color='family', log_x=True, opacity=0.5,
                            color_discrete_map={'Unusual orbit (noise)': '#9e9e9e'},
                            hover_name='full_name', labels={'a': 'a – distance from Sun (AU, log scale)', y_col: y_title},
                            render_mode='webgl', height=430)
        figure.update_traces(marker_size=3)
        figure.add_scatter(x=[a], y=[e if y_col == 'e' else i], mode='markers', name='Your asteroid',
                           marker=dict(symbol='star', size=20, color='black', line=dict(width=2, color='yellow')))
        x_low, x_high = min(0.5, a * 0.8), max(6.0, a * 1.25)
        figure.update_xaxes(range=[np.log10(x_low), np.log10(x_high)])
        if y_col == 'i':
            figure.update_yaxes(range=[0, max(40.0, i + 5)])
        figure.update_layout(showlegend=(y_col == 'e'), legend=dict(orientation='h', y=-0.25), margin=dict(t=10))
        holder.plotly_chart(figure, width='stretch')
    st.write('The ★ is your asteroid among 20,000 real ones. It falls in **' + your_family + '**.')
    st.caption('Why trust DBSCAN more here? K-Means has only 3 big groups, so a near-Earth asteroid is often put in a '
               'main-belt group (Step 6: K-Means swallows small families). DBSCAN calls it "unusual" instead, which is '
               'the more honest answer for a rare orbit.')
    background_scaled = dbscan['scaler'].transform(pd.DataFrame({'log_a': np.log10(background['a']),
                                                                 'e': background['e'], 'i': background['i']}))
    nearest = np.argsort(np.sqrt(((background_scaled - scaled) ** 2).sum(axis=1)))[:5]
    st.markdown('**Most similar real asteroids in the sample**')
    st.dataframe(background.iloc[nearest][['full_name', 'a', 'e', 'i', 'class', 'pha']], hide_index=True)
    st.caption('DBSCAN has no predict(): a new asteroid joins a family if it lies within eps of one of that family\'s '
               'core asteroids, otherwise it is "unusual" (noise). This rule matched DBSCAN\'s own labels for 99.96% '
               'of the sample (notebook 12).')

# ---------------------------------------------------------------- About
with tab4:
    st.markdown("""
| Case | Model | Test result | Limit to keep in mind |
|---|---|---|---|
| 1 · Hazard | Random Forest (balanced), inputs a, e, i, H | catches **406 of 413** test PHAs (recall 0.983); about **3 in 10** flags are real PHAs | a screening filter: flags still need the exact orbit calculation |
| 2 · Size | Random Forest, inputs H, a, e, i | R² **0.847**, typical error **15%** | learns mostly from big main-belt asteroids, so small near-Earth ones have wider ranges |
| 3 · Family | DBSCAN (eps 0.4, min 20) + K-Means (k = 3), inputs a, e, i | DBSCAN finds Hungarias, Trojans and Hildas on its own (ARI 0.71) | the families are clusters, not official classes |

**Why these inputs?** These are the values known for every asteroid. Columns that give the answer away were removed
(`moid`, `q`, `class`, `neo`), and albedo is missing for most asteroids, so the size model works without it.

Project notebooks 01–12 · data: NASA/JPL Small-Body Database.
""")
