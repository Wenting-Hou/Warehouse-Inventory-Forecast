"""Builds the final report as a .docx (uploaded to Drive and converted to a Google Doc)."""
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / 'outputs/report_figures'
OUT = ROOT / 'report/DSBA6156_Final_Report.docx'

doc = Document()
sec = doc.sections[0]
sec.left_margin = sec.right_margin = Inches(1)
sec.top_margin = sec.bottom_margin = Inches(0.9)
normal = doc.styles['Normal']
normal.font.name = 'Arial'
normal.font.size = Pt(10.5)
normal.element.rPr.rFonts.set(qn('w:eastAsia'), 'Arial')
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.line_spacing = 1.12
for lvl, size in ((1, 15), (2, 12.5), (3, 11)):
    st = doc.styles[f'Heading {lvl}']
    st.font.name = 'Arial'
    st.font.size = Pt(size)
    st.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    st.paragraph_format.keep_with_next = True
    st.paragraph_format.space_before = Pt(12 if lvl == 1 else 8)
    st.paragraph_format.space_after = Pt(4)

fig_no = [0]
tab_no = [0]


def p(text, bold_lead=None, style=None):
    para = doc.add_paragraph(style=style)
    if bold_lead:
        para.add_run(bold_lead).bold = True
    para.add_run(text)
    return para


def bullets(items):
    for it in items:
        if isinstance(it, tuple):
            p(it[1], bold_lead=it[0], style='List Bullet')
        else:
            p(it, style='List Bullet')


def figure(name, caption, width=6.3):
    fig_no[0] += 1
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para.paragraph_format.keep_with_next = True
    para.add_run().add_picture(str(FIG / name), width=Inches(width))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run(f'Figure {fig_no[0]}. ')
    r.bold = True
    r.font.size = Pt(9)
    r2 = cap.add_run(caption)
    r2.font.size = Pt(9)
    r2.italic = True


def shade(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), hex_color)
    tcPr.append(shd)


def table(caption, header, rows, widths=None, bold_rows=()):
    tab_no[0] += 1
    cap = doc.add_paragraph()
    cap.paragraph_format.keep_with_next = True
    r = cap.add_run(f'Table {tab_no[0]}. ')
    r.bold = True
    r.font.size = Pt(9)
    r2 = cap.add_run(caption)
    r2.font.size = Pt(9)
    r2.italic = True
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = 'Table Grid'
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(header):
        c = t.rows[0].cells[j]
        c.text = ''
        run = c.paragraphs[0].add_run(h)
        run.bold = True
        run.font.size = Pt(9)
        shade(c, 'E8EEF5')
    for i, row in enumerate(rows, 1):
        for j, v in enumerate(row):
            c = t.rows[i].cells[j]
            c.text = ''
            run = c.paragraphs[0].add_run(str(v))
            run.font.size = Pt(9)
            if i - 1 in bold_rows:
                run.bold = True
            if j > 0:
                c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
    if widths:
        for row in t.rows:
            for j, w in enumerate(widths):
                row.cells[j].width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


# ---------------------------------------------------------------- title
t = doc.add_paragraph(style='Title')
t.add_run('Forecasting Grocery Demand for Inventory Decisions')
t.runs[0].font.size = Pt(22)
st = doc.add_paragraph()
st.add_run('DSBA 6156 Applied Machine Learning, Final Project Report').bold = True
doc.add_paragraph('Tim Goncharov, Wenting Hou, Wenya Perry  |  December 2, 2026')

# ---------------------------------------------------------------- 1 summary
doc.add_heading('1. Project Summary and Objectives', 1)
p('A grocery chain has to decide every week how much of each product to order for each store. Order too '
  'little and customers leave without the item; order too much and money sits on the shelf, or, for fresh '
  'food, goes in the bin. The order is only as good as the demand forecast behind it, so the useful question '
  'is not which model has the lowest error, but which forecast lets a store reach its service target with '
  'the least stock. We studied this on real sales from Corporación Favorita, a large Ecuadorian grocery '
  'chain (Kaggle, 2017), and turned the forecasts into orders with a weekly inventory simulator.')
p('The project answers four research questions:')
bullets([
    ('RQ1. ', 'Which products have regular demand and which have intermittent or lumpy demand?'),
    ('RQ2. ', 'Which methods forecast demand, and its uncertainty, best for each kind of product?'),
    ('RQ3. ', 'Which forecasts support better inventory decisions: the 95% fill-rate target with the least '
              'stock, and less spoilage for perishables?'),
    ('RQ4. ', 'How do the forecasts hold up during a real shock, the April 2016 Ecuador earthquake?'),
])
p('Main findings, all on weeks the models never saw while being built:', bold_lead=None)
bullets([
    ('Demand is mostly regular. ', '86.1% of store-item series are smooth; 8.4% erratic, 3.2% intermittent '
     'and 2.3% lumpy. Each segment behaves differently enough to be analysed separately.'),
    ('LightGBM is the most accurate forecaster. ', 'Its median forecast cuts population-weighted error '
     '(WAPE) from 30.6% to 27.2% one week ahead and from 24.5% to 22.7% four weeks ahead against the best '
     'of five benchmarks (MA-4, seasonal naive, Croston, ARIMA and exponential smoothing), and wins 15 of 16 segment and horizon comparisons. Its quantile forecasts are well '
     'calibrated: the 95th percentile covers 94 to 96% of weeks in every segment.'),
    ('Better forecasts mean less stock, not higher service. ', 'Every method was tuned to the same 95% fill '
     'target and all reached it in the test period (94.6% to 95.9%). Ordering up to the LightGBM quantile '
     'needed 34% less stock than MA-4 at a one-week lead time (1.16 vs 1.75 weeks of demand) and 22% less at '
     'four weeks (3.06 vs 3.92). Most of the saving comes from erratic and lumpy items; for smooth items it '
     'is 16% at L = 1 and 6% at L = 4.'),
    ('Perishables cost the most to serve. ', 'At a one-week lead time the LightGBM quantile policy spoiled '
     '28% of perishable demand against 33% for MA-4 and 53% for seasonal naive; at four weeks its advantage '
     'disappears, for a reason we explain in Section 5.'),
    ('The earthquake raised every method\'s error, LightGBM stayed best. ', 'One-week WAPE rose from 25.0% '
     'to 29.1% for LightGBM (26.7% to 32.9% for MA-4). In the two provinces hit hardest, demand ran above '
     'all forecasts and the 95th percentile covered only 86 to 90% of weeks.'),
])

# ---------------------------------------------------------------- 2 data
doc.add_heading('2. Data and Preparation', 1)
p('The Favorita file holds 125 million daily store-item sales rows from January 2013 to August 2017, with '
  'promotions, store and item attributes, holidays, daily transactions and oil prices. We aggregated it to '
  'weekly sales (Monday to Sunday), the time step at which the stores are assumed to order. Each decision '
  'below was made to keep the data honest about what a buyer would have known at the time.')
bullets([
    ('Window and scope. ', 'April 7, 2014 to August 7, 2017 (175 weeks), the period with complete promotion '
     'flags. We kept the 19 product families with complete records and 41 stores, dropping 13 stores that '
     'opened late or closed for long stretches. Store 53 opened before the earthquake and was kept for RQ4.'),
    ('Series. ', 'A series is one item in one store. After eligibility rules (a first sale by August 2014 '
     'for two years of history, and at least one sale in the 13 weeks before calibration) the panel has '
     '57,594 series and 10.0 million series-weeks. Weeks before a series\' first sale are left out instead '
     'of being counted as zero demand.'),
    ('Censored demand. ', 'Sales are not demand: a week with zero sales may mean the shelf was empty. Two '
     'flags catch this. A supply gap is a zero week while fewer than 25% of the stores carrying the item '
     'sold it (a chain-wide stockout). A dry spell is week 8 or later of a run with no sales. Both are '
     'excluded from forecast history and from all scoring. Dry spells affect 21% of series. '
     'We kept dry-spell weeks as zeros in the model training targets (the team decision of November 18), '
     'because a long run of no sales is real information about the item.'),
    ('Extreme weeks. ', 'A week above 10 times the series\' typical selling week is capped for model fitting '
     'only (0.04% of weeks), never in December or during the earthquake, where spikes are real. Scores always '
     'use actual sales.'),
    ('Features. ', 'One row per series and origin week t (the order is placed at the end of week t): lags of '
     '1 to 52 weeks, rolling means and spreads over 4 to 26 weeks with excluded weeks left out, share of zero '
     'weeks, weeks since the last sale, the same weeks last year, promotions, national and local holidays and '
     'paydays in the coming weeks, store traffic, oil price change, and item and store attributes: 60 inputs '
     'in all. The targets y_1 to y_4 are total sales over the next 1 to 4 weeks. Every input uses only data '
     'available at the end of week t.'),
])
p('Time is split into blocks so that every score comes from weeks after the data used to build the model '
  '(Figure 1). Models are fit on an expanding window and checked on three 13-week validation folds; the '
  'final model is fit through val3 and frozen. The inventory policy settings are tuned on the 26-week '
  'calibration block, and the 26-week test block (February to August 2017) is used once, for the reported '
  'results. Earthquake weeks (April 11 to May 30, 2016) fall in val2 and val3; they are excluded from model '
  'selection and studied separately in RQ4.')
figure('fig0_timeline.png', 'Train, validation, calibration and test blocks. Validation folds use an '
       'expanding training window; the final model is frozen after val3.', 6.3)
p('Modeling all 57,594 series in the simulator was not feasible in our time budget, so RQ2 to RQ4 use a '
  'stratified sample of 3,000 series, 750 from each demand segment. Equal counts give the rare segments '
  'enough series for stable results. Overall numbers are then re-weighted to the population shares '
  '(86.1 / 8.4 / 3.2 / 2.3%), so a lumpy series does not count as much as 37 smooth ones.')

# ---------------------------------------------------------------- 3 methods
doc.add_heading('3. Methods and Justification', 1)
doc.add_heading('3.1 Demand segments (RQ1)', 2)
p('We used the Syntetos-Boylan classification, the standard scheme for choosing forecasting methods in '
  'inventory work. It uses two numbers per series, computed on eligible training weeks: ADI, the average '
  'number of weeks between sales, and CV², the squared coefficient of variation of the non-zero sale sizes. '
  'The published cutoffs (ADI 1.32, CV² 0.49) give four segments: smooth (frequent, steady), erratic '
  '(frequent, variable size), intermittent (infrequent, steady size) and lumpy (infrequent and variable). '
  'Eighteen series could not be classified and were dropped. We chose this scheme over '
  'clustering because its segments map directly to forecasting advice (Croston for intermittent demand, '
  'for example), which RQ2 then tests.')

doc.add_heading('3.2 Forecasting methods (RQ2)', 2)
p('Every method forecasts total sales over the next h weeks, h = 1 to 4, because an order placed now must '
  'cover demand until the following order arrives. All methods see the same history, with excluded weeks '
  'left out, and are scored on exactly the same rows (earthquake weeks '
  'removed; 58,800 to 85,500 rows per horizon). Benchmarks:')
bullets([
    ('MA-4: ', 'the mean of the last four eligible weeks, times h. Simple and hard to beat for steady items.'),
    ('Seasonal naive: ', 'the same h weeks one year earlier, falling back to MA-4 when last year\'s window '
     'held excluded weeks. Tests whether yearly seasonality alone is enough.'),
    ('Croston (alpha 0.1): ', 'smooths sale size and the interval between sales separately; the standard '
     'method for intermittent demand.'),
    ('ARIMA and ETS: ', 'the two classical statistical models, fit per series with automatic order selection '
     '(AutoARIMA, and exponential smoothing with error and trend chosen by AICc; statsforecast). Seasonal '
     'terms were left out because a 52-week season makes them too slow for 3,000 weekly series. Their '
     'parameters are fit at the same cutoff weeks as LightGBM and then updated with each new week of data.'),
])
p('The machine learning model is LightGBM, a gradient-boosted tree model, fit as one global model per '
  'horizon across all series. A global model learns patterns shared by thousands of items (holiday lifts, '
  'promotion effects, store traffic), which a per-series method cannot. Gradient boosting is the usual '
  'first choice for tabular data of this size and handles missing values and mixed feature types without '
  'scaling. We used 300 trees, learning rate 0.05, 31 leaves and at least 50 rows per leaf, with no further '
  'tuning. Two objectives were fit:')
bullets([
    ('Squared error: ', 'a forecast of the mean.'),
    ('Quantile (pinball) loss: ', 'one model each for the 0.50, 0.75, 0.90, 0.95 and 0.99 quantiles. Quantiles '
     'were sorted after prediction so they never cross (8 to 15% of rows crossed before sorting).'),
])
p('Point accuracy is measured with WAPE (sum of absolute errors divided by total sales), which works when '
  'many weeks are zero, unlike percentage error, and with relative bias (over or under forecasting). '
  'Quantiles are checked by coverage: the 0.95 quantile should be at or above actual demand in 95% of '
  'weeks. A ratio-feature ablation (with and without three ratio inputs) changed WAPE by less than one point, '
  'so the ratios were kept.')

doc.add_heading('3.3 Inventory simulation (RQ3)', 2)
p('Forecasts become orders in a weekly simulator (Wenting\'s engine). Each week: deliveries arrive, demand '
  'is served first-in first-out, unmet demand is lost (customers do not wait), expired stock is thrown out, '
  'then an order is placed that arrives L weeks later (L = 1 to 4, a range of supplier lead times). The '
  'rules and the reason for each:')
bullets([
    ('Order-up-to rule. ', 'Order enough to bring stock on hand plus stock on order up to a target equal to '
     'forecast demand over the next L weeks plus a safety cushion. This is the textbook periodic-review '
     'policy and isolates the effect of the forecast.'),
    ('Safety cushion from each method\'s own errors. ', 'Cushion = z × the root mean squared error of that '
     'method\'s past forecasts of the L-week total. A more accurate method earns a smaller cushion, which is '
     'how forecast quality turns into lower stock. Errors for the calibration run come from forecasts made '
     'before calibration; errors for the test run come from the calibration weeks.'),
    ('Quantile policy. ', 'For LightGBM quantile, the forecast quantile itself is the order-up-to target and '
     'no cushion is added; the quantile level plays the role of z.'),
    ('One setting per group. ', 'z (or the quantile) is chosen separately for each segment, perishable flag, '
     'lead time and method as the lowest value whose pooled unit fill rate in the calibration block reaches '
     '95%, then frozen for the test block. Tuning per series overfit badly in an earlier version: settings '
     'that met the target for 83% of series in calibration met it for only 66% in test.'),
    ('Perishables. ', 'Assumed shelf lives (not in the data): 1 week for bread, deli, prepared foods, '
     'seafood, meats and poultry, 2 weeks for dairy, 3 for eggs. A perishable order covers only the week it '
     'arrives, minus stock that will still be good then; ordering L weeks of bread at once spoils most of it. '
     'For the LightGBM quantile policy the arrival-week quantile is approximated as the L-week quantile minus '
     'the (L-1)-week median, since the model forecasts totals, not single future weeks.'),
    ('Fair start. ', 'Every method starts from the same stock (13-week mean plus one standard deviation; for '
     'perishables one week on hand and one week arriving in each of the next L-1 weeks).'),
])
p('Results are unit fill rate (share of demand served), average stock expressed in weeks of demand (so '
  'slow and fast items can be pooled), spoiled units as a share of demand, and the share of series that '
  'individually reach 95%. We checked the engine with constant demand and a perfect forecast: every family '
  'and lead time gives 100% fill and no spoilage. That test found a bug in an earlier version, where '
  'perishables at L ≥ 2 were stuck in a cycle of one large delivery followed by empty weeks (fill fell to '
  '50% at L = 2), which the arrival-week rule above fixed. 175 automated tests cover the engine.')

doc.add_heading('3.4 Earthquake stress test (RQ4)', 2)
p('The magnitude 7.8 earthquake of April 16, 2016 hit the coastal provinces of Manabí and Esmeraldas. We '
  'scored the validation-fold forecasts whose target weeks touch April 11 to May 30, 2016 and compared them '
  'with the same folds\' normal weeks, overall and for the two hardest-hit provinces against the rest of the '
  'country. The fold models were fit before the quake, so these are true out-of-sample forecasts of a shock '
  'nobody predicted. We did not run the simulated supplier disruptions proposed for RQ4; see Section 6.')

# ---------------------------------------------------------------- 4 results
doc.add_heading('4. Results', 1)
doc.add_heading('4.1 RQ1: most series are smooth, but the rest drive the hard cases', 2)
figure('fig1_segments.png', 'ADI and CV² for the 3,000-series sample with the Syntetos-Boylan cutoffs '
       '(dashed). Shares in the legend are for all 57,576 classified series.', 6.3)
p('Smooth series dominate (86.1%) and are the ones most stores carry in volume. The other three segments are '
  'small in count but account for most of the forecast error and, as RQ3 shows, most of the extra stock. '
  'Segments differ enough that every result below is reported per segment as well as overall.')

doc.add_heading('4.2 RQ2: LightGBM\'s median forecast is the most accurate', 2)
figure('fig2_wape_by_horizon.png', 'Validation WAPE by horizon (val1 to val3, earthquake weeks removed), '
       'weighted to population segment shares.', 6.0)
table('WAPE by segment and horizon (validation, earthquake weeks removed). Lower is better.',
      ['Segment', 'h', 'MA-4', 'Seasonal naive', 'Croston', 'ARIMA', 'ETS', 'LightGBM sq. error', 'LightGBM median'],
      [['Smooth', '1', '25.5%', '40.2%', '25.5%', '25.2%', '26.0%', '27.0%', '23.5%'],
       ['Smooth', '4', '20.7%', '31.4%', '19.0%', '19.9%', '20.8%', '24.4%', '18.8%'],
       ['Erratic', '1', '59.6%', '84.7%', '62.0%', '58.4%', '61.6%', '55.5%', '45.4%'],
       ['Erratic', '4', '61.7%', '62.7%', '56.2%', '55.1%', '63.5%', '52.9%', '43.4%'],
       ['Intermittent', '1', '53.1%', '78.2%', '57.0%', '52.8%', '53.7%', '57.0%', '48.8%'],
       ['Intermittent', '4', '43.8%', '60.5%', '42.6%', '43.0%', '43.9%', '53.9%', '40.8%'],
       ['Lumpy', '1', '100.7%', '89.6%', '104.9%', '98.6%', '94.0%', '72.1%', '70.3%'],
       ['Lumpy', '4', '102.5%', '67.0%', '89.8%', '88.6%', '99.3%', '74.7%', '70.7%']],
      widths=[0.95, 0.3, 0.65, 0.75, 0.7, 0.65, 0.6, 0.85, 0.85])
p('Three results stand out. First, the LightGBM median beats the best benchmark in 15 of 16 segment and '
  'horizon cells (h = 2 and 3 are in the project repository); the one exception is lumpy at four weeks, '
  'where seasonal naive is better (67.0% vs 70.7%). The gain is small for smooth items (23.5% vs 25.5% at '
  'h = 1) and large for erratic items (45.4% vs 58.4%). Second, the squared-error LightGBM model is worse '
  'than its own median and often worse than MA-4: squared error chases rare spikes, so it forecast 6 to 11% '
  'too high on average, while WAPE rewards the median. We therefore report the median as LightGBM\'s point '
  'forecast. Third, among benchmarks there is no single winner. ARIMA is best one week ahead overall '
  '(30.6% against 30.9% for MA-4), Croston at four weeks (24.5%), and seasonal naive for lumpy items, which '
  'are often December or holiday items. ETS beat ARIMA only for lumpy items one week ahead. The classical '
  'per-series models are close to the simple ones because most series are short, noisy and close to flat; '
  'the gain comes from sharing information across series, which only the global model does.')
figure('fig3_quantile_coverage.png', 'Coverage of LightGBM quantile forecasts on validation, h = 1 to 4 '
       'pooled. Points on the dashed line are perfectly calibrated.', 4.4)
p('The quantile forecasts are close to the diagonal in every segment (Figure 4): the 0.95 quantile covers '
  '96.4% of smooth weeks, 95.1% erratic, 94.8% intermittent and 93.6% lumpy. This matters for RQ3, because a '
  'well-calibrated quantile can be used directly as an order target.')

doc.add_heading('4.3 RQ3: LightGBM quantiles reach 95% fill with the least stock', 2)
figure('fig4_inventory_tradeoff.png', 'Test period, population-weighted. Left: average stock in weeks of '
       'demand. Right: unit fill rate against the 95% target.', 6.5)
table('Test-period results, population-weighted. Stock is average stock in weeks of demand.',
      ['Lead time', 'Measure', 'MA-4', 'Seasonal naive', 'Croston', 'ARIMA', 'ETS', 'LightGBM median', 'LightGBM quantile'],
      [['L = 1', 'Fill rate', '95.9%', '95.1%', '95.5%', '96.0%', '95.9%', '95.3%', '95.8%'],
       ['L = 1', 'Stock (weeks)', '1.75', '2.24', '1.90', '1.79', '1.69', '1.68', '1.16'],
       ['L = 2', 'Fill rate', '95.4%', '94.6%', '95.1%', '95.1%', '95.2%', '95.0%', '95.0%'],
       ['L = 2', 'Stock (weeks)', '2.53', '2.94', '2.53', '2.57', '2.57', '2.24', '1.75'],
       ['L = 3', 'Fill rate', '95.1%', '94.7%', '95.4%', '95.4%', '95.0%', '95.0%', '95.2%'],
       ['L = 3', 'Stock (weeks)', '3.42', '3.69', '3.52', '3.61', '3.33', '3.06', '2.50'],
       ['L = 4', 'Fill rate', '95.0%', '94.6%', '95.3%', '95.2%', '95.3%', '94.8%', '95.1%'],
       ['L = 4', 'Stock (weeks)', '3.92', '4.30', '4.08', '4.23', '4.29', '3.54', '3.06']],
      widths=[0.6, 0.85, 0.6, 0.75, 0.65, 0.6, 0.55, 0.85, 0.85])
p('Because every policy was tuned to the same target, the comparison comes down to stock (Figure 5). All '
  'seven held 94.6 to 96.0% fill in the test period, so the settings chosen on calibration weeks carried '
  'over to new weeks once tuning was done per group rather than per series. The LightGBM quantile policy '
  'needed the least stock at every lead time: 34% less than MA-4 at L = 1, 31% at L = 2, 27% at L = 3 and '
  '22% at L = 4. LightGBM median with an error-based cushion came second. ARIMA and ETS needed about as '
  'much stock as MA-4 (1.69 to 1.79 weeks at L = 1, 4.2 to 4.3 at L = 4), matching their RQ2 accuracy. '
  'Seasonal naive needed the most at short lead times, consistent with its RQ2 error.')
p('The saving is uneven across segments. For smooth items, which most stores carry in volume, the quantile '
  'policy held 0.87 weeks of stock against 1.03 for MA-4 at L = 1 (16% less) and 2.14 against 2.27 at L = 4 '
  '(6% less). For erratic items it held 2.9 weeks against 5.2, and for lumpy items 5.4 against 15.9. The '
  'reason is that a quantile model learns how uncertain each item is from its features, while a cushion '
  'built from one error number per series has to be inflated to protect the most volatile weeks. About 75 '
  'to 80% of individual series reach 95% under every method; the target is met on pooled units, and some '
  'slow items fall short while busy ones exceed it.')
figure('fig5_perishable_spoilage.png', 'Perishable families, test period, population-weighted: spoiled '
       'units as a share of demand at 95% fill.', 5.8)
p('For perishables at L = 1, the quantile policy spoiled 28% of demand, against 29% for LightGBM median, '
  '33% for MA-4, 35% for ARIMA, 38% for ETS, 40% for Croston and 53% for seasonal naive. At L = 4 it spoiled the most (70% vs 58% for '
  'MA-4). The approximation used for its arrival-week target treats the uncertainty of a four-week total '
  'as if it belonged to one week, which over-orders. Spoilage levels are high for every method because the '
  'simulator works in whole weeks: any bread left on Sunday is thrown out, while a real store bakes daily. '
  'The ranking between methods is more reliable than the levels.')

doc.add_heading('4.4 RQ4: the earthquake raised every error; LightGBM stayed most accurate', 2)
figure('fig6_earthquake.png', 'Next-week WAPE on val2 and val3 weeks, population-weighted: normal weeks, '
       'earthquake weeks, and earthquake weeks split by region.', 6.3)
p('During the earthquake weeks, one-week WAPE rose from 25.0% to 29.1% for LightGBM, from 26.7% to 32.9% '
  'for MA-4, from 29.3% to 33.5% for ARIMA, from 29.4% to 33.9% for ETS and from 29.7% to 31.5% for '
  'Croston. Errors were highest in Manabí and Esmeraldas (35.6% for LightGBM, 37.3% for MA-4, 38.0% for '
  'ARIMA), where demand ran above every forecast (under-forecasts of 11 to 24%) in '
  'the weeks after the quake. Croston degraded least because it '
  'reacts slowly in both directions. The LightGBM 0.95 quantile covered 95 to 96% of normal weeks but only '
  '92 to 93% of earthquake weeks in the rest of the country and 86 to 90% in the hardest-hit provinces. A '
  'store relying on that quantile would have missed its service target by several points in the affected '
  'region, the expected behavior of any model trained on normal times. The practical use is as a trigger: '
  'when a known shock hits, widen the quantile (for example 0.99 instead of 0.95) for the affected stores '
  'until errors return to normal.')

# ---------------------------------------------------------------- 5 limitations
doc.add_heading('5. Limitations', 1)
bullets([
    ('Sales are not demand. ', 'Lost sales during stockouts are invisible. The supply-gap and dry-spell flags '
     'remove the clearest cases, but forecasts and fill rates are still measured against sales.'),
    ('Weekly time step. ', 'Orders, deliveries and spoilage happen once a week. Real perishables are '
     'replenished daily, so the spoilage levels are upper bounds; the comparison between methods is the '
     'useful part.'),
    ('Assumed shelf lives and costs. ', 'Shelf lives are assumptions, not data, and we report stock in weeks '
     'of demand rather than dollars because item costs are not in the data.'),
    ('Sample. ', 'RQ2 to RQ4 use 3,000 of 57,576 series. Equal segment sizes keep rare segments stable; '
     'population weights restore the overall picture, but family-level results rest on fewer series.'),
    ('Perishable quantile target. ', 'The arrival-week quantile is approximated from cumulative forecasts, '
     'which over-orders at long lead times (Section 4.3).'),
    ('No hyperparameter search. ', 'LightGBM used one reasonable setting; tuning would likely widen its lead.'),
])

# ---------------------------------------------------------------- 6 further work
doc.add_heading('6. Suggestions for Additional Work', 1)
bullets([
    ('Forecast single future weeks directly. ', 'Adding targets for week t+L alone (not only totals) would '
     'give perishables a true arrival-week quantile and should remove the L = 4 spoilage penalty.'),
    ('Simulated supplier disruptions. ', 'The proposal planned late or partial deliveries as a second stress '
     'test. The simulator already supports scheduled deliveries, so the next step is a disruption generator '
     'and a comparison of which policy recovers fastest.'),
    ('Shock-aware policies. ', 'Use the earthquake results to test a rule that switches to a higher quantile '
     'for affected stores when a shock is detected (for example, three weeks of large forecast misses).'),
    ('Tuning and seasonal models. ', 'A hyperparameter search for LightGBM, and seasonal ARIMA or TBATS '
     'for the series with clear yearly patterns, would show how much more accuracy is available.'),
    ('Daily resolution for fresh food. ', 'Rerun the perishable part of the simulator on daily data, where '
     'spoilage levels would be realistic and the value of better forecasts could be priced.'),
    ('Costs. ', 'With item costs and margins, the stock and spoilage savings could be turned into dollars, '
     'and the 95% target itself could be optimized per family.'),
    ('Full population. ', 'Scale the simulator to all 57,576 series (about 28 CPU-hours at the current speed) '
     'to report family and store results with full samples.'),
])

# ---------------------------------------------------------------- 7 repro
doc.add_heading('7. Reproducibility and Team Contributions', 1)
p('All code is in the team GitHub repository (Warehouse-Inventory-Forecast); data and forecast files are on '
  'the team Drive. The pipeline runs in order: scripts 01 and 05 build the panel and feature table, '
  'scripts/model_refine 01 to 03 build and score the benchmarks, LightGBM, ARIMA and ETS, script 06 runs the inventory '
  'experiment, 07 the earthquake analysis and 08 the figures. data/FEATURES.md and data/FORECASTS.md '
  'document every column and file format, and config/project.yaml records every setting used.')
bullets([
    ('Tim Goncharov: ', 'data pipeline, panel, flags and feature table, scoring and forecast-file format, '
     'ARIMA and ETS benchmarks, final inventory experiment, earthquake analysis, report.'),
    ('Wenting Hou: ', 'inventory simulator and tests, perishable and spoilage logic, RQ3 dashboard, revised '
     'benchmarks and LightGBM quantile models.'),
    ('Wenya Perry: ', 'demand segmentation and the first benchmark forecasts.'),
])

OUT.parent.mkdir(parents=True, exist_ok=True)
doc.save(OUT)
print('saved', OUT)
