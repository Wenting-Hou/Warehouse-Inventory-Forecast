// Final presentation deck. node report/build_deck.js  ->  report/DSBA6156_Final_Presentation.pptx
const path = require('path');
const pptxgen = require('pptxgenjs');
const { applyTheme } = require('/root/.claude/skills/synced/3f9e2ed5-57a8-4a6a-a8d0-8ee575861389_28f92542-2d21-48d2-b5e6-50344aa591ae/pptx/scripts/apply_theme.js');

const FIG = path.join(__dirname, '..', 'outputs', 'report_figures');
const OUT = path.join(__dirname, 'DSBA6156_Final_Presentation.pptx');
const THEME = {
  name: 'Favorita Inventory', headFontFace: 'Cambria', bodyFontFace: 'Calibri',
  colors: { dk1: '1B2631', lt1: 'FFFFFF', dk2: '14363F', lt2: 'EEF3F2', accent1: '1F6F5C', accent2: 'F2A600',
            accent3: '257DE0', accent4: 'F47230', accent5: '00B894', accent6: 'EE7FAC', hlink: '257DE0', folHlink: '6A4CE2' },
};
const DARK = '14363F', TEAL = '1F6F5C', GOLD = 'F2A600', INK = '1B2631', MUTED = '5B6770', TINT = 'EEF3F2';

const pres = new pptxgen();
pres.layout = 'LAYOUT_WIDE'; // 13.33 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = 'Forecasting Grocery Demand for Inventory Decisions';
pres.author = 'Tim Goncharov, Wenting Hou, Wenya Perry';

pres.defineSlideMaster({
  title: 'CONTENT', background: { color: 'FFFFFF' },
  objects: [
    { placeholder: { options: { name: 'title', type: 'title', x: 0.6, y: 0.35, w: 12.1, h: 0.9, fontFace: 'Cambria',
      fontSize: 30, bold: true, color: INK, valign: 'top', align: 'left', margin: 0 }, text: '' } },
    { text: { text: 'DSBA 6156  |  Favorita demand and inventory', options: { x: 0.6, y: 7.05, w: 6, h: 0.3,
      fontSize: 10, color: MUTED, margin: 0 } } },
  ],
  slideNumber: { x: 12.3, y: 7.05, w: 0.5, h: 0.3, fontSize: 10, color: MUTED, align: 'right' },
});
pres.defineSlideMaster({
  title: 'DARK', background: { color: DARK },
  objects: [
    { placeholder: { options: { name: 'title', type: 'title', x: 0.8, y: 0.6, w: 11.7, h: 1.0, fontFace: 'Cambria',
      fontSize: 34, bold: true, color: 'FFFFFF', valign: 'top', align: 'left', margin: 0 }, text: '' } },
  ],
});

const sub = (s, text, y = 1.2) => s.addText(text, { x: 0.6, y, w: 12.1, h: 0.45, fontSize: 16, color: MUTED,
  italic: true, margin: 0, isTextBox: true });
const img = (s, file, x, y, w, ratio) => s.addImage({ path: path.join(FIG, file), x, y, w, h: w / ratio });
function stat(s, x, y, w, big, label, color = TEAL) {
  s.addText(big, { x, y, w, h: 0.85, fontSize: 40, bold: true, color, fontFace: 'Cambria', margin: 0, isTextBox: true });
  s.addText(label, { x, y: y + 0.85, w, h: 0.7, fontSize: 13, color: INK, margin: 0, valign: 'top', isTextBox: true });
}
function card(s, x, y, w, h, head, body, fill = TINT) {
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h, fill: { color: fill }, line: { color: fill }, rectRadius: 0.08 });
  s.addText(head, { x: x + 0.25, y: y + 0.2, w: w - 0.5, h: 0.45, fontSize: 17, bold: true, color: TEAL, margin: 0,
    isTextBox: true });
  s.addText(body, { x: x + 0.25, y: y + 0.7, w: w - 0.5, h: h - 0.85, fontSize: 14, color: INK, margin: 0,
    valign: 'top', isTextBox: true });
}
function bullets(s, items, x, y, w, h, size = 15) {
  s.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } })),
    { x, y, w, h, fontSize: size, color: INK, valign: 'top', paraSpaceAfter: 8, margin: 0, isTextBox: true });
}

// 1 Title
let s = pres.addSlide({ masterName: 'DARK' });
s.addText('Forecasting Grocery Demand for Inventory Decisions', { placeholder: 'title' });
s.addText('Which forecast lets a store hit 95% service with the least stock?', { x: 0.8, y: 2.0, w: 11.5, h: 0.6,
  fontSize: 22, color: GOLD, italic: true, margin: 0, isTextBox: true });
s.addText('Corporación Favorita sales, 2014 to 2017  |  57,594 store-item series  |  weekly inventory simulation',
  { x: 0.8, y: 2.75, w: 11.5, h: 0.4, fontSize: 16, color: 'D6E4E1', margin: 0, isTextBox: true });
s.addText('Tim Goncharov  ·  Wenting Hou  ·  Wenya Perry\nDSBA 6156 Applied Machine Learning  |  December 2, 2026',
  { x: 0.8, y: 5.6, w: 11.5, h: 0.9, fontSize: 16, color: 'FFFFFF', margin: 0, isTextBox: true });
s.addNotes('Opening: a grocery chain orders every week for every item in every store. Too little and customers walk out; too much and money sits on the shelf or fresh food is thrown away. We asked which forecast lets a store reach a 95% service target with the least stock.');

// 2 Questions
s = pres.addSlide({ masterName: 'CONTENT' });
s.addText('Four questions, from demand patterns to orders', { placeholder: 'title' });
sub(s, 'We judge forecasts by the inventory they lead to, not only by their error');
const qs = [
  ['RQ1  Demand patterns', 'Which products sell steadily, and which sell rarely or in bursts?'],
  ['RQ2  Forecast accuracy', 'Which methods forecast demand, and its uncertainty, best for each kind of product?'],
  ['RQ3  Inventory decisions', 'Which forecast reaches 95% fill with the least stock and the least spoilage?'],
  ['RQ4  A real shock', 'How do forecasts hold up during the April 2016 Ecuador earthquake?'],
];
qs.forEach(([h, b], i) => card(s, 0.6 + (i % 2) * 6.15, 2.0 + Math.floor(i / 2) * 2.4, 5.95, 2.15, h, b));
s.addNotes('RQ1 sets up the segments, RQ2 compares forecast accuracy, RQ3 turns forecasts into orders in a simulator, RQ4 stress-tests them with the 2016 earthquake.');

// 3 Data
s = pres.addSlide({ masterName: 'CONTENT' });
s.addText('From 125 million daily rows to a clean weekly panel', { placeholder: 'title' });
sub(s, 'Corporación Favorita (Kaggle, 2017): an Ecuadorian grocery chain');
stat(s, 0.6, 2.0, 2.9, '125M', 'daily store-item sales rows, 2013 to 2017');
stat(s, 3.6, 2.0, 2.9, '57,594', 'series (one item in one store), 41 stores, 19 families');
stat(s, 6.6, 2.0, 2.9, '175', 'weeks, April 2014 to August 2017');
stat(s, 9.6, 2.0, 3.1, '21%', 'of series have a dry spell of 8+ weeks with no sales', GOLD);
card(s, 0.6, 4.1, 5.95, 2.65, 'Sales are not demand', 'A zero week may be an empty shelf. Chain-wide stockouts (supply gaps) and week 8+ of a dry spell are left out of forecast history and of every score.');
card(s, 6.75, 4.1, 5.95, 2.65, 'Only what a buyer knew at the time', '60 features per series and week: lags, rolling means, last year, promotions, holidays, paydays, store traffic, oil. Each uses data up to the order week only.');
s.addNotes('Weekly aggregation matches a weekly ordering cycle. We kept complete families and stores. Censored demand is the key data issue: zero sales can mean an empty shelf, so those weeks are flagged and excluded.');

// 4 Splits
s = pres.addSlide({ masterName: 'CONTENT' });
s.addText('Every number comes from weeks the model never saw', { placeholder: 'title' });
img(s, 'fig0_timeline.png', 1.4, 1.35, 10.5, 1.989);
s.addNotes('Expanding-window validation in three folds, a final model frozen after val3, settings tuned on the 26-week calibration block, and the 26-week test block used once. Earthquake weeks sit in val2 and val3 and are studied separately.');

// 5 RQ1
s = pres.addSlide({ masterName: 'CONTENT' });
s.addText('RQ1: 86% of series are smooth; the rest cause the trouble', { placeholder: 'title' });
img(s, 'fig1_segments.png', 0.5, 1.45, 8.4, 2.049);
bullets(s, ['Syntetos-Boylan segments: weeks between sales (ADI) and variability of sale sizes (CV²), cutoffs 1.32 and 0.49',
  'Sample of 3,000 series, 750 per segment, so rare segments have enough data',
  'Overall results are re-weighted to population shares: smooth 86.1%, erratic 8.4%, intermittent 3.2%, lumpy 2.3%'],
  9.1, 1.6, 3.7, 5.0, 15);
s.addNotes('The classification maps directly to forecasting advice, for example Croston for intermittent demand, which RQ2 tests.');

// 6 Methods
s = pres.addSlide({ masterName: 'CONTENT' });
s.addText('RQ2: five classic benchmarks against one global model', { placeholder: 'title' });
sub(s, 'All forecast total sales over the next 1 to 4 weeks, on the same rows, with the same history');
card(s, 0.6, 2.0, 2.92, 2.3, 'MA-4', 'Average of the last 4 weeks. Hard to beat for steady items.');
card(s, 3.66, 2.0, 2.92, 2.3, 'Seasonal naive', 'Same weeks last year. Is seasonality alone enough?');
card(s, 6.72, 2.0, 2.92, 2.3, 'Croston', 'Separate sale size and time between sales. Built for intermittent demand.');
card(s, 9.78, 2.0, 2.92, 2.3, 'ARIMA and ETS', 'Classical per-series statistical models, orders chosen automatically.');
card(s, 0.6, 4.55, 12.1, 2.2, 'LightGBM: one gradient-boosted tree model per horizon, across all series',
  'Learns shared patterns (holidays, promotions, traffic) that a per-series method cannot. Fit for the mean (squared error) and for the 0.50, 0.75, 0.90, 0.95 and 0.99 quantiles. Scored with WAPE (absolute error over total sales) and quantile coverage.', 'E3EFEC');
s.addNotes('WAPE works with many zero weeks, unlike percentage error. Quantile models give an order target directly, which matters for RQ3.');

// 7 RQ2 results
s = pres.addSlide({ masterName: 'CONTENT' });
s.addText('LightGBM median is the most accurate at every horizon', { placeholder: 'title' });
img(s, 'fig2_wape_by_horizon.png', 0.5, 1.45, 8.6, 1.971);
stat(s, 9.4, 1.6, 3.4, '15 of 16', 'segment and horizon cells won by the LightGBM median');
stat(s, 9.4, 3.4, 3.4, '27.2%', 'next-week WAPE, against 30.6% for the best benchmark (ARIMA)');
s.addText('The squared-error model chases rare spikes and runs 6 to 11% high, so the median is our point forecast.',
  { x: 9.4, y: 5.25, w: 3.4, h: 1.4, fontSize: 13, color: MUTED, italic: true, margin: 0, valign: 'top', isTextBox: true });
s.addNotes('Gain is small for smooth items (23.5 vs 25.5% at h=1) and large for erratic items (45.4 vs 59.6%). The one loss is lumpy at 4 weeks, where seasonal naive wins.');

// 8 Calibration
s = pres.addSlide({ masterName: 'CONTENT' });
s.addText('Its uncertainty estimates can be trusted', { placeholder: 'title' });
img(s, 'fig3_quantile_coverage.png', 0.8, 1.35, 6.6, 1.243);
stat(s, 8.0, 1.7, 4.6, '94 to 96%', 'of weeks fall at or below the 0.95 quantile, in every segment');
bullets(s, ['A calibrated quantile can be the order target directly: no separate safety stock needed',
  'Smooth items are slightly over-covered, lumpy slightly under'], 8.0, 3.8, 4.6, 2.8, 15);
s.addNotes('Coverage: share of weeks where actual demand was at or below the forecast quantile. Points on the diagonal are perfectly calibrated.');

// 9 Simulator
s = pres.addSlide({ masterName: 'CONTENT' });
s.addText('RQ3: turning forecasts into orders, week by week', { placeholder: 'title' });
const steps = ['Delivery arrives', 'Customers buy, oldest stock first', 'Unmet demand is lost', 'Expired food is thrown out', 'Order placed, arrives in L weeks'];
steps.forEach((t, i) => {
  const x = 0.6 + i * 2.45;
  s.addShape(pres.ShapeType.ellipse, { x: x + 0.75, y: 1.55, w: 0.6, h: 0.6, fill: { color: TEAL }, line: { color: TEAL } });
  s.addText(String(i + 1), { x: x + 0.75, y: 1.55, w: 0.6, h: 0.6, fontSize: 18, bold: true, color: 'FFFFFF', align: 'center', valign: 'middle', margin: 0, isTextBox: true });
  s.addText(t, { x, y: 2.25, w: 2.1, h: 0.8, fontSize: 14, color: INK, align: 'center', margin: 0, valign: 'top', isTextBox: true });
});
card(s, 0.6, 3.35, 3.9, 3.4, 'Order up to a target', 'Forecast of the next L weeks plus a cushion = z × the method\'s own past forecast error. Better forecasts earn smaller cushions. The quantile policy uses the forecast quantile as the target.');
card(s, 4.7, 3.35, 3.9, 3.4, 'Same 95% target for all', 'z (or the quantile) tuned per segment, perishable flag and lead time on calibration weeks, then frozen for test. Lead times L = 1 to 4 weeks.');
card(s, 8.8, 3.35, 3.9, 3.4, 'Perishables', 'Shelf life 1 week (bread, meat, deli, seafood, poultry), 2 (dairy), 3 (eggs). Orders cover only the arrival week, so fresh food is not bought weeks ahead.');
s.addNotes('Engine checked with constant demand and a perfect forecast: 100% fill and no spoilage at every lead time. That test caught an earlier bug where perishables cycled between one big delivery and empty weeks. Per-series tuning overfit (83% of series met the target in calibration, 66% in test), so we tune per group.');

// 10 RQ3 results
s = pres.addSlide({ masterName: 'CONTENT' });
s.addText('Same 95% service, a third less stock', { placeholder: 'title' });
img(s, 'fig4_inventory_tradeoff.png', 1.4, 1.2, 10.4, 2.655);
stat(s, 0.6, 5.3, 3.6, '−34%', 'stock vs MA-4 at L = 1 (1.16 vs 1.75 weeks)');
stat(s, 4.6, 5.3, 3.6, '−22%', 'stock vs MA-4 at L = 4 (3.06 vs 3.92 weeks)');
s.addText('ARIMA and ETS need about as much stock as MA-4. Most of the saving is in erratic and lumpy items; for smooth items it is 16% at L = 1 and 6% at L = 4.',
  { x: 8.6, y: 5.35, w: 4.2, h: 1.4, fontSize: 14, color: MUTED, italic: true, margin: 0, valign: 'top', isTextBox: true });
s.addNotes('All seven policies held 94.6 to 96.0% fill in the test period, so the comparison is about stock. Stock is in weeks of demand so slow and fast items can be pooled. Results are population-weighted.');

// 11 Perishables
s = pres.addSlide({ masterName: 'CONTENT' });
s.addText('Perishables: better forecasts waste less at short lead times', { placeholder: 'title' });
img(s, 'fig5_perishable_spoilage.png', 0.5, 1.4, 8.3, 1.971);
bullets(s, ['At L = 1 the quantile policy spoils 28% of demand, against 33% for MA-4, 35% for ARIMA and 53% for seasonal naive',
  'At L = 4 its edge disappears: we approximate one week\'s quantile from 4-week totals, which over-orders',
  'Levels are high for every method because the simulator runs in whole weeks; compare methods, not levels'],
  9.0, 1.6, 3.8, 5.2, 14);
s.addNotes('Fix for future work: forecast single future weeks directly so perishables get a true arrival-week quantile.');

// 12 RQ4
s = pres.addSlide({ masterName: 'CONTENT' });
s.addText('RQ4: the earthquake hurt every forecast, LightGBM stayed best', { placeholder: 'title' });
img(s, 'fig6_earthquake.png', 0.5, 1.4, 8.3, 1.942);
bullets(s, ['Next-week WAPE rose from 25.0% to 29.1% for LightGBM, 26.7% to 32.9% for MA-4 and 29.3% to 33.5% for ARIMA',
  'In Manabí and Esmeraldas demand ran 11 to 24% above every forecast',
  'The 0.95 quantile covered only 86 to 90% of weeks there: widen it when a known shock hits'],
  9.0, 1.6, 3.8, 5.2, 14);
s.addNotes('Fold models were fit before the quake, so these are true out-of-sample forecasts of an unpredicted shock. Simulated supplier disruptions were planned but not run; listed under future work.');

// 13 Findings
s = pres.addSlide({ masterName: 'DARK' });
s.addText('What we found', { placeholder: 'title' });
const finds = [
  ['86%', 'of series are smooth; erratic and lumpy items drive most error and most extra stock'],
  ['15 / 16', 'segment and horizon cells won by the LightGBM median; its quantiles are well calibrated'],
  ['−22 to −34%', 'stock at the same 95% fill when ordering up to the LightGBM quantile'],
  ['+4 pts', 'next-week error during the earthquake; LightGBM still most accurate'],
];
finds.forEach(([b, t], i) => {
  const y = 1.9 + i * 1.25;
  s.addText(b, { x: 0.8, y, w: 3.3, h: 1.0, fontSize: 34, bold: true, color: GOLD, fontFace: 'Cambria', margin: 0, valign: 'middle', isTextBox: true });
  s.addText(t, { x: 4.3, y, w: 8.3, h: 1.0, fontSize: 18, color: 'FFFFFF', margin: 0, valign: 'middle', isTextBox: true });
});
s.addNotes('Main message: judge forecasts by the inventory they lead to. A calibrated quantile forecast saves stock without losing service.');

// 14 Limits and next steps
s = pres.addSlide({ masterName: 'CONTENT' });
s.addText('Limits and next steps', { placeholder: 'title' });
card(s, 0.6, 1.55, 5.95, 4.4, 'Limits', '');
bullets(s, ['Sales are not demand: lost sales stay hidden', 'Weekly steps overstate spoilage for fresh food',
  'Shelf lives are assumptions; no item costs', '3,000-series sample, re-weighted to the population',
  'LightGBM used one setting, no tuning'], 0.85, 2.3, 5.45, 4.3, 15);
card(s, 6.75, 1.55, 5.95, 4.4, 'Next steps', '', 'E3EFEC');
bullets(s, ['Forecast single future weeks for perishables', 'Simulated supplier disruptions (late or partial deliveries)',
  'Switch to a higher quantile when a shock is detected', 'LightGBM tuning and seasonal ARIMA',
  'Daily data for fresh food; costs in dollars', 'Run all 57,576 series (about 28 CPU-hours)'], 7.0, 2.3, 5.45, 4.3, 15);
s.addNotes('Code, data documentation and settings are in the team repository and Drive; every figure is rebuilt by scripts 06 to 08.');

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log('saved', OUT);
})();
