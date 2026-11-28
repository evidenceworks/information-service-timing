"""Regenerate numerical display tables from recalculated results and the panel.

Only row labels, descriptions and estimand strings are read from reference views.
No reference numeric value is used to construct a numerical result.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
TAGS = ['t8f0','t8f8','t8f10','t10f0','t10f8','t10f10']
PERIODS = {2024:'October–December 2024', 2025:'July–December 2025', 2026:'January–October 2026'}

def read_result(name):
    return pd.read_csv(OUT / (name+'.csv'), float_precision='round_trip')

def write(name, frame):
    frame.to_csv(OUT / (name+'.csv'), index=False)


def main():
    panel = pd.read_csv(ROOT/'data/quarters.csv.gz', float_precision='round_trip')
    panel['quarter'] = pd.to_datetime(panel.quarter, utc=True)
    scores = pd.read_csv(ROOT/'data/relative_timing.csv.gz', float_precision='round_trip')
    scores['quarter'] = pd.to_datetime(scores.quarter, utc=True)
    levels = read_result('factorial_levels')
    rows = []
    for year, label in PERIODS.items():
        selected = scores.loc[scores.quarter.dt.year.eq(year)]
        months = selected.quarter.dt.strftime('%Y-%m').unique()
        p = panel.loc[panel.quarter.dt.strftime('%Y-%m').isin(months)]
        price = p.price10.notna()
        eligible = price & p.final_price.notna() & p.final_status.eq('validated')
        states = p.loc[eligible, 'state10']
        rows.append(dict(period=label, year=year, UTC_quarters=len(p),
                         minute_10_price_available=int(price.sum()),
                         minute_10_price_and_validated_outcome=int(eligible.sum()),
                         minute_10_usable_forecast=int(states.eq('valid').sum()),
                         minute_10_forecast_missing=int(states.eq('missing').sum()),
                         minute_10_forecast_invalid=int((~states.isin(['valid','missing'])).sum()),
                         common_six_cell_population=len(selected),
                         retained_per_cell_monthly_70_percent=int(selected.k_t8f0.sum())))
    write('Table_1_Populations', pd.DataFrame(rows))

    rows=[]
    for tag in TAGS:
        g=levels.loc[levels.year.eq(2026)&levels.tag.eq(tag)].set_index('metric')
        h,k=tag[1:].split('f')
        rows.append(dict(cell=tag, local_telemetry_through_minute=int(h),
                         forecast_computation_strictly_before_minute='Absent' if k=='0' else k,
                         eligible_intervals=int(g.loc['rank70','n']),
                         retained_at_monthly_70_percent=int(g.loc['rank70','denominator']),
                         retained_MAE_monthly_70_percent_EUR_per_MWh=g.loc['rank70','level'],
                         Brier_score_all_eligible=g.loc['brier','level'],
                         loss_risk_at_most_15_EUR_per_MWh_per_eligible_interval=g.loc['cost15','level']))
    write('Table_3_Information_Configurations', pd.DataFrame(rows))

    p=read_result('paired_intervals')
    t4=p.loc[p.year.eq(2026)&p.metric.eq('rank70')&p.block.astype(str).eq('7')].copy()
    t4=t4.rename(columns={'point':'estimate','reps':'bootstrap_draws','lo':'CI95_lower','hi':'CI95_upper'})
    labels=pd.read_csv(ROOT/'reference/Table_4_Paired_Contrasts.csv',usecols=['contrast','description','estimand'])
    t4=t4.merge(labels,on='contrast',validate='one_to_one',sort=False)
    write('Table_4_Paired_Contrasts',t4)
    order=['add_stale','add_fresh','interaction','update_interaction','local_refresh_no_forecast','local_refresh_vs_forecast']
    fig=t4.set_index('contrast').loc[order].reset_index()
    write('Figure_2_Paired_Gains',fig)

    a=[]
    for variant,label in [('default','Default parsing'),('roundtrip','Round-trip parsing')]:
        f=read_result('prior_'+variant+'_levels').query("policy=='prior'").copy()
        f.insert(0,'numerical_variant',label); a.append(f)
    write('Table_5A_Prior_Threshold_Levels',pd.concat(a,ignore_index=True))
    specs=pd.read_csv(ROOT/'reference/Table_5B_Prior_Threshold_Contrasts.csv',usecols=['description','policy','metric','contrast'])
    rows=[]
    for s in specs.to_dict('records'):
        row=dict(s)
        for variant in ['default','roundtrip']:
            f=read_result('prior_'+variant+'_contrasts')
            g=f.loc[f.policy.eq(s['policy'])&f.metric.eq(s['metric'])&f.contrast.eq(s['contrast'])]
            if len(g)!=1: raise ValueError('Ambiguous contrast: '+str(s))
            x=g.iloc[0]
            row[variant+'_estimate']=x.point;row[variant+'_CI95_lower']=x.lo7;row[variant+'_CI95_upper']=x.hi7
        rows.append(row)
    write('Table_5B_Prior_Threshold_Contrasts',pd.DataFrame(rows))

    f=read_result('interaction_robustness').query("metric=='rank70'").copy()
    m=read_result('monthly_contrasts').query("metric=='rank70'")
    f['period']=f.year.map(PERIODS)
    f['months']=f.year.map(m.groupby('year').size())
    f['positive_months']=f.year.map(m.groupby('year').interaction.apply(lambda x:int(x.gt(0).sum())))
    write('Figure_3_Historical_Interactions',f)

if __name__=='__main__':
    main()
