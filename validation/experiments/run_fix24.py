"""Local Sample 2 coverage and episode sensitivity audit. No training."""
from pathlib import Path
from datetime import datetime
import json
import duckdb
import cohort20

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT/'data'/'fix16_sample2'/'sample2.duckdb'


def rows(con,sql):
    cur = con.execute(sql)
    cols = [c[0] for c in cur.description]
    return [dict(zip(cols,r)) for r in cur.fetchall()]


def run(con):
    con.execute('SET threads=4')
    con.execute("""CREATE TEMP TABLE ip AS SELECT desynpuf_id,clm_id,
        min(coalesce(clm_admsn_dt,clm_from_dt)) adm,
        max(coalesce(nch_bene_dschrg_dt,clm_thru_dt)) dis
        FROM inpatient_claims GROUP BY 1,2""")
    dates = {}
    monthly = {f'{y}-{m:02d}':{} for y in (2009,2010) for m in range(1,13)}
    for name,table,col in [('admissions','ip','adm'),('discharges','ip','dis'),
                           ('outpatient','outpatient_claims','clm_from_dt'),
                           ('carrier','carrier_claims','clm_from_dt'),
                           ('rx','prescription_drug_events','srvc_dt')]:
        dates[name] = con.execute(f'SELECT cast(max({col}) as varchar) FROM {table}').fetchone()[0]
        counts = dict(con.execute(f"SELECT strftime({col},'%Y-%m'),count(*) FROM {table} GROUP BY 1").fetchall())
        for m in monthly:
            monthly[m][name] = counts.get(m,0)
    print('Last observed dates',dates,flush=True)
    con.execute('CREATE TEMP TABLE original AS '+cohort20.STAYS_SQL)
    if con.execute('SELECT count(*),sum(readmitted_30d::int) FROM original').fetchone()!=(38501,2590):
        raise ValueError('Unexpected Sample 2 cohort. Check database.')
    # Running maximum covers nested stays. Join eligibility after sequencing.
    con.execute("""CREATE TEMP TABLE outcomes AS
        WITH ordered AS (
          SELECT *,max(dis) OVER (PARTITION BY desynpuf_id ORDER BY adm,clm_id
             ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) previous_end
          FROM ip WHERE adm<=dis
        ), numbered AS (
          SELECT *,sum(CASE WHEN previous_end IS NULL OR adm>previous_end THEN 1 ELSE 0 END)
             OVER (PARTITION BY desynpuf_id ORDER BY adm,clm_id ROWS UNBOUNDED PRECEDING) AS episode
          FROM ordered
        ), merged AS (
          SELECT desynpuf_id,episode,min(adm) adm,max(dis) dis,count(*) parts
          FROM numbered GROUP BY 1,2
        ), sequenced AS (
          SELECT *,lead(adm) OVER (PARTITION BY desynpuf_id ORDER BY episode) AS following FROM merged
        )
        SELECT 'episodes' AS model,s.desynpuf_id,s.dis,
            coalesce(s.following-s.dis BETWEEN 1 AND 30,false)::INT AS y,s.parts
        FROM sequenced s JOIN beneficiary_summary b ON s.desynpuf_id=b.desynpuf_id
          AND b.year=year(s.adm)-1
        WHERE s.dis<=DATE '2010-12-01'
        UNION ALL
        SELECT 'original',o.desynpuf_id,i.dis,o.readmitted_30d::INT,1
        FROM original o JOIN ip i USING(desynpuf_id,clm_id)""")
    totals = rows(con,"""SELECT model,year(dis) AS yr,month(dis) AS mo,
       count(*) AS stays,sum(y) AS positives,avg(y) AS rate,countif(parts>1) AS merged
       FROM outcomes GROUP BY 1,2,3 ORDER BY 1,2,3""")
    for rec in totals:
        month = f"{rec['yr']}-{rec['mo']:02d}"
        if month in monthly:
            monthly[month][rec['model']] = rec
    print('Month     IP starts   Eligible   Original rate   Episode rate')
    for month,v in monthly.items():
        def fmt(key):
            return format(v[key]['rate'],'.2%') if key in v else '-'
        print(month, str(v['admissions']).rjust(10),str(v.get('original',{}).get('stays',0)).rjust(9),
              fmt('original').rjust(14),fmt('episodes').rjust(14))
    windows = rows(con,"""WITH periods AS (
         SELECT * FROM (VALUES ('Jan-May',5),('Jan-Aug',8),('Jan-Nov',11),('all eligible',12)) AS t(period,last_m)
       ) SELECT period,model,year(dis) AS yr,count(*) AS stays,sum(y) AS positives,
           avg(y) AS rate,count(distinct desynpuf_id) AS people,countif(parts>1) AS merged
         FROM outcomes CROSS JOIN periods WHERE month(dis)<=last_m
         GROUP BY 1,2,3 ORDER BY 1,2,3""")
    for r in windows:
        print(r['period'],r['model'],r['yr'],r['stays'],format(r['rate'],'.3%'))
    coverage = rows(con,"""SELECT year AS yr,count(distinct desynpuf_id) AS beneficiaries
                            FROM beneficiary_summary GROUP BY 1 ORDER BY 1""")
    return dict(sample=2,last_observed=dates,monthly=monthly,windows=windows,annual=coverage,
                invalid_or_missing_dates=con.execute('SELECT count(*) FROM ip WHERE adm>dis OR dis IS NULL OR adm IS NULL').fetchone()[0])


if __name__=='__main__':
    with duckdb.connect(str(DB),read_only=True) as con:
        report = run(con)
    folder = ROOT/'data'/'fix24'
    folder.mkdir(parents=True,exist_ok=True)
    out = folder/datetime.now().strftime('summary_%Y%m%d_%H%M%S.json')
    out.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print('Share aggregate only:',out)
