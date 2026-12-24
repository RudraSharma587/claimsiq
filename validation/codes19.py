"""Claims-code features for a synthetic benchmark. No clinical scoring rules."""
import pandas as pd

PREFIXES = ('250','272','401','403','410','414','427','428','434','486','491',
            '496','518','584','585','599','715','780','786','V58')
PAIRS = [('chf','chrnkidn'), ('diabetes','chrnkidn'), ('chf','copd'),
         ('ischmcht','chf'), ('diabetes','ischmcht'), ('depressn','copd')]
FAMILIES = {
    'diagnoses': ['dx_'+p for p in PREFIXES],
    'burden': ['unique_prefixes','repeated_prefixes','persistent_prefixes','max_days'],
    'change': ['new_30','persistent_30','inactive_30','increasing_30'],
    'recurrence': ['principal_days','principal_recent','principal_gap','principal_prior_ip'],
    'procedures': ['procedure_codes','procedure_groups','procedure_days','recent_procedure_codes',
                   'index_procedures','index_groups','index_unseen'],
    'interactions': [a+'_'+b for a,b in PAIRS],
}


def history(con, x, frame):
    # Fix 16 provides anchors9 in frame order and segment-merged inpatient dates.
    principal = pd.DataFrame({'idx9': range(len(x)), 'principal': frame.principal_dx3.astype('string')})
    con.register('principal19', principal)
    con.execute("""CREATE TEMP TABLE anchor19 AS
        SELECT idx9, desynpuf_id, clm_id, adm9::DATE AS anchor, upper(principal) principal
        FROM anchors9 JOIN principal19 USING(idx9)""")
    streams = []
    for table, n in [('inpatient_claims',10), ('outpatient_claims',10), ('carrier_claims',8)]:
        ip = table == 'inpatient_claims'
        if ip:
            join = 'JOIN stays9 s ON s.desynpuf_id=c.desynpuf_id AND s.clm_id=c.clm_id'
            date = 's.dis9'
            valid = 's.adm9<=s.dis9 AND s.clm_id<>a.clm_id'
        else:
            join, date, valid = '', 'c.clm_thru_dt', 'c.clm_from_dt<=c.clm_thru_dt'
        codes = ','.join(f'c.icd9_dgns_cd_{j}' for j in range(1,n+1))
        streams.append(f"""SELECT a.idx9, a.anchor-{date} AS gap, {ip} AS ip,
            unnest([{codes}]) AS raw_code
            FROM anchor19 a JOIN {table} c ON c.desynpuf_id=a.desynpuf_id {join}
            WHERE {valid} AND {date} BETWEEN a.anchor-365 AND a.anchor-1""")
    flags = ','.join(f"max((prefix='{p}')::INT) AS dx_{p}" for p in PREFIXES)
    dx = con.execute(f"""
        WITH events AS ({' UNION ALL '.join(streams)}),
        daily AS (
            SELECT idx9, gap, upper(left(raw_code,3)) AS prefix, bool_or(ip) AS inpatient
            FROM events WHERE regexp_full_match(upper(raw_code),'([0-9]{{3}}|V[0-9]{{2}})[0-9]*')
            GROUP BY 1,2,3
        ), by_code AS (
            SELECT idx9,prefix,count(*) AS days_seen,min(gap) AS last_gap,
                countif(gap<=30) AS recent,countif(gap BETWEEN 31 AND 60) AS older,
                bool_or(inpatient) AS prior_ip
            FROM daily GROUP BY 1,2
        )
        SELECT idx9, {flags}, count(*) AS unique_prefixes,
            countif(days_seen>=2) AS repeated_prefixes,
            countif(days_seen>=3) AS persistent_prefixes, max(days_seen) AS max_days,
            countif(recent>0 AND recent=days_seen) AS new_30,
            countif(recent>0 AND recent<days_seen) AS persistent_30,
            countif(recent=0) AS inactive_30, countif(recent>older) AS increasing_30,
            max(days_seen) FILTER(prefix=principal) AS principal_days,
            max(recent) FILTER(prefix=principal) AS principal_recent,
            min(last_gap) FILTER(prefix=principal) AS principal_gap,
            max(prior_ip::INT) FILTER(prefix=principal) AS principal_prior_ip
        FROM by_code JOIN anchor19 USING(idx9) GROUP BY idx9
    """).df().set_index('idx9').reindex(range(len(x))).astype(float)
    dx['principal_gap'] = dx.principal_gap.fillna(366)
    proc = con.execute("""
        WITH events AS (
            SELECT a.idx9, a.anchor-s.dis9 AS gap, s.clm_id=a.clm_id AS current_stay,
                unnest([c.icd9_prcdr_cd_1,c.icd9_prcdr_cd_2,c.icd9_prcdr_cd_3,
                        c.icd9_prcdr_cd_4,c.icd9_prcdr_cd_5,c.icd9_prcdr_cd_6]) AS code
            FROM anchor19 a JOIN stays9 s ON s.desynpuf_id=a.desynpuf_id
            JOIN inpatient_claims c ON c.desynpuf_id=s.desynpuf_id AND c.clm_id=s.clm_id
            WHERE s.clm_id=a.clm_id OR (s.adm9<=s.dis9 AND s.dis9 BETWEEN a.anchor-365 AND a.anchor-1)
        ), valid AS (
            SELECT *, bool_or(NOT current_stay) OVER (PARTITION BY idx9,code) AS seen
            FROM events WHERE regexp_full_match(code,'[0-9]{2,4}')
        )
        SELECT idx9,
            count(distinct code) filter(NOT current_stay) AS procedure_codes,
            count(distinct left(code,2)) filter(NOT current_stay) AS procedure_groups,
            count(distinct gap) filter(NOT current_stay) AS procedure_days,
            count(distinct code) filter(NOT current_stay AND gap<=30) AS recent_procedure_codes,
            count(distinct code) filter(current_stay) AS index_procedures,
            count(distinct left(code,2)) filter(current_stay) AS index_groups,
            count(distinct code) filter(current_stay AND NOT seen) AS index_unseen
        FROM valid GROUP BY idx9
    """).df().set_index('idx9').reindex(range(len(x)))
    out = pd.concat([dx,proc],axis=1).fillna(0).reset_index(drop=True)
    for a,b in PAIRS:
        out[a+'_'+b] = x['sp_'+a] * x['sp_'+b]
    return out[sum(FAMILIES.values(), [])].astype(float)
