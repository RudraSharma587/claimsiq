"""History features anchored strictly before the admission date."""
import pandas as pd

STREAMS = {
    'op': ('outpatient_claims', 'clm_thru_dt', 'clm_pmt_amt', 'NULL'),
    'carrier': ('carrier_claims', 'clm_thru_dt', 'clm_pmt_amt', 'prf_physn_npi_1'),
    'rx': ('prescription_drug_events', 'srvc_dt', 'tot_rx_cst_amt', 'prod_srvc_id'),
}
FAMILIES = {
    'acceleration': [f'{k}_accel' for k in STREAMS],
    'spending': [f'{k}_velocity' for k in STREAMS],
    'decay': [f'{k}_decay_{h}' for k in STREAMS for h in (14, 60)],
    'intervals': ['ip_gap_mean', 'ip_gap_sd'],
    'products': ['rx_unique_30', 'rx_unique_365'],
    'providers': ['carrier_unique_30', 'carrier_unique_365'],
    'readmissions': ['prior_returns', 'prior_return_fraction'],
    'relative': [f'{k}_relative' for k in STREAMS],
}


def history(con, size):
    # anchors9 and stays9 are materialised by run_fix16.extract.
    blocks = []
    for k, (table, date, amount, code) in STREAMS.items():
        valid = '' if k == 'rx' else 'AND c.clm_from_dt <= c.clm_thru_dt'
        unique = '' if k == 'op' else f""",
            count(distinct code) filter(gap <= 30) AS {k}_unique_30,
            count(distinct code) AS {k}_unique_365"""
        block = con.execute(f"""
            WITH events AS (
                SELECT a.idx9, a.adm9::DATE - c.{date} AS gap,
                       coalesce(c.{amount},0)::DOUBLE AS cost, {code} AS code
                FROM anchors9 a JOIN {table} c ON a.desynpuf_id=c.desynpuf_id
                WHERE c.{date} BETWEEN a.adm9::DATE - 365 AND a.adm9::DATE - 1 {valid}
            )
            SELECT idx9,
                countif(gap <= 30) - countif(gap BETWEEN 31 AND 60) AS {k}_accel,
                sum(CASE WHEN gap<=30 THEN cost WHEN gap<=60 THEN -cost ELSE 0 END)
                    AS {k}_velocity,
                round(sum(pow(0.5, gap/14.0)),8) AS {k}_decay_14,
                round(sum(pow(0.5, gap/60.0)),8) AS {k}_decay_60,
                (countif(gap<=30)+1)/(countif(gap>30)*30.0/335+1) AS {k}_relative
                {unique}
            FROM events GROUP BY idx9
        """).df().set_index('idx9').reindex(range(size))
        block[f'{k}_relative'] = block[f'{k}_relative'].fillna(1)
        blocks.append(block.fillna(0))

    # Both stays in a pair must have finished before the index admission.
    gaps = con.execute("""
        WITH pairs AS (
            SELECT a.idx9, s.adm9 - lag(s.adm9) OVER w AS spacing,
                   s.adm9 - lag(s.dis9) OVER w AS gap
            FROM anchors9 a JOIN stays9 s ON a.desynpuf_id=s.desynpuf_id
            WHERE s.adm9 BETWEEN a.adm9::DATE - 365 AND a.adm9::DATE - 1
              AND s.dis9 BETWEEN s.adm9 AND a.adm9::DATE - 1 AND s.clm_id<>a.clm_id
            WINDOW w AS (PARTITION BY a.idx9 ORDER BY s.adm9,s.clm_id)
        )
        SELECT idx9, avg(spacing) AS ip_gap_mean, stddev_samp(spacing) AS ip_gap_sd,
               countif(gap BETWEEN 0 AND 30) AS prior_returns,
               countif(gap BETWEEN 0 AND 30)/nullif(count(gap),0) AS prior_return_fraction
        FROM pairs GROUP BY idx9
    """).df().set_index('idx9').reindex(range(size))
    gaps['prior_returns'] = gaps.prior_returns.fillna(0)
    result = pd.concat([*blocks, gaps], axis=1)
    return result[sum(FAMILIES.values(), [])].astype(float).reset_index(drop=True)
