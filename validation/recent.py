import pandas as pd
def aggregate(events,n,prefix):
    if not events.gap9.between(1,365).all(): raise ValueError('Nonhistorical event')
    result=pd.DataFrame(index=range(n))
    result[prefix+'_days_since']=events.groupby('idx9').gap9.min().reindex(result.index,fill_value=366)
    for days in [7,30,90]:
        group=events[events.gap9<=days].groupby('idx9')
        result[f'{prefix}_count_{days}']=group.freq9.sum().reindex(result.index,fill_value=0)
        if days==30: result[prefix+'_active_days_30']=group.gap9.nunique().reindex(result.index,fill_value=0)
    return result
