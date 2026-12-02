def explain(row, prob):
    return f"""
Risk: {round(prob,2)}

Income: {row.get('NETMONTHLYINCOME')}
Utilization: {row.get('CC_utilization')}
Delinquency: {row.get('num_times_delinquent')}

Decision: {'APPROVE' if prob<0.5 else 'REJECT'}

Drivers:
- {'High utilization' if row.get('CC_utilization',0)>0.7 else 'Normal usage'}
- {'High delinquency' if row.get('num_times_delinquent',0)>2 else 'Stable history'}
"""