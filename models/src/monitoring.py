from scipy.stats import ks_2samp

def drift(baseline, live):
    return {c: ks_2samp(baseline[c], live[c]).statistic
            for c in baseline.columns if baseline[c].dtype!='object'}