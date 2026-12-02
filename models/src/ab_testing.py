import random

def ab(prob):
    return ("A", prob>0.5) if random.random()<0.5 else ("B", prob>0.6)