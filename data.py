import json
import datetime
import numpy as np
import pandas as pd
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DS = os.path.join(HERE, "datasets")

def load_dataset(name):

    df = pd.read_csv(os.path.join(DS, "sonar_data.csv"),
                         header=None)
    df.columns = [f"s{i}" for i in range(60)] + ["label"]
    return df, [f"s{i}" for i in range(60)], [], "label"

    raise ValueError(name)
