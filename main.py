import sys
sys.dont_write_bytecode = True

import numpy as np
import configparser as cp
import torch as t
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt

from util import *
from datasets import *
from api import *


############################## EXTERNAL CONFIGS ##############################
config = cp.ConfigParser()
config.read("config.ini")

keys = cp.ConfigParser()
keys.read("./api/key.ini")


############################## DATASET ##############################
weather_handler = DataHandler(weather_grader)
weather_handler.read(config["dataset"]["path"])
df = weather_handler.get() # unite to main dataframe
df = df.drop("datetime", axis=1)
df_x = df.drop("demand", axis=1)
df_y = df["demand"]


############################## CUT ##############################
train_pivot = int(float(config["dataset"]["train_pivot_pct"]) * len(df))
test_pivot = int(float(config["dataset"]["test_pivot_pct"]) * len(df))

input_data = InputData(
        train = Data(
            x = t.tensor(df_x.loc[:train_pivot].values, dtype=t.float32),
            y = t.tensor(df_y.loc[:train_pivot].values, dtype=t.float32)
        ),

        test = Data(
            x = t.tensor(df_x.loc[train_pivot:test_pivot].values, dtype=t.float32),
            y = t.tensor(df_y.loc[train_pivot:test_pivot].values, dtype=t.float32)
        ),

        check = Data(
            x = t.tensor(df_x.loc[test_pivot:len(df_x)].values, dtype=t.float32),
            y = t.tensor(df_y.loc[test_pivot:len(df_y)].values, dtype=t.float32)
        )
)

print("\nData distribution:")
print(f"({len(input_data.train.x)} + {len(input_data.test.x)} + {len(input_data.check.x)}) = {len(df)}\n")


############################## SETUP ##############################
input_size = len(df_x.iloc[0])
output_size = 1
print(f"{input_size = }\t{output_size = }")

# mainConfig = MainConfig(
#     model = 
#     loss = 
#     optimizer = 
#     scheduler = 
#     epochs = int(float(config["model"]["epochs"])),
#     input_data = input_data,
#     output_name = config["model"]["output_name"]
# )


############################## API CHECK CONFIG ##############################
if config["flags"]["enable_api_check"] != "1":
    exit(0)

else:
    print("Checking with api...")

api_config1 = ApiConfig(
    base_url=config["api1"]["base_url"],
    api_method=config["api1"]["api_method"],
    timeout=int(config["api1"]["timeout"]),
    params={
        "key" : keys["key"]["weather_api"],
        "q" : config["api1"]["city"],
    }
)

api_config2 = ApiConfig(
    base_url=config["api2"]["base_url"],
    api_method=config["api2"]["api_method"],
    timeout=int(config["api2"]["timeout"]),
    params={
        "key" : keys["key"]["google_api"],
        "location.latitude" : config["api2"]["lat"],
        "location.longitude" : config["api2"]["long"],
    }
)

api_reader1 = ApiReader(
        config = api_config1,
        filter = weather_api_filter
)

api_reader2 = ApiReader(
        config = api_config2,
        filter = google_weather_api_filter
)

api_data1 = api_reader1.get()
api_data2 = api_reader2.get()


api_tensor1 = t.tensor(weather_handler.minmaxNorm(api_data1).values, dtype=t.float32)
api_label1 = weather_handler.grader(weather_handler.minmaxNorm(api_data1).iloc[0])
api_tensor2 = t.tensor(weather_handler.minmaxNorm(api_data2).values, dtype=t.float32)
api_label2 = weather_handler.grader(weather_handler.minmaxNorm(api_data2).iloc[0])


############################## API CHECK 1 ##############################
check_results = mainConfig.model(api_tensor1)
print("CHECK RESULTS 1")
print(float(check_results.detach()), api_label1)


############################## API CHECK 2 ##############################
check_results = mainConfig.model(api_tensor2)
print("CHECK RESULTS 2")
print(float(check_results.detach()), api_label2)


