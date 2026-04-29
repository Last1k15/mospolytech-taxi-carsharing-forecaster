import sys
sys.dont_write_bytecode = True

import configparser as cp
import torch as t
import torch.nn as nn
import pandas as pd
from datetime import datetime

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
df = weather_handler.get()
df = df.drop("datetime", axis=1)
df_x = df.drop("demand", axis=1)
df_y = df["demand"]


############################## EVENTS DATASET ##############################
events_handler = DataHandler(events_grader)
events_handler.read(config["dataset"]["events_path"])
df_events = events_handler.get()
df_events = df_events.drop("datetime", axis=1)
df_events_x = df_events.drop("demand", axis=1)
df_events_y = df_events["demand"]


############################## CUT ##############################
train_pivot = int(float(config["dataset"]["train_pivot_pct"]) * len(df))
test_pivot  = int(float(config["dataset"]["test_pivot_pct"])  * len(df))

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
        x = t.tensor(df_x.loc[test_pivot:].values, dtype=t.float32),
        y = t.tensor(df_y.loc[test_pivot:].values, dtype=t.float32)
    )
)

print("\nData distribution:")
print(f"({len(input_data.train.x)} + {len(input_data.test.x)} + {len(input_data.check.x)}) = {len(df)}\n")


############################## SETUP ##############################
input_size  = len(df_x.iloc[0])
output_size = 1
print(f"{input_size = }\t{output_size = }")

model = DemandNet(
    input_size = input_size,
    h1 = int(config["model"]["hidden_size1"]),
    h2 = int(config["model"]["hidden_size2"]),
    h3 = int(config["model"]["hidden_size3"]),
    h4 = int(config["model"]["hidden_size4"]),
)

loss_fn = nn.MSELoss()

optimizer = t.optim.Adam(
    model.parameters(),
    lr           = float(config["optimizer"]["learning_rate"]),
    weight_decay = float(config["optimizer"]["weight_decay"])
)

scheduler = t.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode     = "min",
    factor   = float(config["scheduler"]["factor"]),
    patience = int(config["scheduler"]["patience"])
)

mainConfig = MainConfig(
    model       = model,
    loss        = loss_fn,
    optimizer   = optimizer,
    scheduler   = scheduler,
    epochs      = int(float(config["model"]["epochs"])),
    input_data  = input_data,
    output_name = config["model"]["output_name"]
)


############################## TRAIN ##############################
if config["flags"]["enable_train"] == "1":
    train(mainConfig)


############################## DATASET TEST ##############################
if config["flags"]["enable_dataset_test"] == "1":
    print("\n--- DATASET TEST ---")
    mainConfig.model.eval()
    with t.no_grad():
        pred = mainConfig.model(mainConfig.input_data.test.x).squeeze()
        loss = mainConfig.loss(pred, mainConfig.input_data.test.y)
        print(f"Test MSE loss: {loss.item():.5f}")


############################## DATASET CHECK ##############################
if config["flags"]["enable_dataset_check"] == "1":
    if config["flags"]["enable_train"] != "1":
        mainConfig.model.load_state_dict(t.load(mainConfig.output_name))
        print(f"Loaded weights from {mainConfig.output_name}")
    evaluate(mainConfig)


############################## API CHECK CONFIG ##############################
if config["flags"]["enable_api_check"] != "1":
    exit(0)

else:
    print("\n--- API CHECK ---")

now = datetime.now()
date_from = int(now.replace(hour=0, minute=0, second=0).timestamp())
date_to   = int(now.replace(hour=23, minute=59, second=59).timestamp())

api_config1 = ApiConfig(
    base_url   = config["api1"]["base_url"],
    api_method = config["api1"]["api_method"],
    timeout    = int(config["api1"]["timeout"]),
    params     = {
        "key" : keys["key"]["weather_api"],
        "q"   : config["api1"]["city"],
    }
)

api_config2 = ApiConfig(
    base_url   = config["api2"]["base_url"],
    api_method = config["api2"]["api_method"],
    timeout    = int(config["api2"]["timeout"]),
    params     = {
        "key"                : keys["key"]["google_api"],
        "location.latitude"  : config["api2"]["lat"],
        "location.longitude" : config["api2"]["long"],
    }
)

api_config3 = ApiConfig(
    base_url   = config["api3"]["base_url"],
    api_method = config["api3"]["api_method"],
    timeout    = int(config["api3"]["timeout"]),
    params     = {
        "location"     : config["api3"]["location"],
        "fields"       : "id,categories",
        "actual_since" : date_from,
        "actual_until" : date_to,
        "page_size"    : 100,
    }
)

api_reader1 = ApiReader(config=api_config1, filter=weather_api_filter)
api_reader2 = ApiReader(config=api_config2, filter=google_weather_api_filter)
api_reader3 = ApiReader(config=api_config3, filter=kudago_events_filter)

api_data1 = api_reader1.get()
api_data2 = api_reader2.get()
api_data3 = api_reader3.get()

api_tensor1 = t.tensor(weather_handler.minmaxNorm(api_data1).values, dtype=t.float32)
api_label1  = weather_handler.grader(weather_handler.minmaxNorm(api_data1).iloc[0])
api_tensor2 = t.tensor(weather_handler.minmaxNorm(api_data2).values, dtype=t.float32)
api_label2  = weather_handler.grader(weather_handler.minmaxNorm(api_data2).iloc[0])
api_label3  = events_handler.grader(events_handler.minmaxNorm(api_data3).iloc[0])


############################## API CHECK 1 ##############################
mainConfig.model.eval()
with t.no_grad():
    check_results = mainConfig.model(api_tensor1)
print("CHECK RESULTS 1")
print(f"  predicted={float(check_results.squeeze()):.4f}  grader_label={api_label1:.4f}")


############################## API CHECK 2 ##############################
with t.no_grad():
    check_results = mainConfig.model(api_tensor2)
print("CHECK RESULTS 2")
print(f"  predicted={float(check_results.squeeze()):.4f}  grader_label={api_label2:.4f}")


############################## API CHECK 3 ##############################
print("CHECK RESULTS 3 (KudaGo events)")
print(f"  grader_label={api_label3:.4f}")