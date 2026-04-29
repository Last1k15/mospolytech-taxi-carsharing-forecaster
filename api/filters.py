from numpy.random import uniform
import pandas as pd
from api import *

def weather_api_filter(data):
    df = pd.DataFrame(index=[0])

    current = data["current"]
    location = data["location"]

    df["tempmax"] = current["temp_c"] + uniform(1, 5)
    df["tempmin"] = current["temp_c"] - uniform(1, 5)
    df["temp"] = current["temp_c"]

    df["feelslikemax"] = current["feelslike_c"]
    df["feelslikemin"] = current["feelslike_c"]
    df["feelslike"] = current["feelslike_c"]

    df["dew"] = current["dewpoint_c"]
    df["humidity"] = current["humidity"]

    df["precip"] = current["precip_mm"]
    df["precipcover"] = uniform(0, 100)

    df["snow"] = 0
    df["snowdepth"] = 0

    df["windgust"] = current["gust_kph"]
    df["windspeed"] = current["wind_kph"]

    df["cloudcover"] = current["cloud"]
    df["visibility"] = current["vis_km"]

    return df

def google_weather_api_filter(data):
    df = pd.DataFrame(index=[0])

    df["tempmax"] = data["currentConditionsHistory"]["maxTemperature"]["degrees"]
    df["tempmin"] = data["currentConditionsHistory"]["minTemperature"]["degrees"]
    df["temp"] = data["temperature"]["degrees"]

    df["feelslikemax"] = df["tempmax"]
    df["feelslikemin"] = df["tempmin"]
    df["feelslike"] = data["feelsLikeTemperature"]["degrees"]

    df["dew"] = data["dewPoint"]["degrees"]
    df["humidity"] = data["relativeHumidity"]

    df["precip"] = uniform(0, 20)
    df["precipcover"] = uniform(0,100)

    df["snow"] = data["precipitation"]["snowQpf"]["quantity"]
    df["snowdepth"] = data["currentConditionsHistory"]["snowQpf"]["quantity"]

    df["windgust"] = data["wind"]["gust"]["value"]
    df["windspeed"] = data["wind"]["speed"]["value"]

    df["cloudcover"] = data["cloudCover"]
    df["visibility"] = data["visibility"]["distance"]

    return df

from datetime import datetime

def kudago_events_filter(data):
    df = pd.DataFrame(index=[0])

    results = data.get("results", [])
    categories_counter = {}
    for event in results:
        for cat in event.get("categories", []):
            categories_counter[cat] = categories_counter.get(cat, 0) + 1

    today = datetime.now()
    df["event_count"]   = len(results)
    df["entertainment"] = categories_counter.get("entertainment", 0)
    df["exhibition"]    = categories_counter.get("exhibition", 0)
    df["education"]     = categories_counter.get("education", 0)
    df["kids"]          = categories_counter.get("kids", 0)
    df["theater"]       = categories_counter.get("theater", 0)
    df["tour"]          = categories_counter.get("tour", 0)
    df["concert"]       = categories_counter.get("concert", 0)
    df["party"]         = categories_counter.get("party", 0)
    df["festival"]      = categories_counter.get("festival", 0)
    df["recreation"]    = categories_counter.get("recreation", 0)
    df["stock"]         = categories_counter.get("stock", 0)
    df["cinema"]        = categories_counter.get("cinema", 0)
    df["quest"]         = categories_counter.get("quest", 0)
    df["holiday"]       = categories_counter.get("holiday", 0)
    df["other"]         = categories_counter.get("other", 0)
    df["is_weekend"]    = int(today.weekday() >= 5)
    df["weekday"]       = today.weekday()

    return df


