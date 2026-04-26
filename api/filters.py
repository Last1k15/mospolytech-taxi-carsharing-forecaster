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


