from api import *

weatherConfig = ApiConfig(
    NAME="WEATHER API",
    BASE_URL="http://api.weatherapi.com/v1",
    API_METHOD="/current.json",
    TIMEOUT=2,
    PARAMS={
        "key" : getKeyFrom("data/api/key.ini"),
        "q" : "Moscow",
    }
)

class WeatherReader(ApiReader):

    def __init__(self):
        super().__init__(weatherConfig)
        self.data = self.filter(self.data)

    def filter(self,  data : dict()) -> dict():
        print("Filtering...", end="")
        exec_status = "OK!"
        filtered = dict()

        try:
            current = data["current"]
            location = data["location"]

            filtered["name"] = location["name"]
            filtered["region"] = location["region"]
            filtered["temp_c"] = current["temp_c"]
            filtered["feelslike_c"] = current["feelslike_c"]
            filtered["condition"] = current["condition"]["text"]
            filtered["humidity"] = current["humidity"]
            filtered["wind_kph"] = current["wind_kph"]
            filtered["windchill_c"] = current["windchill_c"]
            filtered["dewpoint_c"] = current["dewpoint_c"]
            filtered["vis_km"] = current["vis_km"]
            filtered["gust_kph"] = current["gust_kph"]

        except Exception:
            exec_status = "FAIL"

        print(exec_status)
        return filtered if (exec_status == "OK!") else dict()
