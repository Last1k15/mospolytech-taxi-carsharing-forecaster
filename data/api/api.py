from dataclasses import dataclass
from json import dumps
import requests as r

def getKeyFrom(fileName : str) -> str:
    key = ""
    with open(fileName) as f:
        key = f.readline()
        f.close()
    return key


@dataclass
class ApiConfig:
    NAME : str
    BASE_URL : str
    API_METHOD : str
    PARAMS : dict()
    TIMEOUT : int


class ApiReader:

    def __init__(self, config : ApiConfig):
        print(config.NAME)
        print("Connecting...", end="")
        exec_status = "OK!"
        response = r.Response()
        try:
            response = r.get(
                    url=(config.BASE_URL + config.API_METHOD),
                    params=config.PARAMS,
                    timeout=config.TIMEOUT
            )
        except r.exceptions.ConnectionError:
            exec_status = "FAIL: Cant connect to the servers"

        except r.exceptions.RequestException:
            exec_status = "FAIL: Unspecified Request Error"

        except Exception:
            exec_status = "FAIL: Unspecified Error"

        if (response.status_code != 200):
            exec_status = f"FAIL: Unwanted response status {response.status_code}"

        print(exec_status)
        self.data = response.json() if (exec_status == "OK!") else dict()

    def __repr__(self):
        return f">{'='*30}<\n{dumps(self.data, indent=4)}\n>{'='*30}<"

    def __getitem__(self, i):
        return self.data[i]
