from dataclasses import dataclass
import requests as r

@dataclass
class ApiConfig:
    base_url : str
    api_method : str
    params : dict()
    timeout : int


class ApiReader:

    def __init__(self, config : ApiConfig, filter = None):
        print("Connecting...", end="")
        exec_status = "OK!"
        response = r.Response()
        try:
            response = r.get(
                    url=(config.base_url + config.api_method),
                    params=config.params,
                    timeout=config.timeout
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
            return

        print(exec_status)
        self.data = response.json()
        if (filter != None):
            self.data = filter(self.data)

    def get(self):
        return self.data
