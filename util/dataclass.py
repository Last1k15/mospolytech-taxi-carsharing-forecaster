from dataclasses import dataclass
from torch import tensor

@dataclass
class Data:
    x : tensor
    y : tensor
    bs_n : int = 1
    bs : int = None

    def __post_init__(self):
        if self.bs is None:
            self.bs = len(self.x)

@dataclass
class InputData:
    train : Data
    test : Data
    check : Data
    

@dataclass
class MainConfig:
    model : any
    loss : any
    optimizer : any
    epochs : int
    input_data : InputData
    output_name : str
    scheduler : any = None


