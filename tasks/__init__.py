from .go1_backflip import Env as Go1Backflip
from .go1_sideflip import Env as Go1Sideflip
from .go1_sideroll import Env as Go1Sideroll
from .go1_twohand import Env as Go1Twohand
from .a1_legs_backflip import Env as A1LegsBackflip
from .a1_legs_backflip_h1style import Env as A1LegsBackflipH1Style
from .a1_legs_sideflip import Env as A1LegsSideflip
from .h1_backflip import Env as H1Backflip
from .h1_twohand import Env as H1Twohand

task_dict = {
    'Go1Backflip': Go1Backflip,
    'Go1Sideflip': Go1Sideflip,
    'Go1Sideroll': Go1Sideroll,
    'Go1Twohand': Go1Twohand,
    'A1LegsBackflip': A1LegsBackflip,
    'A1LegsBackflipH1Style': A1LegsBackflipH1Style,
    'A1LegsSideflip': A1LegsSideflip,
    'H1Backflip': H1Backflip,
    'H1Twohand': H1Twohand
}
