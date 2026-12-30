from typing import Literal

from pydantic import BaseModel

type Language = Literal["en", "es"]


class PokedexCustomInput(BaseModel, extra="forbid"):
    language: Language
