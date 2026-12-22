
from pydantic import BaseModel, Field


class HouseFeatures(BaseModel):

    OverallQual: int = Field(ge=1, le=10)
    GrLivArea: float = Field(gt=0)
    GarageCars: int = Field(ge=0, le=5)
    GarageArea: float = Field(ge=0)
    TotalBsmtSF: float = Field(ge=0)
    FirstFlrSF: float = Field(gt=0, alias="1stFlrSF")
    FullBath: int = Field(ge=0)
    TotRmsAbvGrd: int = Field(ge=1)
    YearBuilt: int = Field(ge=1800, le=2026)
    YearRemodAdd: int = Field(ge=1800, le=2026)

    class Config:
        populate_by_name = True
