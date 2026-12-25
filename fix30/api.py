from contextlib import asynccontextmanager
from fastapi import HTTPException
from pydantic import BaseModel,ConfigDict,Field
from app.main import create_app
from .scoring import Predictor,active

class Stay(BaseModel):
    model_config=ConfigDict(extra='forbid',str_strip_whitespace=True)
    beneficiary_id:str=Field(min_length=1,max_length=100,pattern=r'^[^:]+$')
    stay_id:str=Field(min_length=1,max_length=100,pattern=r'^[^:]+$')

def make_api(folder=None):
    app=create_app()
    original=app.router.lifespan_context
    @asynccontextmanager
    async def lifespan(app):
        async with original(app):
            predictor=Predictor(folder or active())
            app.state.predictor=predictor
            try:
                yield
            finally:
                predictor.close()
    app.router.lifespan_context=lifespan

    @app.post('/predict-readmission',summary='Synthetic Sample 2 only. Estimate 30-day readmission.')
    def predict_readmission(stay:Stay):
        try:
            return app.state.predictor.predict(stay.beneficiary_id,stay.stay_id)
        except KeyError:
            raise HTTPException(404,'No matching eligible synthetic stay') from None
    return app

app=make_api()
