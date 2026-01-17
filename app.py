from fastapi import FastAPI
from fastapi.responses import JSONResponse
from schema.user_input import User_Input
from schema.predction_response_model import PredictionResponse 
from model.predict import predict_output,model,MODEL_VERSION

app = FastAPI()
        
#human readable endpoint
@app.get('/')
def home():
    return JSONResponse(status_code=200,content={"message":"Welcome to Insurance Premium Prediction API"})

#machine readable(check if the API is running ,used by Docker ,kubernetes,cloudservives)
@app.get('/health')
def health_check():
    return {
        "status":"ok",
        "model_version":MODEL_VERSION,
        'model_loaded' : model is not None
    }
#endpoint to get the prediction
@app.post('/predict',response_model = PredictionResponse)
def predict_insurance_premium(data:User_Input):
    #convert pydantic to pandas dataframe as our randomforest model is trained over pandas dataframe
    user_input={
        'bmi' :data.bmi,
        'age_group':data.age_group,
        'lifestyle_risk':data.lifestyle_risk,
        'city_tier':data.city_tier,
        'income_lpa':data.income_lpa,
        'occupation':data.occupation
    }

    #try catch block is added here for handling exceptions
    try:
    #get the prediction from the model
        prediction = predict_output(user_input)

        return JSONResponse(status_code = 200,content ={'Response':prediction})
    except Exception as e:
        return JSONResponse(status_code=500,content={"message":"An error occurred during prediction","error":str(e)})