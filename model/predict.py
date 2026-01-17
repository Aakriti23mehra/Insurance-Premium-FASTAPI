#import the ml model

import pickle
import pandas as pd
import pickle

with open("model/model (2).pkl", "rb") as f:
    model = pickle.load(f)

#mlflow
MODEL_VERSION = '1.0.0'
#get class labels from model important for  matching probabilities to class names
class_labels  = model.classes_.tolist()

def predict_output(user_input:dict):
    df = pd.DataFrame([user_input])

    #predict the class label
    predicted_class = model.predict(df)[0]

    #get probabilites for each class
    probabilities = model.predict_proba(df)[0]
    confidence = max(probabilities)

    #create mapping :{class_label:probability}
    class_probs = dict(zip(class_labels,map(lambda p: round(p,4),probabilities)))
    return {
        'predicted_class':predicted_class,
        'confidence':round(confidence,4),
        'class_probabilities':class_probs
    }
