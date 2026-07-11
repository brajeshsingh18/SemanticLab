from preprocessing.cleaning import preprocess
from feature_engineering.classic_features import create_query_vector
from models.rf import predict_proba,predict


def run_pipeline(q1, q2):
    q1 = preprocess(q1)
    q2 = preprocess(q2)
    features = create_query_vector(q1, q2)
    sentiment=predict(features)
    if sentiment:
        prediction="Duplicate"
    else:
        prediction="Not duplicate"
        
    probability = predict_proba(features)
    return {'prediction':prediction,
            'probability':probability[0][1]
        }