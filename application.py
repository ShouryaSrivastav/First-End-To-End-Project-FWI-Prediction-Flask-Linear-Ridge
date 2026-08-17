from flask import Flask,request,render_template,jsonify,redirect,url_for
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import pickle

application = Flask(__name__)
app=application

## import all the models 
lin_reg_model = pickle.load(open('Models/linreg.pkl','rb'))
ridge_reg_model = pickle.load(open('Models/ridge.pkl','rb'))
standard_scaler = pickle.load(open('Models/scaler.pkl','rb'))

## Fire Danger Prediction
def get_fire_danger_level(fwi):

    if fwi <= 5.2:
        return "Low"
    elif fwi <= 11.2:
        return "Moderate"
    elif fwi <= 21.3:
        return "High"
    elif fwi <= 38.9:
        return "Very High"
    else:
        return "Extreme"

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/linear',methods=['GET','POST'])
def linear():
    prediction=None
    danger_level=''
    if request.method == 'POST':
        Temperature = float(request.form.get('Temperature'))
        RH = float(request.form.get('RH'))
        Ws = float(request.form.get('Ws'))
        Rain = float(request.form.get('Rain'))
        FFMC = float(request.form.get('FFMC'))
        DMC = float(request.form.get('DMC'))
        ISI = float(request.form.get('ISI'))
        Classes = float(request.form.get('Classes'))
        Region = float(request.form.get('Region'))

        new_scaled_data = standard_scaler.transform([[Temperature,RH,Ws,Rain,FFMC,DMC,ISI,Classes,Region]])
        prediction = lin_reg_model.predict(new_scaled_data)[0]
        prediction = round(prediction, 2)
        danger_level = get_fire_danger_level(prediction)
    
    else:
        return  render_template('linear.html')
    return redirect(url_for('prediction',prediction=prediction,model_name='Linear Regression',danger_level=danger_level))

@app.route('/ridge',methods=['GET','POST'])
def ridge():
        prediction=None
        danger_level=None
        if request.method == 'POST':
            Temperature = float(request.form.get('Temperature'))
            RH = float(request.form.get('RH'))
            Ws = float(request.form.get('Ws'))
            Rain = float(request.form.get('Rain'))
            FFMC = float(request.form.get('FFMC'))
            DMC = float(request.form.get('DMC'))
            ISI = float(request.form.get('ISI'))
            Classes = float(request.form.get('Classes'))
            Region = float(request.form.get('Region'))
        
            new_scaled_data = standard_scaler.transform([[Temperature,RH,Ws,Rain,FFMC,DMC,ISI,Classes,Region]])
            prediction = ridge_reg_model.predict(new_scaled_data)[0]    
            prediction = round(prediction, 2)
            danger_level = get_fire_danger_level(prediction)
        else:
            return  render_template('ridge.html')
        return redirect(url_for('prediction',prediction=prediction,model_name='Ridge Regression',danger_level=danger_level))
        
@app.route('/prediction/<float:prediction>/<model_name>/<danger_level>')
def prediction(prediction,model_name,danger_level):
    return render_template('prediction.html',prediction=prediction,model_name=model_name,danger_level=danger_level)

if __name__ == "__main__":
    app.run(debug=True,host="0.0.0.0")

