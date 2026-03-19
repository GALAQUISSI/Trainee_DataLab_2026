'''''
eu escolhi esse modelo pq como eu esto usando variaveis correlacionadas, ele corrige o peso 
e nao deixa que fique sem sentido alguns coeficientes
'''''

import pandas as pd

#importando o csv
df = pd.read_csv(r"C:\datalab\trainee\dataset_desafio_trainees.csv", sep = ";")

#definir variaveis
x = df[['horas_estudo', 'aulas_assistidas', 'faltas']]
y = df['nota_final']

#dividir train e teste

from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(x,y, test_size = 0.2, random_state = 42)

from sklearn.linear_model import Ridge


modelo2 = Ridge(alpha = 10)
modelo2.fit(x_train, y_train)
y_pred = modelo2.predict(x_test)

from sklearn.metrics import mean_squared_error as mse
from sklearn.metrics import mean_absolute_error as mae
from sklearn.metrics import r2_score as r2

mse_1 = mse(y_test, y_pred)
mae_1 = mae(y_test, y_pred)
r2_1 = r2(y_test, y_pred)