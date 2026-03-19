import pandas as pd

#importando o csv
df = pd.read_csv(r"C:\datalab\trainee\dataset_desafio_trainees.csv", sep = ";")
#df.head()

#print(df.columns)

#definir variaveis
x = df[['horas_estudo', 'aulas_assistidas', 'faltas']]
y = df['nota_final']


#dividir train e teste

from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(x,y, test_size = 0.2, random_state = 42)

#modelo com linearregression

from sklearn.linear_model import LinearRegression

modelo1 = LinearRegression()
modelo1.fit(x_train, y_train)
y_pred = modelo1.predict(x_test)

#avaliar o modelo

from sklearn.metrics import mean_squared_error as mse
from sklearn.metrics import mean_absolute_error as mae
from sklearn.metrics import r2_score as r2

mse_1 = mse(y_test, y_pred)
mae_1 = mae(y_test, y_pred)
r2_1 = r2(y_test, y_pred)

print("RESULTADOS MODELO USANDO LINEAR REGRESSION:")
print("Mse:", mse_1)
print("Mae:", mae_1)
print("R2:", r2_1)


#modelo com regressao Ridge

from sklearn.linear_model import Ridge
'''''
eu escolhi esse modelo pq como eu esto usando variaveis correlacionadas, ele corrige o peso 
e nao deixa que fique sem sentido alguns coeficientes
'''''

modelo2 = Ridge(alpha = 10)
modelo2.fit(x_train, y_train)
y2_pred = modelo2.predict(x_test)

#avaliar o modelo

mse_2 = mse(y_test, y2_pred)
mae_2 = mae(y_test, y2_pred)
r2_2 = r2(y_test, y2_pred)

print("RESULTADOS MODELO USANDO RIDGE REGRESSION:")
print("Mse:", mse_2)
print("Mae:", mae_2)
print("R2:", r2_2)

#resultado do terminal muito proximo, dataset bem linear

'''''

RESULTADOS MODELO USANDO LINEAR REGRESSION:
Mse: 0.33940352621295683
Mae: 0.4217498461688894
R2: 0.9982209483192099
RESULTADOS MODELO USANDO RIDGE REGRESSION:
Mse: 0.3741632837666762
Mae: 0.41114035952523015
R2: 0.9980387480757716

'''''

#links q eu usei pra fazer o code
#https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression
#https://www.datacamp.com/pt/tutorial/tutorial-lasso-ridge-regression
#https://dev.to/mondal_sabbha/understanding-mae-mse-and-rmse-key-metrics-in-machine-learning-4la2
#https://medium.com/@deependra.verma00/r2-score-linear-regression-e095a1188e87
