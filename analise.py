import pandas as pd
import numpy as np

df = pd.read_csv('dataset_desafio_trainees.csv', sep = ";")
#print(df.head())
#print(df.tail())

#teste usando pandas - etapa 2
print(df['nota_final'].describe())
print(df['nota_final'].mode())

#usando numpy - etapa 2
notas = df['nota_final'].to_numpy()
print("media:")
print(np.mean(notas))
print("mediana:")
print(np.median(notas))
print("desvio padrao:")
print(np.std(notas))
print("quartis:")
print(np.percentile(notas,25))
print(np.percentile(notas,50))
print(np.percentile(notas,75))

#analise de correlação - etapa 3
x = df['horas_estudo'].to_numpy()
y = df['nota_final'].to_numpy()

correl1 = np.corrcoef(x,y)
print("correlação entre horas_estudo e nota_final:")
print(correl1)

w = df['aulas_assistidas'].to_numpy()
z = df['nota_final'].to_numpy()

correl2 = np.corrcoef(z,w)
print("correlação entre aulas_assistidas e nota_final:")
print(correl2)

