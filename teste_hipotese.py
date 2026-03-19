import pandas as pd
import numpy as np

df = pd.read_csv("dataset_desafio_trainees.csv", sep=';')

#print(df.head())
#eu preciso separar 1 coluna em 2 variaveis

grupo_a = df[df['faltas'] < 6] ['nota_final']
grupo_b = df[df['faltas'] >= 6] ['nota_final']

print(np.mean(grupo_a))
print(np.mean(grupo_b))