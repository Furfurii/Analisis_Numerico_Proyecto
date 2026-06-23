# Analisis_Numerico_Proyecto
Contendra el codigo para el proyecto de analisis numerico

## Metodo de Gauss-Seidel

El archivo `gauss_seidel.py` resuelve sistemas lineales de la forma:

```text
A x = b
```

mediante el metodo iterativo de Gauss-Seidel.

Tambien incluye un ejemplo de orden 10, como pide el proyecto, y realiza un
analisis previo de:

- numero de condicion de la matriz;
- dominancia diagonal estricta;
- radio espectral de la matriz de iteracion de Gauss-Seidel;
- convergencia esperada segun el radio espectral.

### Requisitos

- Python 3.10 o superior.
- No requiere librerias externas.

### Ejecucion

```bash
python3 gauss_seidel.py
```

El programa muestra:

- analisis previo de la matriz;
- solucion aproximada;
- cantidad de iteraciones;
- error final;
- norma del residuo;
- comparacion con la solucion exacta del ejemplo.
