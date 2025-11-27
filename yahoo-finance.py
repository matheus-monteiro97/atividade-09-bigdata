import yfinance as yf
import matplotlib.pyplot as plt
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, year, month, avg, min, max

spark = SparkSession.builder \
    .appName("Yahoo Finance Analysis") \
    .getOrCreate()

ticker = "USDBRL=X"
df_pandas = yf.Ticker(ticker).history(period="5y").reset_index()
df_pandas = df_pandas[["Date", "Close"]]

spark_df = spark.createDataFrame(df_pandas)
spark_df.show(5)

stats = spark_df.select(
    avg("Close").alias("Média"),
    min("Close").alias("Mínimo"),
    max("Close").alias("Máximo")
)
stats.show()

spark_df_enriched = spark_df.withColumn("Ano", year("Date")) \
                             .withColumn("Mês", month("Date"))

spark_df_enriched.groupBy("Ano") \
    .agg(avg("Close").alias("Média_Anual")) \
    .orderBy("Ano") \
    .show()

pdf = spark_df.toPandas()

plt.style.use('seaborn-v0_8-darkgrid')

fig, axes = plt.subplots(2, 1, figsize=(14, 10))

axes[0].plot(pdf["Date"], pdf["Close"], linewidth=1.5, color='#1f77b4')
axes[0].set_title("USD/BRL — Cotação de Fechamento (5 anos)", fontsize=14, fontweight='bold')
axes[0].set_xlabel("Data", fontsize=12)
axes[0].set_ylabel("Preço (R$)", fontsize=12)
axes[0].grid(True, alpha=0.3)
axes[0].fill_between(pdf["Date"], pdf["Close"], alpha=0.2)

axes[1].hist(pdf["Close"], bins=50, color='#2ca02c', edgecolor='black', alpha=0.7)
axes[1].set_title("Distribuição de Preços USD/BRL", fontsize=14, fontweight='bold')
axes[1].set_xlabel("Preço (R$)", fontsize=12)
axes[1].set_ylabel("Frequência", fontsize=12)
axes[1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.show()

pdf_enriched = spark_df_enriched.toPandas()
pdf_enriched['Ano_Mes'] = pdf_enriched['Date'].dt.to_period('M')
monthly_avg = pdf_enriched.groupby('Ano_Mes')['Close'].mean()

plt.figure(figsize=(14, 5))
plt.plot(monthly_avg.index.astype(str), monthly_avg.values, 
         marker='o', linewidth=2, markersize=4, color='#ff7f0e')
plt.title("USD/BRL — Média Mensal de Fechamento", fontsize=14, fontweight='bold')
plt.xlabel("Período (Ano-Mês)", fontsize=12)
plt.ylabel("Preço Médio (R$)", fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

spark.stop()