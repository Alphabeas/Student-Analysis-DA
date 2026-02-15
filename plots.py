import matplotlib.pyplot as plt

models = ["LogReg","XGBoost","LightGBM","LSTM","Transformer"]
accuracy = [0.855,0.9937,0.9961,0.7304,0.7272]

plt.figure()
plt.bar(models,accuracy)
plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.title("Model Accuracy Comparison")
plt.ylim(0.6,1.0)
plt.show()
