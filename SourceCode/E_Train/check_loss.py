import json
import os

import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

for j in  os.listdir(r"result/ckpt"):
    if j.endswith(".json"):
        j = os.path.join(r"result/ckpt", j)

with open(j, "r", encoding="utf-8") as f:
    log_data = json.load(f)

train_batch_MAE_loss_list = log_data[0]["train_batch_MAE_loss_list"]
train_batch_MSE_loss_list = log_data[0]["train_batch_MSE_loss_list"]
train_loss = log_data[0]["train_loss"]

val_batch_MAE_loss_list = log_data[0]["val_batch_MAE_loss_list"]
val_batch_MSE_loss_list = log_data[0]["val_batch_MSE_loss_list"]
val_loss = log_data[0]["val_loss"]
epochs = list(range(1, len(train_batch_MAE_loss_list) + 1))
start = 40

fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(12, 8))
axes[0, 0].plot(epochs[start:], train_batch_MAE_loss_list[start:], color="red")
axes[0, 0].plot(epochs[start:], train_batch_MSE_loss_list[start:], color="blue")
axes[0, 0].set_title("train_batch_MAE_MSE_loss")

axes[0, 1].plot(epochs[start:], train_loss[start:], color="red")
axes[0, 1].set_title("train_loss")

axes[1, 0].plot(epochs[start:], val_batch_MAE_loss_list[start:], color="red")
axes[1, 0].plot(epochs[start:], val_batch_MSE_loss_list[start:], color="blue")
axes[1, 0].set_title("val_batch_MAE_MSE_loss")

axes[1, 1].plot(epochs[start:], val_loss[start:], color="red")
axes[1, 1].set_title("val_loss")
plt.tight_layout()
plt.show()
