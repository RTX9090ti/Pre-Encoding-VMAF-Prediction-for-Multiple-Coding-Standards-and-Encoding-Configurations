import math
import os
import time
import json
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from D_Model.model import VMAFPredictionModel

batch_size = 32
num_workers = 6
pin_memory = True
epoch = 30

device = torch.device("cuda:0")
criterion_MAE = nn.L1Loss()
criterion_MSE = nn.MSELoss()
model = VMAFPredictionModel().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4 * (batch_size / 32) ** 0.5, weight_decay=1e-4)

pt_root = r"E:\HxgVideos\PredictVMAF-1\Features"
train_csv_path = r"../A_DatasetSplit/unknownVideo_unknownCondition/train.csv"
val_csv_path = r"../A_DatasetSplit/unknownVideo_unknownCondition/val.csv"
test_csv_path = r"../A_DatasetSplit/unknownVideo_unknownCondition/test.csv"
resolution_dict = {"1080": 0,
                   "4K": 1
                   }
encoder_dict = {"h264_nvenc": 0,
                "hevc_nvenc": 1,
                "libsvtav1": 2, "av1_svt": 2,
                "avs2": 3
                }
encoding_mode_dict = {"CBR": 0,
                      "CRF": 1
                      }
CRF_parameters = {
    "h264_nvenc_min": 22, "h264_nvenc_max": 51,
    "hevc_nvenc_min": 22, "hevc_nvenc_max": 51,
    "libsvtav1_min": 34, "libsvtav1_max": 63,
    "av1_svt_min": 34, "av1_svt_max": 63,
    "avs2_min": 24, "avs2_max": 53,
}
CBR_parameters = {
    "h264_nvenc_1080_min": 100, "h264_nvenc_1080_max": 40000,
    "h264_nvenc_4K_min": 2000, "h264_nvenc_4K_max": 200000,
    "hevc_nvenc_1080_min": 100, "hevc_nvenc_1080_max": 20000,
    "hevc_nvenc_4K_min": 2000, "hevc_nvenc_4K_max": 60000,
    "libsvtav1_1080_min": 100, "libsvtav1_1080_max": 20000,
    "libsvtav1_4K_min": 1000, "libsvtav1_4K_max": 60000,
    "av1_svt_1080_min": 100, "av1_svt_1080_max": 20000,
    "av1_svt_4K_min": 1000, "av1_svt_4K_max": 60000,
}


def parameter_normalization(resolution, encoder, encoding_mode, encoding_parameters):
    if encoding_mode == "CBR":
        encoding_parameters = math.log10(encoding_parameters)
        minParameter = math.log10(CBR_parameters[f"{encoder}_{resolution}_min"])
        maxParameter = math.log10(CBR_parameters[f"{encoder}_{resolution}_max"])
        parameterNormalized = (encoding_parameters - minParameter) / (maxParameter - minParameter)
        return parameterNormalized
    elif encoding_mode == "CRF":
        minParameter = CRF_parameters[f"{encoder}_min"]
        maxParameter = CRF_parameters[f"{encoder}_max"]
        parameterNormalized = 1 - (encoding_parameters - minParameter) / (maxParameter - minParameter)
        return parameterNormalized
    return None


def lossShow(train_loss_list, val_loss_list):
    epochs = range(len(train_loss_list))

    # 图 1：全部 epoch
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_loss_list, label="Train Loss", c="blue")
    plt.plot(epochs, val_loss_list, label="Val Loss", c="red")
    plt.title("Train Loss and Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("result/Loss_all.png", dpi=300)
    plt.savefig("result/Loss_all.svg", format = "svg")
    plt.close()

    # 图 2：从第 6 个 epoch 开始
    train_loss_25 = train_loss_list[5:]
    val_loss_25 = val_loss_list[5:]
    epochs_25 = range(len(train_loss_25))
    plt.figure(figsize=(8, 5))
    plt.plot(epochs_25, train_loss_25, label="Train Loss", c="blue")
    plt.plot(epochs_25, val_loss_25, label="Val Loss", c="red")
    plt.title("Train Loss and Val Loss (from epoch 6)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("result/Loss_from6.png", dpi=300)
    plt.savefig("result/Loss_from6.svg", format="svg")
    plt.close()

class VMAFDataset(Dataset):
    def __init__(self, csv_file):
        self.df = pd.read_csv(csv_file)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        name = row["name"]
        pts = []
        pt_path = os.path.join(pt_root, row["resolution"], name)
        for pt in sorted(os.listdir(pt_path)):
            pt = torch.load(os.path.join(pt_path, pt)).squeeze(0)
            pts.append(pt)
        feat_seq = torch.stack(pts, dim=0)

        parameterNormalized = parameter_normalization(row["resolution"], row["encoder"], row["encoding_mode"],
                                                      row["encoding_parameters"])

        resolution = torch.tensor(resolution_dict[row["resolution"]], dtype=torch.long)
        encoder = torch.tensor(encoder_dict[row["encoder"]], dtype=torch.long)
        encoding_mode = torch.tensor(encoding_mode_dict[row["encoding_mode"]], dtype=torch.long)
        parameterNormalized = torch.tensor(parameterNormalized, dtype=torch.float)
        VMAF = torch.tensor(row["vmaf"], dtype=torch.float32)
        return feat_seq, resolution, encoder, encoding_mode, parameterNormalized, VMAF


train_set = VMAFDataset(train_csv_path)
val_set = VMAFDataset(val_csv_path)
test_set = VMAFDataset(test_csv_path)
train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                          pin_memory=pin_memory)
val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=pin_memory)
test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                         pin_memory=pin_memory)


def trainAndVal(epoch):
    best_val_MAE = 100
    best_epoch = 0
    log = []
    train_epoch_MAE_loss_list = []
    train_epoch_MSE_loss_list = []
    train_epoch_loss_list = []

    val_epoch_MAE_loss_list = []
    val_epoch_MSE_loss_list = []
    val_epoch_loss_list = []

    epoch_start = time.time()
    eta_str = "?:?:?"
    for i in range(epoch):
        model.train()
        train_batch_MAE_loss_sum = 0
        train_batch_MSE_loss_sum = 0
        train_batch_loss_sum = 0
        train_epoch_loss = 0

        pbar = tqdm(enumerate(train_loader), desc="Train", total=len(train_loader))
        for idx, batch in pbar:
            feat_seq, resolution, encoder, encoding_mode, encoding_parameters, VMAF = batch
            feat_seq = feat_seq.to(device)
            resolution = resolution.to(device)
            encoder = encoder.to(device)
            encoding_mode = encoding_mode.to(device)
            encoding_parameters = encoding_parameters.to(device)
            VMAF = VMAF.to(device)

            optimizer.zero_grad()
            predVMAF = model(feat_seq, resolution, encoder, encoding_mode, encoding_parameters)
            train_batch_MAE_loss = criterion_MAE(predVMAF, VMAF)
            train_batch_MSE_loss = criterion_MSE(predVMAF, VMAF)
            train_batch_loss = train_batch_MAE_loss + train_batch_MSE_loss
            train_batch_loss.backward()
            optimizer.step()

            train_batch_MAE_loss_sum += train_batch_MAE_loss.item()
            train_batch_MSE_loss_sum += train_batch_MSE_loss.item()
            train_batch_loss_sum += train_batch_loss.item()

            train_epoch_MAE_loss = train_batch_MAE_loss_sum / (idx + 1)
            train_epoch_MSE_loss = train_batch_MSE_loss_sum / (idx + 1)
            train_epoch_loss = train_batch_loss_sum / (idx + 1)

            pbar.set_postfix({"epoch": f"{i}/{epoch}", "MAE": train_epoch_MAE_loss,
                              "MSE": train_epoch_MSE_loss, "loss": train_epoch_loss,
                              "ETA": eta_str})

        train_epoch_MAE_loss_list.append(train_epoch_MAE_loss)
        train_epoch_MSE_loss_list.append(train_epoch_MSE_loss)
        train_epoch_loss_list.append(train_epoch_loss)

        model.eval()
        with torch.no_grad():
            val_batch_MAE_loss_sum = 0
            val_batch_MSE_loss_sum = 0
            val_batch_loss_sum = 0
            pbar = tqdm(enumerate(val_loader), desc="Val", total=len(val_loader))
            for idx, batch in pbar:
                feat_seq, resolution, encoder, encoding_mode, encoding_parameters, VMAF = batch
                feat_seq = feat_seq.to(device)
                resolution = resolution.to(device)
                encoder = encoder.to(device)
                encoding_mode = encoding_mode.to(device)
                encoding_parameters = encoding_parameters.to(device)
                VMAF = VMAF.to(device)

                predVMAF = model(feat_seq, resolution, encoder, encoding_mode, encoding_parameters)
                val_batch_MAE_loss = criterion_MAE(predVMAF, VMAF)
                val_batch_MSE_loss = criterion_MSE(predVMAF, VMAF)
                val_batch_loss = val_batch_MAE_loss + val_batch_MSE_loss

                val_batch_MAE_loss_sum += val_batch_MAE_loss.item()
                val_batch_MSE_loss_sum += val_batch_MSE_loss.item()
                val_batch_loss_sum += val_batch_loss.item()

                val_epoch_MAE_loss = val_batch_MAE_loss_sum / (idx + 1)
                val_epoch_MSE_loss = val_batch_MSE_loss_sum / (idx + 1)
                val_epoch_loss = val_batch_loss_sum / (idx + 1)
                pbar.set_postfix({"MAE": val_epoch_MAE_loss, "MSE": val_epoch_MSE_loss,
                                  "loss": val_epoch_loss})

        val_epoch_MAE_loss_list.append(val_epoch_MAE_loss)
        val_epoch_MSE_loss_list.append(val_epoch_MSE_loss)
        val_epoch_loss_list.append(val_epoch_loss)

        if val_epoch_MAE_loss < best_val_MAE:
            best_val_MAE = val_epoch_MAE_loss
            best_epoch = i + 1
            torch.save(model.state_dict(), f"result/ckpt/best.ckpt")
            print(f"已保存第{i + 1}轮！")

        avg_epoch_time = (time.time() - epoch_start) / (i + 1)
        remain_epochs = epoch - i - 1
        eta_total = avg_epoch_time * remain_epochs
        # 转成时分秒
        m, s = divmod(eta_total, 60)
        h, m = divmod(m, 60)
        eta_str = f"{h:.0f}:{m:.0f}:{s:.0f}"

    log.append({
        "val_MAE": best_val_MAE,
        "best_epoch": best_epoch,
        "train_batch_MAE_loss_list": train_epoch_MAE_loss_list,
        "train_batch_MSE_loss_list": train_epoch_MSE_loss_list,
        "train_loss": train_epoch_loss_list,

        "val_batch_MAE_loss_list": val_epoch_MAE_loss_list,
        "val_batch_MSE_loss_list": val_epoch_MSE_loss_list,
        "val_loss": val_epoch_loss_list
    })
    with open(f"result/ckpt/best.json", "w") as fp:
        json.dump(log, fp, ensure_ascii=False, indent=2)
    lossShow(train_epoch_loss_list, val_epoch_loss_list)

if __name__ == '__main__':
    os.makedirs("result/ckpt", exist_ok=True)
    trainAndVal(epoch)
