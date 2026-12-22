import os

import json
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr

from E_Train.train import batch_size, num_workers, pin_memory, device, model, VMAFDataset

weight_path = r"../E_Train/result/ckpt/best.ckpt"
checkpoint = torch.load(weight_path, map_location=device)


def show(test_csv_path, test_predVMAF, test_absolute_error, test_predMAE_csv_path, topic):
    df = pd.read_csv(test_csv_path)
    df["predVMAF"] = test_predVMAF
    df["absolute_error"] = test_absolute_error
    df.to_csv(test_predMAE_csv_path, index=False, encoding="utf-8-sig")

    AE_less_than_5 = [[], []]
    AE_less_than_10 = [[], []]
    AE_more_than_10 = [[], []]
    for idx, row in df.iterrows():
        VMAF = row["vmaf"]
        predVMAF = row["predVMAF"]
        absolute_error = row["absolute_error"]
        if absolute_error < 5:
            AE_less_than_5[0].append(VMAF)
            AE_less_than_5[1].append(predVMAF)
        elif absolute_error < 10:
            AE_less_than_10[0].append(VMAF)
            AE_less_than_10[1].append(predVMAF)
        else:
            AE_more_than_10[0].append(VMAF)
            AE_more_than_10[1].append(predVMAF)

    MAE = round(float(df["absolute_error"].mean()), 2)
    plcc, p_plcc = pearsonr(df["vmaf"], df["predVMAF"])
    srcc, p_srcc = spearmanr(df["vmaf"], df["predVMAF"])
    plcc = float(round(plcc, 3))
    srcc = float(round(srcc, 3))
    print("MAE:", MAE)
    print("PLCC:", plcc)
    print("SRCC:", srcc)
    print(f"AE_less_than_5: {len(AE_less_than_5[0])}, {len(AE_less_than_5[0]) / len(df) * 100:.2f}%")
    print(f"AE_less_than_10: {len(AE_less_than_10[0])}, {len(AE_less_than_10[0]) / len(df) * 100:.2f}%")
    print(f"AE_more_than_10: {len(AE_more_than_10[0])}, {len(AE_more_than_10[0]) / len(df) * 100:.2f}%")
    test_log = {
        "MAE": MAE,
        "plcc": plcc,
        "srcc": srcc,
        "AE_less_than_5": f"{len(AE_less_than_5[0])}, {len(AE_less_than_5[0]) / len(df) * 100:.2f}%",
        "AE_less_than_10": f"{len(AE_less_than_10[0])}, {len(AE_less_than_10[0]) / len(df) * 100:.2f}%",
        "AE_more_than_10": f"{len(AE_more_than_10[0])}, {len(AE_more_than_10[0]) / len(df) * 100:.2f}%",
        "predVMAF": [float(x) for x in df["predVMAF"]],
        "absolute_error": [float(x) for x in df["absolute_error"]],
    }
    with open(rf"result/{topic}/test.json", "w", encoding="utf-8-sig") as f:
        json.dump(test_log, f, ensure_ascii=False, indent=2)
    plt.figure(figsize=(10, 10))
    plt.scatter(AE_less_than_5[0], AE_less_than_5[1], c="red", s=5, alpha=0.8, label="AE <5")
    plt.scatter(AE_less_than_10[0], AE_less_than_10[1], c="green", s=5, alpha=0.8, label="5≤ AE <10")
    plt.scatter(AE_more_than_10[0], AE_more_than_10[1], c="blue", s=5, alpha=0.8, label="AE ≥10")
    plt.plot([10, 110], [10, 110], "k--", lw=1.5)
    plt.xlabel("VMAF")
    plt.ylabel("predVMAF")
    plt.title(f"{topic}")
    plt.xlim(10, 110)
    plt.ylim(10, 110)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(rf"result/{topic}/scatter10_110.svg", format="svg")
    plt.savefig(rf"result/{topic}/scatter10_110.png", format="png")
    plt.close()


def test(model, test_csv_path, test_predMAE_csv_path, topic):
    test_set = VMAFDataset(test_csv_path)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                             pin_memory=pin_memory)
    test_predVMAF = []
    test_absolute_error = []
    pbar = tqdm(enumerate(test_loader), desc=f"{topic}", total=len(test_loader))
    for idx, batch in pbar:
        feat_seq, resolution, encoder, encoding_mode, encoding_parameters, VMAF = batch
        feat_seq = feat_seq.to(device)
        resolution = resolution.to(device)
        encoder = encoder.to(device)
        encoding_mode = encoding_mode.to(device)
        encoding_parameters = encoding_parameters.to(device)
        VMAF = VMAF.to(device)
        predVMAF = model(feat_seq, resolution, encoder, encoding_mode, encoding_parameters)
        abs_error = torch.abs(predVMAF - VMAF)  # tensor 绝对误差

        # 转到cpu、numpy
        predVMAF = predVMAF.detach().cpu().numpy()
        abs_error = abs_error.detach().cpu().numpy()

        # 遍历batch内每一条样本！！
        for i in range(len(predVMAF)):
            test_predVMAF.append(predVMAF[i])
            test_absolute_error.append(abs_error[i])
    show(test_csv_path, test_predVMAF, test_absolute_error, test_predMAE_csv_path, topic)


if __name__ == '__main__':
    topics = ["UVC", "UVUC", "VUC"]
    test_csv_paths = [r"../A_DatasetSplit/unknownVideo_Condition/test.csv",
                      r"../A_DatasetSplit/unknownVideo_unknownCondition/test.csv",
                      r"../A_DatasetSplit/Video_unknownCondition/test.csv"]
    model.load_state_dict(checkpoint)
    model = model.to(device)
    model.eval()
    with torch.no_grad():
        for i in range(len(topics)):
            print(topics[i])
            test_csv_path = test_csv_paths[i]
            test_predVMAF_csv_path = rf"result/{topics[i]}/predVMAF.csv"
            os.makedirs(rf"result/{topics[i]}", exist_ok=True)
            test(model, test_csv_path, test_predVMAF_csv_path, topics[i])
