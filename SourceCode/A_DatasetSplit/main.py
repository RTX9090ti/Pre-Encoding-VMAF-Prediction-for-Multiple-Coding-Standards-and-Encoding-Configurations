import os
import random
import csv

random.seed(20261129)
videos_dir = r"E:\HxgVideos\SourceVideos"
csv_dir = r"E:\HxgVideos\CompressVideos\CSV"
out_csv = [r"unknownVideo_unknownCondition",
           r"unknownVideo_Condition",
           r"Video_unknownCondition"]

videos_1080 = []
videos_4K = []
for root, dirs, files in os.walk(videos_dir):
    for name in files:
        if os.path.splitext(name)[1].lower() == ".avi":
            if "4K" in root:
                videos_4K.append(name)
            elif "1080" in root:
                videos_1080.append(name)

train_numbers_4K = int(len(videos_4K) * 0.7)
val_numbers_4K = int(len(videos_4K) * 0.1)
test_numbers_4K = len(videos_4K) - train_numbers_4K - val_numbers_4K

train_numbers_1080 = int(len(videos_1080) * 0.7)
val_numbers_1080 = int(len(videos_1080) * 0.1)
test_numbers_1080 = len(videos_1080) - train_numbers_1080 - val_numbers_1080

CSV_1080 = []
CSV_4K = []
for root, dirs, files in os.walk(csv_dir):
    for name in files:
        if "4K" in name:
            CSV_4K.append(os.path.join(root, name))
        elif "1080" in name:
            CSV_1080.append(os.path.join(root, name))


# 未知视频未知条件
def unknownVideo_unknownCondition():
    def one_resolution(videos_list,
                       train_numbers, val_numbers, CSV):
        # 选择训练集视频下标、验证集视频下标和测试集视频下标并按顺序排序
        numbers = list(range(len(videos_list)))
        random.shuffle(numbers)
        train_idx = sorted(numbers[:train_numbers])
        val_idx = sorted(numbers[train_numbers: train_numbers + val_numbers])
        test_idx = sorted(numbers[train_numbers + val_numbers:])

        # 根据下标选择训练集视频、验证集视频和测试集视频
        train_videos = [videos_list[x] for x in train_idx]
        val_videos = [videos_list[x] for x in val_idx]
        test_videos = [videos_list[x] for x in test_idx]

        # 写入CSV文件
        csv_train = []
        csv_val = []
        csv_test = []
        resolution = None
        val_parameter_idx = [5, 15, 25]
        test_parameter_idx = [3, 8, 13, 18, 23, 28]
        for csv_path in CSV:
            encoding_mode = "CRF"
            encoding_parameters = "CQ"
            if "4K" in csv_path:
                resolution = "4K"
            else:
                resolution = "1080"
            with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                if 'bitrate_target' in reader.fieldnames:
                    encoding_mode = "CBR"
                    encoding_parameters = "bitrate_target"
                for idx, row in enumerate(reader, start=1):
                    name = row["name"] + ".avi"
                    dictionary = {
                        "name": row["name"],
                        "resolution": resolution,
                        "encoder": row["encoder"],
                        "encoding_mode": encoding_mode,
                        "encoding_parameters": row[encoding_parameters],
                        "vmaf": row["vmaf"],
                    }
                    if name in test_videos and idx % 30 in test_parameter_idx:
                        csv_test.append(dictionary)
                    elif name in val_videos and idx % 30 in val_parameter_idx:
                        csv_val.append(dictionary)
                    elif name in train_videos and idx % 30 not in set(test_parameter_idx +
                                                                      val_parameter_idx):
                        csv_train.append(dictionary)

        header = ["name", "resolution", "encoder", "encoding_mode", "encoding_parameters", "vmaf"]
        for csv_name, csv_dataset in zip([f"train_{resolution}", f"val_{resolution}", f"test_{resolution}"],
                                         [csv_train, csv_val, csv_test]):
            with open(f"unknownVideo_unknownCondition/{csv_name}.csv", "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=header)
                writer.writeheader()
                writer.writerows(csv_dataset)

    one_resolution(videos_1080, train_numbers_1080, val_numbers_1080, CSV_1080)
    one_resolution(videos_4K, train_numbers_4K, val_numbers_4K, CSV_4K)

    dataset = ["train", "val", "F_Test"]
    resolution = ["1080", "4K"]
    for dat in dataset:
        one_resolution_all_dataset = []
        for res in resolution:
            with open(f"{out_csv[0]}/{dat}_{res}.csv", "r", newline="", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    one_resolution_all_dataset.append(r)
        header = list(one_resolution_all_dataset[0].keys())
        with open(f"{out_csv[0]}/{dat}.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=header)
            w.writeheader()
            w.writerows(one_resolution_all_dataset)


# 未知视频已知条件
def unknownVideo_Condition():
    def one_resolution(videos_list,
                       train_numbers, val_numbers, CSV):
        # 选择训练集视频下标、验证集视频下标和测试集视频下标并按顺序排序
        numbers = list(range(len(videos_list)))
        random.shuffle(numbers)
        val_idx = sorted(numbers[train_numbers: train_numbers + val_numbers])
        test_idx = sorted(numbers[train_numbers + val_numbers:])

        # 根据下标选择测试集视频
        val_videos = [videos_list[x] for x in val_idx]
        test_videos = [videos_list[x] for x in test_idx]

        # 写入CSV文件
        csv_test = []
        resolution = None
        val_parameter_idx = [5, 15, 25]
        test_parameter_idx = [3, 8, 13, 18, 23, 28]
        for csv_path in CSV:
            encoding_mode = "CRF"
            encoding_parameters = "CQ"
            if "4K" in csv_path:
                resolution = "4K"
            else:
                resolution = "1080"
            with (open(csv_path, "r", encoding="utf-8-sig", newline="") as f):
                reader = csv.DictReader(f)
                if 'bitrate_target' in reader.fieldnames:
                    encoding_mode = "CBR"
                    encoding_parameters = "bitrate_target"
                for idx, row in enumerate(reader, start=1):
                    name = row["name"] + ".avi"
                    dictionary = {
                        "name": row["name"],
                        "resolution": resolution,
                        "encoder": row["encoder"],
                        "encoding_mode": encoding_mode,
                        "encoding_parameters": row[encoding_parameters],
                        "vmaf": row["vmaf"],
                    }
                    if name in test_videos and idx % 30 not in test_parameter_idx:
                        csv_test.append(dictionary)

        header = ["name", "resolution", "encoder", "encoding_mode", "encoding_parameters", "vmaf"]
        with open(f"{out_csv[1]}/test_{resolution}.csv", "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=header)
            writer.writeheader()
            writer.writerows(csv_test)

    one_resolution(videos_1080, train_numbers_1080, val_numbers_1080, CSV_1080)
    one_resolution(videos_4K, train_numbers_4K, val_numbers_4K, CSV_4K)

    resolution = ["1080", "4K"]
    one_resolution_all_dataset = []
    for res in resolution:
        with open(f"{out_csv[1]}/test_{res}.csv", "r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for r in reader:
                one_resolution_all_dataset.append(r)
    header = list(one_resolution_all_dataset[0].keys())
    with open(f"{out_csv[1]}/F_Test.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(one_resolution_all_dataset)


# 已知视频未知条件
def video_unknownCondition():
    def one_resolution(videos_list,
                       train_numbers, val_numbers, CSV):
        # 选择训练集视频下标、验证集视频下标和测试集视频下标并按顺序排序
        numbers = list(range(len(videos_list)))
        random.shuffle(numbers)
        train_idx = sorted(numbers[:train_numbers])
        val_idx = sorted(numbers[train_numbers: train_numbers + val_numbers])
        test_idx = sorted(numbers[train_numbers + val_numbers:])

        # 根据下标选择训练集视频、验证集视频和测试集视频
        train_videos = [videos_list[x] for x in train_idx]
        val_videos = [videos_list[x] for x in val_idx]
        test_videos = [videos_list[x] for x in test_idx]

        # 写入CSV文件
        csv_test = []
        resolution = None
        val_parameter_idx = [5, 15, 25]
        test_parameter_idx = [3, 8, 13, 18, 23, 28]
        for csv_path in CSV:
            encoding_mode = "CRF"
            encoding_parameters = "CQ"
            if "4K" in csv_path:
                resolution = "4K"
            else:
                resolution = "1080"
            with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                if 'bitrate_target' in reader.fieldnames:
                    encoding_mode = "CBR"
                    encoding_parameters = "bitrate_target"
                for idx, row in enumerate(reader, start=1):
                    name = row["name"] + ".avi"
                    dictionary = {
                        "name": row["name"],
                        "resolution": resolution,
                        "encoder": row["encoder"],
                        "encoding_mode": encoding_mode,
                        "encoding_parameters": row[encoding_parameters],
                        "vmaf": row["vmaf"],
                    }
                    if name in set(train_videos + val_videos) and idx % 30 in set(test_parameter_idx):
                        csv_test.append(dictionary)

        header = ["name", "resolution", "encoder", "encoding_mode", "encoding_parameters", "vmaf"]
        with open(f"{out_csv[2]}/test_{resolution}.csv", "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=header)
            writer.writeheader()
            writer.writerows(csv_test)

    one_resolution(videos_1080, train_numbers_1080, val_numbers_1080, CSV_1080)
    one_resolution(videos_4K, train_numbers_4K, val_numbers_4K, CSV_4K)

    resolution = ["1080", "4K"]
    one_resolution_all_dataset = []
    for res in resolution:
        with open(f"{out_csv[2]}/test_{res}.csv", "r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for r in reader:
                one_resolution_all_dataset.append(r)
    header = list(one_resolution_all_dataset[0].keys())
    with open(f"{out_csv[2]}/F_Test.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(one_resolution_all_dataset)


unknownVideo_unknownCondition()
unknownVideo_Condition()
video_unknownCondition()