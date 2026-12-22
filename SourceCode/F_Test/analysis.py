import pandas as pd

df = pd.read_csv("result/UVUC/predVMAF.csv")
ae_more_than_10 = []
resolution_1080 = []
resolution_4K = []
CRF = []
CBR = []

ae_more_than_10_1080 = []
ae_more_than_10_4K = []

ae_more_than_10_CBR = []
ae_more_than_10_CRF = []

h264_nvenc = []
hevc_nvenc = []
libsvtav1 = []
av1_svt = []
avs2 = []

ae_more_than_10_h264_nvenc = []
ae_more_than_10_hevc_nvenc = []
ae_more_than_10_libsvtav1 = []
ae_more_than_10_av1_svt = []
ae_more_than_10_avs2 = []

for idx, row in df.iterrows():
    if row["resolution"] == "1080":
        resolution_1080.append(row)
    elif row["resolution"] == "4K":
        resolution_4K.append(row)

    if row["encoding_mode"] == "CRF":
        CRF.append(row)
    elif row["encoding_mode"] == "CBR":
        CBR.append(row)

    if row["encoder"] == "h264_nvenc":
        h264_nvenc.append(row)
    elif row["encoder"] == "hevc_nvenc":
        hevc_nvenc.append(row)
    elif row["encoder"] == "libsvtav1":
        libsvtav1.append(row)
    elif row["encoder"] == "av1_svt":
        av1_svt.append(row)
    elif row["encoder"] == "avs2":
        avs2.append(row)


    if row["absolute_error"] >10:
        ae_more_than_10.append(row)
for i in ae_more_than_10:
    if i["resolution"] == "1080":
        ae_more_than_10_1080.append(i)
    elif i["resolution"] == "4K":
        ae_more_than_10_4K.append(i)
    if i["encoding_mode"] == "CBR":
        ae_more_than_10_CBR.append(i)
    elif i["encoding_mode"] == "CRF":
        ae_more_than_10_CRF.append(i)
    if i["encoder"] == "h264_nvenc":
        ae_more_than_10_h264_nvenc.append(i)
    elif i["encoder"] == "hevc_nvenc":
        ae_more_than_10_hevc_nvenc.append(i)
    elif i["encoder"] == "libsvtav1":
        ae_more_than_10_libsvtav1.append(i)
    elif i["encoder"] == "av1_svt":
        ae_more_than_10_av1_svt.append(i)
    elif i["encoder"] == "avs2":
        ae_more_than_10_avs2.append(i)
print(f"resolution_1080:{len(resolution_1080)}")
print(f"resolution_4K:{len(resolution_4K)}")
print(f"ae_more_than_10:{len(ae_more_than_10)}")

print(f"1080:{len(ae_more_than_10_1080)},{round(len(ae_more_than_10_1080)/len(resolution_1080),2)}")
print(f"4k:{len(ae_more_than_10_4K)},{round(len(ae_more_than_10_4K)/len(resolution_4K),2)}")

print(f"CBR:{len(ae_more_than_10_CBR)},{round(len(ae_more_than_10_CBR)/len(CBR),2)}")
print(f"CRF:{len(ae_more_than_10_CRF)},{round(len(ae_more_than_10_CRF)/len(CRF),2)}")

print(f"h264_nvenc:{len(ae_more_than_10_h264_nvenc)},{round(len(ae_more_than_10_h264_nvenc)/len(h264_nvenc),2)}")
print(f"hevc_nvenc:{len(ae_more_than_10_hevc_nvenc)},{round(len(ae_more_than_10_hevc_nvenc)/len(hevc_nvenc),2)}")
print(f"libsvtav1:{len(ae_more_than_10_libsvtav1)},{round(len(ae_more_than_10_libsvtav1)/len(libsvtav1),2)}")
print(f"av1_svt:{len(ae_more_than_10_av1_svt)},{round(len(ae_more_than_10_av1_svt)/len(av1_svt),2)}")
print(f"avs2:{len(ae_more_than_10_avs2)},{round(len(ae_more_than_10_avs2)/len(avs2),2)}")