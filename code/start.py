from pathlib import Path
#路径的库
import numpy as np
#计算的库
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
#忽略警告的库
import matplotlib.pyplot as plt
#画图的库
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
#设置中文字体
from scipy.signal import butter, sosfiltfilt
#滤波的库
import wfdb
#读数的库
import neurokit2 as nk
#生物科学的库
from sklearn.model_selection import train_test_split
#划分数据集的库
from sklearn.ensemble import RandomForestClassifier
#随机森林分类器的库
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
#打分，训练的库
current = Path.cwd()
project = current.parent if current.name.lower() == "code" else current
DATA = project / "data"
#数据目录
LEAD, SEED = "MLII", 42
#挑出处理对象
LOW_HZ, HIGH_HZ, ORDER = 0.5, 40, 4
#预处理参数,低频，高频，阶数
BEFORE_S, AFTER_S = 0.2, 0.4
#预处理时间
print("请确认数据目录：", DATA.resolve())
#数据标记
record = wfdb.rdrecord(DATA / "100")
#读取数据
fs = record.fs
#采样率
shuju = record.p_signal[0 : 300 * fs, record.sig_name.index(LEAD)]
#读取数据，5分钟
i0, i1 =  20 * fs, 40 * fs 
#头和尾，前闭后开
yangben = shuju[i0:i1]
#原始数据
t=np.arange(i0,i1)/fs
#采样点化成时间
chulimubiao=butter(ORDER,[LOW_HZ,HIGH_HZ],btype="bandpass",fs=fs,output="sos")
#做出滤波器
chulihoushuju=sosfiltfilt(chulimubiao,shuju)
#滤波数据
xinyangben=chulihoushuju[i0:i1]
#滤波数据后，截取的样本
plt.plot(t,yangben,color="gray",lw=0.8,label="RAW")
plt.plot(t,xinyangben,color="blue",lw=0.8,label="Filtered")
plt.legend()
plt.xlabel("Time (s)")
#画图，时间轴
unit = record.units[record.sig_name.index(LEAD)]     
plt.ylabel(f"Amplitude ({unit})")
# 得到 "mV"
plt.title(f"Record 100 {LEAD}: raw vs filtered with R peaks")

_,info=nk.ecg_peaks(chulihoushuju,sampling_rate=fs,correct_artifacts=False)
peaks=np.asarray(info["ECG_R_Peaks"],dtype=int)
sel = peaks[(peaks >= i0) & (peaks < i1)]   
# 只挑 20-40 秒里的
plt.scatter(sel / fs, chulihoushuju[sel],color="red",marker="x",s=100,zorder=3)   
  # 纵坐标用整段滤波数据的绝对下标
plt.savefig(project / "results" / "原神牛逼.png", dpi=350, bbox_inches="tight")
#导出图片到results
rr_s = np.diff(peaks) / fs
#RR间隔
print(len(peaks), len(rr_s), rr_s[:5])
#RR间隔，单位秒
rr_ms=rr_s*1000 
#RR间隔，单位毫秒
mean_rr=rr_ms.mean()
#均值
std_rr=rr_ms.std(ddof=1)
#标准差
#统计学规矩：用样本估总体，分母要 n-1，否则会系统性偏小。
RMSSD=np.sqrt(np.mean(np.diff(rr_ms)**2))
#RMSSD
print(f"RR个数:{len(rr_ms)}")
print(f"均值:{mean_rr:.2f} ms")
print(f"标准差:{std_rr:.2f} ms")
print(f"RMSSD:{RMSSD:.2f} ms")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.5))
#画图，RR变化图，要两个子图
ax1.plot(peaks[1:]/fs,rr_ms,color="tab:pink")
#子图1，RR变化图，单位毫秒
ax2.scatter(rr_ms[:-1],rr_ms[1:],marker="o",color="tab:olive",s=8,alpha=0.5)
#子图2，庞加莱图，标记为“O”，橄榄绿，面积为8，透明度为0.5
ax2.plot([rr_ms.min(), rr_ms.max()], [rr_ms.min(), rr_ms.max()], color="gray", ls="--", lw=0.8)
#子图2，线段，单位毫秒
ax1.set_xlabel("Time (s)")
ax1.set_ylabel("RR interval (ms)")
#贴标签
ax1.set_title("RR变化图")
ax2.set_title("庞加莱图")
#贴标题
ax2.set_xlabel("RR$_i$ (ms)")
ax2.set_ylabel("RR$_{i+1}$ (ms)")
#贴下标
ax2.set_xlim(500, 1000)
ax2.set_ylim(500, 1000)
ax1.set_ylim(500, 1000)
#设限制
fig.savefig(project / "results" / "原神启动.png", dpi=350, bbox_inches="tight")
#导出图片到results
ann = wfdb.read_annotations(DATA / "100.atr")
#读取标注文件
tol = int(0.1 * fs)
#容差
BEAT_SYMBOLS = {"N", "L", "R", "B", "A", "a", "J", "S", "V", "r","F", "e", "j", "n", "E", "/", "f", "Q", "?"}
#做一个集合，里面的有用，外面的没用，不是心拍事件
for sample, symbol in zip(ann.sample[:8], ann.symbol[:8]):
    #他把ann这个对象的两个信息：sample和symbol给拉了出来。先拉前半截，到7为止，共8个，用zip合并成元组。
    #ann.sample 记的是「这条标注在第几个采样点上」
    #ann.symbol 记的是「这条标注的类型」
    kind = "心拍" if symbol in BEAT_SYMBOLS else "非心拍事件"
    #判断是否是心拍
    print(round(sample / fs, 3), symbol, kind)
    #打印时间，符号，类型

ann_smp = np.asarray(ann.sample)
#把sample转换为数组，方便处理
ann_sym = np.asarray(ann.symbol)
#把symbol转换为数组，方便处理
is_beat = np.isin(ann_sym, list(BEAT_SYMBOLS))
#判断是否是心拍
w0, w1 = 10 * fs, 40 * fs
#时间窗口
ann_win = ann_smp[is_beat & (ann_smp >= w0) & (ann_smp < w1)]
#筛选出在时间窗口内的心拍
pk_win = peaks[(peaks >= w0) & (peaks < w1)]
#筛选出在时间窗口内的R波
print(f"标注 {len(ann_win)}  检测 {len(pk_win)}")
#print(f"标注 {len(ann_win)}  检测 {len(pk_win)}")
matched = []
#匹配数组的一组
for a in ann_win:
    near = pk_win[np.abs(pk_win - a) <= tol]
    #找到容差内的R波
    if len(near) > 0:
        matched.append(int(near[0]))
        #匹配成功，记录R波的索引
miss = len(ann_win) - len(matched)
#漏检
fa = len(pk_win) - len(set(matched))
#误检
print(f"匹配 {len(matched)}  漏检 {miss}  误检 {fa}")
import csv
with open(project / "results" / "rr_intervals.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    #写入CSV文件
    w.writerow(["方案", "记录号", "时间_s", "RR_ms"])
    for i, v in enumerate(rr_ms):
        w.writerow(["baseline", 100, round(peaks[i+1] / fs, 3), round(float(v), 1)])
print(f"已写出 {len(rr_ms)} 行到 results/rr_intervals.csv")

#第四部分
rec119 = wfdb.rdrecord(DATA / "119")
shuju119 = rec119.p_signal[:, rec119.sig_name.index(LEAD)]
chuli119 = sosfiltfilt(chulimubiao, shuju119)
ann119 = wfdb.read_annotations(DATA / "119.atr")
ann_smp119 = np.asarray(ann119.sample)
ann_sym119 = np.asarray(ann119.symbol)
nv_ok = np.isin(ann_sym119, ["N", "V"])
#判断是否是正常或室早
nv_pos = ann_smp119[nv_ok]
#筛选出在时间窗口内的正常或室早
nv_lab = ann_sym119[nv_ok]
#筛选出在时间窗口内的正常或室早的标签
b = int(BEFORE_S * fs)
a = int(AFTER_S * fs)
#取出整段中所有 N 和 V 标注的采样点位置
X = np.stack([chuli119[p - b : p + a + 1] for p in nv_pos])
#取出这些位置对应的符号（N 或 V），作为标签。
y = (nv_lab == "V").astype(int)
#打成01标签，方便处理，数室早。
print(X.shape, y.shape, y.sum())
#3 个 A 拍（185.533、208.294、276.608）都是「负值」，即不完全代偿，完全符合房早的生理特征。
#第 1 个（5.678 s）+33.3 ms 接近完全代偿——差 33.3 ms 只占 1616.7 的 2%，在正常窦性心律不齐（随呼吸波动的生理现象）
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
#随机森林分类器，开始分层分选
clf = RandomForestClassifier(n_estimators=100, random_state=SEED)
#训练模型，100颗树来训练，用seed来保证可以复现
clf.fit(X_train, y_train)
#训练模型
y_pred = clf.predict(X_test)
#开始预测，做题了
print("准确率:", round(accuracy_score(y_test, y_pred), 4))
print(classification_report(y_test, y_pred, target_names=["N 正常", "V 室早"], digits=3))
fig, ax = plt.subplots(figsize=(4.5, 4))
#subplots，大小4.5*4英寸
#画图
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=["N 正常", "V 室早"], cmap="Blues", ax=ax)
ax.set_title("119 号 N/V 分类混淆矩阵")
fig.savefig(project / "results" / "混淆矩阵.png", dpi=350, bbox_inches="tight")
#开始检验
#Ａ实验
CONFIGS = [("原始不滤波", None), ("baseline 0.5-40Hz", (0.5, 40)), ("高通 5-40Hz", (5, 40)), ("低通 0.5-15Hz", (0.5, 15))]
#筛选出在时间窗口内的心拍，用元组组成列表
ann_all = ann_smp[is_beat & (ann_smp < 300 * fs)]
# 只挑真心拍，且限定前 5 分钟
tol = int(0.1 * fs)
rows = []
for name, band in CONFIGS:
    if band is None:
        x = shuju
        #原始信号，不处理
    else:
        sos = butter(ORDER, list(band), btype="bandpass", fs=fs, output="sos")
        #设计滤波器
        x = sosfiltfilt(sos, shuju)
        #对信号进行滤波
    _, info = nk.ecg_peaks(x, sampling_rate=fs, correct_artifacts=False)
    #检测R波
    pk = np.asarray(info["ECG_R_Peaks"], dtype=int) 
    #把R波转换为数组，方便处理
    rr = np.diff(pk) / fs * 1000
    #计算RR间隔，单位ms
    match_list = []
    for a in ann_all:
        near = pk[np.abs(pk - a) <= tol]
        #找到匹配的R点
        if len(near) > 0:
            match_list.append(int(near[0]))
            #匹配成功，记录R点的索引
    n_miss = len(ann_all) - len(match_list)
    #漏检
    n_fa = len(pk) - len(set(match_list))
    #误检
    rows.append([name, len(pk), len(rr), round(float(rr.mean()), 2), round(float(rr.std(ddof=1)), 2),
                 #添加数据，方案，峰数，RR数，RR均值，RR标准差
                 round(float(np.sqrt(np.mean(np.diff(rr) ** 2))), 2), n_miss, n_fa,
                 #计算RMSSD，单位ms
                 round(float(np.sqrt(np.mean(x ** 2))), 3)])
                 #计算信号的RMS，单位mV
print(f"{'方案':16s}{'峰数':>6s}{'RR均值':>9s}{'标准差':>8s}{'RMSSD':>8s}{'漏检':>6s}{'误检':>6s}{'RMS':>8s}")
#对齐输出
for r in rows:
    print(f"{r[0]:16s}{r[1]:6d}{r[3]:9.2f}{r[4]:8.2f}{r[5]:8.2f}{r[6]:6d}{r[7]:6d}{r[8]:8.3f}")
    #打印结果
with open(project / "results" / "filter_compare.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["方案", "峰数", "RR数", "RR均值_ms", "RR标准差_ms", "RMSSD_ms", "漏检", "误检", "信号RMS_mV"])
    w.writerows(rows)
    #写入CSV文件
plt.show()