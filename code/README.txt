心电信号分析与结果验证｜运行说明（README）
==========================================

一、运行环境（本机实测）
-----------------------
Python 3.13.9
numpy 2.3.5
scipy 1.16.3
matplotlib 3.10.6
wfdb 6.3.0
neurokit2 0.3.0
scikit-learn 1.7.2
操作系统：Windows

二、目录与数据（全部本地离线）
-----------------------------
Python作业/
  code/
    start.py      唯一运行入口（164行）
    README.txt    本说明
  data/
    100.dat  100.hea  100.atr
    119.dat  119.hea  119.atr
  results/
    rr_intervals.csv          方案、记录号、时间_s、RR_ms；369行RR
    filter_compare.csv        实验A的四种滤波设置结果（原始宽表）
    classification_report.csv 保留测试集分类指标（N、V两类）
    experiment_comparison.csv 实验A正式两方案的长表及基础准确率
    图1–3的PNG                 start.py生成的原始图
  report/    Word报告与导出的PDF
  slides/    答辩PPT、PDF预览与讲稿

数据为PhysioNet MIT-BIH Arrhythmia Database 1.0.0的100号、119号记录。
程序不联网、不下载数据；只需data/下上述6个文件存在且目录位置不变。

三、离线运行入口与顺序
---------------------
打开PowerShell，进入项目根目录后执行：

    cd G:\Python作业
    $env:MPLBACKEND = "Agg"
    $env:PYTHONIOENCODING = "utf-8"
    python code\start.py

本机实测使用 E:\anaconda\python.exe（Python 3.13.9），当前164行版本一次运行退出码0。
MPLBACKEND=Agg 只用于不弹出图窗；若在IDE中直接运行也可以。start.py 只调用 savefig
保存图片，末尾没有 plt.show()，因此不会弹窗阻塞，命令行运行可直接结束。
start.py为单文件顺序执行，不需要依次手动运行多个脚本：

  1. 读取100号记录MLII，前300 s（0–300 s）；从元数据取得采样率360 Hz与单位mV。
  2. 四阶Butterworth带通0.5–40 Hz，经sosfiltfilt零相位滤波；直接调用
     nk.ecg_peaks(correct_artifacts=False)检峰（不使用ecg_process）。
     绘制20–40 s原始/滤波波形及R峰（图1）。
  3. 对370个R峰相邻作差得到369个RR，计算均值、样本标准差（ddof=1）和RMSSD；
     绘制RR变化图与庞加莱图（图2），并写出results/rr_intervals.csv。
  4. 读取100.atr，对10–40 s连续30 s做±0.1 s（36个采样点）最近邻一一匹配，
     核对36个心拍标注（漏检0、误检0）。
  5. 读取119号记录整段（650000点，约1805.56 s），分类用整段的N/V心拍：N=1543、V=444，
     共1987拍。每拍取标注点前0.2 s至后0.4 s（含锚点217点），特征为MLII经0.5–40 Hz
     带通后的幅值序列；按8:2分层划分（random_state=42）：训练1589拍、测试398拍
     （N 309、V 89）。训练RandomForestClassifier（n_estimators=100，random_state=42），
     输出准确率、分类报告并保存混淆矩阵（图3），混淆矩阵为[[309,0],[0,89]]。
  6. 实验A：对100号前300 s分别用“原始不滤波、0.5–40 Hz、5–40 Hz、0.5–15 Hz”
     四种设置，每种都用同一个ecg_peaks函数直接检测；计算RR统计、漏检/误检和
     RMS，写出results/filter_compare.csv（四种设置）。同目录另两个PNG为图1–3原图。

运行成功后，results/中由start.py直接生成的rr_intervals.csv、filter_compare.csv
和3个PNG会被新结果覆盖；经核对，重复运行得到的数值与原结果一致。

四、补充提交文件说明
-------------------
classification_report.csv：按保留测试集（398拍，N=309、V=89）的实际预测结果整理，
  列为类别、精确率、召回率、F1、样本数，末行为整体准确率；对应报告表5。
  本次N、V均为1.000，整体准确率1.000。
experiment_comparison.csv：实验A正式两方案（不滤波 vs 0.5–40 Hz四阶零相位带通）
  的对照长表，列为方案、条件、指标、数值、单位、基础准确率。指标来自实际检峰与
  标注核对；基础准确率指119号保留测试集整体准确率100.00%。filter_compare.csv
  中5–40 Hz与0.5–15 Hz两行是探索性补充，未列入正式两方案。
以上CSV使用UTF-8-SIG编码，可直接用Excel打开。报告表2–表7引用的数值与这些
结果文件一致。