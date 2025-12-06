# 🚀 Advanced ML Baselines: California Housing & Iris

本项目包含 California Housing（加州房价预测） 和 Iris（鸢尾花分类） 两个经典机器学习任务的深度优化实现。   

基于 PyTorch 框架，本项目不仅实现了基础的线性/逻辑回归模型，更通过 特征工程、多维指标评估、高级可视化 以及 工程化日志管理，达到了进阶实验的标准。


## 📂 项目简介


|任务|	数据集|	模型架构|	核心优化点|
| --- | --- | --- | --- |
|Regression|	California Housing|	Polynomial Ridge Regression|	多项式特征扩展、残差分析、Top-K 特征重要性分析|
|Classification|	Iris|	Logistic Regression (L2)|	权重热力图解释、混淆矩阵、Precision/Recall/F1 完整报告|


## ✨ 核心特性 (Key Features)
1. **模型性能升级**：
    - 房价预测引入 PolynomialFeatures (degree=2)，大幅提升非线性拟合能力。
    - 分类任务引入 L2 正则化 (Weight Decay)，防止过拟合，增强泛化能力。
2. **科研级可视化**：
    - 自动保存高清图表 (`.png`, 300 DPI)。
    - 包含 Loss 训练曲线、真实值 vs 预测值散点图、残差分布直方图、特征权重热力图。
3. **工程化日志系统**：
    - 集成 Python 标准 `logging` 模块。
    - 实现控制台 (Console) 与文件 (`training.log`) 双重输出，完整记录实验全过程。
4. **多维评估指标**：
    -回归：RMSE, $R^2$ Score, MAE.
    - 分类：Accuracy, Precision, Recall, F1-Score, Confusion Matrix.

## 🛠️ 环境依赖 (Requirements)
推荐使用 Python 3.8+ 及 CUDA 环境（如可用）。
```bash
# 1. 安装 PyTorch (根据你的 CUDA 版本选择，以下为 CUDA 12.1 示例)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 2. 安装其余依赖
pip install -r requirements.txt
```
requirements.txt:
```txt
datasets
numpy
pandas
scikit-learn
matplotlib
seaborn
...
```

## 📊 实验结果展示 (Results)
**Task 1: California Housing**  
通过引入二次多项式特征，模型成功捕捉了特征间的交互作用（如收入与房龄的组合对房价的影响）。
- **Test RMSE**: 0.56
- **R2 Score**: 0.77

可视化分析：残差直方图显示误差基本符合正态分布，证明模型拟合良好。
![](assets/california_housing_MLP_lpy.png)


**Task 2: Iris Classification**
使用带 L2 正则化的逻辑回归，在验证集上实现了高准确率，并提供了清晰的可解释性。
- **Test Accuracy**: 0.98

    **可视化分析**：通过权重热力图 (Heatmap)，我们可以直观看到 "Petal Length" 是区分不同鸢尾花亚种的最关键特征。
    
![](assets/iris_logreg_MLP_lpy_confusion_matrix.png)


## 📁 目录结构


```
.
├── assets    # 保存训练图片
├── logs      # 保存训练日志  
├── src       # 项目源码
├── .gitignore   # 忽略文件
├── requirements.txt         # 依赖列表
└── README.md                # 项目说明文档
```

## 📝 Note
本项目代码遵循 PEP8 规范，使用了 try-except 块处理数据集加载的边缘情况，确保代码在不同环境下的鲁棒性。

Author: [lpy] Date: 2025-12-06

# 遇见的问题
## 将虚拟环境注册为juptyer中的一个Kernal
### 第一步 安装 `ipykernel`

1. **激活虚拟环境**
    - **Windows**: `.venv\Scripts\activate`
2. **安装 `ipykernel`**
    ```bash
    pip install ipykernel
    ```

### 第二步 将环境写入 Jupyter Kernel
在同一个终端（确保虚拟环境已激活）中，运行以下命令。

- --name 后面的是系统内部名字（不要有空格）。

- --display-name 是你在 Jupyter 界面上看到的名字（可以写得直观一点）。

```bash
python -m ipykernel install --user --name=pytorch_env --display-name "Python (PyTorch)"
```

### 第三步：在 Jupyter 中切换 Kernel

1. **启动 Jupyter Notebook:**
    ```bash
    jupyter notebook
    ```
    (或者如果你用 VS Code 写 Jupyter，直接打开 .ipynb 文件)

2. **切换 Kernel:** 
    - **在浏览器版 Jupyter 中**: 点击菜单栏的 `Kernel` -> `Change kernel` -> 选择 **"Python (PyTorch)"**。

    - **在 VS Code 中**: 点击右上角的内核选择器（通常显示为 "Python 3.x.x"），在弹出的列表中选择 **"Python (PyTorch)"**。

