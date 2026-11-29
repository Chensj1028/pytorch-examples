# Basic MNIST Example

# MNIST 手写数字识别

## Quickstart

## 快速练习

From the repository root, use a Python environment with PyTorch and torchvision installed. Run the following command.

在仓库根目录打开已安装 PyTorch 和 torchvision 的 Python 环境，运行下面的命令。

```bash
python mnist/quickstart.py
```

The program uses 1,024 training images and 512 test images. It prints the batch shapes, runs one CPU training epoch and reports accuracy on the test subset. The first run downloads MNIST to `data/`.

程序用 1,024 张训练图像和 512 张测试图像，打印批次形状，在 CPU 上训练一轮，然后报告测试子集的准确率。首次运行会将 MNIST 下载到 `data/`。

## Full example

## 完整示例

From the `mnist/` directory, install the requirements and run the full example.

进入 `mnist/` 目录，安装依赖后运行完整示例。

```bash
pip install -r requirements.txt
python main.py
# CUDA_VISIBLE_DEVICES=2 python main.py
```

On Windows, use `run_mnist.cmd` from the repository root if you already have the repository's `.venv`. Read the project notes for the full training flow.

在 Windows 上，若已建好仓库的 `.venv`，可从仓库根目录运行 `run_mnist.cmd`。完整训练流程见项目笔记。

[MNIST learning notes (Chinese)](../docs/mnist-learning-notes.zh-CN.md) · [December learning plan](../docs/learning-plan.md)

[MNIST 项目学习笔记](../docs/mnist-learning-notes.zh-CN.md) · [12 月学习计划](../docs/learning-plan.md)
