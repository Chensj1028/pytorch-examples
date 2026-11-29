# December Learning Plan

# 12 月学习计划

Start by checking the PyTorch environment with the short MNIST run. Then work through the four notebooks in order. The notebooks contain prompts and code cells for you to complete.

先用精简版 MNIST 检查 PyTorch 环境，再按顺序完成四份 Notebook。每份 Notebook 都有学习提示和留给你动手写的代码单元。

## Week 1

## 第 1 周

Continue the Andrew Ng course, review CNN input and output shapes, and run the [MNIST quickstart](../mnist/README.md#quickstart). Check that the program prints image and output shapes plus a test accuracy.

继续学习吴恩达课程，复习 CNN 的输入和输出形状，再运行 [MNIST 快速练习](../mnist/README.md#quickstart)。确认程序能打印图像形状、输出形状和测试准确率。

## Weeks 2–4

## 第 2–4 周

| Week / 周次 | Practice / 练习 | What to record / 完成时记录 |
| --- | --- | --- |
| 2 | [Train a CNN on Fashion-MNIST](../exercises/learning-plan/01-pytorch-cnn/practice.ipynb)<br>[用 CNN 做服饰分类](../exercises/learning-plan/01-pytorch-cnn/practice.ipynb) | Test accuracy and predictions after reloading weights.<br>测试准确率和重新加载权重后的预测。 |
| 2 | [Review the MNIST quickstart](../mnist/quickstart.py)<br>[复跑 MNIST 手写数字识别](../mnist/quickstart.py) | Batch shape and test accuracy.<br>批次形状和测试准确率。 |
| 2 | [Fine-tune a Transformer on MRPC](../exercises/learning-plan/02-transformer-finetuning/practice.ipynb)<br>[微调 Transformer 做句子对分类](../exercises/learning-plan/02-transformer-finetuning/practice.ipynb) | Baseline and fine-tuned accuracy, F1 and representative errors.<br>基线与微调后的准确率、F1 和代表性错例。 |
| 3 | [Run LoRA supervised fine-tuning](../exercises/learning-plan/03-lora-sft/practice.ipynb)<br>[用 LoRA 做监督微调](../exercises/learning-plan/03-lora-sft/practice.ipynb) | Compare classification accuracy and valid JSON rate on the same held-out set.<br>用同一批留出数据比较分类准确率和 JSON 合法率。 |
| 4 | [Train with DPO preference pairs](../exercises/learning-plan/04-dpo/practice.ipynb)<br>[用成对偏好数据做 DPO](../exercises/learning-plan/04-dpo/practice.ipynb) | Compare SFT and DPO outputs and report wins, losses and ties.<br>比较 SFT 与 DPO 的输出，记录胜负和平局。 |

Use the last week of December to finish outstanding work and summarize results.

12 月最后一周用于补做和整理结果。
