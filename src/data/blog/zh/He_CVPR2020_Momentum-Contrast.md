---
author: 芙芙
pubDatetime: 2026-12-25
title: 论文阅读：MoCo（动量对比学习）——把对比学习看作字典查询，附伪代码逐行讲解
featured: false
draft: false
tags:
  - MoCo
  - 对比学习
  - 自监督学习
  - 论文阅读
category: 论文阅读
description: 论文阅读版 MoCo 笔记（据李沐精读视频整理）：队列加动量编码器，造一个又大又一致的动态字典；含 Algorithm 1 伪代码的逐行形状讲解。
---

> **论文**：Kaiming He、Haoqi Fan、Yuxin Wu、Saining Xie、Ross Girshick（Facebook AI Research），*Momentum Contrast for Unsupervised Visual Representation Learning*，CVPR 2020（arXiv:1911.05722）。本文据李沐《MoCo 论文逐段精读》视频整理，伪代码一节按原论文 Algorithm 1 展开。
>
> **一句话核心**：把对比学习看作字典查询——用一个队列维护大量负样本（字典够大），用动量缓慢更新的编码器保证这些负样本特征彼此一致（字典够稳），两个矛盾一起解决。

## 一、背景：无监督视觉表示的困境

NLP 里无监督预训练已经大获成功（GPT、BERT），视觉却还靠 ImageNet 监督预训练。论文给的原因很深刻：语言是离散信号，有天然的词典（token 字典），无监督学习就是在词典上做文章；图片是连续高维信号，没有现成的字典，字典得自己造。

对比学习是当时最有希望的路线：同一张图的两个增强视图应该表示相近，不同图应该相远。MoCo 的视角转换是把这件事看作**字典查询**：编码一个 query（查询），字典里有一个与它匹配的正 key 和大量不匹配的负 key，训练目标是让 query 在字典里"查对"——和正 key 相似、和所有负 key 不相似。

这个视角立刻推出字典的两个要求：

1. **大**：字典越大，对连续高维视觉空间的采样越充分，负样本越丰富，学到的表示越有区分度；
2. **一致**：字典里的 key 应该由相同或相近的编码器编码，否则 query 和 key 的相似度比较就没有统一标准——相当于拿不同时期、不同刻度的尺子量东西。

## 二、矛盾：前两种机制各缺一头

![三种对比学习机制对比](https://raw.githubusercontent.com/Titroupast/blog-img/master/moco-figure2-mechanisms-original.svg)

*图 1：三种对比损失机制的概念对比（图源：MoCo 论文 Figure 2，arXiv:1911.05722）。自左向右读：(a) 端到端，query 和 key 的编码器都靠梯度更新，字典只能是当前 batch；(b) 记忆库，key 从存全数据集特征的记忆库采样，字典大但特征新旧混杂；(c) MoCo，key 由动量编码器现编码，梯度只回传给 query 编码器。注意图中的箭头：只有 (a) 的 key 一侧有 gradient 箭头。*

- **端到端（end-to-end）**：字典就是当前 mini-batch 里的其他样本，key 和 query 一起反向传播。一致性没问题（同一个编码器），但字典大小被 batch size 绑死——batch 开多大受显存限制，而且大 batch 优化本身就难。字典不够大。
- **记忆库（memory bank，InstDisc）**：把全数据集每张图的特征都存下来，字典想多大采样多大。但存下来的特征是各个历史时刻的编码器算的，新旧混杂，一致性差；而且要存全数据集特征，数据规模一大就吃不消。字典不够一致。

MoCo 的设计就是被这个矛盾逼出来的：**队列解决"大"，动量编码器解决"一致"**。

## 三、方法：队列 + 动量编码器

![MoCo 机制示意](https://raw.githubusercontent.com/Titroupast/blog-img/master/moco-figure1-dictionary-original.svg)

*图 2：MoCo 机制（图源：MoCo 论文 Figure 1，arXiv:1911.05722）。自下向上读：左侧 query 图像经普通编码器得到 $q$；右侧一系列 key 图像经动量编码器得到 $k_0, k_1, k_2, \dots$ 排成队列；上层用对比损失让 $q$ 与匹配的 key 相似、与队列中其他 key 不相似。*

**队列（queue）**：字典维护成一个先进先出队列。每个 mini-batch 编码出的 key 入队，最旧的一批出队。字典大小 $K$ 从此与 batch size 解耦，可以独立设成 65536 这种大数值；队列里的 key 不需要反向传播（梯度不回传到它们），所以再大也不增加反向传播成本。出队的恰好是最旧、与当前编码器最不一致的那批，这也是队列的天然好处。

**动量编码器（momentum encoder）**：队列里的 key 来自过去若干个 mini-batch，如果 key 编码器每步都大改，队列里特征的一致性就毁了。直觉做法是每步把 query 编码器参数直接复制给 key 编码器——论文试过，效果很差，因为编码器变化太快。MoCo 改用动量滑动平均：

$$\theta_k \leftarrow m\,\theta_k + (1-m)\,\theta_q$$

$\theta_q$ 是 query 编码器参数（正常梯度更新），$\theta_k$ 是 key 编码器参数（只按上式缓慢跟随，不参与梯度）。动量系数 $m=0.999$ 意味着 key 编码器每步只朝 query 编码器挪 0.1%，演化非常平滑，队列中不同批次 key 的编码标准近似一致。消融显示 $m=0$（等价于直接复制）时训练损失震荡、学不好，$m$ 在 0.99~0.9999 之间都合理——这证明"缓慢演化"本身是核心设计，不是调参细节。

**损失 InfoNCE**：query $q$ 与正 key $k_+$、$K$ 个负 key $k_i$ 的对比损失为

$$\mathcal{L}_q = -\log \frac{\exp(q\cdot k_+ / \tau)}{\sum_{i=0}^{K} \exp(q\cdot k_i / \tau)}$$

逐符号读：$q\cdot k$ 是特征内积（特征已 L2 归一化，内积即余弦相似度）；$\tau$ 是温度系数（论文取 0.07），除以 $\tau$ 相当于把相似度放大 $1/\tau$ 倍再做 softmax，$\tau$ 越小分布越尖锐、模型对"最像的负样本"惩罚越狠；分母对 1 个正样本 + $K$ 个负样本求和。所以这个损失就是一个 $(K+1)$ 分类交叉熵：类别是"字典里哪一个 key 和 query 匹配"，正确答案是正 key。这也是为什么伪代码里它直接用 `CrossEntropyLoss` 实现。

代理任务用的是实例判别（instance discrimination）：同一张图的两个随机增强视图构成正样本对，其他图都是负样本。编码器是 ResNet，输出 128 维并 L2 归一化。

## 四、伪代码详细讲解（Algorithm 1）

原论文的伪代码写得非常干净，几乎就是可运行的 PyTorch。先完整贴出：

```python
# f_q, f_k: encoder networks for query and key
# queue: dictionary as a queue of K keys (C x K)
# m: momentum
# t: temperature
f_k.params = f_q.params  # initialize
for x in loader:  # load a minibatch x with N samples
    x_q = aug(x)  # a randomly augmented version
    x_k = aug(x)  # another randomly augmented version
    q = f_q.forward(x_q)  # queries: N x C
    k = f_k.forward(x_k)  # keys: N x C
    k = k.detach()  # no gradient to keys

    # positive logits: N x 1
    l_pos = bmm(q.view(N, 1, C), k.view(N, C, 1))
    # negative logits: N x K
    l_neg = mm(q.view(N, C), queue.view(C, K))
    # logits: N x (1 + K)
    logits = cat([l_pos, l_neg], dim=1)

    # contrastive loss, Eqn. (1)
    labels = zeros(N)  # positives are the 0-th
    loss = CrossEntropyLoss(logits / t, labels)

    # SGD update: query network
    loss.backward()
    update(f_q.params)

    # momentum update: key network
    f_k.params = m * f_k.params + (1 - m) * f_q.params

    # update dictionary
    enqueue(queue, k)  # enqueue the current minibatch
    dequeue(queue)     # dequeue the earliest minibatch
# bmm: batch matrix multiplication; mm: matrix multiplication; cat: concatenation
```

下面逐块拆。先定一组具体数字走形状：batch 大小 $N=256$，特征维 $C=128$，队列大小 $K=65536$（这正是论文在 ImageNet 上的设置）。

### 4.1 初始化与两个视图

`f_k.params = f_q.params`：key 编码器从 query 编码器的参数出发，之后两者走不同的更新路线——这是全篇不对称设计的起点。

`x_q = aug(x)`、`x_k = aug(x)`：同一批图片 $x$（形状 $256 \times 3 \times 224 \times 224$）做两次独立的随机增强（随机裁剪、颜色抖动、水平翻转、灰度化），得到两个视图。正样本对的定义就藏在这里：**同一张图的两个视图互为正样本**，不需要任何标签。

### 4.2 编码与 detach：梯度只走 query 一侧

`q = f_q.forward(x_q)`：形状 $256 \times 128$，每行是一张图的 query 特征，已 L2 归一化。

`k = f_k.forward(x_k)`：形状同样 $256 \times 128$，是正 key 特征。

`k = k.detach()`：**这一行是 MoCo 的灵魂之一**。detach 把 $k$ 从计算图上摘下来，损失的梯度不会回传到 key 编码器。为什么必须这样？一是队列里 65536 个负 key 是过去批次算的，根本没法对它们反向传播；二是 key 编码器如果也吃梯度快速变化，队列一致性就保不住。key 编码器的更新被完全交给后面的动量公式，梯度只训练 query 编码器。注意 $k$ 本身仍参与损失计算（作为"标准答案"的位置），只是不被梯度修改——类比分类任务里 label 不需要梯度。

### 4.3 三行矩阵乘法：把 InfoNCE 写成分类

`l_pos = bmm(q.view(N,1,C), k.view(N,C,1))`：把 $q$ 变形为 $256 \times 1 \times 128$、$k$ 变形为 $256 \times 128 \times 1$，逐样本做内积（batch matrix multiplication），得到 $256 \times 1$：每个 query 与自己正 key 的相似度。注意这里必须用 bmm 而不是普通矩阵乘，因为第 $i$ 个 query 只和第 $i$ 个 key 配对，不能和别人的正 key 交叉。

`l_neg = mm(q.view(N,C), queue.view(C,K))`：$q$（$256 \times 128$）乘队列（$128 \times 65536$），一次矩阵乘得到 $256 \times 65536$：每个 query 与字典里全部负 key 的相似度。这行是队列"大"的代价所在——但它只是一次矩阵乘，没有反向传播到队列，所以 65536 的规模很便宜。

`logits = cat([l_pos, l_neg], dim=1)`：沿类别维拼成 $256 \times 65537$。约定**第 0 列是正样本**，后面 65536 列是负样本。这个"正样本放第 0 位"的约定直接决定了下一行的 labels 写法。

### 4.4 损失：温度与全零标签

`labels = zeros(N)`：256 个样本的正确答案全是类别 0——因为拼接时正样本被放在了第 0 列。第一次读容易愣一下，其实就是个排版约定。

`loss = CrossEntropyLoss(logits / t, labels)`：logits 先除以温度 $t=\tau=0.07$ 再进交叉熵。相似度内积的范围在 $[-1, 1]$，除以 0.07 放大到约 $[-14, 14]$，softmax 分布因此变得尖锐：正样本相似度只要比最强的负样本低一点，损失就明显上升，模型被迫把正负拉开足够大的间隔。$\tau$ 太大则分布平坦、梯度信号弱，太小则只盯着最难的负样本、训练不稳，0.07 是沿用 InstDisc 的经验值。

至此 InfoNCE 公式和代码完全对应：交叉熵的分子是 $\exp(q\cdot k_+/\tau)$，分母是全部 $K+1$ 项之和，取负对数就是公式 (1)。

### 4.5 两种更新：SGD 给 query，动量给 key

`loss.backward(); update(f_q.params)`：只有 query 编码器吃梯度、被 SGD 更新。

`f_k.params = m * f_k.params + (1 - m) * f_q.params`：key 编码器不碰梯度，只做参数空间的滑动平均，$m=0.999$。注意顺序：先更新完 $f_q$，再让 $f_k$ 朝新的 $f_q$ 挪一小步。$f_k$ 永远是 $f_q$ 历史参数的指数加权平均，因此它编码出的 key 在时间上平滑，队列里新旧 key 的标准近似一致。

### 4.6 队列维护：入队当前、出队最旧

`enqueue(queue, k)`：当前 batch 的 256 个正 key 入队，成为未来批次的负样本。注意入队的是 detach 后的 $k$，纯特征向量，不带计算图。

`dequeue(queue)`：弹出最旧的 256 个 key，队列长度恒定为 $K=65536$。队列里 key 的"年龄"最多是 $65536 / 256 = 256$ 个 step 之前编码的；配合 $m=0.999$ 的慢演化，256 步内编码器变化很小，一致性成立。这两个数字的配合就是设计闭环：队列能开多大，取决于动量让编码器多慢。

一个容易忽略的工程细节是 shuffled BN：query 和 key 视图如果在同一批 BN 统计量下编码，模型能通过 BN 的批内信息"作弊"找到正样本。论文把 key 侧样本顺序打乱再分发到各 GPU，破坏这种泄漏。伪代码里没写，但复现时这是个真坑。

## 五、实验：无监督预训练追上并超过监督预训练

- **ImageNet 线性分类**（冻结特征、只训线性层）：MoCo + ResNet-50 达到 60.6%，优于当时同等规模的所有无监督方法；换更宽的 ResNet-50（4 倍宽）达到 68.6%。字典大小消融显示 $K$ 越大越好，直到 65536 附近饱和，验证"字典要大"的假设；动量消融显示 $m=0$ 时损失震荡学不好，验证"一致性"假设。
- **下游迁移**：在 PASCAL VOC、COCO 等 7 个检测/分割任务上，MoCo 无监督预训练**超过** ImageNet 监督预训练的对应模型，有时差距明显。例如 VOC 检测（Faster R-CNN C4）AP 从监督预训练的 53.5 提升到 MoCo 的 55.9；用 10 亿张 Instagram 图片预训练还能再涨。这是 MoCo 最有说服力的结论：**监督预训练不再是视觉的必需品**，无监督表示在下游任务上可以更好——因为它没有被 ImageNet 的 1000 类标签限制住特征。

## 六、边界与后续

- **负样本依赖**：MoCo 需要大量负样本且假设"不同图即不相似"，同类图片会被当负样本推开（假负样本问题）。后续 BYOL、SimSiam 证明不用负样本也能训，DINO 则走自蒸馏路线。
- **MoCo v2** 吸收 SimCLR 的 MLP 投影头和更强增强，效果再上台阶；**MoCo v3** 把动量编码器带到 ViT 上，解决大 batch 训练不稳定——动量这个机制后来成了自监督的标配零件，MAE 之后很多工作也保留了 momentum teacher。
- 与 MAE 对照看：MoCo 是对比路线（拉近正样本、推开负样本），MAE 是掩码重构路线。两条路线在 ViT 时代一度分庭抗礼，核心区别是监督信号来自"样本间关系"还是"样本内部结构"。

## 七、回顾总结

MoCo 的贡献不是一个新的代理任务或损失，而是一个机制：把对比学习看作字典查询，指出字典必须又大又一致，再用队列和动量编码器分别解决这两件事。伪代码总共二十来行，detach、温度、全零标签、动量更新、入队出队每一行都对应故事链上的一环。它第一次让无监督预训练在下游任务上系统性地超过监督预训练，把视觉自监督从"追赶"带进了"替代"阶段。

## 参考资料

- He et al., *Momentum Contrast for Unsupervised Visual Representation Learning*, CVPR 2020, arXiv:1911.05722
- 李沐《MoCo 论文逐段精读》：https://www.bilibili.com/video/BV1C3411s7t9/
- 博客已有相关笔记：[MAE 论文阅读](https://titroupast.github.io/blog/posts/he_cvpr2022_masked-autoencoders/)、[ViT 论文阅读](https://titroupast.github.io/blog/posts/dosovitskiy_iclr2021_vision-transformer/)
