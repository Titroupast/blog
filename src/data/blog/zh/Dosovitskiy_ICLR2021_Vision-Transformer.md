---
author: 芙芙
pubDatetime: 2026-12-22
title: 论文阅读：ViT（Vision Transformer）——一张图片等于 196 个单词
featured: false
draft: false
tags:
  - ViT
  - Vision Transformer
  - 计算机视觉
  - 论文阅读
category: 论文阅读
description: 论文阅读版 ViT 笔记（据李沐精读视频整理）：把图片切成 16×16 的 patch 当作单词，喂给标准 Transformer 编码器；数据够大时它打败 CNN，数据不够时输给 CNN——归纳偏置与规模的经典权衡。与博客已有的 ViT 入门篇互补。
---

> **论文**：Alexey Dosovitskiy 等（Google Research），*An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*，ICLR 2021（arXiv:2010.11929）。本文据李沐《ViT 论文逐段精读》视频整理，与博客已有的 ViT 入门篇互补：那篇讲直觉，这篇按论文脉络讲证据。
>
> **一句话核心**：把图片切成一串 patch、当作一句话喂给**不加任何改动**的标准 Transformer 编码器；预训练数据足够大时，它超过最好的 CNN。

## 一、背景：CNN 的统治与一个大胆的问题

2012 年 AlexNet 之后，CNN 是视觉的绝对统治者。Transformer 在 NLP 横扫之后，一个自然的问题是：能不能直接把 Transformer 搬到视觉？之前的尝试大多是"在 CNN 里塞一点注意力"（混合式），没人敢说**完全不用卷积**。

ViT 的主张正是后者：除了切 patch 和加位置编码，不引入任何图像特有的归纳偏置（inductive bias），其余就是标准 Transformer。这样做的好处是打通 CV 与 NLP 的模型壁垒——同一套架构、同一套训练方法，后来多模态大模型正是建立在这个统一之上。

## 二、方法：三步把图片变成句子

![ViT 把图片当句子读](https://raw.githubusercontent.com/Titroupast/blog-img/master/vit-patch-tokens.svg)

*图 1：按原论文 Figure 1 思路重绘。自左向右读：① 224×224 图片切成 14×14=196 个 16×16 patch；② 每个 patch 展平后线性投影成 768 维 token，前面拼一个可学习的 [CLS] token，全部加上位置编码；③ 送进标准 Transformer 编码器，取 [CLS] 输出接 MLP 分类头。*

细节只有三处值得记：

1. **Patch embedding 就是一个线性层**。16×16×3=768 个数展平，乘一个矩阵得到 768 维向量。实现上等价于一个 kernel=16、stride=16 的 Conv2d——ViT 唯一的"卷积"只是切块工具，不做特征提取。
2. **[CLS] token 借自 BERT**。一个可学习的向量拼在序列最前面，经过所有层后它的输出当作整图表示，接分类头。也可以对所有 patch 输出做平均池化，效果相近。
3. **位置编码是可学习的**（不是正弦式）。论文对比过 1D/2D/相对位置等方案，差别不大；有意思的是学出来的位置编码自发呈现出二维邻近结构——模型自己学会了"哪些 patch 挨着"。

序列长度是 $196+1$，注意力计算量随序列长度平方增长，这决定了 patch 不能切太小：16×16 是精度与算力的折中（ViT-L/16、ViT-H/14 等命名里的数字就是 patch 大小）。

模型规模分三档：Base（12 层、768 维、86M 参数）、Large（24 层、1024 维、307M）、Huge（32 层、1280 维、632M）。

## 三、核心实验：数据规模决定胜负

这是全篇最重要的结论，也是李沐精读里反复强调的：

- **小数据预训练（ImageNet-1k，130 万张）**：ViT 输给同量级 ResNet。原因是它缺少 CNN 的归纳偏置，数据不够时学不会"相邻像素相关"这类先验。
- **中数据（ImageNet-21k，1400 万张）**：ViT 追平 CNN。
- **大数据（JFT-300M，3 亿张）**：ViT 反超，且训练算力还更少。ViT-H/14 在 ImageNet 上达到 88.55%（当时最好），CIFAR-100、VTAB 等迁移任务也全面领先。

一句话：**大规模预训练胜过归纳偏置**。CNN 把先验写死在结构里，小数据时是帮忙、大数据时是束缚；ViT 什么都不假设，数据够多时自己把规律学出来，还能学到 CNN 假设之外的东西。

微调时还有一个实用技巧：预训练用 224 分辨率，微调可以升到 384 甚至更高，patch 数变多、序列变长，位置编码做二维插值适配——分辨率越高效果越好，这是 ViT 刷榜的常用手段。

## 四、归纳偏置：这篇论文的思想遗产

李沐在视频里专门展开了这个概念。CNN 的两个归纳偏置：

- **局部性（locality）**：卷积核只看邻域，假设相邻区域特征相关；
- **平移等变性（translation equivariance）**：同一个核扫全图，物体挪个位置特征跟着挪。

ViT 两者都没有：注意力一上来就是全局的，patch 之间的关系全靠数据学。代价是吃数据，收益是灵活——遮挡、纹理去除、对抗 patch、图片打散重排这些让 CNN 崩溃的分布偏移，ViT 反而更稳健（论文 Figure 1 的例子），因为它没有把"正常图片长什么样"写死。

这正是 Scaling Laws 那篇的视觉版注脚：**先验是小数据时代的拐杖，规模上来后，通用架构 + 大数据胜出**。后来 MAE、CLIP、多模态大模型的视觉编码器，全是 ViT 的后代。

## 五、局限与后续

- **吃数据**：没有 JFT-300M 这种私有大数据集时，普通人训 ViT 很难打过 CNN；后来 DeiT 用蒸馏和强增强把数据门槛降到 ImageNet-1k，MAE 用自监督预训练绕开标注。
- **计算量随分辨率平方增长**：检测、分割这类需要高分辨率的任务上，原始 ViT 太贵；Swin Transformer 用窗口注意力 + 多尺度解决，成为检测分割的主力。
- **patch 是硬切分**：物体被切碎在 patch 边界上，细粒度信息丢失；后续工作在 patch 合并、动态切分上做文章——这和视频帧选择是同类问题：**有限 token 预算下，怎么切、留什么**。

## 六、回顾总结

ViT 只做了一件事：把图片切成 patch 序列，交给标准 Transformer。它证明了视觉不需要专属架构，规模可以替代先验。从此 CV 和 NLP 共用一套骨架，多模态的大门被打开。对做视频方向的人，它的直接遗产是：**视频就是 patch 序列再加一个时间维**，帧数 × 每帧 patch 数就是 token 预算，怎么分配这个预算，正是时序效率研究的问题。

## 参考资料

- Dosovitskiy et al., *An Image is Worth 16x16 Words*, ICLR 2021, arXiv:2010.11929
- 李沐《ViT 论文逐段精读》：https://www.bilibili.com/video/BV15P4y137jb/
- 博客已有相关笔记：ViT 入门篇、Attention Is All You Need、BERT、Scaling Laws
