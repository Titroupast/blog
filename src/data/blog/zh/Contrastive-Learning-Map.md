---
author: 芙芙
pubDatetime: 2026-12-25
title: 对比学习交互总结图：19 篇论文的谱系，点开看解读
featured: false
draft: false
tags:
  - 对比学习
  - 自监督学习
  - 论文阅读
category: 论文阅读
description: 把李沐《对比学习论文综述》结尾的手绘谱系图做成可交互页面：19 个节点从 InstDisc 到 DINO，箭头表示影响与演进，点击任意节点查看该论文的问题、核心想法与关键结论。
---

> **定位**：这是一张可交互的对比学习谱系图，复刻李沐《对比学习论文综述》结尾手绘的总结图，把节点做成可点击的入口。
>
> **一句话核心**：对比学习这条线的全部故事，是"负样本要多、特征要一致、还要防塌缩"这三个约束下，一代代工作给出的不同答案。

李沐在《对比学习论文综述》（[BV19S4y1M7hm](https://www.bilibili.com/video/BV19S4y1M7hm/)）结尾手绘了一张谱系图：五条支线从 InstDisc、InvaSpread、CPC、CMC、DeepCluster 出发，经过 MoCo、SimCLR、BYOL、SimSiam、SwAV、Barlow Twins 等工作，最后汇到 DINO 与 MoCo v3。箭头表示影响与演进关系——比如 SimCLR 的强增强配方被 MoCo v2 吸收，SimSiam 的极简结构启发了 DINO 和 MoCo v3。

下面这张图把那张手绘图做成了可交互页面：共 19 个节点，按阶段配色，<strong>点击任意节点</strong>，旁边会出现这篇论文的解读——解决什么问题、核心想法、具体怎么做、与前作的关系、关键结论，还可以沿前作/后作跳转顺着谱系读下去。图下方有一张"五种防塌缩答案"对照卡：负样本、动量、预测器、BN、中心化，正是这条线反复回答的核心问题。

<iframe src="/blog/contrastive-learning-map.html" title="对比学习交互总结图" loading="lazy" style="width:100%;height:min(92vh,1080px);border:1px solid var(--border,#d8e1ee);border-radius:12px;"></iframe>

*图 1：对比学习交互总结图。先看五条支线的起点，再顺箭头往下读；横向箭头表示跨支线的影响。点击节点查看解读，移动端解读在图下方。*

嵌入窗口里操作不方便的话，可以[全屏打开这张图](https://titroupast.github.io/blog/contrastive-learning-map.html)。

## 怎么读这张图

- **先看主干**：InstDisc → MoCo v1 → MoCo v2 → MoCo v3 是"字典查询"这条线，队列加动量编码器解决字典大与一致的矛盾，细节见 [MoCo 论文阅读笔记](https://titroupast.github.io/blog/posts/he_cvpr2020_momentum-contrast/)。
- **再看转折**：BYOL 去掉负样本之后，问题从"怎么维护字典"变成"怎么防塌缩"，SimSiam、DINO、Barlow Twins 是三种不同的防塌缩答案。
- **最后看合流**：MoCo v3 同时吸收 SimCLR 的配方和 SimSiam 的结构，把对比学习搬到 ViT 上；DINO 则让自监督特征里自发出现语义分割的雏形。

这张图只覆盖对比学习一条线。把它放回自监督学习的完整版图——代理任务、对比学习、掩码建模、图文对齐、融合与放大五阶段——见[自监督学习发展全景](https://titroupast.github.io/blog/posts/self-supervised-learning-overview)。

## 参考资料

- 李沐《对比学习论文综述》：https://www.bilibili.com/video/BV19S4y1M7hm/
- He et al., *Momentum Contrast for Unsupervised Visual Representation Learning*, CVPR 2020
- Chen et al., *A Simple Framework for Contrastive Learning of Visual Representations*, ICML 2020
- Grill et al., *Bootstrap Your Own Latent*, NeurIPS 2020
- Caron et al., *Emerging Properties in Self-Supervised Vision Transformers*, ICCV 2021
