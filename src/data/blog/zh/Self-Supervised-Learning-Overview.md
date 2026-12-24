---
author: 芙芙
pubDatetime: 2026-12-25
title: 自监督学习发展全景：从代理任务到基础模型，出题方式决定学到什么
featured: false
draft: false
tags:
  - 自监督学习
  - 对比学习
  - 论文阅读
category: 论文阅读
description: 自监督学习五阶段全景综述：代理任务、对比学习（MoCo/SimCLR/BYOL/DINO）、掩码建模（BERT/MAE）、图文对齐（CLIP）、融合与放大（DINOv2/I-JEPA），每个代表工作讲清怎么做与核心转折。
---

> **定位**：这是一篇全景综述笔记，把自监督学习十年的发展串成一条线，各阶段代表工作只讲"怎么做 + 核心转折"，细节见文内链接的单篇笔记。
>
> **一句话核心**：自监督的全部历史，就是"自己给自己出什么题"的进化史——出题方式决定学到什么，监督信号越接近理解本身，学到的特征越通用。

自监督学习的目标始终没变：不用人工标签，先用海量无标注数据训出一个好的预训练网络，再迁移到下游任务。变的是出题方式。每一阶段的转折，都是因为上一阶段的题目被发现"太玩具""太贵"或"学到的东西不对"。

![自监督学习发展时间线](https://raw.githubusercontent.com/Titroupast/blog-img/master/self-supervised-timeline-v2.svg)

*图 1：自监督学习五阶段全景（自绘）。从左到右读：每个阶段标注代表工作与年份、核心出题方式和学到的东西；掩码建模与图文对齐是并行发展的两条线，第五阶段与视觉主线合流。*

## 一、代理任务（2015–2018）：手工出小题目

最早的想法很朴素：设计一个不需要标签、但解题需要理解内容的小任务（pretext task），网络解题的过程就是学习表示的过程。

- **拼图（Jigsaw，Noroozi & Favaro，2016）**：把图片切成 3×3 的块打乱顺序，让网络预测排列方式。要拼对，必须理解物体各部分的空间关系。
- **着色（Colorization，Zhang et al.，2016）**：输入灰度图，预测颜色。猜对天空是蓝的、草是绿的，需要语义理解。
- **旋转预测（Gidaris et al.，2018）**：把图片旋转 0°/90°/180°/270°，让网络判断转了多少。要判断方向，必须先认出物体是什么、正着长什么样。

**为什么有限**：题目是人手工设计的，网络容易学到捷径——拼图靠边缘纹理对齐就能作弊，着色靠局部统计。学到的特征偏向低层纹理，迁移到分类、检测时和监督预训练差距明显。这一阶段的遗产是确立了范式本身：**预训练任务可以自己造**。缺的是一个足够难、又足够通用的题目。

## 二、实例判别与对比学习（2018–2021）：每张图自己就是一个类别

转折来自一个换位思考：不手工出题了，把**每张图片本身当作一个类别**。同一张图的两个增强视图是"同类"，不同图是"异类"，网络要把同类拉近、异类推远。这就是对比学习，损失通常是 InfoNCE——本质是一个多分类：给定查询，在一个正样本和一堆负样本里认出正样本。

这一阶段要解决的核心矛盾是：**负样本要多（字典要大），特征又要彼此一致（字典要稳），还要防止模型塌缩**（所有图输出同一个向量，拉近损失为零但什么都没学到）。四个代表工作是四种解法：

**MoCo（He et al.，CVPR 2020）**：把对比学习看作字典查询。用一个先进先出的队列维护 65536 个负样本（字典够大，且与 batch 大小解耦），用动量缓慢更新的编码器生成这些负样本（字典够稳）。核心转折是"队列 + 动量"同时解决大与一致，普通硬件也能训。细节见[MoCo 论文阅读笔记](https://titroupast.github.io/blog/posts/he_cvpr2020_momentum-contrast/)。

**SimCLR（Chen et al.，ICML 2020）**：走极简路线，不要队列、不要动量编码器，负样本就用同一个 batch 里的其他图。代价是 batch 必须极大（论文用到 4096–8192）才有足够负样本。它的真正贡献是系统摸清了配方：强数据增强（随机裁剪+颜色抖动组合）是关键、损失要加在投影头之后（投影前的特征迁移更好）、温度系数和大 batch 缺一不可。核心转折：证明对比学习的威力大半来自增强与配方，而非复杂机制。

**BYOL（Grill et al.，NeurIPS 2020）**：大胆去掉负样本。两个网络：在线网络看一个视图，预测目标网络对另一个视图的表示；目标网络是动量更新的"慢速版自己"，且不回传梯度。在线网络多一个预测器（predictor），这种不对称结构防止了塌缩。核心转折：证明负样本不是必需品——防塌缩可以靠结构不对称，而非推开异类。

**DINO（Caron et al.，ICCV 2021）**：自蒸馏。学生和教师看同一张图的不同裁剪（教师看全局大图、学生看局部小图），学生匹配教师的输出分布；教师是学生的动量平均。用中心化（centering，防某一个维度霸占输出）和锐化（sharpening，防输出变均匀）两个操作在两个方向上防塌缩。核心转折：把自监督搬到 ViT 上，且学到的注意力图自发对准物体边界——特征里出现了语义分割的雏形。

这一阶段学到的是**不变性**：不管怎么裁剪变色，语义不变；特征空间被组织成同类靠近、异类远离，线性探测（冻住网络只训最后一层）第一次追平监督预训练。

## 三、掩码建模（BERT 2018 → MAE 2021 → VideoMAE）：完形填空

与对比学习并行，NLP 先走通了另一条路：<strong>BERT（Devlin et al.，2019）</strong>遮住句子里 15% 的词让模型猜（掩码语言模型），在无标注文本上预训练大获成功，见 [BERT 笔记](https://titroupast.github.io/blog/posts/devlin_naacl2019_bert/)。

视觉搬这招搬了三年搬不动，原因在信息密度：语言是人造符号系统，每个词都富含语义，遮 15% 就够难；图片是自然信号，空间冗余极大，遮一小块靠插值就能补回来，模型学不到东西。

<strong>MAE（He et al.，CVPR 2022）</strong>的解法是把难度拉满：随机遮住 75% 的 patch，只把可见的 25% 喂给 ViT 编码器，再用轻量解码器重构被遮住的像素。遮得足够狠，局部捷径全部失效，模型被迫理解物体结构才能补全；编码器只算 25% 的 token，预训练算力还省下大半。细节见 [MAE 论文阅读笔记](https://titroupast.github.io/blog/posts/he_cvpr2022_masked-autoencoders/)。<strong>VideoMAE（2022）</strong>把同一招搬到视频：帧间冗余更大，掩码率推到 90% 以上。

这一阶段学到的是**结构理解**。与对比学习对照：MoCo 教模型"认出谁和谁是一类"，特征类别分明、线性探测强；MAE 教模型"理解这张图长什么样"，特征保留更多空间细节，线性探测弱但微调强。两条路线不是替代关系，是互补的——这一点在第五阶段会合流。

## 四、图文对齐（CLIP，2021）：监督信号来自语言

<strong>CLIP（Radford et al.，OpenAI，2021）</strong>换了一种监督信号：不用标签，用互联网上现成的图文配对。它在 4 亿个（图片，文本）对上做对比学习——图片编码器和文本编码器把配对的图文拉近、不配对的推远，等于把第二阶段的对比学习从"图 vs 图"扩展到"图 vs 文"。

核心转折有两层。其一，**特征天然带语义**：文本描述本身就是人类对图片的理解，模型学到的不只是视觉结构，而是和语言对齐的概念。其二，**零样本分类**：把类别名写成文本提示（"a photo of a dog"），比较图片与各提示的相似度即可分类，不需要为新任务收集标注。CLIP 成为后来多模态大模型的视觉地基——今天主流多模态模型的视觉编码器，大多源于 CLIP 这条线。

代价也明确：它依赖图文配对数据，学到的是全局语义对齐，对细粒度空间结构（定位、分割边界）不如纯视觉自监督细致。

## 五、融合与放大（2022–今）：路线合流，数据与规模说话

<strong>DINOv2（Oquab et al.，Meta，2023）</strong>是融合的代表：DINO 自蒸馏（图像级目标）+ 掩码建模（patch 级目标）同时训，骨干放大到 ViT-g，数据是自动筛选去重得到的 1.42 亿张图片（LVD-142M），全程无标签。它的主张是"数据策展和规模比方法创新更重要"——学到的冻结特征开箱即用，图像级和像素级任务都强。对比学习与掩码建模两条路线在这里正式合流。

<strong>I-JEPA（Assran et al.，Meta，2023）</strong>代表另一个方向：不在像素空间做掩码预测，而在**特征空间**预测被遮区域的表示。理由是像素细节（纹理、亮度）大多不可预测且与语义无关，逼模型预测它们是浪费容量；在抽象特征空间预测，模型只需抓住语义结构。这是掩码建模与对比/蒸馏思想的中间态。

最后必须提一条不在视觉里的线：**语言模型的"预测下一个 token"**。它形式上就是自监督——标签来自文本本身——却是史上最成功的自监督：出题方式（给定上文预测下文）几乎等同于"理解世界规律"本身，规模放大后涌现出推理能力。整个大模型时代建立在它上面，这也回头印证了本篇的主线。

## 六、总结：一条主线

| 阶段 | 代表工作 | 出题方式 | 学到什么 | 防塌缩/难度机制 |
|---|---|---|---|---|
| 代理任务 | 拼图/着色/旋转预测 | 手工小任务 | 低层纹理与局部结构 | 任务本身（易被捷径破解） |
| 对比学习 | MoCo/SimCLR/BYOL/DINO | 认出同一张图的两个视图 | 不变性、判别边界 | 负样本推开，或结构不对称 |
| 掩码建模 | BERT/MAE/VideoMAE | 补全被遮住的部分 | 内容与空间结构 | 高掩码率把难度拉满 |
| 图文对齐 | CLIP | 图文配对匹配 | 与语言对齐的语义 | 跨模态负样本 |
| 融合放大 | DINOv2/I-JEPA/LLM | 多目标+大数据；预测下文 | 通用基础表示 | 数据策展与规模 |

十年的进程可以压缩成一句话：**监督信号越接近"理解本身"，学到的特征越通用**。代理任务离理解最远，所以特征最弱；对比学习和掩码建模各抓住理解的一个侧面（不变性与结构）；图文对齐借语言把语义注入视觉；下一个 token 预测则几乎就是理解本身。理解了这条主线，再看任何新的自监督工作，只需问两个问题：它出的什么题？这道题离"理解"有多近？

## 参考资料

- Noroozi & Favaro, *Unsupervised Learning of Visual Representations by Solving Jigsaw Puzzles*, ECCV 2016
- Zhang et al., *Colorful Image Colorization*, ECCV 2016；Gidaris et al., *Unsupervised Representation Learning by Predicting Image Rotations*, ICLR 2018
- He et al., *Momentum Contrast for Unsupervised Visual Representation Learning*, CVPR 2020, arXiv:1911.05722
- Chen et al., *A Simple Framework for Contrastive Learning of Visual Representations*, ICML 2020, arXiv:2002.05709
- Grill et al., *Bootstrap Your Own Latent*, NeurIPS 2020, arXiv:2006.07733
- Caron et al., *Emerging Properties in Self-Supervised Vision Transformers* (DINO), ICCV 2021, arXiv:2104.14294
- Devlin et al., *BERT*, NAACL 2019, arXiv:1810.04805；He et al., *Masked Autoencoders Are Scalable Vision Learners*, CVPR 2022, arXiv:2111.06377
- Tong et al., *VideoMAE*, NeurIPS 2022, arXiv:2203.12602
- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), ICML 2021, arXiv:2103.00020
- Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, 2023, arXiv:2304.07193
- Assran et al., *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture* (I-JEPA), CVPR 2023, arXiv:2301.08243
- 博客已有相关笔记：[MoCo](https://titroupast.github.io/blog/posts/he_cvpr2020_momentum-contrast/)、[MAE](https://titroupast.github.io/blog/posts/he_cvpr2022_masked-autoencoders/)、[BERT](https://titroupast.github.io/blog/posts/devlin_naacl2019_bert/)、[ViT](https://titroupast.github.io/blog/posts/dosovitskiy_iclr2021_vision-transformer/)
