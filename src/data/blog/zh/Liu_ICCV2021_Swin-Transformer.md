---
author: 芙芙
pubDatetime: 2026-12-26
title: 论文阅读：Swin Transformer——移位窗口加层级结构，让 Transformer 成为视觉通用骨干
featured: false
draft: false
tags:
  - Swin Transformer
  - Vision Transformer
  - 骨干网络
  - 论文阅读
category: 论文阅读
description: 论文阅读版 Swin Transformer 笔记（据李沐精读视频整理）：窗口内算注意力把复杂度降为线性，相邻层移位窗口打通跨窗口连接，patch merging 造出多尺度层级特征。
---

> **论文**：Ze Liu、Yutong Lin、Yue Cao、Han Hu、Yixuan Wei、Zheng Zhang、Stephen Lin、Baining Guo（Microsoft Research Asia），*Swin Transformer: Hierarchical Vision Transformer using Shifted Windows*，ICCV 2021 最佳论文（arXiv:2103.14030）。本文据李沐《Swin Transformer 论文精读》视频整理，数字均回原论文核对。
>
> **一句话核心**：把 ViT 的全局注意力改成「窗口内注意力 + 相邻层移位窗口」，再用 patch merging 逐级合并 token——复杂度对图像尺寸从平方降为线性，同时得到 CNN 式多尺度层级特征，于是 Transformer 第一次能当检测、分割的通用骨干。

## 一、背景：ViT 证明了能分类，没证明能当骨干

[ViT](/blog/posts/dosovitskiy_iclr2021_vision-transformer) 把图片切成 16×16 的 patch 当 token，纯 Transformer 做分类效果很好。但它留下两个问题，恰好是视觉下游任务最在意的：

1. **尺度单一**：token 从头到尾都是 16 倍下采样这一个尺度。检测要找大大小小的物体，分割要恢复像素级细节，都依赖多尺度特征——CNN 靠池化逐级缩小特征图，天然有 4×、8×、16×、32× 一组特征图，FPN、U-Net 都是建在这组特征图之上的。ViT 只有一张低分辨率特征图，接不进这套生态。
2. **复杂度平方增长**：全局自注意力对 token 数是平方复杂度。224×224 分类时 196 个 token 还行，检测分割常用 800×800 甚至更大输入，即使 patch 切到 16，token 数也上千，注意力矩阵随之爆炸。

Swin 的问题定义因此很明确：**能不能让 Transformer 像 CNN 一样分阶段、多尺度，同时把复杂度降下来，成为分类、检测、分割通用的骨干？** 名字 Swin 就来自核心设计 Shifted Windows（移位窗口）。

![Swin 与 ViT 的特征图对比](https://raw.githubusercontent.com/Titroupast/blog-img/master/swin-figure1-hierarchy-original.svg)

*图 1：Swin 与 ViT 的层级对比（图源：Swin Transformer 论文 Figure 1，arXiv:2103.14030）。先看右侧 (b) ViT：三层特征图全是 16× 下采样，尺度不变，只能接分类头。再看左侧 (a) Swin：自下而上 4×、8×、16× 逐级合并，红框是算注意力的局部窗口；多尺度特征图可以分别喂给分类、检测、分割。*

## 二、核心想法一：注意力只在窗口内算

第一刀砍复杂度：不再让每个 patch 和全图 patch 算注意力，而是把特征图切成互不重叠的窗口（默认每个窗口 7×7=49 个 patch），**注意力只在窗口内部算**。

复杂度立刻变了。设特征图有 $h \times w$ 个 patch、通道数 $C$，全局多头注意力的复杂度是

$$\Omega(\text{MSA}) = 4hwC^2 + 2(hw)^2C$$

其中 $(hw)^2$ 这一项来自每个 token 与所有 token 的两两相似度。窗口版把 $hw$ 换成窗口大小 $M^2$（$M=7$），再乘以窗口个数 $\frac{h}{M}\cdot\frac{w}{M}$：

$$\Omega(\text{W-MSA}) = 4hwC^2 + 2M^2hwC$$

$M$ 固定时，第二项对 $hw$ 是**线性**的。代入具体数字感受一下：第一阶段特征图 56×56，全局版的 $(hw)^2 = 3136^2$，窗口版只有 $M^2 \cdot hw = 49 \times 3136$，差了 64 倍；图像越大，差距越大。

这一步借的是 CNN 的局部性先验：相邻 patch 大概率属于同一物体或语义相关，先在局部算注意力够用，全局两两计算对视觉多半是浪费。

## 三、核心想法二：移位窗口打通窗口之间

但窗口切死有个致命伤：窗口之间永不通信，一个 patch 永远看不到窗口外的信息，Transformer 的上下文建模就废了。

Swin 的解法是**相邻两层交替两种窗口划分**：第 $l$ 层用常规划分，第 $l+1$ 层把整个窗口网格向右下各移半个窗口（$\lfloor M/2 \rfloor$ 个 patch）再划分。移位之后的新窗口横跨上一层的四个旧窗口，里面的 patch 来自不同的旧窗口——跨窗口连接就这样建立了。再配合逐级合并（下一节）让深层 patch 的感受野越来越大，局部窗口注意力在效果上逼近全局建模。

![移位窗口示意](https://raw.githubusercontent.com/Titroupast/blog-img/master/swin-figure2-shifted-window-original.svg)

*图 2：移位窗口（图源：Swin Transformer 论文 Figure 2，arXiv:2103.14030）。先看左侧 Layer l：特征图被切成 2×2 个不重叠窗口（红框），注意力只在框内算。再看右侧 Layer l+1：窗口网格整体移位半个窗口，新窗口压在旧窗口的边界上，框内 patch 来自四个不同的旧窗口，信息由此跨窗口流动。*

两个 block 因此成对出现：一个 W-MSA（常规窗口）接一个 SW-MSA（移位窗口），这也是各阶段 block 数都是偶数（2、2、6、2）的原因。

还有一个工程细节值得知道：移位后边缘会出现大小不一的碎窗口（4 个变 9 个），逐个 padding 会多算一倍多。作者用<strong>循环移位（cyclic shift）</strong>把碎片搬到对侧拼回整窗口，再用掩码禁止本不相邻的区域互算注意力，算完再移回去——窗口数不变，一次前向全部算完。这是 Swin 实际延迟低的关键，不只是 FLOPs 好看。

## 四、核心想法三：patch merging 造层级

多尺度靠 **patch merging**：把相邻 2×2 个 patch 的特征拼起来（通道变 $4C$），再用一个线性层压到 $2C$。效果和 CNN 池化一样：空间尺寸减半，通道数翻倍，感受野扩大。

整体结构就成了一个四阶段金字塔。以 224×224 输入、Swin-T 为例走一遍形状：

| 阶段 | 操作 | 特征图尺寸 |
| --- | --- | --- |
| 输入 | 4×4 patch 切分 + 线性嵌入 | 56×56×96 |
| Stage 1 | 2 个 Swin block | 56×56×96 |
| Stage 2 | patch merging + 2 个 block | 28×28×192 |
| Stage 3 | patch merging + 6 个 block | 14×14×384 |
| Stage 4 | patch merging + 2 个 block | 7×7×768 |

56、28、14、7——和 ResNet 的特征图尺寸一模一样，所以 FPN、U-Net 这些下游结构可以直接接。分类头也不用 ViT 的 [CLS] token，改用 CNN 式的全局平均池化。李沐的评价很形象：**披着 Transformer 皮的 CNN**——骨子里是注意力，体型是 CNN 的。

![Swin Transformer 整体架构](https://raw.githubusercontent.com/Titroupast/blog-img/master/swin-figure3-architecture-original.svg)

*图 3：Swin-T 整体架构（图源：Swin Transformer 论文 Figure 3，arXiv:2103.14030）。自左向右读 (a)：Patch Partition 切成 4×4 小 patch，之后每个 Stage 前先 Patch Merging 把分辨率减半、通道翻倍，Stage 内堆 Swin Transformer Block。再看右侧 (b)：相邻两个 block 的内部，前一个是 W-MSA、后一个是 SW-MSA，其余 LN、MLP、残差与标准 Transformer block 相同。*

另外一个小设计：位置信息不用 ViT 的绝对位置编码，改在每个窗口的注意力里加**相对位置偏置** $B$：

$$\text{Attention}(Q, K, V) = \text{SoftMax}\left(QK^\top / \sqrt{d} + B\right)V$$

相对位置对平移更友好，消融显示它对检测、分割的帮助比对分类大得多（见下节）——密集预测任务对「东西在哪」更敏感，这很合理。

## 五、证据：三个任务一起涨

Swin 的实验设计就是冲着「通用骨干」去的，分类、检测、分割各打一个擂台：

- **ImageNet-1K 分类**：Swin-T 81.3%，比同量级 DeiT-S（79.8%）高 1.5 个点；ImageNet-22K 预训练后 Swin-L 达 **87.3%** top-1。
- **COCO 检测**：把四个检测框架的 ResNet-50 骨干换成同量级 Swin-T，box AP 一致提升 **+3.4~4.2**；系统级最强配置 Swin-L 在 test-dev 达 **58.7 box AP / 51.1 mask AP**，比此前最好结果高 +2.7 / +2.6。对比 DeiT-S，Swin-T 高 +2.5 box AP 且推理快得多（15.3 vs 10.4 FPS）——平方复杂度在检测的大输入上就是这么贵。
- **ADE20K 分割**：Swin-L（22K 预训练）**53.5 mIoU**，比此前最好的 SETR 高 +3.2；Swin-S 比 DeiT-S 高 +5.3 mIoU。

消融（Table 4，Swin-T）验证了故事链的每一环：去掉移位窗口，ImageNet 掉 1.1 个点，COCO 掉 2.8 box AP，ADE20K 掉 2.8 mIoU——**移位窗口的价值主要在下游密集任务上兑现**，这正是论文的问题定义。相对位置偏置同理，分类 +1.2、检测 +1.3 box AP、分割 +2.3 mIoU。

## 六、边界与后续

- **先验与统一的张力**：Swin 赢在把 CNN 的先验（局部性、层级、平移不变性）装回 Transformer，但这也意味着它离「一个架构通吃所有模态」的统一理想更远了——窗口划分是视觉专属的。李沐在视频里也点了这一点：论模型大一统，什么先验都不加的 ViT 反而更纯粹。Swin 论文结尾说想把移位窗口用到 NLP，后来也确实有人做，但主流 LLM 仍是全局注意力加 FlashAttention 硬扛。
- **Swin V2**（2022）：同一团队把模型放大到 30 亿参数，用余弦注意力、后归一化等技术稳住大模型训练，支持 1536×1536 高分辨率预训练，COCO 刷到 63.1。线性复杂度在这里兑现了价值：分辨率敢往大开。
- **ConvNeXt 的反击**（2022）：把 ResNet 按 Swin 的训练配方和宏观设计（大卷积核、倒瓶颈、LayerNorm 等）现代化后，纯 CNN 又追了回来。这说明 Swin 的胜负手有一半是**训练配方与结构先验**，不全是注意力本身——架构之争后来变成「谁的设计原则更对」，而不是「卷积还是注意力」。
- **生态位**：Swin 之后成为检测、分割、视频（Video Swin）、图像恢复（SwinIR）等任务的默认骨干之一；但在自监督表征和多模态大模型的视觉编码器位置上，后来占主流的是 [MAE](/blog/posts/he_cvpr2022_masked-autoencoders) 式预训练的 ViT 和 CLIP 系编码器。骨干之争没有终局，只有任务适配。

## 七、可迁移的思想

1. **把平方项关进固定大小的盒子**：全局两两计算太贵时，先局部算、再用错位划分让信息跨盒流动，复杂度变线性而建模能力不崩。这个套路在长文本注意力（局部窗口 + 移位）、视频时空注意力里反复出现。
2. **接口兼容比单点性能更重要**：Swin 真正赢下的是「输出和 CNN 一样的多尺度特征图」这个接口，下游生态零改造成本。做方法时先想清楚要嵌进什么系统。
3. **先验是可调的旋钮**：ViT 证明先验可以很少，Swin 证明把对的先验加回来收益巨大。问题从来不是加不加，而是数据规模和任务类型下哪种先验划算。

## 八、回顾总结

Swin 的故事链是：ViT 尺度单一、复杂度平方 → 窗口内注意力把复杂度降为线性 → 移位窗口补上跨窗口连接 → patch merging 造出 CNN 式层级 → 分类、检测、分割三个擂台同时大涨，Transformer 成为视觉通用骨干。它和 ViT 的关系不是替代，而是分工：ViT 回答「Transformer 能不能看图」，Swin 回答「Transformer 能不能当视觉的通用骨干」。

## 参考

- Ze Liu et al., *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows*, ICCV 2021, arXiv:2103.14030
- 李沐《Swin Transformer 论文精读》，B 站 BV13L4y1475U
- 相关笔记：[ViT](/blog/posts/dosovitskiy_iclr2021_vision-transformer)、[MAE](/blog/posts/he_cvpr2022_masked-autoencoders)
