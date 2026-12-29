---
author: 芙芙
pubDatetime: 2026-12-29
title: 论文阅读：GPT 三部曲——三代模型如何把 NLP 任务统一成一句话
featured: false
draft: false
tags:
  - GPT
  - GPT-2
  - GPT-3
  - 语言模型
  - 上下文学习
  - 论文阅读
category: 论文阅读
description: 论文阅读版 GPT 三部曲笔记（据李沐精读视频整理）：从 GPT 的预训练加微调，到 GPT-2 的零样本发现，再到 GPT-3 的上下文学习，三代演进的主线是任务接口一步步被语言本身吃掉。
---

> **论文**：GPT（Radford 等，*Improving Language Understanding by Generative Pre-Training*，OpenAI 2018）；GPT-2（Radford 等，*Language Models are Unsupervised Multitask Learners*，OpenAI 2019）；GPT-3（Brown 等，*Language Models are Few-Shot Learners*，NeurIPS 2020，arXiv:2005.14165）。本文据李沐《GPT，GPT-2，GPT-3 论文精读》视频整理，数字均回原论文核对。
>
> **分工说明**：博客已有 [GPT-3 单篇笔记](https://titroupast.github.io/blog/posts/brown_neurips2020_gpt-3-language-models-are-few-shot-learners) 讲清了上下文学习的机制细节，本文不重复，只讲三代之间的转折：每代被什么问题逼出来、放弃了什么、又意外发现了什么。
>
> **一句话核心**：GPT 三代用的是同一个训练目标——预测下一个词；变的是任务的指定方式：先是为每个任务微调一份权重，再是只给一句自然语言提示，最后是把任务说明和几个例子一起写进上下文。任务接口被语言本身吃掉，NLP 的碎片化就此结束。

## 一、起点：NLP 的碎片化

2018 年之前，自然语言处理（NLP）是一个任务一个模型的世界：情感分类、文本蕴含、相似度、阅读理解、机器翻译，各有各的数据集、各自的网络结构、各自的标注。无标注文本到处都是，标注数据却又贵又少。

词嵌入（word2vec 一类）是第一个突破口：先在无标注文本上学词向量，再喂给下游模型。但它只统一了「词」这一层，下游结构仍然各搞一套。真正的问题是两个：无标注文本该用什么目标训练？学到的表示怎么传给形态各异的下游任务？

GPT 的回答分两步走，也是后面三代共同的地基。

## 二、GPT（2018）：生成式预训练加微调

第一步，在无标注文本上训练一个语言模型，目标就是预测下一个词。设文本 token 序列为 $u_1,\dots,u_n$，最大化似然：

$$L_1(\mathcal{U})=\sum_i \log P(u_i \mid u_{i-k},\dots,u_{i-1};\Theta)$$

其中 $k$ 是上下文窗口大小，$\Theta$ 是模型参数。模型用 [Transformer](https://titroupast.github.io/blog/posts/vaswani_neurips2017_attention-is-all-you-need) 的解码器（12 层、隐藏维度 768）：因果掩码保证预测第 $i$ 个词时只能看它前面的词——预测未来比 [BERT](https://titroupast.github.io/blog/posts/devlin_naacl2019_bert) 的完形填空更难，但也正因为难，学到的东西更通用。训练数据是 BooksCorpus，7000 多本未出版的书，长文本连贯，适合学长程依赖。

第二步，为每个下游任务微调：把任务输入拼成一个序列，末尾接一个新初始化的线性分类头，用标注数据更新全部参数。关键设计在输入的拼法上——分类、蕴含、相似度、多选题，四种形态各异的任务被统一改写成「起始符 + 文本 + 分隔符 + 文本 + 抽取符」的 token 序列，模型结构一个字不改：

![GPT 架构与任务输入变换](https://raw.githubusercontent.com/Titroupast/blog-img/master/gpt-trilogy-gpt1-figure1-original.svg)

*图源：GPT（Radford et al., 2018）Figure 1。先看左边：12 层 Transformer 解码器，顶部两个头分别是语言建模与任务分类；再看右边四行：四种任务如何被拼成同一种序列格式，差别只在分隔符的位置和最后接几个线性头。*

结果是 12 个任务里 9 个刷新了当时的最好成绩。但几个月后 BERT 出来，用编码器加更大的数据、更大的模型把 GPT 打了下去——同等规模下双向可见的完形填空确实更容易学、效果更好。GPT 路线在当时看起来选错了边。

现在回头看，GPT 真正的遗产不是分数，而是两个决定：**只用解码器、只用预测下一个词**。这两个决定当时是劣势，后来成了通向通用模型的门票——因为只有生成式目标，才能把「输出」也统一成文本。

## 三、GPT-2（2019）：零样本的意外发现

被 BERT 打下去之后，OpenAI 的回应不是换路线，而是把同一条路走得更极端：数据更大、模型更大，并且换一个问题来问。

数据上，他们嫌 Common Crawl 太脏，改用 Reddit 上 karma 至少 3 的帖子外链，爬出 WebText：800 多万篇文档、40GB 文本。模型上，最大版 15 亿参数（48 层、宽度 1600），是 BERT-large 的四倍多。

但真正的转折在设定：<strong>零样本（zero-shot）</strong>。下游任务不给任何标注、不做任何梯度更新，只把任务写成自然语言提示——比如翻译就写成「translate to french, 英文文本, 法文文本」的样子，让模型续写。为什么必须写成自然语言？因为 GPT 一代用的起始符、分隔符是微调时才学的特殊 token；不微调，模型根本不认识它们。任务指定方式被迫从「特殊符号」退回「人话」，这一步退得恰到好处：

![GPT-2 零样本性能随模型规模变化](https://raw.githubusercontent.com/Titroupast/blog-img/master/gpt-trilogy-gpt2-figure1-original.svg)

*图源：GPT-2（Radford et al., 2019）Figure 1。从左到右依次是阅读理解、翻译、摘要、问答四个任务，横轴是模型参数量，虚线是当时的专门方法。看两件事：四条曲线都随规模单调上升；但离专门方法（虚线）大多还有明显距离。*

证据是双面的。一面：零样本在 8 个语言建模数据集里 7 个刷新最好成绩，阅读理解 CoQA 上不用那 12.7 万条训练样本就拿到 55 F1，超过 4 个基线里的 3 个。另一面：问答只有约 4% 准确率，离专门系统差得很远；摘要也只是勉强能看。作者自己的措辞很克制——结果「有竞争力」，但远未解决。

还有一个常被忽略的细节：GPT-2 发布时 OpenAI 以滥用风险为由，先只放出了小模型，完整 15 亿模型几个月后才逐步开放。这是大模型发布伦理讨论的起点。

GPT-2 的历史地位在于它提出了一个可检验的猜想：**语言模型在预训练文本里已经见过各种任务的样子**（网页上有翻译对照、问答帖、词典释义），规模足够大时，只需一句提示就能把任务「唤醒」。当时效果还不够好，但曲线斜率是对的——这正是 [Scaling Laws](https://titroupast.github.io/blog/posts/kaplan_2020_scaling-laws-for-neural-language-models) 后来量化的事情。

## 四、GPT-3（2020）：上下文学习，任务统一成 prompt

GPT-3 把 GPT-2 的猜想推到极端：1750 亿参数（96 层、宽度 12288、上下文 2048 token），训练 3000 亿 token，数据回到清洗过的 Common Crawl 加 WebText、书籍与维基百科的混合。架构几乎没变，变的是规模和用法。

用法上的关键修正是：不再追求极致的零样本，而是允许在上下文里放几个例子（few-shot，通常 10 到 100 个），但仍然**不更新任何参数**。例子只是上下文文字，模型靠注意力现场查阅、按模式续写。这就是上下文学习（in-context learning），机制细节见 [GPT-3 单篇笔记](https://titroupast.github.io/blog/posts/brown_neurips2020_gpt-3-language-models-are-few-shot-learners)。

![GPT-3 上下文学习曲线](https://raw.githubusercontent.com/Titroupast/blog-img/master/gpt-trilogy-gpt3-figure12-original.svg)

*图源：GPT-3（Brown et al., 2020）Figure 1.2。横轴是上下文里给的例子数，纵轴是准确率，三条曲线是三种模型规模。先看绿色（1.3B，约 GPT-2 量级）：给再多例子也几乎学不会；再看蓝色（175B）：一个例子就跳到约 46%，例子越多越好。上下文学习是规模涌现出的能力，不是小模型也有的本事。*

这张图是三部曲的题眼：同样的训练目标、同样的提示方式，1.3B 学不会，175B 一学就会。GPT-2 当年「效果不够好」不是路线错了，是规模没到。

## 五、主线论点：微调教的是冷门方向，不是任务种类

把三代连起来看，会发现一个更深的统一：

NLP 任务表面上种类繁多——分类、翻译、问答、摘要、改写——但本质都是同一件事：**理解文本，并按要求输出文本**。输入是文本，输出也是文本，于是任务本身就可以写成文本。GPT 一代还要为每个任务微调一份权重，相当于把任务差异焊进参数；GPT-2 发现任务差异可以用一句话表达；GPT-3 证明几个例子就足够把任务说清。任务种类的差异被语言这个统一接口吃掉了。

那么微调还剩下什么用？剩下的主要是**冷门方向**：某个领域的术语、格式、风格、内部规范——这些不是任务种类的差异，而是领域知识的差异。换句话说，预训练模型提供的是通用的文本理解能力，微调（以及后来的指令微调）教的是「在这个具体场景里该怎么说话」，而不是「分类和翻译是两种不同的事」。

这个判据可以迁移到其他模态：判断一个领域有没有迎来自己的「GPT-3 时刻」，看三件事——接口统一了吗（任务能不能用同一种形式指定）、新任务是示范出来的还是训练出来的、微调教的是冷门方向还是任务种类。[CLIP](https://titroupast.github.io/blog/posts/radford_icml2021_clip) 把视觉类别写成句子，是视觉领域向统一接口迈出的第一步；但视觉任务的输出形态（标签、框、掩码）远不像文本那样天然统一，这条路注定比 NLP 曲折。

## 六、边界：三代都没解决的问题

- **few-shot 不稳定**：例子顺序、措辞、格式都会显著影响结果，提示敏感性从 GPT-3 开始就是公开的毛病；例子也受 2048 token 上下文限制，塞不下真正的训练集。
- **数据污染**：预训练文本来自互联网，下游测试集很可能混在里面，零样本成绩有多少是「见过答案」难以完全排除，论文专门做了污染分析但无法根除。
- **不听话、会编造**：GPT-3 本质是续写器，优化的是「像真的文本」而非「真的事实」，给它问题可能续写出更多问题。让模型听指令，要等 InstructGPT 的指令微调加 RLHF；幻觉问题则至今未解。
- **样本效率与成本**：读完整张互联网才学会的东西，人类读几本书就会；175B 的训练与推理成本也把复现门槛抬到了只有少数机构能承受的程度，论文的学术影响力反而因此受限。

## 七、可迁移的思想

1. **选更难但天花板更高的目标**。预测未来比完形填空难，短期分数吃亏，长期却因为输出统一成文本而通向通用模型。判断一条路线值不值得坚持，看的不是当前分数，而是它的接口能不能容纳所有任务。
2. **接口统一比模型结构更重要**。三代架构几乎没变，真正的进步全在任务指定方式：特殊符号到自然语言提示到上下文例子。很多领域的瓶颈不在模型，在接口。
3. <strong>规模能把「猜想」变成「能力」</strong>。GPT-2 的零样本在当时只是有趣的现象，放大一百倍后成了新范式。曲线斜率对不对，有时比当前数值更重要——前提是能算清放大的账，这正是 Scaling Laws 的价值。
4. **数据质量的杠杆**。WebText 用 Reddit 的人工投票当质量过滤器，GPT-3 用分类器筛 Common Crawl——三代都在用便宜的代理信号换数据质量，这个手法在今天的数据工程里依然是主线。

## 八、回顾总结

GPT 证明了生成式预训练加微调可行，GPT-2 发现任务可以只用一句话指定，GPT-3 证明规模足够大时几个例子就能教会新任务。三代连起来，NLP 从「一个任务一个模型」变成「一个模型，任务写进上下文」。这条主线后来长出指令微调、思维链、RAG 与 Agent，但地基在 2020 年就已经打完：**统一接口，加上足够大的规模**。

## 参考资料

- Radford et al., *Improving Language Understanding by Generative Pre-Training*, OpenAI, 2018
- Radford et al., *Language Models are Unsupervised Multitask Learners*, OpenAI, 2019
- Brown et al., *Language Models are Few-Shot Learners*, NeurIPS 2020, arXiv:2005.14165
- 对照阅读：[GPT-3 单篇笔记](https://titroupast.github.io/blog/posts/brown_neurips2020_gpt-3-language-models-are-few-shot-learners)、[BERT 笔记](https://titroupast.github.io/blog/posts/devlin_naacl2019_bert)、[CLIP 笔记](https://titroupast.github.io/blog/posts/radford_icml2021_clip)
