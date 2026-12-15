# Bayesian extension 合并说明

将 final-bayes.tex、vb-trace.pdf、vb-heat.pdf 放在主文件旁边。两张 PDF 是矢量图。若已经插入过旧版，覆盖扩展章节文件即可，保留一次输入命令。

1. 在 Response type comparison 的最后一帧之后、Discussion and conclusion 的 section 命令之前，加入 \input{final-bayes.tex}。
2. 在主文件 Outline 的右栏使用 sections={6-10}。左栏不变。
3. 本节共十页。其他章节仍在修改时，请在定稿后更新附录的课程问题索引和手写页码，并在第六题中加入本节。
4. 用 pdfLaTeX 编译两遍。独立查看只需打开 Bayesian_extension.pdf，独立编译使用 Bayesian_extension.tex。主工程无需加载独立预览文件。

本次主线只使用与报告第 58、59 页相同的十个 Bernoulli 编号。最终 MLE 计时取自原报告第 103 页，合并后位于第 113 页。其余原章节保留，完整版为在收到的 PDF 中插入编译后的章节并更新导航、编号与索引生成的预览。
