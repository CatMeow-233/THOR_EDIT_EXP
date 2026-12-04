"""network/：藍圖第七章「神經網絡層」套件（下轄 formula/ 與 utils/）。

這是核心演進三大支柱的第一根柱子，也是藍圖的重點與主要故事所在。

子套件：
    * ``network.formula``：第五章——激活彩票路徑提取、路徑模仿、顯式公式蒸餾與物理回插手術。
    * ``network.utils``：第二、三、四章的工具元件——
        - ``StatelessGuardNorm``：無狀態硬規則穩定層（第二章，橋接 AutoClip 思想但不保留歷史）；
        - ``DynamicHNetChunker`` 與 ``compute_bits_per_byte``：位元組輸入的動態分塊骨架與 BPB 評測（第三章）；
        - 跨架構候選算子統一包裝與 CNN 視覺基準（第三章）；
        - ``research_rl`` 既有元件的橋接：EfficientFFN、CREST-Margin、SPARC 讀出頭（第四章）。

示範：``python3 -B -m network.demo --out <路徑>``（只示範 ``network.utils``）。

本檔刻意不匯入任何子模組，``import network`` 不做任何計算；請直接匯入需要的子模組，
例如 ``from network.utils.guard_norm import StatelessGuardNorm``。
"""
