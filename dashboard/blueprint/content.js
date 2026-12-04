/* ==========================================================================
   藍圖看板 · 靜態內容（七大章節摘要、框架樹、路線圖、紅線檢核表）
   這裡只放「設計本身」的文字，來源是藍圖需求書；所有量測數字都來自資料包，
   不寫在這個檔案裡。完整論述請讀專案根目錄的 BLUEPRINT.md。
   ========================================================================== */
(function (global) {
  'use strict';

  /* 七大章節：idea 是主人的原始思想，fix 是 18 輪實測得出的工程校準，lands 是落地位置 */
  var CHAPTERS = [
    { n: 1, name: '底層哲學與核心原則',
      idea: '真正的遞歸自我改進發生在神經網絡內部：神經元編輯與權重自更新，而不是外掛技能或改寫提示詞。智能來自黑箱；只要狀態與儲存夠省，所有組件都當成可進化、可回溯的神經網絡。',
      fix: '無約束的黑箱更新出現過跨分佈負遷移，所以黑箱更新必須放在低秩子空間、模組隔離或外部客觀驗證之內。',
      lands: ['RSI', 'RL'] },
    { n: 2, name: '自研學習型優化器與正向／低秩更新',
      idea: '正向估算加上單次反傳錨點；loss 異常時改用傳統梯度方法修正 n 次，沒有改善就早停；之後接超參數搜尋與早停。更新採類 LoRA 的低秩子空間，外掛穩定機制。',
      fix: '全參數的純前向估算在同牆鐘下輸給少量反傳，必須鎖定低秩子空間；可訓練的小型穩定器輸給無參數的 AutoClip，所以穩定層要做成無狀態硬規則。',
      lands: ['traditional', 'RL', 'network.utils'] },
    { n: 3, name: 'H-Net 動態分詞與跨架構元演化',
      idea: '廢除傳統分詞器：輸入 → H-Net 動態分塊 → 嵌入 → 多層區塊 → 預測頭。把 Transformer、Mamba、LNN 放進統一網絡，用各自的優缺點當正負樣本演化新架構，先從卷積圖像辨識切入。',
      fix: '評測指標必須鎖定每位元組位元數（BPB），防止把詞元切碎來刷低每詞元 loss。',
      lands: ['network.utils'] },
    { n: 4, name: '500M 模組化預訓練與多專家融合',
      idea: '主力優化器採 Adafactor + AutoClip；寫作、寫詩、中文、英文、翻譯五個專家分開訓練，再走兩條對照軌道：模組化組裝，或以黑箱合併折回單一稠密模型。',
      fix: '語種軸與任務軸會交叉，路由必須支援多標籤軟激活，否則互斥的單標籤會造成專家表徵搶奪。',
      lands: ['RL', 'network.utils'] },
    { n: 5, name: '彩票路徑提取與符號化公式蒸餾', star: true,
      idea: '用特定問題實際激活的神經元抽出「動態激活彩票路徑」，直接合併進主模型；再對子路徑做行為模仿，擬合成顯式數學公式，最後把原神經元切掉、把公式塞回前向圖，實測保真度與壓縮比。',
      fix: '純靜態隨機初值的彩票假說跨寬度失效，所以路徑必須由實際激活驅動；回插後一定要端到端實測，不能只看擬合誤差。',
      lands: ['network.formula'] },
    { n: 6, name: '前沿強化學習、自權重編輯與 RSI 閉環', star: true,
      idea: '在單一超低狀態骨架上分階段調度；即時追蹤神經元並記錄模型自評置信度；用置信度定位脆弱通道並控制步長，由成對正負微擾決定更新方向；外部唯讀驗證器負責校準稽核與每次編輯的驗收。',
      fix: '純標量置信度只有幅值、沒有方向，所以方向必須另外由正負回饋決定；自評可以作弊，所以驗收必須由模型碰不到的外部驗證器執行，未達標就回滾。',
      lands: ['RSI', 'RL'] },
    { n: 7, name: '總體系統框架劃分',
      idea: '一個獨立對照區（traditional）加三大支柱（network、RL、RSI）。network 之下的 formula 是重點與主要故事。',
      fix: '任何新方法都要在同預算下和傳統基線對照，才算數。',
      lands: ['traditional', 'network', 'RL', 'RSI'] }
  ];

  /* 框架樹：pkg 對應資料包 framework.packages[].name；dataset 對應示範資料鍵；testPrefix 對應測試檔前綴 */
  var TREE = [
    { group: '獨立對照區' },
    { id: 'traditional', depth: 0, role: '傳統方法：異常修正與同預算對照基線', chapters: [2, 7], dataset: 'traditional', testPrefix: 'test_traditional', demo: 'traditional.demo' },
    { group: '核心演進三大支柱' },
    { id: 'network', depth: 0, role: '神經網絡層（重點、主要故事）', chapters: [3, 4, 5], dataset: 'network', testPrefix: 'test_network', demo: 'network.demo', star: true },
    { id: 'network.formula', depth: 1, role: '激活路徑 → 顯式公式 → 物理回插', chapters: [5], dataset: 'network_formula', testPrefix: 'test_network_formula', demo: 'network.formula.demo', star: true },
    { id: 'network.utils', depth: 1, role: '無狀態穩定層、動態分塊與 BPB、跨架構候選', chapters: [2, 3, 4], dataset: 'network', testPrefix: 'test_network_utils', demo: 'network.demo' },
    { id: 'RL', depth: 0, role: '強化學習與低狀態開銷訓練層', chapters: [2, 4, 6], dataset: 'RL', testPrefix: 'test_rl', demo: 'RL.demo' },
    { id: 'RSI', depth: 0, role: '自神經元／自權重編輯的終極閉環', chapters: [6], dataset: 'RSI', testPrefix: 'test_rsi', demo: 'RSI.demo', star: true }
  ];

  /* 演進路線：P0 → P1 → P2 */
  var ROADMAP = [
    { tag: 'P0', name: 'TLC 主線衝 ICML', chapter: '第四章',
      question: '模組化多專家訓練能不能在不遺忘的前提下組裝或合併？',
      done: '主表在同預算對照下勝過基線，並通過既有的封存檢查。',
      risk: '專家之間的表徵搶奪；合併後跨分佈退化。',
      here: 'RL 套件提供多標籤軟路由與優化器、黑箱合併的橋接；真實規模的訓練不在這次範圍內。' },
    { tag: 'P1', name: '激活路徑的顯式公式蒸餾', chapter: '第五章',
      question: '網路裡學到的演算法子電路，能不能被抽出、寫成公式、再塞回去而不損失能力？',
      done: '在真實模型的子電路上，回插後任務得分保留率與壓縮比都達到預先訂好的門檻，並有錯誤公式的對照。',
      risk: '子電路不是稀疏可分的；公式只在取樣範圍內成立。',
      here: 'network/formula 已在小型網路上跑通整條流程，包含不完美與失敗的案例。' },
    { tag: 'P2', name: 'SWE 自權重編輯與 RSI 閉環', chapter: '第六章',
      question: '模型能不能在外部驗證器的看管下，靠自己的置信度與正負回饋持續改進權重？',
      done: '多輪閉環的留出分數穩定上升，所有退步的編輯都被回滾，作弊的自評都被攔下。',
      risk: '置信度定位未必比隨機定位好；驗收資料被間接擬合。',
      here: 'RSI 套件已在小型問題上跑通追蹤、定位、編輯、驗收與回滾，並附上三種對照。' }
  ];

  /* 紅線與工程防坑檢核表：rule 是約束，where 是負責執行這條約束的位置 */
  var REDLINES = [
    { rule: '封存的實驗結果與既有原始碼不可改動，新模組只能新增並以匯入橋接。', where: 'runs/、research_rl/、四份固定語料' },
    { rule: '比較任何新方法時，強制同牆鐘、同狀態位元組或同前向次數；預算不相等就拒絕比較。', where: 'traditional.LitmusBaselineEvaluator' },
    { rule: '語言模型評測鎖定每位元組位元數，分塊切得再碎也不能讓分數變好看。', where: 'network.utils.compute_bits_per_byte' },
    { rule: '外掛穩定層不可有可訓練參數或會漂移的內部狀態。', where: 'network.utils.StatelessGuardNorm' },
    { rule: '黑箱與前向估算的更新限制在低秩子空間內。', where: 'RL（低秩更新器）' },
    { rule: '專家路由輸出多標籤軟激活，語言軸與任務軸可以同時啟動。', where: 'RL（五專家路由器）' },
    { rule: '回插公式後必須端到端實測，並和錯誤公式的對照並列。', where: 'network.formula.PlugBackSurgery' },
    { rule: '置信度只負責定位與步長；更新方向由成對正負微擾決定。', where: 'RSI.ConfidenceGuidedSWE' },
    { rule: '每次自我編輯都由外部唯讀驗證器驗收，沒有進步就逐位回滾；自評置信度要做校準稽核。', where: 'RSI.AIScaffoldingGuard' }
  ];

  global.BPContent = { CHAPTERS: CHAPTERS, TREE: TREE, ROADMAP: ROADMAP, REDLINES: REDLINES };
})(window);
