# 自演進神經網絡架構藍圖 · 看板

`dashboard/blueprint.html` 是藍圖的互動看板：四大分區框架樹、18 輪留存與淘汰、第五章公式蒸餾互動演示、第六章自編輯閉環、支撐模組、路線與紅線。純靜態頁面，沒有任何外部 CDN，離線可用。既有的 `dashboard/index.html`（SE 判別基準儀表板）沒有被更動，兩頁互不相干。

## 怎麼打開

直接用瀏覽器開啟 `dashboard/blueprint.html`（雙擊或 `file://` 路徑皆可）。不需要啟動伺服器。

## 怎麼更新資料

頁面上的數字全部來自四個套件的示範輸出與 `runs/` 的封存 JSON。在專案根目錄執行：

```bash
# 重新跑五個示範、跑單元測試，並打包成看板資料
python3 -B dashboard/tools/build_blueprint_data.py --run-demos --run-tests

# 只重新打包現有的 JSON（不重跑）
python3 -B dashboard/tools/build_blueprint_data.py

# 連同「既有檔案零改動」檢查一起打包（兩個基線檔是動工前留下的）
python3 -B dashboard/tools/build_blueprint_data.py --run-demos --run-tests \
  --manifest <SHA-256 清單> --snapshot <source_snapshot() 的 JSON>
```

打包工具只會寫入 `dashboard/data/`，其餘位置（包含 `runs/`）一律唯讀。打包時會把 `keep_cut.json` 的每一筆證據拿回 `runs/` 的封存 JSON 逐筆核對，對不上的會在頁面上標出來。

產生後重新整理頁面即可。

## 檔案

| 檔案 | 用途 |
|---|---|
| `dashboard/blueprint.html` | 入口頁（骨架與腳本載入順序） |
| `dashboard/blueprint/blueprint.css` | 樣式；亮色與暗色主題各一組變數 |
| `dashboard/blueprint/charts.js` | 圖表元件：折線圖、橫向長條圖、提示框、表格檢視 |
| `dashboard/blueprint/ui.js` | 介面小元件：狀態標籤、數字方塊、空白與錯誤狀態 |
| `dashboard/blueprint/content.js` | 靜態內容：七章摘要、框架樹、路線圖、紅線檢核表 |
| `dashboard/blueprint/panels.js` | 第五章、第六章、支撐模組三個資料面板 |
| `dashboard/blueprint/app.js` | 主程式：狀態、總覽、框架樹、18 輪面板、匯入、主題 |
| `dashboard/blueprint/smoke_test.js` | 無頭瀏覽器冒煙測試 |
| `dashboard/blueprint/screenshots/` | 交付時的實際畫面（亮色九張、暗色一張） |
| `dashboard/tools/build_blueprint_data.py` | 資料打包工具 |
| `dashboard/data/blueprint-data.js` | 打包結果（頁面用 `<script>` 載入） |
| `dashboard/data/blueprint-data.json` | 同一份資料的純 JSON（給「匯入資料檔」用） |
| `dashboard/data/<套件>.json` | 五個示範各自的原始輸出 |
| `dashboard/data/keep_cut.json` | 18 輪留存與淘汰資料（文件負責人整理） |

資料用 `<script>` 載入而不是 `fetch`，因為瀏覽器在 `file://` 底下會擋掉 `fetch` 讀本機 JSON。

## 頁面狀態

| 狀態 | 何時出現 | 頁面怎麼處理 |
|---|---|---|
| 完整 | 五份示範資料與 18 輪資料都在 | 全部區塊顯示 |
| 部分 | 少了某幾份資料 | 頂部列出缺什麼與產生指令；對應區塊顯示空白狀態，其餘照常 |
| 空白 | 沒有 `blueprint-data.js` | 顯示產生指令與「匯入資料檔」；章節摘要與路線圖仍可閱讀 |
| 錯誤 | 資料包格式不對 | 說明哪裡不對，提供匯入與重新產生的做法 |
| 匯入失敗 | 選到的檔案不是資料包 | 顯示原因，畫面保留原本的資料，可重新選檔 |
| 單一區塊畫不出來 | 某份資料的欄位和預期不同 | 只有那個區塊顯示錯誤與「再試一次」，其他區塊不受影響 |

缺值一律顯示「—」，不會被當成 0。

## 測試

```bash
node dashboard/blueprint/smoke_test.js
```

用本機的 Chrome 以無頭模式實際開啟頁面（`file://`），檢查五種情況共 19 項：正式頁面、沒有資料檔、資料包格式錯誤、資料檔語法壞掉、只有部分資料。Chrome 不在預設位置時用環境變數 `CHROME_BIN` 指定。測試用的頁面副本放在系統暫存目錄，不會寫入專案。

## 設計上的約定

- 所有來自資料的文字都以 `textContent` 寫入，不拼接 HTML。
- 圖表文字用文字色，不染資料色；狀態一律「圖示加文字」，不只靠顏色。
- 每張圖都有「表」檢視，數值不必靠滑鼠懸停才看得到。
- 系列顏色固定對應實體：灰色是參考線（真實規律、對照），藍色是原網路或正式做法，橘色是公式或比較對象。
- 被比較的對照組用灰色長條，正式做法用藍色，一眼看出誰是主角。

## 待辦

- 目前每個示範只打包一個種子（種子 0）。要看多種子的分佈，需要讓打包工具跑多個種子並在頁面上並列。
- 18 輪面板的證據只顯示數值與出處，沒有把封存 JSON 的原始段落展開。
- 沒有做列印版面的專門調整（目前只隱藏頂部列）。
- 窄螢幕（手機寬度）可以閱讀，但第六章的五階段流程會改成直排，沒有針對觸控另外設計。
