已完成。

- 圖片：`/home/hacker/Desktop/lie_detector/lyind_dataset/images/` → **118 張**（全部可讀、MediaPipe 可偵測到臉；已移除下載失敗、無臉、近重複圖片）
- 影片：`/home/hacker/Desktop/lie_detector/lyind_dataset/videos/`（目前空，與圖片分開）
- 清單：`lyind_dataset/manifest.csv`（檔名、臉部占比、臉數）
- 來源：CBS 政治謊言圖集、RadarOnline、The Province、Yahoo、Greater Good、Wikimedia/Wikipedia（Nixon、Clinton、Weiner、Holmes、Madoff、Santos、Ponzi、Armstrong、Bonds 等 110 位說謊/詐欺/禁藥人物）

`resource.md` 已新增可直接用的影片來源：
- Box of Lies（密西根大學，ELAN 真假標註＋YouTube 播放清單）
- DOLOS 官方下載頁＋YouTube timestamps 抓片工具

註：根目錄 `/` 不可寫，實際位置為專案內 `lyind_dataset/`。
