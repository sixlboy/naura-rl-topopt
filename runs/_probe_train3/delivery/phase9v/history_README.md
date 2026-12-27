# p9v-history: OK

来源：`runs\_probe_train3\official_rl_train\smoke_sac_full\history_render.json`

- 帧数：3（一帧 = 一个被接受的设计，帧与帧之间没有任何插值）
- 视频：`{'status': 'OK', 'path': 'runs\\_probe_train3\\delivery\\phase9v\\history.mp4', 'fps': 4, 'bytes': 86657, 'encoder': 'PyAV 17.1.0 / libx264'}`
- 指标：`runs\_probe_train3\delivery\phase9v\history_metrics.csv`

## 不做什么

- 不补帧：缺失的 step 就是缺失，不用插值填；
- 不用 surrogate 记录替代求解器接受的步。
