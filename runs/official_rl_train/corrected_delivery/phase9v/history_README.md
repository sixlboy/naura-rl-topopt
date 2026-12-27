# p9v-history: OK

来源：`runs\official_rl_train\sac_physics_s0_2000\history.json`

- 帧数：67（一帧 = 一个被接受的设计，帧与帧之间没有任何插值）
- 视频：`{'status': 'OK', 'path': 'runs\\official_rl_train\\corrected_delivery\\phase9v\\history.mp4', 'fps': 6, 'bytes': 527114, 'encoder': 'PyAV 17.1.0 / libx264'}`
- 指标：`runs\official_rl_train\corrected_delivery\phase9v\history_metrics.csv`

## 不做什么

- 不补帧：缺失的 step 就是缺失，不用插值填；
- 不用 surrogate 记录替代求解器接受的步。
