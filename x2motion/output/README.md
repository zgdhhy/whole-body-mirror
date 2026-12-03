交付物（git 忽略）。可用 `config/local.yaml` 的 `output_root` 或环境变量 `X2U_OUTPUT_ROOT` 改到别处。

    sets/<name>-vN/          训练集（docs/contracts/training_set.md），只读、不可修改；supermimic 读 packed/
    live_sessions/<id>.npz   实时会话录制（x2u video|camera retarget --record），清单 manifests/clips/live_sessions.jsonl
    videos/<stem>_source_<方案>.mp4   源视频 + 重定向机器人并排视频（x2u video render）
    samples/<name>/{pass,rejected}/<clip_id>.npz   抽样导出的单个片段，附 index.json/csv（x2u offline export），用 x2u clip view 播放

不要删除：训练依赖 sets/。可重新生成的中间结果在 `.cache/`（retarget/ convert/ qc/ robot/），可随时整体删除，
下次 `x2u offline run` 重新生成（全量约 1 分钟）。清单由 `x2u offline` / 录制命令在 `manifests/` 下自动生成。
