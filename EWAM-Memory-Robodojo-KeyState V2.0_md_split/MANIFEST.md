# <80KB 拆分包清单

源: md 化存档 EWAM-Memory-Robodojo-KeyState V2.0_md(全部 zip 均 ≤80KB)

合并方法: 全部 zip 解压到同一目录(自动重组 md 树); 对每个 `*.part000` 系列: `cat 文件名.part* > 文件名`(去 .partNNN 后缀); 之后用 rebuild_from_md.py 重建代码。

| zip | 大小(bytes) | 条目 | 内容 |\n|---|---:|---|---|\n| 001_.git.zip | 51692 | 69 | `.git/COMMIT_EDITMSG.md … .git/objects/1c/939f94fc8406ca7237310877a1c70b941b8146.md(69 项)` |
| 002_.git__objects__1c.zip | 50093 | 93 | `.git/objects/1c/fc9376145a873a8728584fac260d0b322146e7.md … .git/objects/55/0b9d31fe684d6af2c99409554bf5666643d5bb.md(93 项)` |
| 003_.git__objects__55.zip | 50078 | 93 | `.git/objects/55/33603a3543346c103cc36b162e7e14a3eb37e1.md … .git/objects/8f/8b6e12474cf2bb6c0a39be0ee1b20666564a31.md(93 项)` |
| 004_.git__objects__90.zip | 50082 | 93 | `.git/objects/90/11620eb91bcad337ee9375c0e722a21cde1ae4.md … .git/objects/c8/41b044a239a6b3d0f872016c52072bc49885e7.md(93 项)` |
| 005_.git__objects__c8.zip | 44325 | 83 | `.git/objects/c8/5850918fcf488e2e1bee359090f317cb27949d.md … .gitignore.md(83 项)` |
| 006_root.zip | 51178 | 2 | `INDEX.md … LICENSE.md(2 项)` |
| 007_root.zip | 81014 | 1 | `Orginal-keyframes-V2.0.md.md` |
| 008_root.zip | 3751 | 1 | `README.md.md` |
| 009_root.zip | 64353 | 1 | `Robodojo-KeyState.md.md` |
| 010_root.zip | 54527 | 10 | `VPP2-subtask-keyframes.md.md … configs/ewam_rmbench_vlm_done_t5.yaml.md(10 项)` |
| 011_configs.zip | 52962 | 19 | `configs/ewam_rmbench_vlm_done_t5_kf.yaml.md … data/libero/libero_lerobot_dataset.py.md(19 项)` |
| 012_data__libero.zip | 54222 | 26 | `data/libero/regenerate_libero_t5_with_prefix.py.md … data/robodojo/__pycache__/__init__.cpython-310.pyc.md(26 项)` |
| 013_data__robodojo____pycache__.zip | 51886 | 24 | `data/robodojo/__pycache__/attach_keystate2.cpython-310.pyc.md … data/robodojo/robodojo_keystate2_dataset.py.md(24 项)` |
| 014_data__robodojo.zip | 50830 | 20 | `data/robodojo/robodojo_keystate_dataset.py.md … docs/robotwin/README.md.md(20 项)` |
| 015_eval_scripts.zip | 42681 | 19 | `eval_scripts/attention_analysis_mask.py.md … inference/RMBench/README.md.md(19 项)` |
| 016_inference__RMBench__results_pretrain150k.zip | 27994 | 1 | `inference/RMBench/results_pretrain150k/battery_try_seed0.log.md` |
| 017_blocks_ranking_try_seed0.log.md__slice.zip | 49705 | 1 | `inference/RMBench/results_pretrain150k/blocks_ranking_try_seed0.log.md.part000` |
| 018_blocks_ranking_try_seed0.log.md__slice.zip | 46568 | 1 | `inference/RMBench/results_pretrain150k/blocks_ranking_try_seed0.log.md.part001` |
| 019_blocks_ranking_try_seed0.log.md__slice.zip | 49551 | 1 | `inference/RMBench/results_pretrain150k/blocks_ranking_try_seed0.log.md.part002` |
| 020_blocks_ranking_try_seed0.log.md__slice.zip | 51607 | 1 | `inference/RMBench/results_pretrain150k/blocks_ranking_try_seed0.log.md.part003` |
| 021_blocks_ranking_try_seed0.log.md__slice.zip | 49138 | 1 | `inference/RMBench/results_pretrain150k/blocks_ranking_try_seed0.log.md.part004` |
| 022_blocks_ranking_try_seed0.log.md__slice.zip | 51439 | 1 | `inference/RMBench/results_pretrain150k/blocks_ranking_try_seed0.log.md.part005` |
| 023_blocks_ranking_try_seed0.log.md__slice.zip | 13854 | 1 | `inference/RMBench/results_pretrain150k/blocks_ranking_try_seed0.log.md.part006` |
| 024_inference__RMBench__results_pretrain150k.zip | 56956 | 1 | `inference/RMBench/results_pretrain150k/cover_blocks_seed0.log.md` |
| 025_inference__RMBench__results_pretrain150k.zip | 33220 | 1 | `inference/RMBench/results_pretrain150k/place_block_mat_seed0.log.md` |
| 026_press_button_seed0.log.md__slice.zip | 53105 | 1 | `inference/RMBench/results_pretrain150k/press_button_seed0.log.md.part000` |
| 027_press_button_seed0.log.md__slice.zip | 51962 | 1 | `inference/RMBench/results_pretrain150k/press_button_seed0.log.md.part001` |
| 028_press_button_seed0.log.md__slice.zip | 51300 | 1 | `inference/RMBench/results_pretrain150k/press_button_seed0.log.md.part002` |
| 029_press_button_seed0.log.md__slice.zip | 38799 | 1 | `inference/RMBench/results_pretrain150k/press_button_seed0.log.md.part003` |
| 030_inference__RMBench__results_pretrain150k.zip | 52076 | 20 | `inference/RMBench/results_pretrain150k/put_back_block_seed0.log.md … models/action_expert.py.md(20 项)` |
| 031_models.zip | 47948 | 10 | `models/ewam.py.md … scripts/__pycache__/probe_attention_latents.cpython-310.pyc.md(10 项)` |
| 032_scripts.zip | 54168 | 15 | `scripts/probe_attention_latents.py.md … start_rmbench_eval_platform.sh.md(15 项)` |
| 033_root.zip | 54414 | 23 | `start_rmbench_platform.sh.md … tests/rmbench_memory/check_converted.py.md(23 项)` |
| 034_tests__rmbench_memory.zip | 52604 | 23 | `tests/rmbench_memory/k0_regression.py.md … tests/robodojo_keystate/test_keystate_episode.py.md(23 项)` |
| 035_tests__robodojo_keystate.zip | 51784 | 22 | `tests/robodojo_keystate/test_keystate_memory.py.md … train/sample.py.md(22 项)` |
| 036_train.zip | 51852 | 47 | `train/train_ewam.py.md … wan/modules/attention.py.md(47 项)` |
| 037_wan__modules.zip | 53375 | 17 | `wan/modules/attention_mask.py.md … wan/utils/fm_solvers.py.md(17 项)` |
| 038_wan__utils.zip | 26722 | 5 | `wan/utils/fm_solvers_unipc.py.md … wan/utils/utils.py.md(5 项)` |
