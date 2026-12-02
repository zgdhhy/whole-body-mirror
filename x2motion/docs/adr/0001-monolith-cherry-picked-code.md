# 单体仓库，挑选拷贝上游代码，不跟踪上游

x2motion 把需要的 GMR 核心、AgibotX2-Retargeter 的 X2 逻辑和 video2x2_runtime 的 PEAR 推理代码直接拷贝进来改写，不用 submodule/subtree，也不保留历史。原因是 AgibotX2 的 GMR 补丁已对上游打不上，本地 GMR 又有未提交的 BONES-SEED 改动，三方版本已经分叉；与其持续追上游，不如在一处统一维护 X2 专用逻辑。代价是上游 GMR 的修复需要手工移植。原仓库保留在 `~/桌面/motion_redirect` 作参考，不再修改。
